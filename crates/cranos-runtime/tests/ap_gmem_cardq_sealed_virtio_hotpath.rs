// Integration parity, fail-closed adversarial probing, race-free thread-local (0, 0, 0)
// allocation canary, and paired --release ABAB benchmarks for the 10 Stream 242
// cranos-runtime hot-path modules:
// ap_service, guest_mem, wifi::init, card_queue, sealed, llm_worker,
// futex, model_load, virtio_blk, and virtio_balloon.

use std::alloc::{GlobalAlloc, Layout, System, alloc_zeroed, dealloc};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use aes_gcm::aead::{AeadInPlace, KeyInit};
use aes_gcm::{Aes256Gcm, Nonce, Tag};
use cranos_runtime::ap_service::{
    ApBlkMailbox, DedicatedApGate, MAX_SPARSE_SLOTS, ReplyWait, SparseDispatchPlan,
    UNASSIGNED_WORKER_RANK, count_available_ap_slots, look_at_devices, pack_slot_assignment,
    plan_sparse_parallel_workers, resolve_slot_assignment, unpack_slot_assignment,
};
use cranos_runtime::card_queue::{CardQueue, QUEUE_BYTES, QueueError, SLOTS, SharedMemory};
use cranos_runtime::futex::{EINVAL, ETIMEDOUT, FUTEX_RELATIVE_TIMEOUT, FutexTable, Timespec};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{DEMAND_INIT_MAPPED_BYTES, GuestRamLayout};
use cranos_runtime::llm_worker::{
    CpuPoolBudget, CpuWorkerPlan, MailboxPoll, TeamBarrier, TeamMailbox, choose_cpu_worker_budget,
    choose_cpu_worker_budget_with_pool,
};
use cranos_runtime::model_load::{
    DiskExtent, ExtentCursor, GspAutoStartDecision, GspAutoStartInputs, StreamStep, UploadPriority,
    evaluate_gsp_autostart,
};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::sealed::{
    Block, Key, MainKey, Save, Sealed, SealedScratch, Wrong, head_bytes, head_len, key_id, places,
    places_into,
};
use cranos_runtime::virtio_balloon::BalloonTracker;
use cranos_runtime::virtio_blk::{
    Descriptor, Disk, Header, IO_ERROR, OK, Pace, Request, Step, UNSUPPORTED,
};
use cranos_runtime::wifi::init::{
    ALIVE_TIMEOUT_NS, FirmwareStep, HW_READY_TIMEOUT_NS, INIT_COMPLETE_TIMEOUT_NS,
    PREPARE_ATTEMPT_TIMEOUT_NS, PREPARE_MAX_ATTEMPTS, PREPARE_PWR_MGMT_DELAY_NS,
    PREPARE_RETRY_DELAY_NS, SW_RESET_DELAY_NS, WifiInitOps, WifiInitOutcome, WifiInitScheduler,
};
use cranos_runtime::win_snapshot::{
    BinReader, BinWriter, WinStoreCipher, WinStoreKeyHeader, win_block_nonce,
};

// --- Thread-local race-free CountingAlloc (safe under default parallel `cargo test`) ---

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = REALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        let _ = TRACKING.try_with(|active| active.set(false));
    }
}

type AllocCounts = (usize, usize, usize);

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocCounts) {
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    TRACKING.with(|active| active.set(true));
    let guard = TrackingGuard;
    let out = f();
    drop(guard);
    let counts = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (out, counts)
}

// --- Owned aligned backing memory helpers ---

struct AlignedMem {
    ptr: *mut u8,
    layout: Layout,
}

impl AlignedMem {
    fn new(size: usize, align: usize) -> Self {
        let layout = Layout::from_size_align(size, align).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Self { ptr, layout }
    }

    fn addr(&self) -> u64 {
        self.ptr as u64
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }

    fn shared_memory(&self) -> Arc<SharedMemory> {
        let range = self.addr()..self.addr() + self.layout.size() as u64;
        Arc::new(unsafe { SharedMemory::new(core::slice::from_ref(&range)) }.unwrap())
    }
}

impl Drop for AlignedMem {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

// --- Verbatim pre-Stream-242 legacy baselines for bit-exact parity & ABAB comparison ---

#[derive(Clone, Copy, Default)]
struct LegacyChunkBitmap {
    bits: [u64; 8],
    count: u16,
    reclaimed: bool,
}

struct LegacyBalloonTracker {
    ram: GuestRamLayout,
    protected_low_bytes: u64,
    inflated_chunks: BTreeMap<usize, LegacyChunkBitmap>,
    reclaimed_2m_total: u64,
    reported_2m_total: u64,
}

impl LegacyBalloonTracker {
    fn new(ram_bytes: usize, protected_low_bytes: usize) -> Self {
        let ram = GuestRamLayout::new(ram_bytes);
        let floor = (protected_low_bytes as u64)
            .max(DEMAND_INIT_MAPPED_BYTES as u64)
            .min(ram.low_bytes());
        Self {
            ram,
            protected_low_bytes: floor,
            inflated_chunks: BTreeMap::new(),
            reclaimed_2m_total: 0,
            reported_2m_total: 0,
        }
    }

    fn inflate_pfns(&mut self, pfns: &[u32], out_reclaim_gpas: &mut Vec<u64>) {
        for &pfn in pfns {
            let gpa = u64::from(pfn) * PAGE_4K;
            if gpa < self.protected_low_bytes {
                continue;
            }
            let Some(off) = self.ram.gpa_to_offset(gpa, PAGE_4K as usize) else {
                continue;
            };
            let chunk_idx = off >> 21;
            let page_in_chunk = (off >> 12) & 511;
            let entry = self.inflated_chunks.entry(chunk_idx).or_default();
            let word = page_in_chunk >> 6;
            let mask = 1u64 << (page_in_chunk & 63);
            if (entry.bits[word] & mask) == 0 {
                entry.bits[word] |= mask;
                entry.count += 1;
                if usize::from(entry.count) == 512 && !entry.reclaimed {
                    entry.reclaimed = true;
                    out_reclaim_gpas.push(gpa & !(PAGE_2M - 1));
                    self.reclaimed_2m_total += 1;
                }
            }
        }
    }

    fn deflate_pfns(&mut self, pfns: &[u32]) {
        for &pfn in pfns {
            let gpa = u64::from(pfn) * PAGE_4K;
            let Some(off) = self.ram.gpa_to_offset(gpa, PAGE_4K as usize) else {
                continue;
            };
            let chunk_idx = off >> 21;
            let page_in_chunk = (off >> 12) & 511;
            let mut remove = false;
            if let Some(entry) = self.inflated_chunks.get_mut(&chunk_idx) {
                let word = page_in_chunk >> 6;
                let mask = 1u64 << (page_in_chunk & 63);
                if (entry.bits[word] & mask) != 0 {
                    entry.bits[word] &= !mask;
                    entry.count = entry.count.saturating_sub(1);
                    entry.reclaimed = false;
                }
                remove = entry.count == 0;
            }
            if remove {
                self.inflated_chunks.remove(&chunk_idx);
            }
        }
    }

    fn report_free_range(&mut self, gpa: u64, len: u64, out_reclaim_gpas: &mut Vec<u64>) {
        if len < PAGE_2M {
            return;
        }
        let Some(end) = gpa.checked_add(len) else {
            return;
        };
        let aligned_start = (gpa + PAGE_2M - 1) & !(PAGE_2M - 1);
        let aligned_end = end & !(PAGE_2M - 1);
        if aligned_start >= aligned_end {
            return;
        }
        let mut cur = aligned_start;
        while cur < aligned_end {
            if cur >= self.protected_low_bytes
                && self.ram.gpa_to_offset(cur, PAGE_2M as usize).is_some()
            {
                out_reclaim_gpas.push(cur);
                self.reported_2m_total += 1;
                self.reclaimed_2m_total += 1;
            }
            cur += PAGE_2M;
        }
    }
}

struct LegacyBlkRequest {
    data: Vec<Descriptor>,
    done: usize,
    total: usize,
    offset: u64,
    status: u8,
}

impl LegacyBlkRequest {
    fn new(
        chain: &[Descriptor],
        disk: Disk,
        header: impl FnOnce(u64) -> Option<Header>,
        exists: impl Fn(u64, usize) -> bool,
    ) -> Self {
        let mut req = Self {
            data: Vec::new(),
            done: 0,
            total: 0,
            offset: 0,
            status: IO_ERROR,
        };
        let [first, data @ .., last] = chain else {
            return req;
        };
        if first.writable || first.len < 16 || !last.writable || last.len == 0 {
            return req;
        }
        let Some(hdr) = header(first.addr) else {
            return req;
        };
        let is_read = match hdr.kind {
            0 if !data.is_empty() => true,
            1 if disk.writable && !data.is_empty() => false,
            _ => {
                req.status = UNSUPPORTED;
                return req;
            }
        };
        let total = data.iter().try_fold(0usize, |total, part| {
            let fits = part.writable == is_read
                && (part.len as u64).is_multiple_of(512)
                && exists(part.addr, part.len as usize);
            total.checked_add(part.len as usize).filter(|_| fits)
        });
        let offset = hdr.sector.checked_mul(512);
        let (Some(total), Some(offset)) = (total, offset) else {
            return req;
        };
        if offset
            .checked_add(total as u64)
            .is_none_or(|end| end > disk.len)
        {
            return req;
        }
        req.total = total;
        req.offset = offset;
        req.data = data.to_vec();
        req.status = OK;
        req
    }

    fn memory(&self, mut len: usize) -> impl Iterator<Item = (u64, usize)> + '_ {
        let mut skip = self.done;
        self.data.iter().filter_map(move |part| {
            let size = part.len as usize;
            let start = skip.min(size);
            skip -= start;
            let take = (size - start).min(len);
            len -= take;
            (take > 0).then_some((part.addr + start as u64, take))
        })
    }
}

fn legacy_sealed_wrap(
    main: &[u8; 32],
    key: &[u8; 32],
    nonce: &[u8; 12],
    about: &[&[u8]],
) -> [u8; 48] {
    let mut out = [0u8; 48];
    out[..32].copy_from_slice(key);
    let tag = Aes256Gcm::new(main.into())
        .encrypt_in_place_detached(Nonce::from_slice(nonce), &about.concat(), &mut out[..32])
        .unwrap();
    out[32..].copy_from_slice(&tag);
    out
}

fn legacy_sealed_finish(
    main_key: &[u8; 32],
    main_id: [u8; 16],
    save_key: &[u8; 32],
    wrap_nonce: [u8; 12],
    name: &str,
    about: &[u8],
    blocks: &[Block],
) -> Vec<u8> {
    const KEY_LABEL: &[u8] = b"CranOS key of a saved copy";
    const MAGIC: &[u8; 8] = b"CRANSEAL";
    let wrapped_key = legacy_sealed_wrap(main_key, save_key, &wrap_nonce, &[KEY_LABEL, &main_id]);
    let header = WinStoreKeyHeader {
        cipher: WinStoreCipher::Aes256GcmKeyWrap,
        key_id: main_id,
        reserved: [0; 32],
        wrap_nonce,
        wrapped_key,
    };
    let (len, ..) = places(about.len(), blocks.iter().map(|b| b.len));
    let mut list = BinWriter::with_capacity(8 + about.len() + blocks.len() * 36 + 16);
    list.put_bytes(about);
    list.put_u32(blocks.len() as u32);
    for block in blocks {
        list.put_u32(block.len);
        list.put_raw(&block.sha256);
    }
    let mut list = list.into_vec();
    let mut out = BinWriter::with_capacity(len);
    out.put_raw(MAGIC);
    out.put_u32(len as u32);
    out.put_u32(list.len() as u32);
    out.put_u8(header.cipher as u8);
    out.put_raw(&header.key_id);
    out.put_raw(&header.reserved);
    out.put_raw(&header.wrap_nonce);
    out.put_raw(&header.wrapped_key);
    let mut out = out.into_vec();
    let nonce = win_block_nonce(1, 0);
    let tag: [u8; 16] = Aes256Gcm::new(save_key.into())
        .encrypt_in_place_detached(
            Nonce::from_slice(&nonce),
            &[&out[..], name.as_bytes()].concat(),
            &mut list,
        )
        .unwrap()
        .into();
    out.extend_from_slice(&tag);
    out.append(&mut list);
    out.resize(len, 0);
    out
}

fn legacy_sealed_open(
    main_key: &[u8; 32],
    main_id: [u8; 16],
    name: &str,
    head: &[u8],
) -> (Vec<u8>, Vec<Block>, Vec<u64>) {
    const KEY_LABEL: &[u8] = b"CranOS key of a saved copy";
    let mut reader = BinReader::new(&head[12..]);
    let list_len = reader.take_u32().unwrap() as usize;
    let _cipher = reader.take_u8().unwrap();
    let key_id = reader.take_array::<16>().unwrap();
    assert_eq!(key_id, main_id);
    let _reserved = reader.take_array::<32>().unwrap();
    let wrap_nonce = reader.take_array::<12>().unwrap();
    let wrapped_key = reader.take_array::<48>().unwrap();
    let tag = reader.take_array::<16>().unwrap();
    let mut list = reader.take_slice(list_len).unwrap().to_vec();
    let mut save_key = [0u8; 32];
    save_key.copy_from_slice(&wrapped_key[..32]);
    Aes256Gcm::new(main_key.into())
        .decrypt_in_place_detached(
            Nonce::from_slice(&wrap_nonce),
            &[KEY_LABEL, &main_id].concat(),
            &mut save_key,
            Tag::from_slice(&wrapped_key[32..]),
        )
        .unwrap();
    let nonce = win_block_nonce(1, 0);
    Aes256Gcm::new((&save_key).into())
        .decrypt_in_place_detached(
            Nonce::from_slice(&nonce),
            &[&head[..125], name.as_bytes()].concat(),
            &mut list,
            Tag::from_slice(&tag),
        )
        .unwrap();
    let mut lr = BinReader::new(&list);
    let about = lr.take_bytes(32 << 20).unwrap();
    let count = lr.take_u32().unwrap() as usize;
    let mut blocks = Vec::with_capacity(count);
    for _ in 0..count {
        blocks.push(Block {
            len: lr.take_u32().unwrap(),
            sha256: lr.take_array().unwrap(),
        });
    }
    let (_len, pl, _) = places(about.len(), blocks.iter().map(|b| b.len));
    (about, blocks, pl)
}

struct LegacyExtentCursor {
    extents: Vec<DiskExtent>,
    ext_idx: usize,
    file_pos: u64,
    total_bytes: u64,
    disk_bytes: u64,
    sector_bytes: usize,
    max_piece_bytes: usize,
    zero_step_bytes: usize,
}

impl LegacyExtentCursor {
    fn new(
        mut extents: Vec<DiskExtent>,
        total_bytes: u64,
        disk_bytes: u64,
        sector_bytes: usize,
        max_piece_bytes: usize,
        zero_step_bytes: usize,
    ) -> Option<Self> {
        if sector_bytes == 0 || max_piece_bytes < sector_bytes {
            return None;
        }
        let aligned_piece = (max_piece_bytes / sector_bytes) * sector_bytes;
        if aligned_piece == 0 {
            return None;
        }
        extents.sort_by_key(|e| e.file_off);
        let mut prev_end = 0u64;
        let mut normalized = Vec::with_capacity(extents.len());
        for mut ext in extents {
            if ext.len == 0 || ext.file_off >= total_bytes {
                continue;
            }
            if ext.file_off < prev_end {
                return None;
            }
            ext.len = ext.len.min(total_bytes - ext.file_off);
            if !ext.zero {
                let end = ext.disk_off.checked_add(ext.len)?;
                if end > disk_bytes {
                    return None;
                }
            }
            prev_end = ext.file_off.checked_add(ext.len)?;
            normalized.push(ext);
        }
        Some(Self {
            extents: normalized,
            ext_idx: 0,
            file_pos: 0,
            total_bytes,
            disk_bytes,
            sector_bytes,
            max_piece_bytes: aligned_piece,
            zero_step_bytes: zero_step_bytes.max(4096),
        })
    }

    fn next_step(&mut self) -> Option<StreamStep> {
        while self.ext_idx < self.extents.len() {
            let ext = self.extents[self.ext_idx];
            let ext_end = ext.file_off + ext.len;
            if self.file_pos >= ext_end {
                self.ext_idx += 1;
                continue;
            }
            if self.file_pos < ext.file_off {
                let take = (ext.file_off - self.file_pos).min(self.zero_step_bytes as u64) as usize;
                let file_off = self.file_pos;
                self.file_pos += take as u64;
                return Some(StreamStep::Zero {
                    file_off,
                    len: take,
                });
            }
            let in_ext = self.file_pos - ext.file_off;
            let rem = ext.len - in_ext;
            if ext.zero {
                let take = rem.min(self.zero_step_bytes as u64) as usize;
                let file_off = self.file_pos;
                self.file_pos += take as u64;
                return Some(StreamStep::Zero {
                    file_off,
                    len: take,
                });
            }
            let raw_disk = ext.disk_off + in_ext;
            let sec = self.sector_bytes as u64;
            let skip = (raw_disk % sec) as usize;
            let aligned_disk = raw_disk - skip as u64;
            let max_copy = self.max_piece_bytes - skip;
            let copy_len = (rem.min(max_copy as u64)) as usize;
            let mut read_len = (skip + copy_len).next_multiple_of(self.sector_bytes);
            if aligned_disk + read_len as u64 > self.disk_bytes {
                read_len = ((self.disk_bytes - aligned_disk) as usize / self.sector_bytes)
                    * self.sector_bytes;
                if read_len < skip + copy_len {
                    return None;
                }
            }
            let file_off = self.file_pos;
            self.file_pos += copy_len as u64;
            return Some(StreamStep::Read {
                disk_off: aligned_disk,
                read_len,
                skip,
                file_off,
                copy_len,
            });
        }
        if self.file_pos < self.total_bytes {
            let take = (self.total_bytes - self.file_pos).min(self.zero_step_bytes as u64) as usize;
            let file_off = self.file_pos;
            self.file_pos += take as u64;
            return Some(StreamStep::Zero {
                file_off,
                len: take,
            });
        }
        None
    }
}

fn legacy_plan_sparse_parallel_workers(
    phys_cores: usize,
    max_workers: usize,
    reserved_ap_mask: u64,
) -> SparseDispatchPlan {
    let phys = phys_cores.clamp(1, MAX_SPARSE_SLOTS);
    let limit = max_workers.clamp(1, phys);
    let mut slot_ranks = [UNASSIGNED_WORKER_RANK; MAX_SPARSE_SLOTS];
    slot_ranks[0] = 0;
    let mut worker_count = 1usize;
    let mut ap_slot_mask = 0u64;
    for (slot, rank_dst) in slot_ranks.iter_mut().enumerate().take(phys).skip(1) {
        if worker_count >= limit {
            break;
        }
        let bit = 1u64 << slot;
        if (reserved_ap_mask & bit) == 0 {
            *rank_dst = worker_count as u8;
            ap_slot_mask |= bit;
            worker_count += 1;
        }
    }
    SparseDispatchPlan {
        worker_count,
        ap_slot_mask,
        slot_ranks,
    }
}

fn legacy_card_write_bytes(pages: &[u64], at: usize, data: &[u8]) {
    let mut i = 0usize;
    while i < data.len() {
        let pos = at + i;
        let page = pages[pos / 4096] as usize;
        if pos.is_multiple_of(4) && data.len() - i >= 4 {
            let word = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
            unsafe { &*((page + pos % 4096) as *const AtomicU32) }.store(word, Ordering::Relaxed);
            i += 4;
        } else {
            unsafe { &*((page + pos % 4096) as *const AtomicU8) }.store(data[i], Ordering::Relaxed);
            i += 1;
        }
    }
}

fn legacy_card_read_bytes(pages: &[u64], at: usize, out: &mut [u8]) {
    let mut i = 0usize;
    while i < out.len() {
        let pos = at + i;
        let page = pages[pos / 4096] as usize;
        if pos.is_multiple_of(4) && out.len() - i >= 4 {
            let word =
                unsafe { &*((page + pos % 4096) as *const AtomicU32) }.load(Ordering::Acquire);
            out[i..i + 4].copy_from_slice(&word.to_le_bytes());
            i += 4;
        } else {
            out[i] = unsafe { &*((page + pos % 4096) as *const AtomicU8) }.load(Ordering::Acquire);
            i += 1;
        }
    }
}

struct LegacyFutexSpin<const N: usize> {
    slots: [AtomicU8; N],
    next_ticket: AtomicU32,
    now_serving: AtomicU32,
}

impl<const N: usize> LegacyFutexSpin<N> {
    const fn new() -> Self {
        Self {
            slots: [const { AtomicU8::new(0) }; N],
            next_ticket: AtomicU32::new(0),
            now_serving: AtomicU32::new(0),
        }
    }

    fn wake_empty(&self) -> i32 {
        let ticket = self.next_ticket.fetch_add(1, Ordering::Relaxed);
        while self.now_serving.load(Ordering::Acquire) != ticket {
            core::hint::spin_loop();
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let mut woken = 0i32;
        for slot in &self.slots {
            if slot.load(Ordering::Relaxed) == 1 {
                woken += 1;
            }
        }
        self.now_serving
            .store(ticket.wrapping_add(1), Ordering::Release);
        woken
    }
}

struct MockWifiOps {
    fw_ticks: u8,
    defer_until_ready: bool,
    hw_ready_after: u8,
    alive_after: u8,
    init_complete_after: u8,
    fail_stage: Option<&'static str>,
    failed_err: Option<String>,
}

impl MockWifiOps {
    fn happy() -> Self {
        Self {
            fw_ticks: 2,
            defer_until_ready: false,
            hw_ready_after: 2,
            alive_after: 2,
            init_complete_after: 2,
            fail_stage: None,
            failed_err: None,
        }
    }
}

impl WifiInitOps for MockWifiOps {
    fn step_firmware(&mut self, volumes_ready: bool) -> FirmwareStep {
        if self.fail_stage == Some("firmware") {
            return FirmwareStep::Failed(String::from("bad firmware"));
        }
        if self.defer_until_ready && !volumes_ready {
            return FirmwareStep::Deferred;
        }
        if self.fw_ticks > 0 {
            self.fw_ticks -= 1;
            FirmwareStep::More
        } else {
            FirmwareStep::Ready
        }
    }
    fn request_hw_ready(&mut self) {}
    fn poll_hw_ready(&mut self) -> bool {
        if self.hw_ready_after == 0 {
            true
        } else {
            self.hw_ready_after -= 1;
            false
        }
    }
    fn disable_link_pwr_mgmt(&mut self) {}
    fn request_prepare(&mut self) {}
    fn start_sw_reset(&mut self) -> Result<(), String> {
        if self.fail_stage == Some("sw_reset") {
            Err(String::from("sw_reset err"))
        } else {
            Ok(())
        }
    }
    fn start_firmware_load(&mut self) -> Result<(), String> {
        if self.fail_stage == Some("fw_load") {
            Err(String::from("fw_load err"))
        } else {
            Ok(())
        }
    }
    fn poll_alive(&mut self) -> Result<bool, String> {
        if self.fail_stage == Some("alive") {
            return Err(String::from("alive err"));
        }
        if self.alive_after == 0 {
            Ok(true)
        } else {
            self.alive_after -= 1;
            Ok(false)
        }
    }
    fn alive_timeout_error(&mut self) -> String {
        String::from("alive timeout")
    }
    fn send_init_cmds(&mut self) -> Result<(), String> {
        if self.fail_stage == Some("init_cmds") {
            Err(String::from("init_cmds err"))
        } else {
            Ok(())
        }
    }
    fn poll_init_complete(&mut self) -> Result<bool, String> {
        if self.fail_stage == Some("init_complete") {
            return Err(String::from("init_complete err"));
        }
        if self.init_complete_after == 0 {
            Ok(true)
        } else {
            self.init_complete_after -= 1;
            Ok(false)
        }
    }
    fn finish_mvm(&mut self) -> Result<(), String> {
        if self.fail_stage == Some("finish_mvm") {
            Err(String::from("finish_mvm err"))
        } else {
            Ok(())
        }
    }
    fn on_failed(&mut self, err: String) {
        self.failed_err = Some(err);
    }
}

// --- 1. Bit-exact parity across all 10 modules ---

#[test]
fn parity_virtio_balloon_and_virtio_blk() {
    // 6 GiB guest RAM (crosses PCI MMIO hole into high RAM)
    let ram_bytes = 6usize * 1024 * 1024 * 1024;
    let protected = 128 * 1024 * 1024;
    let mut fast = BalloonTracker::new(ram_bytes, protected);
    let mut legacy = LegacyBalloonTracker::new(ram_bytes, protected);

    // Build mixed PFNs: protected low RAM, valid low chunk 80, partial chunk 81, high RAM chunk, OOB
    let low_chunk_pfn_start = (80 * PAGE_2M / PAGE_4K) as u32;
    let partial_chunk_pfn_start = (81 * PAGE_2M / PAGE_4K) as u32;
    let high_chunk_pfn_start = ((0x1_0000_0000u64 + 4 * PAGE_2M) / PAGE_4K) as u32;

    let mut batch1 = Vec::new();
    for i in 0..32u32 {
        batch1.push(i); // protected
    }
    for i in 0..512u32 {
        batch1.push(low_chunk_pfn_start + i);
    }
    // Duplicate PFN in already-reclaimed chunk
    batch1.push(low_chunk_pfn_start + 7);
    for i in 0..200u32 {
        batch1.push(partial_chunk_pfn_start + i);
    }
    for i in 0..512u32 {
        batch1.push(high_chunk_pfn_start + i);
    }
    batch1.push(u32::MAX); // OOB

    let mut fast_out = Vec::new();
    let mut legacy_out = Vec::new();
    fast.inflate_pfns(&batch1, &mut fast_out);
    legacy.inflate_pfns(&batch1, &mut legacy_out);
    assert_eq!(fast_out, legacy_out);
    assert_eq!(fast.reclaimed_2m_chunks(), legacy.reclaimed_2m_total);
    assert_eq!(fast.active_chunk_count(), 3);

    // Deflate chunk 80 completely, partial chunk 81 completely, and 1 page from high chunk
    let mut deflate_batch: Vec<u32> = (0..512).map(|i| low_chunk_pfn_start + i).collect();
    deflate_batch.extend((0..200).map(|i| partial_chunk_pfn_start + i));
    deflate_batch.push(high_chunk_pfn_start + 33);
    deflate_batch.push(u32::MAX);
    fast.deflate_pfns(&deflate_batch);
    legacy.deflate_pfns(&deflate_batch);
    assert_eq!(fast.active_chunk_count(), 1);

    // Re-inflate chunk 80 and the 1 deflated page of high chunk
    fast_out.clear();
    legacy_out.clear();
    let mut batch2: Vec<u32> = (0..512).map(|i| low_chunk_pfn_start + i).collect();
    batch2.push(high_chunk_pfn_start + 33);
    fast.inflate_pfns(&batch2, &mut fast_out);
    legacy.inflate_pfns(&batch2, &mut legacy_out);
    assert_eq!(fast_out, legacy_out);
    assert_eq!(fast.reclaimed_2m_chunks(), legacy.reclaimed_2m_total);

    // Free-page reporting across protected floor, MMIO hole, and high RAM
    let ranges = [
        (0u64, 200 * PAGE_2M),
        (0x7FE0_0000, 16 * PAGE_2M), // crosses low RAM end into MMIO hole
        (0xFFFF_F000, 16 * PAGE_2M), // crosses MMIO hole into high RAM
        (0x1_0000_0000 + 3 * PAGE_2M + 4096, 5 * PAGE_2M),
    ];
    for (gpa, len) in ranges {
        fast_out.clear();
        legacy_out.clear();
        fast.report_free_range(gpa, len, &mut fast_out);
        legacy.report_free_range(gpa, len, &mut legacy_out);
        assert_eq!(fast_out, legacy_out);
        assert_eq!(fast.reported_2m_chunks(), legacy.reported_2m_total);
        assert_eq!(fast.reclaimed_2m_chunks(), legacy.reclaimed_2m_total);
    }

    // VirtIO-Blk inline (1..=16) and heap-spill (17..=24) descriptor parity + reset reuse
    let disk = Disk {
        len: 64 * 1024 * 1024,
        writable: true,
    };
    let mut reused = Request::new(0, &[], disk, |_| None, |_, _| false);
    for count in [1usize, 4, 16, 17, 24] {
        let mut chain = Vec::with_capacity(count + 2);
        chain.push(Descriptor {
            addr: 0x1000,
            len: 16,
            writable: false,
        });
        for i in 0..count {
            chain.push(Descriptor {
                addr: 0x10_0000 + (i as u64) * 0x2000,
                len: 4096 * ((i % 3) as u32 + 1),
                writable: true,
            });
        }
        chain.push(Descriptor {
            addr: 0x2000,
            len: 1,
            writable: true,
        });
        let hdr = Header { kind: 0, sector: 8 };
        let req = Request::new(7, &chain, disk, |_| Some(hdr), |_, _| true);
        reused.reset(7, &chain, disk, |_| Some(hdr), |_, _| true);
        let leg = LegacyBlkRequest::new(&chain, disk, |_| Some(hdr), |_, _| true);

        let Step::Read { offset, len } = req.step().unwrap() else {
            panic!("expected read step");
        };
        assert_eq!(offset, leg.offset);
        assert_eq!(len, leg.total.min(cranos_runtime::virtio_blk::STEP));
        let fast_mem: Vec<_> = req.memory(len).collect();
        let mut visit_mem = Vec::new();
        req.visit_memory(len, |a, l| visit_mem.push((a, l)));
        let reuse_mem: Vec<_> = reused.memory(len).collect();
        let leg_mem: Vec<_> = leg.memory(len).collect();
        assert_eq!(fast_mem, leg_mem);
        assert_eq!(visit_mem, leg_mem);
        assert_eq!(reuse_mem, leg_mem);
        assert_eq!(req.status(), Some((0x2000, OK)));
        assert_eq!(reused.status(), Some((0x2000, OK)));
    }
    let mut pace = Pace::default();
    pace.start(100);
    assert!(pace.is_fast(200));
    pace.end(200);
    assert!(!pace.is_fast(200));
}

#[test]
fn parity_sealed_and_card_queue_and_model_load() {
    // --- sealed.rs bit-exact parity ---
    let main_bytes = [0x42u8; 32];
    let main_id = [0x11u8; 16];
    let mut main_copy = main_bytes;
    let main = MainKey {
        id: main_id,
        key: Key::take(&mut main_copy),
    };
    let save_key_bytes = [0x7Au8; 32];
    let wrap_nonce = [0x99u8; 12];
    let blocks: Vec<Block> = (0..32u32)
        .map(|i| Block {
            len: 4096 * (i + 1),
            sha256: [i as u8; 32],
        })
        .collect();
    let about = b"cran-snapshot-metadata-v1-parity-payload";

    // Test both stack AAD path (short name) and heap AAD fallback (> 131B name)
    let long_name = "long-snapshot-name-".repeat(12);
    for name in ["win11-base", long_name.as_str()] {
        let call_idx = Cell::new(0u8);
        let det_rng = |buf: &mut [u8]| -> Result<(), &'static str> {
            match call_idx.get() {
                0 => buf.copy_from_slice(&save_key_bytes),
                1 => buf.copy_from_slice(&wrap_nonce),
                _ => unreachable!(),
            }
            call_idx.set(call_idx.get() + 1);
            Ok(())
        };
        let save = Save::new(&main, &det_rng).unwrap();
        let head = save.finish(name, about, &blocks).unwrap();
        let legacy_head = legacy_sealed_finish(
            &main_bytes,
            main_id,
            &save_key_bytes,
            wrap_nonce,
            name,
            about,
            &blocks,
        );
        assert_eq!(head, legacy_head);
        assert_eq!(head_len(&head), Some(head.len()));
        assert_eq!(head_bytes(about.len(), blocks.len()), Some(head.len()));
        assert_eq!(key_id(&head), Some(main_id));

        let mut finish_buf = Vec::with_capacity(head.len());
        call_idx.set(0);
        let save2 = Save::new(&main, &det_rng).unwrap();
        save2
            .finish_into(name, about, &blocks, &mut finish_buf)
            .unwrap();
        assert_eq!(finish_buf, legacy_head);

        let opened = Sealed::open(name, &main, &head).unwrap();
        let mut scratch = SealedScratch::default();
        let opened_key = Sealed::open_into(name, &main, &head, &mut scratch).unwrap();
        let (leg_about, leg_blocks, leg_places) =
            legacy_sealed_open(&main_bytes, main_id, name, &head);
        assert_eq!(opened.about, leg_about);
        assert_eq!(opened.blocks, leg_blocks);
        assert_eq!(opened.places, leg_places);
        assert_eq!(scratch.about, leg_about);
        assert_eq!(scratch.blocks, leg_blocks);
        assert_eq!(scratch.places, leg_places);

        let mut ct1 = [0xABu8; 64];
        let mut ct2 = ct1;
        opened.key.crypt(5, 13, &mut ct1);
        opened_key.crypt(5, 13, &mut ct2);
        assert_eq!(ct1, ct2);
        opened_key.crypt(5, 13, &mut ct2);
        assert_eq!(ct2, [0xABu8; 64]);

        let (p_head, p_vec, p_total) = places(about.len(), blocks.iter().map(|b| b.len));
        let mut p_into = Vec::new();
        let (p_head2, p_total2) =
            places_into(about.len(), blocks.iter().map(|b| b.len), &mut p_into);
        assert_eq!((p_head, p_vec, p_total), (p_head2, p_into, p_total2));
    }

    // --- card_queue.rs bit-exact parity across unaligned page-crossing spans ---
    let mem_a = AlignedMem::new(QUEUE_BYTES, 4096);
    let mem_b = AlignedMem::new(QUEUE_BYTES, 4096);
    let sm_a = mem_a.shared_memory();
    let pages_b: Vec<u64> = (0..QUEUE_BYTES / 4096)
        .map(|i| mem_b.addr() + (i * 4096) as u64)
        .collect();
    let payload: Vec<u8> = (0..5000usize).map(|i| (i * 37 + 11) as u8).collect();
    for &(off, len) in &[
        (0usize, 1usize),
        (1, 3),
        (3, 17),
        (4093, 11),
        (4092, 4100),
        (4095, 4999),
        (8192, 4096),
    ] {
        let used = sm_a.enter().unwrap();
        assert!(used.write_bytes(off, &payload[..len]));
        legacy_card_write_bytes(&pages_b, off, &payload[..len]);
        let mut fast_rb = vec![0u8; len];
        let mut leg_rb = vec![0u8; len];
        assert!(used.read_bytes(off, &mut fast_rb));
        legacy_card_read_bytes(&pages_b, off, &mut leg_rb);
        assert_eq!(fast_rb, leg_rb);
        assert_eq!(fast_rb, payload[..len]);
        assert!(used.zero_bytes(off, len));
        assert!(used.read_bytes(off, &mut fast_rb));
        assert!(fast_rb.iter().all(|&b| b == 0));
    }

    // CardQueue single-enter submit & completion parity
    let q_mem = AlignedMem::new(QUEUE_BYTES, 4096);
    let q_sm = q_mem.shared_memory();
    let mut queue = CardQueue::new(q_sm.clone(), 0, 0x20_0000_0000).unwrap();
    let mut rings = 0u32;
    for i in 1..=16u32 {
        let num = queue.next_number();
        assert_eq!(num, i);
        assert_eq!(
            queue.submit(&[0xDEAD_0000 + i, i * 3], || rings += 1),
            Ok(true)
        );
        assert_eq!(queue.in_flight(), Ok(i));
    }
    assert_eq!(rings, 16);
    assert!(q_sm.enter().unwrap().write(0x2000, &[16]));
    assert_eq!(queue.in_flight(), Ok(0));
    assert_eq!(queue.has_ended(16), Ok(true));

    // --- model_load.rs bit-exact parity (pow2 and non-pow2 sectors + reset) ---
    let raw_extents = vec![
        DiskExtent {
            file_off: 40_000,
            disk_off: 120_000,
            len: 18_000,
            zero: false,
        },
        DiskExtent {
            file_off: 4_096,
            disk_off: 10_231,
            len: 25_000,
            zero: false,
        },
        DiskExtent {
            file_off: 30_000,
            disk_off: 0,
            len: 5_000,
            zero: true,
        },
        DiskExtent {
            file_off: 70_000,
            disk_off: 200_000,
            len: 0,
            zero: false,
        },
    ];
    let mut reusable = ExtentCursor::new(Vec::new(), 0, 1024, 512, 4096, 4096).unwrap();
    for &(sector, piece) in &[(512usize, 8192usize), (4096, 16384), (520, 4160)] {
        let mut fast_c =
            ExtentCursor::new(raw_extents.clone(), 65_000, 150_000, sector, piece, 4096).unwrap();
        let mut leg_c =
            LegacyExtentCursor::new(raw_extents.clone(), 65_000, 150_000, sector, piece, 4096)
                .unwrap();
        assert!(reusable.reset(&raw_extents, 65_000, 150_000, sector, piece, 4096));

        let mut fast_steps = Vec::new();
        while let Some(s) = fast_c.next_step() {
            fast_steps.push(s);
        }
        let mut leg_steps = Vec::new();
        while let Some(s) = leg_c.next_step() {
            leg_steps.push(s);
        }
        let mut reuse_steps = Vec::new();
        let visited = reusable.visit_steps(usize::MAX, |s| {
            reuse_steps.push(s);
            true
        });
        assert_eq!(visited, leg_steps.len());
        assert_eq!(fast_steps, leg_steps);
        assert_eq!(reuse_steps, leg_steps);
        assert!(fast_c.is_finished());
        assert!(reusable.is_finished());
    }
    let gsp = GspAutoStartInputs {
        elapsed_since_interactive_ns: 4_000_000_000,
        startup_done: true,
        has_supported_gpu: true,
        is_hypervisor: false,
        gsp_ready_or_initializing: false,
        user_unloaded: false,
        iommu_assigned_or_quarantined: false,
        gpu_service_or_direct_active: false,
        vr_active: false,
        model_loading: false,
        boot_autostart_gpu_pending: false,
        crash_mark_present: false,
    };
    assert_eq!(evaluate_gsp_autostart(&gsp), GspAutoStartDecision::Start);
    assert!(!UploadPriority::Foreground.should_yield(100, 99, true));
    assert!(UploadPriority::Background.should_yield(100, 99, false));
}

#[test]
fn parity_futex_guest_mem_ap_service_llm_worker_wifi() {
    // --- ap_service.rs exhaustive bitscan parity ---
    let masks = [
        0u64,
        1,
        u64::MAX,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        (1u64 << 63) | (1u64 << 1) | (1u64 << 17),
        0xFFFF_0000_FFFF_0000,
    ];
    for phys in [0usize, 1, 2, 8, 16, 32, 63, 64, 96] {
        for max_w in [0usize, 1, 4, 16, 64, 128] {
            for &mask in &masks {
                let fast = plan_sparse_parallel_workers(phys, max_w, mask);
                let leg = legacy_plan_sparse_parallel_workers(phys, max_w, mask);
                assert_eq!(fast, leg);
                let avail = count_available_ap_slots(phys, mask);
                let expected_workers = (1 + avail).min(max_w.clamp(1, phys.clamp(1, 64)));
                assert_eq!(fast.worker_count, expected_workers);
            }
        }
    }
    let packed = pack_slot_assignment(42, 3);
    assert_eq!(unpack_slot_assignment(packed), (42, 3));
    assert_eq!(resolve_slot_assignment(42, packed, 8), Some(3));
    assert_eq!(resolve_slot_assignment(43, packed, 8), None);

    let mb = ApBlkMailbox::new();
    assert!(mb.submit());
    assert!(mb.has_pending());
    assert!(mb.complete(true));
    assert!(mb.has_reply());
    assert_eq!(mb.poll_result(), Some(true));
    let gate = DedicatedApGate::new();
    assert!(gate.try_claim());
    assert!(gate.mark_ap_done());
    assert!(gate.begin_release());
    assert!(gate.acknowledge_handback());
    let rw = ReplyWait::new();
    assert!(rw.is_free(true));
    let hint = AtomicBool::new(true);
    assert!(look_at_devices(&hint, true, || false));
    assert!(!hint.load(Ordering::Acquire));

    // --- guest_mem.rs linear + sparse + split 4 KiB coalescing parity ---
    let f0 = AlignedMem::new(PAGE_2M as usize, PAGE_2M as usize);
    let f1 = AlignedMem::new(PAGE_2M as usize, PAGE_2M as usize);
    let p_alt = AlignedMem::new(PAGE_4K as usize, PAGE_4K as usize);
    let mem = GuestMemTable::sparse(4 * (PAGE_2M as usize));
    mem.set_chunk_hpa(0, f0.addr());
    mem.set_chunk_hpa(1, f1.addr());
    assert!(mem.split_chunk(0));
    // Replace page 1 of split chunk 0 with non-contiguous page `p_alt`
    mem.set_page_hpa(0, 1, p_alt.addr());

    let mut spans = Vec::new();
    assert!(mem.translate_all_into(2048, 3 * (PAGE_4K as usize), &mut spans));
    // Page 0 tail (2048B) -> p_alt (4096B) -> Page 2 (4096B) + Page 3 head (2048B) coalesced!
    assert_eq!(spans.len(), 3);
    assert_eq!(spans[0], (f0.addr() + 2048, 2048));
    assert_eq!(spans[1], (p_alt.addr(), 4096));
    assert_eq!(spans[2], (f0.addr() + 2 * PAGE_4K, 6144));

    let test_pat: Vec<u8> = (0..12288usize).map(|i| (i * 13 + 5) as u8).collect();
    assert!(unsafe { mem.write_bytes(2048, &test_pat) });
    let mut readback = vec![0u8; test_pat.len()];
    assert!(unsafe { mem.read_bytes(2048, &mut readback) });
    assert_eq!(readback, test_pat);
    assert_eq!(&p_alt.as_slice()[..4096], &test_pat[2048..6144]);
    assert!(unsafe { mem.zero_range(2048, test_pat.len()) });
    assert!(p_alt.as_slice().iter().all(|&b| b == 0));

    // Linear table parity
    let lin = GuestMemTable::linear(f0.addr(), PAGE_2M as usize);
    assert!(lin.translate_all_into(128, 1024, &mut spans));
    assert_eq!(spans, vec![(f0.addr() + 128, 1024)]);

    // --- llm_worker.rs const fn + TeamMailbox::try_take_job parity ---
    const C1: CpuWorkerPlan = choose_cpu_worker_budget(8, 6, true);
    const C2: CpuPoolBudget = choose_cpu_worker_budget_with_pool(8, 2, 12, true);
    assert_eq!(C1, CpuWorkerPlan::DedicatedAps { workers: 5 });
    assert_eq!(
        C2,
        CpuPoolBudget {
            workers: 7,
            reclaim_needed: 8
        }
    );

    let mailbox = Arc::new(TeamMailbox::new());
    let mut last = 0u64;
    assert_eq!(mailbox.try_take_job(&mut last), MailboxPoll::Idle);
    let seq = mailbox.submit_job();
    assert_eq!(mailbox.try_take_job(&mut last), MailboxPoll::Job(seq));
    assert!(!mailbox.is_job_done(seq));
    mailbox.complete_job(seq);
    assert!(mailbox.is_job_done(seq));
    mailbox.request_shutdown();
    assert_eq!(mailbox.try_take_job(&mut last), MailboxPoll::Shutdown);

    let barrier = Arc::new(TeamBarrier::new());
    let b2 = barrier.clone();
    let h = thread::spawn(move || b2.helper_loop(1));
    let sum = AtomicUsize::new(0);
    barrier.run_parallel(2, &|wid, total| {
        assert_eq!(total, 2);
        sum.fetch_add(wid + 1, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 3);
    barrier.finish();
    h.join().unwrap();

    // --- futex.rs Dekker concurrency + FIFO top-K wake parity ---
    let table = Arc::new(FutexTable::<32>::new());
    let word = Arc::new(AtomicU32::new(0));
    let start_epoch = Instant::now();
    let now_ns = move || start_epoch.elapsed().as_nanos() as u64;

    // 400 tight Dekker store-then-wake vs load-then-wait cycles (0 lost wakeups)
    for round in 0..400u32 {
        word.store(round, Ordering::SeqCst);
        let t_w = table.clone();
        let w_w = word.clone();
        let waiter = thread::spawn(move || {
            let ptr = (&*w_w as *const AtomicU32).cast::<u32>();
            unsafe { t_w.wait(ptr, round, None, 0, now_ns) }
        });
        if round % 3 == 0 {
            while table.waiting_on((&*word as *const AtomicU32).cast::<u32>()) == 0 {
                thread::yield_now();
            }
        }
        word.store(round + 1, Ordering::Release);
        let _ = table.wake((&*word as *const AtomicU32).cast::<u32>(), 1);
        assert_eq!(waiter.join().unwrap(), 0);
    }
    assert_eq!(table.active_waiters(), 0);

    // FIFO wake with count = 3 (hits single-pass top-16 stack sorter!)
    // Also pre-occupy & free slots 0..2 via another word so later waiters land at lower indices
    // than earlier waiters, exercising out-of-index-order top-K insertion shifts.
    let decoy_word = Arc::new(AtomicU32::new(1));
    let decoy_ptr = (&*decoy_word as *const AtomicU32).cast::<u32>();
    let mut decoy_handles = Vec::new();
    for k in 0..2usize {
        let t = table.clone();
        let w = decoy_word.clone();
        decoy_handles.push(thread::spawn(move || {
            let ptr = (&*w as *const AtomicU32).cast::<u32>();
            assert_eq!(unsafe { t.wait(ptr, 1, None, 0, || 0) }, 0);
        }));
        while table.waiting_on(decoy_ptr) <= k {
            thread::yield_now();
        }
    }

    let fifo_word = Arc::new(AtomicU32::new(7));
    let fifo_ptr = (&*fifo_word as *const AtomicU32).cast::<u32>();
    let woken_order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut handles = Vec::new();
    for id in 0..5usize {
        if id == 2 {
            // Free slots 0..2 so ids 2, 3 land at slots 0, 1 with higher seq than ids 0, 1!
            assert_eq!(table.wake(decoy_ptr, 2), 2);
            for dh in decoy_handles.drain(..) {
                dh.join().unwrap();
            }
        }
        let t = table.clone();
        let w = fifo_word.clone();
        let order = woken_order.clone();
        handles.push(thread::spawn(move || {
            let ptr = (&*w as *const AtomicU32).cast::<u32>();
            let rc = unsafe { t.wait(ptr, 7, None, 0, || 0) };
            assert_eq!(rc, 0);
            order.lock().unwrap().push(id);
        }));
        while table.waiting_on(fifo_ptr) <= id {
            thread::yield_now();
        }
    }
    assert_eq!(table.waiting_on(fifo_ptr), 5);
    assert_eq!(table.wake(fifo_ptr, 3), 3);
    while woken_order.lock().unwrap().len() < 3 {
        thread::yield_now();
    }
    let mut first3_sorted = woken_order.lock().unwrap().clone();
    first3_sorted.sort();
    assert_eq!(first3_sorted, vec![0, 1, 2]);
    assert_eq!(table.waiting_on(fifo_ptr), 2);
    assert_eq!(table.wake(fifo_ptr, 10), 2);
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(table.active_waiters(), 0);

    // --- wifi/init.rs stage_name, next_deadline_ns, is_ready parity ---
    let mut sched = WifiInitScheduler::new();
    let mut ops = MockWifiOps::happy();
    assert_eq!(sched.stage_name(), "firmware");
    assert_eq!(sched.next_deadline_ns(), None);
    assert!(!sched.is_done());
    assert!(!sched.is_ready());
    let mut now = 1_000_000u64;
    let mut saw_stages = Vec::new();
    while !sched.is_done() {
        let out = sched.step(now, true, &mut ops);
        let stage = sched.stage_name();
        if saw_stages.last().copied() != Some(stage) {
            saw_stages.push(stage);
        }
        match out {
            WifiInitOutcome::Waiting {
                earliest_deadline_ns,
            } => {
                assert_eq!(sched.next_deadline_ns(), earliest_deadline_ns);
                now += 1_000_000;
            }
            WifiInitOutcome::Progressed => {
                now += 100_000;
            }
            WifiInitOutcome::Done { ready } => {
                assert!(ready);
                assert!(sched.is_ready());
                assert_eq!(sched.stage_name(), "ready");
                assert_eq!(sched.next_deadline_ns(), None);
            }
        }
    }
    assert!(saw_stages.contains(&"initial_hw_ready"));
    assert!(saw_stages.contains(&"sw_reset_wait"));
    assert!(saw_stages.contains(&"wait_alive"));
    assert!(saw_stages.contains(&"wait_init_complete"));
    assert!(saw_stages.contains(&"ready"));
}

// --- 2. 600+ fail-closed adversarial probes (0 panics) ---

#[test]
fn adversarial_probes_600_plus_fail_closed() {
    let mut probes = 0usize;

    // 1. virtio_balloon (100 probes): overflow GPAs, huge/zero lengths, protected PFNs, OOB deflates
    let mut balloon = BalloonTracker::new(512 * 1024 * 1024, 64 * 1024 * 1024);
    let mut out_gpas = Vec::new();
    for i in 0..100u64 {
        out_gpas.clear();
        let bad_gpa = match i % 4 {
            0 => u64::MAX - i * 4096,
            1 => i * 4096,
            2 => 0x8000_0000 + i * PAGE_2M,
            _ => u64::MAX - PAGE_2M + 1,
        };
        let bad_len = match i % 3 {
            0 => PAGE_2M - 1,
            1 => u64::MAX,
            _ => PAGE_2M * 4,
        };
        balloon.report_free_range(bad_gpa, bad_len, &mut out_gpas);
        assert!(out_gpas.is_empty());
        balloon.inflate_pfns(&[u32::MAX - i as u32, i as u32], &mut out_gpas);
        assert!(out_gpas.is_empty());
        balloon.deflate_pfns(&[u32::MAX - i as u32, (0xF000_0000 + i) as u32]);
        probes += 1;
    }

    // 2. virtio_blk (80 probes): malformed chains, unaligned sectors, OOB disk, read-only writes
    let ro_disk = Disk {
        len: 4096,
        writable: false,
    };
    let rw_disk = Disk {
        len: 4096,
        writable: true,
    };
    for i in 0..80u32 {
        let chain = match i % 5 {
            0 => vec![],
            1 => vec![
                Descriptor {
                    addr: 0,
                    len: 15,
                    writable: false,
                },
                Descriptor {
                    addr: 16,
                    len: 1,
                    writable: true,
                },
            ],
            2 => vec![
                Descriptor {
                    addr: 0,
                    len: 16,
                    writable: false,
                },
                Descriptor {
                    addr: 64,
                    len: 513,
                    writable: true,
                },
                Descriptor {
                    addr: 1024,
                    len: 1,
                    writable: true,
                },
            ],
            3 => vec![
                Descriptor {
                    addr: 0,
                    len: 16,
                    writable: false,
                },
                Descriptor {
                    addr: 64,
                    len: 4096,
                    writable: false,
                },
                Descriptor {
                    addr: 1024,
                    len: 1,
                    writable: true,
                },
            ],
            _ => vec![
                Descriptor {
                    addr: 0,
                    len: 16,
                    writable: false,
                },
                Descriptor {
                    addr: 64,
                    len: 512,
                    writable: true,
                },
                Descriptor {
                    addr: 1024,
                    len: 0,
                    writable: true,
                },
            ],
        };
        let hdr = Header {
            kind: i % 10,
            sector: if i % 2 == 0 { u64::MAX } else { 100 },
        };
        let req = Request::new(
            i as u16,
            &chain,
            if i % 2 == 0 { ro_disk } else { rw_disk },
            |_| Some(hdr),
            |_, _| i % 3 != 0,
        );
        assert!(req.step().is_none());
        probes += 1;
    }

    // 3. sealed (80 probes): truncated, corrupted magic/tag/list/name/wrong key/overflow head_bytes
    let mut k1 = [0x11u8; 32];
    let mut k2 = [0x22u8; 32];
    let main1 = MainKey {
        id: [1u8; 16],
        key: Key::take(&mut k1),
    };
    let main2 = MainKey {
        id: [2u8; 16],
        key: Key::take(&mut k2),
    };
    let det_rng = |buf: &mut [u8]| -> Result<(), &'static str> {
        for (idx, b) in buf.iter_mut().enumerate() {
            *b = (idx as u8).wrapping_mul(29).wrapping_add(7);
        }
        Ok(())
    };
    let valid_head = Save::new(&main1, &det_rng)
        .unwrap()
        .finish(
            "good",
            b"meta",
            &[Block {
                len: 4096,
                sha256: [3u8; 32],
            }],
        )
        .unwrap();
    let mut scratch = SealedScratch::default();
    assert_eq!(head_bytes(usize::MAX, 1), None);
    assert_eq!(head_bytes(0, usize::MAX), None);
    for i in 0..80usize {
        if i == 0 {
            assert_eq!(
                Sealed::open_into("good", &main2, &valid_head, &mut scratch).err(),
                Some(Wrong::Key)
            );
        } else if i == 1 {
            assert_eq!(
                Sealed::open_into("wrong-name", &main1, &valid_head, &mut scratch).err(),
                Some(Wrong::Data)
            );
        } else if i < 20 {
            assert_eq!(
                Sealed::open_into("good", &main1, &valid_head[..i * 7], &mut scratch).err(),
                Some(Wrong::Data)
            );
        } else {
            let mut tampered = valid_head.clone();
            // Cover all authenticated bytes: 141-byte prefix/header/tag + 48-byte ciphertext list.
            let pos = (i * 19) % 189;
            tampered[pos] ^= 0x80;
            let res = Sealed::open_into("good", &main1, &tampered, &mut scratch);
            assert!(res.is_err());
        }
        assert!(scratch.about.is_empty() && scratch.blocks.is_empty());
        probes += 1;
    }

    // 4. card_queue (80 probes): unaligned/OOB SharedMemory & SharedUse, gone/wrong CardQueue
    let backing = AlignedMem::new(QUEUE_BYTES, 4096);
    let sm = backing.shared_memory();
    let used = sm.enter().unwrap();
    for i in 0..80usize {
        assert!(!used.write(1 + (i % 3), &[1, 2]));
        assert!(!used.read(QUEUE_BYTES - 2, &mut [0u32; 1]));
        assert!(!used.write_bytes(QUEUE_BYTES - 1, &[1, 2]));
        assert!(!used.read_bytes(usize::MAX - i, &mut [0u8; 4]));
        assert!(!used.zero_bytes(QUEUE_BYTES, 1 + i));
        probes += 1;
    }
    drop(used);
    let mut q = CardQueue::new(sm.clone(), 0, 0x1000_0000).unwrap();
    assert_eq!(q.submit(&[], || ()), Ok(false));
    assert_eq!(q.submit(&[0u32; 65], || ()), Ok(false));
    assert!(sm.enter().unwrap().write(0x2000, &[99])); // bogus completion ahead of sent=0
    assert_eq!(q.in_flight(), Err(QueueError::Wrong));

    // 5. model_load (80 probes): zero sector, piece < sector, overlapping extents, OOB disk_off
    let mut cursor = ExtentCursor::new(Vec::new(), 0, 4096, 512, 4096, 4096).unwrap();
    for i in 0..80u64 {
        let bad = match i % 4 {
            0 => cursor.reset(&[], 4096, 4096, 0, 4096, 4096),
            1 => cursor.reset(&[], 4096, 4096, 4096, 2048, 4096),
            2 => cursor.reset(
                &[
                    DiskExtent {
                        file_off: 0,
                        disk_off: 0,
                        len: 4096,
                        zero: false,
                    },
                    DiskExtent {
                        file_off: 2048,
                        disk_off: 4096,
                        len: 4096,
                        zero: false,
                    },
                ],
                8192,
                16384,
                512,
                4096,
                4096,
            ),
            _ => cursor.reset(
                &[DiskExtent {
                    file_off: 0,
                    disk_off: u64::MAX - i,
                    len: 4096,
                    zero: false,
                }],
                4096,
                4096,
                512,
                4096,
                4096,
            ),
        };
        assert!(!bad);
        assert!(cursor.next_step().is_none());
        probes += 1;
    }

    // 6. futex (80 probes): null/unaligned ptrs, invalid flags, negative/overflow timespecs, negative count
    let ft = FutexTable::<8>::new();
    let valid_word = AtomicU32::new(1);
    let valid_ptr = (&valid_word as *const AtomicU32).cast::<u32>();
    for i in 0..80i32 {
        let rc = match i % 5 {
            0 => unsafe { ft.wait(core::ptr::null(), 1, None, 0, || 0) },
            1 => unsafe { ft.wait((1usize + (i as usize % 3)) as *const u32, 1, None, 0, || 0) },
            2 => unsafe { ft.wait(valid_ptr, 1, None, 0x2 | (i as u32), || 0) },
            3 => unsafe {
                ft.wait(
                    valid_ptr,
                    1,
                    Some(Timespec {
                        tv_sec: -1,
                        tv_nsec: 0,
                    }),
                    FUTEX_RELATIVE_TIMEOUT,
                    || 0,
                )
            },
            _ => ft.wake(valid_ptr, -(i + 1)),
        };
        assert_eq!(rc, -EINVAL);
        probes += 1;
    }
    let mock_clock = Cell::new(100u64);
    let timed = unsafe {
        ft.wait(
            valid_ptr,
            1,
            Some(Timespec {
                tv_sec: 0,
                tv_nsec: 2,
            }),
            FUTEX_RELATIVE_TIMEOUT,
            || {
                let t = mock_clock.get();
                mock_clock.set(t + 1);
                t
            },
        )
    };
    assert_eq!(timed, -ETIMEDOUT);
    assert_eq!(ft.active_waiters(), 0);

    // 7. guest_mem (80 probes): unbacked ranges, overflow GPA, PCI hole, split/clear failure
    let gmem = GuestMemTable::sparse(4 * (PAGE_2M as usize));
    let mut spans = Vec::new();
    for i in 0..80u64 {
        let gpa = match i % 4 {
            0 => u64::MAX - i,
            1 => 0x8000_0000 + i * 4096,
            2 => i * 4096,
            _ => 8 * PAGE_2M + i,
        };
        assert!(!gmem.translate_all_into(gpa, 4096, &mut spans));
        assert!(spans.is_empty());
        assert!(!gmem.is_range_backed(gpa, 4096));
        probes += 1;
    }

    // 8. ap_service + llm_worker + wifi/init (120 probes): edge counts, invalid state transitions, failure stages
    for i in 0..60usize {
        let plan = plan_sparse_parallel_workers(i * 3, i, u64::MAX);
        assert_eq!(plan.worker_count, 1);
        assert_eq!(plan.ap_slot_mask, 0);
        let b = choose_cpu_worker_budget(i, 0, i % 2 == 0);
        assert_eq!(b, CpuWorkerPlan::SharedWithDesktop { prefill_batch: 1 });
        let bp = choose_cpu_worker_budget_with_pool(i, 0, 0, true);
        assert_eq!(
            bp,
            CpuPoolBudget {
                workers: 0,
                reclaim_needed: 0
            }
        );
        probes += 1;
    }
    let fail_stages = [
        "firmware",
        "sw_reset",
        "fw_load",
        "alive",
        "init_cmds",
        "init_complete",
        "finish_mvm",
    ];
    for i in 0..60usize {
        let mut sched = WifiInitScheduler::new();
        let mut ops = MockWifiOps {
            fw_ticks: 0,
            defer_until_ready: i % 2 == 0,
            hw_ready_after: if i % 10 == 0 { 255 } else { 0 },
            alive_after: if i % 10 == 1 { 255 } else { 0 },
            init_complete_after: if i % 10 == 2 { 255 } else { 0 },
            fail_stage: if i % 10 >= 3 {
                Some(fail_stages[i % fail_stages.len()])
            } else {
                None
            },
            failed_err: None,
        };
        let mut now = 0u64;
        for step_idx in 0..80 {
            let out = sched.step(now, step_idx >= 2, &mut ops);
            match out {
                WifiInitOutcome::Waiting {
                    earliest_deadline_ns,
                } => {
                    now = earliest_deadline_ns.unwrap_or(now)
                        + HW_READY_TIMEOUT_NS
                        + PREPARE_PWR_MGMT_DELAY_NS
                        + PREPARE_ATTEMPT_TIMEOUT_NS
                        + PREPARE_RETRY_DELAY_NS
                        + SW_RESET_DELAY_NS
                        + ALIVE_TIMEOUT_NS
                        + INIT_COMPLETE_TIMEOUT_NS;
                }
                WifiInitOutcome::Progressed => now += 1,
                WifiInitOutcome::Done { ready } => {
                    assert!(!ready);
                    assert_eq!(sched.stage_name(), "failed");
                    assert!(!sched.is_ready());
                    assert!(ops.failed_err.is_some());
                    break;
                }
            }
        }
        assert!(sched.is_done());
        let _ = PREPARE_MAX_ATTEMPTS;
        probes += 1;
    }

    assert!(
        probes >= 660,
        "expected >= 600 adversarial probes, ran {probes}"
    );
}

// --- 3. Race-free thread-local (0, 0, 0) steady-state allocation canary over 15,000+ ops ---

#[test]
fn zero_alloc_steady_state_canary_all_10_modules() {
    // Warm up every reusable structure once before enabling thread-local tracking.
    let mut balloon = BalloonTracker::new(512 * 1024 * 1024, 64 * 1024 * 1024);
    let pfns: Vec<u32> = (0..512u32)
        .map(|i| ((40 * PAGE_2M / PAGE_4K) as u32) + i)
        .collect();
    balloon.visit_inflate_pfns(&pfns, |_| {});
    balloon.deflate_pfns(&pfns);

    let disk = Disk {
        len: 64 * 1024 * 1024,
        writable: true,
    };
    let chain = [
        Descriptor {
            addr: 0x1000,
            len: 16,
            writable: false,
        },
        Descriptor {
            addr: 0x20_0000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_4000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_8000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_C000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x3000,
            len: 1,
            writable: true,
        },
    ];
    let hdr = Header { kind: 0, sector: 4 };
    let mut blk_req = Request::new(1, &chain, disk, |_| Some(hdr), |_, _| true);

    let mut mk = [0x33u8; 32];
    let main = MainKey {
        id: [0x55u8; 16],
        key: Key::take(&mut mk),
    };
    let mut sk = [0x77u8; 32];
    let sub = Key::take(&mut sk);
    let det_rng = |buf: &mut [u8]| -> Result<(), &'static str> {
        buf.fill(0x5A);
        Ok(())
    };
    let blocks = [Block {
        len: 4096,
        sha256: [9u8; 32],
    }; 8];
    let head = Save::new(&main, &det_rng)
        .unwrap()
        .finish("snap-canary", b"canary-about", &blocks)
        .unwrap();
    let mut sealed_scratch = SealedScratch::default();
    let _ = Sealed::open_into("snap-canary", &main, &head, &mut sealed_scratch).unwrap();
    let mut places_buf = Vec::with_capacity(blocks.len());

    let q_mem = AlignedMem::new(QUEUE_BYTES, 4096);
    let q_sm = q_mem.shared_memory();
    let mut queue = CardQueue::new(q_sm.clone(), 0, 0x20_0000_0000).unwrap();
    let mut card_buf = [0x5Au8; 512];

    let extents = [
        DiskExtent {
            file_off: 0,
            disk_off: 4096,
            len: 16384,
            zero: false,
        },
        DiskExtent {
            file_off: 20480,
            disk_off: 32768,
            len: 16384,
            zero: false,
        },
    ];
    let mut cursor =
        ExtentCursor::new(extents.to_vec(), 40960, 1024 * 1024, 512, 8192, 4096).unwrap();

    let futex = FutexTable::<64>::new();
    let futex_word = AtomicU32::new(1);
    let futex_ptr = (&futex_word as *const AtomicU32).cast::<u32>();

    let f0 = AlignedMem::new(PAGE_2M as usize, PAGE_2M as usize);
    let gmem = GuestMemTable::sparse(4 * (PAGE_2M as usize));
    gmem.set_chunk_hpa(0, f0.addr());
    assert!(gmem.split_chunk(0));
    let mut gmem_spans = Vec::with_capacity(8);

    let mb = TeamMailbox::new();
    let mut wifi = WifiInitScheduler::new();
    let mut wifi_ops = MockWifiOps {
        fw_ticks: 0,
        defer_until_ready: true,
        hw_ready_after: 1,
        alive_after: 1,
        init_complete_after: 1,
        fail_stage: None,
        failed_err: None,
    };

    let (checksum, allocs) = measure_allocs(|| {
        let mut acc = 0u64;
        // 1. Balloon (500 cycles * 4 ops + 1,000 free reports)
        for _ in 0..100 {
            balloon.visit_inflate_pfns(&pfns, |g| acc = acc.wrapping_add(g));
            balloon.deflate_pfns(&pfns);
        }
        for i in 0..1_000u64 {
            balloon.visit_free_range(40 * PAGE_2M + (i % 4) * PAGE_2M, 2 * PAGE_2M, |g| {
                acc = acc.wrapping_add(g);
            });
        }
        // 2. VirtIO-Blk (2,000 requests)
        for i in 0..2_000u16 {
            blk_req.reset(i, &chain, disk, |_| Some(hdr), |_, _| true);
            blk_req.visit_memory(16384, |a, l| acc = acc.wrapping_add(a + l as u64));
        }
        // 3. Sealed (1,000 wrap/unwrap/places_into/open_into)
        for i in 0..500u64 {
            let nonce = [i as u8; 12];
            let w = main.key.wrap(&sub, &nonce, &[b"CranOS key", &main.id]);
            let u = main
                .key
                .unwrap(&w, &nonce, &[b"CranOS key", &main.id])
                .unwrap();
            acc = acc.wrapping_add(u64::from(w[0]));
            drop(u);
            let (_, total) = places_into(12, blocks.iter().map(|b| b.len), &mut places_buf);
            let sk2 = Sealed::open_into("snap-canary", &main, &head, &mut sealed_scratch).unwrap();
            sk2.crypt(i, 0, &mut card_buf[..64]);
            acc = acc.wrapping_add(total + sealed_scratch.about.len() as u64);
        }
        // 4. CardQueue (2,000 submits + byte spans)
        let mut seq = 0u32;
        for _ in 0..2_000 {
            let used = q_sm.enter().unwrap();
            let _ = used.write_bytes(4093, &card_buf);
            let _ = used.read_bytes(4093, &mut card_buf);
            drop(used);
            if queue.submit(&[1, 2, 3, 4], || ()).unwrap() {
                seq = seq.wrapping_add(1);
                if seq.is_multiple_of(SLOTS / 2) {
                    let _ = q_sm.enter().unwrap().write(0x2000, &[seq]);
                }
            }
        }
        // 5. Model load (2,000 resets + step visits)
        for _ in 0..2_000 {
            assert!(cursor.reset(&extents, 40960, 1024 * 1024, 512, 8192, 4096));
            acc = acc.wrapping_add(cursor.visit_steps(16, |_| true) as u64);
        }
        // 6. Futex (3,000 lock-free wakes & mismatched waits)
        for _ in 0..3_000 {
            acc = acc.wrapping_add(futex.wake(futex_ptr, 1) as u64);
            acc = acc.wrapping_add(unsafe { futex.wait(futex_ptr, 99, None, 0, || 0) } as u64);
        }
        // 7. GuestMemTable (2,000 coalesced split-chunk translations)
        for _ in 0..2_000 {
            assert!(gmem.translate_all_into(4096, 64 * 4096, &mut gmem_spans));
            acc = acc.wrapping_add(gmem_spans[0].1 as u64);
        }
        // 8. AP service (2,000 sparse plans)
        for i in 0..2_000u64 {
            let p = plan_sparse_parallel_workers(32, 8, (i << 1) | 0x0F0F_0000);
            acc = acc.wrapping_add(p.ap_slot_mask);
        }
        // 9. LLM worker (2,000 mailbox polls + budgets)
        let mut last = 0u64;
        for i in 0..2_000u64 {
            let s = mb.submit_job();
            if let MailboxPoll::Job(got) = mb.try_take_job(&mut last) {
                mb.complete_job(got);
                acc = acc.wrapping_add(s + got);
            }
            let b = choose_cpu_worker_budget_with_pool(8, (i as usize) % 12, 12, true);
            acc = acc.wrapping_add(b.workers as u64);
        }
        // 10. WifiInitScheduler (1,000 waiting polls + telemetry queries)
        for t in 0..1_000u64 {
            let _ = wifi.step(t, false, &mut wifi_ops);
            acc = acc.wrapping_add(wifi.stage_name().len() as u64);
            acc = acc.wrapping_add(wifi.next_deadline_ns().unwrap_or(0));
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocs across 15,000+ ops, got {allocs:?}"
    );
}

// --- 4. Paired --release ABAB benchmarks across 5 workloads covering all 10 modules ---

type AbabStats = (Duration, Duration, AllocCounts, AllocCounts);

fn run_abab<FA, FB>(name: &str, mut bench_a: FA, mut bench_b: FB) -> AbabStats
where
    FA: FnMut() -> u64,
    FB: FnMut() -> u64,
{
    // Warm both sides once
    let ref_a = bench_a();
    let ref_b = bench_b();
    assert_eq!(
        ref_a, ref_b,
        "{name}: A/B checksum mismatch ({ref_a} != {ref_b})"
    );

    let mut a_best = Duration::MAX;
    let mut b_best = Duration::MAX;
    let mut a_alloc = (0, 0, 0);
    let mut b_alloc = (0, 0, 0);
    for round in 0..2 {
        let t0 = Instant::now();
        let (ca, aa) = measure_allocs(&mut bench_a);
        let da = t0.elapsed();
        let t1 = Instant::now();
        let (cb, ab) = measure_allocs(&mut bench_b);
        let db = t1.elapsed();
        assert_eq!(ca, cb, "{name}: round {round} mismatch");
        if da < a_best {
            a_best = da;
            a_alloc = aa;
        }
        if db < b_best {
            b_best = db;
            b_alloc = ab;
        }
    }
    let speedup = a_best.as_secs_f64() / b_best.as_secs_f64().max(1e-9);
    eprintln!(
        "[ABAB] {name:<46} A={:>8.3}ms ({:>6} allocs, {:>8} B)  B={:>8.3}ms ({:>6} allocs, {:>8} B)  speedup={speedup:.2}x",
        a_best.as_secs_f64() * 1e3,
        a_alloc.0 + a_alloc.1,
        a_alloc.2,
        b_best.as_secs_f64() * 1e3,
        b_alloc.0 + b_alloc.1,
        b_alloc.2,
    );
    (a_best, b_best, a_alloc, b_alloc)
}

#[test]
fn abab_hotpath_benchmarks_all_10_modules() {
    let iters_scale = if cfg!(debug_assertions) { 1 } else { 10 };

    // Workload 1: virtio_balloon (BTreeMap vs flat slot-pool + 1-entry hot chunk cache)
    let mut leg_b = LegacyBalloonTracker::new(512 * 1024 * 1024, 64 * 1024 * 1024);
    let mut opt_b = BalloonTracker::new(512 * 1024 * 1024, 64 * 1024 * 1024);
    let mut pfn_batches = Vec::new();
    for c in 0..16u32 {
        let base = ((40 + u64::from(c)) * PAGE_2M / PAGE_4K) as u32;
        pfn_batches.push((0..512u32).map(|p| base + p).collect::<Vec<u32>>());
    }
    let mut leg_out = Vec::with_capacity(16);
    // Warm up flat slot pool once
    for b in &pfn_batches {
        opt_b.visit_inflate_pfns(b, |_| {});
        opt_b.deflate_pfns(b);
    }
    let (_, _, _, b1_alloc) = run_abab(
        "1_virtio_balloon_inflate_deflate",
        || {
            let mut acc = 0u64;
            for _ in 0..(4 * iters_scale) {
                for batch in &pfn_batches {
                    leg_out.clear();
                    leg_b.inflate_pfns(black_box(batch), &mut leg_out);
                    for &g in &leg_out {
                        acc = acc.wrapping_add(g);
                    }
                    leg_b.deflate_pfns(black_box(batch));
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..(4 * iters_scale) {
                for batch in &pfn_batches {
                    opt_b.visit_inflate_pfns(black_box(batch), |g| acc = acc.wrapping_add(g));
                    opt_b.deflate_pfns(black_box(batch));
                }
            }
            acc
        },
    );
    assert_eq!(b1_alloc, (0, 0, 0));

    // Workload 2: virtio_blk (Vec::to_vec per request vs inline-16 DescriptorList + visit_memory)
    let disk = Disk {
        len: 64 * 1024 * 1024,
        writable: true,
    };
    let chain = [
        Descriptor {
            addr: 0x1000,
            len: 16,
            writable: false,
        },
        Descriptor {
            addr: 0x20_0000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_2000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_4000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_6000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_8000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_A000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_C000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x20_E000,
            len: 4096,
            writable: true,
        },
        Descriptor {
            addr: 0x3000,
            len: 1,
            writable: true,
        },
    ];
    let hdr = Header {
        kind: 0,
        sector: 16,
    };
    let (_, _, _, b2_alloc) = run_abab(
        "2_virtio_blk_inline_desc_and_memory",
        || {
            let mut acc = 0u64;
            for _ in 0..(4_000 * iters_scale) {
                let req =
                    LegacyBlkRequest::new(black_box(&chain), disk, |_| Some(hdr), |_, _| true);
                for (a, l) in req.memory(16384) {
                    acc = acc.wrapping_add(a ^ l as u64);
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..(4_000 * iters_scale) {
                let req = Request::new(1, black_box(&chain), disk, |_| Some(hdr), |_, _| true);
                req.visit_memory(16384, |a, l| acc = acc.wrapping_add(a ^ l as u64));
            }
            acc
        },
    );
    assert_eq!(b2_alloc, (0, 0, 0));

    // Workload 3: sealed (concat/alloc finish+open vs stack-AAD wrap/unwrap + places_into + open_into)
    let main_raw = [0x44u8; 32];
    let main_id = [0x22u8; 16];
    let mut mk = main_raw;
    let main = MainKey {
        id: main_id,
        key: Key::take(&mut mk),
    };
    let sub_raw = [0x88u8; 32];
    let mut sk = sub_raw;
    let sub = Key::take(&mut sk);
    let blocks: Vec<Block> = (0..16u32)
        .map(|i| Block {
            len: 4096 * (i + 1),
            sha256: [i as u8; 32],
        })
        .collect();
    let head_bytes_data = legacy_sealed_finish(
        &main_raw,
        main_id,
        &sub_raw,
        [0x33u8; 12],
        "win11-base",
        b"about-payload-32-bytes-long-0000",
        &blocks,
    );
    let mut sealed_scratch = SealedScratch::default();
    let _ = Sealed::open_into("win11-base", &main, &head_bytes_data, &mut sealed_scratch).unwrap();
    let mut places_buf = Vec::with_capacity(blocks.len());
    let (_, _, _, b3_alloc) = run_abab(
        "3_sealed_stack_aad_open_and_places",
        || {
            let mut acc = 0u64;
            for i in 0..(200 * iters_scale) {
                let nonce = [i as u8; 12];
                let w = legacy_sealed_wrap(&main_raw, &sub_raw, &nonce, &[b"CranOS key", &main_id]);
                let (about, blks, pl) = legacy_sealed_open(
                    &main_raw,
                    main_id,
                    "win11-base",
                    black_box(&head_bytes_data),
                );
                let (_, pl2, tot) = places(about.len(), blks.iter().map(|b| b.len));
                acc = acc.wrapping_add(u64::from(w[0]) + pl[0] + pl2[0] + tot);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for i in 0..(200 * iters_scale) {
                let nonce = [i as u8; 12];
                let w = main.key.wrap(&sub, &nonce, &[b"CranOS key", &main.id]);
                let _k = Sealed::open_into(
                    "win11-base",
                    &main,
                    black_box(&head_bytes_data),
                    &mut sealed_scratch,
                )
                .unwrap();
                let (_, tot) = places_into(
                    sealed_scratch.about.len(),
                    sealed_scratch.blocks.iter().map(|b| b.len),
                    &mut places_buf,
                );
                acc = acc
                    .wrapping_add(u64::from(w[0]) + sealed_scratch.places[0] + places_buf[0] + tot);
            }
            acc
        },
    );
    assert_eq!(b3_alloc, (0, 0, 0));

    // Workload 4: card_queue page-span I/O + model_load ExtentCursor::reset
    let cq_mem = AlignedMem::new(QUEUE_BYTES, 4096);
    let cq_sm = cq_mem.shared_memory();
    let cq_pages: Vec<u64> = (0..QUEUE_BYTES / 4096)
        .map(|i| cq_mem.addr() + (i * 4096) as u64)
        .collect();
    let src_bytes = vec![0x5Au8; 8192];
    let mut dst_bytes_a = vec![0u8; 8192];
    let mut dst_bytes_b = vec![0u8; 8192];
    let model_extents = vec![
        DiskExtent {
            file_off: 0,
            disk_off: 4096,
            len: 65536,
            zero: false,
        },
        DiskExtent {
            file_off: 81920,
            disk_off: 131072,
            len: 65536,
            zero: false,
        },
        DiskExtent {
            file_off: 163840,
            disk_off: 262144,
            len: 65536,
            zero: false,
        },
    ];
    let mut opt_cursor =
        ExtentCursor::new(model_extents.clone(), 245760, 1024 * 1024, 512, 8192, 8192).unwrap();
    let (_, _, _, b4_alloc) = run_abab(
        "4_card_queue_spans_and_model_load_cursor",
        || {
            let mut acc = 0u64;
            for _ in 0..(400 * iters_scale) {
                legacy_card_write_bytes(&cq_pages, 4093, black_box(&src_bytes));
                legacy_card_read_bytes(&cq_pages, 4093, &mut dst_bytes_a);
                acc = acc.wrapping_add(u64::from(dst_bytes_a[0]) + u64::from(dst_bytes_a[8191]));
                let mut lc = LegacyExtentCursor::new(
                    model_extents.clone(),
                    245760,
                    1024 * 1024,
                    512,
                    8192,
                    8192,
                )
                .unwrap();
                while let Some(step) = lc.next_step() {
                    let (StreamStep::Read { copy_len, .. }
                    | StreamStep::Zero { len: copy_len, .. }) = step;
                    acc = acc.wrapping_add(copy_len as u64);
                }
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let used = cq_sm.enter().unwrap();
            for _ in 0..(400 * iters_scale) {
                let _ = used.write_bytes(4093, black_box(&src_bytes));
                let _ = used.read_bytes(4093, &mut dst_bytes_b);
                acc = acc.wrapping_add(u64::from(dst_bytes_b[0]) + u64::from(dst_bytes_b[8191]));
                assert!(opt_cursor.reset(&model_extents, 245760, 1024 * 1024, 512, 8192, 8192));
                opt_cursor.visit_steps(usize::MAX, |step| {
                    let (StreamStep::Read { copy_len, .. }
                    | StreamStep::Zero { len: copy_len, .. }) = step;
                    acc = acc.wrapping_add(copy_len as u64);
                    true
                });
            }
            acc
        },
    );
    assert_eq!(b4_alloc, (0, 0, 0));

    // Workload 5: futex lock-free wake + ap_service bitscan + guest_mem split-chunk coalescing + llm_worker + wifi/init
    let leg_futex = LegacyFutexSpin::<128>::new();
    let opt_futex = FutexTable::<128>::new();
    let fw = AtomicU32::new(1);
    let fptr = (&fw as *const AtomicU32).cast::<u32>();
    let gm_frame = AlignedMem::new(PAGE_2M as usize, PAGE_2M as usize);
    let gm = GuestMemTable::sparse(4 * (PAGE_2M as usize));
    gm.set_chunk_hpa(0, gm_frame.addr());
    assert!(gm.split_chunk(0));
    let mb = TeamMailbox::new();
    let wifi = WifiInitScheduler::new();

    let (_, _, _, b5_alloc) = run_abab(
        "5_futex_ap_gmem_llm_wifi_combined",
        || {
            let mut acc = 0u64;
            for i in 0..(2_000 * iters_scale) {
                acc = acc.wrapping_add(leg_futex.wake_empty() as u64);
                let mask = 0x0FFF_FFFF_FFFF_FFFEu64 ^ ((i as u64 & 1) << 40);
                let plan = legacy_plan_sparse_parallel_workers(64, 4, black_box(mask));
                acc = acc.wrapping_add(plan.ap_slot_mask);
                // Legacy per-page translate_chunk loop over 32 contiguous split 4 KiB pages
                let mut gpa = 0u64;
                let mut rem = 32 * (PAGE_4K as usize);
                let mut first_hpa = 0u64;
                let mut total_span = 0usize;
                while rem > 0 {
                    let (hpa, avail) = gm.translate_chunk(gpa, rem).unwrap();
                    if total_span == 0 {
                        first_hpa = hpa;
                    }
                    total_span += avail;
                    gpa += avail as u64;
                    rem -= avail;
                }
                acc = acc.wrapping_add(first_hpa + total_span as u64);
                let b = choose_cpu_worker_budget_with_pool(8, i % 16, 16, true);
                acc = acc.wrapping_add(b.workers as u64 + u64::from(wifi.is_done()));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            let mut last_seq = 0u64;
            for i in 0..(2_000 * iters_scale) {
                acc = acc.wrapping_add(opt_futex.wake(fptr, 1) as u64);
                let mask = 0x0FFF_FFFF_FFFF_FFFEu64 ^ ((i as u64 & 1) << 40);
                let plan = plan_sparse_parallel_workers(64, 4, black_box(mask));
                acc = acc.wrapping_add(plan.ap_slot_mask);
                // Optimized coalesced visit_translated over 32 contiguous split 4 KiB pages
                let mut total_span = 0usize;
                let mut first_hpa = 0u64;
                assert!(
                    gm.visit_translated(0, 32 * (PAGE_4K as usize), |hpa, avail| {
                        if total_span == 0 {
                            first_hpa = hpa;
                        }
                        total_span += avail;
                        true
                    })
                );
                acc = acc.wrapping_add(first_hpa + total_span as u64);
                let _ = black_box((mb.try_take_job(&mut last_seq), wifi.stage_name()));
                let b = choose_cpu_worker_budget_with_pool(8, i % 16, 16, true);
                acc = acc.wrapping_add(b.workers as u64 + u64::from(wifi.is_done()));
            }
            acc
        },
    );
    assert_eq!(b5_alloc, (0, 0, 0));
}
