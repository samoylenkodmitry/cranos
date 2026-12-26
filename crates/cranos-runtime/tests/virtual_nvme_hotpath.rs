use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use cranos_runtime::virtual_nvme::{
    COW_PAGE_BYTES, CowBudget, CowOverlay, FrozenCowLayer, LayeredCowOverlay,
    NVME_MAX_TRANSFER_BYTES, NVME_SECTOR_BYTES, NvmeBackend, NvmeGuestMem, VirtualNvme,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

// Counts heap allocations initiated on the thread running the hot-path verification loop.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn measure_no_alloc<R>(f: impl FnOnce() -> R) -> R {
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNT_HOT_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    COUNT_HOT_ALLOCS.with(|flag| flag.set(false));
    let allocs = HOT_ALLOC_CALLS.load(Ordering::SeqCst);
    let reallocs = HOT_REALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = HOT_ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected zero heap allocations in hot loop, observed allocs={allocs} reallocs={reallocs} bytes={bytes}"
    );
    out
}

struct BenchMem {
    bytes: Vec<u8>,
    deny_read: core::ops::Range<u64>,
    deny_write: core::ops::Range<u64>,
}

impl BenchMem {
    fn new(size: usize) -> Self {
        Self {
            bytes: vec![0xA5u8; size],
            deny_read: 0..0,
            deny_write: 0..0,
        }
    }
}

impl NvmeGuestMem for BenchMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let end = gpa.saturating_add(dst.len() as u64);
        if self.deny_read.start < end && gpa < self.deny_read.end {
            return false;
        }
        let off = gpa as usize;
        if off
            .checked_add(dst.len())
            .is_none_or(|e| e > self.bytes.len())
        {
            return false;
        }
        dst.copy_from_slice(&self.bytes[off..off + dst.len()]);
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let end = gpa.saturating_add(src.len() as u64);
        if self.deny_write.start < end && gpa < self.deny_write.end {
            return false;
        }
        let off = gpa as usize;
        if off
            .checked_add(src.len())
            .is_none_or(|e| e > self.bytes.len())
        {
            return false;
        }
        self.bytes[off..off + src.len()].copy_from_slice(src);
        true
    }
}

struct BenchDisk {
    bytes: Vec<u8>,
    dealloc_calls: u64,
    write_calls: u64,
    fail_reads: bool,
    fail_writes: bool,
    fail_dealloc_at: Option<u64>,
}

impl BenchDisk {
    fn new(size: usize) -> Self {
        let mut bytes = vec![0u8; size];
        for (i, chunk) in bytes.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            chunk[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        }
        Self {
            bytes,
            dealloc_calls: 0,
            write_calls: 0,
            fail_reads: false,
            fail_writes: false,
            fail_dealloc_at: None,
        }
    }
}

impl NvmeBackend for BenchDisk {
    fn total_sectors(&self) -> u64 {
        (self.bytes.len() as u64) / NVME_SECTOR_BYTES
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        if self.fail_reads {
            return false;
        }
        let off = (lba as usize).saturating_mul(NVME_SECTOR_BYTES as usize);
        if off
            .checked_add(dst.len())
            .is_none_or(|e| e > self.bytes.len())
        {
            return false;
        }
        dst.copy_from_slice(&self.bytes[off..off + dst.len()]);
        true
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        if self.fail_writes {
            return false;
        }
        let off = (lba as usize).saturating_mul(NVME_SECTOR_BYTES as usize);
        if off
            .checked_add(src.len())
            .is_none_or(|e| e > self.bytes.len())
        {
            return false;
        }
        self.write_calls = self.write_calls.saturating_add(1);
        self.bytes[off..off + src.len()].copy_from_slice(src);
        true
    }

    fn deallocate_ns_sectors(&mut self, _nsid: u32, _lba: u64, _sector_count: u32) -> bool {
        if self.fail_dealloc_at == Some(self.dealloc_calls) {
            return false;
        }
        self.dealloc_calls = self.dealloc_calls.saturating_add(1);
        true
    }
}

const ASQ_GPA: u64 = 0x1000;
const ACQ_GPA: u64 = 0x2000;
const IO_CQ_GPA: u64 = 0x3000;
const IO_SQ_GPA: u64 = 0x4000;
const PRP_LIST_GPA: u64 = 0x5000;
const PRP_LIST_128K_GPA: u64 = 0x5800;
const TRIM_BUF_GPA: u64 = 0x6000;
const ADMIN_DST_GPA: u64 = 0x7000;
const DATA_GPA_BASE: u64 = 0x10000;
const QUEUE_ENTRIES: u16 = 64;

fn setup_nvme_controller(nvme: &mut VirtualNvme, mem: &mut BenchMem, disk: &mut BenchDisk) {
    nvme.write32(0x24, (31 << 16) | 31, mem, disk);
    nvme.write32(0x28, ASQ_GPA as u32, mem, disk);
    nvme.write32(0x30, ACQ_GPA as u32, mem, disk);
    nvme.write32(0x14, 1, mem, disk);

    let mut cq_cmd = [0u8; 64];
    cq_cmd[0] = 0x05;
    cq_cmd[2..4].copy_from_slice(&1u16.to_le_bytes());
    cq_cmd[24..32].copy_from_slice(&IO_CQ_GPA.to_le_bytes());
    cq_cmd[40..44].copy_from_slice(&((u32::from(QUEUE_ENTRIES - 1) << 16) | 1).to_le_bytes());
    cq_cmd[44..48].copy_from_slice(&3u32.to_le_bytes());
    mem.write_gpa(ASQ_GPA, &cq_cmd);

    let mut sq_cmd = [0u8; 64];
    sq_cmd[0] = 0x01;
    sq_cmd[2..4].copy_from_slice(&2u16.to_le_bytes());
    sq_cmd[24..32].copy_from_slice(&IO_SQ_GPA.to_le_bytes());
    sq_cmd[40..44].copy_from_slice(&((u32::from(QUEUE_ENTRIES - 1) << 16) | 1).to_le_bytes());
    sq_cmd[44..48].copy_from_slice(&((1u32 << 16) | 1).to_le_bytes());
    mem.write_gpa(ASQ_GPA + 64, &sq_cmd);

    nvme.write32(0x1000, 2, mem, disk);
    nvme.write32(0x1004, 2, mem, disk);

    let mut prp_list = [0u8; 128];
    for p in 1..16usize {
        let addr = DATA_GPA_BASE + (p as u64) * 4096;
        prp_list[(p - 1) * 8..p * 8].copy_from_slice(&addr.to_le_bytes());
    }
    mem.write_gpa(PRP_LIST_GPA, &prp_list);

    let mut prp_list_128k = [0u8; 31 * 8];
    for p in 1..32usize {
        let addr = DATA_GPA_BASE + (p as u64) * 4096;
        prp_list_128k[(p - 1) * 8..p * 8].copy_from_slice(&addr.to_le_bytes());
    }
    mem.write_gpa(PRP_LIST_128K_GPA, &prp_list_128k);

    let mut trim_ranges = [0u8; 256 * 16];
    for (idx, chunk) in trim_ranges.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        chunk[4..8].copy_from_slice(&8u32.to_le_bytes());
        chunk[8..16].copy_from_slice(&((idx as u64) * 8).to_le_bytes());
    }
    mem.write_gpa(TRIM_BUF_GPA, &trim_ranges);
}

fn build_io_sqe(opcode: u8, cid: u16, slba: u64, nlb_0based: u16, prp2: u64) -> [u8; 64] {
    let mut e = [0u8; 64];
    e[0] = opcode;
    e[2..4].copy_from_slice(&cid.to_le_bytes());
    e[4..8].copy_from_slice(&1u32.to_le_bytes());
    e[24..32].copy_from_slice(&DATA_GPA_BASE.to_le_bytes());
    e[32..40].copy_from_slice(&prp2.to_le_bytes());
    e[40..48].copy_from_slice(&slba.to_le_bytes());
    e[48..50].copy_from_slice(&nlb_0based.to_le_bytes());
    e
}

fn build_trim_sqe(cid: u16, nr_ranges_0based: u32) -> [u8; 64] {
    let mut e = [0u8; 64];
    e[0] = 0x09;
    e[2..4].copy_from_slice(&cid.to_le_bytes());
    e[4..8].copy_from_slice(&1u32.to_le_bytes());
    e[24..32].copy_from_slice(&TRIM_BUF_GPA.to_le_bytes());
    e[40..44].copy_from_slice(&nr_ranges_0based.to_le_bytes());
    e[44..48].copy_from_slice(&(1u32 << 2).to_le_bytes()); // AD = 1
    e
}

fn read_cqe_fields(mem: &BenchMem, cq_gpa: u64, slot: u16) -> (u16, u16, u16, u16) {
    let mut cqe = [0u8; 16];
    assert!(mem.read_gpa(cq_gpa + u64::from(slot) * 16, &mut cqe));
    let sq_head = u16::from_le_bytes([cqe[8], cqe[9]]);
    let cid = u16::from_le_bytes([cqe[12], cqe[13]]);
    let status = u16::from_le_bytes([cqe[14], cqe[15]]) >> 1;
    let phase = u16::from_le_bytes([cqe[14], cqe[15]]) & 1;
    (cid, sq_head, status, phase)
}

#[test]
fn zero_heap_allocations_across_10000_steady_state_nvme_io_and_admin_ops() {
    let mut mem = BenchMem::new(512 << 10);
    let mut disk = BenchDisk::new(4 << 20);
    let mut nvme = VirtualNvme::new(disk.total_sectors());
    setup_nvme_controller(&mut nvme, &mut mem, &mut disk);

    // One 4 KiB warmup command sizes the reusable controller scratch buffer cleanly.
    let warm_sqe = build_io_sqe(0x02, 0xFFF0, 0, 7, 0);
    mem.write_gpa(IO_SQ_GPA, &warm_sqe);
    nvme.write32(0x1008, 1, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 0), (0xFFF0, 1, 0, 1));
    nvme.write32(0x100C, 1, &mut mem, &mut disk);

    let mut io_sq_tail = 1u16;
    let mut io_cq_head = 1u16;
    let mut admin_sq_tail = 2u16;
    let mut admin_cq_head = 2u16;

    measure_no_alloc(|| {
        for i in 0..10_000usize {
            let cid = (i & 0x7FFF) as u16;
            let sqe = match i % 7 {
                0 => build_io_sqe(0x02, cid, ((i % 256) * 8) as u64, 7, 0), // 4 KiB READ
                1 => build_io_sqe(0x01, cid, ((i % 256) * 8) as u64, 7, 0), // 4 KiB WRITE
                2 => build_io_sqe(0x02, cid, ((i % 32) * 128) as u64, 127, PRP_LIST_GPA), // 64 KiB READ
                3 => build_io_sqe(0x01, cid, ((i % 32) * 128) as u64, 127, PRP_LIST_GPA), // 64 KiB WRITE
                4 => build_io_sqe(0x02, cid, ((i % 16) * 256) as u64, 255, PRP_LIST_128K_GPA), // 128 KiB READ
                5 => build_io_sqe(0x00, cid, 0, 0, 0), // FLUSH
                _ => build_trim_sqe(cid, (i % 256) as u32), // TRIM nr = 1..=256
            };
            mem.write_gpa(IO_SQ_GPA + u64::from(io_sq_tail) * 64, &sqe);
            let slot = io_cq_head;
            io_sq_tail = (io_sq_tail + 1) % QUEUE_ENTRIES;
            nvme.write32(0x1008, u32::from(io_sq_tail), &mut mem, &mut disk);
            let (got_cid, _, status, _) = read_cqe_fields(&mem, IO_CQ_GPA, slot);
            assert_eq!(got_cid, cid);
            assert_eq!(status, 0);
            io_cq_head = (io_cq_head + 1) % QUEUE_ENTRIES;
            nvme.write32(0x100C, u32::from(io_cq_head), &mut mem, &mut disk);

            if i % 64 == 0 {
                // Interleave Admin IDENTIFY (CNS 1) & GET LOG PAGE (LID 5) on warm controller.
                let mut admin = [0u8; 64];
                if (i / 64) % 2 == 0 {
                    admin[0] = 0x06;
                    admin[40..44].copy_from_slice(&1u32.to_le_bytes());
                } else {
                    admin[0] = 0x02;
                    admin[4..8].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                    admin[40..44].copy_from_slice(&((1023u32 << 16) | 0x05).to_le_bytes());
                }
                admin[2..4].copy_from_slice(&cid.to_le_bytes());
                admin[24..32].copy_from_slice(&ADMIN_DST_GPA.to_le_bytes());
                mem.write_gpa(ASQ_GPA + u64::from(admin_sq_tail) * 64, &admin);
                let aslot = admin_cq_head;
                admin_sq_tail = (admin_sq_tail + 1) % 32;
                nvme.write32(0x1000, u32::from(admin_sq_tail), &mut mem, &mut disk);
                let (got_acid, _, astatus, _) = read_cqe_fields(&mem, ACQ_GPA, aslot);
                assert_eq!(got_acid, cid);
                assert_eq!(astatus, 0);
                admin_cq_head = (admin_cq_head + 1) % 32;
                nvme.write32(0x1004, u32::from(admin_cq_head), &mut mem, &mut disk);
            }
        }
    });
}

#[test]
fn zero_heap_allocations_on_cow_layered_reads_and_dirty_overwrites() {
    let mut base_overlay = CowOverlay::new(usize::MAX);
    let mut budget = CowBudget::new(usize::MAX, 0);
    for p in (0..512u64).step_by(3) {
        let pattern = [((p & 0xFF) as u8) ^ 0x13; COW_PAGE_BYTES];
        base_overlay
            .write_range_budgeted(
                p * COW_PAGE_BYTES as u64,
                &pattern,
                &mut budget,
                || usize::MAX,
                |_, _| true,
            )
            .unwrap();
    }
    base_overlay.drop_range(
        12 * COW_PAGE_BYTES as u64,
        4 * COW_PAGE_BYTES as u64,
        &mut budget,
    );
    let frozen: Arc<FrozenCowLayer> = Arc::new(base_overlay.into_frozen());

    let mut layered = LayeredCowOverlay::new(Arc::clone(&frozen), usize::MAX);
    for p in (0..512u64).step_by(5) {
        let pattern = [((p & 0xFF) as u8) ^ 0x5A; COW_PAGE_BYTES];
        assert!(layered.write_range(p * COW_PAGE_BYTES as u64, &pattern, |_, _| true));
    }
    // Drop a page in private that existed in base so tombstones are also exercised.
    let mut priv_budget = CowBudget::new(usize::MAX, 0);
    layered.drop_range(0, 6 * COW_PAGE_BYTES as u64, &mut priv_budget);

    let standalone = frozen.clone();
    let mut single_overlay = CowOverlay::new(usize::MAX);
    let pre_fill = [0x66u8; 64 << 10];
    assert!(single_overlay.write_range(0, &pre_fill, |_, _| true));

    let mut out_64k = vec![0u8; 64 << 10];
    let mut out_512 = [0u8; 512];
    let overwrite_chunk = [0x99u8; 32 << 10];
    let mut dirty_budget = CowBudget::new(usize::MAX, usize::MAX);

    measure_no_alloc(|| {
        for i in 0..10_000usize {
            let page = ((i * 7) % 480) as u64;
            let unaligned = page * COW_PAGE_BYTES as u64 + ((i * 127) % 4096) as u64;
            assert!(layered.read_range(unaligned, &mut out_64k, |off, dst| {
                dst.fill((off >> 12) as u8);
                true
            }));
            assert!(standalone.read_range(unaligned, &mut out_512, |off, dst| {
                dst.fill((off >> 12) as u8);
                true
            }));
            assert!(single_overlay.read_range((i % 16) as u64 * 4096, &mut out_512, |_, _| true));
        }
        // Dirty-page-only overwrites must allocate nothing and succeed even if host_free_bytes == 0.
        for i in 0..1_000usize {
            let off = ((i % 8) * 4096) as u64;
            assert_eq!(
                single_overlay.write_range_budgeted(
                    off,
                    &overwrite_chunk,
                    &mut dirty_budget,
                    || 0,
                    |_, _| false,
                ),
                Ok(())
            );
        }
    });
}

#[test]
fn cow_layered_differential_oracle_and_coalesced_backing_reads() {
    enum PageState {
        Present(Box<[u8; COW_PAGE_BYTES]>),
        Dropped,
    }

    struct LayerOracle {
        base: BTreeMap<u64, PageState>,
        priv_pages: BTreeMap<u64, PageState>,
    }

    impl LayerOracle {
        fn read_range(&self, byte_off: u64, dst: &mut [u8], backing: &[u8]) {
            for (idx, byte) in dst.iter_mut().enumerate() {
                let abs = byte_off as usize + idx;
                let page_idx = (abs / COW_PAGE_BYTES) as u64;
                let page_off = abs % COW_PAGE_BYTES;
                *byte = match self.priv_pages.get(&page_idx) {
                    Some(PageState::Present(buf)) => buf[page_off],
                    Some(PageState::Dropped) => 0,
                    None => match self.base.get(&page_idx) {
                        Some(PageState::Present(buf)) => buf[page_off],
                        Some(PageState::Dropped) => 0,
                        None => backing[abs],
                    },
                };
            }
        }
    }

    let disk_size = 128 * COW_PAGE_BYTES;
    let mut backing = vec![0u8; disk_size];
    for (idx, b) in backing.iter_mut().enumerate() {
        *b = ((idx * 31 + 7) & 0xFF) as u8;
    }

    let mut base = CowOverlay::new(usize::MAX);
    let mut base_budget = CowBudget::new(usize::MAX, 0);
    let mut base_oracle: BTreeMap<u64, PageState> = BTreeMap::new();

    let mut rng = 0x1357_9BDF_2468_ACE0u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let apply_write_oracle = |map: &mut BTreeMap<u64, PageState>,
                              base_map: Option<&BTreeMap<u64, PageState>>,
                              off: u64,
                              src: &[u8]| {
        for (idx, &b) in src.iter().enumerate() {
            let abs = off as usize + idx;
            let page_idx = (abs / COW_PAGE_BYTES) as u64;
            let page_off = abs % COW_PAGE_BYTES;
            let entry = map.entry(page_idx).or_insert_with(|| {
                let mut p = Box::new([0u8; COW_PAGE_BYTES]);
                match base_map.and_then(|bm| bm.get(&page_idx)) {
                    Some(PageState::Present(bp)) => p.copy_from_slice(bp.as_ref()),
                    Some(PageState::Dropped) => {}
                    None => {
                        let start = page_idx as usize * COW_PAGE_BYTES;
                        p.copy_from_slice(&backing[start..start + COW_PAGE_BYTES]);
                    }
                }
                PageState::Present(p)
            });
            if let PageState::Dropped = *entry {
                *entry = PageState::Present(Box::new([0u8; COW_PAGE_BYTES]));
            }
            if let PageState::Present(buf) = entry {
                buf[page_off] = b;
            }
        }
    };

    let apply_drop_oracle = |map: &mut BTreeMap<u64, PageState>, off: u64, len: u64| {
        let first = off.div_ceil(COW_PAGE_BYTES as u64);
        let end = off.saturating_add(len) / COW_PAGE_BYTES as u64;
        for p in first..end {
            if matches!(map.get(&p), Some(PageState::Present(_))) {
                map.insert(p, PageState::Dropped);
            }
        }
    };

    for step in 0..80 {
        let off = (next_u64() % ((disk_size - 20_000) as u64)) & !3;
        let len = ((next_u64() % 16_384) + 1) as usize;
        if step % 5 == 4 {
            base.drop_range(off, len as u64, &mut base_budget);
            apply_drop_oracle(&mut base_oracle, off, len as u64);
        } else {
            let src: Vec<u8> = (0..len).map(|k| ((step + k * 13) & 0xFF) as u8).collect();
            assert!(base.write_range(off, &src, |ro, dst| {
                dst.copy_from_slice(&backing[ro as usize..ro as usize + dst.len()]);
                true
            }));
            apply_write_oracle(&mut base_oracle, None, off, &src);
        }
    }

    let frozen = Arc::new(base.into_frozen());
    let mut layered = LayeredCowOverlay::new(Arc::clone(&frozen), usize::MAX);
    let mut oracle = LayerOracle {
        base: base_oracle,
        priv_pages: BTreeMap::new(),
    };
    let mut layered_budget = CowBudget::new(usize::MAX, 0);

    for step in 0..300 {
        let off = next_u64() % ((disk_size - 24_000) as u64);
        let len = ((next_u64() % 20_000) + 1) as usize;
        match step % 3 {
            0 => {
                let src: Vec<u8> = (0..len).map(|k| ((step * 7 + k) & 0xFF) as u8).collect();
                assert!(layered.write_range(off, &src, |ro, dst| {
                    dst.copy_from_slice(&backing[ro as usize..ro as usize + dst.len()]);
                    true
                }));
                apply_write_oracle(&mut oracle.priv_pages, Some(&oracle.base), off, &src);
            }
            1 => {
                layered.drop_range(off, len as u64, &mut layered_budget);
                apply_drop_oracle(&mut oracle.priv_pages, off, len as u64);
            }
            _ => {
                let mut got = vec![0u8; len];
                let mut expected = vec![0u8; len];
                let mut spans = Vec::new();
                assert!(layered.read_range(off, &mut got, |ro, dst| {
                    spans.push((ro, ro + dst.len() as u64));
                    dst.copy_from_slice(&backing[ro as usize..ro as usize + dst.len()]);
                    true
                }));
                oracle.read_range(off, &mut expected, &backing);
                assert_eq!(
                    got, expected,
                    "differential mismatch at step={step} off={off} len={len}"
                );
                // Every consecutive backing span must be non-adjacent (clean runs strictly coalesced).
                for w in spans.windows(2) {
                    assert!(
                        w[0].1 < w[1].0,
                        "backing read spans must coalesce cleanly: {:?}",
                        spans
                    );
                }
            }
        }
    }

    // Final full-disk read parity check through both FrozenCowLayer and LayeredCowOverlay.
    let mut full_got = vec![0u8; disk_size];
    let mut full_exp = vec![0u8; disk_size];
    assert!(layered.read_range(0, &mut full_got, |ro, dst| {
        dst.copy_from_slice(&backing[ro as usize..ro as usize + dst.len()]);
        true
    }));
    oracle.read_range(0, &mut full_exp, &backing);
    assert_eq!(full_got, full_exp);

    // Overflow u64 offset on read_range returns false cleanly.
    let mut small = [0u8; 16];
    assert!(!layered.read_range(u64::MAX - 4, &mut small, |_, _| true));
    assert!(!frozen.read_range(u64::MAX - 4, &mut small, |_, _| true));
}

#[test]
fn fail_closed_scratch_isolation_partial_trim_atomic_and_snapshot_invariance() {
    let mut mem = BenchMem::new(512 << 10);
    let mut disk = BenchDisk::new(4 << 20);
    let mut nvme = VirtualNvme::new(disk.total_sectors());
    setup_nvme_controller(&mut nvme, &mut mem, &mut disk);

    // Seed disk sectors and guest RAM with known distinct sentinels.
    disk.bytes[0..8192].fill(0x41);
    mem.bytes[DATA_GPA_BASE as usize..DATA_GPA_BASE as usize + 8192].fill(0xD2);

    // Warm READ (puts 0x41 bytes into io_scratch), then verify failing backend read NEVER leaks
    // scratch bytes into guest RAM!
    let read1 = build_io_sqe(0x02, 1, 0, 7, 0);
    mem.write_gpa(IO_SQ_GPA, &read1);
    nvme.write32(0x1008, 1, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 0), (1, 1, 0, 1));
    assert!(
        mem.bytes[DATA_GPA_BASE as usize..DATA_GPA_BASE as usize + 4096]
            .iter()
            .all(|&b| b == 0x41)
    );
    let snap_after_read = nvme.encode_snapshot();
    nvme.write32(0x100C, 1, &mut mem, &mut disk);

    // Refill guest buffer with 0xE7 and fail backend read -> guest RAM stays 0xE7!
    mem.bytes[DATA_GPA_BASE as usize..DATA_GPA_BASE as usize + 4096].fill(0xE7);
    disk.fail_reads = true;
    mem.write_gpa(IO_SQ_GPA + 64, &build_io_sqe(0x02, 2, 0, 7, 0));
    nvme.write32(0x1008, 2, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 1), (2, 2, 0x0004, 1));
    assert!(
        mem.bytes[DATA_GPA_BASE as usize..DATA_GPA_BASE as usize + 4096]
            .iter()
            .all(|&b| b == 0xE7)
    );
    disk.fail_reads = false;
    nvme.write32(0x100C, 2, &mut mem, &mut disk);

    // Partial failing PRP read on WRITE must NOT call write_sectors at all!
    mem.deny_read = (DATA_GPA_BASE + 4096)..(DATA_GPA_BASE + 8192);
    let writes_before = disk.write_calls;
    mem.write_gpa(
        IO_SQ_GPA + 128,
        &build_io_sqe(0x01, 3, 0, 15, DATA_GPA_BASE + 4096),
    );
    nvme.write32(0x1008, 3, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 2), (3, 3, 0x0004, 1));
    assert_eq!(disk.write_calls, writes_before);
    mem.deny_read = 0..0;
    nvme.write32(0x100C, 3, &mut mem, &mut disk);

    // Full 256-range TRIM (nr=255 -> 4096 bytes across PRP1+PRP2) succeeds cleanly!
    let dealloc_before = disk.dealloc_calls;
    mem.write_gpa(IO_SQ_GPA + 192, &build_trim_sqe(4, 255));
    nvme.write32(0x1008, 4, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 3), (4, 4, 0, 1));
    assert_eq!(disk.dealloc_calls, dealloc_before + 256);
    nvme.write32(0x100C, 4, &mut mem, &mut disk);

    // 256-range TRIM where LAST range exceeds disk capacity -> ZERO deallocations applied!
    let bad_entry_off = TRIM_BUF_GPA as usize + 255 * 16;
    mem.bytes[bad_entry_off + 8..bad_entry_off + 16]
        .copy_from_slice(&(disk.total_sectors() - 2).to_le_bytes());
    let dealloc_before_fail = disk.dealloc_calls;
    mem.write_gpa(IO_SQ_GPA + 256, &build_trim_sqe(5, 255));
    nvme.write32(0x1008, 5, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 4), (5, 5, 0x0080, 1));
    assert_eq!(disk.dealloc_calls, dealloc_before_fail);
    nvme.write32(0x100C, 5, &mut mem, &mut disk);

    // Snapshot & Clone invariance: io_scratch is transient and never alters snapshots.
    let cloned = nvme.clone();
    let snap = nvme.encode_snapshot();
    assert_eq!(cloned.encode_snapshot(), snap);
    assert_ne!(snap, snap_after_read);
    let mut restored = VirtualNvme::decode_snapshot(&snap).expect("decode snapshot");
    assert_eq!(restored.encode_snapshot(), snap);

    // Decoded controller executes 128 KiB READ identically.
    disk.bytes[128 * 512..128 * 512 + NVME_MAX_TRANSFER_BYTES].fill(0x5B);
    mem.write_gpa(
        IO_SQ_GPA + 320,
        &build_io_sqe(0x02, 6, 128, 255, PRP_LIST_128K_GPA),
    );
    restored.write32(0x1008, 6, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 5), (6, 6, 0, 1));
    assert!(
        mem.bytes[DATA_GPA_BASE as usize..DATA_GPA_BASE as usize + 4096]
            .iter()
            .all(|&b| b == 0x5B)
    );
    assert!(
        mem.bytes[(DATA_GPA_BASE + 31 * 4096) as usize..(DATA_GPA_BASE + 32 * 4096) as usize]
            .iter()
            .all(|&b| b == 0x5B)
    );

    // Oversize >128 KiB rejected fail-closed with 0x0002.
    mem.write_gpa(
        IO_SQ_GPA + 384,
        &build_io_sqe(0x02, 7, 0, 256, PRP_LIST_128K_GPA),
    );
    restored.write32(0x1008, 7, &mut mem, &mut disk);
    assert_eq!(read_cqe_fields(&mem, IO_CQ_GPA, 6), (7, 7, 0x0002, 1));
}

#[test]
#[ignore]
fn bench_nvme_and_cow_throughput() {
    let mut mem = BenchMem::new(512 << 10);
    let mut disk = BenchDisk::new(4 << 20);
    let mut nvme = VirtualNvme::new(disk.total_sectors());
    setup_nvme_controller(&mut nvme, &mut mem, &mut disk);

    // Warm up one 64 KiB read so the reusable controller scratch buffer is already sized.
    let warm = build_io_sqe(0x02, 0, 0, 127, PRP_LIST_GPA);
    mem.write_gpa(IO_SQ_GPA, &warm);
    nvme.write32(0x1008, 1, &mut mem, &mut disk);
    nvme.write32(0x100C, 1, &mut mem, &mut disk);
    let mut sq_tail = 1u16;
    let mut cq_head = 1u16;

    let run_kind = |nvme: &mut VirtualNvme,
                    mem: &mut BenchMem,
                    disk: &mut BenchDisk,
                    sq_tail: &mut u16,
                    cq_head: &mut u16,
                    ops: usize,
                    label: &str,
                    bytes_per_op: usize,
                    make_sqe: fn(usize, u16) -> [u8; 64]| {
        let start = Instant::now();
        let mut done = 0usize;
        while done < ops {
            let batch = (ops - done).min(32);
            for b in 0..batch {
                let slot = (*sq_tail as usize + b) % usize::from(QUEUE_ENTRIES);
                let sqe = make_sqe(done + b, (done + b) as u16);
                mem.write_gpa(IO_SQ_GPA + (slot as u64) * 64, &sqe);
            }
            *sq_tail = ((*sq_tail as usize + batch) % usize::from(QUEUE_ENTRIES)) as u16;
            nvme.write32(0x1008, u32::from(*sq_tail), mem, disk);
            *cq_head = ((*cq_head as usize + batch) % usize::from(QUEUE_ENTRIES)) as u16;
            nvme.write32(0x100C, u32::from(*cq_head), mem, disk);
            done += batch;
        }
        black_box(&mem.bytes[DATA_GPA_BASE as usize]);
        let elapsed = start.elapsed();
        let us_per_op = elapsed.as_secs_f64() * 1_000_000.0 / ops as f64;
        let mib_s = (ops as f64 * bytes_per_op as f64) / (1024.0 * 1024.0) / elapsed.as_secs_f64();
        println!(
            "BENCH_NVME {label}: ops={ops} total_ms={:.2} us_per_op={us_per_op:.3} mib_per_s={mib_s:.1}",
            elapsed.as_secs_f64() * 1000.0
        );
    };

    run_kind(
        &mut nvme,
        &mut mem,
        &mut disk,
        &mut sq_tail,
        &mut cq_head,
        10_000,
        "read_4k",
        4096,
        |i, cid| build_io_sqe(0x02, cid, ((i % 256) * 8) as u64, 7, 0),
    );
    run_kind(
        &mut nvme,
        &mut mem,
        &mut disk,
        &mut sq_tail,
        &mut cq_head,
        10_000,
        "write_4k",
        4096,
        |i, cid| build_io_sqe(0x01, cid, ((i % 256) * 8) as u64, 7, 0),
    );
    run_kind(
        &mut nvme,
        &mut mem,
        &mut disk,
        &mut sq_tail,
        &mut cq_head,
        10_000,
        "read_64k",
        65536,
        |i, cid| build_io_sqe(0x02, cid, ((i % 32) * 128) as u64, 127, PRP_LIST_GPA),
    );
    run_kind(
        &mut nvme,
        &mut mem,
        &mut disk,
        &mut sq_tail,
        &mut cq_head,
        10_000,
        "write_64k",
        65536,
        |i, cid| build_io_sqe(0x01, cid, ((i % 32) * 128) as u64, 127, PRP_LIST_GPA),
    );
    run_kind(
        &mut nvme,
        &mut mem,
        &mut disk,
        &mut sq_tail,
        &mut cq_head,
        10_000,
        "trim_64r",
        1024,
        |_, cid| build_trim_sqe(cid, 63),
    );

    // Benchmark LayeredCowOverlay with 16,384 sparse base pages (stride 2) + 4,096 private pages.
    let mut base_builder = CowOverlay::new(usize::MAX);
    let page_pattern = [0x3Cu8; COW_PAGE_BYTES];
    let mut tmp_budget = CowBudget::new(usize::MAX, 0);
    for p in 0..16_384u64 {
        base_builder
            .write_range_budgeted(
                p * 2 * COW_PAGE_BYTES as u64,
                &page_pattern,
                &mut tmp_budget,
                || usize::MAX,
                |_, dst| {
                    dst.fill(0x11);
                    true
                },
            )
            .unwrap();
    }
    let frozen = Arc::new(base_builder.into_frozen());
    let mut layered = LayeredCowOverlay::new(frozen, usize::MAX);
    for p in 0..4_096u64 {
        assert!(
            layered.write_range(p * 4 * COW_PAGE_BYTES as u64, &page_pattern, |_, dst| {
                dst.fill(0x22);
                true
            })
        );
    }

    let mut read_buf = vec![0u8; 64 << 10];
    let t_read_mixed = Instant::now();
    for i in 0..10_000usize {
        let page_base = ((i * 17) % 30_000) as u64;
        assert!(layered.read_range(
            page_base * COW_PAGE_BYTES as u64,
            &mut read_buf,
            |_, dst| {
                dst.fill(0x55);
                true
            }
        ));
        black_box(read_buf[0]);
    }
    let e_read_mixed = t_read_mixed.elapsed();
    println!(
        "BENCH_COW layered_read_64k_mixed: ops=10000 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_read_mixed.as_secs_f64() * 1000.0,
        e_read_mixed.as_secs_f64() * 1_000_000.0 / 10_000.0,
        (10_000.0 * 65536.0) / (1024.0 * 1024.0) / e_read_mixed.as_secs_f64()
    );

    let mut clean_buf = vec![0u8; 128 << 10];
    let t_read_clean = Instant::now();
    for i in 0..10_000usize {
        let page_base = 40_000 + ((i * 32) % 10_000) as u64;
        assert!(layered.read_range(
            page_base * COW_PAGE_BYTES as u64,
            &mut clean_buf,
            |_, dst| {
                dst.fill(0x55);
                true
            }
        ));
        black_box(clean_buf[0]);
    }
    let e_read_clean = t_read_clean.elapsed();
    println!(
        "BENCH_COW layered_read_128k_clean: ops=10000 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_read_clean.as_secs_f64() * 1000.0,
        e_read_clean.as_secs_f64() * 1_000_000.0 / 10_000.0,
        (10_000.0 * 131072.0) / (1024.0 * 1024.0) / e_read_clean.as_secs_f64()
    );

    let write_buf = vec![0x7Eu8; 64 << 10];
    let mut write_budget = CowBudget::new(usize::MAX, 0);
    let t_write = Instant::now();
    for i in 0..10_000usize {
        let page_base = ((i * 13) % 2_000) as u64;
        assert!(
            layered
                .write_range_budgeted(
                    page_base * COW_PAGE_BYTES as u64,
                    &write_buf,
                    &mut write_budget,
                    || usize::MAX,
                    |_, dst| {
                        dst.fill(0x55);
                        true
                    }
                )
                .is_ok()
        );
    }
    let e_write = t_write.elapsed();
    println!(
        "BENCH_COW layered_write_64k: ops=10000 total_ms={:.2} us_per_op={:.3} mib_per_s={:.1}",
        e_write.as_secs_f64() * 1000.0,
        e_write.as_secs_f64() * 1_000_000.0 / 10_000.0,
        (10_000.0 * 65536.0) / (1024.0 * 1024.0) / e_write.as_secs_f64()
    );
}
