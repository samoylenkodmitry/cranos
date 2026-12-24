//! Persistent extent-mapped NVMe store (`vol0:/cranos/snapshots.img`) for `CRANDSK2` live VM
//! snapshots across cold power-off reboots.
//!
//! Uses verified non-sparse ext4 extents directly over raw NVMe block I/O without ever mutating
//! host ext4 metadata (same safety contract as `guest_volume.rs`, see `file_claim.rs`). Metadata lives in two
//! alternating 4 KiB `CRANIDX1` SHA-256-verified header banks at offsets `0` and `4096`; snapshot
//! payloads occupy 2 MiB-aligned spans starting at `2 MiB`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::copy_loss::LOST_INDEX;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{
    DiskSnapshotHeader, SNAPSHOT_STORE_INDEX_BYTES, SnapshotManifest, SnapshotPrefetch,
    SnapshotStoreIndex, SnapshotStoreSlot, cache_name, decode_disk_header, encode_store_index,
    has_lost_index, newest_store_index, sha256_chunk,
};

use crate::ext4;
use crate::file_claim::{self, FileClaim};
use crate::mem;
use crate::nvme;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

// The host tests also load this file, from another folder.
#[path = "vm_snapshot_store/create.rs"]
pub mod create;
#[path = "vm_snapshot_store/number.rs"]
mod number;
#[path = "vm_snapshot_store/save.rs"]
pub mod save;
pub use number::{found_no_place, is_of_other, look, number, prepare_for_copies, saved_number, takes_copies};

const STORE_FILE_PATH: &str = "vol0:/cranos/snapshots.img";
const MIN_STORE_BYTES: u64 = 64 * 1024 * 1024;
const BANK_A_OFF: u64 = 0;
const BANK_B_OFF: u64 = SNAPSHOT_STORE_INDEX_BYTES as u64;
/// A step of a load should take less than this time. The drive and the free processors decide how many
/// chunks fit.
const STEP_NS: u64 = 2_000_000;
/// A start waits this long for the storage service. It gives the store its file.
const OPEN_WAIT_NS: u64 = 15_000_000_000;
const MAX_PREFETCH_RAM_MIB: u64 = 2048;

struct PrefetchState {
    /// The open store that gave the slot. A store that opens again can have other slots.
    store: u64,
    app_key: String,
    slot: SnapshotStoreSlot,
    hdr: Option<DiskSnapshotHeader>,
    guest_ram_bytes: usize,
    sparse_vm_id: SparseVmId,
    chunk_frames: Vec<(usize, u64)>,
    next_chunk: usize,
    /// The next step reads so many chunks.
    batch: usize,
    started_ns: u64,
    committed: bool,
}

impl Drop for PrefetchState {
    fn drop(&mut self) {
        if !self.committed {
            let _ = mem::release_all_sparse_guest_frames(self.sparse_vm_id);
        }
    }
}

struct StoreBacking {
    number: u64,
    disk: nvme::OpenDisk,
    capacity: u64,
    claim: FileClaim,
    index: SnapshotStoreIndex,
    /// A power cut can bring an older index back. A job writes the index without a wait for the flush.
    unflushed: bool,
    prefetch: SnapshotPrefetch,
}

static STORE: SpinMutex<Option<StoreBacking>> = SpinMutex::new(None);
/// The time of the next look for the store file.
static NEXT_PROBE: AtomicU64 = AtomicU64::new(0);
/// The number of the next open store. A number never comes back.
static NUMBER: AtomicU64 = AtomicU64::new(0);
/// This boot found the store on a disk.
static OPENED: AtomicBool = AtomicBool::new(false);
/// This boot never found a file for the store.
static NO_FILE: AtomicBool = AtomicBool::new(false);
/// The store starts the storage service at most once.
static ASKED_SERVICE: AtomicBool = AtomicBool::new(false);
const NEVER: u64 = u64::MAX;
const RETRY: u64 = 1_000_000_000;
type Opening = Pin<Box<dyn Future<Output = Result<Option<StoreBacking>, &'static str>> + Send>>;
/// The store waits here for an answer of the storage service.
static OPENING: SpinMutex<Option<Opening>> = SpinMutex::new(None);
/// The store will probably open soon, so the idle loop goes on with it.
static STORE_COMES: AtomicBool = AtomicBool::new(false);
static PREFETCH: SpinMutex<Option<PrefetchState>> = SpinMutex::new(None);
/// So many starts read their memory now. The other two numbers belong to the newest one.
static LOADS: AtomicUsize = AtomicUsize::new(0);
static LOADED_MIB: AtomicU64 = AtomicU64::new(0);
static LOADING_MIB: AtomicU64 = AtomicU64::new(0);
static PREFETCH_DONE: AtomicBool = AtomicBool::new(false);
static PREFETCH_BYTES_USED: AtomicU64 = AtomicU64::new(0);

impl StoreBacking {
    fn translate_slices(&self, offset: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        let end = offset.checked_add(len as u64)?;
        if end > self.capacity {
            return None;
        }
        let mut out = Vec::new();
        let mut cur = offset;
        let mut rem = len;
        let extents = &self.claim.extents;
        let mut idx = extents.partition_point(|e| e.log_start.saturating_add(e.len) <= cur);
        while rem > 0 {
            let ext = extents.get(idx)?;
            if cur < ext.log_start || cur >= ext.log_start.saturating_add(ext.len) {
                return None;
            }
            let in_ext = cur - ext.log_start;
            let avail = (ext.len - in_ext) as usize;
            let take = rem.min(avail);
            out.push((ext.phys_start.checked_add(in_ext)?, take));
            cur = cur.checked_add(take as u64)?;
            rem -= take;
            if in_ext + (take as u64) == ext.len {
                idx += 1;
            }
        }
        Some(out)
    }

    fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        let slices = self
            .translate_slices(offset, dst.len())
            .ok_or("snapshot store read out of extent bounds")?;
        let mut pos = 0usize;
        for (phys, chunk_len) in slices {
            self.disk.read(phys, &mut dst[pos..pos + chunk_len])?;
            pos += chunk_len;
        }
        Ok(())
    }

    fn read_phys(&self, offset: u64, dst_phys: u64, len: usize) -> Result<(), &'static str> {
        let slices = self
            .translate_slices(offset, len)
            .ok_or("snapshot store phys read out of extent bounds")?;
        let mut cur_phys = dst_phys;
        for (phys, chunk_len) in slices {
            self.disk.read_phys(phys, cur_phys, chunk_len)?;
            cur_phys = cur_phys
                .checked_add(chunk_len as u64)
                .ok_or("snapshot store dst_phys overflow")?;
        }
        Ok(())
    }

    fn write_bytes_noflush(&mut self, offset: u64, src: &[u8]) -> Result<(), &'static str> {
        let slices = self
            .translate_slices(offset, src.len())
            .ok_or("snapshot store write out of extent bounds")?;
        let mut pos = 0usize;
        for (phys, chunk_len) in slices {
            self.disk.write(phys, &src[pos..pos + chunk_len])?;
            pos += chunk_len;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), &'static str> {
        self.disk.flush()
    }

    fn commit_index(&mut self) -> Result<(), &'static str> {
        self.write_index()?;
        self.flush()?;
        self.unflushed = false;
        Ok(())
    }

    fn write_index(&mut self) -> Result<(), &'static str> {
        self.unflushed = true;
        self.index.seq = self.index.seq.saturating_add(1);
        let page = encode_store_index(&self.index)?;
        let bank_off = if (self.index.seq & 1) == 0 {
            BANK_A_OFF
        } else {
            BANK_B_OFF
        };
        self.write_bytes_noflush(bank_off, &page)
    }
}

fn ensure_store_open<'a>(guard: &'a mut Option<StoreBacking>) -> Option<&'a mut StoreBacking> {
    // The disk was reset inside a save, or it left the slot. The store reads its index again.
    if guard.take_if(|store| store.disk.check().is_err()).is_some() {
        NEXT_PROBE.store(0, Ordering::Release);
    }
    let now = crate::cpu::now_nanos();
    if guard.is_none() && now >= NEXT_PROBE.load(Ordering::Acquire) {
        let mut opening = OPENING.lock().take().unwrap_or_else(|| Box::pin(open_store()));
        let result = match opening.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(result) => result,
            Poll::Pending => {
                *OPENING.lock() = Some(opening);
                STORE_COMES.store(true, Ordering::Release);
                PREFETCH_DONE.store(false, Ordering::Release);
                return None;
            }
        };
        let comes = matches!(result, Err(file_claim::LATER | file_claim::NEEDS_SERVICE));
        STORE_COMES.store(comes, Ordering::Release);
        let next = match result {
            Ok(store) => {
                // A store of this boot is still on its disk, also when a later look finds no file.
                let never_opened = !OPENED.load(Ordering::Relaxed);
                NO_FILE.store(store.is_none() && never_opened, Ordering::Release);
                *guard = store;
                NEVER
            }
            Err(file_claim::UNSUITABLE) => {
                crate::kprintln!("[vm-snapshot-store] {STORE_FILE_PATH}: {}", file_claim::UNSUITABLE);
                create::note_unavailable(String::from(file_claim::UNSUITABLE), false);
                NEVER
            }
            Err(error) if error == cranos_runtime::sleeping_linux::ASLEEP => {
                create::note_unavailable(String::from(error), false);
                NEVER
            }
            // An index without an answer from the disk is unknown, not empty. A save could
            // overwrite snapshots in use.
            Err(error) => {
                if error == file_claim::NEEDS_SERVICE && !ASKED_SERVICE.swap(true, Ordering::AcqRel) {
                    crate::kprintln!("[vm-snapshot-store] {error}");
                    let _ = crate::tools::start_storage_service_vm();
                }
                now + RETRY
            }
        };
        NEXT_PROBE.store(next, Ordering::Release);
    }
    guard.as_mut()
}

/// Returns `None` without a usable store file. After an error a later try can open it.
async fn open_store() -> Result<Option<StoreBacking>, &'static str> {
    let (cap, claim) = if create::service_owns_vol() {
        match create::open_via_service().await? {
            Some(found) => found,
            None => return Ok(None),
        }
    } else {
        match ext4::OpenFile::open(STORE_FILE_PATH) {
            Ok(file) => {
                let cap = file.size() & !((SnapshotStoreIndex::SLOT_ALIGN) - 1);
                if cap < MIN_STORE_BYTES {
                    create::note_too_small(file.size());
                    return Ok(None);
                }
                // An error drops the claim.
                let claim = FileClaim::take(STORE_FILE_PATH, cap).await?;
                create::note_ready(cap);
                (cap, claim)
            }
            Err("no ext4 NVMe volumes mounted") => return Ok(None),
            Err("path not found") => match create::open_via_service().await? {
                Some(found) => found,
                None => return Ok(None),
            },
            Err(error) => return Err(error),
        }
    };
    OPENED.store(true, Ordering::Relaxed);
    let mut backing = StoreBacking {
        number: NUMBER.fetch_add(1, Ordering::Relaxed),
        disk: nvme::OpenDisk::new(claim.disk)?,
        capacity: cap,
        claim,
        index: SnapshotStoreIndex::default(),
        unflushed: false,
        prefetch: SnapshotPrefetch::default(),
    };
    let mut banks = [[0u8; SNAPSHOT_STORE_INDEX_BYTES]; 2];
    backing.read_bytes(BANK_A_OFF, &mut banks[0])?;
    backing.read_bytes(BANK_B_OFF, &mut banks[1])?;
    backing.index = newest_store_index(&banks);
    if has_lost_index(&banks) {
        crate::kprintln!("[vm-snapshot-store] both copies of the index are damaged");
        crate::zygote_bridge::set_notice(LOST_INDEX.into());
    }
    backing.prefetch = SnapshotPrefetch::new(&backing.index);
    crate::kprintln!(
        "[vm-snapshot-store] mounted {} ({} MiB, {} slot(s), seq={})",
        STORE_FILE_PATH,
        cap >> 20,
        backing.index.slots.len(),
        backing.index.seq,
    );
    Ok(Some(backing))
}

fn cancel_prefetch_for(app_key: &str) {
    let mut pf = PREFETCH.lock();
    if pf.as_ref().is_some_and(|p| p.app_key == app_key) {
        *pf = None;
    }
}

fn verify_chunks_sha256(
    descs: &[cranos_runtime::vm_snapshot::SnapshotChunkDesc],
    chunk_frames: &[(usize, u64)],
) -> bool {
    let workers = crate::smp::physical_cores()
        .clamp(1, 16)
        .min(chunk_frames.len().max(1));
    let failed = AtomicBool::new(false);
    if workers >= 2 && chunk_frames.len() >= 2 {
        crate::smp::parallel_run(workers, &|worker, total| {
            let mut i = worker;
            while i < descs.len() {
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let (_, hpa) = chunk_frames[i];
                let slice = unsafe {
                    core::slice::from_raw_parts(hpa as *const u8, descs[i].byte_len as usize)
                };
                if sha256_chunk(slice) != descs[i].sha256 {
                    failed.store(true, Ordering::Relaxed);
                    break;
                }
                i += total;
                crate::smp::between_pieces(worker);
            }
        });
    } else {
        for (i, desc) in descs.iter().enumerate() {
            let (_, hpa) = chunk_frames[i];
            let slice =
                unsafe { core::slice::from_raw_parts(hpa as *const u8, desc.byte_len as usize) };
            if sha256_chunk(slice) != desc.sha256 {
                failed.store(true, Ordering::Relaxed);
                break;
            }
        }
    }
    !failed.load(Ordering::Acquire)
}

#[derive(Clone, Copy)]
enum Fault {
    /// Another disk state can have other slots.
    StoreReopened,
    Read,
    Hash,
}

impl PrefetchState {
    /// Reads the next chunks and checks their hashes on all cores. Returns true after the last one.
    fn step(&mut self) -> Result<bool, Fault> {
        let hdr = self.hdr.as_ref().ok_or(Fault::Read)?;
        let first = self.next_chunk;
        let began = crate::cpu::now_nanos();
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard)
            .filter(|store| store.number == self.store)
            .ok_or(Fault::StoreReopened)?;
        let new = first..self.chunk_frames.len().min(first + self.batch);
        for i in new.clone() {
            let at = self.slot.offset.saturating_add(hdr.chunk_offsets[i]);
            let len = hdr.manifest.chunks[i].byte_len as usize;
            store.read_phys(at, self.chunk_frames[i].1, len).map_err(|_| Fault::Read)?;
        }
        drop(guard);
        self.next_chunk = new.end;
        if !verify_chunks_sha256(&hdr.manifest.chunks[new.clone()], &self.chunk_frames[new]) {
            crate::kprintln!("[vm-snapshot-store] SHA-256 mismatch in '{}'", self.app_key);
            return Err(Fault::Hash);
        }
        match crate::cpu::now_nanos().saturating_sub(began) {
            took if took > STEP_NS => self.batch = (self.batch / 2).max(1),
            took if took < STEP_NS / 2 => self.batch += 1,
            _ => {}
        }
        Ok(self.next_chunk == self.chunk_frames.len())
    }

    /// Call it after the last step.
    fn finish(mut self) -> Option<Arc<LiveVmSnapshot>> {
        let hdr = self.hdr.take()?;
        self.committed = true;
        Some(Arc::new(LiveVmSnapshot::from_loaded_parts(
            cache_name(&self.app_key),
            self.guest_ram_bytes,
            hdr.manifest,
            hdr.header_bytes,
            self.sparse_vm_id,
            core::mem::take(&mut self.chunk_frames),
        )))
    }

    fn mib(&self) -> (u64, u64) {
        (self.next_chunk as u64 * 2, self.chunk_frames.len() as u64 * 2)
    }
}

fn begin_slot_load(
    store: &StoreBacking,
    slot: &SnapshotStoreSlot,
    accept: impl FnOnce(&SnapshotManifest) -> bool,
) -> Option<PrefetchState> {
    let mut prefix = [0u8; 64];
    if store.read_bytes(slot.offset, &mut prefix).is_err() {
        return None;
    }
    if &prefix[0..8] != cranos_runtime::vm_snapshot::DISK_SNAPSHOT_MAGIC {
        return None;
    }
    let header_len = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;
    if header_len < 64 || header_len > 2 * 1024 * 1024 {
        return None;
    }
    let mut hdr_buf = vec![0u8; header_len];
    if store.read_bytes(slot.offset, &mut hdr_buf).is_err() {
        return None;
    }
    let hdr = decode_disk_header(&hdr_buf).ok()?;
    if !accept(&hdr.manifest) {
        return None;
    }
    let guest_ram_bytes = (hdr.manifest.mem_mib as usize) * 1024 * 1024;
    let sparse_vm_id = mem::next_sparse_vm_id();
    let mut chunk_frames = Vec::with_capacity(hdr.manifest.chunks.len());
    for desc in &hdr.manifest.chunks {
        if desc.byte_len as u64 != PAGE_2M {
            let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
            return None;
        }
        let Some(hpa) = mem::alloc_sparse_guest_frame(sparse_vm_id) else {
            let _ = mem::release_all_sparse_guest_frames(sparse_vm_id);
            return None;
        };
        chunk_frames.push((desc.chunk_idx as usize, hpa));
    }
    Some(PrefetchState {
        store: store.number,
        app_key: slot.app_key.clone(),
        slot: slot.clone(),
        hdr: Some(hdr),
        guest_ram_bytes,
        sparse_vm_id,
        chunk_frames,
        next_chunk: 0,
        batch: 1,
        started_ns: crate::cpu::now_nanos(),
        committed: false,
    })
}

/// Loads the saved programs into the RAM after a boot, one short step in each idle pass. The first start
/// of such a program then finds its memory in the RAM.
pub fn step_prefetch() -> Option<String> {
    // A start has the disk for itself.
    if PREFETCH_DONE.load(Ordering::Acquire) || LOADS.load(Ordering::Acquire) > 0 {
        return None;
    }
    let mut current = PREFETCH.lock();
    if current.is_none() {
        let mut store_guard = STORE.lock();
        let Some(store) = ensure_store_open(&mut store_guard) else {
            PREFETCH_DONE.store(!STORE_COMES.load(Ordering::Acquire), Ordering::Release);
            return None;
        };
        let used_mib = PREFETCH_BYTES_USED.load(Ordering::Relaxed) >> 20;
        // Consume each candidate once, even if a subsequent launch rejects it.
        while let Some(slot) = store.prefetch.next_slot(&store.index) {
            if used_mib.saturating_add(slot.byte_len >> 20) > MAX_PREFETCH_RAM_MIB
                || crate::vm_snapshot_host::get_snapshot(&cache_name(&slot.app_key)).is_some()
            {
                continue;
            }
            // Skip old manifests before allocating frames. Launch checks the current image.
            *current = begin_slot_load(store, &slot, |manifest| {
                manifest.platform.as_ref().is_some_and(|p| p.app_key == slot.app_key && p.image.has_identity())
            });
            if current.is_some() {
                break;
            }
        }
        if current.is_none() {
            PREFETCH_DONE.store(true, Ordering::Release);
            return None;
        }
    }
    match current.as_mut()?.step() {
        Ok(true) => {}
        Ok(false) => return None,
        Err(fault) => {
            // After a change of the store the next pass starts again.
            *current = None;
            PREFETCH_DONE.store(matches!(fault, Fault::Read), Ordering::Release);
            return None;
        }
    }
    let state = current.take()?;
    drop(current);
    let total_ms = crate::cpu::now_nanos().saturating_sub(state.started_ns) / 1_000_000;
    let app_key = state.app_key.clone();
    let mib = state.mib().1;
    let snap = state.finish()?;
    PREFETCH_BYTES_USED.fetch_add(mib << 20, Ordering::Relaxed);
    crate::kprintln!(
        "[vm-snapshot-store] prefetched '{app_key}' ({mib} MiB, vcpus={}) in {total_ms} ms",
        snap.manifest.vcpus.len(),
    );
    crate::vm_snapshot_host::insert_snapshot(snap);
    Some(app_key)
}

/// Resets the probe flag (e.g. if `snapshots.img` becomes available after storage init).
#[allow(dead_code)]
pub fn reset_probe() {
    *PREFETCH.lock() = None;
    PREFETCH_DONE.store(false, Ordering::Release);
    PREFETCH_BYTES_USED.store(0, Ordering::Relaxed);
    *STORE.lock() = None;
    *OPENING.lock() = None;
    STORE_COMES.store(false, Ordering::Release);
    NO_FILE.store(false, Ordering::Release);
    OPENED.store(false, Ordering::Relaxed);
    ASKED_SERVICE.store(false, Ordering::Release);
    NEXT_PROBE.store(0, Ordering::Release);
    create::reset();
}

/// Waits until the store is open or nothing can open it soon. A start in the first seconds after a boot
/// would not see its saved memory.
pub async fn opened() {
    let limit = crate::cpu::now_nanos() + OPEN_WAIT_NS;
    while ensure_store_open(&mut STORE.lock()).is_none()
        && STORE_COMES.load(Ordering::Acquire)
        && crate::cpu::now_nanos() < limit
    {
        checkpoint().await;
    }
}

/// How much of the memory of a starting program came from the disk, in steps of 5 percent.
pub fn load_percent() -> Option<u64> {
    let (done, total) = (LOADED_MIB.load(Ordering::Relaxed), LOADING_MIB.load(Ordering::Relaxed));
    (LOADS.load(Ordering::Acquire) > 0 && total > 0).then(|| done.min(total) * 20 / total * 5)
}

/// Returns true once after each change of [`load_percent`].
pub fn load_percent_changed() -> bool {
    static SHOWN: AtomicU64 = AtomicU64::new(u64::MAX);
    let now = load_percent().unwrap_or(u64::MAX);
    SHOWN.swap(now, Ordering::Relaxed) != now
}

/// The entry of a program stays in the index while its memory comes from the disk.
struct Loading;

impl Loading {
    fn begin() -> Self {
        LOADED_MIB.store(0, Ordering::Relaxed);
        LOADING_MIB.store(0, Ordering::Relaxed);
        LOADS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for Loading {
    fn drop(&mut self) {
        LOADS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// What a guest expects from its saved memory. Zero fits everything.
#[derive(Clone, Copy, Default)]
pub struct Expected {
    pub image_size: u64,
    pub home_write_seq: u64,
    pub mem_mib: usize,
    pub vcpus: u8,
}

impl Expected {
    /// Names the first difference.
    fn difference(&self, slot: &SnapshotStoreSlot) -> Option<String> {
        [
            ("image_size", slot.image_size, self.image_size),
            ("home_write_seq", slot.home_write_seq, self.home_write_seq),
            ("mem_mib", slot.mem_mib as u64, self.mem_mib as u64),
            ("vcpus", slot.vcpu_count as u64, self.vcpus as u64),
        ]
        .into_iter()
        .find(|(_, saved, now)| *now != 0 && saved != now)
        .map(|(name, saved, now)| format!("{name} {saved} != {now}"))
    }
}

fn begin_load(
    app_key: &str,
    expected: Expected,
    accept: &impl Fn(&SnapshotManifest) -> bool,
) -> Option<PrefetchState> {
    // The preparation after the boot can have a part of this memory.
    let adopted = PREFETCH.lock().take_if(|state| state.app_key == app_key);
    let mut guard = STORE.lock();
    let store = ensure_store_open(&mut guard)?;
    store.prefetch.skip(app_key);
    let slot = store.index.slots.iter().find(|slot| slot.app_key == app_key)?;
    if let Some(difference) = expected.difference(slot) {
        crate::kprintln!("[vm-snapshot-store] ignoring stale '{app_key}' ({difference})");
        return None;
    }
    match adopted.filter(|state| state.store == store.number) {
        Some(state) => accept(&state.hdr.as_ref()?.manifest).then_some(state),
        None => begin_slot_load(store, slot, accept),
    }
}

/// Loads the saved memory of `app_key` in short steps of the main loop and checks each hash.
pub async fn load_snapshot(
    app_key: &str,
    expected: Expected,
    accept: impl Fn(&SnapshotManifest) -> bool,
) -> Option<Arc<LiveVmSnapshot>> {
    let began = crate::cpu::now_nanos();
    let _loading = Loading::begin();
    let mut state = begin_load(app_key, expected, &accept)?;
    let prefetched = state.mib().0;
    loop {
        let (done, total) = state.mib();
        LOADED_MIB.store(done, Ordering::Relaxed);
        LOADING_MIB.store(total, Ordering::Relaxed);
        if done == total {
            break;
        }
        match state.step() {
            Ok(_) => {}
            Err(Fault::StoreReopened) => {
                opened().await;
                state = begin_load(app_key, expected, &accept)?;
            }
            Err(Fault::Hash | Fault::Read) => {
                crate::vm_snapshot_host::tell_unreadable(app_key);
                return None;
            }
        }
        checkpoint().await;
    }
    let total = state.mib().1;
    let snap = state.finish()?;
    crate::kprintln!(
        "[vm-snapshot-store] loaded '{app_key}' ({total} MiB, prefetched={prefetched} MiB, vcpus={}) in {} us",
        snap.manifest.vcpus.len(),
        crate::cpu::now_nanos().saturating_sub(began) / 1_000,
    );
    Some(snap)
}

/// Removes `app_key` from `vol0:/cranos/snapshots.img`. Returns true after a change.
pub fn delete_slot(app_key: &str) -> bool {
    let had = has_slot(app_key);
    forget(app_key) && had
}

/// Removes `app_key` like [`delete_slot`]. Returns true when no later boot can load it.
pub fn forget(app_key: &str) -> bool {
    save::cancel(app_key);
    cancel_prefetch_for(app_key);
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        // A file that is only unusable now can still hold the copy.
        return NO_FILE.load(Ordering::Acquire);
    };
    let before = store.index.slots.len();
    store.index.slots.retain(|s| s.app_key != app_key);
    if store.index.slots.len() == before && !store.unflushed || store.commit_index().is_ok() {
        return true;
    }
    // The disk can have either index. The store reads it again.
    *guard = None;
    NEXT_PROBE.store(0, Ordering::Release);
    false
}

/// Clears all persisted slots from `vol0:/cranos/snapshots.img` via an atomic A/B index commit.
pub fn clear_slots() -> usize {
    save::abandon();
    *PREFETCH.lock() = None;
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return 0;
    };
    let removed = store.index.slots.len();
    if removed > 0 || store.unflushed {
        store.index.slots.clear();
        let _ = store.commit_index();
    }
    removed
}

/// Returns whether a copy of a program can go to the disk now.
pub fn is_open() -> bool {
    ensure_store_open(&mut STORE.lock()).is_some()
}

/// Returns whether `app_key` has a persisted slot in `vol0:/cranos/snapshots.img`.
pub fn has_slot(app_key: &str) -> bool {
    home_seq(app_key).is_some()
}

/// Returns what the persisted slot of `app_key` knows about its home.
pub fn home_seq(app_key: &str) -> Option<u64> {
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(slots.iter().find(|s| s.app_key == app_key)?.home_write_seq)
}

/// JSON summary of persisted slots in `vol0:/cranos/snapshots.img` for `/vm/snapshots`.
pub fn status_json() -> String {
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return create::unmounted_status_json();
    };
    let mut items = Vec::with_capacity(store.index.slots.len());
    for s in &store.index.slots {
        items.push(format!(
            "{{\"app_key\":{:?},\"mib\":{},\"chunks\":{},\"vcpus\":{},\"image_size\":{},\"home_write_seq\":{},\"generation\":{}}}",
            s.app_key,
            s.byte_len >> 20,
            s.chunk_count,
            s.vcpu_count,
            s.image_size,
            s.home_write_seq,
            s.generation,
        ));
    }
    format!(
        "{{\"mounted\":true,\"capacity_mib\":{},\"seq\":{},\"slots\":[{}]}}",
        store.capacity >> 20,
        store.index.seq,
        items.join(",")
    )
}
