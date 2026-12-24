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
use alloc::vec::Vec;
use core::future::poll_fn;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{
    DiskSnapshotHeader, SNAPSHOT_STORE_INDEX_BYTES, SnapshotManifest, SnapshotPrefetch,
    SnapshotStoreIndex, SnapshotStoreSlot, cache_name, decode_disk_header, encode_store_index,
    newest_store_index, sha256_chunk,
};

use crate::ext4;
use crate::file_claim::{self, FileClaim};
use crate::mem;
use crate::nvme;
use crate::read_later::read_later;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

// The host tests also load this file, from another folder.
#[path = "vm_snapshot_store/create.rs"]
pub mod create;
#[path = "vm_snapshot_store/save.rs"]
pub mod save;
#[path = "vm_snapshot_store/wipe.rs"]
pub mod wipe;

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
/// One request of a load. The desktop core copies it into the memory of the program.
const PIECE: usize = 512 * 1024;
/// The start of a header has the length of the whole header.
const PREFIX: usize = 64;
const MAX_HEADER: usize = 2 * 1024 * 1024;

struct PrefetchState {
    /// The open store that gave the slot. A store that opens again can have other slots.
    store: u64,
    app_key: String,
    slot: SnapshotStoreSlot,
    /// The disk works on this request.
    request: Option<nvme::Job>,
    /// The next request for the header has this length.
    header_len: usize,
    hdr: Option<DiskSnapshotHeader>,
    guest_ram_bytes: usize,
    sparse_vm_id: SparseVmId,
    chunk_frames: Vec<(usize, u64)>,
    /// So many bytes of the chunks are in the RAM.
    read: usize,
    /// The chunks before this one have the right hash.
    next_chunk: usize,
    /// So many chunks get their check together.
    batch: usize,
    /// The desktop core worked so long on this batch.
    spent_ns: u64,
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
    /// The number of changes of this index in the RAM.
    changes: u64,
    /// So many changes are on the disk for sure. A power cut can take the later ones back.
    saved: u64,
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
/// One index is on its way to the disk. The next one waits.
static INDEX_BUSY: AtomicBool = AtomicBool::new(false);

struct IndexTurn;

impl IndexTurn {
    async fn begin() -> Self {
        poll_fn(|_| match INDEX_BUSY.swap(true, Ordering::AcqRel) {
            true => Poll::Pending,
            false => Poll::Ready(Self),
        })
        .await
    }
}

impl Drop for IndexTurn {
    fn drop(&mut self) {
        INDEX_BUSY.store(false, Ordering::Release);
    }
}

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

    fn read(&self, offset: u64, len: usize) -> Result<nvme::Job, &'static str> {
        let ranges = self.translate_slices(offset, len).ok_or("snapshot store read out of extent bounds")?;
        Ok(nvme::Job::read(self.disk, ranges))
    }

    /// Writes the index into the older one of its two places.
    fn write_index(&mut self) -> Result<nvme::Job, &'static str> {
        self.index.seq = self.index.seq.saturating_add(1);
        let page = encode_store_index(&self.index)?;
        let bank = if self.index.seq & 1 == 0 { BANK_A_OFF } else { BANK_B_OFF };
        let ranges = self.translate_slices(bank, page.len()).ok_or("snapshot store write out of extent bounds")?;
        Ok(nvme::Job::write(self.disk, ranges, page.to_vec()))
    }

    /// Removes the entry of a program in the RAM. Returns false when it has none.
    fn remove(&mut self, app_key: &str) -> bool {
        let before = self.index.slots.len();
        self.index.slots.retain(|slot| slot.app_key != app_key);
        let removed = self.index.slots.len() < before;
        self.changes += u64::from(removed);
        removed
    }
}

/// Runs one request. The desktop core does other work until the disk answers.
async fn run(job: nvme::Job) -> (nvme::OpenDisk, Result<Vec<u8>, &'static str>) {
    let mut job = job.without_wait();
    poll_fn(|_| job.poll().map_or(Poll::Pending, Poll::Ready)).await
}

/// Brings all changes of the index to the disk. A power cut cannot take them back after `Ok`.
///
/// The caller can end in the middle. The drive then ends its command before the next one, so an older
/// index never lands on a newer one.
async fn write_index(number: u64) -> Result<(), &'static str> {
    const REOPENED: &str = "the store opened again";
    let _turn = IndexTurn::begin().await;
    let (job, changes) = {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == number).ok_or(REOPENED)?;
        if store.saved == store.changes {
            return Ok(());
        }
        (store.write_index()?, store.changes)
    };
    let (disk, written) = run(job).await;
    written?;
    run(nvme::Job::flush(disk)).await.1?;
    let mut guard = STORE.lock();
    let store = guard.as_mut().filter(|store| store.number == number).ok_or(REOPENED)?;
    store.saved = changes;
    Ok(())
}

/// Like [`write_index`]. After a failure the disk can have either index, so the store reads it again.
async fn save_index(number: u64) -> bool {
    let saved = write_index(number).await.is_ok();
    if !saved && STORE.lock().take_if(|store| store.number == number).is_some() {
        NEXT_PROBE.store(0, Ordering::Release);
    }
    saved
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
        match read_later(|| ext4::OpenFile::open(STORE_FILE_PATH)).await {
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
        changes: 0,
        saved: 0,
        prefetch: SnapshotPrefetch::default(),
    };
    let mut banks = [[0u8; SNAPSHOT_STORE_INDEX_BYTES]; 2];
    for (bank, at) in banks.iter_mut().zip([BANK_A_OFF, BANK_B_OFF]) {
        let page = run(backing.read(at, bank.len())?).await.1?;
        bank.copy_from_slice(&page);
    }
    backing.index = newest_store_index(&banks);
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

fn cancel_prefetch_for(ends: impl Fn(&str) -> bool) {
    drop(PREFETCH.lock().take_if(|state| ends(&state.app_key)));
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    /// Another disk state can have other slots.
    StoreReopened,
    /// The memory does not fit to the guest, or the RAM has no place for it.
    Refused,
    Read,
    Hash,
}

impl PrefetchState {
    fn new(store: &StoreBacking, slot: &SnapshotStoreSlot) -> Self {
        Self {
            store: store.number,
            app_key: slot.app_key.clone(),
            slot: slot.clone(),
            request: None,
            header_len: PREFIX,
            hdr: None,
            guest_ram_bytes: 0,
            sparse_vm_id: mem::next_sparse_vm_id(),
            chunk_frames: Vec::new(),
            read: 0,
            next_chunk: 0,
            batch: 1,
            spent_ns: 0,
            started_ns: crate::cpu::now_nanos(),
            committed: false,
        }
    }

    /// Works on the memory for a short time. Returns true at its end. `accept` sees the header first.
    fn step(&mut self, accept: &dyn Fn(&SnapshotManifest) -> bool) -> Result<bool, Fault> {
        let began = crate::cpu::now_nanos();
        let ended = self.advance(began, accept);
        self.spent_ns += crate::cpu::now_nanos().saturating_sub(began);
        if ended? {
            match core::mem::take(&mut self.spent_ns) {
                took if took > STEP_NS => self.batch = (self.batch / 2).max(1),
                took if took < STEP_NS / 2 => self.batch += 1,
                _ => {}
            }
        }
        Ok(self.hdr.is_some() && self.next_chunk == self.chunk_frames.len())
    }

    /// Returns true after the check of a batch.
    fn advance(&mut self, began: u64, accept: &dyn Fn(&SnapshotManifest) -> bool) -> Result<bool, Fault> {
        const CHUNK: usize = PAGE_2M as usize;
        while self.hdr.is_none() {
            let Some(bytes) = self.receive(0, self.header_len)? else { return Ok(false) };
            self.take_header(&bytes, accept)?;
        }
        let new = self.next_chunk..self.chunk_frames.len().min(self.next_chunk + self.batch);
        while self.read < new.end * CHUNK {
            let (chunk, at) = (self.read / CHUNK, self.read % CHUNK);
            let place = self.hdr.as_ref().ok_or(Fault::Read)?.chunk_offsets[chunk];
            let Some(bytes) = self.receive(place.saturating_add(at as u64), PIECE)? else { return Ok(false) };
            // SAFETY: the frame belongs to this load and has the size of a chunk.
            unsafe {
                let to = (self.chunk_frames[chunk].1 as *mut u8).add(at);
                core::ptr::copy_nonoverlapping(bytes.as_ptr(), to, PIECE);
            }
            self.read += PIECE;
            if self.read < new.end * CHUNK && crate::cpu::now_nanos().saturating_sub(began) >= STEP_NS {
                return Ok(false);
            }
        }
        let chunks = &self.hdr.as_ref().ok_or(Fault::Read)?.manifest.chunks;
        if !verify_chunks_sha256(&chunks[new.clone()], &self.chunk_frames[new.clone()]) {
            crate::kprintln!("[vm-snapshot-store] SHA-256 mismatch in '{}'", self.app_key);
            return Err(Fault::Hash);
        }
        self.next_chunk = new.end;
        Ok(true)
    }

    /// Asks the disk for a part of the memory. `None`: the answer comes in a later step.
    fn receive(&mut self, at: u64, len: usize) -> Result<Option<Vec<u8>>, Fault> {
        let mut request = match self.request.take() {
            Some(request) => request,
            None => {
                let mut guard = STORE.lock();
                let store = ensure_store_open(&mut guard)
                    .filter(|store| store.number == self.store)
                    .ok_or(Fault::StoreReopened)?;
                store.read(self.slot.offset.saturating_add(at), len).map_err(|_| Fault::Read)?
            }
        };
        match request.poll() {
            Some((_, answer)) => answer.map(Some).map_err(|_| Fault::Read),
            None => {
                self.request = Some(request);
                Ok(None)
            }
        }
    }

    /// Takes the start of the header or the whole header. Then the load gets its RAM.
    fn take_header(&mut self, bytes: &[u8], accept: &dyn Fn(&SnapshotManifest) -> bool) -> Result<(), Fault> {
        let len = bytes.strip_prefix(cranos_runtime::vm_snapshot::DISK_SNAPSHOT_MAGIC.as_slice());
        let len = len.and_then(|rest| rest.first_chunk()).map(|len| u32::from_le_bytes(*len) as usize);
        self.header_len = len.filter(|len| (PREFIX..=MAX_HEADER).contains(len)).ok_or(Fault::Refused)?;
        if bytes.len() < self.header_len {
            return Ok(());
        }
        let hdr = decode_disk_header(bytes).map_err(|_| Fault::Refused)?;
        if !accept(&hdr.manifest) {
            return Err(Fault::Refused);
        }
        for desc in &hdr.manifest.chunks {
            let fits = desc.byte_len as u64 == PAGE_2M;
            let frame = fits.then(|| mem::alloc_sparse_guest_frame(self.sparse_vm_id)).flatten();
            self.chunk_frames.push((desc.chunk_idx as usize, frame.ok_or(Fault::Refused)?));
        }
        self.guest_ram_bytes = (hdr.manifest.mem_mib as usize) * 1024 * 1024;
        self.hdr = Some(hdr);
        Ok(())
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
            // Linux preparation checks the system itself. Older bases contain app disks.
            if slot.app_key.starts_with("base:")
                || !wipe::allows(&slot.app_key)
                || used_mib.saturating_add(slot.byte_len >> 20) > MAX_PREFETCH_RAM_MIB
                || crate::vm_snapshot_host::get_snapshot(&cache_name(&slot.app_key)).is_some()
            {
                continue;
            }
            *current = Some(PrefetchState::new(store, &slot));
            break;
        }
        if current.is_none() {
            PREFETCH_DONE.store(true, Ordering::Release);
            return None;
        }
    }
    let load = current.as_mut()?;
    let app_key = load.app_key.clone();
    // Skip old manifests before the load gets RAM. A start checks the current image.
    let ended = load.step(&|manifest| {
        manifest.platform.as_ref().is_some_and(|p| p.app_key == app_key && p.image.has_identity())
    });
    match ended {
        Ok(true) => {}
        Ok(false) => return None,
        Err(fault) => {
            // The next pass takes the next program. After a change of the store it starts again.
            *current = None;
            PREFETCH_DONE.store(fault == Fault::Read, Ordering::Release);
            return None;
        }
    }
    let state = current.take()?;
    drop(current);
    let total_ms = crate::cpu::now_nanos().saturating_sub(state.started_ns) / 1_000_000;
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

/// A first launch needs the index of an existing store. An empty disk has no saved memory.
/// Creation of a new store pauses during launch, so waiting for it would stall both jobs.
pub async fn opened() {
    let limit = crate::cpu::now_nanos() + OPEN_WAIT_NS;
    while !NO_FILE.load(Ordering::Acquire)
        && ensure_store_open(&mut STORE.lock()).is_none()
        && STORE_COMES.load(Ordering::Acquire)
        && crate::cpu::now_nanos() < limit
    {
        checkpoint().await;
    }
}

/// Waits for the disk while the store reads its file and its index.
async fn answered() {
    let limit = crate::cpu::now_nanos() + OPEN_WAIT_NS;
    while ensure_store_open(&mut STORE.lock()).is_none()
        && OPENING.lock().is_some()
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
    if !wipe::allows(app_key) {
        return None;
    }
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
        Some(state) => state.hdr.as_ref().is_none_or(|hdr| accept(&hdr.manifest)).then_some(state),
        None => Some(PrefetchState::new(store, slot)),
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
    answered().await;
    let mut state = begin_load(app_key, expected, &accept)?;
    let prefetched = state.mib().0;
    let mut failed = false;
    loop {
        let step = state.step(&accept);
        let (done, total) = state.mib();
        LOADED_MIB.store(done, Ordering::Relaxed);
        LOADING_MIB.store(total, Ordering::Relaxed);
        match step {
            Ok(true) => break,
            Ok(false) => {}
            Err(Fault::Refused) => return None,
            // A reset of the disk also ends the request that runs. One more read shows if the disk has
            // the memory.
            Err(fault) if fault == Fault::StoreReopened || fault == Fault::Read && !failed => {
                failed |= fault == Fault::Read;
                opened().await;
                state = begin_load(app_key, expected, &accept)?;
            }
            Err(_) => {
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

/// Removes `app_key` for this boot at once. A job brings the change to the disk. Returns true after a change.
pub fn delete_slot(app_key: &str) -> bool {
    save::cancel(app_key);
    cancel_prefetch_for(|key| key == app_key);
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        save::remove_later(remove(app_key.into()));
        return false;
    };
    let removed = store.remove(app_key);
    save::remove_later(save_index(store.number));
    removed
}

/// Removes `app_key`. Returns true when no later boot can load it.
pub async fn forget(app_key: &str) -> bool {
    save::cancel(app_key);
    cancel_prefetch_for(|key| key == app_key);
    remove(app_key.into()).await
}

async fn remove(app_key: String) -> bool {
    answered().await;
    let number = {
        let mut guard = STORE.lock();
        let Some(store) = ensure_store_open(&mut guard) else {
            // A file that is only unusable now can still hold the copy.
            return NO_FILE.load(Ordering::Acquire);
        };
        store.remove(&app_key);
        store.number
    };
    save_index(number).await
}

/// Removes all programs like [`delete_slot`]. Returns their number.
pub fn clear_slots() -> usize {
    save::abandon();
    *PREFETCH.lock() = None;
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return 0;
    };
    let removed = store.index.slots.len();
    store.index.slots.clear();
    store.changes += u64::from(removed > 0);
    save::remove_later(save_index(store.number));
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
    if !wipe::allows(app_key) {
        return None;
    }
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(slots.iter().find(|s| s.app_key == app_key)?.home_write_seq)
}

/// JSON summary of persisted slots in `vol0:/cranos/snapshots.img` for `/vm/snapshots`.
pub fn status_json() -> String {
    let wipes = wipe::is_due();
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
        "{{\"mounted\":true,\"capacity_mib\":{},\"seq\":{},\"wipes\":{wipes},\"slots\":[{}]}}",
        store.capacity >> 20,
        store.index.seq,
        items.join(",")
    )
}
