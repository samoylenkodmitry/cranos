//! Persistent extent-mapped NVMe store (`vol0:/cranos/snapshots.img`) for `CRANDSK3` live VM
//! snapshots across cold power-off reboots.
//!
//! Uses verified non-sparse ext4 extents directly over raw NVMe block I/O without ever mutating
//! host ext4 metadata (same safety contract as `guest_volume.rs`, see `file_claim.rs`). Metadata lives in two
//! alternating 4 KiB `CRANIDX1` SHA-256-verified header banks at offsets `0` and `4096`; snapshot
//! payloads occupy 2 MiB-aligned spans starting at `2 MiB`.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::future::poll_fn;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    SnapshotFieldMismatch, SnapshotGuestShape, align_down_snapshot_store_cap,
    collect_removed_snapshot_offsets, find_snapshot_expected_mismatch, snapshot_load_percent_step5,
    snapshot_prefetch_room_bytes, snapshot_store_index_bank_offset,
};
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::SnapshotCacheNameBuf;
use cranos_runtime::program_note::{self, ProgramNote};
use cranos_runtime::storage_vfs_hotpath::{
    translate_extent_slices_into, write_snapshot_store_status_json,
};
use cranos_runtime::store_keys::Id;
use cranos_runtime::vm_snapshot::{
    SNAPSHOT_STORE_INDEX_BYTES, SnapshotManifest, SnapshotPrefetch, SnapshotStoreIndex,
    SnapshotStoreSlot, cache_name, encode_store_index, newest_store_index,
};

use crate::ext4;
use crate::file_claim::{self, FileClaim};
use crate::nvme;
use crate::read_later::read_later;
use crate::store_key::State;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::LiveVmSnapshot;

// The host tests also load this file, from another folder.
#[path = "vm_snapshot_store/close.rs"]
pub mod close;
#[path = "vm_snapshot_store/closed.rs"]
mod closed;
#[path = "vm_snapshot_store/create.rs"]
pub mod create;
#[path = "vm_snapshot_store/grow.rs"]
mod grow;
#[path = "vm_snapshot_store/load.rs"]
mod load;
#[path = "vm_snapshot_store/pack.rs"]
pub mod pack;
#[path = "vm_snapshot_store/save.rs"]
pub mod save;
#[path = "vm_snapshot_store/system.rs"]
pub mod system;
#[path = "vm_snapshot_store/wipe.rs"]
pub mod wipe;

pub use closed::{key_comes, look_again, look_now, needed_keys, without_key};
use load::{Fault, Load};

const STORE_FILE_PATH: &str = "vol0:/cranos/snapshots.img";
const MIN_STORE_BYTES: u64 = 64 * 1024 * 1024;
const BANK_A_OFF: u64 = 0;
const BANK_B_OFF: u64 = SNAPSHOT_STORE_INDEX_BYTES as u64;
/// A step of a load takes less than this time.
const STEP_NS: u64 = 2_000_000;
/// A start waits this long for the storage service. It gives the store its file.
const OPEN_WAIT_NS: u64 = 15_000_000_000;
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
    /// CranOS knows the copies without a key, see [`closed::look`].
    looked: bool,
    /// The disk did not give the start of a copy to [`closed::look`].
    has_unread: bool,
    /// A person can still have a password from before for these copies. The number belongs to the main key.
    without_key: Vec<(SnapshotStoreSlot, Id)>,
    /// The places of the copies in the index on the disk.
    named: Vec<u64>,
    /// These copies left the index on the disk. Their heads can still be there, see [`wipe`].
    left: Vec<u64>,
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
/// The store closed during a work that is not at its end.
static LOST: AtomicBool = AtomicBool::new(false);
const NEVER: u64 = u64::MAX;
const RETRY: u64 = 1_000_000_000;
type Opening = Pin<Box<dyn Future<Output = Result<Option<StoreBacking>, &'static str>> + Send>>;
/// The store waits here for an answer of the storage service.
static OPENING: SpinMutex<Option<Opening>> = SpinMutex::new(None);
/// The store will probably open soon, so the idle loop goes on with it.
static STORE_COMES: AtomicBool = AtomicBool::new(false);
static PREFETCH: SpinMutex<Option<Load>> = SpinMutex::new(None);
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
        let mut out = Vec::with_capacity(1);
        translate_extent_slices_into(&self.claim.extents, self.capacity, offset, len, &mut out)
            .then_some(out)
    }

    fn read(&self, offset: u64, len: usize) -> Result<nvme::Job, &'static str> {
        let ranges = self.translate_slices(offset, len).ok_or("snapshot store read out of extent bounds")?;
        Ok(nvme::Job::read(self.disk, ranges))
    }

    /// Writes the index into the older one of its two places.
    fn write_index(&mut self) -> Result<nvme::Job, &'static str> {
        self.index.seq = self.index.seq.saturating_add(1);
        let page = encode_store_index(&self.index)?;
        let bank = snapshot_store_index_bank_offset(self.index.seq, BANK_B_OFF);
        let ranges = self.translate_slices(bank, page.len()).ok_or("snapshot store write out of extent bounds")?;
        Ok(nvme::Job::write(self.disk, ranges, page.to_vec()))
    }

    fn places(&self) -> Vec<u64> {
        self.index.slots.iter().map(|slot| slot.offset).collect()
    }

    /// Removes the entry of a program in the RAM. Returns false when it has none.
    fn remove(&mut self, app_key: &str) -> bool {
        let removed = self.index.remove(app_key);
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
    let (job, changes, named) = {
        let mut guard = STORE.lock();
        let store = ensure_store_open(&mut guard).filter(|store| store.number == number).ok_or(REOPENED)?;
        if store.saved == store.changes {
            return Ok(());
        }
        (store.write_index()?, store.changes, store.places())
    };
    let (disk, written) = run(job).await;
    written?;
    run(nvme::Job::flush(disk)).await.1?;
    let mut guard = STORE.lock();
    let store = guard.as_mut().filter(|store| store.number == number).ok_or(REOPENED)?;
    store.saved = changes;
    collect_removed_snapshot_offsets(&store.named, &named, &mut store.left);
    store.named = named;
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

/// The number of changes of the store after a work on it failed. `None`: the store closed or opens again, for example
/// after a reset of the disk or for a larger file. This is no fault of the disk, and the work begins again.
fn changes_after_fault(number: u64) -> Option<u64> {
    let mut guard = STORE.lock();
    let store = ensure_store_open(&mut guard);
    LOST.store(store.is_none(), Ordering::Release);
    store.filter(|store| store.number == number).map(|store| store.changes)
}

/// Opens the store again for the work that lost it. A program that starts does this too.
fn find_lost() {
    if LOST.load(Ordering::Acquire) && ensure_store_open(&mut STORE.lock()).is_some() {
        LOST.store(false, Ordering::Release);
    }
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
                let Some(cap) = align_down_snapshot_store_cap(
                    file.size(),
                    SnapshotStoreIndex::SLOT_ALIGN,
                    MIN_STORE_BYTES,
                ) else {
                    create::note_too_small(file.size());
                    return Ok(None);
                };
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
        looked: false,
        has_unread: false,
        without_key: Vec::new(),
        named: Vec::new(),
        left: Vec::new(),
        prefetch: SnapshotPrefetch::default(),
    };
    let mut banks = [[0u8; SNAPSHOT_STORE_INDEX_BYTES]; 2];
    for (bank, at) in banks.iter_mut().zip([BANK_A_OFF, BANK_B_OFF]) {
        let page = run(backing.read(at, bank.len())?).await.1?;
        bank.copy_from_slice(&page);
    }
    backing.index = newest_store_index(&banks);
    backing.named = backing.places();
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

/// The programs of the person are in the RAM, as far as they fit.
pub fn prefetch_is_done() -> bool {
    PREFETCH_DONE.load(Ordering::Acquire)
}

/// Loads the saved programs into the RAM after a boot, one short step in each idle pass. The first start
/// of such a program then finds its memory in the RAM.
pub fn step_prefetch() -> Option<String> {
    // A start has the disk for itself.
    if PREFETCH_DONE.load(Ordering::Acquire) || LOADS.load(Ordering::Acquire) > 0 {
        return None;
    }
    if crate::store_key::state() != State::Ready {
        // The copies come after the password. The store can already open its file.
        let _ = ensure_store_open(&mut STORE.lock());
        return None;
    }
    let mut current = PREFETCH.lock();
    if current.is_none() {
        let mut store_guard = STORE.lock();
        let Some(store) = ensure_store_open(&mut store_guard) else {
            PREFETCH_DONE.store(!STORE_COMES.load(Ordering::Acquire), Ordering::Release);
            return None;
        };
        // The copies take at most half of the free memory. A guest that needs more gets it from them.
        let used = PREFETCH_BYTES_USED.load(Ordering::Relaxed);
        let room = snapshot_prefetch_room_bytes(used, crate::mem::free_guest_ram_bytes() as u64);
        // Consume each candidate once, even if a subsequent launch rejects it.
        while let Some(slot) = store.prefetch.next_slot(&store.index) {
            // Linux preparation checks the system itself. Older bases contain app disks.
            let cache_key = SnapshotCacheNameBuf::from_slot(&slot.app_key);
            if slot.app_key.starts_with("base:")
                || !wipe::allows(&slot.app_key)
                || slot.byte_len > room
                || crate::vm_snapshot_host::get_snapshot(cache_key.as_str()).is_some()
            {
                continue;
            }
            *current = Some(Load::new(store, &slot));
            break;
        }
        if current.is_none() {
            PREFETCH_DONE.store(true, Ordering::Release);
            return None;
        }
    }
    let load = current.as_mut()?;
    let mut key_buf = [0u8; 128];
    let key_bytes = load.app_key.as_bytes();
    let key_heap = (key_bytes.len() > key_buf.len()).then(|| load.app_key.clone());
    let key_ref: &str = if let Some(ref heap) = key_heap {
        heap.as_str()
    } else {
        key_buf[..key_bytes.len()].copy_from_slice(key_bytes);
        core::str::from_utf8(&key_buf[..key_bytes.len()]).unwrap_or("")
    };
    // Skip old manifests before the load gets RAM. A start checks the current image.
    let ended = load.step(false, &|manifest| {
        manifest.platform.as_ref().is_some_and(|p| p.app_key == key_ref && p.image.has_identity())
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
    let (mib, most) = (state.mib().1, state.most());
    let app_key = state.app_key.clone();
    let snap = state.finish()?;
    PREFETCH_BYTES_USED.fetch_add(mib << 20, Ordering::Relaxed);
    crate::kprintln!(
        "[vm-snapshot-store] prefetched '{app_key}' ({mib} MiB, vcpus={}) in {total_ms} ms, {most} requests at one time",
        snap.manifest.vcpus.len(),
    );
    snap.set_prepared(is_prepared(&app_key));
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
    while !has_answered() && crate::cpu::now_nanos() < limit {
        checkpoint().await;
    }
}

/// The store is open, or CranOS knows why it is not.
pub fn has_answered() -> bool {
    ensure_store_open(&mut STORE.lock()).is_some() || OPENING.lock().is_none()
}

/// How much of the memory of a starting program came from the disk, in steps of 5 percent.
pub fn load_percent() -> Option<u64> {
    let (done, total) = (LOADED_MIB.load(Ordering::Relaxed), LOADING_MIB.load(Ordering::Relaxed));
    snapshot_load_percent_step5(LOADS.load(Ordering::Acquire), done, total)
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
    fn difference(&self, slot: &SnapshotStoreSlot) -> Option<SnapshotFieldMismatch> {
        find_snapshot_expected_mismatch(
            SnapshotGuestShape {
                image_size: slot.image_size,
                home_write_seq: slot.home_write_seq,
                mem_mib: slot.mem_mib as u64,
                vcpus: slot.vcpu_count as u64,
            },
            SnapshotGuestShape {
                image_size: self.image_size,
                home_write_seq: self.home_write_seq,
                mem_mib: self.mem_mib as u64,
                vcpus: self.vcpus as u64,
            },
        )
    }
}

fn log_refused(app_key: &str) {
    crate::kprintln!("[vm-snapshot-store] '{app_key}' is of another guest, image or home");
}

fn begin_load(
    app_key: &str,
    expected: Expected,
    accept: &impl Fn(&SnapshotManifest) -> bool,
) -> Option<Load> {
    if !wipe::allows(app_key) {
        return None;
    }
    // The preparation after the boot can have a part of this memory.
    let adopted = PREFETCH.lock().take_if(|state| state.app_key == app_key);
    let mut guard = STORE.lock();
    let store = ensure_store_open(&mut guard)?;
    store.prefetch.skip(app_key);
    let slot = store.index.slots.iter().find(|slot| slot.app_key == app_key)?;
    if let Some(m) = expected.difference(slot) {
        crate::kprintln!(
            "[vm-snapshot-store] ignoring stale '{app_key}' ({} {} != {})",
            m.name,
            m.saved,
            m.now
        );
        return None;
    }
    match adopted.filter(|state| state.store == store.number) {
        Some(state) => {
            let fits = state.manifest().is_none_or(accept);
            if !fits {
                log_refused(app_key);
            }
            fits.then_some(state)
        }
        None => Some(Load::new(store, slot)),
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
        let step = state.step(true, &accept);
        let (done, total) = state.mib();
        LOADED_MIB.store(done, Ordering::Relaxed);
        LOADING_MIB.store(total, Ordering::Relaxed);
        match step {
            Ok(true) => break,
            Ok(false) => {}
            Err(Fault::Refused) => {
                log_refused(app_key);
                return None;
            }
            Err(Fault::Closed) => {
                // CranOS prepares a program again without a word.
                if !is_prepared(app_key) {
                    crate::vm_snapshot_host::tell_closed(app_key);
                }
                return None;
            }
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
    let (total, most) = (state.mib().1, state.most());
    let snap = state.finish()?;
    crate::kprintln!(
        "[vm-snapshot-store] loaded '{app_key}' ({total} MiB, prefetched={prefetched} MiB, vcpus={}) in {} us, {most} requests at one time",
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
    store.index.notes.iter_mut().for_each(|note| note.prepared = false);
    store.changes += u64::from(removed > 0);
    save::remove_later(save_index(store.number));
    removed
}

/// Returns whether a copy of a program can go to the disk now.
pub fn is_open() -> bool {
    ensure_store_open(&mut STORE.lock()).is_some()
}

/// Asks the open store. `None` without one.
fn ask<T>(question: impl FnOnce(&SnapshotStoreIndex) -> T) -> Option<T> {
    ensure_store_open(&mut STORE.lock()).map(|store| question(&store.index))
}

/// See [`SnapshotStoreIndex::is_prepared`].
pub fn is_prepared(app_key: &str) -> bool {
    ask(|index| index.is_prepared(app_key)).unwrap_or(false)
}

/// See [`SnapshotStoreIndex::has_version`].
pub fn has_version(app_key: &str, version: u64) -> bool {
    ask(|index| index.has_version(app_key, version)).unwrap_or(false)
}

/// See [`SnapshotStoreIndex::can_prepare`].
pub fn can_prepare(app_key: &str, version: u64) -> bool {
    ensure_store_open(&mut STORE.lock()).is_some_and(|store| store.index.can_prepare(store.capacity, app_key, version))
}

/// Borrows the current program notes slice under the store lock without cloning.
pub fn with_notes<R>(f: impl FnOnce(&[ProgramNote]) -> R) -> R {
    let mut guard = STORE.lock();
    match ensure_store_open(&mut guard) {
        Some(store) => f(&store.index.notes),
        None => f(&[]),
    }
}

/// What CranOS knows about the use of the programs.
pub fn notes() -> Vec<ProgramNote> {
    ask(|index| index.notes.clone()).unwrap_or_default()
}

/// Changes the notes and starts their way to the disk.
pub fn change_notes(change: impl FnOnce(&mut Vec<ProgramNote>)) {
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else { return };
    change(&mut store.index.notes);
    store.changes += 1;
    save::remove_later(save_index(store.number));
}

pub fn change_note(app_key: &str, change: impl FnOnce(&mut ProgramNote)) {
    change_notes(|notes| program_note::change(notes, app_key, change));
}

/// Returns whether `app_key` has a persisted slot in `vol0:/cranos/snapshots.img`.
pub fn has_slot(app_key: &str) -> bool {
    home_seq(app_key).is_some()
}

/// The disk has a copy of `app_key`, or the store does not know it yet.
pub fn may_have_slot(app_key: &str) -> bool {
    !has_answered() || STORE_COMES.load(Ordering::Acquire) || has_slot(app_key)
}

/// The memory that the persisted copy of `app_key` takes after its way back from the disk.
pub fn ram_bytes(app_key: &str) -> Option<u64> {
    if !wipe::allows(app_key) {
        return None;
    }
    let mut guard = STORE.lock();
    let slots = &ensure_store_open(&mut guard)?.index.slots;
    Some(slots.iter().find(|s| s.app_key == app_key)?.chunk_count as u64 * cranos_runtime::npt_plan::PAGE_2M)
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
    let open = close::open_copies();
    let mut guard = STORE.lock();
    let Some(store) = ensure_store_open(&mut guard) else {
        return create::unmounted_status_json();
    };
    let est = 128 + store.index.slots.len().saturating_mul(160);
    let mut out = String::with_capacity(est);
    write_snapshot_store_status_json(&mut out, store.capacity, &store.index, wipes, open);
    out
}
