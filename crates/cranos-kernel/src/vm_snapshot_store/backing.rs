use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use core::task::{Context, Poll, Waker};

use cranos_runtime::checkpoint;
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    align_down_snapshot_store_cap, snapshot_store_index_bank_offset,
};
use cranos_runtime::storage_vfs_hotpath::translate_extent_slices_into;
use cranos_runtime::store_keys::Id;
use cranos_runtime::vm_snapshot::{
    SNAPSHOT_STORE_INDEX_BYTES, SnapshotPrefetch, SnapshotStoreIndex, SnapshotStoreSlot,
    encode_store_index, newest_store_index,
};

use super::create;
use super::index_io::run;
use super::prefetch::reset_prefetch;
use crate::ext4;
use crate::file_claim::{self, FileClaim};
use crate::nvme;
use crate::read_later::read_later;
use crate::sync::SpinMutex;

pub(super) const STORE_FILE_PATH: &str = "vol0:/cranos/snapshots.img";
const MIN_STORE_BYTES: u64 = 64 * 1024 * 1024;
const BANK_A_OFF: u64 = 0;
const BANK_B_OFF: u64 = SNAPSHOT_STORE_INDEX_BYTES as u64;
pub(super) const STEP_NS: u64 = 2_000_000;
pub(super) const OPEN_WAIT_NS: u64 = 15_000_000_000;

pub(super) struct StoreBacking {
    pub(super) number: u64,
    pub(super) disk: nvme::OpenDisk,
    pub(super) capacity: u64,
    pub(super) claim: FileClaim,
    pub(super) index: SnapshotStoreIndex,
    pub(super) changes: u64,
    pub(super) saved: u64,
    pub(super) looked: bool,
    pub(super) has_unread: bool,
    pub(super) without_key: Vec<(SnapshotStoreSlot, Id)>,
    pub(super) named: Vec<u64>,
    pub(super) left: Vec<u64>,
    pub(super) prefetch: SnapshotPrefetch,
}

pub(super) static STORE: SpinMutex<Option<StoreBacking>> = SpinMutex::new(None);
pub(super) static NEXT_PROBE: AtomicU64 = AtomicU64::new(0);
static NUMBER: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicBool = AtomicBool::new(false);
pub(super) static NO_FILE: AtomicBool = AtomicBool::new(false);
static ASKED_SERVICE: AtomicBool = AtomicBool::new(false);
static LOST: AtomicBool = AtomicBool::new(false);
pub(super) const NEVER: u64 = u64::MAX;
const RETRY: u64 = 1_000_000_000;
type Opening = Pin<Box<dyn Future<Output = Result<Option<StoreBacking>, &'static str>> + Send>>;
static OPENING: SpinMutex<Option<Opening>> = SpinMutex::new(None);
pub(super) static STORE_COMES: AtomicBool = AtomicBool::new(false);
pub(super) static LOADS: AtomicUsize = AtomicUsize::new(0);
pub(super) static PREFETCH_DONE: AtomicBool = AtomicBool::new(false);

impl StoreBacking {
    pub(super) fn translate_slices(&self, offset: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        let mut out = Vec::with_capacity(1);
        translate_extent_slices_into(&self.claim.extents, self.capacity, offset, len, &mut out)
            .then_some(out)
    }

    pub(super) fn read(&self, offset: u64, len: usize) -> Result<nvme::Job, &'static str> {
        let ranges = self
            .translate_slices(offset, len)
            .ok_or("snapshot store read out of extent bounds")?;
        Ok(nvme::Job::read(self.disk, ranges))
    }

    pub(super) fn write_index(&mut self) -> Result<nvme::Job, &'static str> {
        self.index.seq = self.index.seq.saturating_add(1);
        let page = encode_store_index(&self.index)?;
        let bank = snapshot_store_index_bank_offset(self.index.seq, BANK_B_OFF);
        let ranges = self
            .translate_slices(bank, page.len())
            .ok_or("snapshot store write out of extent bounds")?;
        Ok(nvme::Job::write(self.disk, ranges, page.to_vec()))
    }

    pub(super) fn places(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.index.slots.len());
        for slot in &self.index.slots {
            out.push(slot.offset);
        }
        out
    }

    pub(super) fn remove(&mut self, app_key: &str) -> bool {
        let removed = self.index.remove(app_key);
        self.changes += u64::from(removed);
        removed
    }
}

pub(super) fn ensure_store_open(guard: &mut Option<StoreBacking>) -> Option<&mut StoreBacking> {
    // The disk was reset inside a save, or it left the slot. The store reads its index again.
    if guard.take_if(|store| store.disk.check().is_err()).is_some() {
        NEXT_PROBE.store(0, Ordering::Release);
    }
    let now = crate::cpu::now_nanos();
    if guard.is_none() && now >= NEXT_PROBE.load(Ordering::Acquire) {
        let mut opening = OPENING
            .lock()
            .take()
            .unwrap_or_else(|| Box::pin(open_store()));
        let result = match opening
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        {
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
                crate::kprintln!(
                    "[vm-snapshot-store] {STORE_FILE_PATH}: {}",
                    file_claim::UNSUITABLE
                );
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
                if error == file_claim::NEEDS_SERVICE && !ASKED_SERVICE.swap(true, Ordering::AcqRel)
                {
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

pub(super) fn changes_after_fault(number: u64) -> Option<u64> {
    let mut guard = STORE.lock();
    let store = ensure_store_open(&mut guard);
    LOST.store(store.is_none(), Ordering::Release);
    store
        .filter(|store| store.number == number)
        .map(|store| store.changes)
}

pub(super) fn find_lost() {
    if LOST.load(Ordering::Acquire) && ensure_store_open(&mut STORE.lock()).is_some() {
        LOST.store(false, Ordering::Release);
    }
}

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

/// Resets the probe flag (e.g. if `snapshots.img` becomes available after storage init).
#[allow(dead_code)]
pub fn reset_probe() {
    reset_prefetch();
    PREFETCH_DONE.store(false, Ordering::Release);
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

pub(super) async fn answered() {
    let limit = crate::cpu::now_nanos() + OPEN_WAIT_NS;
    while !has_answered() && crate::cpu::now_nanos() < limit {
        checkpoint().await;
    }
}

/// The store is open, or CranOS knows why it is not.
pub fn has_answered() -> bool {
    ensure_store_open(&mut STORE.lock()).is_some() || OPENING.lock().is_none()
}

/// Returns whether a copy of a program can go to the disk now.
pub fn is_open() -> bool {
    ensure_store_open(&mut STORE.lock()).is_some()
}
