use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::checkpoint;
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    SnapshotFieldMismatch, SnapshotGuestShape, find_snapshot_expected_mismatch,
    snapshot_load_percent_step5,
};
use cranos_runtime::vm_snapshot::{SnapshotManifest, SnapshotStoreSlot};

use super::backing::{LOADS, STORE, answered, ensure_store_open, opened};
use super::load::{Fault, Load};
use super::prefetch::take_prefetch_for;
use super::slots::is_prepared;
use super::wipe;
use crate::vm_snapshot_host::LiveVmSnapshot;

static LOADED_MIB: AtomicU64 = AtomicU64::new(0);
static LOADING_MIB: AtomicU64 = AtomicU64::new(0);

/// How much of the memory of a starting program came from the disk, in steps of 5 percent.
pub fn load_percent() -> Option<u64> {
    let (done, total) = (
        LOADED_MIB.load(Ordering::Relaxed),
        LOADING_MIB.load(Ordering::Relaxed),
    );
    snapshot_load_percent_step5(LOADS.load(Ordering::Acquire), done, total)
}

/// Returns true once after each change of [`load_percent`].
pub fn load_percent_changed() -> bool {
    static SHOWN: AtomicU64 = AtomicU64::new(u64::MAX);
    let now = load_percent().unwrap_or(u64::MAX);
    SHOWN.swap(now, Ordering::Relaxed) != now
}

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
    let adopted = take_prefetch_for(app_key);
    let mut guard = STORE.lock();
    let store = ensure_store_open(&mut guard)?;
    store.prefetch.skip(app_key);
    let slot = store
        .index
        .slots
        .iter()
        .find(|slot| slot.app_key == app_key)?;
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
