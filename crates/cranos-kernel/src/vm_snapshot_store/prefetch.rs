use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::snapshot_prefetch_room_bytes;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::SnapshotCacheNameBuf;

use super::backing::{LOADS, PREFETCH_DONE, STORE, STORE_COMES, ensure_store_open};
use super::load::{Fault, Load};
use super::slots::is_prepared;
use super::wipe;
use crate::store_key::State;
use crate::sync::SpinMutex;

static PREFETCH: SpinMutex<Option<Load>> = SpinMutex::new(None);
static PREFETCH_BYTES_USED: AtomicU64 = AtomicU64::new(0);

pub(super) fn cancel_prefetch_for(ends: impl Fn(&str) -> bool) {
    drop(PREFETCH.lock().take_if(|state| ends(&state.app_key)));
}

pub(super) fn clear_prefetch() {
    *PREFETCH.lock() = None;
}

pub(super) fn take_prefetch_for(app_key: &str) -> Option<Load> {
    PREFETCH.lock().take_if(|state| state.app_key == app_key)
}

pub(super) fn reset_prefetch() {
    *PREFETCH.lock() = None;
    PREFETCH_BYTES_USED.store(0, Ordering::Relaxed);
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
        manifest
            .platform
            .as_ref()
            .is_some_and(|p| p.app_key == key_ref && p.image.has_identity())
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
