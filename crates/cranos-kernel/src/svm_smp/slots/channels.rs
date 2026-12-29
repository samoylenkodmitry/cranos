use core::ops::Index;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::svm_mmio::ApBlkChannel;

use super::table::{
    SMP_APP_SLOTS, SmpAppSlot, app_slot_entry, app_slot_with_entry, try_app_slot_entry,
};

/// Lock-free indexable view of per-app block-image proxy channels backed by chunked slabs.
pub struct SmpAppBlkChannels;

impl Index<usize> for SmpAppBlkChannels {
    type Output = ApBlkChannel;

    #[inline]
    fn index(&self, slot: usize) -> &Self::Output {
        &app_slot_entry(slot).blk_channel
    }
}

/// Lock-free indexable view of per-app writable volume proxy channels backed by chunked slabs.
pub struct SmpAppVolChannels;

impl Index<usize> for SmpAppVolChannels {
    type Output = ApBlkChannel;

    #[inline]
    fn index(&self, slot: usize) -> &Self::Output {
        &app_slot_entry(slot).vol_channel
    }
}

pub(in super::super) struct SmpVfsPendingFlags;

impl Index<usize> for SmpVfsPendingFlags {
    type Output = AtomicBool;

    #[inline]
    fn index(&self, slot: usize) -> &Self::Output {
        &app_slot_entry(slot).vfs_pending
    }
}

/// Per-app block-image proxy channels (dynamically grown in 32-slot chunks).
pub static SMP_APP_BLK_CHANNELS: SmpAppBlkChannels = SmpAppBlkChannels;
/// Per-app writable volume proxy channels (dynamically grown in 32-slot chunks).
pub static SMP_APP_VOL_CHANNELS: SmpAppVolChannels = SmpAppVolChannels;
pub(in super::super) static SMP_VFS_PENDING: SmpVfsPendingFlags = SmpVfsPendingFlags;

#[inline]
fn slot_has_disk_request(entry: &SmpAppSlot) -> bool {
    entry.blk_channel.has_pending()
        || entry.vol_channel.has_pending()
        || entry.vfs_pending.load(Ordering::Acquire)
}

pub(in super::super) fn has_disk_request(slot: usize) -> bool {
    try_app_slot_entry(slot).is_some_and(slot_has_disk_request)
}

/// A guest that waits for a slow disk can be silent for a long time. It is not dead. Each request ends
/// after a limit, also without an answer of the disk.
pub fn waits_for_disk(surface_id: u64) -> bool {
    app_slot_with_entry(surface_id).is_some_and(|(_, entry)| slot_has_disk_request(entry))
}

#[inline]
pub(in super::super) fn any_other_smp_app_pending(self_slot: usize) -> bool {
    SMP_APP_SLOTS
        .find_allocated(|i, entry| {
            i != self_slot
                && entry.active.load(Ordering::Relaxed)
                && (slot_has_disk_request(entry) || entry.proxy_pending.load(Ordering::Acquire))
        })
        .is_some()
}

/// Returns `true` if any active SMP AP app slot currently needs an immediate BSP tick.
#[inline]
pub fn any_smp_app_pending() -> bool {
    SMP_APP_SLOTS
        .find_allocated(|_, entry| {
            entry.active.load(Ordering::Acquire)
                && (slot_has_disk_request(entry) || entry.proxy_pending.load(Ordering::Acquire))
                && entry.instance.load(Ordering::Acquire) != 0
        })
        .is_some()
}

/// Invokes `f` with each active SMP AP app instance ID that needs an immediate BSP tick, without
/// stack array limits or heap allocation.
pub fn for_each_pending_smp_app_instance(mut f: impl FnMut(u64)) {
    SMP_APP_SLOTS.for_each_allocated(|_, entry| {
        if !entry.active.load(Ordering::Acquire) {
            return;
        }
        if slot_has_disk_request(entry) || entry.proxy_pending.load(Ordering::Acquire) {
            let id = entry.instance.load(Ordering::Acquire);
            if id != 0 {
                f(id);
            }
        }
    });
}
