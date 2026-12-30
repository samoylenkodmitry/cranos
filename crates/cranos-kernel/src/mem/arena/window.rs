use core::sync::atomic::Ordering;

use super::super::guests::{guest_ram, vm_arena_used_bytes};
use super::state::{
    MODEL_ARENA_BASE, MODEL_ARENA_CAP, MODEL_ARENA_HELD_UNQUARANTINED, MODEL_ARENA_USED,
    MODEL_WEIGHTS_BASE, MODEL_WEIGHTS_BYTES,
};
use crate::memory_check;

/// Returns the weights-only 2 MiB-aligned [`cranos_runtime::iommu_domain::ReadWindow`] for the
/// currently loaded GGUF weights, strictly disjoint from dense KV and guest RAM.
pub fn model_weights_window() -> Option<cranos_runtime::iommu_domain::ReadWindow> {
    let base = MODEL_WEIGHTS_BASE.load(Ordering::Acquire);
    let bytes = MODEL_WEIGHTS_BYTES.load(Ordering::Acquire);
    if base == 0 || bytes == 0 {
        return None;
    }
    cranos_runtime::iommu_domain::ReadWindow::new(base, bytes as u64)
}

/// Permanently quarantines physical weight frames after an IOMMU `close_read_window()` failure so
/// neither future models, dense KV caches, nor guest VMs may ever receive those pages.
/// If `quarantine_range` returns `false`, holds the entire model arena permanently in use until reboot.
pub fn quarantine_model_weights(window: cranos_runtime::iommu_domain::ReadWindow) {
    crate::kprintln!(
        "[iommu] quarantining model weights window {:#x} ({} MiB) after unconfirmed IOMMU close",
        window.hpa(),
        window.bytes() >> 20
    );
    let quarantined = guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.quarantine_range(window.hpa(), window.bytes() as usize));
    if !quarantined {
        MODEL_ARENA_HELD_UNQUARANTINED.store(true, Ordering::Release);
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        MODEL_ARENA_USED.store(cap.max(1), Ordering::Release);
        crate::kprintln!(
            "[iommu] ERROR: quarantine_range refused weights window {:#x} ({} MiB); holding model arena in use until reboot",
            window.hpa(),
            window.bytes() >> 20
        );
        return;
    }
    if MODEL_ARENA_USED.load(Ordering::Acquire) == 0
        && !MODEL_ARENA_HELD_UNQUARANTINED.load(Ordering::Acquire)
        && let Some(pool) = guest_ram().as_mut()
    {
        pool.place_models();
    }
}

/// Returns `(phys_base, capacity_bytes)` of the 2 MiB-aligned Model Arena (`(0, 0)` if unreserved).
pub fn model_arena_cap_range() -> (u64, usize) {
    (
        MODEL_ARENA_BASE.load(Ordering::Acquire),
        MODEL_ARENA_CAP.load(Ordering::Acquire),
    )
}

/// Returns `(phys_base, capacity_bytes)` when the Model Arena is currently unused
/// (safe for non-destructive full-RAM multi-core torture tests).
pub fn free_arena_range() -> Option<(u64, usize)> {
    let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
    let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    let vm_used = vm_arena_used_bytes();
    if base != 0 && cap >= (16 << 20) && used == 0 && vm_used == 0 {
        memory_check::take_back(base, base + cap as u64);
        Some((base, cap))
    } else {
        None
    }
}

pub(in crate::mem) fn in_arena(address: u64) -> bool {
    let (base, cap) = model_arena_cap_range();
    (base..base + cap as u64).contains(&address)
}
