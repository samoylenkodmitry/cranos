use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use super::super::lapic::{LAPIC_TICKS_PER_MS, PRIMARY_APIC_IDS, lapic_timer_ready, wake_ap};
use super::super::lifecycle::physical_cores;
use super::dedicated::{
    alloc_dedicated_ap, is_ap_done, release_dedicated_ap_handle, start_dedicated_aps,
};
use super::state::{ApHandle, DEDICATED_SLOTS, MAX_WORKERS};

static GPU_SERVICE_SLOT: AtomicUsize = AtomicUsize::new(0);
static GPU_SERVICE_APIC_ID: AtomicU32 = AtomicU32::new(0);

/// Returns the Local APIC ID of the highest free physical AP core available for dedicated GPU
/// service execution, or `None` on single-core systems or when no AP fits 8-bit xAPIC MSI routing.
pub fn dedicated_ap_apic_id() -> Option<u32> {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return None;
    }
    for slot in (1..phys).rev() {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && !DEDICATED_SLOTS[slot].gate.is_reserved() {
            return Some(apic_id);
        }
    }
    None
}

/// Dispatches `f(ctx)` onto a reserved physical AP core for the single GPU-service micro-VM.
pub unsafe fn spawn_dedicated_ap(f: extern "C" fn(*mut ()), ctx: *mut ()) -> Option<u32> {
    if GPU_SERVICE_SLOT.load(Ordering::Acquire) != 0 {
        return None;
    }
    let handle = alloc_dedicated_ap()?;
    GPU_SERVICE_APIC_ID.store(handle.apic_id, Ordering::Release);
    GPU_SERVICE_SLOT.store(handle.slot, Ordering::Release);
    unsafe { start_dedicated_aps(&[(handle, f, ctx)]) };
    Some(handle.apic_id)
}

/// Returns `true` once the GPU-service dedicated AP has exited `f(ctx)` and stopped its timer.
pub fn is_dedicated_ap_done() -> bool {
    let slot = GPU_SERVICE_SLOT.load(Ordering::Acquire);
    slot == 0 || is_ap_done(ApHandle { slot, apic_id: 0 })
}

/// Releases the GPU-service dedicated AP slot back to `parallel_run`.
pub fn release_dedicated_ap() {
    let slot = GPU_SERVICE_SLOT.swap(0, Ordering::AcqRel);
    if slot != 0 {
        release_dedicated_ap_handle(ApHandle { slot, apic_id: 0 });
    }
}

/// Sends a fixed edge-triggered IPI (`AP_SVM_WAKE_VECTOR`) from BSP to the active GPU-service AP.
pub fn wake_dedicated_ap() {
    let slot = GPU_SERVICE_SLOT.load(Ordering::Acquire);
    if slot != 0 && slot < MAX_WORKERS && DEDICATED_SLOTS[slot].gate.is_active() {
        wake_ap(GPU_SERVICE_APIC_ID.load(Ordering::Acquire));
    }
}
