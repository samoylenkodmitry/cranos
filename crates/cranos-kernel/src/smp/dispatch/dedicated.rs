use core::sync::atomic::Ordering;

use super::super::idle::{AP_IN_CC6, wake_sleeping_ap};
use super::super::lapic::{
    LAPIC_TICKS_PER_MS, PRIMARY_APIC_IDS, PRIMARY_L3_IDS, lapic_timer_ready, wake_ap,
};
use super::super::lifecycle::physical_cores;
use super::state::{ApHandle, DEDICATED_SLOTS, DISPATCH, MAX_WORKERS};

/// Returns `true` when any physical AP core is currently reserved outside `parallel_run`
/// (e.g. GPU-service, Direct-GPU guest, or shared vCPU pool worker).
pub fn has_reserved_dedicated_aps() -> bool {
    let phys = physical_cores().min(MAX_WORKERS);
    (1..phys).any(|slot| DEDICATED_SLOTS[slot].gate.is_reserved())
}

/// Wakes every currently reserved dedicated AP core (vCPU pool workers and dedicated
/// service APs) via LAPIC IPI so sleeping dedicated cores reconcile host-wide policy updates.
pub fn wake_reserved_dedicated_aps() {
    let phys = physical_cores().min(MAX_WORKERS);
    for slot in 1..phys {
        if DEDICATED_SLOTS[slot].gate.is_reserved() {
            let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
            if apic_id != u32::MAX {
                wake_ap(apic_id);
            }
        }
    }
}

/// Returns how many physical AP cores (`1..phys`) are currently free for dedicated VM execution
/// with xAPIC-routable APIC IDs (`< 0xFF`) and an initialized LAPIC preemption timer.
pub fn available_dedicated_aps() -> usize {
    count_aps(|slot| !DEDICATED_SLOTS[slot].gate.is_reserved())
}

/// Returns how many cores can run a guest, also when each one has work now. The graphics service and a local
/// model take some of them for a time. This number stays the same until the power off, so a stored guest
/// fits at each start.
pub fn guest_aps() -> usize {
    count_aps(|_| true)
}

fn count_aps(wanted: impl Fn(usize) -> bool) -> usize {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut count = 0usize;
    for (slot, apic) in PRIMARY_APIC_IDS[..phys].iter().enumerate().skip(1) {
        let apic_id = apic.load(Ordering::Acquire);
        if apic_id < 0xFF && wanted(slot) {
            count += 1;
        }
    }
    count
}

/// Returns the hardware L3 cache domain ID recorded for physical core `slot`.
#[inline]
pub fn ap_l3_domain(slot: usize) -> u32 {
    if slot < MAX_WORKERS {
        PRIMARY_L3_IDS[slot].load(Ordering::Acquire)
    } else {
        0
    }
}

/// Reserves one physical AP core top-down (`phys - 1` down to `1`) for dedicated VM execution.
/// Must be called on BSP. Every returned handle must either be cancelled via
/// [`cancel_unstarted_ap`] or started via [`start_dedicated_aps`] and later released via
/// [`release_dedicated_ap_handle`].
pub fn alloc_dedicated_ap() -> Option<ApHandle> {
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return None;
    }
    for slot in (1..phys).rev() {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && DEDICATED_SLOTS[slot].gate.try_claim() {
            DEDICATED_SLOTS[slot].fn_ptr.store(0, Ordering::Release);
            DEDICATED_SLOTS[slot]
                .ctx_ptr
                .store(core::ptr::null_mut(), Ordering::Release);
            return Some(ApHandle { slot, apic_id });
        }
    }
    None
}

/// Reserves up to `count` physical AP cores clustered into the fewest distinct L3 cache domains
/// (preferring high-slot domains away from BSP), writing allocated handles into `out` and
/// returning the number claimed. Must be called on BSP.
pub fn alloc_dedicated_aps_clustered(count: usize, out: &mut [Option<ApHandle>]) -> usize {
    let want = count.min(out.len());
    if want == 0 {
        return 0;
    }
    let phys = physical_cores().min(MAX_WORKERS);
    if phys < 2 || !lapic_timer_ready() || LAPIC_TICKS_PER_MS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let mut avail = [(0usize, 0u32); MAX_WORKERS];
    let mut avail_len = 0usize;
    for slot in (1..phys).rev() {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && !DEDICATED_SLOTS[slot].gate.is_reserved() {
            avail[avail_len] = (slot, PRIMARY_L3_IDS[slot].load(Ordering::Acquire));
            avail_len += 1;
        }
    }
    let mut chosen = [0usize; MAX_WORKERS];
    let chosen_len = cranos_runtime::ap_service::select_clustered_ap_slots(
        &avail[..avail_len],
        want,
        &mut chosen,
    );
    let mut claimed = 0usize;
    for &slot in &chosen[..chosen_len] {
        let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
        if apic_id < 0xFF && DEDICATED_SLOTS[slot].gate.try_claim() {
            DEDICATED_SLOTS[slot].fn_ptr.store(0, Ordering::Release);
            DEDICATED_SLOTS[slot]
                .ctx_ptr
                .store(core::ptr::null_mut(), Ordering::Release);
            out[claimed] = Some(ApHandle { slot, apic_id });
            claimed += 1;
        }
    }
    claimed
}

/// Cancels a freshly allocated AP handle that was never passed to [`start_dedicated_aps`].
pub fn cancel_unstarted_ap(handle: ApHandle) {
    if handle.slot > 0 && handle.slot < MAX_WORKERS {
        let _ = DEDICATED_SLOTS[handle.slot].gate.cancel_unstarted();
    }
}

/// Dispatches one or more dedicated AP functions in lockstep on previously allocated AP handles.
/// Each AP runs with its own 1000 Hz preemption timer on `idt::AP_SVM_WAKE_VECTOR`.
pub unsafe fn start_dedicated_aps(tasks: &[(ApHandle, extern "C" fn(*mut ()), *mut ())]) {
    if tasks.is_empty() {
        return;
    }
    for &(handle, f, ctx) in tasks {
        if handle.slot > 0 && handle.slot < MAX_WORKERS {
            let slot = &DEDICATED_SLOTS[handle.slot];
            slot.ctx_ptr.store(ctx, Ordering::Release);
            slot.fn_ptr.store(f as usize, Ordering::Release);
        }
    }
    // Wake reserved APs from MWAIT or hardware CC6 without dispatching WorkFn on pooled APs.
    DISPATCH.active_workers.store(0, Ordering::Relaxed);
    DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);
    for &(handle, _, _) in tasks {
        wake_sleeping_ap(handle.slot);
    }
}

/// Returns `true` once the AP owned by `handle` has exited its function and stopped its timer.
pub fn is_ap_done(handle: ApHandle) -> bool {
    handle.slot == 0 || handle.slot >= MAX_WORKERS || DEDICATED_SLOTS[handle.slot].gate.is_done()
}

/// Releases one dedicated AP handle back to `parallel_run` only after the AP has exited,
/// observed release, snapshotted `DISPATCH.epoch`, and acknowledged handback.
pub fn release_dedicated_ap_handle(handle: ApHandle) {
    if handle.slot == 0 || handle.slot >= MAX_WORKERS {
        return;
    }
    let gate = &DEDICATED_SLOTS[handle.slot].gate;
    while !gate.is_done() {
        core::hint::spin_loop();
    }
    if gate.begin_release() {
        // Dekker SeqCst pair with `ap_entry`'s handback sleep wait so an AP that entered
        // CC6/HLT after `mark_ap_done()` wakes immediately to complete handback.
        core::sync::atomic::fence(Ordering::SeqCst);
        wake_sleeping_ap(handle.slot);
        let mut spins = 0u32;
        while gate.is_reserved() {
            spins = spins.wrapping_add(1);
            if (spins & 0x3FFF) == 0 {
                wake_sleeping_ap(handle.slot);
            }
            core::hint::spin_loop();
        }
    }
}

/// The last core that has no work now. It stays free for guests and for [`parallel_run`](super::parallel_run).
pub fn sleeping_core() -> Option<usize> {
    let cores = physical_cores().min(MAX_WORKERS);
    (1..cores)
        .rev()
        .find(|&slot| !DEDICATED_SLOTS[slot].gate.is_reserved())
}

/// Wakes a core for its part of [`crate::memory_check`]. The part must be ready before the call.
pub fn wake_sleeping_core(slot: usize) {
    DISPATCH.background.fetch_add(1, Ordering::SeqCst);
    let apic_id = PRIMARY_APIC_IDS[slot].load(Ordering::Acquire);
    if AP_IN_CC6[slot].load(Ordering::SeqCst) && apic_id != u32::MAX {
        wake_ap(apic_id);
    }
}

/// Wakes so many cores without work for [`crate::spare_work`]. The work must be ready before the call.
pub fn wake_for_spare_work(count: usize) {
    // A write to this line ends a sleep in MWAIT.
    DISPATCH.background.fetch_add(1, Ordering::SeqCst);
    let cores = (1..physical_cores().min(MAX_WORKERS)).rev();
    let asleep = |slot: &usize| {
        !DEDICATED_SLOTS[*slot].gate.is_reserved() && AP_IN_CC6[*slot].load(Ordering::SeqCst)
    };
    for slot in cores.filter(asleep).take(count) {
        wake_sleeping_ap(slot);
    }
}
