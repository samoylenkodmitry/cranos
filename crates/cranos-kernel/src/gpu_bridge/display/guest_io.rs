use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::gpu_service::{ClientGrant, RevocationId};
use cranos_runtime::venus_bridge::{GuestCompletion, GuestNptAction};

use super::super::state::{
    FENCE_POLL_QUIET_UNTIL_NS, ServiceState, drain_venus_invalidations, lock_state, lock_state_ro,
    notify_service_tx_ready,
};

static LAST_VENUS_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);

/// Nanosecond timestamp of the most recent Venus guest frame or Vulkan command submission.
/// Background LLM GPU re-upload yields while programs actively draw ("windows go first").
pub fn last_venus_present_ns() -> u64 {
    LAST_VENUS_ACTIVITY_NS.load(Ordering::Relaxed)
}

#[inline]
fn record_venus_activity() {
    LAST_VENUS_ACTIVITY_NS.store(crate::cpu::now_nanos(), Ordering::Relaxed);
}

/// Copy an already fenced transfer buffer into private host memory. No
/// guest pointer escapes this VM exit. The bridge lock pins the service
/// arena and excludes revocation through the last read.
pub fn copy_frame(
    grant: ClientGrant,
    address: u64,
    output: &mut [u8],
    translate: impl FnMut(u64) -> Option<(u64, u64)>,
) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    if !svc.service_vm_alive || svc.stopping {
        return false;
    }
    let Some(ranges) = svc
        .bridge
        .as_ref()
        .and_then(|b| b.mapped_ram(grant, address, output.len(), translate))
    else {
        return false;
    };
    let mut remaining = output;
    for range in ranges {
        let len = (range.end - range.start) as usize;
        let (part, rest) = remaining.split_at_mut(len);
        // Only live, identity-mapped service RAM passed mapped_ram. The
        // private destination cannot alias the guest arena.
        unsafe { core::ptr::copy_nonoverlapping(range.start as *const u8, part.as_mut_ptr(), len) };
        remaining = rest;
    }
    let ok = remaining.is_empty();
    if ok {
        record_venus_activity();
    }
    ok
}

/// Submits one VirtIO-GPU `controlq` request from an isolated Venus app guest.
pub fn submit_guest_cmd(
    grant: ClientGrant,
    token: u16,
    req_bytes: &[u8],
    resp_cap: usize,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let (res, grew) = {
                    let bridge = svc
                        .bridge
                        .as_mut()
                        .ok_or_else(|| String::from("GPU-service bridge not initialized"))?;
                    let before = bridge.service_tx_len();
                    let res = bridge.submit_guest_cmd(grant, token, req_bytes, resp_cap);
                    (res, bridge.service_tx_len() > before)
                };
                if grew {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    record_venus_activity();
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
                drain_venus_invalidations(svc);
                res
            }
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if wake {
        FENCE_POLL_QUIET_UNTIL_NS.store(0, Ordering::Release);
        notify_service_tx_ready();
    }
    res
}

/// Takes the most recent bridge-level service error detail for kernel diagnostics.
pub fn take_last_error() -> Option<String> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.take_last_error(),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response or forced NPT unmap action for `grant`.
#[expect(dead_code)]
pub fn pop_guest_completion(grant: ClientGrant) -> Option<GuestCompletion> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.pop_guest_completion(grant),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response into caller buffer `dst` without allocating.
pub fn pop_guest_completion_into(
    grant: ClientGrant,
    dst: &mut [u8],
) -> Option<(u16, usize, Option<GuestNptAction>)> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.pop_guest_completion_into(grant, dst),
        ServiceState::Idle => None,
    }
}

/// Pops the next completed VirtIO-GPU response into caller-owned `reply_dst` (reusing its
/// buffer capacity for zero steady-state allocations), returning `(token, npt_action)`.
pub fn pop_guest_completion_into_vec(
    grant: ClientGrant,
    reply_dst: &mut Vec<u8>,
) -> Option<(u16, Option<GuestNptAction>)> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc
            .bridge
            .as_mut()?
            .pop_guest_completion_vec(grant, reply_dst),
        ServiceState::Idle => None,
    }
}

/// Confirms guest NPT unmap + TLB flush so the supervisor can release its pinned blob.
pub fn confirm_guest_npt_unmapped(rev_id: RevocationId) {
    let mut wake = false;
    if let ServiceState::Active(svc) = &mut *lock_state()
        && let Some(bridge) = svc.bridge.as_mut()
    {
        let before = bridge.service_tx_len();
        let _ = bridge.confirm_guest_npt_unmapped(rev_id);
        wake = bridge.service_tx_len() > before;
    }
    if wake {
        notify_service_tx_ready();
    }
}

/// Permanently quarantines host physical pages if guest NPT unmap failed.
pub fn quarantine_guest_npt_unmap(rev_id: RevocationId) {
    if let ServiceState::Active(svc) = &mut *lock_state()
        && let Some(bridge) = svc.bridge.as_mut()
    {
        bridge.quarantine_guest_npt_unmap(rev_id);
    }
}
