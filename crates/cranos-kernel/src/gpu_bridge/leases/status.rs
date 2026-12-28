use core::sync::atomic::Ordering;

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{CancelHit, VenusBridge};

use super::super::state::{
    FENCE_POLL_QUIET_UNTIL_NS, MAX_VENUS_CLIENTS, SERVICE_ACTIVE_CLIENTS_HINT, SERVICE_READY_HINT,
    SERVICE_TX_HINT, SERVICE_VENUS_CLIENT_COUNT, SERVICE_WAITING_FENCES_HINT, ServiceState,
    is_service_dedicated_ap, lock_state, lock_state_ro,
};

/// Read the service and its client count under the same lock. A reservation
/// alone does not mean the worker has completed the HELLO handshake.
pub fn desktop_status() -> crate::gpu_status::GpuStatus {
    use crate::gpu_status::GpuStatus;

    let guard = lock_state_ro();
    if crate::iommu::is_quarantined() {
        return GpuStatus::Quarantined;
    }
    match &*guard {
        ServiceState::Idle if crate::nvgpu::is_ready() => GpuStatus::Native,
        ServiceState::Idle => GpuStatus::Idle,
        ServiceState::Active(svc) => GpuStatus::service(
            svc.service_vm_alive,
            svc.failed.is_some(),
            svc.stopping,
            svc.bridge
                .as_ref()
                .filter(|b| b.is_service_ready())
                .map(|b| b.active_client_count() - b.parked_count()),
        ),
    }
}

/// Returns `true` once the GPU-service VM completed its `OP_HELLO` handshake.
#[inline]
pub fn is_service_ready() -> bool {
    SERVICE_READY_HINT.load(Ordering::Acquire)
}

/// The number of programs that can still get the graphics card. A service that does not run has no place.
pub fn free_client_places() -> usize {
    let guard = lock_state_ro();
    match &*guard {
        ServiceState::Active(svc) if is_service_ready() && !svc.stopping => {
            // The model holds the service, not a place.
            MAX_VENUS_CLIENTS.saturating_sub(svc.refcount - usize::from(svc.card_ref_held))
        }
        _ => 0,
    }
}

/// Returns `true` while the GPU-service VM has at least one active Venus or host-VR lease.
#[inline]
pub fn has_active_clients() -> bool {
    SERVICE_ACTIVE_CLIENTS_HINT.load(Ordering::Acquire)
}

/// Lock-free count of currently open Venus graphics clients (including parked renderer workers
/// that still hold VRAM, excluding the LLM compute worker itself).
#[inline]
pub fn active_venus_client_count() -> usize {
    SERVICE_VENUS_CLIENT_COUNT.load(Ordering::Acquire)
}

/// The dedicated GPU VM reads this port on VM exits, including timer wakes
/// from HLT. It can issue a due poll itself while the desktop is drawing.
/// No wake IPI is needed here. This CPU is about to consume the request.
pub fn service_port_ready() -> bool {
    if SERVICE_TX_HINT.load(Ordering::SeqCst) {
        return true;
    }
    if !SERVICE_WAITING_FENCES_HINT.load(Ordering::Acquire) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let quiet_until = FENCE_POLL_QUIET_UNTIL_NS.load(Ordering::Acquire);
    if quiet_until != 0 && now_ns < quiet_until {
        return false;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    if !svc.service_tx_buf.is_empty()
        || svc.card_link.has_message()
        || svc.host_nvenc.has_service_tx()
        || svc.nvenc.has_service_tx()
        || svc.telemetry.has_tx()
    {
        return true;
    }
    let Some(bridge) = svc.bridge.as_mut() else {
        return false;
    };
    if svc.service_vm_alive
        && !svc.stopping
        && is_service_dedicated_ap()
        && bridge.has_waiting_fences()
    {
        let ready = bridge
            .prepare_service_read(now_ns)
            .unwrap_or_else(|_| bridge.has_service_tx());
        if !ready {
            FENCE_POLL_QUIET_UNTIL_NS.store(now_ns.saturating_add(100_000), Ordering::Release);
        }
        return ready;
    }
    bridge.has_service_tx()
}

/// Returns `true` when framed request bytes are queued for the GPU-service VM (`0xD000_5000`).
#[inline]
pub fn has_service_tx() -> bool {
    SERVICE_TX_HINT.load(Ordering::SeqCst)
}

/// Returns `true` when the GPU-service VM has queued RPC requests or teardown work waiting.
pub fn has_urgent_service_work() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc)
            if svc.service_vm_alive
                && (svc.stopping
                    || !svc.service_tx_buf.is_empty()
                    || svc.card_link.pending_message()
                    || svc.host_nvenc.has_service_tx()
                    || svc.nvenc.has_service_tx()
                    || svc.telemetry.has_tx()
                    || svc.bridge.as_ref().is_some_and(VenusBridge::has_service_tx))
    )
}

/// Monotonic counter bumped whenever an app guest enqueues new GPU/NVENC service work.
pub fn service_tx_epoch() -> u64 {
    match &*lock_state_ro() {
        ServiceState::Active(svc) => svc.service_tx_epoch,
        ServiceState::Idle => 0,
    }
}

/// Monotonic counter bumped whenever the GPU-service VM delivers a ready Venus or NVENC reply.
pub fn guest_reply_epoch() -> u64 {
    match &*lock_state_ro() {
        ServiceState::Active(svc) => svc.guest_reply_epoch,
        ServiceState::Idle => 0,
    }
}

/// Returns `true` when the app guest bound to `binding` must not idle-sleep because it has
/// ready Venus completions, queued NVENC reply bytes, or an active hardware NVENC session.
pub fn guest_needs_wakeup(binding: Binding) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    let Some(&(_, grant)) = svc.client_bindings.iter().find(|&&(b, _)| b == binding) else {
        return false;
    };
    svc.bridge
        .as_ref()
        .is_some_and(|b| b.has_guest_ready_completions(grant))
        || svc.nvenc.has_guest_tx(grant)
        || svc.nvenc.has_active_session(grant)
}

/// Returns `(has_active_session, completed_frames)` for an opt-in NVENC app guest.
pub fn nvenc_budget_state(grant: ClientGrant) -> (bool, u64) {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return (false, 0);
    };
    (
        svc.nvenc.has_active_session(grant),
        svc.nvenc.completed_frames(grant),
    )
}

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu_bridge) struct DisplayCancel {
    pub(in crate::gpu_bridge) id: Binding,
    pub(in crate::gpu_bridge) generation: u64,
    pub(in crate::gpu_bridge) seq: u64,
    pub(in crate::gpu_bridge) copies: u64,
    pub(in crate::gpu_bridge) renderer_pending: bool,
}

/// The guest cannot nominate another instance or supply a grant.
pub fn arm_cancel_probe(binding: Binding, display: bool) -> bool {
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    let Some(&(_, grant)) = svc.client_bindings.iter().find(|&&(b, _)| b == binding) else {
        return false;
    };
    svc.bridge.as_mut().is_some_and(|b| {
        if display {
            b.arm_display_probe(grant)
        } else {
            b.arm_unmap_probe(grant)
        }
    })
}

/// Return a snapshot. Dropping the guest re-enters this lock to close the client.
pub fn pending_cancel_probe(instance: u64) -> Option<(Binding, ClientGrant, CancelHit)> {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return None;
    };
    let &(id, grant) = svc
        .client_bindings
        .iter()
        .find(|&&(id, _)| id.instance == instance)?;
    Some((id, grant, svc.bridge.as_ref()?.pending_probe(grant)?))
}

pub fn record_probe_cancel((id, grant, hit): (Binding, ClientGrant, CancelHit)) {
    if let ServiceState::Active(svc) = &mut *lock_state() {
        match hit {
            CancelHit::Unmap(rev) => svc.last_unmap_cancel = Some((id, rev)),
            CancelHit::Display {
                seq,
                copies,
                renderer_pending,
            } => {
                svc.last_display_cancel = Some(DisplayCancel {
                    id,
                    generation: grant.client_generation,
                    seq,
                    copies,
                    renderer_pending,
                });
            }
        }
    }
}

/// Returns `true` when the app guest running `instance` has a completed Venus or NVENC reply ready.
pub fn guest_has_ready_reply_for_instance(instance: u64) -> bool {
    let guard = lock_state_ro();
    let ServiceState::Active(svc) = &*guard else {
        return false;
    };
    svc.client_bindings
        .iter()
        .filter(|&&(b, _)| b.instance == instance)
        .any(|&(_, grant)| {
            svc.bridge
                .as_ref()
                .is_some_and(|b| b.has_guest_ready_completions(grant))
                || svc.nvenc.has_guest_tx(grant)
        })
}
