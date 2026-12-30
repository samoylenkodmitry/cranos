use core::sync::atomic::Ordering;

use cranos_runtime::venus_bridge::VenusBridge;

use crate::gpu_bridge::leases::{is_service_ready, service_port_ready};
use crate::gpu_bridge::state::{
    ActiveService, SERVICE_HC_WAKE_ARMED, ServiceState, lock_state, lock_state_ro,
    notify_service_tx_ready, refill_service_tx_buf,
};

/// Returns `true` when the GPU-service VM should receive priority scheduling ticks.
///
/// Any live Venus client (`active_client_count() > 0`) communicates with `virgl_render_server`
/// through lockless shared-memory rings (`active_spans > 0`) without touching `0xD000_5000`, so
/// the GPU-service VM must alternate turns with app guests whenever clients are attached. When
/// idle, its `VMEXIT_HLT` handler yields back immediately.
pub fn service_needs_poll() -> bool {
    match &*lock_state_ro() {
        ServiceState::Active(svc) if svc.service_vm_alive => {
            svc.stopping
                || !svc.service_tx_buf.is_empty()
                || svc.card_link.has_pending_ops()
                || svc.host_nvenc.has_pending_ops()
                || svc.nvenc.has_pending_service_ops()
                || (!svc.stopping && svc.telemetry.has_pending())
                || svc
                    .bridge
                    .as_ref()
                    .is_none_or(VenusBridge::needs_service_poll)
        }
        _ => false,
    }
}

/// Cooperatively enqueues `OP_POLL_FENCES` for live clients with pending GPU fences.
pub fn poll_waiting_fences() {
    let now_ns = crate::cpu::now_nanos();
    let enqueued = if let ServiceState::Active(svc) = &mut *lock_state()
        && svc.service_vm_alive
        && !svc.stopping
        && let Some(bridge) = svc.bridge.as_mut()
    {
        bridge
            .poll_waiting_fences_paced(now_ns, cranos_runtime::venus_bridge::FENCE_POLL_INTERVAL_NS)
            .unwrap_or(0)
            > 0
    } else {
        false
    };
    if enqueued {
        notify_service_tx_ready();
    }
}

fn drain_service_tx_locked(svc: &mut ActiveService, dst: &mut [u8]) -> usize {
    let mut copied = 0usize;
    while copied < dst.len() {
        if svc.service_tx_buf.is_empty() && !svc.venus_tx_mid_frame {
            refill_service_tx_buf(svc);
        }
        if svc.service_tx_buf.is_empty() {
            if let Some(bridge) = svc.bridge.as_mut()
                && bridge.has_service_tx()
            {
                let n = bridge.drain_service_tx_into(&mut dst[copied..]);
                copied += n;
                svc.venus_tx_mid_frame = bridge.has_service_tx();
                if n == 0 {
                    break;
                }
                continue;
            }
            svc.venus_tx_mid_frame = false;
            break;
        }
        let rem = dst.len() - copied;
        let (front, back) = svc.service_tx_buf.as_slices();
        let take1 = front.len().min(rem);
        dst[copied..copied + take1].copy_from_slice(&front[..take1]);
        copied += take1;
        let take2 = back.len().min(rem - take1);
        if take2 > 0 {
            dst[copied..copied + take2].copy_from_slice(&back[..take2]);
            copied += take2;
        }
        svc.service_tx_buf.drain(..take1 + take2);
    }
    copied
}

/// Drains up to `dst.len()` bytes of framed requests destined for the GPU-service VM
/// (`0xD000_5000` RX) directly into `dst` without heap allocation, returning bytes written.
pub fn drain_service_tx_into(dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return 0;
    };
    drain_service_tx_locked(svc, dst)
}

/// Drains queued host->service frames into validated guest host-RAM segments `(host_addr, len)`
/// under a single lock acquisition for the direct `HC_GPU_SVC_RECV` hypercall path.
///
/// # Safety
/// Every `(host, len)` entry must point to writable guest RAM owned by the stopped calling vCPU.
pub unsafe fn drain_service_tx_into_raw(segs: &[(usize, usize)]) -> usize {
    if segs.is_empty() || !is_service_ready() || !service_port_ready() {
        return 0;
    }
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return 0;
    };
    let mut total = 0usize;
    for &(host, len) in segs {
        if len == 0 {
            continue;
        }
        let dst = unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
        let n = drain_service_tx_locked(svc, dst);
        total += n;
        if n < len {
            break;
        }
    }
    if total > 0 {
        SERVICE_HC_WAKE_ARMED.store(false, Ordering::Release);
    }
    total
}
