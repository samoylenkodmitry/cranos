use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;

use crate::gpu_bridge::state::{
    FENCE_POLL_QUIET_UNTIL_NS, GUEST_HINTS_OVERFLOW, GUEST_NVENC_READY_GENS,
    GUEST_VR_BUS_READY_GENS, ServiceState, VR_BUS_CLIENT_COUNT, guest_slot_ready,
    has_any_smp_client_apic, live_nvenc_resource, lock_state, lock_state_ro,
    notify_service_tx_ready,
};

/// Returns `true` when reply bytes are queued for opt-in VR guest `grant`'s `0xD000_5000` RX ring.
#[inline]
pub fn has_guest_nvenc_tx(grant: ClientGrant) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_NVENC_READY_GENS, grant);
    }
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.nvenc.has_guest_tx(grant)
    )
}

/// Drains up to `dst.len()` bytes of `"CNVG"` reply bytes directly into opt-in VR guest `grant`
/// without heap allocation, returning bytes written.
pub fn drain_guest_nvenc_tx_into(grant: ClientGrant, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.nvenc.drain_guest_tx_into(grant, dst),
        ServiceState::Idle => 0,
    }
}

/// Feeds incoming `"CNVG"` request bytes from opt-in VR guest `grant`'s `0xD000_5000` TX queue.
pub fn push_guest_nvenc_rx(grant: ClientGrant, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.nvenc.service_tx_count();
                let bridge_ref = svc.bridge.as_ref();
                let res = svc
                    .nvenc
                    .push_guest_rx(grant, bytes, |g, rh| live_nvenc_resource(bridge_ref, g, rh));
                if svc.nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    crate::power::note_guest_activity(true);
                    wake = true;
                }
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

/// Returns `true` when at least one opt-in VR app guest is attached to `0xD000_6000`.
#[inline]
pub fn has_vr_bus_clients() -> bool {
    VR_BUS_CLIENT_COUNT.load(Ordering::Acquire) > 0
}

/// Returns `true` when `"CVRB"` host->guest bytes are queued for opt-in VR guest `grant`.
#[inline]
pub fn has_guest_vr_bus_tx(grant: ClientGrant) -> bool {
    if !GUEST_HINTS_OVERFLOW.load(Ordering::Acquire) {
        return guest_slot_ready(&GUEST_VR_BUS_READY_GENS, grant);
    }
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.vr_bus.has_guest_tx(grant)
    )
}

/// Drains up to `dst.len()` bytes of `"CVRB"` host->guest bytes directly into `grant` without
/// heap allocation, returning bytes written.
pub fn drain_guest_vr_bus_tx_into(grant: ClientGrant, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.vr_bus.drain_guest_tx_into(grant, dst),
        ServiceState::Idle => 0,
    }
}

/// Feeds incoming `"CVRB"` bytes from opt-in VR guest `grant`'s `0xD000_6000` TX queue.
/// Any malformed or overflowing frame immediately revokes `CNVG` op 7 authorization for `grant`.
pub fn push_guest_vr_bus_rx(grant: ClientGrant, bytes: &[u8]) -> Result<(), String> {
    if bytes.is_empty() {
        return Ok(());
    }
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => match svc.vr_bus.push_guest_rx(grant, bytes) {
                Ok(()) => Ok(()),
                Err(err) => {
                    let _ = svc.nvenc.set_vr_bus_enabled(grant, false);
                    Err(format_display_err("", &err))
                }
            },
            ServiceState::Idle => Err(String::from("GPU-service micro-VM not active")),
        }
    };
    if has_any_smp_client_apic() {
        crate::smp::wake_bsp();
    }
    res
}
