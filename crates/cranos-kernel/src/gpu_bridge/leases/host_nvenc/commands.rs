use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::host_nvenc::{HostNvencEvent, HostNvencPool};

use super::super::super::state::{
    FENCE_POLL_QUIET_UNTIL_NS, ServiceState, lock_state, lock_state_ro, notify_service_tx_ready,
};

fn with_active_nvenc_tx(
    note_activity: bool,
    f: impl FnOnce(&mut HostNvencPool) -> Result<(), String>,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = f(&mut svc.host_nvenc);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                    if note_activity {
                        crate::power::note_guest_activity(true);
                    }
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

/// Initializes one of the 4 independent host-only NVENC channels (`0..4`).
pub fn host_nvenc_init(channel: usize, req: NvencInitReq) -> Result<(), String> {
    with_active_nvenc_tx(false, |nvenc| nvenc.init_channel(channel, req))
}

/// Requests a long-term pinned shrink-sealed host-RAM pixel slot (`0` or `1`) on `channel`.
pub fn host_nvenc_alloc_slot(channel: usize, slot_id: u32, pitch_bytes: u32) -> Result<(), String> {
    with_active_nvenc_tx(false, |nvenc| {
        nvenc.alloc_slot(channel, slot_id, pitch_bytes)
    })
}

/// Submits a ready host NVENC slot (`0` or `1`) on `channel` for hardware encoding.
pub fn host_nvenc_encode_slot(
    channel: usize,
    slot_id: u32,
    frame_index: u64,
    force_idr: bool,
) -> Result<(), String> {
    with_active_nvenc_tx(true, |nvenc| {
        nvenc.encode_slot(channel, slot_id, frame_index, force_idr)
    })
}

/// Explicitly frees a ready or orphan pinned host NVENC slot (`0` or `1`) after all writers stop.
pub fn host_nvenc_free_slot(channel: usize, slot_id: u32) -> Result<(), String> {
    with_active_nvenc_tx(false, |nvenc| nvenc.free_slot(channel, slot_id))
}

/// Shuts down one host NVENC channel (`0..4`). Allocated slots remain pinned as orphans until freed.
pub fn host_nvenc_shutdown(channel: usize) -> Result<(), String> {
    with_active_nvenc_tx(false, |nvenc| nvenc.shutdown_channel(channel))
}

/// Pops the oldest completion event across host NVENC channels.
pub fn pop_host_nvenc_event() -> Option<HostNvencEvent> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.host_nvenc.pop_event(),
        ServiceState::Idle => None,
    }
}

/// Pops the oldest completion event for a specific host NVENC channel (or `ServiceLost`).
#[expect(dead_code)]
pub fn pop_host_nvenc_channel_event(channel: usize) -> Option<HostNvencEvent> {
    match &mut *lock_state() {
        ServiceState::Active(svc) => svc.host_nvenc.pop_channel_event(channel),
        ServiceState::Idle => None,
    }
}

/// Returns `true` when host NVENC channels are ready for bare-metal encoding.
pub fn is_host_nvenc_available() -> bool {
    matches!(
        &*lock_state_ro(),
        ServiceState::Active(svc) if svc.service_vm_alive && svc.host_nvenc.is_nvenc_available()
    )
}
