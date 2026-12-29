use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::vr_livewin_gpucomp_hotpath::write_invalid_connector_err_into;

use super::super::state::{ServiceState, lock_state, lock_state_ro, notify_service_tx_ready};
use super::scanout::apply_modeset_scanout_state;

pub(in crate::gpu_bridge) static DISPLAY_INVENTORY_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Returns an owned snapshot of the GPU service's physical DRM display connectors, if active.
///
/// Callers cache this snapshot on explicit refresh/open rather than invoking it during UI repaints.
pub fn display_outputs_snapshot() -> Option<cranos_runtime::gpu_protocol::displays::DisplayInventory>
{
    let guard = lock_state_ro();
    match &*guard {
        ServiceState::Active(svc) => svc
            .bridge
            .as_ref()
            .and_then(|bridge| bridge.displays().cloned()),
        ServiceState::Idle => None,
    }
}

/// Monotonic counter incremented whenever the GPU service publishes fresh display inventory.
pub fn display_inventory_epoch() -> u64 {
    DISPLAY_INVENTORY_EPOCH.load(Ordering::Acquire)
}

/// Enqueues a non-blocking live display inventory refresh (`HELLO` with `DISPLAY_QUERY`) on
/// the active GPU service so hotplugged monitors and unprobed connectors populate fresh modes.
pub fn request_display_refresh() -> bool {
    let mut wake = false;
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard
            && svc.service_vm_alive
            && !svc.stopping
            && let Some(bridge) = svc.bridge.as_mut()
            && bridge.is_service_ready()
        {
            let before = bridge.service_tx_len();
            if matches!(bridge.request_display_refresh(), Ok(true))
                && bridge.service_tx_len() > before
            {
                svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                wake = true;
            }
        }
    }
    if wake {
        notify_service_tx_ready();
    }
    wake
}

/// Enqueues a non-blocking DRM/KMS mode change on the active GPU service (`OP_DISPLAY_SET_MODE`).
pub fn request_display_mode(
    name: &str,
    enabled: bool,
    width: u32,
    height: u32,
    millihz: u32,
    layout: cranos_runtime::system_config::DisplayLayout,
) -> Result<(), String> {
    let (conn_type, conn_index) =
        cranos_runtime::gpu_protocol::displays::parse_connector_name(name).ok_or_else(|| {
            let mut err = String::with_capacity(36 + name.len());
            write_invalid_connector_err_into(&mut err, name);
            err
        })?;
    let (gw, gh) = crate::fb::screen_dims();
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                if !svc.service_vm_alive || svc.stopping {
                    Err(String::from("GPU service is stopping"))
                } else if let Some(bridge) = svc.bridge.as_mut() {
                    if !bridge.is_service_ready() {
                        Err(String::from("GPU service is still initializing"))
                    } else {
                        let before = bridge.service_tx_len();
                        if enabled
                            && gw > 0
                            && gh > 0
                            && bridge.display_scanout_ready().is_none()
                            && !bridge.display_scanout_setup_inflight()
                        {
                            let _ = bridge.request_display_scanout_setup(gw, gh, gw * 4);
                        }
                        let r = bridge.request_display_set_mode(
                            conn_type,
                            conn_index,
                            width,
                            height,
                            millihz,
                            enabled,
                            layout.wire_bits(),
                        );
                        if bridge.service_tx_len() > before {
                            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                            wake = true;
                        }
                        r.map(|_| ())
                    }
                } else {
                    Err(String::from("GPU bridge unavailable"))
                }
            }
            ServiceState::Idle => Err(String::from(
                "GPU service is idle — click Refresh Displays to start it first",
            )),
        }
    };
    if wake {
        notify_service_tx_ready();
    }
    res
}

/// Drains the completed `OP_DISPLAY_SET_MODE` reply from the GPU service, if ready.
pub fn take_display_mode_result()
-> Option<Result<Option<cranos_runtime::gpu_protocol::displays::DisplayInventory>, String>> {
    let res = match &mut *lock_state() {
        ServiceState::Active(svc) => svc.bridge.as_mut()?.take_display_modeset_result(),
        ServiceState::Idle => None,
    };
    if let Some(Ok(Some(ref inv))) = res {
        let any_active = inv.items.iter().any(|o| o.crtc != 0);
        apply_modeset_scanout_state(any_active);
    }
    res
}
