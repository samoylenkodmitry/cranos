use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::venus_bridge::{GuestNptAction, VenusBridge};

use crate::gpu_bridge::display::reset_drm_scanout_state;
use crate::gpu_bridge::state::{
    ActiveService, ServiceState, drain_venus_invalidations, lock_state, notify_service_tx_ready,
};
use crate::vr_runtime;

pub(in crate::gpu_bridge) fn close_client_actions(grant: ClientGrant) -> Vec<GuestNptAction> {
    let mut detached_vr_game = false;
    let actions = match &mut *lock_state() {
        ServiceState::Active(svc) => {
            svc.client_bindings.retain(|&(_, g)| g != grant);
            for slot in &mut svc.client_slots {
                if *slot == Some(grant) {
                    *slot = None;
                }
            }
            svc.nvenc.close_client(grant);
            svc.vr_bus.close_client(grant);
            svc.vr_bus_peers.retain(|p| p.grant != grant);
            if svc.vr_bus_attached == Some(grant) {
                svc.vr_bus_attached = None;
                for other in &mut svc.vr_bus_peers {
                    other.last_session_epoch = 0;
                }
                detached_vr_game = true;
            }
            let actions = svc
                .bridge
                .as_mut()
                .and_then(|b| b.close_client(grant).ok())
                .unwrap_or_default();
            drain_venus_invalidations(svc);
            actions
        }
        ServiceState::Idle => Vec::new(),
    };
    crate::nvgpu_card::clear_shared_card_unsupported();
    if detached_vr_game {
        vr_runtime::on_game_detached();
    }
    notify_service_tx_ready();
    actions
}

pub(in crate::gpu_bridge) fn release_host_vr_ref_for(instance_id: u64) {
    let mut wake_tx = false;
    let mut started_stopping = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                svc.host_vr_refs = svc.host_vr_refs.saturating_sub(1);
                if svc.host_vr_refs == 0
                    && svc.service_vm_alive
                    && svc.host_nvenc.has_any_live_state()
                {
                    let before = svc.host_nvenc.service_tx_count();
                    svc.host_nvenc.begin_teardown_all();
                    if svc.host_nvenc.service_tx_count() > before {
                        svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
                        wake_tx = true;
                    }
                }
                let (started, reset) = release_ref_locked(svc);
                started_stopping = started;
                reset
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    if wake_tx || started_stopping {
        notify_service_tx_ready();
    }
}

fn begin_service_stop(svc: &mut ActiveService) -> bool {
    if svc.stopping {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    svc.host_teardown_start_ns = Some(now_ns);
    if svc.service_vm_alive {
        if let Some(generation) = svc
            .bar1_generation
            .or_else(crate::fb::active_service_bar1_generation)
        {
            crate::fb::suspend_bar1_for_teardown_generation(generation);
        }
        if svc.host_nvenc.has_any_live_state() || !svc.card_link.is_closed() {
            if svc.host_nvenc.has_any_live_state() {
                svc.host_nvenc.begin_teardown_all();
            }
            if !svc.card_link.is_closed() {
                svc.card_link.leave();
                let _ = svc.card_link.has_message();
            }
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        } else if let Some(bridge) = svc.bridge.as_mut() {
            bridge.begin_renderer_drain(now_ns);
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        }
    }
    svc.stopping = true;
    true
}

pub(in crate::gpu_bridge) fn release_ref_locked(svc: &mut ActiveService) -> (bool, bool) {
    svc.refcount = svc.refcount.saturating_sub(1);
    let mut started_stopping = false;
    if svc.refcount == 0 {
        // Keep a healthy GPU-service VM resident whenever it owns the host's physical
        // display GPU — including during `ProbingSuspended` before `OP_HELLO` or BSP
        // BAR1 verification completes! Stopping and running PCIe FLR on Turing resets
        // PDISP (eDP/HDMI scanout) and leaves the physical panel permanently dark even
        // after GFW devinit restores CPU BAR1 writes. Keeping it resident lets startup
        // finish cleanly, restores live BAR1 scanout, and eliminates cold GPU start.
        let keep_resident = svc.service_vm_alive
            && svc.failed.is_none()
            && crate::fb::service_owns_physical_display();
        if !keep_resident {
            started_stopping = begin_service_stop(svc);
        }
    }
    (started_stopping, svc.refcount == 0 && !svc.service_vm_alive)
}

/// Explicitly stops an idle resident GPU-service micro-VM when zero clients remain attached.
/// Refuses to stop a healthy display-owning GPU-service unless `force` is `true`, because
/// tearing it down runs PCIe FLR on Turing and resets `PDISP` (blanking eDP/HDMI until reboot).
/// With `force` the closed programs lose the card that they keep, so they start new.
pub fn stop_idle_service(force: bool) -> Result<bool, String> {
    crate::kept_cards::end_prepared();
    let started_stopping = {
        let mut guard = lock_state();
        let (started, should_reset) = match &mut *guard {
            ServiceState::Idle => return Ok(false),
            ServiceState::Active(svc) => {
                let kept = svc.bridge.as_ref().map_or(0, VenusBridge::parked_count);
                if svc.refcount > kept {
                    return Err(String::from(
                        "GPU service has active clients; close them first",
                    ));
                }
                if !force && kept > 0 {
                    return Err(String::from(
                        "closed programs keep the graphics card; end them first, or pass force=true to start them new",
                    ));
                }
                if !force
                    && svc.service_vm_alive
                    && svc.failed.is_none()
                    && crate::fb::service_owns_physical_display()
                {
                    return Err(String::from(
                        "refusing to stop display-owning GPU-service (PCIe FLR blanks physical panel); pass force=true to override",
                    ));
                }
                let started = begin_service_stop(svc);
                (started, !svc.service_vm_alive)
            }
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
        started
    };
    if started_stopping {
        notify_service_tx_ready();
    }
    Ok(started_stopping)
}

pub(in crate::gpu_bridge) fn release_client_ref_for(instance_id: u64) {
    let mut started_stopping = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                let (started, reset) = release_ref_locked(svc);
                started_stopping = started;
                reset
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    if started_stopping {
        notify_service_tx_ready();
    }
}
