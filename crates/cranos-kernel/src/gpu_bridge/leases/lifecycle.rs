use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_protocol::ServiceBackingRegions;
use cranos_runtime::venus_bridge::{RENDERER_DRAIN_TIMEOUT_NS, RendererDrain, VenusBridge};

use crate::vr_runtime;

use super::super::display::reset_drm_scanout_state;
use super::super::parking;
use super::super::state::{
    HOST_SLOT_ACTIVE_WRITERS, LAST_RENDERER_DRAIN, MAX_VENUS_CLIENTS, SERVICE_STOPPING_HINT,
    ServiceState, grantable_service_bar1, is_service_dedicated_ap, lock_state,
};

/// RAII guard bound to the GPU-service VM's `GuestRam` lifetime.
///
/// Must be declared AFTER `ram` so dropping it invalidates every host NVENC slot handle and
/// confirms zero active CPU writers BEFORE `ram` is returned to the VM arena.
pub struct ServiceBackingGuard {
    active: bool,
}

impl Drop for ServiceBackingGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        invalidate_service_backing();
    }
}

fn invalidate_service_backing() {
    let card_held = {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let held = svc.card_link.service_dead();
            svc.host_nvenc.mark_service_dead();
            svc.telemetry.clear_inflight();
            if let Some(bridge) = svc.bridge.as_mut() {
                bridge.release_all_host_slot_spans();
            }
            svc.service_tx_buf.clear();
            held
        } else {
            Vec::new()
        }
    };
    while HOST_SLOT_ACTIVE_WRITERS.load(Ordering::Acquire) != 0
        || card_held.iter().any(|m| !m.is_free())
    {
        core::hint::spin_loop();
    }
}

/// Initializes the [`VenusBridge`], [`HostNvencPool`], and [`CardLink`] backing once the GPU-service VM has
/// allocated its guest RAM and BAR1, returning an RAII guard that invalidates all host handles
/// before VM RAM is reclaimed.
pub fn attach_service_backing(
    service_ram_hpa: u64,
    service_ram_bytes: u64,
    gpu_bar1: Option<(Range<u64>, u64)>,
) -> Result<ServiceBackingGuard, String> {
    let console_geom = crate::fb::console_geometry();
    let regions = ServiceBackingRegions {
        service_ram_hpa,
        service_ram_bytes,
        gpu_bar1: grantable_service_bar1(gpu_bar1.clone(), console_geom),
    };
    let host_regions = regions.clone();
    let card_regions = regions.clone();
    let mut bridge = VenusBridge::new(regions, MAX_VENUS_CLIENTS)?;
    bridge.set_fence_clock(crate::cpu::now_nanos);
    let service_generation = bridge.service_generation();
    let mut guard = lock_state();
    match &mut *guard {
        ServiceState::Active(svc) => {
            svc.console_geom = console_geom;
            svc.raw_bar1 = gpu_bar1;
            svc.host_nvenc
                .attach_backing(host_regions, service_generation);
            svc.card_link.attach(card_regions);
            svc.bridge = Some(bridge);
            crate::nvgpu_card::clear_shared_card_unsupported();
            Ok(ServiceBackingGuard { active: true })
        }
        ServiceState::Idle => Err(String::from("GPU-service state idle during backing attach")),
    }
}

/// Updates the GPU-service VM's live BAR1 mapping after guest PCI BAR enumeration/relocation.
pub fn update_service_bar1(gpu_bar1: Option<(Range<u64>, u64)>) {
    let run_on_bsp = !is_service_dedicated_ap();
    {
        let mut guard = lock_state();
        if let ServiceState::Active(svc) = &mut *guard {
            let grantable = grantable_service_bar1(gpu_bar1.clone(), svc.console_geom);
            svc.raw_bar1 = gpu_bar1.clone();
            if let Some(bridge) = svc.bridge.as_mut() {
                bridge.set_gpu_bar1(grantable);
            }
            if !run_on_bsp {
                svc.pending_bar1_changed = Some(gpu_bar1);
                drop(guard);
                crate::smp::wake_bsp();
                return;
            }
        }
    }
    if run_on_bsp {
        crate::fb::on_service_bar1_changed(gpu_bar1);
    } else {
        crate::smp::wake_bsp();
    }
}

/// Called when the GPU-service micro-VM `instance_id` exits (clean shutdown or fault).
/// Ignores stale exit notifications from an earlier instance and suspends BAR1 atomically
/// inside `GPU_SERVICE -> BAR1_CONSOLE` lock order.
pub fn notify_service_vm_exited_for(instance_id: u64, error: Option<String>) {
    let mut detached_vr_game = false;
    {
        let mut guard = lock_state();
        let should_reset = match &mut *guard {
            ServiceState::Active(svc) if svc.instance_id == instance_id => {
                if svc.service_vm_alive
                    && let Some(generation) = svc
                        .bar1_generation
                        .or_else(crate::fb::active_service_bar1_generation)
                {
                    crate::fb::suspend_bar1_for_teardown_generation(generation);
                }
                svc.service_vm_alive = false;
                svc.stopping = true;
                svc.raw_bar1 = None;
                if let Some(err) = error {
                    svc.failed = Some(err);
                }
                if let Some(bridge) = svc.bridge.as_mut() {
                    bridge.release_all_host_slot_spans();
                    bridge.mark_service_dead();
                }
                parking::service_ended(svc);
                let outcome = match svc.bridge.as_ref().map(VenusBridge::renderer_drain) {
                    Some(RendererDrain::Confirmed) => "confirmed",
                    Some(RendererDrain::Rejected) => "rejected",
                    Some(RendererDrain::TimedOut) => "timeout",
                    Some(RendererDrain::Legacy) => "legacy",
                    _ => "interrupted",
                };
                *LAST_RENDERER_DRAIN.lock() = outcome;
                let _ = svc.card_link.service_dead();
                if svc.card_ref_held {
                    svc.card_ref_held = false;
                    svc.refcount = svc.refcount.saturating_sub(1);
                }
                svc.host_nvenc.mark_service_dead();
                svc.nvenc.mark_service_dead();
                svc.telemetry.clear_inflight();
                if svc.vr_bus_attached.take().is_some() {
                    detached_vr_game = true;
                }
                for peer in svc.vr_bus_peers.drain(..) {
                    svc.vr_bus.close_client(peer.grant);
                }
                svc.client_bindings.clear();
                svc.service_tx_buf.clear();
                svc.invalidated_scratch.clear();
                svc.refcount == 0
            }
            _ => false,
        };
        if should_reset {
            reset_drm_scanout_state();
            *guard = ServiceState::Idle;
        }
    }
    crate::nvgpu_card::clear_shared_card_unsupported();
    if detached_vr_game {
        vr_runtime::on_game_detached();
    }
}

/// Stop VMRUN only after host NVENC pins free and the negotiated renderer drain or its deadline.
/// The stopping flag already excludes new leases during this interval.
#[inline]
pub fn is_service_stopping() -> bool {
    if !SERVICE_STOPPING_HINT.load(Ordering::SeqCst) {
        return false;
    }
    let now_ns = crate::cpu::now_nanos();
    let mut guard = lock_state();
    let ServiceState::Active(svc) = &mut *guard else {
        return false;
    };
    if !svc.stopping {
        return false;
    }
    if svc.host_nvenc.has_any_live_state() || !svc.card_link.is_closed() {
        if svc.host_nvenc.has_any_live_state() {
            svc.host_nvenc.advance_teardown();
        }
        if !svc.card_link.is_closed() {
            svc.card_link.leave();
            let _ = svc.card_link.has_message();
        }
        let start = *svc.host_teardown_start_ns.get_or_insert(now_ns);
        return now_ns.saturating_sub(start) >= RENDERER_DRAIN_TIMEOUT_NS;
    }
    if svc.service_vm_alive
        && let Some(bridge) = svc.bridge.as_mut()
    {
        if bridge.renderer_drain() == RendererDrain::Available {
            bridge.begin_renderer_drain(now_ns);
            svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
        }
        return !bridge.waiting_for_renderers(now_ns);
    }
    true
}
