use alloc::string::String;
use core::num::NonZeroU64;

use cranos_runtime::container_shaders::StartFiles;
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::Container;

use super::super::super::state::{
    ServiceState, VENUS_CLIENT_QUOTA_BYTES, VrBusPeerState, lock_state,
};

pub(super) struct ClientRegistration<'a> {
    pub(super) binding: Binding,
    pub(super) container: Option<&'a str>,
    pub(super) number: Option<NonZeroU64>,
    pub(super) files: &'a StartFiles,
    pub(super) shm: ShmWindow,
    pub(super) scanout_w: u32,
    pub(super) scanout_h: u32,
    pub(super) nvenc: bool,
    pub(super) vrbus: bool,
}

pub(super) fn register_client(reg: ClientRegistration<'_>) -> Result<ClientGrant, String> {
    let mut guard = lock_state();
    match &mut *guard {
        ServiceState::Active(svc) => {
            let bridge = svc
                .bridge
                .as_mut()
                .ok_or_else(|| String::from("GPU-service bridge missing"))?;
            let is_known = reg
                .number
                .is_some_and(|number| bridge.knows_container(number));
            let own = reg
                .files
                .own
                .as_ref()
                .zip(reg.container)
                .filter(|_| !is_known);
            let clean = reg
                .files
                .clean
                .iter()
                .map(|(name, set)| (set, name.as_str()));
            for (set, name) in own.into_iter().chain(clean) {
                crate::kprintln!(
                    "[shaders] '{}' gets {} KiB of compiled shaders from '{name}'",
                    reg.container.unwrap_or("a temporary start"),
                    set.len() >> 10
                );
            }
            let grant = bridge.register_container(
                reg.shm,
                VENUS_CLIENT_QUOTA_BYTES,
                reg.scanout_w,
                reg.scanout_h,
                Container {
                    number: reg.number,
                    files: Some(reg.files),
                },
            )?;
            if reg.nvenc
                && let Err(err) = svc.nvenc.register_client(grant)
            {
                let _ = bridge.close_client(grant);
                return Err(err);
            }
            if reg.vrbus {
                if let Err(err) = svc.vr_bus.register_client(grant) {
                    if reg.nvenc {
                        svc.nvenc.close_client(grant);
                    }
                    let _ = bridge.close_client(grant);
                    return Err(format_display_err("VR bus registration failed: ", &err));
                }
                svc.vr_bus_peers.push(VrBusPeerState::new(grant));
            }
            svc.client_bindings.retain(|&(b, _)| b != reg.binding);
            svc.client_bindings.push((reg.binding, grant));
            if let Some(slot) = svc.client_slots.iter_mut().find(|s| s.is_none()) {
                *slot = Some(grant);
            } else {
                svc.client_slots_overflow = true;
            }
            Ok(grant)
        }
        ServiceState::Idle => Err(String::from("GPU-service micro-VM unavailable")),
    }
}
