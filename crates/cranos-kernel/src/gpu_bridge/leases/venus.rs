use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::{Container, GuestNptAction, VenusBridge};

use crate::npt::NptTable;

use super::super::card_rpc::{close_client_actions, release_client_ref_for};
use super::super::display::{confirm_guest_npt_unmapped, quarantine_guest_npt_unmap};
use super::super::parking;
use super::super::state::{
    ActiveService, DIRECT_GPU_OWNER, MAX_VENUS_CLIENTS, ServiceState, VENUS_CLIENT_QUOTA_BYTES,
    VENUS_SHM_BYTES, VENUS_SHM_GUEST_BASE, VenusGuestInfo, VrBusPeerState, lock_state,
    lock_state_ro, notify_service_tx_ready,
};
use super::lifecycle::notify_service_vm_exited_for;
use super::shaders::container_number;

/// RAII lease representing one isolated Linux app guest connected to the GPU-service micro-VM.
///
/// Must be declared BEFORE the app guest's `NptTable` so even if the guest future is cancelled
/// mid-flight, its `NptTable` drops first (guaranteeing the guest can never re-enter `VMRUN`)
/// before [`VenusClientLease::drop`] closes the client and decrements the service refcount.
pub struct VenusClientLease {
    pub(in crate::gpu_bridge) grant: ClientGrant,
    pub(in crate::gpu_bridge) instance_id: u64,
    pub(in crate::gpu_bridge) shm: ShmWindow,
    pub(in crate::gpu_bridge) nvenc: bool,
    pub(in crate::gpu_bridge) vrbus: bool,
    pub(in crate::gpu_bridge) kept: bool,
    pub(in crate::gpu_bridge) detached: bool,
}

impl VenusClientLease {
    pub const fn grant(&self) -> ClientGrant {
        self.grant
    }

    pub const fn shm(&self) -> ShmWindow {
        self.shm
    }

    pub const fn nvenc_enabled(&self) -> bool {
        self.nvenc
    }

    pub const fn vrbus_enabled(&self) -> bool {
        self.vrbus
    }

    pub const fn guest_info(&self) -> VenusGuestInfo {
        VenusGuestInfo {
            grant: self.grant,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            kept: self.kept,
        }
    }

    /// Explicitly unmaps all active Venus blobs from `npt`, flushes the guest TLB, confirms (or
    /// quarantines) every revocation, closes the client in the GPU-service VM, and decrements the
    /// active client refcount (stopping the GPU-service VM when the last client exits).
    pub fn detach_with_npt(&mut self, npt: &mut NptTable, mut flush_tlb: impl FnMut()) {
        if self.detached {
            return;
        }
        self.detached = true;
        let (unmaps, stays) = parking::leave(self.grant);
        let mut diff: Option<NptDiff> = None;
        for action in unmaps {
            if let GuestNptAction::Unmap {
                revocation_id,
                guest_range,
            } = action
            {
                let d = diff.get_or_insert_with(|| NptDiff {
                    unmap_guest_ranges: Vec::with_capacity(1),
                    map_spans: Vec::new(),
                });
                d.unmap_guest_ranges.clear();
                d.unmap_guest_ranges.push(guest_range);
                if npt.apply_diff(d, &mut flush_tlb).is_ok() {
                    confirm_guest_npt_unmapped(revocation_id);
                } else {
                    quarantine_guest_npt_unmap(revocation_id);
                }
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

impl Drop for VenusClientLease {
    fn drop(&mut self) {
        if self.detached {
            return;
        }
        self.detached = true;
        // Cancellation path: guest NptTable has already dropped while guest is halted.
        let (unmaps, stays) = parking::leave(self.grant);
        for action in unmaps {
            if let GuestNptAction::Unmap { revocation_id, .. } = action {
                confirm_guest_npt_unmapped(revocation_id);
            }
        }
        if !stays {
            release_client_ref_for(self.instance_id);
        }
    }
}

pub(in crate::gpu_bridge) struct AcquireGuard {
    pub(in crate::gpu_bridge) active: bool,
    pub(in crate::gpu_bridge) instance_id: u64,
    pub(in crate::gpu_bridge) grant: Option<ClientGrant>,
}

impl AcquireGuard {
    pub(in crate::gpu_bridge) fn disarm(&mut self) {
        self.active = false;
        self.grant = None;
    }
}

impl Drop for AcquireGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Some(grant) = self.grant.take() {
            let unmaps = close_client_actions(grant);
            for action in unmaps {
                if let GuestNptAction::Unmap { revocation_id, .. } = action {
                    confirm_guest_npt_unmapped(revocation_id);
                }
            }
        }
        release_client_ref_for(self.instance_id);
    }
}

fn has_all_clients() -> bool {
    matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.bridge.as_ref().is_some_and(|b| b.active_client_count() >= MAX_VENUS_CLIENTS))
}

/// Acquires an isolated Venus client grant, booting the on-demand GPU-service micro-VM first if
/// it is not already running. When `nvenc` is `true`, also registers the guest on `0xD000_5000`;
/// when `vrbus` is `true`, also registers it on the `0xD000_6000` `"CVRB"` VR session bus.
/// The service keeps compiled shaders for the next start of `container`. A temporary start has no name here.
/// `clean` names the files from the clean starts of its programs, see
/// [`cranos_runtime::container_shaders::clean_name`].
pub async fn acquire_venus_client(
    binding: Binding,
    container: Option<&str>,
    clean: &[String],
    scanout_w: u32,
    scanout_h: u32,
    nvenc: bool,
    vrbus: bool,
) -> Result<VenusClientLease, String> {
    let shm = ShmWindow::new(VENUS_SHM_GUEST_BASE, VENUS_SHM_BYTES)?;

    // Wait cooperatively if a prior GPU-service instance is finishing its FLR teardown or slot
    // exit, then reserve a client refcount under the SAME write lock so no concurrent
    // `release_client_ref_for()` can transition the service to `stopping` + `TeardownSuspended`
    // in between and no spawn can race with `BAR1` still in `TeardownSuspended`.
    let (need_spawn, instance_id) = loop {
        let decision = {
            let mut guard = lock_state();
            if DIRECT_GPU_OWNER.lock().is_some() {
                return Err(String::from(
                    "physical GPU is owned exclusively by a direct-GPU app; close it first",
                ));
            }
            match &mut *guard {
                ServiceState::Active(svc) if svc.stopping && svc.service_vm_alive => None,
                ServiceState::Active(svc) if svc.service_vm_alive => {
                    if crate::fb::is_bar1_teardown_suspended() {
                        None
                    } else {
                        svc.refcount += 1;
                        Some((false, svc.instance_id))
                    }
                }
                _ => {
                    if crate::tools::is_gpu_service_slot_busy() {
                        None
                    } else if crate::fb::is_bar1_teardown_suspended() {
                        return Err(String::from(
                            "display BAR1 remains suspended after prior GPU teardown",
                        ));
                    } else {
                        let fresh = ActiveService::new();
                        let id = fresh.instance_id;
                        *guard = ServiceState::Active(Box::new(fresh));
                        Some((true, id))
                    }
                }
            }
        };
        if let Some(res) = decision {
            break res;
        }
        cranos_runtime::checkpoint().await;
    };

    let mut rollback = AcquireGuard {
        active: true,
        instance_id,
        grant: None,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

    // Wait cooperatively for the GPU-service VM to finish OP_HELLO.
    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if svc.instance_id != instance_id {
                        return Err(String::from(
                            "GPU-service micro-VM instance replaced during startup",
                        ));
                    }
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from("GPU-service micro-VM exited before handshake"));
                    }
                    svc.bridge
                        .as_ref()
                        .is_some_and(VenusBridge::is_service_ready)
                }
                ServiceState::Idle => {
                    return Err(String::from(
                        "GPU-service micro-VM became idle during startup",
                    ));
                }
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }
    crate::kept_cards::make_place(has_all_clients).await;
    let number = container.and_then(container_number);
    let files = crate::compiled_shaders::of(container, clean).await;

    // Register isolated client worker (OP_CLIENT_OPEN) and opt-in NVENC side channel.
    let grant = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let bridge = svc
                    .bridge
                    .as_mut()
                    .ok_or_else(|| String::from("GPU-service bridge missing"))?;
                let is_known = number.is_some_and(|number| bridge.knows_container(number));
                let own = files.own.as_ref().zip(container).filter(|_| !is_known);
                let clean = files.clean.iter().map(|(name, set)| (set, name.as_str()));
                for (set, name) in own.into_iter().chain(clean) {
                    crate::kprintln!(
                        "[shaders] '{}' gets {} KiB of compiled shaders from '{name}'",
                        container.unwrap_or("a temporary start"),
                        set.len() >> 10
                    );
                }
                let grant = bridge.register_container(
                    shm,
                    VENUS_CLIENT_QUOTA_BYTES,
                    scanout_w,
                    scanout_h,
                    Container {
                        number,
                        files: Some(&files),
                    },
                )?;
                if nvenc && let Err(err) = svc.nvenc.register_client(grant) {
                    let _ = bridge.close_client(grant);
                    return Err(err);
                }
                if vrbus {
                    if let Err(err) = svc.vr_bus.register_client(grant) {
                        if nvenc {
                            svc.nvenc.close_client(grant);
                        }
                        let _ = bridge.close_client(grant);
                        return Err(format_display_err("VR bus registration failed: ", &err));
                    }
                    svc.vr_bus_peers.push(VrBusPeerState::new(grant));
                }
                svc.client_bindings.retain(|&(b, _)| b != binding);
                svc.client_bindings.push((binding, grant));
                if let Some(slot) = svc.client_slots.iter_mut().find(|s| s.is_none()) {
                    *slot = Some(grant);
                } else {
                    svc.client_slots_overflow = true;
                }
                grant
            }
            ServiceState::Idle => return Err(String::from("GPU-service micro-VM unavailable")),
        }
    };
    notify_service_tx_ready();
    rollback.grant = Some(grant);

    // Wait cooperatively for isolated client worker fork + Venus renderer init.
    loop {
        let ready = {
            let guard = lock_state_ro();
            match &*guard {
                ServiceState::Active(svc) => {
                    if let Some(err) = &svc.failed {
                        return Err(err.clone());
                    }
                    if !svc.service_vm_alive {
                        return Err(String::from(
                            "GPU-service micro-VM exited during client open",
                        ));
                    }
                    let Some(bridge) = svc.bridge.as_ref() else {
                        return Err(String::from("GPU-service bridge missing"));
                    };
                    if bridge.is_client_dead(grant) {
                        return Err(String::from(
                            "GPU-service Venus worker failed to initialize",
                        ));
                    }
                    bridge.is_client_ready(grant)
                }
                ServiceState::Idle => return Err(String::from("GPU-service micro-VM unavailable")),
            }
        };
        if ready {
            break;
        }
        cranos_runtime::checkpoint().await;
    }

    rollback.disarm();
    Ok(VenusClientLease {
        grant,
        instance_id,
        shm,
        nvenc,
        vrbus,
        kept: false,
        detached: false,
    })
}
