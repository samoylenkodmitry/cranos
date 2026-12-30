use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::gpu_service::{ClientGrant, ShmWindow};
use cranos_runtime::surface::Binding;
use cranos_runtime::venus_bridge::VenusBridge;

use super::super::super::state::{
    ActiveService, DIRECT_GPU_OWNER, MAX_VENUS_CLIENTS, ServiceState, VENUS_SHM_BYTES,
    VENUS_SHM_GUEST_BASE, lock_state, lock_state_ro, notify_service_tx_ready,
};
use super::super::lifecycle::notify_service_vm_exited_for;
use super::super::shaders::container_number;
use super::guard::AcquireGuard;
use super::lease::VenusClientLease;
use super::register::{ClientRegistration, register_client};

fn has_all_clients() -> bool {
    matches!(&*lock_state_ro(), ServiceState::Active(svc)
        if svc.bridge.as_ref().is_some_and(|b| b.active_client_count() >= MAX_VENUS_CLIENTS))
}

async fn reserve_service_slot() -> Result<(bool, u64), String> {
    // Wait cooperatively if a prior GPU-service instance is finishing its FLR teardown or slot
    // exit, then reserve a client refcount under the SAME write lock so no concurrent
    // `release_client_ref_for()` can transition the service to `stopping` + `TeardownSuspended`
    // in between and no spawn can race with `BAR1` still in `TeardownSuspended`.
    loop {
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
            return Ok(res);
        }
        cranos_runtime::checkpoint().await;
    }
}

async fn wait_for_service_ready(instance_id: u64) -> Result<(), String> {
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
            return Ok(());
        }
        cranos_runtime::checkpoint().await;
    }
}

async fn wait_for_client_ready(grant: ClientGrant) -> Result<(), String> {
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
            return Ok(());
        }
        cranos_runtime::checkpoint().await;
    }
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
    let (need_spawn, instance_id) = reserve_service_slot().await?;

    let mut rollback = AcquireGuard {
        active: true,
        instance_id,
        grant: None,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

    wait_for_service_ready(instance_id).await?;
    crate::kept_cards::make_place(has_all_clients).await;
    let number = container.and_then(container_number);
    let files = crate::compiled_shaders::of(container, clean).await;

    // Register isolated client worker (OP_CLIENT_OPEN) and opt-in NVENC side channel.
    let grant = register_client(ClientRegistration {
        binding,
        container,
        number,
        files: &files,
        shm,
        scanout_w,
        scanout_h,
        nvenc,
        vrbus,
    })?;
    notify_service_tx_ready();
    rollback.grant = Some(grant);

    wait_for_client_ready(grant).await?;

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
