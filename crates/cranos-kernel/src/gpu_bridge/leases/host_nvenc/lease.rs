use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::venus_bridge::VenusBridge;

use super::super::super::card_rpc::release_host_vr_ref_for;
use super::super::super::state::{
    ActiveService, DIRECT_GPU_OWNER, ServiceState, lock_state, lock_state_ro,
};
use super::super::lifecycle::notify_service_vm_exited_for;

/// RAII lease keeping the on-demand GPU-service micro-VM alive for bare-metal host NVENC
/// encoding even when zero Linux app guests are running.
pub struct HostVrServiceLease {
    active: bool,
    instance_id: u64,
}

impl Drop for HostVrServiceLease {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        release_host_vr_ref_for(self.instance_id);
    }
}

/// Acquires a host-only VR lease on the stateless GPU-service NVENC co-processor, booting the
/// on-demand GPU-service micro-VM if idle and waiting until `OP_HELLO` confirms NVENC is ready.
pub async fn acquire_host_vr_service() -> Result<HostVrServiceLease, String> {
    // Wait for any stopping service, draining host-NVENC session, or finishing VM slot / BAR1
    // teardown and acquire the lease under the SAME write lock so CranVR can never re-attach to
    // a stopping service whose BAR1 is `TeardownSuspended`.
    let (need_spawn, instance_id) = loop {
        let decision = {
            let mut guard = lock_state();
            if DIRECT_GPU_OWNER.lock().is_some() {
                return Err(String::from(
                    "physical GPU is owned exclusively by a direct-GPU app; close it first",
                ));
            }
            match &mut *guard {
                ServiceState::Active(svc)
                    if (svc.stopping && svc.service_vm_alive)
                        || (svc.service_vm_alive
                            && svc.host_nvenc.is_draining()
                            && svc.host_nvenc.has_any_live_state()) =>
                {
                    None
                }
                ServiceState::Active(svc) if svc.service_vm_alive => {
                    if crate::fb::is_bar1_teardown_suspended() {
                        None
                    } else {
                        if svc.host_nvenc.is_draining() {
                            svc.host_nvenc.resume_after_idle_teardown()?;
                        }
                        svc.refcount += 1;
                        svc.host_vr_refs += 1;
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
                        let mut fresh = ActiveService::new();
                        let id = fresh.instance_id;
                        fresh.host_vr_refs = 1;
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

    struct HostAcquireRollback {
        active: bool,
        instance_id: u64,
    }
    impl Drop for HostAcquireRollback {
        fn drop(&mut self) {
            if self.active {
                release_host_vr_ref_for(self.instance_id);
            }
        }
    }
    let mut rollback = HostAcquireRollback {
        active: true,
        instance_id,
    };

    if need_spawn && let Err(err) = crate::tools::start_gpu_service_vm(instance_id) {
        notify_service_vm_exited_for(instance_id, Some(err.clone()));
        return Err(err);
    }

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
                    if svc
                        .bridge
                        .as_ref()
                        .is_some_and(VenusBridge::is_service_ready)
                    {
                        if !svc.host_nvenc.is_nvenc_available() {
                            return Err(String::from(
                                "GPU-service micro-VM reported hardware NVENC unavailable",
                            ));
                        }
                        true
                    } else {
                        false
                    }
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

    rollback.active = false;
    Ok(HostVrServiceLease {
        active: true,
        instance_id,
    })
}
