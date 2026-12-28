use alloc::boxed::Box;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_protocol::NvencInitReq;
use cranos_runtime::host_nvenc::{HostNvencEvent, write_scatter_gather_rows};
use cranos_runtime::venus_bridge::VenusBridge;

use super::super::card_rpc::release_host_vr_ref_for;
use super::super::state::{
    ActiveService, DIRECT_GPU_OWNER, FENCE_POLL_QUIET_UNTIL_NS, HOST_SLOT_ACTIVE_WRITERS,
    ServiceState, lock_state, lock_state_ro, notify_service_tx_ready,
};
use super::lifecycle::notify_service_vm_exited_for;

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

/// Initializes one of the 4 independent host-only NVENC channels (`0..4`).
pub fn host_nvenc_init(channel: usize, req: NvencInitReq) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.init_channel(channel, req);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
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

/// Requests a long-term pinned shrink-sealed host-RAM pixel slot (`0` or `1`) on `channel`.
pub fn host_nvenc_alloc_slot(channel: usize, slot_id: u32, pitch_bytes: u32) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.alloc_slot(channel, slot_id, pitch_bytes);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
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

/// Copies packed linear pixel rows into a pinned WB host NVENC slot without holding `GPU_SERVICE`
/// during the copy, guaranteeing writer revocation before `FREE_HOST_SLOT` and before VM RAM
/// reclamation.
pub fn host_nvenc_write_slot_rows(
    channel: usize,
    slot_id: u32,
    src_row_bytes: usize,
    src_stride: usize,
    src: &[u8],
) -> Result<(), String> {
    let mapping = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) if svc.service_vm_alive && !svc.stopping => {
                let mapping = svc.host_nvenc.begin_slot_write(channel, slot_id)?;
                HOST_SLOT_ACTIVE_WRITERS.fetch_add(1, Ordering::SeqCst);
                mapping
            }
            _ => {
                return Err(String::from(
                    "GPU-service micro-VM unavailable for host slot write",
                ));
            }
        }
    };

    struct WriterReleaseGuard {
        channel: usize,
        slot_id: u32,
        slot_generation: u64,
    }
    impl Drop for WriterReleaseGuard {
        fn drop(&mut self) {
            if let ServiceState::Active(svc) = &mut *lock_state() {
                svc.host_nvenc
                    .end_slot_write(self.channel, self.slot_id, self.slot_generation);
            }
            HOST_SLOT_ACTIVE_WRITERS.fetch_sub(1, Ordering::Release);
        }
    }
    let _release = WriterReleaseGuard {
        channel: mapping.channel,
        slot_id: mapping.slot_id,
        slot_generation: mapping.slot_generation,
    };

    write_scatter_gather_rows(
        &mapping.host_ranges,
        mapping.pitch_bytes,
        mapping.height,
        src_row_bytes,
        src_stride,
        src,
        |phys_addr, chunk| {
            // SAFETY: `validate_host_slot_pfn_runs` verified every range lies inside identity-mapped
            // WB GPU-service RAM, `_release` keeps `HOST_SLOT_ACTIVE_WRITERS >= 1` so VM RAM cannot
            // be reclaimed until this copy completes, and `begin_slot_write` enforces exclusive
            // write access while no encode/free is active on this slot.
            unsafe {
                core::ptr::copy_nonoverlapping(chunk.as_ptr(), phys_addr as *mut u8, chunk.len());
            }
        },
    )
}

/// Submits a ready host NVENC slot (`0` or `1`) on `channel` for hardware encoding.
pub fn host_nvenc_encode_slot(
    channel: usize,
    slot_id: u32,
    frame_index: u64,
    force_idr: bool,
) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc
                    .host_nvenc
                    .encode_slot(channel, slot_id, frame_index, force_idr);
                if svc.host_nvenc.service_tx_count() > before {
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

/// Explicitly frees a ready or orphan pinned host NVENC slot (`0` or `1`) after all writers stop.
pub fn host_nvenc_free_slot(channel: usize, slot_id: u32) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.free_slot(channel, slot_id);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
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

/// Shuts down one host NVENC channel (`0..4`). Allocated slots remain pinned as orphans until freed.
pub fn host_nvenc_shutdown(channel: usize) -> Result<(), String> {
    let mut wake = false;
    let res = {
        let mut guard = lock_state();
        match &mut *guard {
            ServiceState::Active(svc) => {
                let before = svc.host_nvenc.service_tx_count();
                let res = svc.host_nvenc.shutdown_channel(channel);
                if svc.host_nvenc.service_tx_count() > before {
                    svc.service_tx_epoch = svc.service_tx_epoch.wrapping_add(1);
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
