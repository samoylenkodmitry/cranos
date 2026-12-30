use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_service::{ServiceChannel, ServiceReply};
use cranos_runtime::kernel_driver_build_intents_hotpath::format_driver_service_terminated_reason;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::format_driver_service_fault_detail;

use crate::worker::ServiceStepOutcome;
use crate::{driver_host, kprintln};

use super::super::spawn::handle_iommu_fault_if_detected;
use super::super::state::{
    ManagedService, SERVICE_IDLE_POLL_NS, SERVICE_SLICE_MS, SERVICE_STARTUP_BURST_SLICES,
};

pub(super) fn step_one_service(
    svc: &mut ManagedService,
    now_ns: u64,
    busy: &mut bool,
    teardown_scratch: &mut Vec<ServiceReply>,
    pending_rollbacks: &mut Vec<(String, u64)>,
) {
    // Proactive kernel hardware-IOMMU fault check: kill a hostile persistent PCI driver even
    // if it never voluntarily exits after firing out-of-bounds DMA.
    if handle_iommu_fault_if_detected(svc, now_ns, teardown_scratch) {
        return;
    }
    if svc.running.is_none() {
        svc.in_flight_started = None;
        return;
    }

    if check_ipc_watchdog(svc, now_ns, teardown_scratch, pending_rollbacks) {
        return;
    }

    let Some(run) = svc.running.as_mut() else {
        return;
    };

    let has_ipc = run.proc.service_ipc().is_some_and(ServiceChannel::has_work);
    let has_irq = run.proc.pci_has_pending_irq();
    let startup_burst = run.startup_slices < SERVICE_STARTUP_BURST_SLICES && !run.idle_yielded;
    let poll_due =
        !run.idle_yielded || now_ns.saturating_sub(run.last_step_ns) >= SERVICE_IDLE_POLL_NS;

    if !has_ipc && !has_irq && !startup_burst && !poll_due {
        return;
    }

    run.last_step_ns = now_ns;
    run.startup_slices = run.startup_slices.saturating_add(1);
    let step_res = run
        .proc
        .step_service_slice(&mut run.workspace, SERVICE_SLICE_MS);
    match step_res {
        Ok(ServiceStepOutcome::IdleYielded) => {
            run.idle_yielded = true;
            let _ = handle_iommu_fault_if_detected(svc, now_ns, teardown_scratch);
        }
        Ok(ServiceStepOutcome::Running) => {
            run.idle_yielded = false;
            let keep_busy = has_ipc || has_irq || run.startup_slices < SERVICE_STARTUP_BURST_SLICES;
            if handle_iommu_fault_if_detected(svc, now_ns, teardown_scratch) {
                return;
            }
            if keep_busy {
                *busy = true;
            }
        }
        Ok(ServiceStepOutcome::Exited {
            exit_code,
            fault_vector,
            fault_rip,
        }) => {
            handle_service_exit(
                svc,
                now_ns,
                exit_code,
                fault_vector,
                fault_rip,
                teardown_scratch,
                pending_rollbacks,
            );
        }
        Err(err) => {
            svc.in_flight_started = None;
            let snap = svc
                .teardown_running(-1, None, 0, &err, teardown_scratch)
                .unwrap_or_default();
            let _ = svc
                .policy
                .on_unexpected_exit(now_ns, snap.hardware_quarantined());
            svc.last_error = Some(err);
        }
    }
}

// Automated watchdog enforcement for stalled/hung Ring-3 services with an in-flight IPC call.
fn check_ipc_watchdog(
    svc: &mut ManagedService,
    now_ns: u64,
    teardown_scratch: &mut Vec<ServiceReply>,
    pending_rollbacks: &mut Vec<(String, u64)>,
) -> bool {
    if svc.watchdog_ns == 0 {
        return false;
    }
    let in_flight = svc
        .running
        .as_mut()
        .and_then(|run| run.proc.service_ipc())
        .and_then(ServiceChannel::in_flight_id);
    let Some(req_id) = in_flight else {
        svc.in_flight_started = None;
        return false;
    };
    let started = match svc.in_flight_started {
        Some((tracked_id, ts)) if tracked_id == req_id => ts,
        _ => {
            svc.in_flight_started = Some((req_id, now_ns));
            now_ns
        }
    };
    if now_ns.saturating_sub(started) < svc.watchdog_ns {
        return false;
    }

    svc.in_flight_started = None;
    let snap = svc
        .teardown_running(-1, None, 0, "watchdog timeout", teardown_scratch)
        .unwrap_or_default();
    let hw_quarantined = snap.hardware_quarantined();
    let _ = svc.policy.on_unexpected_exit(now_ns, hw_quarantined);
    let name = svc.name.as_str();
    kprintln!(
        "[driver] service '{}' killed by watchdog (revoked={} active_grants_after={} leaked={})",
        name,
        snap.total_revoked,
        snap.active_grants_after,
        snap.leaked_bytes
    );
    let can_rollback = svc.auto_rollback
        && !hw_quarantined
        && driver_host::installed_manifest_for_service(name)
            .is_some_and(|m| m.rollback_revision.is_some());
    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
        driver_host::record_service_receipt(
            "service_watchdog",
            &manifest,
            false,
            None,
            format_driver_service_fault_detail(
                "watchdog timeout",
                snap.total_revoked,
                snap.active_grants_after,
                snap.leaked_bytes,
                svc.policy.state.as_str(),
            ),
        );
    }
    svc.last_error = Some(String::from("watchdog timeout"));
    if can_rollback {
        svc.policy.on_manual_stop(false);
        pending_rollbacks.push((svc.name.clone(), svc.watchdog_ns));
    }
    true
}

fn handle_service_exit(
    svc: &mut ManagedService,
    now_ns: u64,
    exit_code: i32,
    fault_vector: Option<u64>,
    fault_rip: u64,
    teardown_scratch: &mut Vec<ServiceReply>,
    pending_rollbacks: &mut Vec<(String, u64)>,
) {
    svc.in_flight_started = None;
    let reason = format_driver_service_terminated_reason(exit_code, fault_vector);
    // CRITICAL: teardown_running revokes every grant, tears down PCI/IOMMU/MSI,
    // quiesces USB, and frees all Ring-3 pages BEFORE restart policy runs.
    let snap = svc
        .teardown_running(
            exit_code,
            fault_vector,
            fault_rip,
            &reason,
            teardown_scratch,
        )
        .unwrap_or_default();
    let hw_quarantined = snap.hardware_quarantined();
    let dec = svc.policy.on_unexpected_exit(now_ns, hw_quarantined);
    let name = svc.name.as_str();
    kprintln!(
        "[driver] service '{}' terminated exit={} fault={:?} revoked={} active_grants_after={} leaked={} hw_quarantined={} -> {:?}",
        name,
        exit_code,
        fault_vector,
        snap.total_revoked,
        snap.active_grants_after,
        snap.leaked_bytes,
        hw_quarantined,
        dec
    );
    let can_rollback = svc.auto_rollback
        && !hw_quarantined
        && (fault_vector.is_some() || exit_code != 0)
        && driver_host::installed_manifest_for_service(name)
            .is_some_and(|m| m.rollback_revision.is_some());
    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
        driver_host::record_service_receipt(
            "service_fault",
            &manifest,
            false,
            fault_vector,
            format_driver_service_fault_detail(
                &reason,
                snap.total_revoked,
                snap.active_grants_after,
                snap.leaked_bytes,
                svc.policy.state.as_str(),
            ),
        );
    }
    svc.last_error = Some(reason);
    if can_rollback {
        svc.policy.on_manual_stop(false);
        pending_rollbacks.push((svc.name.clone(), svc.watchdog_ns));
    }
}
