use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_sdk::{DriverLaunchMode, MAX_RECEIPT_DETAIL_BYTES, truncate_utf8_bytes};
use cranos_runtime::driver_service::{ServiceChannel, ServiceReply, ServiceRunState};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_driver_service_restarted_detail, format_driver_service_terminated_reason,
};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    format_driver_service_fault_detail, format_service_instance_detail,
};

use crate::driver_host;
use crate::worker::ServiceStepOutcome;
use crate::{cpu, kprintln};

use super::spawn::{
    default_service_args, execute_automated_rollback, handle_iommu_fault_if_detected,
    load_verified_service_elf, load_verified_service_manifest_and_elf, spawn_service_process,
};
use super::state::{
    ManagedService, SERVICE_IDLE_POLL_NS, SERVICE_SLICE_MS, SERVICE_STARTUP_BURST_SLICES,
    supervisor, validate_can_start,
};

// Cooperatively ticks boot service autostart, due crash-restart backoffs, and active persistent
// Ring-3 driver services. Returns `true` ONLY when active work (boot queue, due restart, startup
// burst, or pending/in-flight IPC) needs immediate continuation without entering HLT idle.
pub(crate) fn poll() -> bool {
    let mut sup = supervisor();
    let now_ns = cpu::now_nanos();
    let mut busy = false;

    // 1. Lazy boot autostart: launch at most one persisted service per tick after first frame.
    if let Some(target) = sup.boot_queue.pop_front() {
        // Distinguish genuinely stale targets (uninstalled/upgraded/rolled back before dequeue)
        // from real boot failures on a verified current identity (slot cap, unreadable/corrupt
        // ELF, SHA-256 mismatch, policy rejection, or spawn failure).
        if let Some(manifest) = driver_host::installed_manifest_for_service(&target.name)
            && manifest.launch_mode == DriverLaunchMode::Service
            && manifest.revision == target.revision
            && manifest.elf_sha256 == target.elf_sha256
        {
            let launch_res = validate_can_start(&sup, &manifest.name)
                .and_then(|()| load_verified_service_elf(&manifest))
                .and_then(|elf| {
                    let args = default_service_args(&manifest.name);
                    let run = spawn_service_process(&sup, &manifest, &elf, args.clone())?;
                    Ok((args, run))
                });
            sup.prune_inactive_history(Some(&manifest.name));
            let entry = sup.get_or_insert_service_mut(&manifest);
            entry.revision = manifest.revision;
            entry.elf_sha256 = manifest.elf_sha256;
            match launch_res {
                Ok((args, run)) => {
                    entry.args = args;
                    let inst = run.instance_id;
                    if entry.policy.on_manual_start().is_ok() {
                        entry.last_instance_id = inst;
                        entry.last_error = None;
                        entry.running = Some(run);
                        kprintln!(
                            "[driver] Persistent service '{}' rev={} started (boot autostart, instance={})",
                            manifest.name,
                            manifest.revision,
                            inst
                        );
                        driver_host::record_service_receipt(
                            "boot_service_start",
                            &manifest,
                            true,
                            None,
                            format_service_instance_detail("persistent service started", inst),
                        );
                        busy = true;
                    }
                }
                Err(err) => {
                    if entry.policy.state != ServiceRunState::Quarantined {
                        entry.policy.state = ServiceRunState::Faulted;
                    }
                    kprintln!(
                        "[driver] Persistent service '{}' boot autostart failed: {}",
                        manifest.name,
                        err
                    );
                    driver_host::record_service_receipt(
                        "boot_service_start",
                        &manifest,
                        false,
                        None,
                        truncate_utf8_bytes(&err, MAX_RECEIPT_DETAIL_BYTES),
                    );
                    entry.last_error = Some(err);
                }
            }
        }
        if !sup.boot_queue.is_empty() {
            busy = true;
        }
    }

    // 2. Collect due backoff restarts by index (zero String clones per tick).
    let mut due_indices = core::mem::take(&mut sup.due_scratch);
    due_indices.clear();
    for (idx, s) in sup.services.iter().enumerate() {
        if s.running.is_none() && s.policy.restart_due(now_ns) {
            due_indices.push(idx);
        }
    }
    if !due_indices.is_empty() {
        for idx in due_indices.drain(..) {
            let Some(s) = sup.services.get(idx) else {
                continue;
            };
            let rev = s.revision;
            let sha = s.elf_sha256;
            let launch_res = load_verified_service_manifest_and_elf(&s.name, Some((rev, sha)))
                .and_then(|(manifest, elf)| {
                    let args = s.args.clone();
                    let run = spawn_service_process(&sup, &manifest, &elf, args)?;
                    Ok((manifest, run))
                });
            if let Some(svc) = sup.services.get_mut(idx) {
                match launch_res {
                    Ok((manifest, run)) => {
                        let inst = run.instance_id;
                        svc.policy.on_restart_launched();
                        svc.last_instance_id = inst;
                        svc.last_error = None;
                        svc.running = Some(run);
                        kprintln!(
                            "[driver] service '{}' restarted (attempt={}/{}, instance={})",
                            svc.name,
                            svc.policy.restarts,
                            svc.policy.max_restarts,
                            inst
                        );
                        driver_host::record_service_receipt(
                            "service_restart",
                            &manifest,
                            true,
                            None,
                            format_driver_service_restarted_detail(
                                svc.policy.restarts,
                                svc.policy.max_restarts,
                                inst,
                            ),
                        );
                        busy = true;
                    }
                    Err(err) => {
                        let dec = svc.policy.on_restart_failed(now_ns, false);
                        kprintln!(
                            "[driver] service '{}' restart failed: {} -> {:?}",
                            svc.name,
                            err,
                            dec
                        );
                        svc.last_error = Some(err);
                    }
                }
            }
        }
    }
    sup.due_scratch = due_indices;

    // 3. Round-robin step running services without allocating a key vector on every tick.
    let total = sup.services.len();
    if total == 0 {
        return busy;
    }
    let start_idx = sup.rr_cursor % total;
    sup.rr_cursor = sup.rr_cursor.wrapping_add(1);

    let sup_inner = &mut *sup;
    let teardown_scratch = &mut sup_inner.teardown_scratch;
    let mut pending_rollbacks: Vec<(String, u64)> = Vec::new();
    for svc in sup_inner.services[start_idx..].iter_mut() {
        step_one_service(
            svc,
            now_ns,
            &mut busy,
            teardown_scratch,
            &mut pending_rollbacks,
        );
    }
    for svc in sup_inner.services[..start_idx].iter_mut() {
        step_one_service(
            svc,
            now_ns,
            &mut busy,
            teardown_scratch,
            &mut pending_rollbacks,
        );
    }

    drop(sup);

    // Execute automated watchdog rollbacks strictly outside the `SERVICES` lock to preserve the
    // `SERVICES -> HOST` lock ordering and keep ESP FAT32 persistence lock-free.
    for (name, watchdog_ns) in pending_rollbacks {
        if execute_automated_rollback(&name, watchdog_ns) {
            busy = true;
        }
    }

    busy
}

fn step_one_service(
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
    let Some(run) = svc.running.as_mut() else {
        svc.in_flight_started = None;
        return;
    };

    // Automated watchdog enforcement for stalled/hung Ring-3 services with an in-flight IPC call.
    if svc.watchdog_ns > 0 {
        let in_flight = run
            .proc
            .service_ipc()
            .and_then(ServiceChannel::in_flight_id);
        match in_flight {
            Some(req_id) => {
                let started = match svc.in_flight_started {
                    Some((tracked_id, ts)) if tracked_id == req_id => ts,
                    _ => {
                        svc.in_flight_started = Some((req_id, now_ns));
                        now_ns
                    }
                };
                if now_ns.saturating_sub(started) >= svc.watchdog_ns {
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
                    return;
                }
            }
            None => svc.in_flight_started = None,
        }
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
