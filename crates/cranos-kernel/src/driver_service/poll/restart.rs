use cranos_runtime::driver_sdk::{DriverLaunchMode, MAX_RECEIPT_DETAIL_BYTES, truncate_utf8_bytes};
use cranos_runtime::driver_service::ServiceRunState;
use cranos_runtime::kernel_driver_build_intents_hotpath::format_driver_service_restarted_detail;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::format_service_instance_detail;

use crate::{driver_host, kprintln};

use super::super::spawn::{
    default_service_args, load_verified_service_elf, load_verified_service_manifest_and_elf,
    spawn_service_process,
};
use super::super::state::{ServiceSupervisor, validate_can_start};

// Lazy boot autostart: launch at most one persisted service per tick after first frame.
pub(super) fn poll_boot_autostart(sup: &mut ServiceSupervisor, busy: &mut bool) {
    let Some(target) = sup.boot_queue.pop_front() else {
        return;
    };
    // Distinguish genuinely stale targets (uninstalled/upgraded/rolled back before dequeue)
    // from real boot failures on a verified current identity (slot cap, unreadable/corrupt
    // ELF, SHA-256 mismatch, policy rejection, or spawn failure).
    if let Some(manifest) = driver_host::installed_manifest_for_service(&target.name)
        && manifest.launch_mode == DriverLaunchMode::Service
        && manifest.revision == target.revision
        && manifest.elf_sha256 == target.elf_sha256
    {
        let launch_res = validate_can_start(sup, &manifest.name)
            .and_then(|()| load_verified_service_elf(&manifest))
            .and_then(|elf| {
                let args = default_service_args(&manifest.name);
                let run = spawn_service_process(sup, &manifest, &elf, args.clone())?;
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
                    *busy = true;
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
        *busy = true;
    }
}

// Collect due backoff restarts by index (zero String clones per tick).
pub(super) fn poll_due_restarts(sup: &mut ServiceSupervisor, now_ns: u64, busy: &mut bool) {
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
                    let run = spawn_service_process(sup, &manifest, &elf, args)?;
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
                        *busy = true;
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
}
