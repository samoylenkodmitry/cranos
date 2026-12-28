use alloc::{string::String, vec::Vec};

use cranos_runtime::driver_service::ServiceRunState;
use cranos_runtime::kernel_driver_build_intents_hotpath::parse_driver_service_start_request;
use cranos_runtime::kernel_services_hotpath::{
    DriverServiceStopView, write_driver_service_start_ok_json, write_driver_service_stop_ok_json,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    format_driver_service_stop_detail, format_service_instance_detail, parse_named_driver_request,
};

use crate::driver_host;
use crate::kprintln;
use crate::process;

use super::spawn::{
    default_service_args, load_verified_service_manifest_and_elf, spawn_service_process,
};
use super::state::{BootServiceTarget, ServiceTeardownSnapshot, supervisor, validate_can_start};

// Checks whether any requested USB `(instance_id, interface)` pair is already owned by an active
// persistent Ring-3 driver service.
pub(crate) fn check_usb_interfaces_available(requested: &[(u64, u8)]) -> Result<(), String> {
    if requested.is_empty() {
        return Ok(());
    }
    supervisor().check_usb_free(requested, None)
}

// Queues persisted `launch_mode == Service` drivers for lazy post-frame boot autostart.
pub(crate) fn queue_boot_services(targets: Vec<(String, u32, [u8; 32])>) {
    let mut sup = supervisor();
    sup.boot_queue.clear();
    for (name, revision, elf_sha256) in targets {
        sup.boot_queue.push_back(BootServiceTarget {
            name,
            revision,
            elf_sha256,
        });
    }
}

// Stops and tears down any running or backoff-scheduled service for `name` BEFORE an upgrade,
// rollback, or uninstall mutates the persistent registry.
pub(crate) fn stop_for_lifecycle_change(name: &str, reason: &str) {
    let mut sup_guard = supervisor();
    let sup = &mut *sup_guard;
    sup.boot_queue.retain(|t| t.name != name);
    let Ok(idx) = sup.find_service_idx(name) else {
        return;
    };
    let snap = sup.services[idx].teardown_running(0, None, 0, reason, &mut sup.teardown_scratch);
    let hw_quarantined = snap
        .as_ref()
        .is_some_and(ServiceTeardownSnapshot::hardware_quarantined);
    sup.services[idx].policy.on_manual_stop(hw_quarantined);
    if let Some(ref s) = snap {
        kprintln!(
            "[driver] service '{}' stopped ({reason}) revoked={} active_grants_after={} leaked={}",
            name,
            s.total_revoked,
            s.active_grants_after,
            s.leaked_bytes
        );
    }
    if sup.services[idx].policy.state != ServiceRunState::Quarantined {
        let removed = sup.services.remove(idx);
        sup.retire_replies(name, removed.archived_replies);
    }
}

/// Starts a persistent Ring-3 driver service for an installed `launch_mode == Service` driver.
pub fn start_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let req = parse_driver_service_start_request(body, &mut scratch)?;
    let name = req.name;
    let args = req.args.unwrap_or_else(|| default_service_args(name));
    let watchdog_ms = cranos_runtime::tool_json_hotpath::extract_json_u64(body, "watchdog_ms")
        .map_or(0, |ms| ms.clamp(50, 30_000));
    let auto_rollback = cranos_runtime::tool_json_hotpath::extract_json_bool(body, "auto_rollback")
        .unwrap_or(false);

    validate_can_start(&supervisor(), name)?;
    let (manifest, elf) = load_verified_service_manifest_and_elf(name, None)?;
    let mut sup = supervisor();
    validate_can_start(&sup, name)?;

    let run = spawn_service_process(&sup, &manifest, &elf, args.clone())?;
    let instance_id = run.instance_id;
    let active_grants = run.proc.active_grant_count();
    sup.prune_inactive_history(Some(&manifest.name));
    let entry = sup.get_or_insert_service_mut(&manifest);
    entry.policy.on_manual_start()?;
    entry.revision = manifest.revision;
    entry.elf_sha256 = manifest.elf_sha256;
    entry.args = args;
    entry.watchdog_ns = watchdog_ms.saturating_mul(1_000_000);
    entry.auto_rollback = auto_rollback;
    entry.in_flight_started = None;
    entry.last_instance_id = instance_id;
    entry.last_error = None;
    entry.running = Some(run);
    sup.boot_queue.retain(|t| t.name != manifest.name);
    drop(sup);

    driver_host::record_service_receipt(
        "service_start",
        &manifest,
        true,
        None,
        format_service_instance_detail("started persistent service", instance_id),
    );
    kprintln!(
        "[driver] Persistent service '{}' rev={} started (instance={})",
        manifest.name,
        manifest.revision,
        instance_id
    );
    let mut out = String::with_capacity(128 + manifest.name.len());
    write_driver_service_start_ok_json(
        &manifest.name,
        manifest.revision,
        instance_id,
        active_grants,
        process::allocated(),
        &mut out,
    );
    Ok(out)
}

/// Stops a running or backoff-scheduled persistent Ring-3 driver service cleanly, revoking every
/// capability grant and releasing all hardware leases and Ring-3 pages immediately.
pub fn stop_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let name = parse_named_driver_request(
        body,
        &mut scratch,
        "invalid service_stop JSON",
        "service_stop payload must be a JSON object",
    )?;

    let mut sup_guard = supervisor();
    let sup = &mut *sup_guard;
    let before_q = sup.boot_queue.len();
    sup.boot_queue.retain(|t| t.name != name);
    let cancelled_queued = sup.boot_queue.len() < before_q;
    let (was_running, snap, hw_quarantined, final_state, inst) =
        if let Ok(idx) = sup.find_service_idx(name) {
            let svc = &mut sup.services[idx];
            let was_running = svc.running.is_some();
            let snap = svc
                .teardown_running(0, None, 0, "service stopped", &mut sup.teardown_scratch)
                .unwrap_or_default();
            let hw_quarantined = snap.hardware_quarantined();
            svc.policy.on_manual_stop(hw_quarantined);
            (
                was_running,
                snap,
                hw_quarantined,
                svc.policy.state.as_str(),
                svc.last_instance_id,
            )
        } else if cancelled_queued {
            (
                false,
                ServiceTeardownSnapshot::default(),
                false,
                ServiceRunState::Stopped.as_str(),
                0,
            )
        } else {
            return Err(join3("driver service '", name, "' is not registered"));
        };
    drop(sup_guard);

    if let Some(manifest) = driver_host::installed_manifest_for_service(name) {
        driver_host::record_service_receipt(
            "service_stop",
            &manifest,
            true,
            None,
            format_driver_service_stop_detail(
                was_running,
                cancelled_queued,
                snap.total_revoked,
                snap.active_grants_after,
                snap.leaked_bytes,
                final_state,
            ),
        );
    }
    kprintln!(
        "[driver] service '{}' stopped (was_running={} cancelled_queued={} revoked={} active_grants_after={} leaked={} state={})",
        name,
        was_running,
        cancelled_queued,
        snap.total_revoked,
        snap.active_grants_after,
        snap.leaked_bytes,
        final_state
    );
    let mut out = String::with_capacity(256 + name.len());
    write_driver_service_stop_ok_json(
        &DriverServiceStopView {
            name,
            was_running,
            cancelled_queued,
            instance_id: inst,
            state: final_state,
            exit_code: snap.exit_code,
            total_revoked: snap.total_revoked,
            active_grants_after: snap.active_grants_after,
            leaked_bytes: snap.leaked_bytes,
            iommu_quarantined: hw_quarantined,
            flr_attempted: snap.iommu_flr_attempted,
            flr_ok: snap.iommu_flr_ok,
            allocated_bytes: process::allocated(),
        },
        &mut out,
    );
    Ok(out)
}
