use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::driver_service::{
    SVC_MAX_PAYLOAD_LEN, ServiceChannel, ServiceReply, decode_hex_bytes_into,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::format_driver_service_not_running_state;
use cranos_runtime::kernel_services_hotpath::{
    DriverServiceStatusView, write_driver_service_call_ok_json,
    write_driver_service_cancel_ok_json, write_driver_service_pending_reply_json,
    write_driver_service_reply_json, write_driver_service_status_item_json,
    write_driver_service_unknown_reply_json,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::{
    parse_driver_service_call_request, parse_driver_service_cancel_request,
};

use super::state::{NEXT_SERVICE_REQ_ID, supervisor};

/// Enqueues a live IPC request into a running persistent Ring-3 driver service without respawning.
pub fn call_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let req = parse_driver_service_call_request(body, &mut scratch)?;
    let name = req.name;
    let payload_text = req.payload;
    let payload_hex = req.payload_hex;

    let mut sup_guard = supervisor();
    let sup = &mut *sup_guard;
    let payload_slice: &[u8] = match (payload_text, payload_hex) {
        (Some(text), None) => text.as_bytes(),
        (None, Some(hex)) => {
            decode_hex_bytes_into(hex, SVC_MAX_PAYLOAD_LEN, &mut sup.hex_scratch)?;
            sup.hex_scratch.as_slice()
        }
        (Some(_), Some(_)) => {
            return Err(String::from(
                "specify either 'payload' or 'payload_hex', not both",
            ));
        }
        (None, None) => {
            return Err(String::from("'payload' or 'payload_hex' string required"));
        }
    };

    let Ok(idx) = sup.services.binary_search_by(|s| s.name.as_str().cmp(name)) else {
        return Err(join3("driver service '", name, "' is not running"));
    };
    let svc = &mut sup.services[idx];
    let Some(run) = svc.running.as_mut() else {
        return Err(format_driver_service_not_running_state(
            name,
            svc.policy.state.as_str(),
        ));
    };
    let req_id = NEXT_SERVICE_REQ_ID.fetch_add(1, Ordering::Relaxed);
    let ch = run
        .proc
        .service_ipc_mut()
        .ok_or_else(|| String::from("service IPC channel unavailable"))?;
    ch.enqueue_request_slice(req_id, payload_slice)
        .map_err(String::from)?;
    run.idle_yielded = false;
    let instance_id = run.instance_id;
    let mut out = String::with_capacity(80 + name.len());
    write_driver_service_call_ok_json(name, req_id, instance_id, &mut out);
    Ok(out)
}

fn format_completed_reply_json(name: &str, rep: &ServiceReply) -> String {
    let err_len = rep.error.as_deref().map_or(4, |e| e.len() + 2);
    let mut out = String::with_capacity(140 + name.len() + rep.payload.len() * 3 + err_len);
    write_driver_service_reply_json(name, rep, &mut out);
    out
}

/// Polls the status or completed reply for an IPC request previously submitted via `service_call`.
pub fn reply_json(name: &str, req_id: u64) -> String {
    let sup = supervisor();
    if let Some(svc) = sup.get_service(name) {
        if let Some(rep) = svc.find_reply(req_id) {
            return format_completed_reply_json(name, rep);
        }
        if svc.is_req_pending(req_id) {
            let inst = svc
                .running
                .as_ref()
                .map_or(svc.last_instance_id, |r| r.instance_id);
            let mut out = String::with_capacity(112 + name.len());
            write_driver_service_pending_reply_json(
                name,
                req_id,
                inst,
                svc.policy.state.as_str(),
                &mut out,
            );
            return out;
        }
    }
    if let Some(rep) = sup.find_retired_reply(name, req_id) {
        return format_completed_reply_json(name, rep);
    }
    let known = sup.find_service_idx(name).is_ok();
    let mut out = String::with_capacity(96 + name.len());
    write_driver_service_unknown_reply_json(name, req_id, known, &mut out);
    out
}

/// Cancels a queued or in-flight IPC request on a running persistent Ring-3 driver service.
pub fn cancel_call_json(body: &str) -> Result<String, String> {
    let mut scratch = String::new();
    let req = parse_driver_service_cancel_request(body, &mut scratch)?;
    let name = req.name;
    let req_id = req.req_id;
    let mut sup = supervisor();
    let cancelled = sup
        .get_service_mut(name)
        .and_then(|s| s.running.as_mut())
        .and_then(|r| r.proc.service_ipc_mut())
        .is_some_and(|ch| ch.cancel_request(req_id));
    let mut out = String::with_capacity(80 + name.len());
    write_driver_service_cancel_ok_json(name, req_id, cancelled, &mut out);
    Ok(out)
}

// Returns active running persistent driver service count without serializing telemetry JSON.
pub(crate) fn running_count_snapshot() -> usize {
    supervisor().running_count()
}

// Streams JSON telemetry array elements for all managed persistent Ring-3 driver services into
// `items_out` with zero per-service intermediate `String` or `Vec<String>` allocations.
// Called BEFORE acquiring `HOST` in `driver_host::status_json`.
pub(crate) fn status_snapshot_into(items_out: &mut String) -> (usize, usize) {
    let sup = supervisor();
    let autostart_pending = sup.boot_queue.len();
    let mut running_count = 0usize;
    items_out.reserve(sup.services.len() * 384);
    for (idx, s) in sup.services.iter().enumerate() {
        if idx > 0 {
            items_out.push(',');
        }
        let (
            running,
            instance_id,
            active_grants,
            granted_ops,
            denied,
            cpu_ns,
            slices,
            pending_reqs,
            iommu_active,
            proc_bytes,
        ) = match s.running.as_ref() {
            Some(r) => {
                running_count += 1;
                (
                    true,
                    r.instance_id,
                    r.proc.active_grant_count(),
                    r.proc.granted_ops(),
                    r.proc.unauthorized_attempts(),
                    r.proc.cpu_ns(),
                    r.proc.slices(),
                    r.proc.service_ipc().map_or(0, ServiceChannel::pending_len),
                    r.proc.pci_active_iommu(),
                    r.proc.bytes(),
                )
            }
            None => (
                false,
                s.last_instance_id,
                0,
                s.last_teardown.granted_ops,
                s.last_teardown.unauthorized_attempts,
                0,
                0,
                0,
                false,
                0,
            ),
        };
        write_driver_service_status_item_json(
            &DriverServiceStatusView {
                name: &s.name,
                revision: s.revision,
                state: s.policy.state.as_str(),
                running,
                instance_id,
                restarts: s.policy.restarts,
                max_restarts: s.policy.max_restarts,
                faults: s.policy.faults,
                requests_handled: s.current_requests_handled(),
                pending_requests: pending_reqs,
                active_grants,
                granted_ops,
                unauthorized_attempts: denied,
                iommu_active,
                process_bytes: proc_bytes,
                cpu_ns,
                slices,
                last_exit_code: s.last_teardown.exit_code,
                last_fault_vector: s.last_teardown.fault_vector,
                last_revoked: s.last_teardown.total_revoked,
                last_leaked_bytes: s.last_teardown.leaked_bytes,
                last_iommu_quarantined: s.last_teardown.hardware_quarantined(),
                last_flr_attempted: s.last_teardown.iommu_flr_attempted,
                last_flr_ok: s.last_teardown.iommu_flr_ok,
                last_error: s.last_error.as_deref(),
            },
            items_out,
        );
    }
    (running_count, autostart_pending)
}
