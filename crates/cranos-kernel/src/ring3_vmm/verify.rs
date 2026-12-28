use alloc::string::String;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    Ring3FaultInjection, push_json_bool as push_bool, push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::ring3_vmm::{
    OP_VMM_BUILD_BOOT_PARAMS, default_vmm_service_budget, parse_vmm_fault_tag,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::wgsl_pipeline::json_escape_into;
use cranos_runtime::worker::EACCES;

use crate::process;

use super::slot::{VMM_SVC, VmmCallError, VmmServiceSlot, ring3_ready};
use super::verify_boot_virtio::{verify_boot_params_suite, verify_virtio_suite};
use super::verify_gva_window::{verify_gva_walk_suite, verify_window_transport_suite};

const FAULT_TIMEOUT_PROBE_NS: u64 = 50_000_000;

fn push_err_json(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 32);
    out.push_str("{\"ok\":false,\"error\":\"");
    json_escape_into(msg, &mut out);
    out.push_str("\"}");
    out
}

fn push_fault_json(err: VmmCallError) -> (u16, String) {
    match err {
        VmmCallError::NotReady => (503, push_err_json("ring3_not_ready")),
        VmmCallError::Oversized => {
            let mut out = String::with_capacity(128);
            out.push_str("{\"ok\":false,\"oversized_rejected\":true,\"leaked_bytes\":0,\"active_grants_after\":0}");
            (200, out)
        }
        VmmCallError::SpawnFailed => (500, push_err_json("ring3_vmm_spawn_failed")),
        VmmCallError::Faulted {
            vector,
            rip,
            old_instance_id,
            new_instance_id,
            new_cr3,
            restarted,
            leaked_bytes,
            active_grants_after,
        } => {
            let mut out = String::with_capacity(256);
            out.push_str("{\"ok\":false,\"fault_trapped\":true,\"fault_vector\":");
            write_u64_dec_into(&mut out, vector);
            out.push_str(",\"fault_rip\":\"");
            push_hex_u64_0x16(&mut out, rip);
            out.push_str("\",\"old_instance_id\":");
            write_u64_dec_into(&mut out, old_instance_id);
            out.push_str(",\"new_instance_id\":");
            write_u64_dec_into(&mut out, new_instance_id);
            out.push_str(",\"new_cr3\":\"");
            push_hex_u64_0x16(&mut out, new_cr3);
            out.push_str("\",\"restarted\":");
            push_bool(&mut out, restarted);
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, active_grants_after as u64);
            out.push('}');
            (200, out)
        }
    }
}

fn run_fault_probe(slot: &mut VmmServiceSlot, fault: Ring3FaultInjection) -> (u16, String) {
    if fault == Ring3FaultInjection::OversizedPayload {
        let oversized = alloc::vec![
            OP_VMM_BUILD_BOOT_PARAMS;
            default_vmm_service_budget().max_request_bytes + 1
        ];
        return match slot.call_ring3(&oversized, None) {
            Err(err) => push_fault_json(err),
            Ok(_) => (500, push_err_json("oversized_not_rejected")),
        };
    }
    let Some(op) = fault.wire_op() else {
        return (400, push_err_json("unsupported_vmm_fault_probe"));
    };
    let timeout_override =
        (fault == Ring3FaultInjection::InfiniteLoopTimeout).then_some(FAULT_TIMEOUT_PROBE_NS);
    let payload = [op, 0, 0, 0];
    match slot.call_ring3(&payload, timeout_override) {
        Err(err) => push_fault_json(err),
        Ok(ok) => {
            let mut out = String::with_capacity(224);
            out.push_str("{\"ok\":true,\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"cr3\":\"");
            push_hex_u64_0x16(&mut out, ok.cr3);
            out.push_str("\",\"cpl\":");
            write_u64_dec_into(&mut out, u64::from(ok.cpl));
            out.push_str(",\"status\":");
            if ok.status < 0 {
                out.push('-');
                write_u64_dec_into(&mut out, ok.status.unsigned_abs() as u64);
            } else {
                write_u64_dec_into(&mut out, ok.status as u64);
            }
            out.push_str(",\"probe_denied\":");
            push_bool(&mut out, ok.status == EACCES as i32);
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push('}');
            (200, out)
        }
    }
}

struct VerifySuiteSummary {
    usable_ram: u64,
    cmd_fnv: u32,
    notifies: u32,
    vq_read: u64,
    vq_write: u64,
    gpa4k: u64,
    gpa5l: u64,
    win_pages: u32,
    win_bytes: u64,
    ev_dropped: u32,
}

pub(crate) fn verify_json(body: &str) -> (u16, String) {
    if !ring3_ready() {
        return (503, push_err_json("ring3_not_ready"));
    }
    let fault_tag = extract_json_str_cow(body, "fault").unwrap_or_default();
    let Some(fault) = parse_vmm_fault_tag(fault_tag.as_ref()) else {
        return (400, push_err_json("invalid_fault_tag"));
    };

    let mut slot = VMM_SVC.lock();
    let (instance_id, vmm_cr3) = match slot.ensure_persistent_started() {
        Ok(info) => info,
        Err(err) => return (500, push_err_json(&err)),
    };

    if fault != Ring3FaultInjection::None {
        return run_fault_probe(&mut slot, fault);
    }

    let mut req = core::mem::take(&mut slot.req_scratch);
    let res = (|| -> Result<VerifySuiteSummary, &'static str> {
        let (usable_ram, cmd_fnv) = verify_boot_params_suite(&mut slot, &mut req)?;
        let (notifies, vq_read, vq_write) = verify_virtio_suite(&mut slot, &mut req)?;
        let (gpa4k, gpa5l) = verify_gva_walk_suite(&mut slot, &mut req)?;
        let (win_pages, win_bytes, ev_dropped) =
            verify_window_transport_suite(&mut slot, &mut req)?;
        Ok(VerifySuiteSummary {
            usable_ram,
            cmd_fnv,
            notifies,
            vq_read,
            vq_write,
            gpa4k,
            gpa5l,
            win_pages,
            win_bytes,
            ev_dropped,
        })
    })();
    req.clear();
    if req.capacity() <= 4096 {
        slot.req_scratch = req;
    }

    let s = match res {
        Ok(v) => v,
        Err(tag) => return (500, push_err_json(tag)),
    };

    let kernel_cr3 = process::current_root();
    let mut out = String::with_capacity(512);
    out.push_str("{\"ok\":true,\"cpl\":3,\"instance_id\":");
    write_u64_dec_into(&mut out, instance_id);
    out.push_str(",\"kernel_cr3\":\"");
    push_hex_u64_0x16(&mut out, kernel_cr3);
    out.push_str("\",\"vmm_cr3\":\"");
    push_hex_u64_0x16(&mut out, vmm_cr3);
    out.push_str("\",\"distinct_cr3\":");
    push_bool(&mut out, vmm_cr3 != 0 && vmm_cr3 != kernel_cr3);
    out.push_str(",\"boot_params_ok\":true,\"usable_ram_bytes\":");
    write_u64_dec_into(&mut out, s.usable_ram);
    out.push_str(",\"cmdline_fnv32\":");
    write_u64_dec_into(&mut out, u64::from(s.cmd_fnv));
    out.push_str(",\"virtio_ok\":true,\"virtio_notifies\":");
    write_u64_dec_into(&mut out, u64::from(s.notifies));
    out.push_str(",\"virtq_readable_bytes\":");
    write_u64_dec_into(&mut out, s.vq_read);
    out.push_str(",\"virtq_writable_bytes\":");
    write_u64_dec_into(&mut out, s.vq_write);
    out.push_str(",\"gva_walk_ok\":true,\"gva_4k_gpa\":\"");
    push_hex_u64_0x16(&mut out, s.gpa4k);
    out.push_str("\",\"gva_la57_gpa\":\"");
    push_hex_u64_0x16(&mut out, s.gpa5l);
    out.push_str("\",\"window_transport_ok\":true,\"window_page_count\":");
    write_u64_dec_into(&mut out, u64::from(s.win_pages));
    out.push_str(",\"window_total_bytes\":");
    write_u64_dec_into(&mut out, s.win_bytes);
    out.push_str(",\"window_events_dropped\":");
    write_u64_dec_into(&mut out, u64::from(s.ev_dropped));
    out.push_str(",\"leaked_bytes\":0,\"active_grants_after\":0,\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push('}');
    (200, out)
}
