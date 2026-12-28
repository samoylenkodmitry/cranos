use alloc::string::String;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    push_chunked_gpu_telemetry_json_into, push_core_service_status_json_into,
    push_json_bool as push_bool, push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::worker::EACCES;

use crate::{nvgpu_exec, process};

use super::slot::{
    GPU_SUBMITTER, HTTP_SVC, QWEN_SVC, ServiceCallError, ServiceCallSuccess, XAPIAN_SVC,
    ring3_ready,
};

pub(crate) fn start_persistent_services_json() -> String {
    if !ring3_ready() {
        return String::from(
            "{\"ok\":false,\"error\":\"Ring-3 sandbox or LAPIC timer not ready\"}\n",
        );
    }
    let h = HTTP_SVC.lock().ensure_persistent_started();
    let x = XAPIAN_SVC.lock().ensure_persistent_started();
    let q = QWEN_SVC.lock().ensure_persistent_started();
    let (Ok((hid, hcr3)), Ok((xid, xcr3)), Ok((qid, qcr3))) = (h, x, q) else {
        let _ = HTTP_SVC.lock().stop_persistent();
        let _ = XAPIAN_SVC.lock().stop_persistent();
        let _ = QWEN_SVC.lock().stop_persistent();
        return String::from(
            "{\"ok\":false,\"error\":\"failed to start persistent Ring-3 core services\"}\n",
        );
    };
    let kernel_cr3 = process::current_root();
    let distinct = hcr3 != 0
        && xcr3 != 0
        && qcr3 != 0
        && hcr3 != kernel_cr3
        && xcr3 != kernel_cr3
        && qcr3 != kernel_cr3
        && hcr3 != xcr3
        && xcr3 != qcr3
        && hcr3 != qcr3;
    let mut out = String::with_capacity(384);
    out.push_str("{\"ok\":true,\"persistent\":true,\"kernel_cr3\":\"");
    push_hex_u64_0x16(&mut out, kernel_cr3);
    out.push_str("\",\"distinct_cr3s\":");
    push_bool(&mut out, distinct);
    out.push_str(",\"http\":{\"instance_id\":");
    write_u64_dec_into(&mut out, hid);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, hcr3);
    out.push_str("\"},\"xapian\":{\"instance_id\":");
    write_u64_dec_into(&mut out, xid);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, xcr3);
    out.push_str("\"},\"qwen\":{\"instance_id\":");
    write_u64_dec_into(&mut out, qid);
    out.push_str(",\"cr3\":\"");
    push_hex_u64_0x16(&mut out, qcr3);
    out.push_str("\"},\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push_str("}\n");
    out
}

pub(crate) fn stop_persistent_services_json() -> String {
    let (hl, hg) = HTTP_SVC.lock().stop_persistent();
    let (xl, xg) = XAPIAN_SVC.lock().stop_persistent();
    let (ql, qg) = QWEN_SVC.lock().stop_persistent();
    let total_leaked = hl + xl + ql;
    let total_grants_after = hg + xg + qg;
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true,\"persistent\":false,\"leaked_bytes\":");
    write_u64_dec_into(&mut out, total_leaked as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, total_grants_after as u64);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push_str("}\n");
    out
}

pub(crate) fn status_json() -> String {
    let h = HTTP_SVC.lock().status_view();
    let x = XAPIAN_SVC.lock().status_view();
    let q = QWEN_SVC.lock().status_view();
    let (gpu_tel, gpu_pol) = {
        let g = GPU_SUBMITTER.lock();
        (g.telemetry(), g.policy())
    };
    let (nvgpu_sub, nvgpu_rej) = nvgpu_exec::bounded_chunk_stats();
    let kernel_cr3 = process::current_root();
    let distinct_cr3s = h.cr3 != 0
        && x.cr3 != 0
        && q.cr3 != 0
        && h.cr3 != kernel_cr3
        && x.cr3 != kernel_cr3
        && q.cr3 != kernel_cr3
        && h.cr3 != x.cr3
        && x.cr3 != q.cr3
        && h.cr3 != q.cr3;

    let mut out = String::with_capacity(1400);
    out.push_str("{\"ok\":true,\"ring3_ready\":");
    push_bool(&mut out, ring3_ready());
    out.push_str(",\"kernel_cr3\":\"");
    push_hex_u64_0x16(&mut out, kernel_cr3);
    out.push_str("\",\"distinct_cr3s\":");
    push_bool(&mut out, distinct_cr3s);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push_str(",\"services\":{\"http\":");
    push_core_service_status_json_into(&mut out, &h);
    out.push_str(",\"xapian\":");
    push_core_service_status_json_into(&mut out, &x);
    out.push_str(",\"qwen\":");
    push_core_service_status_json_into(&mut out, &q);
    out.push_str("},\"gpu_chunk_submitter\":");
    push_chunked_gpu_telemetry_json_into(&mut out, &gpu_tel, &gpu_pol, nvgpu_sub, nvgpu_rej);
    out.push_str("}\n");
    out
}

pub(super) fn format_fault_probe_reply(
    service: &str,
    res: Result<ServiceCallSuccess, ServiceCallError>,
) -> (u16, String) {
    match res {
        Err(ServiceCallError::Faulted {
            vector,
            rip,
            old_instance_id,
            new_instance_id,
            new_cr3,
            restarted,
            leaked_bytes,
            active_grants_after,
            gpu_chunks_revoked,
        }) => {
            let mut out = String::with_capacity(320);
            out.push_str("{\"ok\":true,\"service\":\"");
            out.push_str(service);
            out.push_str("\",\"fault_trapped\":true,\"fault_vector\":");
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
            out.push_str(",\"gpu_chunks_revoked\":");
            write_u64_dec_into(&mut out, u64::from(gpu_chunks_revoked));
            out.push_str("}\n");
            (200, out)
        }
        Ok(ok) => {
            let mut out = String::with_capacity(224);
            out.push_str("{\"ok\":true,\"service\":\"");
            out.push_str(service);
            out.push_str("\",\"probe_denied\":");
            push_bool(&mut out, ok.status == EACCES as i32);
            out.push_str(",\"status\":");
            write_signed_i32(&mut out, ok.status);
            out.push_str(",\"cpl\":");
            write_u64_dec_into(&mut out, u64::from(ok.cpl));
            out.push_str(",\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push_str("}\n");
            (200, out)
        }
        Err(_) => {
            let mut out = String::with_capacity(64);
            out.push_str("{\"ok\":false,\"error\":\"");
            out.push_str(service);
            out.push_str(" service unavailable\"}\n");
            (503, out)
        }
    }
}

pub(super) fn write_signed_i32(out: &mut String, v: i32) {
    if v < 0 {
        out.push('-');
        write_u64_dec_into(out, v.unsigned_abs() as u64);
    } else {
        write_u64_dec_into(out, v as u64);
    }
}
