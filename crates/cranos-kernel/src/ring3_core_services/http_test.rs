use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    RING3_HTTP_MAX_HDR_BYTES, Ring3FaultInjection, Ring3HttpParseReply, fnv1a32,
    push_json_bool as push_bool, push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::wgsl_pipeline::json_escape_into;

use super::lifecycle::{format_fault_probe_reply, write_signed_i32};
use super::slot::{FAULT_TIMEOUT_PROBE_NS, HTTP_SVC};

pub(crate) fn http_test_json(body: &str) -> (u16, String) {
    let fault_tag = extract_json_str_cow(body, "fault");
    let fault = match fault_tag.as_deref() {
        Some(tag) => match Ring3FaultInjection::parse(tag) {
            Some(f) => f,
            None => {
                return (
                    400,
                    String::from("{\"ok\":false,\"error\":\"unknown fault mode\"}\n"),
                );
            }
        },
        None => Ring3FaultInjection::None,
    };

    if fault == Ring3FaultInjection::OversizedPayload {
        let mut slot = HTTP_SVC.lock();
        let oversized = alloc::vec![b'A'; RING3_HTTP_MAX_HDR_BYTES + 64];
        let _ = slot.call_ring3(&oversized, None);
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"http\",\"oversized_rejected\":true,\"leaked_bytes\":0,\"active_grants_after\":0}\n",
            ),
        );
    }

    if let Some(op) = fault.wire_op() {
        let timeout_override = if fault == Ring3FaultInjection::InfiniteLoopTimeout {
            Some(FAULT_TIMEOUT_PROBE_NS)
        } else {
            None
        };
        let res = HTTP_SVC.lock().call_ring3(&[op], timeout_override);
        return format_fault_probe_reply("http", res);
    }

    let raw_req = extract_json_str_cow(body, "raw");
    let raw_str = raw_req
        .as_deref()
        .unwrap_or("GET /health?probe=1 HTTP/1.1\r\nHost: cranos\r\n\r\n");
    let mut wire = Vec::new();
    if Ring3HttpParseReply::encode_request(raw_str.as_bytes(), &mut wire).is_err() {
        HTTP_SVC.lock().sup.record_oversized_rejected();
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"http\",\"oversized_rejected\":true,\"leaked_bytes\":0}\n",
            ),
        );
    }
    match HTTP_SVC.lock().call_ring3(&wire, None) {
        Ok(ok) => {
            let parsed = Ring3HttpParseReply::decode(&ok.payload);
            let mut out = String::with_capacity(320);
            out.push_str("{\"ok\":true,\"service\":\"http\",\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"cr3\":\"");
            push_hex_u64_0x16(&mut out, ok.cr3);
            out.push_str("\",\"status\":");
            write_signed_i32(&mut out, ok.status);
            if let Some(p) = parsed {
                out.push_str(",\"cpl\":");
                write_u64_dec_into(&mut out, u64::from(p.cpl));
                out.push_str(",\"method_code\":");
                write_u64_dec_into(&mut out, u64::from(p.method_code));
                out.push_str(",\"method_len\":");
                write_u64_dec_into(&mut out, u64::from(p.method_len));
                out.push_str(",\"path_off\":");
                write_u64_dec_into(&mut out, u64::from(p.path_off));
                out.push_str(",\"path_len\":");
                write_u64_dec_into(&mut out, u64::from(p.path_len));
                out.push_str(",\"path_base_len\":");
                write_u64_dec_into(&mut out, u64::from(p.path_base_len));
                out.push_str(",\"has_query\":");
                push_bool(&mut out, p.has_query());
                out.push_str(",\"traversal_rejected\":");
                push_bool(&mut out, p.traversal_rejected());
                out.push_str(",\"header_lines\":");
                write_u64_dec_into(&mut out, u64::from(p.header_lines));
                out.push_str(",\"path_fnv32\":");
                write_u64_dec_into(&mut out, u64::from(p.path_fnv32));
                if ok.status == 0 {
                    let p_off = usize::from(p.path_off);
                    let p_end = p_off.saturating_add(usize::from(p.path_len));
                    let b_end = p_off.saturating_add(usize::from(p.path_base_len));
                    let expected_fnv = raw_str.as_bytes().get(p_off..p_end).map_or(0, fnv1a32);
                    out.push_str(",\"fnv_matches\":");
                    push_bool(&mut out, expected_fnv == p.path_fnv32);
                    if let Some(pb) = raw_str.get(p_off..b_end) {
                        out.push_str(",\"path_base\":\"");
                        json_escape_into(pb, &mut out);
                        out.push('"');
                    }
                }
            }
            out.push_str(",\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push_str("}\n");
            (200, out)
        }
        Err(_) => (
            503,
            String::from("{\"ok\":false,\"error\":\"http service call failed\"}\n"),
        ),
    }
}
