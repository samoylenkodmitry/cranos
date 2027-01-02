use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::{format_bare_json_error, format_pcap_headers};

use crate::{net, sandbox};

pub(in super::super) fn handle_http_pcap(conn_idx: usize, duration_ms: u64) {
    match net::capture_pcap(duration_ms) {
        Ok((pcap, count)) => {
            let extra = format_pcap_headers(count);
            net::finish_http_response_extra(
                conn_idx,
                "200 OK",
                "application/vnd.tcpdump.pcap",
                &extra,
                &pcap,
            );
        }
        Err(e) => {
            let body = format_bare_json_error(e);
            net::finish_http_response(
                conn_idx,
                "500 Internal Server Error",
                "application/json",
                body.as_bytes(),
            );
        }
    }
}

pub(in super::super) fn handle_http_sandbox(
    conn_idx: usize,
    code: String,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) {
    let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
    let status = match &res {
        Ok(_) => "200 OK",
        Err(sandbox::SandboxError::Fault(_)) => "200 OK",
        Err(sandbox::SandboxError::Assemble(_)) => "400 Bad Request",
        Err(sandbox::SandboxError::NotReady(_)) => "503 Service Unavailable",
    };
    let body = sandbox::format_result_json(&res);
    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
}
