use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_net_pcap_summary_into, write_tool_arg_ok_len_into, write_web_fetch_outcome_into,
    write_web_search_display_into, write_web_search_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::parse_port_scan_list;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::tools_script_mload_hotpath::{
    NetDiagAction, WifiToolAction, parse_net_diag_action, parse_wifi_tool_action,
};

use crate::net;
use crate::tools::schema::{
    ToolOutcome, extract_json_bool, extract_json_u64, outcome_arg_bracket_err, outcome_arg_ok,
    outcome_arg_status_err, outcome_pair, outcome_with_display,
};

pub(super) fn wifi(resolved: String, json_payload: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("status"));
    let res: Result<String, String> = match parse_wifi_tool_action(&action) {
        Some(WifiToolAction::Status) => Ok(crate::wifi::status_json()),
        Some(WifiToolAction::Scan) => {
            crate::wifi::request_scan().map(|()| crate::wifi::status_json())
        }
        Some(WifiToolAction::Connect) => {
            let ssid = extract_json_str_cow(json_payload, "ssid").unwrap_or(Cow::Borrowed(""));
            let saved = extract_json_bool(json_payload, "saved").unwrap_or(false);
            let open = extract_json_bool(json_payload, "open").unwrap_or(false);
            let save = extract_json_bool(json_payload, "save").unwrap_or(false);
            let auto_connect = extract_json_bool(json_payload, "auto_connect").unwrap_or(false);
            let op = if extract_json_str_cow(json_payload, "passphrase").is_some() {
                Err(String::from(
                    "WPA2 passphrases are not accepted via the LLM wifi tool to avoid retaining secrets in model transcripts; use System Settings -> Network & Wi-Fi or POST /wifi/connect",
                ))
            } else if saved {
                crate::wifi::connect_saved(&ssid)
            } else if open {
                crate::wifi::connect_open(&ssid, save, auto_connect)
            } else {
                Err(String::from(
                    "specify saved=true or open=true for wifi tool connect (use System Settings UI or POST /wifi/connect for WPA2 passphrases)",
                ))
            };
            op.map(|()| crate::wifi::status_json())
        }
        Some(WifiToolAction::Disconnect) => {
            crate::wifi::disconnect().map(|()| crate::wifi::status_json())
        }
        Some(WifiToolAction::Forget) => {
            let ssid = extract_json_str_cow(json_payload, "ssid").unwrap_or(Cow::Borrowed(""));
            crate::wifi::forget_profile(&ssid).map(|removed| {
                let status = crate::wifi::status_json();
                let mut out = String::with_capacity(28 + status.len());
                out.push_str("{\"removed\":");
                out.push_str(if removed { "true" } else { "false" });
                out.push_str(",\"status\":");
                out.push_str(&status);
                out.push('}');
                out
            })
        }
        None => Err(String::from(
            "unknown wifi action (use status|scan|connect|disconnect|forget)",
        )),
    };
    match res {
        Ok(out) => outcome_arg_ok(resolved, "wifi", &action, out),
        Err(e) => outcome_arg_status_err(resolved, "wifi", &action, &e),
    }
}

pub(super) fn net_diag(resolved: String, json_payload: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("info"));
    let target = extract_json_str_cow(json_payload, "target")
        .or_else(|| extract_json_str_cow(json_payload, "host"))
        .or_else(|| extract_json_str_cow(json_payload, "url"))
        .unwrap_or(Cow::Borrowed(""));
    let res: Result<String, &'static str> = match parse_net_diag_action(&action) {
        Some(NetDiagAction::Info) => Ok(net::info_report()),
        Some(NetDiagAction::Dhcp) => net::run_dhcp_refresh(),
        Some(NetDiagAction::Ping) => {
            let t = if target.is_empty() {
                "1.1.1.1"
            } else {
                target.as_ref()
            };
            net::ping(t, 4)
        }
        Some(NetDiagAction::ArpScan) => net::arp_scan_lan(),
        Some(NetDiagAction::PortScan) => {
            let ports_s = extract_json_str_cow(json_payload, "ports").unwrap_or(Cow::Borrowed(""));
            let mut stack = [0u16; 64];
            let mut overflow = Vec::new();
            let count = parse_port_scan_list(&ports_s, &mut stack, &mut overflow);
            let ports: &[u16] = if overflow.is_empty() {
                &stack[..count]
            } else {
                &overflow
            };
            if target.is_empty() {
                Err("port_scan requires 'target' IP or host")
            } else {
                net::tcp_port_scan(&target, ports)
            }
        }
        Some(NetDiagAction::Sniff) => {
            let ms = extract_json_u64(json_payload, "ms").unwrap_or(1000);
            net::sniff_wire(ms)
        }
        Some(NetDiagAction::Pcap) => {
            let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
            net::capture_pcap(ms).map(|(bytes, count)| {
                let mut out = String::with_capacity(64);
                write_net_pcap_summary_into(&mut out, count, bytes.len(), ms);
                out
            })
        }
        Some(NetDiagAction::Wol) => {
            if target.is_empty() {
                Err("wol requires 'target' MAC address (aa:bb:cc:dd:ee:ff)")
            } else {
                net::send_wol(&target)
            }
        }
        Some(NetDiagAction::DhcpAudit) => {
            let ms = extract_json_u64(json_payload, "ms").unwrap_or(1500);
            net::detect_dhcp_servers(ms)
        }
        Some(NetDiagAction::HttpGet) => {
            if target.is_empty() {
                Err("http_get requires 'target' (e.g. 'http://192.168.50.1/')")
            } else {
                net::http_get(&target)
            }
        }
        None => Err(
            "unknown net_diag action (use info|dhcp|dhcp_audit|ping|arp_scan|port_scan|sniff|pcap|wol|http_get)",
        ),
    };
    match res {
        Ok(out) => {
            let len = out.len();
            outcome_with_display(resolved, out, 36 + action.len(), |display| {
                write_tool_arg_ok_len_into(display, "net_diag", &action, len);
            })
        }
        Err(e) => outcome_arg_bracket_err(resolved, "net_diag", &action, e),
    }
}

pub(super) fn web_search(resolved: String, json_payload: &str) -> ToolOutcome {
    let query = extract_json_str_cow(json_payload, "query")
        .or_else(|| extract_json_str_cow(json_payload, "q"))
        .unwrap_or(Cow::Borrowed(""));
    let limit = extract_json_u64(json_payload, "limit").unwrap_or(5) as usize;
    let engine = extract_json_str_cow(json_payload, "engine");
    match crate::web::web_search(&query, limit, engine.as_deref()) {
        Ok((results, note)) => {
            let txt = crate::web::format_results_text(&query, &note, &results);
            outcome_with_display(resolved, txt, 48 + query.len() + note.len(), |display| {
                write_web_search_display_into(display, &query, results.len(), &note)
            })
        }
        Err(e) => outcome_pair(
            resolved,
            36 + query.len() + e.len(),
            16 + e.len(),
            |display, body| write_web_search_err_into(display, body, &query, &e),
        ),
    }
}

pub(super) fn web_fetch(resolved: String, json_payload: &str) -> ToolOutcome {
    let url = extract_json_str_cow(json_payload, "url").unwrap_or(Cow::Borrowed(""));
    let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(6000) as usize;
    match crate::web::web_fetch_markdown(&url, max_chars) {
        Ok((status, final_url, body)) => outcome_pair(
            resolved,
            48 + final_url.len(),
            32 + final_url.len() + body.len(),
            |display, out_body| {
                write_web_fetch_outcome_into(display, out_body, status, &final_url, &body);
            },
        ),
        Err(e) => outcome_arg_bracket_err(resolved, "web_fetch", &url, &e),
    }
}
