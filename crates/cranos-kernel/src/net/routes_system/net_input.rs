use super::super::api_server::RemoteEnd;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, append_http_response_head, query_param_cow};
use cranos_runtime::session_end::Goal;

impl NetStack {
    pub(super) fn try_dispatch_net_input(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        let HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        if method == "GET" && path_base == "/api/net" {
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            self.write_api_net_json_into(&mut body);
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/net/routes/policy" {
            let body = crate::net_route_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/routes/policy/selftest" {
            let body = crate::net_route_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/net/firewall/policy" {
            let body = crate::container_net_firewall::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/firewall/selftest" {
            let body = crate::container_net_firewall::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/net/discovery/policy" {
            let body = crate::lan_discovery_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/discovery/selftest" {
            let (ok, body) = crate::lan_discovery_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/bluetooth/policy/status" {
            let body = crate::bluetooth_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/bluetooth/policy/selftest" {
            match crate::bluetooth_device_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/wifi/status" {
            let status = crate::wifi::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/wifi/scan" {
            match crate::wifi::request_scan() {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &e),
            }
        } else if method == "POST" && path_base == "/wifi/connect" {
            let ssid = crate::tools::extract_json_str(body_part, "ssid").unwrap_or_default();
            let saved = crate::tools::extract_json_bool(body_part, "saved").unwrap_or(false);
            let open = crate::tools::extract_json_bool(body_part, "open").unwrap_or(false);
            let save = crate::tools::extract_json_bool(body_part, "save").unwrap_or(false);
            let auto_connect =
                crate::tools::extract_json_bool(body_part, "auto_connect").unwrap_or(false);
            let op = if saved {
                crate::wifi::connect_saved(&ssid)
            } else if open {
                crate::wifi::connect_open(&ssid, save, auto_connect)
            } else if let Some(passphrase) = crate::tools::extract_json_str(body_part, "passphrase")
            {
                crate::wifi::connect_wpa2(&ssid, &passphrase, save, auto_connect)
            } else {
                Err(String::from("specify passphrase, open:true, or saved:true"))
            };
            match op {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e),
            }
        } else if method == "POST" && path_base == "/wifi/disconnect" {
            match crate::wifi::disconnect() {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &e),
            }
        } else if method == "POST" && path_base == "/wifi/forget" {
            let ssid = crate::tools::extract_json_str(body_part, "ssid").unwrap_or_default();
            match crate::wifi::forget_profile(&ssid) {
                Ok(removed) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 36);
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"removed\":{removed},\"wifi\":{wifi}}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e),
            }
        } else if method == "GET" && path_base == "/bench.bin" {
            let mb = query_param_cow(path, "mb")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 8);
            let total = mb * 1024 * 1024;
            let keep_alive = Self::http_response_keep_alive(&self.api_conns[conn_idx], "200 OK");
            let mut pattern = [0u8; 256];
            for (i, b) in pattern.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(31) ^ 0xA5) as u8;
            }
            let c = &mut self.api_conns[conn_idx];
            c.state = ApiConnState::Established;
            append_http_response_head(
                &mut c.tx_buf,
                "200 OK",
                "application/octet-stream",
                "",
                total,
                keep_alive,
            );
            let body_start = c.tx_buf.len();
            c.tx_buf.resize(body_start + total, 0);
            let (chunks, _) = c.tx_buf[body_start..].as_chunks_mut::<256>();
            for chunk in chunks {
                chunk.copy_from_slice(&pattern);
            }
            c.close_after_tx = !keep_alive;
            if !keep_alive {
                c.rx_buf.clear();
            }
            c.waits_for_change = None;
            self.api_requests_served += 1;
            self.pump_tx(conn_idx);
        } else if method == "GET" && path_base == "/input/policy/status" {
            let body = crate::input_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input/policy/selftest" {
            let (ok, body) = crate::input_device_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/input/controllers/policy" {
            let body = crate::controller_input_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input/controllers/selftest" {
            let body = crate::controller_input_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input" {
            match crate::kvm::handle_input_json(body_part) {
                Ok(want_reboot) => {
                    if want_reboot {
                        self.end_session(conn_idx, RemoteEnd::Begin(Goal::Restart { entry: None }));
                    } else {
                        self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
                        );
                    }
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", msg),
            }
        } else {
            return false;
        }
        true
    }
}
