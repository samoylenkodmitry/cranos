use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::borrow::Cow;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow, write_json_escaped};
use cranos_net::wire::parse_ipv4;

impl NetStack {
    pub(super) fn try_dispatch_usb_adb_remote(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let &HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        match (method, path_base) {
            ("GET", "/usb/net/status") => {
                let status = crate::net::usb::status_json();
                self.send_api_json_line(conn_idx, "200 OK", &status);
            }
            ("GET", "/usb/policy/status") => {
                let body = crate::usb_device_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/usb/policy/selftest") => match crate::usb_device_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            },
            ("GET", "/adb/status") => {
                let status = crate::adb::status_json();
                self.send_api_json_line(conn_idx, "200 OK", &status);
            }
            ("POST", "/adb/connect") => {
                let timeout_ms = query_param_cow(path, "timeout_ms")
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| crate::tools::extract_json_u64(body_part, "timeout_ms"))
                    .unwrap_or(15_000)
                    .clamp(500, 60_000);
                match crate::adb::connect(timeout_ms) {
                    Ok(banner) => self.send_ok_escaped_field(conn_idx, "banner", &banner),
                    Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                }
            }
            ("POST", "/adb/shell") => {
                let trimmed = body_part.trim();
                let cmd = query_param_cow(path, "cmd")
                    .or_else(|| crate::tools::extract_json_str(trimmed, "cmd").map(Cow::Owned))
                    .unwrap_or(Cow::Borrowed(trimmed));
                let timeout_ms = query_param_cow(path, "timeout_ms")
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| crate::tools::extract_json_u64(trimmed, "timeout_ms"))
                    .unwrap_or(15_000)
                    .clamp(500, 120_000);
                if cmd.trim().is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing cmd\"}\n",
                    );
                } else {
                    match crate::adb::shell(cmd.trim(), timeout_ms) {
                        Ok(output) => self.send_ok_escaped_field(conn_idx, "output", &output),
                        Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                    }
                }
            }
            ("POST", "/adb/push") => {
                let trimmed = body_part.trim();
                let src = query_param_cow(path, "src")
                    .or_else(|| crate::tools::extract_json_str(trimmed, "src").map(Cow::Owned))
                    .unwrap_or_default();
                let dst = query_param_cow(path, "dst")
                    .or_else(|| crate::tools::extract_json_str(trimmed, "dst").map(Cow::Owned))
                    .unwrap_or_default();
                if src.trim().is_empty() || dst.trim().is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing src or dst\"}\n",
                    );
                } else {
                    match crate::adb::push_host_file(src.trim(), dst.trim()) {
                        Ok(bytes) => {
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            let _ = writeln!(body, "{{\"ok\":true,\"bytes\":{bytes}}}");
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        }
                        Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                    }
                }
            }
            ("POST", "/adb/cmd") => {
                let trimmed = body_part.trim();
                let args = query_param_cow(path, "args")
                    .or_else(|| crate::tools::extract_json_str(trimmed, "args").map(Cow::Owned))
                    .unwrap_or(Cow::Borrowed(trimmed));
                match crate::adb::exec_cli(&args) {
                    Ok(output) => self.send_ok_escaped_field(conn_idx, "output", &output),
                    Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                }
            }
            ("POST", "/adb/key") => {
                let trimmed = body_part.trim();
                let (priv_pem, pub_opt) = if trimmed.starts_with('{') {
                    let k = crate::tools::extract_json_str(trimmed, "key").unwrap_or_default();
                    let p = crate::tools::extract_json_str(trimmed, "pub");
                    (k, p)
                } else {
                    (String::from(trimmed), None)
                };
                match crate::adb::set_key_pem(
                    priv_pem.as_bytes(),
                    pub_opt.as_ref().map(|s| s.as_bytes()),
                ) {
                    Ok(src) => self.send_ok_escaped_field(conn_idx, "source", &src),
                    Err(err) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &err),
                }
            }
            ("GET", "/remote/status") => {
                let body = crate::remote_window::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/remote/screenshot") => {
                if let Some(bmp) = crate::remote_window::screenshot_bmp() {
                    self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp);
                } else {
                    self.send_api_http_response(
                        conn_idx,
                        "404 Not Found",
                        "application/json",
                        "{\"ok\":false,\"error\":\"no remote window frame captured\"}\n",
                    );
                }
            }
            ("POST", "/remote/connect") => {
                let host = query_param(path, "host").unwrap_or_default();
                let port = query_param(path, "port")
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(5920);
                let x = query_param(path, "x")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                let y = query_param(path, "y")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                if let Some(ip) = parse_ipv4(&host) {
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_http_actions
                        .push(PendingHttpAction::RemoteWindow {
                            conn_idx,
                            cmd: crate::remote_window::RemoteWindowCmd::Connect { ip, port, x, y },
                        });
                } else {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"invalid IPv4 host parameter\"}\n",
                    );
                }
            }
            ("POST", "/remote/pull") => {
                let present = query_param(path, "present").as_deref() == Some("1");
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::RemoteWindow {
                        conn_idx,
                        cmd: crate::remote_window::RemoteWindowCmd::Pull { present },
                    });
            }
            ("POST", "/remote/input") => {
                let kind = query_param(path, "kind")
                    .and_then(|s| crate::remote_window::parse_input_kind(&s));
                let flags = query_param(path, "flags")
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(0);
                let a = query_param(path, "a")
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(0);
                let b = query_param(path, "b")
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(0);
                if let Some(kind) = kind {
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_http_actions
                        .push(PendingHttpAction::RemoteWindow {
                            conn_idx,
                            cmd: crate::remote_window::RemoteWindowCmd::Input { kind, flags, a, b },
                        });
                } else {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"kind must be move(2), button(3), or key(4)\"}\n",
                    );
                }
            }
            ("POST", "/remote/disconnect") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::RemoteWindow {
                        conn_idx,
                        cmd: crate::remote_window::RemoteWindowCmd::Disconnect,
                    });
            }
            _ => return false,
        }
        true
    }

    pub(super) fn send_ok_escaped_field(&mut self, conn_idx: usize, field: &str, value: &str) {
        let mut body = core::mem::take(&mut self.api_body_scratch);
        body.clear();
        body.reserve(field.len() + value.len() + 24);
        body.push_str("{\"ok\":true,\"");
        body.push_str(field);
        body.push_str("\":\"");
        let _ = write_json_escaped(&mut body, value);
        body.push_str("\"}\n");
        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
    }
}
