use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, write_json_escaped};

use crate::net::api_server::PendingHttpAction;
use crate::net::listener::ApiConnState;
use crate::net::stack::NetStack;

impl NetStack {
    pub(in crate::net::routes_platform) fn try_dispatch_boot_clipboard_apps(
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
            ("POST", "/boot/clear_b") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::BootSlots {
                        conn_idx,
                        op: crate::boot_slots::HttpOp::ClearB,
                    });
            }
            ("GET", "/boot/warm-handoff/status") => {
                let body = crate::warm_handoff::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/boot/warm-handoff/quiesce") => {
                let body = crate::warm_handoff_quiesce::readiness_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/boot/warm-handoff/quiesce/selftest") => {
                match crate::warm_handoff_quiesce::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(body) => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            &body,
                        );
                    }
                }
            }
            ("POST", "/boot/warm-reboot") => {
                self.handle_warm_reboot(conn_idx, path, body_part);
            }
            ("GET", "/clipboard") => {
                let body = crate::clipboard::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/clipboard") => {
                self.handle_clipboard_post(conn_idx, body_part);
            }
            ("GET", "/displays") => {
                let outputs = crate::gpu_bridge::display_outputs_snapshot().map(|inv| inv.json());
                let (gw, gh) = crate::fb::screen_dims();
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                let _ = writeln!(
                    body,
                    "{{\"gop\":[{gw},{gh}],\"outputs\":{}}}",
                    outputs.as_deref().unwrap_or("null")
                );
                self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
            }
            ("POST", "/displays/mode") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::DisplaySetMode {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            _ => return self.try_dispatch_apps_and_vr_games(conn_idx, ctx),
        }
        true
    }

    fn handle_warm_reboot(&mut self, conn_idx: usize, path: &str, body_part: &str) {
        let target_str = query_param(path, "target")
            .or_else(|| crate::tools::extract_json_str(body_part, "target"));
        let path_param =
            query_param(path, "path").or_else(|| crate::tools::extract_json_str(body_part, "path"));
        let sha_str = query_param(path, "sha256")
            .or_else(|| crate::tools::extract_json_str(body_part, "sha256"));
        let dry_run = query_param(path, "dry_run")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            || crate::tools::extract_json_bool(body_part, "dry_run") == Some(true);
        let consume_try = query_param(path, "consume_try")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .or_else(|| crate::tools::extract_json_bool(body_part, "consume_try"))
            .unwrap_or(true);

        let expected_sha256 = match sha_str {
            Some(ref s) if !s.trim().is_empty() => {
                match cranos_runtime::warm_handoff::parse_sha256_hex(s) {
                    Some(d) => Some(d),
                    None => {
                        self.send_api_http_response(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            "{\"ok\":false,\"error\":\"sha256 must be 64 hex characters\"}\n",
                        );
                        return;
                    }
                }
            }
            _ => None,
        };

        let target = match target_str.as_deref() {
            None | Some("") => match path_param {
                Some(p) if !p.trim().is_empty() => crate::boot_slots::WarmTarget::Path { path: p },
                _ => crate::boot_slots::WarmTarget::Auto,
            },
            Some("auto") => crate::boot_slots::WarmTarget::Auto,
            Some("slot_b") | Some("b") | Some("B") => crate::boot_slots::WarmTarget::SlotB,
            Some("stable") | Some("Stable") => crate::boot_slots::WarmTarget::Stable,
            Some("path") => match path_param {
                Some(p) if !p.trim().is_empty() => crate::boot_slots::WarmTarget::Path { path: p },
                _ => {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"target=path requires path parameter\"}\n",
                    );
                    return;
                }
            },
            Some(other) => {
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                body.reserve(other.len() + 96);
                body.push_str("{\"ok\":false,\"error\":\"unknown warm-reboot target '");
                let _ = write_json_escaped(&mut body, other);
                body.push_str("' (want auto|slot_b|stable|path)\"}\n");
                self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                return;
            }
        };

        self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
        self.pending_http_actions
            .push(PendingHttpAction::WarmReboot {
                conn_idx,
                req: crate::warm_handoff::WarmRebootRequest {
                    target,
                    expected_sha256,
                    dry_run,
                    consume_try,
                },
            });
    }
}
