use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::HttpRequestContext;

impl NetStack {
    pub(super) fn try_dispatch_desktop_storage(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let &HttpRequestContext {
            method,
            path: _,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        match (method, path_base) {
            ("GET", "/desktop/text/policy") => {
                let body = crate::display_text_policy::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/text/selftest") => {
                let (ok, body) = crate::display_text_policy::selftest_json();
                let code = if ok {
                    "200 OK"
                } else {
                    "500 Internal Server Error"
                };
                self.send_api_http_response(conn_idx, code, "application/json", &body);
            }
            ("GET", "/desktop") | ("POST", "/desktop") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions.push(PendingHttpAction::Desktop {
                    conn_idx,
                    payload: if method == "POST" {
                        String::from(body_part)
                    } else {
                        String::new()
                    },
                });
            }
            ("GET", "/desktop/controls") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::DesktopControls { conn_idx });
            }
            ("GET", "/desktop/work_state") => {
                let status = crate::work_state::status_json();
                self.send_api_json_line(conn_idx, "200 OK", &status);
            }
            ("GET", "/desktop/tray") => {
                let body = crate::system_tray::tray_status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/tray/invoke") => {
                let (status, body) = crate::system_tray::invoke_tray_json(body_part);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/desktop/hotkeys") => {
                let body = crate::system_tray::hotkeys_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/desktop/pacer/status") => {
                let body = crate::frame_pacer::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/pacer/selftest") => {
                let body = crate::frame_pacer::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/desktop/workspace/policy") => {
                let body = crate::workspace_window_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/workspace/selftest") => {
                let body = crate::workspace_window_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/desktop/dnd/policy") => {
                let body = crate::notification_dnd_policy::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/dnd/selftest") => {
                let body = crate::notification_dnd_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/desktop/dnd-transfer/policy") => {
                let body = crate::dnd_transfer_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/dnd-transfer/selftest") => {
                match crate::dnd_transfer_policy::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/desktop/color/policy") => {
                let body = crate::color_management_policy::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/color/selftest") => {
                let body = crate::color_management_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/desktop/print/policy") => {
                let body = crate::print_spool_policy::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/print/selftest") => match crate::print_spool_policy::selftest_json()
            {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            },
            ("GET", "/desktop/screen-share/policy") => {
                let body = crate::screen_share_portal::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/desktop/screen-share/selftest") => {
                match crate::screen_share_portal::selftest_json() {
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
            }
            ("GET", "/storage/service") => {
                let status = crate::storage_bridge::status_json();
                self.send_api_json_line(conn_idx, "200 OK", &status);
            }
            ("POST", "/storage/service/start") => match crate::tools::start_storage_service_vm() {
                Ok(()) => {
                    let svc = crate::storage_bridge::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(svc.len() + 32);
                    let _ = writeln!(body, "{{\"ok\":true,\"storage_service\":{svc}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            },
            ("POST", "/storage/service/stop") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::StopStorageService { conn_idx });
            }
            ("POST", "/storage/service/allow-writes") => {
                match crate::storage_bridge::allow_writes_with_faulted_disk() {
                    Ok(changed) => {
                        let svc = crate::storage_bridge::status_json();
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(svc.len() + 48);
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"changed\":{changed},\"storage_service\":{svc}}}"
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                }
            }
            ("GET", "/storage/sticks") => {
                let status = crate::sticks::status_json();
                self.send_api_json_line(conn_idx, "200 OK", &status);
            }
            ("GET", "/storage/volumes/health") => {
                let body = crate::volume_health_status::health_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/storage/volumes/selftest") => {
                match crate::volume_health_status::selftest_json() {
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
            }
            _ => return false,
        }
        true
    }
}
