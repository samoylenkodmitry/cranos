use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param};

impl NetStack {
    pub(super) fn try_dispatch_vr_host_desktop(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path = ctx.path;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "GET" && path_base == "/vr/status" {
            let status = crate::vr_host::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/vr/menu" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrMenu { conn_idx });
        } else if method == "POST" && path_base == "/vr/menu/request" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrMenuRequest {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vr/stream" {
            let cfg = crate::vr_host::stream_config_json();
            self.send_api_json_line(conn_idx, "200 OK", &cfg);
        } else if method == "POST" && path_base == "/vr/stream" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrSetStream {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vr/stream/policy" {
            let body = crate::vr_stream_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vr/stream/selftest" {
            let body = crate::vr_stream_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vr/pair/approve" {
            let code = query_param(path, "code")
                .and_then(|s| s.replace(' ', "").parse::<u32>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "code").map(|v| v as u32))
                .or_else(|| {
                    crate::tools::extract_json_str(body_part, "code")
                        .and_then(|s| s.replace(' ', "").parse::<u32>().ok())
                });
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrPairApprove { conn_idx, code });
        } else if method == "POST" && path_base == "/vr/pair/deny" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrPairDeny { conn_idx });
        } else if method == "GET" && path_base == "/vr/desktop/status" {
            let status = crate::desktop_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vr/desktop/grant" {
            let grant_id = crate::desktop_bridge::grant_host_desktop();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"grant_id\":{grant_id}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vr/desktop/revoke" {
            crate::desktop_bridge::revoke_host_desktop();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", "{\"ok\":true}\n");
        } else if method == "GET" && path_base == "/vr/workspace" {
            let body = crate::vr_spatial_workspace::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vr/workspace/lift" {
            let (status, body) = crate::vr_spatial_workspace::lift_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vr/workspace/dock" {
            let (status, body) = crate::vr_spatial_workspace::dock_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else {
            return false;
        }
        true
    }
}
