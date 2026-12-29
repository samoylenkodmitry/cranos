use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use super::super::telemetry::MODEL_LOADING_ACTIVE;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow, write_json_escaped};

impl NetStack {
    pub(super) fn try_dispatch_openai_config(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path = ctx.path;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "GET" && path_base == "/config" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ConfigStatus { conn_idx });
        } else if method == "GET" && path_base == "/time" {
            let status = crate::local_time::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/time/sync/policy" {
            let body = crate::time_sync_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/time/sync/selftest" {
            let (ok, body) = crate::time_sync_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "POST" && path_base == "/config" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SystemConfig {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/containers/mounts" {
            let container = query_param(path, "container");
            let (status, body) = crate::container_mount_policy::status_json(container.as_deref());
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/containers/mounts/grant" {
            let (status, body) = crate::container_mount_policy::grant_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/containers/mounts/revoke" {
            let (status, body) = crate::container_mount_policy::revoke_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/containers/mounts/check" {
            let (status, body) = crate::container_mount_policy::check_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/config/containers" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ContainersConfig {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/intents" {
            let target_path = query_param_cow(path, "path");
            let verb = query_param_cow(path, "verb")
                .and_then(|v| cranos_runtime::intent::IntentVerb::parse(&v));
            let json = crate::intents::resolution_json(target_path.as_deref(), verb);
            self.send_api_json_line(conn_idx, "200 OK", &json);
        } else if method == "POST" && path_base == "/intents/default" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::IntentsDefault {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/files/open" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::FilesOpen {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/v1/models" {
            let m = if self.active_model_name.is_empty() {
                "none"
            } else {
                self.active_model_name.as_str()
            };
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(m.len() + 64);
            body.push_str("{\"object\":\"list\",\"data\":[{\"id\":\"");
            let _ = write_json_escaped(&mut body, m);
            body.push_str("\",\"object\":\"model\",\"owned_by\":\"cranos\"}]}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/v1/chat/completions" {
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            if (self.active_model_name.is_empty() && !loading) || self.pending_api_prompt.is_some()
            {
                self.send_api_http_response(
                    conn_idx,
                    "503 Service Unavailable",
                    "application/json",
                    "{\"error\":\"no model loaded or inference busy\"}\n",
                );
                return true;
            }
            match crate::openai::parse_chat_request(body_part) {
                Ok(req) => {
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_api_prompt = Some((conn_idx, req));
                }
                Err(e) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(e.len() + 56);
                    body.push_str("{\"error\":{\"message\":\"");
                    let _ = write_json_escaped(&mut body, e);
                    body.push_str("\",\"type\":\"invalid_request_error\"}}\n");
                    self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                }
            }
        } else {
            return false;
        }
        true
    }
}
