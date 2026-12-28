use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use super::super::telemetry::MODEL_LOADING_ACTIVE;
use alloc::string::String;
use core::fmt::Write as _;
use core::sync::atomic::Ordering;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow};

impl NetStack {
    pub(super) fn try_dispatch_models_llm(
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

        if method == "GET" && path_base == "/models" {
            let rescan = query_param(path, "rescan")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ListModels { conn_idx, rescan });
        } else if method == "POST" && path_base == "/models/load" {
            let selector = query_param(path, "index")
                .or_else(|| query_param(path, "name"))
                .or_else(|| crate::tools::extract_json_str(body_part, "index"))
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_else(|| String::from("0"));
            let backend = query_param(path, "backend")
                .or_else(|| crate::tools::extract_json_str(body_part, "backend"));
            let fallback = query_param(path, "fallback")
                .or_else(|| crate::tools::extract_json_str(body_part, "fallback"));
            let open_chat = query_param_cow(path, "open_chat")
                .is_some_and(|v| matches!(v.as_ref(), "1" | "true" | "on"))
                || crate::tools::extract_json_bool(body_part, "open_chat").unwrap_or(false);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::LoadModel {
                    conn_idx,
                    selector,
                    backend,
                    fallback,
                    open_chat,
                });
        } else if method == "POST" && path_base == "/models/cancel" {
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            if loading {
                crate::input::request_live_cancel();
            }
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(
                body,
                "{{\"ok\":true,\"cancel_requested\":{loading},\"loading\":{loading}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/models/unload" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::UnloadModel { conn_idx });
        } else if method == "GET" && path_base == "/llm/policy/status" {
            let body = crate::llm_runtime_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/llm/policy/selftest" {
            match crate::llm_runtime_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/llm/sandbox/policy" {
            let body = crate::llm_agent_sandbox::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/llm/sandbox/selftest" {
            let body = crate::llm_agent_sandbox::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else {
            return false;
        }
        true
    }
}
