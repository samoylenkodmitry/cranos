use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use super::super::telemetry::zero_block_boot_json;
use cranos_net::http::{HttpRequestContext, dev_http_status, query_param, query_param_cow};

impl NetStack {
    pub(super) fn try_dispatch_boot_build(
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

        if method == "GET" && path_base == "/boot/entries" {
            let body = crate::forensics::uefi_boot_entries_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/trace" {
            let body = crate::boot_trace::trace_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/budget" {
            let profile = query_param_cow(path, "profile");
            let persist = query_param_cow(path, "persist")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            match crate::boot_budget::budget_json(profile.as_deref(), persist) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    self.send_api_serde_err(conn_idx, "400 Bad Request", false, &error, false)
                }
            }
        } else if method == "POST" && path_base == "/boot/budget/compare" {
            let profile = query_param_cow(path, "profile");
            let pct = query_param_cow(path, "max_regression_pct");
            let us = query_param_cow(path, "max_regression_us");
            match crate::boot_budget::compare_json(
                body_part,
                profile.as_deref(),
                pct.as_deref(),
                us.as_deref(),
            ) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    self.send_api_serde_err(conn_idx, "400 Bad Request", false, &error, false)
                }
            }
        } else if method == "GET" && path_base == "/boot/zero_block" {
            let body = zero_block_boot_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/slots" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::Status,
                });
        } else if method == "GET" && path_base == "/boot/last_crash" {
            let body = crate::crash_log::read_last();
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &body);
        } else if method == "POST" && path_base == "/boot/arm_b" {
            let tries = query_param(path, "tries")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::ArmB { tries },
                });
        } else if method == "POST" && path_base == "/boot/promote" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::Promote,
                });
        } else if matches!(
            (method, path_base),
            (
                "POST",
                "/build/toolchain/verify" | "/build/toolchain/cancel"
            ) | ("GET", "/build/toolchain/status")
        ) {
            let result = if path_base == "/build/toolchain/verify" {
                crate::toolchain::start(body_part)
            } else {
                let id = query_param_cow(path, "id")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                crate::toolchain::status(id, method == "POST")
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => self.send_api_serde_err(
                    conn_idx,
                    "422 Unprocessable Entity",
                    false,
                    error,
                    false,
                ),
            }
        } else if method == "GET" && path_base == "/build/status" {
            let body = crate::build_service::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/build/graph/status" {
            let body = crate::build_graph::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/graph/selftest" {
            match crate::build_graph::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/build/backends/capabilities" {
            let body = crate::build_service::backend_capabilities_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/llvm_lld_shader/verify" {
            match crate::build_service::run_llvm_lld_shader_provenance_verify_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/build/stage3/verify" {
            match crate::build_service::run_stage3_frozen_verify_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST"
            && matches!(
                path_base,
                "/build/cargo_pipeline/probe" | "/api/build/cargo_pipeline_probe"
            )
        {
            match crate::build_service::run_native_cargo_pipeline_probe_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/build/bootstrap/status" {
            let body = crate::toolchain_bootstrap::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/build/ddc/status" {
            let body = crate::ddc_bootstrap::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/ddc/selftest" {
            let body = crate::ddc_bootstrap::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if matches!(
            (method, path_base),
            (
                "POST",
                "/build/bootstrap/verify"
                    | "/build/bootstrap/promote"
                    | "/build/bootstrap/rollback"
            )
        ) {
            let result = match path_base {
                "/build/bootstrap/verify" => crate::toolchain_bootstrap::verify_json(body_part),
                "/build/bootstrap/promote" => crate::toolchain_bootstrap::promote_json(body_part),
                _ => crate::toolchain_bootstrap::rollback_json(body_part),
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err((code, body)) => {
                    self.send_api_http_response(
                        conn_idx,
                        dev_http_status(code),
                        "application/json",
                        &body,
                    );
                }
            }
        } else {
            return false;
        }
        true
    }
}
