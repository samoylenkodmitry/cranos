use super::super::stack::NetStack;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param_cow, write_json_escaped};
use cranos_runtime::kernel_net_process_hotpath::extract_json_uint_ref;

impl NetStack {
    pub(super) fn try_dispatch_gpu_runtime(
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

        if (method == "GET" || method == "POST") && path_base == "/gpu/config" {
            if method == "POST" {
                let parse_b = |k: &str| -> Option<bool> {
                    query_param_cow(path, k)
                        .and_then(|v| match v.as_ref() {
                            "1" | "true" | "yes" | "on" => Some(true),
                            "0" | "false" | "no" | "off" => Some(false),
                            _ => None,
                        })
                        .or_else(|| crate::tools::extract_json_bool(body_part, k))
                };
                let parse_u = |k: &str| -> Option<usize> {
                    query_param_cow(path, k)
                        .and_then(|v| v.parse::<usize>().ok())
                        .or_else(|| extract_json_uint_ref(body_part, k))
                };
                crate::nvgpu_qwen4::set_config(crate::nvgpu_qwen4::Qwen4ConfigUpdate {
                    dense_q4: parse_b("dense_q4"),
                    promote_min_freq: parse_u("promote_min_freq")
                        .map(|v| v.min(u16::MAX as usize) as u16),
                    max_promote_per_layer: parse_u("max_promote"),
                    max_inflight_ce: parse_u("max_inflight"),
                    ctx_override: parse_u("ctx"),
                    moe_spec_budget: parse_u("moe_spec"),
                    dflash_enabled: parse_b("dflash"),
                    dflash_q4: parse_b("df_q4"),
                    dflash_adaptive: parse_b("df_adapt"),
                    dflash_draft_max: parse_u("draft_max"),
                    dflash_p_min_x100: parse_u("p_min"),
                    mtp_enabled: parse_b("mtp"),
                    mtp_draft_max: parse_u("mtp_k"),
                    cpu_workers: parse_u("cpu_workers"),
                    qmd_prof: parse_b("qmd_prof"),
                    cache_mib: parse_u("cache_mib"),
                });
                if parse_b("reset_prof") == Some(true) {
                    crate::nvgpu_qwen4::reset_prof();
                }
            }
            let c = crate::nvgpu_qwen4::get_config();
            let prof = crate::nvgpu_qwen4::prof_line().unwrap_or_default();
            let status_line = crate::nvgpu_llm::status_line();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(512 + status_line.len() + prof.len());
            let _ = write!(
                body,
                "{{\"dense_q4\":{},\"promote_min_freq\":{},\"max_promote\":{},\"max_inflight\":{},\"ctx\":{},\"moe_spec\":{},\"dflash\":{},\"df_q4\":{},\"df_adapt\":{},\"draft_max\":{},\"p_min\":{},\"mtp\":{},\"mtp_k\":{},\"cpu_workers\":{},\"qmd_prof\":{},\"cache_mib\":{},\"status\":\"",
                c.dense_q4,
                c.promote_min_freq,
                c.max_promote_per_layer,
                c.max_inflight_ce,
                c.ctx_override,
                c.moe_spec_budget,
                c.dflash_enabled,
                c.dflash_q4,
                c.dflash_adaptive,
                c.dflash_draft_max,
                c.dflash_p_min_x100,
                c.mtp_enabled,
                c.mtp_draft_max,
                c.cpu_workers,
                c.qmd_prof,
                c.cache_mib,
            );
            let _ = write_json_escaped(&mut body, &status_line);
            body.push_str("\",\"prof\":\"");
            let _ = write_json_escaped(&mut body, &prof);
            body.push_str("\"}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/gpu/qmd_prof" {
            let body = crate::nvgpu_qwen4::qmd_prof_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && (path_base == "/gpu/hal" || path_base == "/gpu/hal/status") {
            let body = crate::gpu_hal::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/hal/arch_selftest" {
            let body = crate::gpu_hal::arch_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/vas/status" {
            let body = crate::nvgpu_exec::vas_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/vas/clients" {
            let body = crate::nvgpu_exec::vas_clients_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/vas/selftest" {
            let body = crate::nvgpu_exec::vas_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/faults/status" {
            let body = crate::gpu_fault_recovery::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/faults/selftest" {
            let body = crate::gpu_fault_recovery::run_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/virtio_probe" {
            match crate::virtio_gpu::run_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/gpu/probe_3d" {
            match crate::nvgpu_exec::probe_turing_3d() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_clear" {
            match crate::nvgpu_3d::run_clear_and_tex_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_triangle" {
            match crate::nvgpu_3d::run_triangle_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_wgsl" {
            match crate::nvgpu_3d::run_cranpose_wgsl_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else {
            return false;
        }
        true
    }
}
