use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, write_json_escaped};

impl NetStack {
    pub(super) fn try_dispatch_gpu_display(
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
            ("POST", "/vm/probe64") => match crate::svm::run_long_mode_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err_squote(conn_idx, "501 Not Implemented", &err),
            },
            ("GET", "/gpu/vsync") => {
                let body = crate::nvgpu_ui::vsync_status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/gpu/compositor") | ("GET", "/gpu/compositor/status") => {
                let body = crate::gpu_compositor::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/gpu/compositor") => {
                if let Some(b) = query_param(path, "backend") {
                    if b.eq_ignore_ascii_case("cpu_reference") || b.eq_ignore_ascii_case("cpu") {
                        crate::gpu_compositor::set_preferred_backend(
                            cranos_runtime::compositor::CompositorBackendKind::CpuReference,
                        );
                    } else if b.eq_ignore_ascii_case("gpu_textured_quad")
                        || b.eq_ignore_ascii_case("gpu")
                    {
                        crate::gpu_compositor::set_preferred_backend(
                            cranos_runtime::compositor::CompositorBackendKind::GpuTexturedQuad,
                        );
                    }
                }
                if query_param(path, "inject_alloc_fail")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                {
                    crate::gpu_compositor::inject_next_alloc_failure();
                }
                let body = crate::gpu_compositor::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/gpu/backdrop_isolation_probe") => {
                match crate::gpu_compositor::run_backdrop_isolation_probe() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err);
                    }
                }
            }
            ("POST", "/gpu/quad_composite_probe") => {
                #[cfg(feature = "wgpu-custom")]
                match crate::wgpu_custom::run_quad_composite_probe() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err);
                    }
                }
                #[cfg(not(feature = "wgpu-custom"))]
                self.send_api_http_response(
                    conn_idx,
                    "501 Not Implemented",
                    "application/json",
                    "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
                );
            }
            ("GET", "/gpu/vram_arbiter") => {
                let body = crate::vram_arbiter::status_json(self.inference);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/display/topology") => {
                let body = crate::display_topology::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/display/topology") => {
                match crate::display_topology::apply_http_update(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("POST", "/demo/open") => {
                let tab = query_param(path, "tab")
                    .or_else(|| crate::tools::extract_json_str(body_part.trim(), "tab"));
                let gpu = query_param(path, "gpu")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions.push(PendingHttpAction::DemoMode {
                    conn_idx,
                    open: true,
                    tab,
                    gpu,
                });
            }
            ("POST", "/demo/close") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions.push(PendingHttpAction::DemoMode {
                    conn_idx,
                    open: false,
                    tab: None,
                    gpu: false,
                });
            }
            ("POST", "/gpu/vram_arbiter") => {
                if let Some(mib) = query_param(path, "ui_pool_mib")
                    .and_then(|v| v.parse::<u32>().ok())
                    .or_else(|| {
                        crate::tools::extract_json_u64(body_part, "ui_pool_mib").map(|v| v as u32)
                    })
                {
                    let _ = crate::vram_arbiter::set_opt_in_ui_pool_mib(mib);
                }
                if let Some(us) = query_param(path, "chunk_deadline_us")
                    .and_then(|v| v.parse::<u64>().ok())
                    .or_else(|| crate::tools::extract_json_u64(body_part, "chunk_deadline_us"))
                {
                    let _ = crate::vram_arbiter::set_chunk_deadline_us(us);
                }
                let body = crate::vram_arbiter::status_json(self.inference);
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/gpu/vram_arbiter/selftest") => {
                let body = crate::vram_arbiter::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/gpu/glass_blur") => {
                let q_u32 = |k: &str, def: u32| {
                    query_param(path, k)
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(def)
                };
                let x = q_u32("x", 160);
                let y = q_u32("y", 120);
                let w = q_u32("w", 800);
                let h = q_u32("h", 500);
                let radius = q_u32("radius", 8);
                let alpha = q_u32("alpha", 72).min(255) as u8;
                let tint_rgb = query_param(path, "tint")
                    .and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok())
                    .unwrap_or(0x1E293B);
                let sync = q_u32("sync", 0) != 0;
                match crate::nvgpu_ui::apply_glass_blur_rect(
                    x, y, w, h, radius, tint_rgb, alpha, sync,
                ) {
                    Ok(us) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"rect\":[{x},{y},{w},{h}],\"radius\":{radius},\"us\":{us},\"llm_vram_mib\":0}}"
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &err)
                    }
                }
            }
            ("GET", "/gpu/probe") => {
                let body = crate::nvgpu::probe_report();
                self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &body);
            }
            ("POST", "/gpu/pause") => match crate::nvgpu_exec::pause_compute() {
                Ok(()) => {
                    self.send_api_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "{\"ok\":true,\"paused\":true}\n",
                    );
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            },
            ("POST", "/gpu/resume") => {
                crate::nvgpu_exec::resume_compute();
                self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":true,\"paused\":false}\n",
                );
            }
            ("POST", "/gpu/init") => {
                if crate::gpu_bridge::is_card_service_ready() {
                    crate::nvgpu_card::clear_shared_card_unsupported();
                    if crate::nvgpu_exec::try_attach_shared_compute() {
                        self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true,\"mode\":\"shared\",\"status\":\"shared compute ready\"}\n",
                        );
                    } else {
                        self.send_api_http_response(
                            conn_idx,
                            "500 Internal Server Error",
                            "application/json",
                            "{\"ok\":false,\"mode\":\"shared\",\"error\":\"shared compute attach failed\"}\n",
                        );
                    }
                } else {
                    match crate::nvgpu::init_gsp() {
                        Ok(msg) => {
                            #[cfg(feature = "wgpu-custom")]
                            crate::wgpu_custom::reset_gr_fault();
                            self.send_gpu_ok_escaped_field(conn_idx, "status", &msg);
                        }
                        Err(msg) => {
                            self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg)
                        }
                    }
                }
            }
            ("POST", "/gpu/bench") => match crate::nvgpu_exec::run_bench() {
                Ok(msg) => self.send_gpu_ok_escaped_field(conn_idx, "bench", &msg),
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            },
            ("POST", "/gpu/ui_bench") => match crate::nvgpu_ui::run_ui_bench() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            },
            ("POST", "/gpu/unload") => match crate::nvgpu::unload_gsp() {
                Ok(msg) => self.send_gpu_ok_escaped_field(conn_idx, "status", &msg),
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            },
            _ => return false,
        }
        true
    }

    fn send_gpu_ok_escaped_field(&mut self, conn_idx: usize, field: &str, value: &str) {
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
