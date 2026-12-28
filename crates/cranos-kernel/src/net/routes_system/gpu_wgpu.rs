use super::super::stack::NetStack;
#[cfg(feature = "wgpu-custom")]
use alloc::borrow::Cow;
use alloc::string::String;
#[cfg(feature = "wgpu-custom")]
use core::fmt::Write as _;
use cranos_net::http::HttpRequestContext;
#[cfg(feature = "wgpu-custom")]
use cranos_net::http::{query_param, query_param_cow, write_json_escaped};
#[cfg(feature = "wgpu-custom")]
use cranos_runtime::openai_sse::push_u64_dec;

impl NetStack {
    pub(super) fn try_dispatch_gpu_wgpu(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        let HttpRequestContext {
            method,
            #[cfg_attr(not(feature = "wgpu-custom"), allow(unused_variables))]
            path,
            path_base,
            hdr_part: _,
            #[cfg_attr(not(feature = "wgpu-custom"), allow(unused_variables))]
            body_part,
        } = ctx;

        if method == "GET" && path_base == "/gpu/wgpu" {
            #[cfg(feature = "wgpu-custom")]
            let body = crate::wgpu_custom::status_json();
            #[cfg(not(feature = "wgpu-custom"))]
            let body = String::from("{\"enabled\":false}\n");
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/shaders/store" {
            let body = crate::shader_pack_store::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/shaders/store/verify" {
            match crate::shader_pack_store::verify_self_check_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/demo/gpu_screenshot" {
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            {
                let tab = query_param_cow(path, "tab");
                let w = query_param_cow(path, "w")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(640);
                let h = query_param_cow(path, "h")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(360);
                match crate::demo_host::render_wgpu_demo_bmp(tab.as_deref(), w, h) {
                    Ok(bmp) => self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp),
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without desktop-demo,wgpu-custom features\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/load_shader_pack" {
            #[cfg(feature = "wgpu-custom")]
            {
                let pack_path = query_param_cow(path, "path")
                    .unwrap_or(Cow::Borrowed("/EFI/cranos/SHADERS.CRNP"));
                match crate::wgpu_custom::load_shader_pack_from_path(&pack_path) {
                    Ok(entries) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(pack_path.len() + 48);
                        body.push_str("{\"ok\":true,\"path\":\"");
                        let _ = write_json_escaped(&mut body, &pack_path);
                        body.push_str("\",\"entries\":");
                        push_u64_dec(&mut body, entries as u64);
                        body.push_str("}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/compile_spirv" {
            #[cfg(feature = "wgpu-custom")]
            {
                let spv_path = query_param(path, "path").unwrap_or_default();
                let stage = query_param(path, "stage").unwrap_or_default();
                let entry = query_param(path, "entry").unwrap_or_else(|| String::from("main"));
                let sm = match query_param(path, "sm") {
                    Some(raw) => match raw.parse::<u32>() {
                        Ok(val) => Some(val),
                        Err(_) => {
                            self.send_api_http_response(
                                conn_idx,
                                "422 Unprocessable Entity",
                                "application/json",
                                "{\"ok\":false,\"error\":\"invalid sm parameter\"}\n",
                            );
                            return true;
                        }
                    },
                    None => None,
                };
                let hash_raw = query_param(path, "wgsl_hash").unwrap_or_default();
                let hash_hex = hash_raw.strip_prefix("0x").unwrap_or(&hash_raw);
                let wgsl_hash = match u64::from_str_radix(hash_hex, 16) {
                    Ok(val) => val,
                    Err(_) => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            "{\"ok\":false,\"error\":\"invalid hex wgsl_hash parameter\"}\n",
                        );
                        return true;
                    }
                };
                let surface_id = match query_param(path, "surface_id") {
                    Some(raw) => match raw.parse::<u64>().ok().filter(|&v| v != 0) {
                        Some(val) => val,
                        None => {
                            self.send_api_http_response(
                                conn_idx,
                                "422 Unprocessable Entity",
                                "application/json",
                                "{\"ok\":false,\"error\":\"invalid surface_id parameter\"}\n",
                            );
                            return true;
                        }
                    },
                    None => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            "{\"ok\":false,\"error\":\"missing surface_id parameter\"}\n",
                        );
                        return true;
                    }
                };
                if spv_path.is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "422 Unprocessable Entity",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing path parameter\"}\n",
                    );
                    return true;
                }
                match crate::wgpu_custom::compile_spirv_from_path(
                    surface_id, &spv_path, wgsl_hash, &stage, &entry, sm,
                ) {
                    Ok((pack_id, target_sm, crnv_bytes)) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"pack_id\":{pack_id},\"surface_id\":{surface_id},\"sm\":{target_sm},\"crnv_bytes\":{crnv_bytes}}}"
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/compile_wgsl" {
            #[cfg(feature = "wgpu-custom")]
            {
                match crate::wgpu_custom::compile_wgsl_http_request(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        let body = err.to_http_422_json();
                        self.send_api_http_response(
                            conn_idx,
                            err.http_status(),
                            "application/json",
                            &body,
                        );
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "GET" && path_base == "/gpu/compiler/status" {
            let body = crate::shader_compiler_ring3::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/compiler/selftest" {
            let (ok, body) = crate::shader_compiler_ring3::run_fault_recovery_selftest_json();
            let status = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/revoke_surface" {
            #[cfg(feature = "wgpu-custom")]
            {
                match crate::wgpu_custom::revoke_surface_http_request(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/bench_keys" {
            #[cfg(feature = "wgpu-custom")]
            {
                let keys = query_param_cow(path, "keys")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(40)
                    .clamp(1, 200);
                let frames = query_param_cow(path, "frames")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(1, 64);
                match crate::render_bench::run_json(keys, frames) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_demo_probe" {
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            {
                let tab = query_param_cow(path, "tab");
                let w = query_param_cow(path, "w")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(640);
                let h = query_param_cow(path, "h")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(360);
                let present =
                    query_param_cow(path, "present").is_some_and(|v| v == "1" || v == "true");
                match crate::demo_host::run_wgpu_demo_probe(tab.as_deref(), w, h, present) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without desktop-demo,wgpu-custom features\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_shader_security_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_shader_security_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_3d_ext_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_ext_3d_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_3d_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_3d_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features wgpu-custom\"}\n",
            );
        } else {
            return false;
        }
        true
    }
}
