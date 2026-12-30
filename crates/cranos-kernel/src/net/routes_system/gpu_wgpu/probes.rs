use super::super::super::stack::NetStack;
use cranos_net::http::HttpRequestContext;
#[cfg(feature = "wgpu-custom")]
use cranos_net::http::query_param_cow;

impl NetStack {
    pub(super) fn try_dispatch_gpu_wgpu_probes(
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
            body_part: _,
        } = ctx;

        if method == "POST" && path_base == "/demo/gpu_screenshot" {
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
