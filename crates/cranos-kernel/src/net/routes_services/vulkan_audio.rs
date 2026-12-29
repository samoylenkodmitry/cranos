use super::super::stack::NetStack;
use cranos_net::http::HttpRequestContext;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    parse_net_opt_bool_field, parse_net_vulkan_venus_req,
};

impl NetStack {
    pub(super) fn try_dispatch_vulkan_audio(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "GET" && path_base == "/vulkan/status" {
            let status = crate::vulkan_host::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vulkan/bench" {
            let present = parse_net_opt_bool_field(body_part, "present", true);
            match crate::vulkan_host::run_vulkan_hardware_bench(present) {
                Ok(json) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &json)
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vulkan/venus" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_vulkan_venus_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let hex = v.map_or("", |x| x.resolve(&json_scratch));
                    match crate::vulkan_host::execute_venus_hex(hex) {
                        Ok(json) => self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            &json,
                        ),
                        Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
                    }
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/vulkan/pv_vsock/status" {
            let status = crate::vulkan_host::pv_vsock_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &status);
        } else if method == "POST" && path_base == "/vulkan/pv_vsock/selftest" {
            let body = crate::vulkan_host::run_pv_vsock_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && (path_base == "/audio" || path_base == "/audio/status") {
            let status = crate::audio::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/audio" {
            match crate::audio::apply_http_json(body_part) {
                Ok(json) => self.send_api_json_line(conn_idx, "200 OK", &json),
                Err(err) => self.send_api_debug_ok_err(conn_idx, "400 Bad Request", &err),
            }
        } else if method == "POST" && path_base == "/audio/output/disconnect" {
            match crate::audio::disconnect_output_http_json() {
                Ok(json) => self.send_api_json_line(conn_idx, "200 OK", &json),
                Err(err) => self.send_api_debug_ok_err(conn_idx, "503 Service Unavailable", &err),
            }
        } else if method == "POST" && path_base == "/audio/output/restart" {
            match crate::audio::restart_output_http_json() {
                Ok(json) => self.send_api_json_line(conn_idx, "200 OK", &json),
                Err(err) => self.send_api_debug_ok_err(conn_idx, "503 Service Unavailable", &err),
            }
        } else if method == "GET" && path_base == "/audio/router/status" {
            let body = crate::audio_router_status::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/audio/router/selftest" {
            match crate::audio_router_status::selftest_json() {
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
        } else if method == "GET" && path_base == "/media/sessions/status" {
            let body = crate::media_session_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/media/sessions/selftest" {
            match crate::media_session_policy::selftest_json() {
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
        } else {
            return false;
        }
        true
    }
}
