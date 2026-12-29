use super::super::stack::NetStack;
use core::fmt::Write as _;
use cranos_net::http::HttpRequestContext;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    parse_net_zygote_kill_req, parse_net_zygote_spawn_req, parse_net_zygote_stop_req,
    parse_net_zygote_warm_req,
};

impl NetStack {
    pub(super) fn try_dispatch_zygote_apps(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "GET" && path_base == "/zygote/status" {
            let status = crate::zygote_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/zygote/warm" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_warm_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.group.map_or("desktop", |x| x.resolve(&json_scratch));
                    let image = v.image.map_or("venus", |x| x.resolve(&json_scratch));
                    let venus = v.venus.unwrap_or(true);
                    let web = v.web.unwrap_or(true);
                    match crate::tools::start_zygote_group_vm(group, image, venus, web) {
                        Ok(surface) => {
                            let z = crate::zygote_bridge::status_json();
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            body.reserve(group.len() + z.len() + 48);
                            let _ = writeln!(
                                body,
                                "{{\"ok\":true,\"group\":{group:?},\"surface_id\":{surface},\"zygote\":{z}}}"
                            );
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        }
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
        } else if method == "POST" && path_base == "/zygote/spawn" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_spawn_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.group.map_or("desktop", |x| x.resolve(&json_scratch));
                    let program = v.program.map_or("", |x| x.resolve(&json_scratch));
                    let label = v.label.map_or(program, |x| x.resolve(&json_scratch));
                    let web = v.web.unwrap_or(false);
                    let venus = v.venus.unwrap_or(false);
                    let x11 = v.x11.unwrap_or(false);
                    let open_file = v.open_file.map_or("", |x| x.resolve(&json_scratch));
                    let mut flags = 0u32;
                    if venus {
                        flags |= cranos_runtime::zygote::SPAWN_FLAG_WAYLAND
                            | cranos_runtime::zygote::SPAWN_FLAG_VENUS;
                    }
                    if x11 {
                        flags |= cranos_runtime::zygote::SPAWN_FLAG_X11;
                    }
                    if web {
                        flags |= cranos_runtime::zygote::SPAWN_FLAG_WEB;
                    }
                    match crate::zygote_bridge::enqueue_spawn_raw(
                        group, None, program, label, flags, 0, "", "", open_file,
                    ) {
                        Ok((binding, app_id)) => {
                            let _ = crate::live_window::focus_surface(binding.surface);
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            let _ = writeln!(
                                body,
                                "{{\"ok\":true,\"group\":{group:?},\"app_id\":{app_id},\"surface_id\":{}}}",
                                binding.surface
                            );
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        }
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
        } else if method == "POST" && path_base == "/zygote/kill" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_kill_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.group.map_or("desktop", |x| x.resolve(&json_scratch));
                    let app_id = v.app_id.unwrap_or(0) as u32;
                    match crate::zygote_bridge::enqueue_kill(group, app_id) {
                        Ok(()) => self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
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
        } else if method == "POST" && path_base == "/zygote/stop" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_zygote_stop_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let group = v.map_or("desktop", |x| x.resolve(&json_scratch));
                    match crate::zygote_bridge::enqueue_shutdown(group) {
                        Ok(()) => self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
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
        } else if method == "GET" && path_base == "/apps" {
            let (profiles, apps, win11_avail) = crate::app_registry::snapshot();
            let hotkeys = crate::system_config::effective_hotkeys();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(512 + (profiles.len() + apps.len() + hotkeys.len()) * 128);
            let _ = write!(
                body,
                "{{\"ok\":true,\"win11_available\":{win11_avail},\"profiles\":["
            );
            for (i, p) in profiles.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":{:?},\"label\":{:?},\"image\":{:?},\"shared\":{},\"pool_warm\":{}}}",
                    p.id,
                    p.label,
                    p.image,
                    p.shared,
                    crate::vm_snapshot_host::has_base_snapshot(&p.image)
                );
            }
            body.push_str("],\"apps\":[");
            for (i, a) in apps.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":{:?},\"label\":{:?},\"source\":{:?},\"backend\":{:?},\"command\":{:?}}}",
                    a.id,
                    a.label,
                    a.source.as_str(),
                    a.backend.as_str(),
                    a.command
                );
            }
            body.push_str("],\"hotkeys\":[");
            for (i, h) in hotkeys.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(
                    body,
                    "{{\"id\":{:?},\"chord\":{:?},\"action\":{:?},\"intercept_in_guest\":{}}}",
                    h.id,
                    h.chord.display_label(),
                    h.action.label(),
                    h.intercept_in_guest
                );
            }
            let vb = crate::vram_arbiter::current_ui_vram_budget();
            let _ = writeln!(
                body,
                "],\"vram_budget\":{{\"ui_reserve_mib\":{},\"model_budget_mib\":{},\"kv_budget_mib\":{},\"chunk_deadline_us\":{}}}}}",
                vb.ui_reserve_mib(),
                vb.model_budget_mib(),
                vb.kv_budget_mib(),
                crate::vram_arbiter::chunk_deadline_us(),
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/desktop/pause" {
            let (longest, disk) = crate::pass_time::take_longest_us();
            let saving = crate::fat32::is_saving()
                || crate::vr_captures::is_saving()
                || crate::boot_slots::is_busy();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(
                body,
                "{{\"longest_us\":{longest},\"disk_us\":{disk},\"saving\":{saving}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else {
            return false;
        }
        true
    }
}
