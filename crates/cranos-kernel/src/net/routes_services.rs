//! Snapshots, sticks, VR, config, intents, models, desktop, and OpenAI chat endpoints.

use super::api_server::{HttpClient, PendingHttpAction};
use super::listener::ApiConnState;
use super::stack::NetStack;
use super::telemetry::MODEL_LOADING_ACTIVE;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::Ordering;
use cranos_net::http::{
    HttpRequestContext, query_param, query_param_cow, url_decode, write_json_escaped,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    parse_net_opt_bool_field, parse_net_opt_str_field, parse_net_snapshot_app_req,
    parse_net_storage_vfs_req, parse_net_uefi_launch_app_req, parse_net_vulkan_venus_req,
    parse_net_zygote_kill_req, parse_net_zygote_spawn_req, parse_net_zygote_stop_req,
    parse_net_zygote_warm_req,
};

impl NetStack {
    pub(super) fn try_dispatch_services(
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

        if method == "GET" && path_base == "/storage/snapshots/retention" {
            let body = crate::snapshot_retention_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/snapshots/retention/selftest" {
            match crate::snapshot_retention_policy::selftest_json() {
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
        } else if method == "POST" && path_base == "/storage/sticks" {
            match crate::sticks::api(body_part) {
                Ok(()) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":true}\n",
                ),
                Err(why) => self.send_api_serde_err(conn_idx, "200 OK", true, &why, true),
            }
        } else if method == "POST" && path_base == "/storage/vfs" {
            let mut json_scratch = self.take_api_json_scratch();
            match parse_net_storage_vfs_req(body_part, &mut json_scratch) {
                Ok(v) => {
                    let action = String::from(v.action.map_or("", |x| x.resolve(&json_scratch)));
                    let path = String::from(v.path.map_or("", |x| x.resolve(&json_scratch)));
                    // The disk can be slow. The desktop goes on until the answer comes.
                    self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                    self.pending_http_actions.push(if action == "write" {
                        PendingHttpAction::WriteText {
                            conn_idx,
                            path,
                            text: String::from(v.text.map_or("", |x| x.resolve(&json_scratch))),
                        }
                    } else {
                        PendingHttpAction::Files {
                            conn_idx,
                            action,
                            path,
                            dst: v.dst.map(|x| String::from(x.resolve(&json_scratch))),
                        }
                    });
                }
                Err(_) => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid JSON body\"}\n",
                ),
            }
            self.return_api_json_scratch(json_scratch);
        } else if method == "GET" && path_base == "/storage/qos/status" {
            let body = crate::io_qos_scheduler::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/qos/selftest" {
            match crate::io_qos_scheduler::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/cpu/topology/policy" {
            let body = crate::cpu_topology_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/cpu/topology/selftest" {
            match crate::cpu_topology_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/memory/pressure/policy" {
            let body = crate::memory_pressure_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/memory/pressure/selftest" {
            match crate::memory_pressure_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/gpu/arbiter/policy" {
            let body = crate::gpu_queue_arbiter::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/arbiter/selftest" {
            match crate::gpu_queue_arbiter::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/gpu/media-engine/policy" {
            let body = crate::media_codec_arbiter::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/media-engine/selftest" {
            match crate::media_codec_arbiter::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/zygote/status" {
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
        } else if method == "POST" && path_base == "/vm/warm_base" {
            let mut json_scratch = self.take_api_json_scratch();
            let image_slot = parse_net_opt_str_field(body_part, "image", &mut json_scratch);
            let image = image_slot.map_or(cranos_runtime::linux_base::KEY, |x| {
                x.resolve(&json_scratch)
            });
            match crate::tools::warm_base_container(image) {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 32);
                    let _ = writeln!(body, "{{\"ok\":true,\"message\":{msg:?}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
            self.return_api_json_scratch(json_scratch);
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
        } else if method == "GET" && path_base == "/vm/snapshots" {
            let status = crate::vm_snapshot_host::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vm/snapshot/bench" {
            let keep = parse_net_opt_bool_field(body_part, "keep", true);
            match crate::vm_snapshot_host::run_cow_snapshot_hardware_bench(keep) {
                Ok(json) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &json)
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vm/snapshot/capture" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VmSnapshotCapture {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/vm/snapshot/restore" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VmSnapshotRestore {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vm/cow-pool/status" {
            let body = crate::cow_snapshot_pool::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vm/cow-pool/selftest" {
            match crate::cow_snapshot_pool::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/vm/uefi/status" {
            let status = crate::svm_uefi::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/vm/uefi/stop" {
            let stopped = crate::svm_uefi::request_stop();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"stopping\":{stopped}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/uefi/store" {
            let storing = crate::svm_uefi::request_store();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"storing\":{storing}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/vm/uefi/stored" {
            let body = crate::svm_uefi::stored::status_json(path.contains("hash=1"));
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "DELETE" && path_base == "/vm/uefi/stored" {
            let removed = crate::svm_uefi::stored::forget();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"removed\":{removed}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/uefi/shutdown" {
            let sent = crate::svm_uefi::request_graceful_shutdown();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(body, "{{\"ok\":true,\"graceful_shutdown\":{sent}}}");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/vm/uefi/launch_app" {
            let mut json_scratch = self.take_api_json_scratch();
            let mut args: Vec<String> = Vec::new();
            let req = parse_net_uefi_launch_app_req(body_part, &mut json_scratch, &mut args);
            let exe = req.exe.map_or("", |x| x.resolve(&json_scratch));
            let label = req.label.map_or("", |x| x.resolve(&json_scratch));
            let cwd = req.cwd.map_or("", |x| x.resolve(&json_scratch));
            // With a disk the call does the same as a click on a program of this Windows.
            let disk = req.disk.map(|x| String::from(x.resolve(&json_scratch)));
            let opens = disk.is_some();
            let network = req
                .network
                .and_then(|x| crate::svm_uefi::GuestNetwork::parse(x.resolve(&json_scratch)));
            let container = disk.map(|disk| {
                let mut container = crate::svm_uefi::UefiVmLaunchConfig::programs(disk, None, None);
                container.network = network.unwrap_or(container.network);
                container
            });
            let sent = container
                .map_or(Ok(()), crate::svm_uefi::windows_base::open)
                .map_err(String::from)
                .and_then(|()| {
                    crate::win_agent_host::enqueue_app_launch(
                        String::from(label),
                        String::from(exe),
                        args,
                        String::from(cwd),
                        opens,
                    )
                });
            self.return_api_json_scratch(json_scratch);
            match sent {
                Ok(run_id) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(body, "{{\"ok\":true,\"run_id\":{run_id}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vm/uefi/recovery_desktop" {
            let open = parse_net_opt_bool_field(body_part, "open", true);
            match crate::win_agent_host::set_recovery_desktop(open) {
                Ok(()) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(body, "{{\"ok\":true,\"recovery_desktop\":{open}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_debug_ok_err(conn_idx, "200 OK", &err),
            }
        } else if method == "POST" && path_base == "/vm/uefi/boot" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VmUefiBoot {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/vm/snapshot/app" {
            let req = parse_net_snapshot_app_req(body_part);
            let exit_after = req.exit;
            let surface_req = req.surface_id;
            let triggered = surface_req
                .or_else(crate::svm_smp::active_app_surface)
                .or_else(crate::svm::active_single_vcpu_surface)
                .filter(|sid| crate::home_mark::save(*sid, exit_after));
            match triggered {
                Some(sid) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"surface_id\":{sid},\"exit\":{exit_after}}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                None => self.send_api_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "{\"ok\":false,\"error\":\"no active app vm\"}\n",
                ),
            }
        } else if method == "DELETE" && path_base == "/vm/snapshots" {
            let mut json_scratch = self.take_api_json_scratch();
            let name_slot = parse_net_opt_str_field(body_part, "name", &mut json_scratch);
            let cleared = if let Some(name) = name_slot
                .map(|x| x.resolve(&json_scratch))
                .filter(|n| !n.is_empty())
            {
                if name == cranos_runtime::linux_base::KEY {
                    crate::svm::linux_base::request();
                }
                let store_removed = if let Some(key) = name.strip_prefix("app:") {
                    crate::vm_snapshot_store::delete_slot(key)
                } else {
                    crate::vm_snapshot_store::delete_slot(name)
                };
                usize::from(crate::vm_snapshot_host::delete_snapshot(name) || store_removed)
            } else {
                crate::svm::linux_base::request();
                crate::vm_snapshot_host::clear_snapshots() + crate::vm_snapshot_store::clear_slots()
            };
            self.return_api_json_scratch(json_scratch);
            let snapshots = crate::vm_snapshot_host::status_json();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(snapshots.len() + 48);
            let _ = writeln!(
                body,
                "{{\"ok\":true,\"removed\":{cleared},\"snapshots\":{snapshots}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/vulkan/status" {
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
        } else if method == "GET" && path_base == "/system/backup/policy" {
            let body = crate::config_backup_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/backup/selftest" {
            match crate::config_backup_policy::selftest_json() {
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
        } else if method == "GET" && path_base == "/system/maintenance/policy" {
            let body = crate::maintenance_sched_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/maintenance/selftest" {
            match crate::maintenance_sched_policy::selftest_json() {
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
        } else if method == "GET" && path_base == "/storage/trash/policy" {
            let body = crate::trash_retention_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/trash/selftest" {
            match crate::trash_retention_policy::selftest_json() {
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
        } else if method == "GET" && path_base == "/storage/nvme-health/policy" {
            let body = crate::nvme_health_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/storage/nvme-health/selftest" {
            match crate::nvme_health_policy::selftest_json() {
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
        } else if method == "GET" && path_base == "/system/quotas" {
            let body = crate::resource_quota::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/quotas/selftest" {
            match crate::resource_quota::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/system/supervisor/status" {
            let body = crate::service_supervisor::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/supervisor/selftest" {
            let body = crate::service_supervisor::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/capture/pipeline/status" {
            let body = crate::capture_pipeline::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/capture/pipeline/selftest" {
            match crate::capture_pipeline::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/config" {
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
        } else if method == "GET" && path_base == "/vr/status" {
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
        } else if method == "GET" && path_base == "/vr/captures" {
            let captures = crate::vr_captures::list_captures_json();
            self.send_api_json_line(conn_idx, "200 OK", &captures);
        } else if method == "POST" && path_base == "/vr/captures/screenshot" {
            // The answer comes when the disk has the picture.
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            if let Err(err) =
                crate::vr_captures::capture_desktop_screenshot("cranvr-screenshot", then)
            {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/cutout" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            const CENTER_CUTOUT: [[f32; 2]; 4] =
                [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]];
            if let Err(err) = crate::vr_captures::capture_desktop_cutout(&CENTER_CUTOUT, then) {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/recording" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Saved");
            if let Err(err) = crate::vr_captures::capture_sample_mp4_recording(then) {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/quest_sync" {
            let kind_param = query_param_cow(path, "kind");
            let is_video = kind_param
                .as_deref()
                .is_some_and(|k| k.eq_ignore_ascii_case("video") || k.eq_ignore_ascii_case("mp4"));
            let trimmed_body = body_part.trim();
            let use_default_payload = trimmed_body.is_empty() || trimmed_body == "{}";
            let (kind, hint_name, payload) = if is_video {
                (
                    cranvr_proto::message::CaptureKind::Video,
                    "quest_clip.mp4",
                    if use_default_payload {
                        // Minimal valid ISO BMFF ftyp header payload for Quest video sync transfer.
                        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\x08free"
                            .to_vec()
                    } else {
                        body_part.as_bytes().to_vec()
                    },
                )
            } else {
                let png = if use_default_payload {
                    crate::fb::snapshot_shadow_bytes()
                        .and_then(|(w, h, stride, fmt, pixels)| {
                            crate::vr_captures::encode_desktop_screenshot_png(
                                w, h, stride, fmt, &pixels,
                            )
                            .ok()
                        })
                        .unwrap_or_else(|| b"\x89PNG\r\n\x1a\nQUESTSYNC".to_vec())
                } else {
                    body_part.as_bytes().to_vec()
                };
                (
                    cranvr_proto::message::CaptureKind::Screenshot,
                    "quest_shot.png",
                    png,
                )
            };
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            let client = HttpClient {
                conn_idx,
                token: self.api_conns[conn_idx].generation,
            };
            let then = crate::vr_captures::Then::Answer(client, "Synced");
            if let Err(err) =
                crate::vr_captures::receive_quest_sync_capture(kind, hint_name, payload, then)
            {
                self.send_api_serde_err(conn_idx, "500 Internal Server Error", true, &err, true);
            }
        } else if method == "POST" && path_base == "/vr/captures/discard" {
            let name = query_param(path, "name")
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_default();
            match crate::vr_captures::discard_unsaved_capture(&name) {
                Ok(freed_bytes) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(
                        body,
                        "{{\"discarded\":true,\"freed_bytes\":{freed_bytes},\"ok\":true}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => {
                    let status = if err == "capture not found" {
                        "404 Not Found"
                    } else if err == "invalid capture filename" {
                        "400 Bad Request"
                    } else {
                        "409 Conflict"
                    };
                    self.send_api_serde_err(conn_idx, status, true, err, true);
                }
            }
        } else if method == "POST" && path_base == "/vr/captures/sync" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::SaveCaptures { conn_idx });
        } else if method == "GET"
            && let Some(cap_name) = path_base.strip_prefix("/vr/captures/")
        {
            let decoded = url_decode(cap_name);
            if let Some((content_type, bytes)) = crate::vr_captures::read_capture(&decoded) {
                self.send_api_http_bytes(conn_idx, "200 OK", content_type, &bytes);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "404 Not Found",
                    "application/json",
                    "{\"error\":\"capture not found\"}\n",
                );
            }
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
