use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use cranos_net::http::HttpRequestContext;
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::{
    parse_net_opt_bool_field, parse_net_opt_str_field, parse_net_snapshot_app_req,
    parse_net_uefi_launch_app_req,
};

impl NetStack {
    pub(super) fn try_dispatch_vm_snapshots(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let method = ctx.method;
        let path = ctx.path;
        let path_base = ctx.path_base;
        let body_part = ctx.body_part;

        if method == "POST" && path_base == "/vm/warm_base" {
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
            if path.contains('?') && body_part.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"pass snapshot name in JSON body, not query string\"}\n",
                );
                return true;
            }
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
        } else {
            return false;
        }
        true
    }
}
