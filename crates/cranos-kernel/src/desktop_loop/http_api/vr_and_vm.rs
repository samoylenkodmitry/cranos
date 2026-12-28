use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::{write_json_err_into, write_json_ok_message_into};
use cranos_runtime::kernel_lib_spine_hotpath::{
    parse_vm_snapshot_capture_json, parse_vm_snapshot_restore_json, parse_vm_uefi_boot_json,
    parse_vr_launch_game_json, write_json_debug_error_into,
};

use crate::desktop_host::{send_json_err, send_json_ok_message};
use crate::{net, svm, svm_uefi, vr_games, vr_host};

use super::super::DesktopLoop;

pub(super) fn handle_http_vr_menu(conn_idx: usize) {
    let mut body = vr_host::menu_json();
    body.push('\n');
    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
}

impl DesktopLoop {
    pub(super) fn handle_http_vr_pair_approve(&mut self, conn_idx: usize, code: Option<u32>) {
        match vr_host::approve_pending_pairing(code) {
            Ok(msg) => send_json_ok_message(&mut self.http_resp_scratch, conn_idx, &msg),
            Err(err) => {
                send_json_err(
                    &mut self.http_resp_scratch,
                    conn_idx,
                    "400 Bad Request",
                    &err,
                );
            }
        }
    }

    pub(super) fn handle_http_vr_pair_deny(&mut self, conn_idx: usize) {
        match vr_host::deny_pending_pairing() {
            Ok(msg) => send_json_ok_message(&mut self.http_resp_scratch, conn_idx, &msg),
            Err(err) => {
                send_json_err(
                    &mut self.http_resp_scratch,
                    conn_idx,
                    "400 Bad Request",
                    &err,
                );
            }
        }
    }

    pub(super) fn handle_http_vr_set_stream(&mut self, conn_idx: usize, payload: String) {
        match vr_host::update_stream_config(&payload) {
            Ok([saved, not_saved]) => net::finish_http_change(conn_idx, &saved, not_saved),
            Err(err) => {
                send_json_err(
                    &mut self.http_resp_scratch,
                    conn_idx,
                    "400 Bad Request",
                    &err,
                );
            }
        }
    }

    pub(super) fn handle_http_vr_menu_request(&mut self, conn_idx: usize, payload: String) {
        match vr_host::apply_menu_request_json(&payload) {
            Ok(mut body) => {
                let menu = Rc::new(vr_host::local_menu_snapshot());
                let mut s = self.shared.borrow_mut();
                s.vr_menu = menu;
                s.notify();
                drop(s);
                body.push('\n');
                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
            }
            Err(err) => {
                send_json_err(
                    &mut self.http_resp_scratch,
                    conn_idx,
                    "400 Bad Request",
                    &err,
                );
            }
        }
    }

    pub(super) fn handle_http_vr_launch_game(&mut self, conn_idx: usize, payload: String) {
        let status = match parse_vr_launch_game_json(&payload) {
            Ok(req) => match vr_games::launch_vr_game(req.app_id.as_str(), req.eye_per_pass) {
                Ok(msg) => {
                    write_json_ok_message_into(&mut self.http_resp_scratch, &msg);
                    "200 OK"
                }
                Err(e) => {
                    write_json_err_into(&mut self.http_resp_scratch, &e);
                    "400 Bad Request"
                }
            },
            Err(e) => {
                write_json_err_into(&mut self.http_resp_scratch, e);
                "400 Bad Request"
            }
        };
        self.shared.borrow_mut().notify();
        net::finish_http_response(
            conn_idx,
            status,
            "application/json",
            self.http_resp_scratch.as_bytes(),
        );
    }

    pub(super) fn handle_http_vm_snapshot_capture(&mut self, conn_idx: usize, payload: String) {
        self.net_tasks.spawn_http(conn_idx, async move {
            let asked = parse_vm_snapshot_capture_json(&payload);
            svm::capture_linux_snapshot_http(
                asked.name.as_str(),
                asked.kernel.as_ref().map(|v| v.as_str()),
                asked.initrd.as_ref().map(|v| v.as_str()),
                asked.blk_ro.as_ref().map(|v| v.as_str()),
                asked.mem_mib,
                asked.timeout_ms,
            )
            .await
        });
    }

    pub(super) fn handle_http_vm_snapshot_restore(&mut self, conn_idx: usize, payload: String) {
        self.net_tasks.spawn_http(conn_idx, async move {
            let asked = parse_vm_snapshot_restore_json(&payload);
            svm::restore_linux_snapshot_http(
                asked.name.as_str(),
                asked.open_url.as_str(),
                asked.open_file.as_str(),
                asked.blk_ro.as_ref().map(|v| v.as_str()),
                asked.disk_roundtrip,
                asked.timeout_ms,
            )
            .await
        });
    }

    pub(super) fn handle_http_vm_uefi_boot(&mut self, conn_idx: usize, payload: String) {
        let parsed = parse_vm_uefi_boot_json(&payload);
        let role = if parsed.container {
            svm_uefi::Role::Container
        } else {
            svm_uefi::Role::Desktop
        };
        let network = parsed
            .network
            .as_ref()
            .map_or(Some(svm_uefi::GuestNetwork::Full), |s| {
                svm_uefi::GuestNetwork::parse(s.as_str())
            });
        let Some(network) = network else {
            net::finish_http_response(
                conn_idx,
                "400 Bad Request",
                "application/json",
                b"{\"ok\":false,\"error\":\"network is full, agent or none\"}\n",
            );
            return;
        };
        let cfg = svm_uefi::UefiVmLaunchConfig {
            firmware_path: parsed.firmware.map(|v| v.into_string()),
            disk_spec: parsed.disk.map(|v| v.into_string()),
            mem_mib: parsed.mem_mib,
            max_ms: parsed.max_ms,
            open_window: parsed.open_window,
            title: parsed.title.map(|v| v.into_string()),
            agent_mode: parsed.agent_mode || parsed.container,
            role,
            network,
            processors: parsed.processors,
            backing_override: None,
            container_label: None,
        };
        // The guest runs beside the desktop, and `/vm/uefi/status` tells how it goes.
        match svm_uefi::spawn_background(cfg) {
            Ok(json) => {
                net::finish_http_response(conn_idx, "200 OK", "application/json", json.as_bytes())
            }
            Err(err) => {
                write_json_debug_error_into(&mut self.http_resp_scratch, &err);
                net::finish_http_response(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    self.http_resp_scratch.as_bytes(),
                );
            }
        }
    }
}
