use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::write_json_err_into;
use cranos_runtime::kernel_lib_spine_hotpath::{
    parse_app_install_cancel_json, parse_display_set_mode_json,
    write_app_install_cancel_ok_json_into, write_display_set_mode_ok_json_into,
};

use crate::desktop_host::send_json_err;
use crate::{app_installer, disk_look, gpu_bridge, intents, net, system_config};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn handle_http_system_config(&mut self, conn_idx: usize, payload: String) {
        match system_config::apply_json_patch(&payload) {
            Ok(()) => {
                self.shared.borrow_mut().notify();
                self.net_tasks.refresh_config_status(conn_idx);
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

    pub(super) fn handle_http_containers_config(&mut self, conn_idx: usize, payload: String) {
        match system_config::apply_container_json(&payload) {
            Ok(()) => {
                disk_look::start();
                self.shared.borrow_mut().notify();
                self.net_tasks.refresh_config_status(conn_idx);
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

    pub(super) fn handle_http_intents_default(&mut self, conn_idx: usize, payload: String) {
        match intents::apply_default_json(&payload) {
            Ok(mut body) => {
                {
                    let mut s = self.shared.borrow_mut();
                    if !s.files.selected_path.is_empty() {
                        let res = intents::resolve_for_path(&s.files.selected_path, None);
                        s.files.intent_resolution = Some(res);
                    }
                    s.notify();
                }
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

    pub(super) fn handle_http_files_open(&mut self, conn_idx: usize, payload: String) {
        match intents::dispatch_open_json(&payload, &self.shared) {
            Ok(mut body) => {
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

    pub(super) fn handle_http_app_install_cancel(&mut self, conn_idx: usize, payload: String) {
        let status = match parse_app_install_cancel_json(&payload) {
            Ok(job_id) => match app_installer::cancel_install(job_id) {
                Ok(msg) => {
                    write_app_install_cancel_ok_json_into(
                        &mut self.http_resp_scratch,
                        job_id,
                        &msg,
                    );
                    "200 OK"
                }
                Err(e) => {
                    write_json_err_into(&mut self.http_resp_scratch, &e);
                    "409 Conflict"
                }
            },
            Err(e) => {
                write_json_err_into(&mut self.http_resp_scratch, e.message());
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

    pub(super) fn handle_http_display_set_mode(&mut self, conn_idx: usize, payload: String) {
        let status = match parse_display_set_mode_json(&payload) {
            Ok(req) => {
                let name = req.name.as_str();
                let pref = cranos_runtime::system_config::DisplayOutputPref {
                    name: String::from(name),
                    enabled: req.enabled,
                    width: req.width,
                    height: req.height,
                    millihz: req.millihz,
                    layout: req.layout,
                };
                let _ =
                    system_config::apply_change(system_config::ConfigChange::SetDisplayMode(pref));
                match gpu_bridge::request_display_mode(
                    name,
                    req.enabled,
                    req.width,
                    req.height,
                    req.millihz,
                    req.layout,
                ) {
                    Ok(()) => {
                        write_display_set_mode_ok_json_into(
                            &mut self.http_resp_scratch,
                            name,
                            req.width,
                            req.height,
                            req.millihz,
                            req.layout,
                        );
                        "200 OK"
                    }
                    Err(e) => {
                        write_json_err_into(&mut self.http_resp_scratch, &e);
                        "400 Bad Request"
                    }
                }
            }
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
}
