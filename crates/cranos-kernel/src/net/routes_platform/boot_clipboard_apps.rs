use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::NetStack;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow, write_json_escaped};
use cranos_runtime::kernel_net_process_hotpath::write_vr_game_entry_json_into;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_net_clipboard_approve_json_into, write_net_clipboard_gen_json_into,
    write_net_clipboard_policy_json_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::parse_net_clipboard_req;

impl NetStack {
    pub(super) fn try_dispatch_boot_clipboard_apps(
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
            ("POST", "/boot/clear_b") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::BootSlots {
                        conn_idx,
                        op: crate::boot_slots::HttpOp::ClearB,
                    });
            }
            ("GET", "/boot/warm-handoff/status") => {
                let body = crate::warm_handoff::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/boot/warm-handoff/quiesce") => {
                let body = crate::warm_handoff_quiesce::readiness_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/boot/warm-handoff/quiesce/selftest") => {
                match crate::warm_handoff_quiesce::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(body) => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            &body,
                        );
                    }
                }
            }
            ("POST", "/boot/warm-reboot") => {
                self.handle_warm_reboot(conn_idx, path, body_part);
            }
            ("GET", "/clipboard") => {
                let body = crate::clipboard::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/clipboard") => {
                self.handle_clipboard_post(conn_idx, body_part);
            }
            ("GET", "/displays") => {
                let outputs = crate::gpu_bridge::display_outputs_snapshot().map(|inv| inv.json());
                let (gw, gh) = crate::fb::screen_dims();
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                let _ = writeln!(
                    body,
                    "{{\"gop\":[{gw},{gh}],\"outputs\":{}}}",
                    outputs.as_deref().unwrap_or("null")
                );
                self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
            }
            ("POST", "/displays/mode") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::DisplaySetMode {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            ("GET", "/apps/search") => {
                let query = query_param(path, "q").unwrap_or_default();
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppSearch { conn_idx, query });
            }
            ("GET", "/apps/install/status") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstallStatus { conn_idx });
            }
            ("POST", "/apps/install/rescan") => {
                crate::app_installer::rescan_builder();
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstallStatus { conn_idx });
            }
            ("POST", "/apps/install/cancel") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstallCancel {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            ("POST", "/apps/install") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::AppInstall {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            ("GET", "/apps/catalog/policy") => {
                let body = crate::app_catalog_policy::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/apps/catalog/selftest") => {
                match crate::app_catalog_policy::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/apps/url-router/policy") => {
                let body = crate::url_scheme_router::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/apps/url-router/selftest") => {
                match crate::url_scheme_router::selftest_json() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            ("GET", "/apps/packages/catalog") => {
                let (status, body) = crate::app_installer::revisions::catalog_json();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/publish") => {
                let (status, body) = crate::app_installer::revisions::publish_json(body_part);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/rollback") => {
                let app_id = query_param(path, "app_id")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                    .unwrap_or_default();
                let (status, body) = crate::app_installer::revisions::rollback_json(&app_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/mode") => {
                let app_id = query_param(path, "app_id")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                    .unwrap_or_default();
                let mode = query_param(path, "mode")
                    .or_else(|| crate::tools::extract_json_str(body_part, "mode"))
                    .unwrap_or_default();
                let group = query_param(path, "group")
                    .or_else(|| crate::tools::extract_json_str(body_part, "group"));
                let (status, body) = crate::app_installer::revisions::switch_mode_json(
                    &app_id,
                    &mode,
                    group.as_deref(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/remove") => {
                let app_id = query_param(path, "app_id")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                    .unwrap_or_default();
                let (status, body) = crate::app_installer::revisions::remove_app_json(&app_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/apps/packages/home/write") => {
                let app_id = query_param(path, "app")
                    .or_else(|| crate::tools::extract_json_str(body_part, "app"))
                    .unwrap_or_default();
                let rel_path = query_param(path, "path")
                    .or_else(|| crate::tools::extract_json_str(body_part, "path"))
                    .unwrap_or_default();
                let content = crate::tools::extract_json_str(body_part, "content")
                    .unwrap_or_else(|| String::from(body_part));
                let (status, body) = crate::app_installer::revisions::home_write_json(
                    &app_id,
                    &rel_path,
                    content.as_bytes(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/apps/packages/home/read") => {
                let app_id = query_param(path, "app").unwrap_or_default();
                let rel_path = query_param(path, "path").unwrap_or_default();
                match crate::app_installer::revisions::home_read_bytes(&app_id, &rel_path) {
                    Ok(bytes) => {
                        self.send_api_http_bytes(
                            conn_idx,
                            "200 OK",
                            "application/octet-stream",
                            &bytes,
                        );
                    }
                    Err((status, body)) => {
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                }
            }
            ("GET", "/apps/packages/home/list") => {
                let app_id = query_param(path, "app").unwrap_or_default();
                let (status, body) = crate::app_installer::revisions::home_list_json(&app_id);
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("GET", "/vr/games") => {
                let rescan = query_param_cow(path, "rescan").as_deref() == Some("1");
                if rescan {
                    crate::vr_games::show(crate::vr_games::find());
                }
                let games = crate::vr_games::list();
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                body.reserve(64 + games.len() * 192);
                body.push_str("{\"games\":[");
                for (i, g) in games.iter().enumerate() {
                    write_vr_game_entry_json_into(
                        &mut body,
                        i,
                        &g.app_id,
                        &g.exe_rel,
                        &g.install_dir,
                        &g.library_root,
                        &g.name,
                    );
                }
                body.push_str("],\"ok\":true}");
                self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
            }
            ("POST", "/vr/games/launch") => {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::VrLaunchGame {
                        conn_idx,
                        payload: String::from(body_part),
                    });
            }
            _ => return false,
        }
        true
    }

    fn handle_warm_reboot(&mut self, conn_idx: usize, path: &str, body_part: &str) {
        let target_str = query_param(path, "target")
            .or_else(|| crate::tools::extract_json_str(body_part, "target"));
        let path_param =
            query_param(path, "path").or_else(|| crate::tools::extract_json_str(body_part, "path"));
        let sha_str = query_param(path, "sha256")
            .or_else(|| crate::tools::extract_json_str(body_part, "sha256"));
        let dry_run = query_param(path, "dry_run")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            || crate::tools::extract_json_bool(body_part, "dry_run") == Some(true);
        let consume_try = query_param(path, "consume_try")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .or_else(|| crate::tools::extract_json_bool(body_part, "consume_try"))
            .unwrap_or(true);

        let expected_sha256 = match sha_str {
            Some(ref s) if !s.trim().is_empty() => {
                match cranos_runtime::warm_handoff::parse_sha256_hex(s) {
                    Some(d) => Some(d),
                    None => {
                        self.send_api_http_response(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            "{\"ok\":false,\"error\":\"sha256 must be 64 hex characters\"}\n",
                        );
                        return;
                    }
                }
            }
            _ => None,
        };

        let target = match target_str.as_deref() {
            None | Some("") => match path_param {
                Some(p) if !p.trim().is_empty() => crate::boot_slots::WarmTarget::Path { path: p },
                _ => crate::boot_slots::WarmTarget::Auto,
            },
            Some("auto") => crate::boot_slots::WarmTarget::Auto,
            Some("slot_b") | Some("b") | Some("B") => crate::boot_slots::WarmTarget::SlotB,
            Some("stable") | Some("Stable") => crate::boot_slots::WarmTarget::Stable,
            Some("path") => match path_param {
                Some(p) if !p.trim().is_empty() => crate::boot_slots::WarmTarget::Path { path: p },
                _ => {
                    self.send_api_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        "{\"ok\":false,\"error\":\"target=path requires path parameter\"}\n",
                    );
                    return;
                }
            },
            Some(other) => {
                let mut body = core::mem::take(&mut self.api_body_scratch);
                body.clear();
                body.reserve(other.len() + 96);
                body.push_str("{\"ok\":false,\"error\":\"unknown warm-reboot target '");
                let _ = write_json_escaped(&mut body, other);
                body.push_str("' (want auto|slot_b|stable|path)\"}\n");
                self.finish_api_scratch(conn_idx, "400 Bad Request", "application/json", body);
                return;
            }
        };

        self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
        self.pending_http_actions
            .push(PendingHttpAction::WarmReboot {
                conn_idx,
                req: crate::warm_handoff::WarmRebootRequest {
                    target,
                    expected_sha256,
                    dry_run,
                    consume_try,
                },
            });
    }

    fn handle_clipboard_post(&mut self, conn_idx: usize, body_part: &str) {
        let mut body = core::mem::take(&mut self.api_body_scratch);
        let mut json_scratch = self.take_api_json_scratch();
        let body_res: Result<(), String> = (|| {
            let req = parse_net_clipboard_req(body_part, &mut json_scratch)
                .map_err(|_| String::from("invalid JSON"))?;
            if let Some(text) = req.text.map(|s| s.resolve(&json_scratch)) {
                let g = crate::clipboard::set_host_text("API", text).map_err(String::from)?;
                write_net_clipboard_gen_json_into(g, &mut body);
                return Ok(());
            }
            match req.action.map(|s| s.resolve(&json_scratch)) {
                Some("approve") => {
                    let binding = crate::live_window::active_binding()
                        .ok_or_else(|| String::from("no active container"))?;
                    let shown = req.generation;
                    let (g, label) = crate::clipboard::approve_container(binding, shown)
                        .map_err(String::from)?;
                    write_net_clipboard_approve_json_into(g, &label, &mut body);
                    Ok(())
                }
                Some("policy") => {
                    let mode = req
                        .mode
                        .map(|s| s.resolve(&json_scratch))
                        .and_then(cranos_runtime::clipboard::ClipboardPolicy::parse)
                        .ok_or_else(|| String::from("expected mode: manual or auto"))?;
                    let binding = crate::live_window::active_binding()
                        .ok_or_else(|| String::from("no active container"))?;
                    let label = crate::clipboard::set_container_policy(binding, mode)
                        .ok_or_else(|| String::from("container not registered"))?;
                    write_net_clipboard_policy_json_into(mode.as_str(), &label, &mut body);
                    Ok(())
                }
                Some("clear") => {
                    crate::clipboard::clear_history();
                    body.clear();
                    body.push_str("{\"ok\":true,\"cleared\":true}\n");
                    Ok(())
                }
                _ => Err(String::from(
                    "expected text or action (approve|policy|clear)",
                )),
            }
        })();
        self.return_api_json_scratch(json_scratch);
        match body_res {
            Ok(()) => self.finish_api_scratch(conn_idx, "200 OK", "application/json", body),
            Err(e) => {
                if body.capacity() <= 65_536 {
                    self.api_body_scratch = body;
                }
                self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e);
            }
        }
    }
}
