//! Warm-handoff, sleep/power, audio, Wi-Fi, USB, ADB, and virtualization/VM endpoints.

use super::api_server::{PendingHttpAction, RemoteEnd};
use super::listener::ApiConnState;
use super::stack::NetStack;
use alloc::borrow::Cow;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{
    HttpRequestContext, dev_http_status, query_param, query_param_cow, write_json_escaped,
};
use cranos_net::wire::parse_ipv4;
use cranos_runtime::kernel_net_process_hotpath::write_vr_game_entry_json_into;
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_net_clipboard_approve_json_into, write_net_clipboard_gen_json_into,
    write_net_clipboard_policy_json_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::parse_net_clipboard_req;

impl NetStack {
    pub(super) fn try_dispatch_platform(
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

        if method == "POST" && path_base == "/boot/clear_b" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::ClearB,
                });
        } else if method == "GET" && path_base == "/boot/warm-handoff/status" {
            let body = crate::warm_handoff::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/warm-handoff/quiesce" {
            let body = crate::warm_handoff_quiesce::readiness_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/boot/warm-handoff/quiesce/selftest" {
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
        } else if method == "POST" && path_base == "/boot/warm-reboot" {
            let target_str = query_param(path, "target")
                .or_else(|| crate::tools::extract_json_str(body_part, "target"));
            let path_param = query_param(path, "path")
                .or_else(|| crate::tools::extract_json_str(body_part, "path"));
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
                            return true;
                        }
                    }
                }
                _ => None,
            };

            let target = match target_str.as_deref() {
                None | Some("") => match path_param {
                    Some(p) if !p.trim().is_empty() => {
                        crate::boot_slots::WarmTarget::Path { path: p }
                    }
                    _ => crate::boot_slots::WarmTarget::Auto,
                },
                Some("auto") => crate::boot_slots::WarmTarget::Auto,
                Some("slot_b") | Some("b") | Some("B") => crate::boot_slots::WarmTarget::SlotB,
                Some("stable") | Some("Stable") => crate::boot_slots::WarmTarget::Stable,
                Some("path") => match path_param {
                    Some(p) if !p.trim().is_empty() => {
                        crate::boot_slots::WarmTarget::Path { path: p }
                    }
                    _ => {
                        self.send_api_http_response(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            "{\"ok\":false,\"error\":\"target=path requires path parameter\"}\n",
                        );
                        return true;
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
                    return true;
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
        } else if method == "GET" && path_base == "/clipboard" {
            let body = crate::clipboard::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/clipboard" {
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
        } else if method == "GET" && path_base == "/displays" {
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
        } else if method == "POST" && path_base == "/displays/mode" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::DisplaySetMode {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/apps/search" {
            let query = query_param(path, "q").unwrap_or_default();
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppSearch { conn_idx, query });
        } else if method == "GET" && path_base == "/apps/install/status" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstallStatus { conn_idx });
        } else if method == "POST" && path_base == "/apps/install/rescan" {
            crate::app_installer::rescan_builder();
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstallStatus { conn_idx });
        } else if method == "POST" && path_base == "/apps/install/cancel" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstallCancel {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "POST" && path_base == "/apps/install" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::AppInstall {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/apps/catalog/policy" {
            let body = crate::app_catalog_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/apps/catalog/selftest" {
            match crate::app_catalog_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/apps/url-router/policy" {
            let body = crate::url_scheme_router::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/apps/url-router/selftest" {
            match crate::url_scheme_router::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/apps/packages/catalog" {
            let (status, body) = crate::app_installer::revisions::catalog_json();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/publish" {
            let (status, body) = crate::app_installer::revisions::publish_json(body_part);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/rollback" {
            let app_id = query_param(path, "app_id")
                .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                .unwrap_or_default();
            let (status, body) = crate::app_installer::revisions::rollback_json(&app_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/mode" {
            let app_id = query_param(path, "app_id")
                .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                .unwrap_or_default();
            let mode = query_param(path, "mode")
                .or_else(|| crate::tools::extract_json_str(body_part, "mode"))
                .unwrap_or_default();
            let group = query_param(path, "group")
                .or_else(|| crate::tools::extract_json_str(body_part, "group"));
            let (status, body) =
                crate::app_installer::revisions::switch_mode_json(&app_id, &mode, group.as_deref());
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/remove" {
            let app_id = query_param(path, "app_id")
                .or_else(|| crate::tools::extract_json_str(body_part, "app_id"))
                .unwrap_or_default();
            let (status, body) = crate::app_installer::revisions::remove_app_json(&app_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/apps/packages/home/write" {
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
        } else if method == "GET" && path_base == "/apps/packages/home/read" {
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
        } else if method == "GET" && path_base == "/apps/packages/home/list" {
            let app_id = query_param(path, "app").unwrap_or_default();
            let (status, body) = crate::app_installer::revisions::home_list_json(&app_id);
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vr/games" {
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
        } else if method == "POST" && path_base == "/vr/games/launch" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::VrLaunchGame {
                    conn_idx,
                    payload: String::from(body_part),
                });
        } else if method == "GET" && path_base == "/vm/window" {
            let body = crate::live_window::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vm/status" {
            let mut body = crate::svm::status_json();
            crate::smp::append_core_idle_field_to_vm_status_json(&mut body);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vm/virt/status" {
            let body = crate::vtx::virt_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/vmm/profiles" {
            let body = crate::vmm_profiles::profiles_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vmm/profiles/selftest" {
            let body = crate::vmm_profiles::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/smp/tls_check" {
            let body = crate::smp_selftest::tls_check_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/smp/selftest" {
            let body = crate::smp_selftest::run_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/worker/stats" {
            let body = crate::worker::stats_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/worker/status" {
            let id = query_param(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::worker::status_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/worker/start" {
            match crate::worker::start_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/worker/cancel" {
            let id = crate::tools::extract_json_u64(body_part, "id").unwrap_or(0);
            let body = crate::worker::cancel_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/services/ipc/status" {
            let body = crate::services::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ipc/revoke" {
            match crate::services::revoke_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/services/ipc/mic_pcm" {
            match crate::services::push_mic_pcm_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/services/ipc/camera_frame" {
            match crate::services::enqueue_camera_frame_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/services/ipc/tls_fixture" {
            match crate::services::tls_fixture_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/ring3_ui/status" {
            let body = crate::ring3_ui_host::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/ring3_ui/exec_elf" {
            let (ok, body) = crate::ring3_ui_host::exec_ring3_ui_elf_json(body_part);
            let status = if ok {
                "200 OK"
            } else {
                "422 Unprocessable Entity"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/toolchain/differential/status" {
            let body = crate::compiler_differential::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/toolchain/differential/selftest" {
            let body = crate::compiler_differential::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/vault/policy" {
            let body = crate::secret_vault_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/vault/selftest" {
            let body = crate::secret_vault_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/capabilities/status" {
            let body = crate::capability_broker::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/capabilities/selftest" {
            let body = crate::capability_broker::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/attestation/status" {
            let body = crate::measured_boot_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/attestation/selftest" {
            match crate::measured_boot_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/security/loader/policy" {
            let body = crate::elf_loader_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/loader/selftest" {
            let body = crate::elf_loader_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/packages/tx/policy" {
            let body = crate::package_update_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/packages/tx/selftest" {
            let body = crate::package_update_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/security/remote/policy" {
            let body = crate::remote_access_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/security/remote/selftest" {
            let body = crate::remote_access_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/system/app-watchdog/policy" {
            let body = crate::app_watchdog_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/system/app-watchdog/selftest" {
            let body = crate::app_watchdog_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/toolchain/proc-macro/policy" {
            let body = crate::proc_macro_sandbox::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/toolchain/proc-macro/selftest" {
            let body = crate::proc_macro_sandbox::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers" {
            let body = crate::driver_host::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/receipts" {
            let body = crate::driver_host::receipts_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/camera/status" {
            let body = crate::driver_host::camera_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/camera/replay" {
            match crate::driver_host::camera_replay_attach_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/camera/replay/disconnect" {
            match crate::driver_host::camera_replay_disconnect_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/camera/replay/reconnect" {
            match crate::driver_host::camera_replay_reconnect_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/camera/replay/detach" {
            let body = crate::driver_host::camera_replay_detach_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/net/status" {
            let body = crate::net_driver_sdk::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/net/selftest" {
            match crate::net_driver_sdk::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/drivers/gpu/status" {
            let body = crate::gpu_driver_sdk::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST"
            && (path_base == "/drivers/gpu/probe" || path_base == "/drivers/gpu/reset")
        {
            let result = if path_base == "/drivers/gpu/probe" {
                crate::gpu_driver_sdk::probe_json()
            } else {
                crate::gpu_driver_sdk::reset_json()
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/drivers/serial/status" {
            let body = crate::usb_serial::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/serial/selftest" {
            let body = crate::usb_serial::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/storage/status" {
            let body = crate::storage_driver_sdk::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/storage/selftest" {
            let body = crate::storage_driver_sdk::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/policy/status" {
            let body = crate::boot_driver_guard::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/policy/evaluate" {
            match crate::boot_driver_guard::evaluate_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/policy/selftest" {
            let body = crate::boot_driver_guard::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/drivers/status" {
            let id = query_param_cow(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::driver_host::job_status_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/trial" {
            match crate::driver_host::trial_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/cancel" {
            let id = crate::tools::extract_json_u64(body_part, "id").unwrap_or(0);
            let body = crate::driver_host::cancel_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/install" {
            match crate::driver_host::install_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/rollback" {
            match crate::driver_host::rollback_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/uninstall" {
            match crate::driver_host::uninstall_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/fault" {
            match crate::driver_host::fault_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/service/start" {
            match crate::driver_service::start_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/service/stop" {
            match crate::driver_service::stop_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/drivers/service/call" {
            match crate::driver_service::call_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/drivers/service/reply" {
            let name = query_param_cow(path, "name").unwrap_or_default();
            let id = query_param_cow(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::driver_service::reply_json(&name, id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/drivers/service/cancel_call" {
            match crate::driver_service::cancel_call_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/dev/acceptance/status" {
            let body = crate::dev_acceptance::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/dev/acceptance/run" {
            match crate::dev_acceptance::run_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/dev/status" {
            let body = crate::dev_loop::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/dev/receipts" {
            let body = crate::dev_loop::receipts_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/dev/test" {
            let id = query_param_cow(path, "id")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let body = crate::dev_loop::test_status_json(id);
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/dev/policy" {
            match crate::dev_loop::set_policy_user_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err((code, err)) => {
                    self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                }
            }
        } else if method == "POST" && path_base == "/dev/cancel" {
            match crate::dev_loop::cancel_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err((code, err)) => {
                    self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                }
            }
        } else if method == "POST" && (path_base == "/dev/op" || path_base == "/dev/llm_op") {
            let caller = if path_base == "/dev/llm_op" {
                cranos_runtime::dev_loop::DevCaller::Llm
            } else {
                cranos_runtime::dev_loop::DevCaller::User
            };
            if crate::dev_loop::is_async_kernel_op(body_part) {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::DevKernelOp {
                        conn_idx,
                        caller,
                        body: String::from(body_part),
                    });
            } else {
                match crate::dev_loop::exec_op_json(caller, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err((code, err)) => {
                        self.send_api_json_ok_err(conn_idx, dev_http_status(code), &err)
                    }
                }
            }
        } else if method == "POST" && path_base == "/vm/probe" {
            if !crate::svm::is_supported() && crate::vtx::is_supported() {
                let (status, body) = crate::vtx::run_vtx_probe();
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            } else {
                match crate::svm::run_vmrun_probe() {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err_squote(conn_idx, "501 Not Implemented", &err)
                    }
                }
            }
        } else if method == "POST" && path_base == "/vm/vtx_probe" {
            let (status, body) = crate::vtx::run_vtx_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ondemand_guest" {
            let (status, body) = crate::vtx::run_vtx_ondemand_guest_cycle();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_snapshot_probe" {
            let (status, body) = crate::vtx::run_vtx_snapshot_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_device_probe" {
            let (status, body) = crate::vtx::run_vtx_device_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_virtio_probe" {
            let (status, body) = crate::vtx::run_vtx_virtio_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_smp_probe" {
            let (status, body) = crate::vtx::run_vtx_smp_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_zygote_probe" {
            let (status, body) = crate::vtx::run_vtx_zygote_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_net_fb_probe" {
            let (status, body) = crate::vtx::run_vtx_net_fb_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_container_probe" {
            let (status, body) = crate::vtx::run_vtx_container_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_pool_probe" {
            let (status, body) = crate::vtx::run_vtx_pool_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_mp_snd_probe" {
            let (status, body) = crate::vtx::run_vtx_mp_snd_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_gpu_snap_probe" {
            let (status, body) = crate::vtx::run_vtx_gpu_snap_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_smp_huge_probe" {
            let (status, body) = crate::vtx::run_vtx_smp_huge_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_pci_smp_linux_probe" {
            let (status, body) = crate::vtx::run_vtx_pci_smp_linux_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_uefi_ovmf_probe" {
            let (status, body) = crate::vtx::run_vtx_uefi_ovmf_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ovmf_platform_probe" {
            let (status, body) = crate::vtx::run_vtx_ovmf_platform_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ovmf_zygote_probe" {
            let (status, body) = crate::vtx::run_vtx_ovmf_zygote_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_virtio_dual_os_probe" {
            let (status, body) = crate::vtx::run_vtx_virtio_dual_os_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_linux_zygote_probe" {
            let (status, body) = crate::vtx::run_vtx_linux_zygote_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_media_balloon_probe" {
            let (status, body) = crate::vtx::run_vtx_media_balloon_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_venus_v2_nested_probe" {
            let (status, body) = crate::vtx::run_vtx_venus_v2_nested_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_host_services_dualos_probe" {
            let (status, body) = crate::vtx::run_vtx_host_services_dualos_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_vtd_pci_lifecycle_probe" {
            let (status, body) = crate::vtx::run_vtx_vtd_pci_lifecycle_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ipc_build_budget_probe" {
            let (status, body) = crate::vtx::run_vtx_ipc_build_budget_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_bootstrap_driver_sandbox_probe" {
            let (status, body) = crate::vtx::run_vtx_bootstrap_driver_sandbox_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_gpu_shared_arbiter_capture_probe" {
            let (status, body) = crate::vtx::run_vtx_gpu_shared_arbiter_capture_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST"
            && path_base == "/vm/vtx_multiwindow_clipboard_intent_audio_probe"
        {
            let (status, body) = crate::vtx::run_vtx_multiwindow_clipboard_intent_audio_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_vr_zygote_dual_workload_probe" {
            let (status, body) = crate::vtx::run_vtx_vr_zygote_dual_workload_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_autonomous_loop_updates_tray_probe" {
            let (status, body) = crate::vtx::run_vtx_autonomous_loop_updates_tray_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_multidisplay_vfs_bootgate_probe" {
            let (status, body) = crate::vtx::run_vtx_multidisplay_vfs_bootgate_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_idle_power_warm_display_probe" {
            let (status, body) = crate::vtx::run_vtx_idle_power_warm_display_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_live_sleep_zerocopy_autoprep_probe" {
            let (status, body) = crate::vtx::run_vtx_live_sleep_zerocopy_autoprep_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_direct_blk_eject_glx_gpuidle_probe" {
            let (status, body) = crate::vtx::run_vtx_direct_blk_eject_glx_gpuidle_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_ap_handback_wait_hiber_probe" {
            let (status, body) = crate::vtx::run_vtx_ap_handback_wait_hiber_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_rcu_wait_cache_wake_probe" {
            let (status, body) = crate::vtx::run_vtx_rcu_wait_cache_wake_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_vkinit_cmdline_id_multiprotocol_probe" {
            let (status, body) = crate::vtx::run_vtx_vkinit_cmdline_id_multiprotocol_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_async_wl_warm_vk_idle_ap_probe" {
            let (status, body) = crate::vtx::run_vtx_async_wl_warm_vk_idle_ap_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_readahead_hint_driver_warmup_probe" {
            let (status, body) = crate::vtx::run_vtx_readahead_hint_driver_warmup_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_halted_sleep_start_pages_probe" {
            let (status, body) = crate::vtx::run_vtx_halted_sleep_start_pages_probe();
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/vtx_boot_linux" {
            let img_path = query_param(path, "path")
                .unwrap_or_else(|| String::from(crate::build_service::DEFAULT_LINUX_KERNEL));
            let initrd_path = query_param(path, "initrd");
            let mem_mib = query_param(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(128);
            let max_exits = query_param(path, "max_exits")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(50_000);
            let cmdline = crate::tools::extract_json_str(body_part.trim(), "cmdline");
            let (status, body) = crate::vtx::boot_linux_bzimage_vtx(
                &img_path,
                initrd_path.as_deref(),
                mem_mib,
                max_exits,
                cmdline.as_deref(),
            );
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/window_probe" {
            match crate::svm::run_window_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/vm/virtio_probe" {
            match crate::svm::run_virtio_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/vm/pci_probe" {
            match crate::svm::run_pci_passthrough_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/vm/venus_probe" {
            match crate::svm::run_venus_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "GET" && path_base == "/gpu/service/status" {
            let status = crate::gpu_bridge::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/gpu/service/bar1_race_selftest" {
            let body = crate::gpu_bridge::bar1_race_selftest_json();
            self.send_api_json_line(conn_idx, "200 OK", &body);
        } else if method == "GET" && path_base == "/services/ring3/status" {
            let body = crate::ring3_core_services::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/start" {
            let body = crate::ring3_core_services::start_persistent_services_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/stop" {
            let body = crate::ring3_core_services::stop_persistent_services_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/http/test" {
            let (code, body) = crate::ring3_core_services::http_test_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/xapian/query" {
            let (code, body) = crate::ring3_core_services::xapian_query_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                500 => "500 Internal Server Error",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/services/ring3/qwen/dispatch" {
            let (code, body) = crate::ring3_core_services::qwen_dispatch_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                422 => "422 Unprocessable Entity",
                500 => "500 Internal Server Error",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "GET" && path_base == "/vmm/ring3/status" {
            let body = crate::ring3_vmm::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/vmm/ring3/verify" {
            let (code, body) = crate::ring3_vmm::verify_json(body_part);
            let status = match code {
                200 => "200 OK",
                400 => "400 Bad Request",
                500 => "500 Internal Server Error",
                _ => "503 Service Unavailable",
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vmm/ring3/stop" {
            let body = crate::ring3_vmm::stop_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/service/stop" {
            let force = query_param_cow(path, "force")
                .is_some_and(|v| matches!(v.as_ref(), "1" | "true" | "yes"))
                || crate::tools::extract_json_bool(body_part, "force").unwrap_or(false);
            match crate::gpu_bridge::stop_idle_service(force) {
                Ok(stopping) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    let _ = writeln!(body, "{{\"ok\":true,\"stopping\":{stopping}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "409 Conflict", &err),
            }
        } else if method == "GET" && path_base == "/usb/net/status" {
            let status = crate::net::usb::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "GET" && path_base == "/usb/policy/status" {
            let body = crate::usb_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/usb/policy/selftest" {
            match crate::usb_device_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/adb/status" {
            let status = crate::adb::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/adb/connect" {
            let timeout_ms = query_param_cow(path, "timeout_ms")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(body_part, "timeout_ms"))
                .unwrap_or(15_000)
                .clamp(500, 60_000);
            match crate::adb::connect(timeout_ms) {
                Ok(banner) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(banner.len() + 28);
                    body.push_str("{\"ok\":true,\"banner\":\"");
                    let _ = write_json_escaped(&mut body, &banner);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
            }
        } else if method == "POST" && path_base == "/adb/shell" {
            let trimmed = body_part.trim();
            let cmd = query_param_cow(path, "cmd")
                .or_else(|| crate::tools::extract_json_str(trimmed, "cmd").map(Cow::Owned))
                .unwrap_or(Cow::Borrowed(trimmed));
            let timeout_ms = query_param_cow(path, "timeout_ms")
                .and_then(|s| s.parse::<u64>().ok())
                .or_else(|| crate::tools::extract_json_u64(trimmed, "timeout_ms"))
                .unwrap_or(15_000)
                .clamp(500, 120_000);
            if cmd.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing cmd\"}\n",
                );
            } else {
                match crate::adb::shell(cmd.trim(), timeout_ms) {
                    Ok(output) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(output.len() + 28);
                        body.push_str("{\"ok\":true,\"output\":\"");
                        let _ = write_json_escaped(&mut body, &output);
                        body.push_str("\"}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                }
            }
        } else if method == "POST" && path_base == "/adb/push" {
            let trimmed = body_part.trim();
            let src = query_param_cow(path, "src")
                .or_else(|| crate::tools::extract_json_str(trimmed, "src").map(Cow::Owned))
                .unwrap_or_default();
            let dst = query_param_cow(path, "dst")
                .or_else(|| crate::tools::extract_json_str(trimmed, "dst").map(Cow::Owned))
                .unwrap_or_default();
            if src.trim().is_empty() || dst.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing src or dst\"}\n",
                );
            } else {
                match crate::adb::push_host_file(src.trim(), dst.trim()) {
                    Ok(bytes) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(body, "{{\"ok\":true,\"bytes\":{bytes}}}");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
                }
            }
        } else if method == "POST" && path_base == "/adb/cmd" {
            let trimmed = body_part.trim();
            let args = query_param_cow(path, "args")
                .or_else(|| crate::tools::extract_json_str(trimmed, "args").map(Cow::Owned))
                .unwrap_or(Cow::Borrowed(trimmed));
            match crate::adb::exec_cli(&args) {
                Ok(output) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(output.len() + 28);
                    body.push_str("{\"ok\":true,\"output\":\"");
                    let _ = write_json_escaped(&mut body, &output);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "502 Bad Gateway", &err),
            }
        } else if method == "POST" && path_base == "/adb/key" {
            let trimmed = body_part.trim();
            let (priv_pem, pub_opt) = if trimmed.starts_with('{') {
                let k = crate::tools::extract_json_str(trimmed, "key").unwrap_or_default();
                let p = crate::tools::extract_json_str(trimmed, "pub");
                (k, p)
            } else {
                (String::from(trimmed), None)
            };
            match crate::adb::set_key_pem(
                priv_pem.as_bytes(),
                pub_opt.as_ref().map(|s| s.as_bytes()),
            ) {
                Ok(src) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(src.len() + 28);
                    body.push_str("{\"ok\":true,\"source\":\"");
                    let _ = write_json_escaped(&mut body, &src);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &err),
            }
        } else if method == "GET" && path_base == "/remote/status" {
            let body = crate::remote_window::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/remote/screenshot" {
            if let Some(bmp) = crate::remote_window::screenshot_bmp() {
                self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "404 Not Found",
                    "application/json",
                    "{\"ok\":false,\"error\":\"no remote window frame captured\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/remote/connect" {
            let host = query_param(path, "host").unwrap_or_default();
            let port = query_param(path, "port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(5920);
            let x = query_param(path, "x")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            let y = query_param(path, "y")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            if let Some(ip) = parse_ipv4(&host) {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::RemoteWindow {
                        conn_idx,
                        cmd: crate::remote_window::RemoteWindowCmd::Connect { ip, port, x, y },
                    });
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"invalid IPv4 host parameter\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/remote/pull" {
            let present = query_param(path, "present").as_deref() == Some("1");
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::RemoteWindow {
                    conn_idx,
                    cmd: crate::remote_window::RemoteWindowCmd::Pull { present },
                });
        } else if method == "POST" && path_base == "/remote/input" {
            let kind =
                query_param(path, "kind").and_then(|s| crate::remote_window::parse_input_kind(&s));
            let flags = query_param(path, "flags")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(0);
            let a = query_param(path, "a")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            let b = query_param(path, "b")
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            if let Some(kind) = kind {
                self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
                self.pending_http_actions
                    .push(PendingHttpAction::RemoteWindow {
                        conn_idx,
                        cmd: crate::remote_window::RemoteWindowCmd::Input { kind, flags, a, b },
                    });
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"kind must be move(2), button(3), or key(4)\"}\n",
                );
            }
        } else if method == "POST" && path_base == "/remote/disconnect" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::RemoteWindow {
                    conn_idx,
                    cmd: crate::remote_window::RemoteWindowCmd::Disconnect,
                });
        } else if method == "POST" && path_base == "/vm/boot_linux" {
            let img_path = query_param(path, "path")
                .unwrap_or_else(|| String::from(crate::build_service::DEFAULT_LINUX_KERNEL));
            let initrd_path = query_param(path, "initrd");
            let blk_path = query_param(path, "blk");
            let mem_mib = query_param(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let max_exits = query_param(path, "max_exits")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(50_000);
            let cmdline = crate::tools::extract_json_str(body_part.trim(), "cmdline");
            let gpu_pt = query_param(path, "gpu_passthrough")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            if !crate::svm::is_supported() && crate::vtx::is_supported() && !gpu_pt {
                let (status, body) = crate::vtx::boot_linux_bzimage_vtx(
                    &img_path,
                    initrd_path.as_deref(),
                    mem_mib,
                    max_exits,
                    cmdline.as_deref(),
                );
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            } else {
                match crate::svm::boot_linux_bzimage_from_ext4(
                    &img_path,
                    initrd_path.as_deref(),
                    blk_path.as_deref(),
                    mem_mib,
                    max_exits,
                    cmdline.as_deref(),
                    if gpu_pt {
                        crate::svm::TestCard::Given
                    } else {
                        crate::svm::TestCard::None
                    },
                    None,
                ) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        let status = if err.contains("AMD SVM") || err.contains("AMD-Vi") {
                            "501 Not Implemented"
                        } else {
                            "422 Unprocessable Entity"
                        };
                        self.send_api_json_ok_err(conn_idx, status, &err);
                    }
                }
            }
        } else if method == "POST" && path_base == "/vm/card_smoke" {
            match crate::nvgpu_card::run_card_link_smoke() {
                Ok(msg) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(msg.len() + 28);
                    body.push_str("{\"ok\":true,\"smoke\":\"");
                    let _ = write_json_escaped(&mut body, &msg);
                    body.push_str("\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            }
        } else if method == "POST" && path_base == "/vm/card_test" {
            let number = |name| query_param(path, name).and_then(|s| s.parse::<u64>().ok());
            let seconds = number("seconds").unwrap_or(400).min(900);
            let request = crate::card_test::Request {
                image: query_param(path, "image")
                    .unwrap_or_else(|| "vol0:/cranos/suspend-test.img".into()),
                seconds,
                limit: number("limit").unwrap_or(seconds + 120).min(1_200),
            };
            self.end_session(conn_idx, RemoteEnd::TestCard(request));
        } else if method == "GET" && path_base == "/vm/iommu" {
            let body = crate::iommu::status_json();
            let status = if body.contains("\"ok\":true") {
                "200 OK"
            } else {
                "501 Not Implemented"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/vm/iommu/driver_probe" {
            let b_raw = query_param(path, "bus");
            let d_raw = query_param(path, "dev");
            let f_raw = query_param(path, "func");
            let target_res: Result<Option<(u8, u8, u8)>, String> = if b_raw.is_none()
                && d_raw.is_none()
                && f_raw.is_none()
            {
                Ok(None)
            } else {
                match (
                    b_raw.and_then(|s| s.parse::<u8>().ok()),
                    d_raw.and_then(|s| s.parse::<u8>().ok()).filter(|&d| d < 32),
                    f_raw.and_then(|s| s.parse::<u8>().ok()).filter(|&f| f < 8),
                ) {
                    (Some(b), Some(d), Some(f)) => Ok(Some((b, d, f))),
                    _ => Err(String::from(
                        "expected bus (0..=255), dev (0..=31), and func (0..=7) query parameters",
                    )),
                }
            };
            match target_res.and_then(crate::iommu::driver_domain_roundtrip_probe) {
                Ok(body) => {
                    let status = if body.contains("\"ok\":true") {
                        "200 OK"
                    } else {
                        "500 Internal Server Error"
                    };
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                }
                Err(err) => {
                    let status = if err.contains("AMD-Vi unavailable")
                        || err.contains("IOMMU unavailable")
                    {
                        "501 Not Implemented"
                    } else {
                        "422 Unprocessable Entity"
                    };
                    self.send_api_json_ok_err(conn_idx, status, &err);
                }
            }
        } else if method == "POST" && path_base == "/vm/gpu_handoff" {
            let mem_mib = query_param_cow(path, "mem_mib")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64);
            let do_flr = query_param_cow(path, "flr")
                .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
            let reinit = query_param_cow(path, "reinit")
                .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
            match crate::iommu::handoff_gpu_roundtrip(mem_mib, do_flr, reinit) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => {
                    let status = if err.contains("AMD-Vi unavailable")
                        || err.contains("IOMMU unavailable")
                    {
                        "501 Not Implemented"
                    } else {
                        "422 Unprocessable Entity"
                    };
                    self.send_api_json_ok_err(conn_idx, status, &err);
                }
            }
        } else {
            return false;
        }
        true
    }
}
