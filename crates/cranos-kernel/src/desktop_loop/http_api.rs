use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_core_loop_hotpath::{
    write_cranscript_ok_json_into, write_input_summary_into, write_json_err_into,
    write_json_err_strict_into, write_json_ok_message_into,
};
use cranos_runtime::kernel_lib_npt_pass2_hotpath::compute_sse_max_hold;
use cranos_runtime::kernel_lib_spine_hotpath::{
    format_bare_json_error, format_pcap_headers, format_prefix_u64, join3,
    parse_app_install_cancel_json, parse_display_set_mode_json, parse_vm_snapshot_capture_json,
    parse_vm_snapshot_restore_json, parse_vm_uefi_boot_json, parse_vr_launch_game_json,
    write_app_install_cancel_ok_json_into, write_display_set_mode_ok_json_into,
    write_json_debug_error_into,
};
#[cfg(feature = "desktop-demo")]
use cranos_runtime::kernel_lib_spine_hotpath::{
    write_demo_mode_err_json_into, write_demo_mode_ok_json_into,
};
use cranos_runtime::session_end::{Goal, Origin};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_host::*;
use crate::desktop_llm::*;
use crate::desktop_nav::*;
use crate::llm_session::LlmSession;
use crate::ui::{ChatMessage, UiAction};
use crate::*;

use super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn drain_http_actions(&mut self, pass: &mut PassState) {
        let boot_info = self.boot_info;
        let max_seq_len = self.max_seq_len;
        let load_ctx = self.load_ctx;
        let ui_scale = self.ui_scale;
        let logical_w = self.logical_w;
        let logical_h = self.logical_h;
        let cursor_x = self.cursor_x;
        let cursor_y = self.cursor_y;
        let mut cursor_moved = self.cursor_moved;
        let mut last_usb_ctrls = self.last_usb_ctrls;
        let mut last_usb_hids = self.last_usb_hids;
        let mut last_net_check_ns = self.last_net_check_ns;
        let mut watchdog_activity_ns = self.watchdog_activity_ns;
        let mut api_req_seq = self.api_req_seq;
        let dark = self.dark;
        let mut input_triggered_render = pass.input_triggered_render;
        let DesktopLoop {
            shared,
            hw_fb,
            ui,
            #[cfg(feature = "desktop-demo")]
            demo_ui,
            session,
            key_tracker,
            cover,
            idle,
            http_resp_scratch,
            active_model_load,
            gsp_autostart,
            active_api,
            net_tasks,
            ..
        } = self;
        let mut hw_fb = hw_fb;
        let mut ui = ui;
        let mut session = session;
        let _key_tracker = key_tracker;
        let cover = cover;
        let _idle = idle;
        let mut http_resp_scratch = http_resp_scratch;
        let mut active_model_load = active_model_load;
        let mut gsp_autostart = gsp_autostart;
        let mut active_api = active_api;
        let net_tasks = net_tasks;
        (|| {
            // Dispatch deferred bare-metal HTTP rescue/tool/script/PCAP/model actions safely outside NET_STATE borrow
            while let Some(http_act) = net::take_pending_http_action() {
                watchdog_activity_ns = cpu::now_nanos();
                match http_act {
                    net::PendingHttpAction::Triage { conn_idx } => {
                        triage_look::start_http_triage(conn_idx);
                    }
                    net::PendingHttpAction::Bundle { conn_idx } => {
                        triage_look::start_http_bundle(conn_idx);
                    }
                    net::PendingHttpAction::BootSlots { conn_idx, op } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            boot_slots::start_http(client, op);
                        }
                    }
                    net::PendingHttpAction::WarmReboot { conn_idx, req } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            warm_handoff::start_http(client, req);
                        }
                    }
                    net::PendingHttpAction::DevKernelOp {
                        conn_idx,
                        caller,
                        body,
                    } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            dev_loop::start_kernel_op_http(client, caller, body);
                        }
                    }
                    net::PendingHttpAction::Pcap {
                        conn_idx,
                        duration_ms,
                    } => match net::capture_pcap(duration_ms) {
                        Ok((pcap, count)) => {
                            let extra = format_pcap_headers(count);
                            net::finish_http_response_extra(
                                conn_idx,
                                "200 OK",
                                "application/vnd.tcpdump.pcap",
                                &extra,
                                &pcap,
                            );
                        }
                        Err(e) => {
                            let body = format_bare_json_error(e);
                            net::finish_http_response(
                                conn_idx,
                                "500 Internal Server Error",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    },
                    net::PendingHttpAction::Tool {
                        conn_idx,
                        name,
                        payload,
                        as_llm,
                    } => {
                        let caller = if as_llm {
                            cranos_runtime::dev_loop::DevCaller::Llm
                        } else {
                            cranos_runtime::dev_loop::DevCaller::User
                        };
                        let loopcd_label = shared.borrow().loopcd_label;
                        let (
                            model_name,
                            model_size_mib,
                            kv_pos,
                            is_looped,
                            prefill_cores,
                            decode_cores,
                        ) = match session.as_ref() {
                            Some(s) => (
                                s.model_name(),
                                s.model_size_mib(),
                                s.metrics.kv_pos,
                                s.is_looped(),
                                s.worker_count(),
                                s.decode_worker_count(),
                            ),
                            None => (
                                "none",
                                0,
                                0,
                                false,
                                smp::physical_cores(),
                                smp::physical_cores(),
                            ),
                        };
                        let ctx = tools::ToolContext {
                            model_name,
                            model_size_mib,
                            kv_pos,
                            max_seq_len,
                            is_looped,
                            loopcd_label,
                            prefill_cores,
                            decode_cores,
                            caller,
                        };
                        let Ok(invocation) = tools::try_begin_invocation() else {
                            let body = b"{\"ok\":false,\"error\":\"pending tool completion queue full; retry shortly\"}\n";
                            net::finish_http_response(
                                conn_idx,
                                "503 Service Unavailable",
                                "application/json",
                                body,
                            );
                            continue;
                        };
                        let is_boot_slots = if !name.trim().is_empty() {
                            name.trim() == "boot_slots"
                        } else {
                            extract_json_str_cow(&payload, "name").as_deref() == Some("boot_slots")
                        };
                        if is_boot_slots {
                            if let Some(client) = net::HttpClient::new(conn_idx) {
                                boot_slots::start_tool_http(
                                    client,
                                    invocation,
                                    String::from("boot_slots"),
                                    payload,
                                    caller,
                                );
                            } else {
                                let _ = tools::commit_outcome(
                                    invocation,
                                    &tools::ToolOutcome::plain(
                                        String::from("boot_slots"),
                                        String::from("[tool boot_slots -> client disconnected]"),
                                        String::from("error: client disconnected"),
                                    ),
                                );
                            }
                            continue;
                        }
                        let mut outcome = tools::execute_tool(&name, &payload, &ctx);
                        if let Some(mut ticket) = outcome.wait_for_build.take() {
                            ticket.attach_invocation(invocation);
                            net::await_build(conn_idx, ticket);
                            continue;
                        }
                        let _ = tools::commit_outcome(invocation, &outcome);
                        finish_tool_http(&mut http_resp_scratch, conn_idx, &outcome);
                    }
                    net::PendingHttpAction::Script {
                        conn_idx,
                        code,
                        arg,
                    } => match cranscript::run_script(&code, arg.as_deref()) {
                        Ok(r) => {
                            write_cranscript_ok_json_into(
                                &mut http_resp_scratch,
                                &r.return_val,
                                &r.output,
                                r.steps as u64,
                                r.elapsed_us,
                                r.drew_canvas,
                            );
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                http_resp_scratch.as_bytes(),
                            );
                        }
                        Err(e) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &e.message,
                            );
                        }
                    },
                    net::PendingHttpAction::Sandbox {
                        conn_idx,
                        code,
                        a0,
                        a1,
                        a2,
                        a3,
                        timeout_ms,
                    } => {
                        let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
                        let status = match &res {
                            Ok(_) => "200 OK",
                            Err(sandbox::SandboxError::Fault(_)) => "200 OK",
                            Err(sandbox::SandboxError::Assemble(_)) => "400 Bad Request",
                            Err(sandbox::SandboxError::NotReady(_)) => "503 Service Unavailable",
                        };
                        let body = sandbox::format_result_json(&res);
                        net::finish_http_response(
                            conn_idx,
                            status,
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::LoadModel {
                        conn_idx,
                        selector,
                        backend,
                        fallback,
                        open_chat,
                    } => {
                        let mut profile = cranos_runtime::boot_profile::BootProfile::headless();
                        profile.open_chat = open_chat;
                        if let Some(b) = backend.as_deref() {
                            match cranos_runtime::boot_profile::PreferredBackend::parse(b) {
                                Ok(parsed) => profile.backend = parsed,
                                Err(err) => {
                                    send_json_err(
                                        &mut http_resp_scratch,
                                        conn_idx,
                                        "400 Bad Request",
                                        err,
                                    );
                                    continue;
                                }
                            }
                        }
                        if let Some(f) = fallback.as_deref() {
                            match cranos_runtime::boot_profile::FallbackPolicy::parse(f) {
                                Ok(parsed) => profile.fallback = parsed,
                                Err(err) => {
                                    send_json_err(
                                        &mut http_resp_scratch,
                                        conn_idx,
                                        "400 Bad Request",
                                        err,
                                    );
                                    continue;
                                }
                            }
                        }
                        if let Some(sess) = session.as_mut()
                            && sess.is_busy()
                        {
                            sess.stop();
                            if let Some(api) = active_api.take() {
                                finish_active_api(api, sess);
                            }
                        }
                        let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                        active_model_load.start_http(
                            conn_idx,
                            selector,
                            load_ctx,
                            profile,
                            &shared,
                            &mut session,
                        );
                    }
                    net::PendingHttpAction::DemoMode {
                        conn_idx,
                        open,
                        tab,
                        gpu,
                    } => {
                        #[cfg(feature = "desktop-demo")]
                        {
                            if open {
                                match open_demo_session(
                                    boot_info.fb.width,
                                    boot_info.fb.height,
                                    ui_scale,
                                    tab.as_deref(),
                                    gpu,
                                    &mut hw_fb,
                                    cursor_x,
                                    cursor_y,
                                    cursor_moved,
                                ) {
                                    Ok(session) => {
                                        let is_gpu = session.is_gpu();
                                        *demo_ui = Some(session);
                                        let t_label = tab.as_deref().unwrap_or("default");
                                        write_demo_mode_ok_json_into(
                                            &mut http_resp_scratch,
                                            is_gpu,
                                            t_label,
                                        );
                                        net::finish_http_response(
                                            conn_idx,
                                            "200 OK",
                                            "application/json",
                                            http_resp_scratch.as_bytes(),
                                        );
                                    }
                                    Err(err) => {
                                        write_demo_mode_err_json_into(&mut http_resp_scratch, &err);
                                        net::finish_http_response(
                                            conn_idx,
                                            "500 Internal Server Error",
                                            "application/json",
                                            http_resp_scratch.as_bytes(),
                                        );
                                    }
                                }
                            } else {
                                close_demo_session(demo_ui, ui, hw_fb, cursor_moved);
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    b"{\"ok\":true,\"active\":false}\n",
                                );
                            }
                        }
                        #[cfg(not(feature = "desktop-demo"))]
                        {
                            let _ = (open, tab, gpu);
                            net::finish_http_response(
                            conn_idx,
                            "501 Not Implemented",
                            "application/json",
                            b"{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features desktop-demo\"}\n",
                        );
                        }
                    }
                    net::PendingHttpAction::RemoteWindow { conn_idx, cmd } => {
                        match remote_window::execute(cmd) {
                            Ok(body) => net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            ),
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "502 Bad Gateway",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::UnloadModel { conn_idx } => {
                        unload_active_model_async(
                            "Remote HTTP",
                            &mut gsp_autostart,
                            &mut active_model_load,
                            &mut session,
                            &mut active_api,
                            &shared,
                        );
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            b"{\"ok\":true,\"unloaded\":true}\n",
                        );
                    }
                    net::PendingHttpAction::WebSearch {
                        conn_idx,
                        query,
                        limit,
                        engine,
                    } => {
                        net_tasks.spawn_http_web_search(conn_idx, query, limit, engine);
                    }
                    net::PendingHttpAction::WebFetch {
                        conn_idx,
                        url,
                        max_chars,
                    } => {
                        net_tasks.spawn_http_web_fetch(conn_idx, url, max_chars);
                    }
                    net::PendingHttpAction::SearchIndex {
                        conn_idx,
                        path,
                        max_files,
                        max_mb,
                    } => {
                        tools_look::http_search_index(conn_idx, path, max_files, max_mb);
                    }
                    net::PendingHttpAction::SaveCaptures { conn_idx } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            vr_captures::retry_unsaved(client);
                        }
                    }
                    net::PendingHttpAction::StopStorageService { conn_idx } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            storage_bridge::start_http_eject(client);
                        }
                        shared.borrow_mut().notify();
                    }
                    net::PendingHttpAction::WriteText {
                        conn_idx,
                        path,
                        text,
                    } => {
                        net_tasks.spawn_http(conn_idx, storage_bridge::write_text(path, text));
                    }
                    net::PendingHttpAction::Files {
                        conn_idx,
                        action,
                        path,
                        dst,
                    } => {
                        net_tasks
                            .spawn_http(conn_idx, storage_bridge::host_vfs_op(action, path, dst));
                    }
                    net::PendingHttpAction::ZimList { conn_idx, rescan } => {
                        tools_look::http_zim_list(conn_idx, rescan);
                    }
                    net::PendingHttpAction::ListModels { conn_idx, rescan } => {
                        active_model_load.start_http_list(conn_idx, rescan, &shared);
                    }
                    net::PendingHttpAction::ZimSearch {
                        conn_idx,
                        query,
                        archive,
                        mode,
                        limit,
                    } => {
                        tools_look::http_zim_search(conn_idx, query, archive, mode, limit);
                    }
                    net::PendingHttpAction::ZimRead {
                        conn_idx,
                        archive,
                        path,
                        max_chars,
                        offset,
                        raw,
                    } => {
                        tools_look::http_zim_read(conn_idx, archive, path, max_chars, offset, raw);
                    }
                    net::PendingHttpAction::Desktop { conn_idx, payload } => {
                        if !payload.trim().is_empty() {
                            let act_cow = extract_json_str_cow(&payload, "action");
                            let act = act_cow.as_deref().unwrap_or("");
                            let app_opt = extract_json_str_cow(&payload, "app")
                                .and_then(|a| desktop::AppId::parse(&a));
                            let surface =
                                tools::extract_json_u64(&payload, "surface_id").unwrap_or(0);
                            if app_opt == Some(desktop::AppId::Guest)
                            // Only a focus request may name a guest behind the current one.
                            && !(act.eq_ignore_ascii_case("focus") && live_window::focus_session(surface))
                            && surface != live_window::surface()
                            && surface != live_window::common_surface()
                            {
                                net::finish_http_response(
                                    conn_idx,
                                    "409 Conflict",
                                    "application/json",
                                    br#"{"error":"missing or expired surface_id"}"#,
                                );
                                continue;
                            }
                            if act.eq_ignore_ascii_case("open") || act.eq_ignore_ascii_case("focus")
                            {
                                if let Some(id) = app_opt {
                                    refresh_app_open_state(&shared, id);
                                    if id == desktop::AppId::Guest && surface == 0 {
                                        open_containers(&mut ui, &shared);
                                    } else {
                                        open_builtin_window(&mut ui, &shared, id);
                                    }
                                    let mut s = shared.borrow_mut();
                                    if let (Some(x), Some(y), Some(w), Some(h)) = (
                                        tools::extract_json_u64(&payload, "x"),
                                        tools::extract_json_u64(&payload, "y"),
                                        tools::extract_json_u64(&payload, "w"),
                                        tools::extract_json_u64(&payload, "h"),
                                    ) {
                                        s.desktop
                                            .set_rect(id, x as f32, y as f32, w as f32, h as f32);
                                    }
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("close")
                                || act.eq_ignore_ascii_case("quit")
                            {
                                if let Some(id) = app_opt {
                                    let close = if act.eq_ignore_ascii_case("quit") {
                                        live_window::quit
                                    } else {
                                        live_window::close
                                    };
                                    let mut s = shared.borrow_mut();
                                    if id == desktop::AppId::Guest && surface != 0 {
                                        #[cfg(feature = "wgpu-custom")]
                                        crate::wgpu_custom::revoke_surface_shaders(surface);
                                        live_window::close_and_show_next(surface, close);
                                    } else {
                                        s.desktop.close(id);
                                    }
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("minimize") {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.minimize(id);
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("maximize") {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.toggle_maximize(id);
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("minimize_all") {
                                let mut s = shared.borrow_mut();
                                live_window::minimize_v2_windows(None);
                                s.desktop.minimize_all();
                                s.notify();
                            } else if act.eq_ignore_ascii_case("tile") {
                                let mut s = shared.borrow_mut();
                                s.desktop.set_layout(desktop::LayoutMode::Tiled);
                                s.notify();
                            } else if act.eq_ignore_ascii_case("float") {
                                let mut s = shared.borrow_mut();
                                s.desktop.set_layout(desktop::LayoutMode::Floating);
                                s.notify();
                            } else if act.eq_ignore_ascii_case("snap") {
                                if let Some(id) = app_opt
                                    && let Some(zone) = extract_json_str_cow(&payload, "zone")
                                        .and_then(|z| desktop::SnapZone::parse(&z))
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.snap_window(id, zone);
                                    s.desktop.show_toast(
                                        join3(id.name(), ": ", zone.label()),
                                        cpu::now_nanos(),
                                    );
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("workspace") {
                                if let Some(id) = tools::extract_json_u64(&payload, "id") {
                                    let ws = id.saturating_sub(1).min(1) as u8;
                                    let mut s = shared.borrow_mut();
                                    s.desktop.switch_workspace(ws);
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("move_ws") {
                                if let (Some(id), Some(ws_num)) =
                                    (app_opt, tools::extract_json_u64(&payload, "id"))
                                {
                                    let ws = ws_num.saturating_sub(1).min(1) as u8;
                                    let mut s = shared.borrow_mut();
                                    s.desktop.move_to_workspace(id, ws);
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("context_menu") {
                                let x =
                                    tools::extract_json_u64(&payload, "x").unwrap_or(180) as f32;
                                let y =
                                    tools::extract_json_u64(&payload, "y").unwrap_or(140) as f32;
                                let mut s = shared.borrow_mut();
                                s.desktop.open_context_menu(x, y);
                                s.notify();
                            } else if act.eq_ignore_ascii_case("launcher") {
                                let mut s = shared.borrow_mut();
                                s.desktop.toggle_launcher();
                                s.notify();
                            } else if act.eq_ignore_ascii_case("power_menu") {
                                let mut s = shared.borrow_mut();
                                let next = !s.desktop.power_menu_open;
                                s.desktop.close_popovers();
                                s.desktop.power_menu_open = next;
                                s.notify();
                            } else if act.eq_ignore_ascii_case("kiwix_search") {
                                let q =
                                    tools::extract_json_str(&payload, "query").unwrap_or_default();
                                let arch = tools::extract_json_str(&payload, "archive");
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.open_or_focus(desktop::AppId::Kiwix);
                                    if let Some(a) = arch {
                                        s.kiwix.selected_archive = a;
                                    }
                                    s.kiwix.query = q;
                                    s.actions.push(UiAction::KiwixSearch);
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("kiwix_open") {
                                let arch = tools::extract_json_str(&payload, "archive")
                                    .unwrap_or_default();
                                let path =
                                    tools::extract_json_str(&payload, "path").unwrap_or_default();
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.open_or_focus(desktop::AppId::Kiwix);
                                    s.actions.push(UiAction::KiwixOpen {
                                        archive: arch,
                                        path,
                                        offset: 0,
                                    });
                                    s.notify();
                                }
                            } else if act.eq_ignore_ascii_case("terminal") {
                                let cmd =
                                    tools::extract_json_str(&payload, "cmd").unwrap_or_default();
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Terminal);
                                s.actions.push(UiAction::TerminalExec(cmd));
                                s.notify();
                            } else if act.eq_ignore_ascii_case("files_cd") {
                                let path = tools::extract_json_str(&payload, "path")
                                    .unwrap_or_else(|| String::from("vol0:/"));
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Files);
                                s.actions.push(UiAction::FilesNavigate(path));
                                s.notify();
                            } else if act.eq_ignore_ascii_case("files_change") {
                                match file_ops::api(&payload) {
                                    Ok(body) => {
                                        http_resp_scratch.clear();
                                        http_resp_scratch.reserve(body.len() + 1);
                                        http_resp_scratch.push_str(&body);
                                        http_resp_scratch.push('\n');
                                        net::finish_http_response(
                                            conn_idx,
                                            "200 OK",
                                            "application/json",
                                            http_resp_scratch.as_bytes(),
                                        );
                                    }
                                    Err(why) => {
                                        write_json_err_strict_into(&mut http_resp_scratch, &why);
                                        net::finish_http_response(
                                            conn_idx,
                                            "400 Bad Request",
                                            "application/json",
                                            http_resp_scratch.as_bytes(),
                                        );
                                    }
                                }
                                continue;
                            } else if act.eq_ignore_ascii_case("editor_open") {
                                let name = tools::extract_json_str(&payload, "name")
                                    .unwrap_or_else(|| String::from("scratch.cs"));
                                let code =
                                    tools::extract_json_str(&payload, "code").unwrap_or_default();
                                let is_asm = payload.contains("\"asm\":true")
                                    || payload.contains("\"asm\": true")
                                    || name.ends_with(".asm")
                                    || name.ends_with(".s");
                                let mut s = shared.borrow_mut();
                                s.actions.push(UiAction::OpenSnippetInEditor {
                                    name,
                                    code,
                                    is_asm,
                                });
                                s.notify();
                            } else if act.eq_ignore_ascii_case("editor_save") {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.actions.push(UiAction::EditorSave);
                                s.notify();
                            } else if act.eq_ignore_ascii_case("editor_run") {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.actions.push(UiAction::EditorRun);
                                s.notify();
                            } else if act.eq_ignore_ascii_case("system_tab") {
                                let tab_cow = extract_json_str_cow(&payload, "tab");
                                let tab_s = tab_cow.as_deref().unwrap_or("");
                                let tab = if tab_s.eq_ignore_ascii_case("general") {
                                    system_ui::SystemTab::General
                                } else if tab_s.eq_ignore_ascii_case("appearance") {
                                    system_ui::SystemTab::Appearance
                                } else if tab_s.eq_ignore_ascii_case("apps") {
                                    system_ui::SystemTab::Apps
                                } else if tab_s.eq_ignore_ascii_case("keyboard") {
                                    system_ui::SystemTab::Keyboard
                                } else if tab_s.eq_ignore_ascii_case("shortcuts") {
                                    system_ui::SystemTab::Shortcuts
                                } else if tab_s.eq_ignore_ascii_case("installer") {
                                    system_ui::SystemTab::Installer
                                } else if tab_s.eq_ignore_ascii_case("audio")
                                    || tab_s.eq_ignore_ascii_case("sound")
                                {
                                    system_ui::SystemTab::Audio
                                } else if tab_s.eq_ignore_ascii_case("network")
                                    || tab_s.eq_ignore_ascii_case("wifi")
                                {
                                    system_ui::SystemTab::Network
                                } else if tab_s.eq_ignore_ascii_case("vr")
                                    || tab_s.eq_ignore_ascii_case("display")
                                    || tab_s.eq_ignore_ascii_case("displays")
                                {
                                    system_ui::SystemTab::Displays
                                } else if tab_s.eq_ignore_ascii_case("triage")
                                    || tab_s.eq_ignore_ascii_case("hardware")
                                {
                                    system_ui::SystemTab::Triage
                                } else {
                                    system_ui::SystemTab::Storage
                                };
                                let input_opt = extract_json_str_cow(&payload, "input");
                                let disp_bundle =
                                    (tab == system_ui::SystemTab::Displays).then(|| {
                                        (
                                            gpu_bridge::display_outputs_snapshot().map(Rc::new),
                                            Rc::new(vr_host::virtual_displays_summary()),
                                        )
                                    });
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Triage);
                                s.system_tab = tab;
                                if tab == system_ui::SystemTab::Triage && s.triage_report.is_empty()
                                {
                                    s.actions.push(ui::UiAction::RefreshTriage);
                                }
                                if let Some((disp_out, virt_disp)) = disp_bundle {
                                    s.display_outputs = disp_out;
                                    s.virtual_displays = virt_disp;
                                }
                                if tab == system_ui::SystemTab::Network {
                                    match input_opt.as_deref() {
                                        Some(v) if v.eq_ignore_ascii_case("wifi_ssid") => {
                                            s.desktop.active_input = desktop::InputTarget::WifiSsid;
                                        }
                                        Some(v) if v.eq_ignore_ascii_case("wifi_passphrase") => {
                                            s.desktop.active_input =
                                                desktop::InputTarget::WifiPassphrase;
                                        }
                                        _ => {}
                                    }
                                } else if matches!(
                                    s.desktop.active_input,
                                    desktop::InputTarget::WifiSsid
                                        | desktop::InputTarget::WifiPassphrase
                                ) {
                                    s.desktop.active_input = desktop::InputTarget::None;
                                }
                                let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                                s.notify();
                            } else if act.eq_ignore_ascii_case("rtx_aurora") {
                                let frame =
                                    tools::extract_json_u64(&payload, "frame").unwrap_or(24) as u32;
                                let _ = nvgpu_ui::render_aurora_frame(frame, true);
                                let body = desktop::format_desktop_state_json(&shared.borrow());
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    body.as_bytes(),
                                );
                                continue;
                            } else if act.eq_ignore_ascii_case("repaint") {
                                let target =
                                    cover.as_mut().map_or(&mut *ui, lock_screen::Cover::host);
                                repaint_full_cranpose(target, &mut hw_fb, false);
                                let body = desktop::format_desktop_state_json(&shared.borrow());
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    body.as_bytes(),
                                );
                                continue;
                            }
                            input_triggered_render = true;
                        }
                        let body = desktop::format_desktop_state_json(&shared.borrow());
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::DesktopControls { conn_idx } => {
                        // List what is on the screen, not what the last request changed.
                        let ui = cover.as_mut().map_or(&mut *ui, lock_screen::Cover::host);
                        render_cranpose_frame(ui, &mut hw_fb, cursor_moved);
                        write_controls_json_into(&mut http_resp_scratch, &ui.controls());
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            http_resp_scratch.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::VrPairApprove { conn_idx, code } => {
                        match vr_host::approve_pending_pairing(code) {
                            Ok(msg) => send_json_ok_message(&mut http_resp_scratch, conn_idx, &msg),
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::VrPairDeny { conn_idx } => {
                        match vr_host::deny_pending_pairing() {
                            Ok(msg) => send_json_ok_message(&mut http_resp_scratch, conn_idx, &msg),
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::VrSetStream { conn_idx, payload } => {
                        match vr_host::update_stream_config(&payload) {
                            Ok([saved, not_saved]) => {
                                net::finish_http_change(conn_idx, &saved, not_saved)
                            }
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::VrMenu { conn_idx } => {
                        let mut body = vr_host::menu_json();
                        body.push('\n');
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::VrMenuRequest { conn_idx, payload } => {
                        match vr_host::apply_menu_request_json(&payload) {
                            Ok(mut body) => {
                                let menu = Rc::new(vr_host::local_menu_snapshot());
                                let mut s = shared.borrow_mut();
                                s.vr_menu = menu;
                                s.notify();
                                drop(s);
                                body.push('\n');
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    body.as_bytes(),
                                );
                            }
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::VmSnapshotCapture { conn_idx, payload } => {
                        net_tasks.spawn_http(conn_idx, async move {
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
                    net::PendingHttpAction::VmSnapshotRestore { conn_idx, payload } => {
                        net_tasks.spawn_http(conn_idx, async move {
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
                    net::PendingHttpAction::VmUefiBoot { conn_idx, payload } => {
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
                            continue;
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
                            Ok(json) => net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                json.as_bytes(),
                            ),
                            Err(err) => {
                                write_json_debug_error_into(&mut http_resp_scratch, &err);
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    http_resp_scratch.as_bytes(),
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::ConfigStatus { conn_idx } => {
                        net_tasks.spawn_config_status(conn_idx)
                    }
                    net::PendingHttpAction::SystemConfig { conn_idx, payload } => {
                        match system_config::apply_json_patch(&payload) {
                            Ok(()) => {
                                shared.borrow_mut().notify();
                                net_tasks.refresh_config_status(conn_idx);
                            }
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::EndSession { conn_idx, request } => {
                        let body = session_end::remote(request);
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::ContainersConfig { conn_idx, payload } => {
                        match system_config::apply_container_json(&payload) {
                            Ok(()) => {
                                disk_look::start();
                                shared.borrow_mut().notify();
                                net_tasks.refresh_config_status(conn_idx);
                            }
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::IntentsDefault { conn_idx, payload } => {
                        match intents::apply_default_json(&payload) {
                            Ok(mut body) => {
                                {
                                    let mut s = shared.borrow_mut();
                                    if !s.files.selected_path.is_empty() {
                                        let res =
                                            intents::resolve_for_path(&s.files.selected_path, None);
                                        s.files.intent_resolution = Some(res);
                                    }
                                    s.notify();
                                }
                                body.push('\n');
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    body.as_bytes(),
                                );
                            }
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::FilesOpen { conn_idx, payload } => {
                        match intents::dispatch_open_json(&payload, &shared) {
                            Ok(mut body) => {
                                body.push('\n');
                                net::finish_http_response(
                                    conn_idx,
                                    "200 OK",
                                    "application/json",
                                    body.as_bytes(),
                                );
                            }
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    &err,
                                );
                            }
                        }
                    }
                    net::PendingHttpAction::AppSearch { conn_idx, query } => {
                        net_tasks.spawn_http_app_search(conn_idx, query);
                    }
                    net::PendingHttpAction::AppInstall { conn_idx, payload } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            app_installer::http_install(client, &payload);
                            shared.borrow_mut().notify();
                        }
                    }
                    net::PendingHttpAction::AppInstallStatus { conn_idx } => {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            app_installer::answer_status(client);
                        }
                    }
                    net::PendingHttpAction::AppInstallCancel { conn_idx, payload } => {
                        let status = match parse_app_install_cancel_json(&payload) {
                            Ok(job_id) => match app_installer::cancel_install(job_id) {
                                Ok(msg) => {
                                    write_app_install_cancel_ok_json_into(
                                        &mut http_resp_scratch,
                                        job_id,
                                        &msg,
                                    );
                                    "200 OK"
                                }
                                Err(e) => {
                                    write_json_err_into(&mut http_resp_scratch, &e);
                                    "409 Conflict"
                                }
                            },
                            Err(e) => {
                                write_json_err_into(&mut http_resp_scratch, e.message());
                                "400 Bad Request"
                            }
                        };
                        shared.borrow_mut().notify();
                        net::finish_http_response(
                            conn_idx,
                            status,
                            "application/json",
                            http_resp_scratch.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::DisplaySetMode { conn_idx, payload } => {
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
                                let _ = system_config::apply_change(
                                    system_config::ConfigChange::SetDisplayMode(pref),
                                );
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
                                            &mut http_resp_scratch,
                                            name,
                                            req.width,
                                            req.height,
                                            req.millihz,
                                            req.layout,
                                        );
                                        "200 OK"
                                    }
                                    Err(e) => {
                                        write_json_err_into(&mut http_resp_scratch, &e);
                                        "400 Bad Request"
                                    }
                                }
                            }
                            Err(e) => {
                                write_json_err_into(&mut http_resp_scratch, e);
                                "400 Bad Request"
                            }
                        };
                        shared.borrow_mut().notify();
                        net::finish_http_response(
                            conn_idx,
                            status,
                            "application/json",
                            http_resp_scratch.as_bytes(),
                        );
                    }
                    net::PendingHttpAction::VrLaunchGame { conn_idx, payload } => {
                        let status = match parse_vr_launch_game_json(&payload) {
                            Ok(req) => {
                                match vr_games::launch_vr_game(
                                    req.app_id.as_str(),
                                    req.eye_per_pass,
                                ) {
                                    Ok(msg) => {
                                        write_json_ok_message_into(&mut http_resp_scratch, &msg);
                                        "200 OK"
                                    }
                                    Err(e) => {
                                        write_json_err_into(&mut http_resp_scratch, &e);
                                        "400 Bad Request"
                                    }
                                }
                            }
                            Err(e) => {
                                write_json_err_into(&mut http_resp_scratch, e);
                                "400 Bad Request"
                            }
                        };
                        shared.borrow_mut().notify();
                        net::finish_http_response(
                            conn_idx,
                            status,
                            "application/json",
                            http_resp_scratch.as_bytes(),
                        );
                    }
                }
            }

            // Dispatch incoming bare-metal OpenAI HTTP API request when LLM is idle
            if active_api.is_none()
                && session.as_ref().is_some_and(|s| !s.is_busy())
                && let Some((conn_idx, req)) = net::take_pending_api_prompt()
                && net::is_api_conn_alive(conn_idx)
                && let Some(sess) = session.as_mut()
            {
                let (default_think, default_max) = {
                    let s = shared.borrow();
                    (s.thinking, s.max_gen_tokens)
                };
                let max_tok = req.max_tokens.unwrap_or(default_max).clamp(1, 4096);
                let (prompt_tokens, cached_tokens) =
                    sess.start_openai_chat(&req, default_think, max_tok);
                let preview = req
                    .messages
                    .into_iter()
                    .rev()
                    .find(|m| !m.content.is_empty())
                    .map(|m| m.content)
                    .unwrap_or_default();
                {
                    let mut s = shared.borrow_mut();
                    if req.clear {
                        s.messages.clear();
                    }
                    s.desktop.open_or_focus(desktop::AppId::Chat);
                    s.messages.push(ChatMessage {
                        is_user: true,
                        text: preview,
                        meta: String::new(),
                    });
                    s.messages.push(ChatMessage {
                        is_user: false,
                        text: String::new(),
                        meta: String::from("prefilling..."),
                    });
                    s.phase = sess.phase();
                    s.perf = sess.metrics;
                    s.request_scroll_to_bottom(true);
                    s.notify();
                }
                api_req_seq = api_req_seq.wrapping_add(1);
                let req_id = format_prefix_u64("chatcmpl-cranos-", api_req_seq);
                let created = local_time::unix_or_built();
                let model = String::from(sess.model_name());
                let external_tools = matches!(req.tool_mode, openai::ToolMode::External { .. });
                let stream_ok = if req.stream {
                    if net::begin_api_sse(conn_idx) {
                        let role_ev = openai::format_sse_role_chunk(&req_id, created, &model);
                        net::push_api_sse_chunk(conn_idx, role_ev.as_bytes());
                        true
                    } else {
                        false
                    }
                } else {
                    true
                };
                if stream_ok {
                    let max_stop_hold = compute_sse_max_hold(&req.stop, external_tools);
                    *active_api = Some(ActiveApiStream {
                        conn_idx,
                        req_id,
                        req_seq: api_req_seq,
                        created,
                        model,
                        stream: req.stream,
                        include_usage: req.include_usage,
                        return_token_ids: req.return_token_ids,
                        external_tools,
                        max_stop_hold,
                        stop: req.stop,
                        prompt_tokens,
                        cached_tokens,
                        raw_text: String::new(),
                        emitted_bytes: 0,
                        tool_calls: Vec::new(),
                        sent_tc_count: 0,
                    });
                } else {
                    sess.stop();
                }
            }

            // Refresh UI network summary and enforce active watchdog policy (explicit ESP and/or Slot B trial).
            let now_net = cpu::now_nanos();
            if now_net.saturating_sub(last_net_check_ns) >= 1_000_000_000 {
                last_net_check_ns = now_net;
                let active_watchdog_secs = hw_watchdog::active_timeout_secs();
                if active_watchdog_secs > 0 {
                    watchdog_activity_ns = watchdog_activity_ns.max(net::last_remote_activity_ns());
                    if session.as_ref().is_some_and(LlmSession::is_busy)
                        || active_model_load.is_active()
                    {
                        watchdog_activity_ns = now_net;
                    }
                    let elapsed_s =
                        (now_net.saturating_sub(watchdog_activity_ns) / 1_000_000_000) as u32;
                    match hw_watchdog::check_elapsed(elapsed_s) {
                        cranos_boot_info::watchdog::WatchdogDeadline::Expired => {
                            if !session_end::is_active() {
                                kprintln!(
                                    "[watchdog] {}s unattended timeout expired -> rebooting to default OS",
                                    active_watchdog_secs
                                );
                                hda::stop();
                                let _ = session_end::request(
                                    Goal::Restart { entry: None },
                                    Origin::Watchdog,
                                );
                            }
                            hw_watchdog::pet();
                        }
                        cranos_boot_info::watchdog::WatchdogDeadline::Remaining(left) => {
                            net::set_watchdog_left_s(left);
                            hw_watchdog::pet();
                        }
                        cranos_boot_info::watchdog::WatchdogDeadline::Disabled => {
                            net::set_watchdog_left_s(0);
                            hw_watchdog::pet();
                        }
                    }
                } else {
                    net::set_watchdog_left_s(0);
                    hw_watchdog::pet();
                }
                let cur_net = net::summary_line();
                let link = net::desktop_link();
                let mut s = shared.borrow_mut();
                if s.sys.net_summary != cur_net || s.sys.link != link {
                    s.sys.net_summary = cur_net;
                    s.sys.link = link;
                    s.notify();
                }
            }

            // Detect USB controller completion and hot-plugged / unplugged USB HID devices.
            let cur_usb_ctrls = xhci::controller_count();
            let cur_usb_hids = xhci::hid_device_count();
            if cur_usb_ctrls != last_usb_ctrls || cur_usb_hids != last_usb_hids {
                if cur_usb_hids > last_usb_hids {
                    cursor_moved = true;
                    hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
                }
                last_usb_ctrls = cur_usb_ctrls;
                last_usb_hids = cur_usb_hids;
                let mut s = shared.borrow_mut();
                s.usb_hid_count = cur_usb_hids;
                write_input_summary_into(&mut s.sys.input_summary, cur_usb_ctrls, cur_usb_hids);
                s.notify();
            }
        })();
        self.boot_info = boot_info;
        self.max_seq_len = max_seq_len;
        self.load_ctx = load_ctx;
        self.ui_scale = ui_scale;
        self.logical_w = logical_w;
        self.logical_h = logical_h;
        self.cursor_x = cursor_x;
        self.cursor_y = cursor_y;
        self.cursor_moved = cursor_moved;
        self.last_usb_ctrls = last_usb_ctrls;
        self.last_usb_hids = last_usb_hids;
        self.last_net_check_ns = last_net_check_ns;
        self.watchdog_activity_ns = watchdog_activity_ns;
        self.api_req_seq = api_req_seq;
        self.dark = dark;
        pass.input_triggered_render = input_triggered_render;
    }
}
