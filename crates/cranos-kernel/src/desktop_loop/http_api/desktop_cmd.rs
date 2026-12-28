use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::write_json_err_strict_into;
use cranos_runtime::kernel_lib_spine_hotpath::join3;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_host::{render_cranpose_frame, repaint_full_cranpose, write_controls_json_into};
use crate::desktop_nav::{
    open_builtin_window, open_containers, raise_builtin_window, refresh_app_open_state,
};
use crate::ui::UiAction;
use crate::{
    cpu, desktop, file_ops, gpu_bridge, live_window, lock_screen, net, nvgpu_ui, system_ui, tools,
    ui, vr_host,
};

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn handle_http_desktop(
        &mut self,
        pass: &mut PassState,
        conn_idx: usize,
        payload: String,
    ) {
        if !payload.trim().is_empty() {
            let act_cow = extract_json_str_cow(&payload, "action");
            let act = act_cow.as_deref().unwrap_or("");
            let app_opt =
                extract_json_str_cow(&payload, "app").and_then(|a| desktop::AppId::parse(&a));
            let surface = tools::extract_json_u64(&payload, "surface_id").unwrap_or(0);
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
                return;
            }
            if act.eq_ignore_ascii_case("open") || act.eq_ignore_ascii_case("focus") {
                if let Some(id) = app_opt {
                    refresh_app_open_state(&self.shared, id);
                    if id == desktop::AppId::Guest && surface == 0 {
                        open_containers(&mut self.ui, &self.shared);
                    } else {
                        open_builtin_window(&mut self.ui, &self.shared, id);
                    }
                    let mut s = self.shared.borrow_mut();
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
            } else if act.eq_ignore_ascii_case("close") || act.eq_ignore_ascii_case("quit") {
                if let Some(id) = app_opt {
                    let close = if act.eq_ignore_ascii_case("quit") {
                        live_window::quit
                    } else {
                        live_window::close
                    };
                    let mut s = self.shared.borrow_mut();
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
                    let mut s = self.shared.borrow_mut();
                    s.desktop.minimize(id);
                    s.notify();
                }
            } else if act.eq_ignore_ascii_case("maximize") {
                if let Some(id) = app_opt {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.toggle_maximize(id);
                    s.notify();
                }
            } else if act.eq_ignore_ascii_case("minimize_all") {
                let mut s = self.shared.borrow_mut();
                live_window::minimize_v2_windows(None);
                s.desktop.minimize_all();
                s.notify();
            } else if act.eq_ignore_ascii_case("tile") {
                let mut s = self.shared.borrow_mut();
                s.desktop.set_layout(desktop::LayoutMode::Tiled);
                s.notify();
            } else if act.eq_ignore_ascii_case("float") {
                let mut s = self.shared.borrow_mut();
                s.desktop.set_layout(desktop::LayoutMode::Floating);
                s.notify();
            } else if act.eq_ignore_ascii_case("snap") {
                if let Some(id) = app_opt
                    && let Some(zone) = extract_json_str_cow(&payload, "zone")
                        .and_then(|z| desktop::SnapZone::parse(&z))
                {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.snap_window(id, zone);
                    s.desktop
                        .show_toast(join3(id.name(), ": ", zone.label()), cpu::now_nanos());
                    s.notify();
                }
            } else if act.eq_ignore_ascii_case("workspace") {
                if let Some(id) = tools::extract_json_u64(&payload, "id") {
                    let ws = id.saturating_sub(1).min(1) as u8;
                    let mut s = self.shared.borrow_mut();
                    s.desktop.switch_workspace(ws);
                    s.notify();
                }
            } else if act.eq_ignore_ascii_case("move_ws") {
                if let (Some(id), Some(ws_num)) = (app_opt, tools::extract_json_u64(&payload, "id"))
                {
                    let ws = ws_num.saturating_sub(1).min(1) as u8;
                    let mut s = self.shared.borrow_mut();
                    s.desktop.move_to_workspace(id, ws);
                    s.notify();
                }
            } else if act.eq_ignore_ascii_case("context_menu") {
                let x = tools::extract_json_u64(&payload, "x").unwrap_or(180) as f32;
                let y = tools::extract_json_u64(&payload, "y").unwrap_or(140) as f32;
                let mut s = self.shared.borrow_mut();
                s.desktop.open_context_menu(x, y);
                s.notify();
            } else if act.eq_ignore_ascii_case("launcher") {
                let mut s = self.shared.borrow_mut();
                s.desktop.toggle_launcher();
                s.notify();
            } else if act.eq_ignore_ascii_case("power_menu") {
                let mut s = self.shared.borrow_mut();
                let next = !s.desktop.power_menu_open;
                s.desktop.close_popovers();
                s.desktop.power_menu_open = next;
                s.notify();
            } else if act.eq_ignore_ascii_case("kiwix_search") {
                let q = tools::extract_json_str(&payload, "query").unwrap_or_default();
                let arch = tools::extract_json_str(&payload, "archive");
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Kiwix);
                if let Some(a) = arch {
                    s.kiwix.selected_archive = a;
                }
                s.kiwix.query = q;
                s.actions.push(UiAction::KiwixSearch);
                s.notify();
            } else if act.eq_ignore_ascii_case("kiwix_open") {
                let arch = tools::extract_json_str(&payload, "archive").unwrap_or_default();
                let path = tools::extract_json_str(&payload, "path").unwrap_or_default();
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Kiwix);
                s.actions.push(UiAction::KiwixOpen {
                    archive: arch,
                    path,
                    offset: 0,
                });
                s.notify();
            } else if act.eq_ignore_ascii_case("terminal") {
                let cmd = tools::extract_json_str(&payload, "cmd").unwrap_or_default();
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Terminal);
                s.actions.push(UiAction::TerminalExec(cmd));
                s.notify();
            } else if act.eq_ignore_ascii_case("files_cd") {
                let path = tools::extract_json_str(&payload, "path")
                    .unwrap_or_else(|| String::from("vol0:/"));
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Files);
                s.actions.push(UiAction::FilesNavigate(path));
                s.notify();
            } else if act.eq_ignore_ascii_case("files_change") {
                match file_ops::api(&payload) {
                    Ok(body) => {
                        self.http_resp_scratch.clear();
                        self.http_resp_scratch.reserve(body.len() + 1);
                        self.http_resp_scratch.push_str(&body);
                        self.http_resp_scratch.push('\n');
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            self.http_resp_scratch.as_bytes(),
                        );
                    }
                    Err(why) => {
                        write_json_err_strict_into(&mut self.http_resp_scratch, &why);
                        net::finish_http_response(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            self.http_resp_scratch.as_bytes(),
                        );
                    }
                }
                return;
            } else if act.eq_ignore_ascii_case("editor_open") {
                let name = tools::extract_json_str(&payload, "name")
                    .unwrap_or_else(|| String::from("scratch.cs"));
                let code = tools::extract_json_str(&payload, "code").unwrap_or_default();
                let is_asm = payload.contains("\"asm\":true")
                    || payload.contains("\"asm\": true")
                    || name.ends_with(".asm")
                    || name.ends_with(".s");
                let mut s = self.shared.borrow_mut();
                s.actions
                    .push(UiAction::OpenSnippetInEditor { name, code, is_asm });
                s.notify();
            } else if act.eq_ignore_ascii_case("editor_save") {
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Editor);
                s.actions.push(UiAction::EditorSave);
                s.notify();
            } else if act.eq_ignore_ascii_case("editor_run") {
                let mut s = self.shared.borrow_mut();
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
                } else if tab_s.eq_ignore_ascii_case("audio") || tab_s.eq_ignore_ascii_case("sound")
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
                let disp_bundle = (tab == system_ui::SystemTab::Displays).then(|| {
                    (
                        gpu_bridge::display_outputs_snapshot().map(Rc::new),
                        Rc::new(vr_host::virtual_displays_summary()),
                    )
                });
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Triage);
                s.system_tab = tab;
                if tab == system_ui::SystemTab::Triage && s.triage_report.is_empty() {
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
                            s.desktop.active_input = desktop::InputTarget::WifiPassphrase;
                        }
                        _ => {}
                    }
                } else if matches!(
                    s.desktop.active_input,
                    desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase
                ) {
                    s.desktop.active_input = desktop::InputTarget::None;
                }
                let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Triage);
                s.notify();
            } else if act.eq_ignore_ascii_case("rtx_aurora") {
                let frame = tools::extract_json_u64(&payload, "frame").unwrap_or(24) as u32;
                let _ = nvgpu_ui::render_aurora_frame(frame, true);
                let body = desktop::format_desktop_state_json(&self.shared.borrow());
                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                return;
            } else if act.eq_ignore_ascii_case("repaint") {
                let target = self
                    .cover
                    .as_mut()
                    .map_or(&mut self.ui, lock_screen::Cover::host);
                repaint_full_cranpose(target, &mut self.hw_fb, false);
                let body = desktop::format_desktop_state_json(&self.shared.borrow());
                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                return;
            }
            pass.input_triggered_render = true;
        }
        let body = desktop::format_desktop_state_json(&self.shared.borrow());
        net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
    }

    pub(super) fn handle_http_desktop_controls(&mut self, conn_idx: usize) {
        // List what is on the screen, not what the last request changed.
        let ui = self
            .cover
            .as_mut()
            .map_or(&mut self.ui, lock_screen::Cover::host);
        render_cranpose_frame(ui, &mut self.hw_fb, self.cursor_moved);
        write_controls_json_into(&mut self.http_resp_scratch, &ui.controls());
        net::finish_http_response(
            conn_idx,
            "200 OK",
            "application/json",
            self.http_resp_scratch.as_bytes(),
        );
    }
}
