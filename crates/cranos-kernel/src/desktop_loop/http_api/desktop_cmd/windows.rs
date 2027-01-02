use cranos_runtime::kernel_lib_spine_hotpath::join3;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_loop::DesktopLoop;
use crate::desktop_nav::{open_builtin_window, open_containers, refresh_app_open_state};
use crate::{cpu, desktop, live_window, tools};

impl DesktopLoop {
    pub(super) fn dispatch_window_action(
        &mut self,
        act: &str,
        app_opt: Option<desktop::AppId>,
        surface: u64,
        payload: &str,
    ) -> bool {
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
                    tools::extract_json_u64(payload, "x"),
                    tools::extract_json_u64(payload, "y"),
                    tools::extract_json_u64(payload, "w"),
                    tools::extract_json_u64(payload, "h"),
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
                && let Some(zone) =
                    extract_json_str_cow(payload, "zone").and_then(|z| desktop::SnapZone::parse(&z))
            {
                let mut s = self.shared.borrow_mut();
                s.desktop.snap_window(id, zone);
                s.desktop
                    .show_toast(join3(id.name(), ": ", zone.label()), cpu::now_nanos());
                s.notify();
            }
        } else if act.eq_ignore_ascii_case("workspace") {
            if let Some(id) = tools::extract_json_u64(payload, "id") {
                let ws = id.saturating_sub(1).min(1) as u8;
                let mut s = self.shared.borrow_mut();
                s.desktop.switch_workspace(ws);
                s.notify();
            }
        } else if act.eq_ignore_ascii_case("move_ws") {
            if let (Some(id), Some(ws_num)) = (app_opt, tools::extract_json_u64(payload, "id")) {
                let ws = ws_num.saturating_sub(1).min(1) as u8;
                let mut s = self.shared.borrow_mut();
                s.desktop.move_to_workspace(id, ws);
                s.notify();
            }
        } else if act.eq_ignore_ascii_case("context_menu") {
            let x = tools::extract_json_u64(payload, "x").unwrap_or(180) as f32;
            let y = tools::extract_json_u64(payload, "y").unwrap_or(140) as f32;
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
        } else {
            return false;
        }
        true
    }
}
