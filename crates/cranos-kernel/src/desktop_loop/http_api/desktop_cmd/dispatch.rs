use alloc::string::String;

use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_host::{render_cranpose_frame, repaint_full_cranpose, write_controls_json_into};
use crate::desktop_loop::{DesktopLoop, PassState};
use crate::{desktop, live_window, lock_screen, net, nvgpu_ui, tools};

use super::apps::AppActionOutcome;

impl DesktopLoop {
    pub(in super::super) fn handle_http_desktop(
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
            if !self.dispatch_window_action(act, app_opt, surface, &payload) {
                match self.dispatch_app_action(act, conn_idx, &payload) {
                    AppActionOutcome::Handled => {}
                    AppActionOutcome::Responded => return,
                    AppActionOutcome::Unmatched => {
                        if act.eq_ignore_ascii_case("system_tab") {
                            self.handle_system_tab(&payload);
                        } else if act.eq_ignore_ascii_case("rtx_aurora") {
                            let frame =
                                tools::extract_json_u64(&payload, "frame").unwrap_or(24) as u32;
                            let _ = nvgpu_ui::render_aurora_frame(frame, true);
                            let body = desktop::format_desktop_state_json(&self.shared.borrow());
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                            return;
                        } else if act.eq_ignore_ascii_case("repaint") {
                            let target = self
                                .cover
                                .as_mut()
                                .map_or(&mut self.ui, lock_screen::Cover::host);
                            repaint_full_cranpose(target, &mut self.hw_fb, false);
                            let body = desktop::format_desktop_state_json(&self.shared.borrow());
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                            return;
                        }
                    }
                }
            }
            pass.input_triggered_render = true;
        }
        let body = desktop::format_desktop_state_json(&self.shared.borrow());
        net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
    }

    pub(in super::super) fn handle_http_desktop_controls(&mut self, conn_idx: usize) {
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
