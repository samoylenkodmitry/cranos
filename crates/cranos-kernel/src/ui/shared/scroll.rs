use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    ui_chat_pinned_to_bottom, ui_scroll_moved, ui_scroll_needs_advance,
};
use cranpose::prelude::ScrollState;

use crate::desktop::AppId;

use super::state::UiShared;

impl UiShared {
    pub fn active_scroll(&self) -> Option<ScrollState> {
        let id = self.desktop.focused().unwrap_or(AppId::Chat);
        self.win_scrolls[id.index()]
    }

    pub fn request_scroll_to_bottom(&mut self, force: bool) {
        if force {
            self.pin_to_bottom = true;
            self.auto_scroll_requested = true;
        } else if self.pin_to_bottom {
            self.auto_scroll_requested = true;
        }
    }

    pub fn scroll_app_by(&mut self, id: AppId, delta: f32) -> bool {
        if id == AppId::Files {
            return match (
                self.files.reading,
                self.files_preview_scroll,
                self.files_list_scroll,
            ) {
                (true, Some(text), _) => ui_scroll_moved(text.dispatch_raw_delta(delta)),
                (false, _, Some(list)) => ui_scroll_moved(list.dispatch_scroll_delta(-delta)),
                _ => false,
            };
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            let moved = ui_scroll_moved(st.dispatch_raw_delta(delta));
            if id == AppId::Chat {
                let val = st.value_non_reactive();
                let max = st.max_value();
                self.pin_to_bottom = ui_chat_pinned_to_bottom(val, max);
            }
            return moved;
        }
        false
    }

    pub fn scroll_by(&mut self, delta: f32) -> bool {
        let id = self.desktop.focused().unwrap_or(AppId::Chat);
        self.scroll_app_by(id, delta)
    }

    pub fn scroll_to_end(&mut self) -> bool {
        if let Some(st) = self.win_scrolls[AppId::Chat.index()] {
            let max = st.max_value();
            let cur = st.value_non_reactive();
            self.pin_to_bottom = true;
            if ui_scroll_needs_advance(cur, max) {
                st.scroll_to(max);
                return true;
            }
        }
        false
    }

    pub fn scroll_app_to_end(&mut self, id: AppId) {
        if id == AppId::Files {
            self.scroll_app_by(id, 1.0e6);
            return;
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            let max = st.max_value();
            st.scroll_to(max);
        }
    }

    pub fn scroll_app_to_top(&mut self, id: AppId) {
        if id == AppId::Files {
            if let Some(list) = self.files_list_scroll {
                list.scroll_to_item(0, 0.0);
            }
            if let Some(text) = self.files_preview_scroll {
                text.scroll_to(0.0);
            }
            return;
        }
        if let Some(st) = self.win_scrolls[id.index()] {
            st.scroll_to(0.0);
        }
    }

    pub fn scroll_to_top(&mut self) -> bool {
        if self.desktop.is_focused(AppId::Files) {
            self.scroll_app_to_top(AppId::Files);
            return true;
        }
        if let Some(st) = self.active_scroll() {
            let cur = st.value_non_reactive();
            if cur > 0.5 {
                st.scroll_to(0.0);
                return true;
            }
        }
        false
    }
}
