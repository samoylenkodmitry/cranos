use alloc::vec::Vec;

use cranos_ui_host::desktop::{
    AppId, InputTarget, LayoutMode, MIN_WIN_H, MIN_WIN_W, SnapZone, TITLE_BAR_H, WinRect,
    compute_visible_rects_into, detect_snap_zone, sync_floating_move, sync_floating_resize,
};

use super::state::DesktopState;

impl DesktopState {
    /// Opens the window of a built-in app and brings it to the front. The last used guest can have
    /// windows of its own. The common window of the guests stays as it is then, and the result is
    /// `false`.
    pub fn open_or_focus(&mut self, id: AppId) -> bool {
        if id == AppId::Guest && crate::live_window::last_guest_has_own_windows() {
            self.close_popovers();
            return false;
        }
        self.bring_to_front(id);
        true
    }

    /// Opens the window of a built-in app, whatever the guests show.
    pub fn bring_to_front(&mut self, id: AppId) {
        let cur_ws = self.active_ws;
        let was_open = self.windows[id.index()].open;
        if !was_open {
            self.next_open_gen = self.next_open_gen.wrapping_add(1).max(1);
            let open_gen = self.next_open_gen;
            let w = &mut self.windows[id.index()];
            w.workspace = cur_ws;
            w.open_gen = open_gen;
        } else {
            let win_ws = self.windows[id.index()].workspace;
            if win_ws != cur_ws {
                self.active_ws = win_ws;
                self.layout = self.ws_layouts[self.active_ws as usize];
            }
        }
        let w = &mut self.windows[id.index()];
        w.open = true;
        w.minimized = false;
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.bump_focus_gen();
        self.active_input = id.default_input();
        if self.layout == LayoutMode::Tiled {
            self.layout_rev = self.layout_rev.wrapping_add(1);
        }
        self.close_popovers();
    }

    pub fn close(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        w.open = false;
        w.open_gen = 0;
        w.minimized = false;
        w.maximized = false;
        self.z_order.retain(|&x| x != id);
        self.bump_focus_gen();
        if self.layout == LayoutMode::Tiled {
            self.layout_rev = self.layout_rev.wrapping_add(1);
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn minimize(&mut self, id: AppId) {
        let w = &mut self.windows[id.index()];
        if w.open {
            w.minimized = true;
            self.bump_focus_gen();
            if self.layout == LayoutMode::Tiled {
                self.layout_rev = self.layout_rev.wrapping_add(1);
            }
        }
        self.active_input = self
            .focused()
            .map(AppId::default_input)
            .unwrap_or(InputTarget::None);
    }

    pub fn minimize_all(&mut self) {
        let ws = self.active_ws;
        for w in &mut self.windows {
            if w.open && w.workspace == ws {
                w.minimized = true;
            }
        }
        self.active_input = InputTarget::None;
        self.close_popovers();
    }

    pub fn toggle_maximize(&mut self, id: AppId) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let w = &mut self.windows[id.index()];
        if !w.open {
            return;
        }
        w.minimized = false;
        if w.maximized {
            w.rect = w.saved_rect;
            w.maximized = false;
        } else {
            w.saved_rect = w.rect;
            w.rect = SnapZone::Maximize.rect_for(ws_w, ws_h);
            w.maximized = true;
        }
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.bump_focus_gen();
        self.active_input = id.default_input();
    }

    pub fn set_rect(&mut self, id: AppId, x: f32, y: f32, w: f32, h: f32) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        let rw = w.clamp(MIN_WIN_W, ws_w);
        let rh = h.clamp(MIN_WIN_H, ws_h);
        let win = &mut self.windows[id.index()];
        win.maximized = false;
        win.rect = WinRect {
            x: x.clamp(0.0, (ws_w - 80.0).max(0.0)),
            y: y.clamp(0.0, (ws_h - TITLE_BAR_H).max(0.0)),
            w: rw,
            h: rh,
        };
        self.layout_rev = self.layout_rev.wrapping_add(1);
    }

    pub fn snap_window(&mut self, id: AppId, zone: SnapZone) {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        self.layout = LayoutMode::Floating;
        self.ws_layouts[self.active_ws as usize] = LayoutMode::Floating;
        let was_open = self.windows[id.index()].open;
        if !was_open {
            self.next_open_gen = self.next_open_gen.wrapping_add(1).max(1);
            let open_gen = self.next_open_gen;
            let w = &mut self.windows[id.index()];
            w.open = true;
            w.open_gen = open_gen;
            w.workspace = self.active_ws;
        }
        let w = &mut self.windows[id.index()];
        w.minimized = false;
        if !w.maximized {
            w.saved_rect = w.rect;
        }
        w.maximized = zone == SnapZone::Maximize;
        w.rect = zone.rect_for(ws_w, ws_h);
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.z_order.retain(|&x| x != id);
        self.z_order.push(id);
        self.bump_focus_gen();
        self.active_input = id.default_input();
        self.close_popovers();
    }

    pub fn toggle_layout(&mut self) {
        self.set_layout(match self.layout {
            LayoutMode::Floating => LayoutMode::Tiled,
            LayoutMode::Tiled => LayoutMode::Floating,
        });
    }

    /// Each window takes the place given by the layout.
    pub fn set_layout(&mut self, layout: LayoutMode) {
        self.layout = layout;
        self.ws_layouts[self.active_ws as usize] = layout;
        self.layout_rev = self.layout_rev.wrapping_add(1);
        self.snap_preview = None;
        self.close_popovers();
    }

    /// Computes effective workspace-local rectangles `(AppId, WinRect)` in back-to-front paint
    /// order directly into `out` with zero temporary heap allocations.
    pub fn visible_rects_into(&self, out: &mut Vec<(AppId, WinRect)>) {
        compute_visible_rects_into(
            &self.windows,
            &self.z_order,
            self.active_ws,
            self.layout,
            self.workspace_w(),
            self.workspace_h(),
            out,
        );
    }

    /// Computes effective workspace-local rectangles `(AppId, WinRect)` in back-to-front paint order.
    pub fn visible_rects(&self) -> Vec<(AppId, WinRect)> {
        let mut out = Vec::with_capacity(self.z_order.len());
        self.visible_rects_into(&mut out);
        out
    }

    pub fn focus_and_dismiss_popovers(&mut self, id: AppId) -> bool {
        let had_popover = self.has_popover();
        if had_popover {
            self.close_popovers();
        }
        let focused = if self.is_visible(id) && !self.is_focused(id) {
            self.z_order.retain(|&x| x != id);
            self.z_order.push(id);
            self.active_input = id.default_input();
            true
        } else {
            false
        };
        had_popover || focused
    }

    pub fn sync_window_moved(&mut self, id: AppId, screen_x: f32, screen_y: f32) -> bool {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        sync_floating_move(
            &mut self.windows[id.index()],
            self.layout,
            ws_w,
            ws_h,
            screen_x,
            screen_y,
        )
    }

    pub fn sync_window_resized(&mut self, id: AppId, width: f32, height: f32) -> bool {
        let ws_w = self.workspace_w();
        let ws_h = self.workspace_h();
        sync_floating_resize(
            &mut self.windows[id.index()],
            self.layout,
            ws_w,
            ws_h,
            width,
            height,
        )
    }

    pub fn snap_zone_for(&self, sx: f32, sy: f32) -> Option<SnapZone> {
        detect_snap_zone(self.workspace_w(), self.workspace_h(), sx, sy)
    }
}
