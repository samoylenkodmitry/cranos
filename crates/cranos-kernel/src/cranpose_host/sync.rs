//! Declarative `WindowHost` surface synchronization and debug summary formatting for
//! [`WindowRouter`].

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::kernel_cranpose_clip_search_hotpath::{
    WindowDebugSummaryItem, write_window_debug_summary_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{CopyInlineList, StackFmtBuf};
use cranos_ui_host::geometry::{ChromeInsets, MIN_SURFACE_DIM};
use cranpose::WindowFocus;
use cranpose_app_shell::{AppShell, RootId};
use cranpose_core::NodeId;
use cranpose_foundation::PointerSource;
use cranpose_render_common::Renderer;
use cranpose_ui::{Point, Size};

use super::managed::{
    ActiveDrag, ManagedWindow, NEXT_NATIVE_HOST_WINDOW_ID, SyncWindowChanges, approx_pt,
    approx_size, least_dim, sync_surface_screen_origin,
};
use super::router::WindowRouter;

impl WindowRouter {
    /// Reconciles `WindowHost` declarations against `AppShell`'s secondary surfaces.
    pub fn sync_windows<R: Renderer<Error: core::fmt::Debug>, H>(
        &mut self,
        host_ctx: &mut H,
        mut shell_of: impl FnMut(&mut H) -> &mut AppShell<R>,
        mut open_surface: impl FnMut(&mut H, NodeId, (u32, u32), (f32, f32), bool),
        mut close_surface: impl FnMut(&mut H, NodeId),
    ) -> SyncWindowChanges {
        if !self.window_host.has_windows() && self.windows.is_empty() {
            let any_changed = core::mem::take(&mut self.surfaces_dirty);
            return SyncWindowChanges {
                removed: CopyInlineList::new(NodeId(0)),
                transparency_changed: CopyInlineList::new((NodeId(0), false)),
                layout_changed: false,
                any_changed,
            };
        }
        let requests = self.window_host.windows();
        let mut removed = CopyInlineList::<NodeId, 8>::new(NodeId(0));
        let mut transparency_changed = CopyInlineList::<(NodeId, bool), 8>::new((NodeId(0), false));
        let mut layout_changed = false;
        let mut any_changed = core::mem::take(&mut self.surfaces_dirty);

        let mut i = 0;
        while i < self.windows.len() {
            let id = self.windows[i].id;
            if self.window_host.contains(id) {
                i += 1;
                continue;
            }
            let gone = self.windows.remove(i);
            gone.window.set_presented(false);
            if let Some(prev) = gone.prev_damage {
                self.removed_damage.push(prev);
            }
            self.detach_interaction(shell_of(host_ctx), id);
            self.window_host.in_scope(|| close_surface(host_ctx, id));
            removed.push(id);
            layout_changed = true;
            any_changed = true;
            self.z_dirty = true;
        }

        let mut level_changed = false;
        let mut reveal_ids = CopyInlineList::<NodeId, 8>::new(NodeId(0));
        for req in requests {
            let id = req.id();
            if let Some(idx) = self.window_index(id) {
                if req.revision() == self.windows[idx].revision {
                    continue;
                }
                any_changed = true;
                let prev_decor = self.windows[idx].decorations;
                let prev_transparent = self.windows[idx].transparent;
                let prev_level = self.windows[idx].level;
                let prev_vis = self.windows[idx].visible;
                let req_pos = req.requested_position();
                let req_size = req.requested_size();
                let is_dragging = matches!(
                    self.active_drag,
                    Some(ActiveDrag::Move { id: did, .. } | ActiveDrag::Resize { id: did, .. })
                        if did == id
                );

                let win = &mut self.windows[idx];
                win.revision = req.revision();
                let req_title = req.title();
                if win.title != req_title {
                    win.title.clear();
                    win.title.push_str(req_title);
                }
                win.decorations = req.decorations();
                win.transparent = req.transparent();
                win.shadow = req.shadow();
                win.resizable = req.resizable();
                win.visible = req.visible();
                win.level = req.level();
                win.focus = req.focus();
                win.sync_bounds_from_host_window(&req);

                let mut moved = prev_decor != win.decorations;
                if !is_dragging
                    && req_pos != win.last_req_pos
                    && !approx_pt(req_pos, win.host_position)
                    && let Some(p) = req_pos
                {
                    if (p.x - win.outer_x).abs() >= 0.1 || (p.y - win.outer_y).abs() >= 0.1 {
                        win.outer_x = p.x;
                        win.outer_y = p.y;
                        moved = true;
                    }
                    win.host_position = None;
                }
                let mut resized = prev_decor != win.decorations;
                if !is_dragging
                    && req_size != win.last_req_size
                    && !approx_size(req_size, win.host_size)
                {
                    let (cw, ch) = win.clamp_content_size(req_size.width, req_size.height);
                    if (cw - win.content_w).abs() >= 0.25 || (ch - win.content_h).abs() >= 0.25 {
                        win.content_w = cw;
                        win.content_h = ch;
                        resized = true;
                    }
                    win.host_size = None;
                }
                win.last_req_pos = req_pos;
                win.last_req_size = req_size;

                let (cx, cy) = win.content_origin();
                let (cw, ch) = (win.content_w, win.content_h);
                let (now, noh) = win.outer_size();
                let (cw_px, ch_px) = win.content_pixel_size(self.scale);
                let transparent = win.transparent;
                let now_vis = win.visible;
                let level_now = win.level;

                if prev_transparent != transparent {
                    transparency_changed.push((id, transparent));
                }
                if moved || resized {
                    let shell = shell_of(host_ctx);
                    self.window_host.in_scope(|| {
                        if resized {
                            req.set_layout_size(Size::new(cw, ch));
                            req.set_frame_size(Size::new(now, noh));
                        }
                        if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                            surface.set_screen_origin(Some(Point::new(cx, cy)));
                            if resized {
                                surface.set_viewport(cw, ch);
                                surface.set_buffer_size(cw_px, ch_px);
                            }
                        }
                    });
                    layout_changed |= resized;
                }
                self.windows[idx].window = req;
                if prev_level != level_now {
                    level_changed = true;
                }
                if prev_vis && !now_vis {
                    if let Some(prev) = self.windows[idx].prev_damage.take() {
                        self.removed_damage.push(prev);
                    }
                    self.windows[idx].window.set_presented(false);
                    self.windows[idx].presented = false;
                    self.detach_interaction(shell_of(host_ctx), id);
                } else if !prev_vis && now_vis {
                    sync_surface_screen_origin(shell_of(host_ctx), &self.windows[idx]);
                    reveal_ids.push(id);
                }
                if prev_decor != self.windows[idx].decorations {
                    self.z_dirty = true;
                }
                continue;
            }

            any_changed = true;
            let req_size = req.requested_size();
            let req_pos = req.requested_position();
            let (ox, oy) = match req_pos {
                Some(p) if req.is_host_relative() => (
                    p.x.clamp(0.0, (self.screen_w - MIN_SURFACE_DIM).max(0.0)),
                    p.y.clamp(0.0, (self.screen_h - MIN_SURFACE_DIM).max(0.0)),
                ),
                Some(p) => (p.x, p.y),
                None => {
                    let step = (self.cascade_idx % 8) as f32;
                    self.cascade_idx = self.cascade_idx.wrapping_add(1);
                    (80.0 + step * 32.0, self.work_area_top + 18.0 + step * 28.0)
                }
            };
            let least = least_dim(&req);
            let req_title = String::from(req.title());
            let decorations = req.decorations();
            let transparent = req.transparent();
            let shadow = req.shadow();
            let resizable = req.resizable();
            let visible = req.visible();
            let level = req.level();
            let focus = req.focus();
            let revision = req.revision();
            let min_w = req.min_size().map_or(least, |s| s.width.max(least));
            let min_h = req.min_size().map_or(least, |s| s.height.max(least));
            let max_w = req.max_size().map_or(f32::INFINITY, |s| s.width);
            let max_h = req.max_size().map_or(f32::INFINITY, |s| s.height);
            let content_w = req_size.width.max(least).clamp(min_w, max_w.max(min_w));
            let content_h = req_size.height.max(least).clamp(min_h, max_h.max(min_h));
            let (l, t, r, b) = ChromeInsets::for_decorations(decorations).as_tuple();
            let (now, noh) = (content_w + l + r, content_h + t + b);
            let (cx, cy) = (ox + l, oy + t);
            let cw_px = libm::roundf(content_w * self.scale).max(1.0) as u32;
            let ch_px = libm::roundf(content_h * self.scale).max(1.0) as u32;
            self.window_host.in_scope(|| {
                if let Some(state) = req.state()
                    && state.position_non_reactive().is_none()
                {
                    state.set_position(Some(Point::new(ox, oy)));
                }
                req.set_layout_size(Size::new(content_w, content_h));
                req.set_frame_size(Size::new(now, noh));
                open_surface(
                    host_ctx,
                    id,
                    (cw_px, ch_px),
                    (content_w, content_h),
                    transparent,
                );
                if let Some(mut surface) = shell_of(host_ctx).surface(RootId::Window(id)) {
                    surface.set_pointer_source(PointerSource::Mouse);
                    surface.set_screen_origin(Some(Point::new(cx, cy)));
                }
            });
            let managed = ManagedWindow {
                id,
                native_host_id: cranos_runtime::focus_contract::HostWindowId(
                    NEXT_NATIVE_HOST_WINDOW_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed),
                ),
                window: req,
                revision,
                title: req_title,
                decorations,
                transparent,
                shadow,
                resizable,
                visible,
                level,
                focus,
                min_w,
                min_h,
                max_w,
                max_h,
                outer_x: ox,
                outer_y: oy,
                content_w,
                content_h,
                last_req_pos: req_pos.or(Some(Point::new(ox, oy))),
                last_req_size: req_size,
                host_position: Some((ox, oy)),
                host_size: None,
                prev_damage: None,
                prev_active: false,
                presented: false,
            };
            let pos = self.insert_order_index(level);
            self.windows.insert(pos, managed);
            if visible && focus != WindowFocus::Never {
                self.active_root = RootId::Window(id);
                let shell = shell_of(host_ctx);
                self.window_host
                    .in_scope(|| shell.set_active_root(RootId::Window(id)));
            }
            layout_changed = true;
            self.z_dirty = true;
        }

        if level_changed {
            self.sort_by_level();
            self.z_dirty = true;
        }
        for id in reveal_ids {
            self.raise_window(shell_of(host_ctx), id);
        }
        SyncWindowChanges {
            removed,
            transparency_changed,
            layout_changed,
            any_changed,
        }
    }

    pub fn debug_summary(&self) -> String {
        let mut active_buf = StackFmtBuf::<32>::new();
        let mut hovered_buf = StackFmtBuf::<32>::new();
        let mut icon_buf = StackFmtBuf::<32>::new();
        let _ = write!(active_buf, "{:?}", self.active_root);
        let _ = write!(hovered_buf, "{:?}", self.hovered_root);
        let _ = write!(icon_buf, "{:?}", self.pointer_icon);
        let mut out = String::with_capacity(64 + self.windows.len() * 48);
        if self.windows.len() <= 32 {
            let mut items = [WindowDebugSummaryItem {
                title: "",
                outer_x: 0.0,
                outer_y: 0.0,
                content_w: 0.0,
                content_h: 0.0,
                decorations: false,
                visible: false,
            }; 32];
            for (slot, w) in items.iter_mut().zip(self.windows.iter()) {
                *slot = WindowDebugSummaryItem {
                    title: &w.title,
                    outer_x: w.outer_x,
                    outer_y: w.outer_y,
                    content_w: w.content_w,
                    content_h: w.content_h,
                    decorations: w.decorations,
                    visible: w.visible,
                };
            }
            write_window_debug_summary_into(
                &mut out,
                active_buf.as_str(),
                hovered_buf.as_str(),
                icon_buf.as_str(),
                &items[..self.windows.len()],
            );
        } else {
            let mut items = Vec::with_capacity(self.windows.len());
            for w in &self.windows {
                items.push(WindowDebugSummaryItem {
                    title: &w.title,
                    outer_x: w.outer_x,
                    outer_y: w.outer_y,
                    content_w: w.content_w,
                    content_h: w.content_h,
                    decorations: w.decorations,
                    visible: w.visible,
                });
            }
            write_window_debug_summary_into(
                &mut out,
                active_buf.as_str(),
                hovered_buf.as_str(),
                icon_buf.as_str(),
                &items,
            );
        }
        out
    }
}
