use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::CopyInlineList;
use cranpose_app_shell::{AppShell, RootId};
use cranpose_core::NodeId;
use cranpose_render_common::Renderer;
use cranpose_ui::{Point, Size};

use super::super::managed::{
    ActiveDrag, SyncWindowChanges, approx_pt, approx_size, sync_surface_screen_origin,
};
use super::super::router::WindowRouter;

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
            self.create_managed_window(req, host_ctx, &mut shell_of, &mut open_surface);
            layout_changed = true;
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
}
