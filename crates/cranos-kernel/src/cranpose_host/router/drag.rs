use cranos_ui_host::geometry::{clamp_drag_position, compute_resize_drag};
use cranpose::WindowLevel;
use cranpose_app_shell::{AppShell, RootId};
use cranpose_render_common::Renderer;
use cranpose_ui::{Point, Size};

use super::super::managed::{ActiveDrag, sync_surface_screen_origin, to_resize_edge};
use super::state::WindowRouter;

impl WindowRouter {
    fn clamp_drag_position(&self, idx: usize, x: f32, y: f32) -> (f32, f32) {
        let win = &self.windows[idx];
        let (ow, _) = win.outer_size();
        clamp_drag_position(
            x,
            y,
            ow,
            win.decorations,
            win.level == WindowLevel::Normal,
            self.work_area_top,
            self.work_area_bottom,
            self.screen_w,
            self.screen_h,
        )
    }

    pub(super) fn apply_active_drag<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        lx: f32,
        ly: f32,
    ) -> bool {
        let Some(drag) = self.active_drag else {
            return false;
        };
        match drag {
            ActiveDrag::Move {
                id,
                grab_dx,
                grab_dy,
            } => {
                let Some(idx) = self.window_index(id) else {
                    self.active_drag = None;
                    return false;
                };
                let (nx, ny) = self.clamp_drag_position(idx, lx - grab_dx, ly - grab_dy);
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
                self.windows[idx].host_position = Some((nx, ny));
                sync_surface_screen_origin(shell, &self.windows[idx]);
                let hw = &self.windows[idx].window;
                self.window_host.in_scope(|| hw.notify_moved(nx, ny));
                true
            }
            ActiveDrag::Resize {
                id,
                dir,
                start_x,
                start_y,
                orig_outer_x,
                orig_outer_y,
                orig_content_w,
                orig_content_h,
            } => {
                let Some(idx) = self.window_index(id) else {
                    self.active_drag = None;
                    return false;
                };
                let win = &self.windows[idx];
                let resized = compute_resize_drag(
                    to_resize_edge(dir),
                    lx - start_x,
                    ly - start_y,
                    orig_outer_x,
                    orig_outer_y,
                    orig_content_w,
                    orig_content_h,
                    win.min_w,
                    win.max_w,
                    win.min_h,
                    win.max_h,
                );
                let (ncw, nch) = (resized.content_w, resized.content_h);
                let (nx, ny) = self.clamp_drag_position(idx, resized.outer_x, resized.outer_y);
                let moved = (nx - self.windows[idx].outer_x).abs() >= 0.1
                    || (ny - self.windows[idx].outer_y).abs() >= 0.1;
                self.windows[idx].outer_x = nx;
                self.windows[idx].outer_y = ny;
                self.windows[idx].content_w = ncw;
                self.windows[idx].content_h = nch;
                self.windows[idx].host_position = Some((nx, ny));
                self.windows[idx].host_size = Some((ncw, nch));
                let (now, noh) = self.windows[idx].outer_size();
                let (cw_px, ch_px) = self.windows[idx].content_pixel_size(self.scale);
                let (cx, cy) = self.windows[idx].content_origin();
                self.surfaces_dirty = true;
                let hw = &self.windows[idx].window;
                self.window_host.in_scope(|| {
                    hw.set_frame_size(Size::new(now, noh));
                    if moved {
                        hw.notify_moved(nx, ny);
                    }
                    hw.notify_resized(ncw, nch);
                    if let Some(mut surface) = shell.surface(RootId::Window(id)) {
                        surface.set_screen_origin(Some(Point::new(cx, cy)));
                        surface.set_viewport(ncw, nch);
                        surface.set_buffer_size(cw_px, ch_px);
                    }
                });
                true
            }
        }
    }
}
