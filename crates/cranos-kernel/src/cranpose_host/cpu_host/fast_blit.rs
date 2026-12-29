use cranos_shell::edge;
use cranos_ui_host::compositor::{
    composite_surface_strips_via_hal, paint_window_decorations_via_hal,
};
use cranos_ui_host::geometry::plan_fast_blit_rect;
use cranpose_app_shell::RootId;
use cranpose_render_pixels::PixelRect;

use super::super::hal_adapter::KernelUiHal;
use super::super::managed::{from_host_rect, intersect_rect, to_host_rect};
use super::host::CranposeHost;
use crate::fb;

impl CranposeHost {
    pub(super) fn draw_area(&mut self, hw_fb: &mut fb::Framebuffer, d: PixelRect, scale: f32) {
        let (sw, sh) = (self.width_px, self.height_px);
        let active_root = self.router.active_root;
        let d_host = to_host_rect(d);
        hw_fb.composite_rgba_rect(
            d.x as i32,
            d.y as i32,
            d.width,
            d.height,
            d.x,
            d.y,
            self.primary.width,
            &self.primary.rgba,
            false,
        );

        for win in &self.router.windows {
            if !win.visible {
                continue;
            }
            let Some(wdmg) = win.damage_rect(scale, sw, sh) else {
                continue;
            };
            if intersect_rect(wdmg, d).is_none() {
                continue;
            }
            let ox = libm::roundf(win.outer_x * scale) as i32;
            let oy = libm::roundf(win.outer_y * scale) as i32;
            let (ow_f, oh_f) = win.outer_size();
            let ow = libm::roundf(ow_f * scale) as i32;
            let oh = libm::roundf(oh_f * scale) as i32;
            let cached_surface = self
                .window_surfaces
                .iter()
                .find(|(id, _)| *id == win.id)
                .map(|(_, cached)| cached);
            if win.shadow {
                let strength = edge::strength(active_root == RootId::Window(win.id), win.level);
                let seen = cached_surface
                    .filter(|_| !win.decorations)
                    .map(|cached| cached.seen);
                let (left, top, right, bottom) = seen.unwrap_or((0, 0, ow, oh));
                let body = (ox + left, oy + top, ox + right, oy + bottom);
                self.shade.paint(
                    hw_fb,
                    body,
                    win.corner_px(scale) as i32,
                    wdmg,
                    d,
                    scale,
                    strength,
                );
            }
            let mut hal = KernelUiHal::new(hw_fb);
            if win.decorations {
                let focused = active_root == RootId::Window(win.id);
                paint_window_decorations_via_hal(
                    &mut hal, ox, oy, ow, oh, scale, focused, &win.title, d_host,
                );
            }
            let (cx, cy) = win.content_origin();
            let cx_px = libm::roundf(cx * scale) as i32;
            let cy_px = libm::roundf(cy * scale) as i32;
            let Some(cached) = cached_surface else {
                continue;
            };
            let _ = composite_surface_strips_via_hal(
                &mut hal,
                cx_px,
                cy_px,
                cached.width,
                cached.height,
                cached.corners.radius(),
                win.transparent,
                &cached.rgba,
                d_host,
                sw,
                sh,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fast_blit_window_body_by_state(
        &mut self,
        state: cranpose::WindowState,
        body_top_px: u32,
        frame_w: u32,
        frame_h: u32,
        rgba: &[u8],
        hw_fb: &mut fb::Framebuffer,
        show_cursor: bool,
    ) -> bool {
        if self.hidden
            || (self.router.scale - 1.0).abs() >= 0.001
            || self.needs_initial_paint
            || self.router.z_dirty
            || self.router.active_drag.is_some()
            || !self.router.removed_damage.is_empty()
        {
            return false;
        }
        let expected_bytes = (frame_w as usize)
            .checked_mul(frame_h as usize)
            .and_then(|px| px.checked_mul(4));
        if expected_bytes != Some(rgba.len()) {
            return false;
        }
        let Some(idx) = self.router.windows.iter().position(|w| {
            w.visible
                && w.presented
                && !w.decorations
                && w.window.state() == Some(state)
                && self.router.active_root == RootId::Window(w.id)
        }) else {
            return false;
        };
        let win = &self.router.windows[idx];
        let (cw, ch) = win.content_pixel_size(1.0);
        let (cx, cy) = win.content_origin();
        let cx_px = libm::roundf(cx) as i32;
        let cy_px = libm::roundf(cy) as i32;
        let win_id = win.id;
        let Some(surf_idx) = self
            .window_surfaces
            .iter()
            .position(|(id, _)| *id == win_id)
        else {
            return false;
        };
        if self.window_surfaces[surf_idx].1.width != cw
            || self.window_surfaces[surf_idx].1.height != ch
        {
            return false;
        }
        let corner = self.window_surfaces[surf_idx].1.corners.radius();
        let mut above_rects = [None; 32];
        let mut above_len = 0usize;
        for above in &self.router.windows[idx + 1..] {
            if !above.visible {
                continue;
            }
            if let Some(admg) = above.damage_rect(1.0, self.width_px, self.height_px) {
                if above_len < above_rects.len() {
                    above_rects[above_len] = Some(to_host_rect(admg));
                    above_len += 1;
                } else {
                    return false;
                }
            }
        }
        let Some(fast_clip) = plan_fast_blit_rect(
            cx_px,
            cy_px,
            cw,
            ch,
            body_top_px,
            frame_w,
            frame_h,
            corner,
            self.width_px,
            self.height_px,
            &above_rects[..above_len],
        ) else {
            return false;
        };
        let body_screen = fast_clip.body_screen;
        let cached = &mut self.window_surfaces[surf_idx].1;
        let stride_bytes = (cw as usize) * 4;
        cached.rgba[body_top_px as usize * stride_bytes..].copy_from_slice(rgba);
        let line = cranos_shell::theme::palette().outline;
        cached
            .corners
            .line(&mut cached.rgba, cw, ch, body_top_px..ch, line);
        cached.corners.cut(&mut cached.rgba, cw, ch);
        cached.content_rev = cached.content_rev.wrapping_add(1).max(1);
        cached.copied_from = Some(body_top_px);

        if crate::nvgpu_ui::is_ready()
            && self
                .router
                .windows
                .iter()
                .all(|w| !w.visible || !w.decorations)
        {
            match self.try_present_gpu(hw_fb, false, show_cursor, false) {
                crate::gpu_compositor::GpuComposeOutcome::Presented { .. }
                | crate::gpu_compositor::GpuComposeOutcome::Idle => return true,
                crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {}
            }
        }

        let cached = &self.window_surfaces[surf_idx].1;
        hw_fb.hide_cursor();
        let top = body_top_px.max(corner);
        let copy = |hw_fb: &mut fb::Framebuffer, x: u32, y: u32, w: u32, h: u32| {
            let (dst_x, dst_y) = (cx_px + x as i32, cy_px + y as i32);
            hw_fb.composite_rgba_rect(dst_x, dst_y, w, h, x, y, cw, &cached.rgba, false);
        };
        copy(hw_fb, 0, top, cw, ch - corner - top);
        copy(hw_fb, corner, ch - corner, cw - 2 * corner, corner);
        if body_top_px < corner {
            copy(
                hw_fb,
                corner,
                body_top_px,
                cw - 2 * corner,
                corner - body_top_px,
            );
        }
        for area in fast_clip.corner_redraws.into_iter().flatten() {
            self.draw_area(hw_fb, from_host_rect(area), 1.0);
        }
        hw_fb.flush_shadow_rect(
            body_screen.x,
            body_screen.y,
            body_screen.width,
            body_screen.height,
        );
        if show_cursor || fb::is_live_cursor_active() {
            let (cur_x, cur_y) = fb::live_cursor_pos();
            hw_fb.draw_cursor(cur_x, cur_y);
        }
        true
    }
}
