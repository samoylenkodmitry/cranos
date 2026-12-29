use cranos_shell::edge;
use cranos_ui_host::compositor::flush_cpu_frame_via_hal;
use cranos_ui_host::hal::CranosHal;
use cranpose_app_shell::RootId;
use cranpose_render_pixels::PixelRect;

use super::super::gpu_layers::LayerBuf;
use super::super::hal_adapter::KernelUiHal;
use super::super::managed::{clip_rect, to_host_rect, union_rect};
use super::host::CranposeHost;
use crate::fb;

impl CranposeHost {
    pub(super) fn try_present_gpu(
        &mut self,
        hw_fb: &mut fb::Framebuffer,
        force_full: bool,
        show_cursor: bool,
        pace_vsync: bool,
    ) -> crate::gpu_compositor::GpuComposeOutcome {
        let scale = self.router.scale;
        let active_root = self.router.active_root;
        let mut focused_host_id = None;
        self.gpu_shadows
            .sync(&self.router.windows, &self.window_surfaces, scale);
        let mut layers = LayerBuf::with_capacity(self.router.windows.len() * 5);
        for win in &self.router.windows {
            let Some((_, cached)) = self.window_surfaces.iter().find(|(id, _)| *id == win.id)
            else {
                continue;
            };
            let host_id = win
                .window
                .state()
                .and_then(crate::live_window::v2_host_id_for_state)
                .unwrap_or(win.native_host_id);
            if win.visible && active_root == RootId::Window(win.id) {
                focused_host_id = Some(host_id);
            }
            let (cx, cy) = win.content_origin();
            let strength = edge::strength(active_root == RootId::Window(win.id), win.level);
            self.gpu_shadows
                .push(win, scale, strength as u8, &mut layers);
            layers.push(crate::gpu_compositor::DesktopLayerInput {
                host_id,
                node_id: win.native_host_id.0,
                dst_x: libm::roundf(cx * scale) as i32,
                dst_y: libm::roundf(cy * scale) as i32,
                width: cached.width,
                height: cached.height,
                content_rev: cached.content_rev,
                visible: win.visible,
                translucent: win.transparent || cached.corners.radius() > 0,
                opacity: 255,
                backdrop_blur_radius: 0,
                rgba: &cached.rgba,
            });
        }
        let had_cursor = show_cursor || fb::is_live_cursor_active();
        if had_cursor {
            hw_fb.hide_cursor();
        }
        let outcome = crate::gpu_compositor::compose_and_present(
            self.width_px,
            self.height_px,
            &self.primary.rgba,
            self.primary.content_rev,
            layers.as_slice(),
            focused_host_id,
            force_full,
            pace_vsync,
        );
        match outcome {
            crate::gpu_compositor::GpuComposeOutcome::Presented {
                skipped_busy: false,
            } => {
                self.windows_shown();
                if had_cursor {
                    let (cx, cy) = fb::live_cursor_pos();
                    hw_fb.draw_cursor_direct(cx, cy, false);
                }
            }
            crate::gpu_compositor::GpuComposeOutcome::Presented { skipped_busy: true }
            | crate::gpu_compositor::GpuComposeOutcome::Idle => {
                if had_cursor {
                    let (cx, cy) = fb::live_cursor_pos();
                    hw_fb.draw_cursor_direct(cx, cy, false);
                }
            }
            crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {}
        }
        outcome
    }

    pub fn tick_and_present(
        &mut self,
        now_nanos: u64,
        hw_fb: &mut fb::Framebuffer,
        force_full: bool,
        show_cursor: bool,
    ) -> bool {
        if self.hidden {
            return false;
        }
        let frame_t0 = crate::cpu::now_nanos();
        let painted = self.tick_and_present_inner(now_nanos, hw_fb, force_full, show_cursor);
        if painted {
            crate::gpu_compositor::record_ui_frame_us(
                crate::cpu::now_nanos().saturating_sub(frame_t0) / 1000,
            );
        }
        painted
    }

    fn windows_shown(&self) {
        crate::native::shown(
            self.router
                .windows
                .iter()
                .filter(|win| win.visible)
                .filter_map(|win| win.window.state()),
        );
    }

    fn tick_and_present_inner(
        &mut self,
        now_nanos: u64,
        hw_fb: &mut fb::Framebuffer,
        force_full: bool,
        show_cursor: bool,
    ) -> bool {
        self.router.in_scope(|| {
            self.shell.run_pending_tasks();
            let _ = self.shell.update_at_frame_time_nanos(now_nanos);
        });
        if self.sync_window_surfaces() {
            self.router.in_scope(|| {
                let _ = self.shell.update_without_frame();
            });
            let _ = self.sync_window_surfaces();
        }

        let scale = self.router.scale;
        let (sw, sh) = (self.width_px, self.height_px);
        let mut damage = if force_full || self.needs_initial_paint {
            self.needs_initial_paint = false;
            Some(PixelRect {
                x: 0,
                y: 0,
                width: sw,
                height: sh,
            })
        } else {
            None
        };

        for gone in self.router.removed_damage.drain(..) {
            damage = union_rect(damage, gone);
        }

        let primary = &mut self.primary;
        let areas = &mut self.areas_scratch;
        if let Some(p_dirty) = self
            .shell
            .primary()
            .with_renderer(|r| primary.update_from_renderer(r, scale, areas))
        {
            damage = union_rect(damage, p_dirty);
        }

        let z_dirty = core::mem::take(&mut self.router.z_dirty);
        let active_root = self.router.active_root;
        for win in &mut self.router.windows {
            if !win.visible {
                continue;
            }
            let cur_dmg = win.damage_rect(scale, sw, sh);
            let active = active_root == RootId::Window(win.id);
            let faded = win.shadow && win.prev_active != active;
            win.prev_active = active;
            if win.prev_damage != cur_dmg || z_dirty || faded {
                if let Some(prev) = win.prev_damage {
                    damage = union_rect(damage, prev);
                }
                if let Some(cur) = cur_dmg {
                    damage = union_rect(damage, cur);
                }
                win.prev_damage = cur_dmg;
            }
            let (cw_px, ch_px) = win.content_pixel_size(scale);
            let Some((_, cached)) = self
                .window_surfaces
                .iter_mut()
                .find(|(id, _)| *id == win.id)
            else {
                continue;
            };
            let resized = cached.ensure_size(cw_px, ch_px);
            let w_dirty = self
                .shell
                .surface(RootId::Window(win.id))
                .and_then(|mut s| {
                    s.with_renderer(|r| cached.update_from_renderer(r, scale, areas))
                });
            let (cx, cy) = win.content_origin();
            let cx_px = libm::roundf(cx * scale) as i32;
            let cy_px = libm::roundf(cy * scale) as i32;
            let moved =
                (resized || w_dirty.is_some()) && win.shadow && cached.find_edge(win.transparent);
            if resized || moved {
                if let Some(cur) = cur_dmg {
                    damage = union_rect(damage, cur);
                }
            } else if let Some(wd) = w_dirty
                && let Some(screen_wd) = clip_rect(
                    cx_px + wd.x as i32,
                    cy_px + wd.y as i32,
                    cx_px + (wd.x + wd.width) as i32,
                    cy_px + (wd.y + wd.height) as i32,
                    sw,
                    sh,
                )
            {
                damage = union_rect(damage, screen_wd);
            }
            if !win.presented {
                win.window.set_presented(true);
                win.presented = true;
            }
        }

        let gpu_retry = crate::gpu_compositor::has_pending_retry();
        let cpu_takeover_pending =
            crate::gpu_compositor::needs_cpu_full_redraw() && !crate::gpu_compositor::prefers_gpu();
        if damage.is_none() && !gpu_retry && !cpu_takeover_pending {
            self.windows_shown();
            return false;
        }

        if crate::nvgpu_ui::is_ready()
            && self
                .router
                .windows
                .iter()
                .all(|w| !w.visible || !w.decorations)
        {
            match self.try_present_gpu(hw_fb, force_full, show_cursor, false) {
                crate::gpu_compositor::GpuComposeOutcome::Presented { skipped_busy } => {
                    return !skipped_busy;
                }
                crate::gpu_compositor::GpuComposeOutcome::Idle => return false,
                crate::gpu_compositor::GpuComposeOutcome::UseCpuFallback => {}
            }
        }

        let cpu_takeover_full = crate::gpu_compositor::take_cpu_full_redraw_needed();
        let Some(d) = (if cpu_takeover_full {
            Some(PixelRect {
                x: 0,
                y: 0,
                width: sw,
                height: sh,
            })
        } else {
            damage
        }) else {
            return false;
        };
        let d_host = to_host_rect(d);
        let cpu_t0 = {
            let mut hal = KernelUiHal::new(hw_fb);
            let t0 = hal.now_nanos();
            hal.count_cpu_redrawn_px(d_host.area_px());
            hal.hide_cursor();
            t0
        };
        self.draw_area(hw_fb, d, scale);
        self.windows_shown();
        let mut hal = KernelUiHal::new(hw_fb);
        flush_cpu_frame_via_hal(&mut hal, d_host, cpu_t0, show_cursor);
        true
    }
}
