use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compositor::SurfaceContentDirty;
use cranos_runtime::quad_compositor::QuadLayerDesc;
use cranpose_app_shell::RootId;
use cranpose_render_wgpu::PresentOutcome;

use crate::nvgpu_ui::PresentStats;

use super::composite::composite_plan_quads;
use super::host::CranposeWgpuHost;
use super::pipelines::QuadCompositorPipelines;
use super::targets::{
    OffscreenTarget, ensure_window_target, extract_wgpu_damage_rect, format_wgpu_render_err,
};

impl CranposeWgpuHost {
    pub fn render_at_nanos(&mut self, now_nanos: Option<u64>, force: bool) -> Result<bool, String> {
        let (width, height) = (self.width_px, self.height_px);
        let explicit_dirty = self.dirty;
        let primary_dirty = self.router.in_scope(|| {
            self.shell.run_pending_tasks();
            match now_nanos {
                Some(ns) => {
                    let _ = self.shell.update_at_frame_time_nanos(ns);
                }
                None => {
                    let _ = self.shell.update();
                }
            }
            let owed = self.shell.take_frame_owed();
            self.dirty |= force || owed || self.shell.needs_redraw();
            self.dirty
        });
        let changed = self.sync_window_surfaces();
        if changed {
            self.router.in_scope(|| {
                let _ = self.shell.update_without_frame();
            });
            let _ = self.sync_window_surfaces();
        }
        let visible = self.router.visible_windows();

        // Single-surface fast path: render directly into the active swapchain slot with zero
        // extra texture allocation or copy overhead when no secondary windows exist.
        if visible.is_empty() && self.primary_target.is_none() {
            if !primary_dirty {
                self.stats.record_zero_damage_skip();
                crate::gpu_compositor::record_wgpu_zero_damage_skip();
                return Ok(false);
            }
            let (tex, tv) = self.target.back();
            let outcome = self
                .router
                .in_scope(|| self.shell.renderer().render(tex, tv, width, height))
                .map_err(format_wgpu_render_err)?;
            match outcome {
                PresentOutcome::Presented => {
                    self.dirty = false;
                    return Ok(true);
                }
                PresentOutcome::Unchanged => {
                    self.dirty = false;
                    if force || explicit_dirty {
                        return Ok(true);
                    }
                    self.stats.record_zero_damage_skip();
                    crate::gpu_compositor::record_wgpu_zero_damage_skip();
                    return Ok(false);
                }
                PresentOutcome::NotRun | PresentOutcome::Cancelled(_) => {
                    return Ok(false);
                }
            }
        }

        // Re-allocate retained offscreen textures cleanly across runtime GPU attach/detach.
        let gpu_active = crate::nvgpu_ui::is_ready();
        if self.pacer.detect_gpu_transition(gpu_active) {
            self.primary_target = None;
            self.win_targets.clear();
            self.quad_pipelines = None;
            self.damage.mark_full_damage();
        }

        // Multi-window retained surface path: render only changed surfaces, then composite
        // strictly the damaged region onto the active swapchain backbuffer.
        let mut primary_created = false;
        if self.primary_target.is_none() {
            self.primary_target = Some(OffscreenTarget::new(
                &self.gpu.device,
                self.format,
                "cranos_primary_surface",
                width,
                height,
            ));
            primary_created = true;
            self.damage.mark_full_damage();
        }
        let need_primary_render = {
            let pt = self.primary_target.as_ref().unwrap();
            primary_dirty || primary_created || !pt.rendered_once
        };
        if need_primary_render {
            let pt = self.primary_target.as_mut().unwrap();
            let outcome = self
                .router
                .in_scope(|| {
                    self.shell
                        .renderer()
                        .render(&pt.texture, &pt.view, width, height)
                })
                .map_err(format_wgpu_render_err)?;
            match outcome {
                PresentOutcome::Presented => {
                    pt.rendered_once = true;
                    self.dirty = false;
                    let dirty_rect = if primary_created || force {
                        None
                    } else {
                        extract_wgpu_damage_rect(
                            self.shell.renderer().last_frame_stats(),
                            width,
                            height,
                        )
                    };
                    self.damage.mark_primary_dirty(dirty_rect);
                }
                PresentOutcome::Unchanged => {
                    self.dirty = false;
                    if primary_created || force {
                        pt.rendered_once = true;
                        self.damage.mark_primary_dirty(None);
                    }
                }
                PresentOutcome::NotRun | PresentOutcome::Cancelled(_) => {}
            }
        }

        self.layer_inputs.clear();
        for win in &visible {
            let (idx, recreated) = ensure_window_target(
                &mut self.win_targets,
                &self.gpu.device,
                self.format,
                win.id,
                win.content_w_px,
                win.content_h_px,
            );
            let (owed, needs_redraw) = self.router.in_scope(|| {
                self.shell
                    .surface(RootId::Window(win.id))
                    .map_or((false, false), |mut s| {
                        (s.take_frame_owed(), s.needs_redraw())
                    })
            });
            let slot = &mut self.win_targets[idx];
            let need_win_render = recreated
                || !slot.target.rendered_once
                || slot.target.force_redraw
                || force
                || owed
                || needs_redraw;
            let mut content_dirty = SurfaceContentDirty::Clean;
            if need_win_render {
                let render_res = self.router.in_scope(|| {
                    let mut surface = self.shell.surface(RootId::Window(win.id))?;
                    let res = surface.renderer().render(
                        &slot.target.texture,
                        &slot.target.view,
                        slot.target.width,
                        slot.target.height,
                    );
                    let stats = surface.renderer().last_frame_stats();
                    Some((res, stats))
                });
                match render_res {
                    Some((Ok(PresentOutcome::Presented), stats)) => {
                        let was_first = recreated
                            || !slot.target.rendered_once
                            || slot.target.force_redraw
                            || force;
                        slot.target.rendered_once = true;
                        slot.target.force_redraw = false;
                        content_dirty = if was_first {
                            SurfaceContentDirty::Full
                        } else {
                            match extract_wgpu_damage_rect(
                                stats,
                                slot.target.width,
                                slot.target.height,
                            ) {
                                Some(r) => SurfaceContentDirty::Rect(r),
                                None => SurfaceContentDirty::Full,
                            }
                        };
                        self.router.mark_presented(win.id);
                    }
                    Some((Ok(PresentOutcome::Unchanged), _)) => {
                        slot.target.force_redraw = false;
                        if !slot.target.rendered_once {
                            slot.target.rendered_once = true;
                            content_dirty = SurfaceContentDirty::Full;
                        }
                        self.router.mark_presented(win.id);
                    }
                    Some((Ok(PresentOutcome::NotRun | PresentOutcome::Cancelled(_)), _))
                    | Some((Err(_), _)) => {
                        slot.target.force_redraw = true;
                    }
                    None => {}
                }
            }
            self.layer_inputs.push(QuadLayerDesc {
                id: win.id.0 as u64,
                dst_x: win.content_x_px,
                dst_y: win.content_y_px,
                width: slot.target.width,
                height: slot.target.height,
                transparent: win.transparent,
                backdrop_margin_px: 0,
                content_dirty,
            });
        }

        let _ = self.damage.sync_layers(&self.layer_inputs);
        if force {
            self.damage.mark_full_damage();
        }
        let back_slot = self.current_back_slot();
        if !self
            .damage
            .plan_quad_frame_into(back_slot, &mut self.plan_scratch)
        {
            self.stats.record_zero_damage_skip();
            crate::gpu_compositor::record_wgpu_zero_damage_skip();
            return Ok(false);
        }

        let (_, back_view) = self.target.back();
        let format = self.format;
        let gpu = &self.gpu;
        let quad = self
            .quad_pipelines
            .get_or_insert_with(|| Box::new(QuadCompositorPipelines::new(&gpu.device, format)));
        let primary_target = self.primary_target.as_mut().unwrap();
        let damaged_px = self.plan_scratch.damaged_pixels();
        let drawn = composite_plan_quads(
            gpu,
            gpu_active,
            quad,
            back_view,
            primary_target,
            &mut self.win_targets,
            &self.plan_scratch,
        )?;
        let layers_composited = self
            .plan_scratch
            .total_layers
            .saturating_sub(self.plan_scratch.culled_layers) as u64;
        self.stats.record_composite_pass(
            gpu_active,
            drawn,
            self.plan_scratch.culled_layers as u64,
            layers_composited,
            damaged_px,
            self.plan_scratch.damage,
        );
        crate::gpu_compositor::record_wgpu_composite(gpu_active, damaged_px, layers_composited);
        self.damage
            .commit_slot_rendered(back_slot, self.plan_scratch.damage_epoch);
        Ok(true)
    }

    pub fn render_frame(&mut self) -> Result<bool, String> {
        self.render_at_nanos(None, false)
    }

    fn flip_paced_tracked(
        &mut self,
        present_gop: bool,
        pace_vsync: bool,
    ) -> Result<Option<PresentStats>, String> {
        let slot = self.current_back_slot();
        let flips_before = self.target.flips();
        let res = self.target.flip_paced(present_gop, pace_vsync)?;
        if self.target.flips() > flips_before {
            self.damage.commit_slot_presented(slot);
        }
        Ok(res)
    }

    pub fn flip(&mut self, present_gop: bool) -> Result<Option<PresentStats>, String> {
        self.flip_paced_tracked(present_gop, false)
    }

    #[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
    pub fn flips(&self) -> u64 {
        self.target.flips()
    }

    #[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
    pub fn readback_front_pixels(&self) -> Vec<u8> {
        self.target.readback_front_pixels()
    }

    pub fn tick(&mut self) -> bool {
        if self.pacer.pending_flip {
            let outcome = self
                .flip_paced_tracked(true, true)
                .map(|opt| opt.map(|ps| ps.skipped_busy))
                .map_err(|_| ());
            return self.pacer.apply_flip_outcome(outcome);
        }
        if let Ok(true) = self.render_frame() {
            let outcome = self
                .flip_paced_tracked(true, true)
                .map(|opt| opt.map(|ps| ps.skipped_busy))
                .map_err(|_| ());
            return self.pacer.apply_flip_outcome(outcome);
        }
        false
    }
}
