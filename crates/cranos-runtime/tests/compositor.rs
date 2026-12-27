use std::collections::HashMap;

use cranos_runtime::compositor::{
    CompositorScene, FrameSubmission, PixelRect, SWAPCHAIN_SLOTS, SurfaceContentDirty,
    SurfaceDamageTracker, SurfaceLayerInput, WindowMapSpec, WindowProvider,
    apply_surface_plan_rgba, rebuild_damaged_rect, solid_rgba,
};
use cranos_runtime::focus_contract::{
    AppCapabilities, HostWindowId, KeyDownDecision, KeyDownInput, KeyRecipient,
    KeyRecipientTracker, KeyUpDecision, MenuClickToken, MenuOwnerId, ModalScope, RunId,
    ShellFocusState, WindowKind,
};

struct TestSurface {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

struct SimHarness {
    w: u32,
    h: u32,
    bg: Vec<u8>,
    scene: CompositorScene,
    slots: [Vec<u8>; SWAPCHAIN_SLOTS],
    sources: HashMap<(HostWindowId, u64), TestSurface>,
    gpu_textures: HashMap<(HostWindowId, u64), TestSurface>,
    upload_counts: HashMap<HostWindowId, u64>,
}

impl SimHarness {
    fn new(w: u32, h: u32) -> Self {
        let bg = solid_rgba(w, h, [12, 18, 28, 255]);
        let slots = [
            solid_rgba(w, h, [0, 0, 0, 255]),
            solid_rgba(w, h, [0, 0, 0, 255]),
            solid_rgba(w, h, [0, 0, 0, 255]),
        ];
        Self {
            w,
            h,
            bg,
            scene: CompositorScene::new(w, h),
            slots,
            sources: HashMap::new(),
            gpu_textures: HashMap::new(),
            upload_counts: HashMap::new(),
        }
    }

    fn set_source(&mut self, id: HostWindowId, backing_gen: u64, w: u32, h: u32, color: [u8; 4]) {
        self.sources.insert(
            (id, backing_gen),
            TestSurface {
                width: w,
                height: h,
                pixels: solid_rgba(w, h, color),
            },
        );
    }

    fn set_bg_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        let off = ((y as usize) * (self.w as usize) + (x as usize)) * 4;
        self.bg[off..off + 4].copy_from_slice(&rgba);
    }

    fn independent_full_redraw(&self) -> Vec<u8> {
        let w = self.w as usize;
        let h = self.h as usize;
        let mut out = self.bg.clone();

        for win in self.scene.windows() {
            if !win.visible || win.opacity == 0 {
                continue;
            }
            let Some(src) = self.sources.get(&(win.id, win.backing_gen)) else {
                continue;
            };
            let op = u32::from(win.opacity);

            // Independent full-screen separable box frost pass when backdrop_blur_radius > 0.
            if win.backdrop_blur_radius > 0 {
                let r = usize::from(win.backdrop_blur_radius);
                let mut hpass = vec![0u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        let x0 = x.saturating_sub(r);
                        let x1 = (x + r + 1).min(w);
                        let cnt = (x1 - x0) as u32;
                        let mut acc = [0u32; 4];
                        for sx in x0..x1 {
                            let p = (y * w + sx) * 4;
                            for c in 0..4 {
                                acc[c] += u32::from(out[p + c]);
                            }
                        }
                        let dst_p = (y * w + x) * 4;
                        for c in 0..4 {
                            hpass[dst_p + c] = ((acc[c] + cnt / 2) / cnt) as u8;
                        }
                    }
                }
                let mut blurred = out.clone();
                for y in 0..h {
                    let sy_i = y as i32 - win.dst_y;
                    if sy_i < 0 || sy_i >= win.src_crop.height as i32 {
                        continue;
                    }
                    let sy = win.src_crop.y + sy_i as u32;
                    if sy >= src.height {
                        continue;
                    }
                    let y0 = y.saturating_sub(r);
                    let y1 = (y + r + 1).min(h);
                    let cnt = (y1 - y0) as u32;
                    for x in 0..w {
                        let sx_i = x as i32 - win.dst_x;
                        if sx_i < 0 || sx_i >= win.src_crop.width as i32 {
                            continue;
                        }
                        let sx = win.src_crop.x + sx_i as u32;
                        if sx >= src.width {
                            continue;
                        }
                        let sp = ((sy as usize) * (src.width as usize) + sx as usize) * 4;
                        let raw_a = u32::from(src.pixels[sp + 3]);
                        let eff_a = if op == 255 {
                            raw_a
                        } else {
                            (raw_a * op + 127) / 255
                        };
                        if eff_a == 0 || eff_a == 255 {
                            continue;
                        }
                        let mut acc = [0u32; 4];
                        for by in y0..y1 {
                            let p = (by * w + x) * 4;
                            for c in 0..4 {
                                acc[c] += u32::from(hpass[p + c]);
                            }
                        }
                        let dst_p = (y * w + x) * 4;
                        for c in 0..4 {
                            blurred[dst_p + c] = ((acc[c] + cnt / 2) / cnt) as u8;
                        }
                    }
                }
                out = blurred;
            }

            // Independent full-screen premultiplied SrcOver pass.
            let blend = win.translucent || win.opacity < 255;
            for y in 0..h {
                let sy_i = y as i32 - win.dst_y;
                if sy_i < 0 || sy_i >= win.src_crop.height as i32 {
                    continue;
                }
                let sy = win.src_crop.y + sy_i as u32;
                if sy >= src.height {
                    continue;
                }
                for x in 0..w {
                    let sx_i = x as i32 - win.dst_x;
                    if sx_i < 0 || sx_i >= win.src_crop.width as i32 {
                        continue;
                    }
                    let sx = win.src_crop.x + sx_i as u32;
                    if sx >= src.width {
                        continue;
                    }
                    let sp = ((sy as usize) * (src.width as usize) + sx as usize) * 4;
                    let dp = (y * w + x) * 4;
                    if !blend {
                        out[dp..dp + 4].copy_from_slice(&src.pixels[sp..sp + 4]);
                    } else {
                        let s: [u32; 4] = if op == 255 {
                            [
                                u32::from(src.pixels[sp]),
                                u32::from(src.pixels[sp + 1]),
                                u32::from(src.pixels[sp + 2]),
                                u32::from(src.pixels[sp + 3]),
                            ]
                        } else {
                            [
                                (u32::from(src.pixels[sp]) * op + 127) / 255,
                                (u32::from(src.pixels[sp + 1]) * op + 127) / 255,
                                (u32::from(src.pixels[sp + 2]) * op + 127) / 255,
                                (u32::from(src.pixels[sp + 3]) * op + 127) / 255,
                            ]
                        };
                        let sa = s[3];
                        if sa == 255 {
                            out[dp] = s[0] as u8;
                            out[dp + 1] = s[1] as u8;
                            out[dp + 2] = s[2] as u8;
                            out[dp + 3] = 255;
                        } else if sa > 0 {
                            let inv = 255 - sa;
                            for c in 0..4 {
                                out[dp + c] = (s[c] + (u32::from(out[dp + c]) * inv + 127) / 255)
                                    .min(255) as u8;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn upload_planned(&mut self, layers: &[cranos_runtime::compositor::PlannedLayer]) {
        for layer in layers {
            if layer.needs_upload {
                let src = self
                    .sources
                    .get(&(layer.window_id, layer.backing_gen))
                    .expect("missing live source pixels for upload");
                self.gpu_textures.insert(
                    (layer.window_id, layer.backing_gen),
                    TestSurface {
                        width: src.width,
                        height: src.height,
                        pixels: src.pixels.clone(),
                    },
                );
                *self.upload_counts.entry(layer.window_id).or_insert(0) += 1;
                assert!(self.scene.mark_layer_uploaded(
                    layer.window_id,
                    layer.backing_gen,
                    layer.content_rev
                ));
            }
        }
    }

    fn render_submission(
        &mut self,
        sub: FrameSubmission,
        layers: &[cranos_runtime::compositor::PlannedLayer],
    ) {
        let back = &mut self.slots[sub.back_slot];
        let gpu_textures = &self.gpu_textures;
        rebuild_damaged_rect(
            back,
            self.w,
            self.h,
            sub.damage,
            sub.read_bounds,
            &self.bg,
            layers,
            |wid, bgen| {
                gpu_textures
                    .get(&(wid, bgen))
                    .map(|t| (t.pixels.as_slice(), t.width, t.height))
            },
        );
    }

    fn step_frame(&mut self, present_ok: bool) -> Option<FrameSubmission> {
        let (sub, layers) = self.scene.begin_frame()?;
        self.upload_planned(&layers);
        self.render_submission(sub, &layers);
        assert!(self.scene.mark_queued(sub));
        let freed = self.scene.on_gpu_fence_complete(sub.gpu_fence);
        for r in freed {
            self.gpu_textures.remove(&(r.window_id, r.backing_gen));
        }
        let committed = self.scene.commit_present(sub, present_ok);
        assert_eq!(committed, present_ok);
        Some(sub)
    }

    fn front_pixels(&self) -> &[u8] {
        &self.slots[self.scene.front_slot()]
    }
}

#[test]
fn four_window_acceptance_scene_matches_independent_full_redraw_across_flips_and_lifecycle() {
    let mut h = SimHarness::new(160, 120);

    // Authoritative IDs come from the shell/guest router (e.g. native 10..99, guest v2 1000..).
    let w_editor = HostWindowId(10);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_editor,
        run_id: RunId(1),
        menu_owner: Some(MenuOwnerId(101)),
        provider: WindowProvider::Native { node_id: 10 },
        title: "Untitled.txt".into(),
        dst_x: 8,
        dst_y: 8,
        width: 48,
        height: 40,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_editor = h.scene.window(w_editor).unwrap().backing_gen;
    h.set_source(w_editor, g_editor, 48, 40, [40, 120, 200, 255]);

    // Two apps in ONE shared VM (vm_binding_id = 7), carrying authoritative live_window IDs >= 1000.
    let w_vm_a = HostWindowId(1000);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_vm_a,
        run_id: RunId(2),
        menu_owner: Some(MenuOwnerId(201)),
        provider: WindowProvider::GuestV2 {
            vm_binding_id: 7,
            guest_window_id: 1000,
        },
        title: "Untitled.txt".into(),
        dst_x: 30,
        dst_y: 20,
        width: 52,
        height: 42,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_vm_a = h.scene.window(w_vm_a).unwrap().backing_gen;
    h.set_source(w_vm_a, g_vm_a, 52, 42, [200, 60, 50, 255]);

    let w_vm_b = HostWindowId(1001);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_vm_b,
        run_id: RunId(3),
        menu_owner: Some(MenuOwnerId(202)),
        provider: WindowProvider::GuestV2 {
            vm_binding_id: 7,
            guest_window_id: 1001,
        },
        title: "KeePassXC".into(),
        dst_x: 70,
        dst_y: 32,
        width: 44,
        height: 38,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_vm_b = h.scene.window(w_vm_b).unwrap().backing_gen;
    h.set_source(w_vm_b, g_vm_b, 44, 38, [50, 180, 90, 255]);

    // Dedicated VM app (translucent premultiplied frosted glass overlay)
    let w_ded = HostWindowId(2000);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_ded,
        run_id: RunId(4),
        menu_owner: Some(MenuOwnerId(301)),
        provider: WindowProvider::GuestDedicated { vm_binding_id: 9 },
        title: "Dedicated".into(),
        dst_x: 24,
        dst_y: 16,
        width: 60,
        height: 48,
        translucent: true,
        opacity: 220,
        backdrop_blur_radius: 4,
    }));
    let g_ded = h.scene.window(w_ded).unwrap().backing_gen;
    h.set_source(w_ded, g_ded, 60, 48, [100, 140, 150, 160]);

    // Native spoof-title window literally titled "__v2_win_1000" right beside guest 1000!
    let w_spoof = HostWindowId(99);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_spoof,
        run_id: RunId(5),
        menu_owner: Some(MenuOwnerId(401)),
        provider: WindowProvider::Native { node_id: 99 },
        title: "__v2_win_1000".into(),
        dst_x: 105,
        dst_y: 64,
        width: 40,
        height: 36,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_spoof = h.scene.window(w_spoof).unwrap().backing_gen;
    h.set_source(w_spoof, g_spoof, 40, 36, [220, 190, 40, 255]);

    // Duplicate authoritative ID must be rejected cleanly.
    assert!(!h.scene.map_window(WindowMapSpec {
        id: w_vm_a,
        run_id: RunId(6),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 100 },
        title: "Dup".into(),
        dst_x: 0,
        dst_y: 0,
        width: 10,
        height: 10,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));

    // Typed provider lookup must NEVER confuse native "__v2_win_1000" with guest 1000.
    assert_eq!(
        h.scene
            .find_by_provider(WindowProvider::GuestV2 {
                vm_binding_id: 7,
                guest_window_id: 1000
            })
            .unwrap()
            .id,
        w_vm_a
    );
    assert_eq!(
        h.scene
            .find_by_provider(WindowProvider::Native { node_id: 99 })
            .unwrap()
            .id,
        w_spoof
    );

    // Initial full present.
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    let uploads_after_init = h.upload_counts.clone();

    // Move overlapping translucent frosted window across 3 consecutive flips -> ZERO re-uploads!
    for (nx, ny) in [(36, 22), (48, 28), (20, 34)] {
        assert!(h.scene.move_window(w_ded, nx, ny));
        assert!(h.step_frame(true).is_some());
        assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    }
    assert_eq!(
        h.upload_counts, uploads_after_init,
        "pure moves must reuse retained textures with 0 uploads"
    );

    // Click ownership & menu identity on the two identically titled "Untitled.txt" windows.
    assert_eq!(h.scene.pointer_down(10, 10, 1), Some(w_editor));
    assert_eq!(h.scene.focused_window(), Some(w_editor));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(101)));

    // Resize w_editor mid-drag -> backing_gen advances, stale gen rejected, pointer capture stays!
    let old_editor_gen = h.scene.window(w_editor).unwrap().backing_gen;
    let new_editor_gen = h.scene.resize_window(w_editor, 56, 44).unwrap();
    assert_ne!(new_editor_gen, old_editor_gen);
    assert!(!h.scene.mark_content_dirty(w_editor, old_editor_gen, None));
    assert_eq!(h.scene.stale_completions_rejected(), 1);
    assert_eq!(h.scene.focused_window(), Some(w_editor));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(101)));
    assert_eq!(h.scene.pointer_up(1), Some(w_editor));

    h.set_source(w_editor, new_editor_gen, 56, 44, [60, 150, 230, 255]);
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());

    // Start a drag on w_ded, unmap it -> cancels pointer grab, retires ID, damages exposed area.
    assert_eq!(h.scene.pointer_down(25, 65, 1), Some(w_ded));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(301)));
    assert!(h.scene.unmap_window(w_ded));
    assert_eq!(h.scene.pointer_capture(), None);
    assert_eq!(h.scene.pointer_up(1), None);
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    assert!(h.scene.retired_backings().is_empty());

    // Re-submitting the retired HostWindowId MUST be rejected; fresh ID succeeds.
    assert!(!h.scene.map_window(WindowMapSpec {
        id: w_ded,
        run_id: RunId(4),
        menu_owner: Some(MenuOwnerId(301)),
        provider: WindowProvider::GuestDedicated { vm_binding_id: 9 },
        title: "Dedicated".into(),
        dst_x: 24,
        dst_y: 16,
        width: 60,
        height: 48,
        translucent: true,
        opacity: 220,
        backdrop_blur_radius: 4,
    }));
    let w_ded_remapped = HostWindowId(2001);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_ded_remapped,
        run_id: RunId(4),
        menu_owner: Some(MenuOwnerId(301)),
        provider: WindowProvider::GuestDedicated { vm_binding_id: 9 },
        title: "Dedicated".into(),
        dst_x: 24,
        dst_y: 16,
        width: 60,
        height: 48,
        translucent: true,
        opacity: 220,
        backdrop_blur_radius: 4,
    }));
}

#[test]
fn gpu_fence_gating_dropped_queued_frame_and_aborted_plan_retirement_safety() {
    let mut h = SimHarness::new(128, 96);
    let w1 = HostWindowId(1);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w1,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: "A".into(),
        dst_x: 10,
        dst_y: 10,
        width: 32,
        height: 24,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g1 = h.scene.window(w1).unwrap().backing_gen;
    h.set_source(w1, g1, 32, 24, [100, 100, 100, 255]);

    // Probe 1a: `begin_frame()` + `commit_present(sub, true)` WITHOUT `mark_queued` OR
    // `on_gpu_fence_complete` MUST NOT publish!
    let (sub0, layers0) = h.scene.begin_frame().unwrap();
    assert!(!h.scene.commit_present(sub0, true));
    assert_eq!(h.scene.visible_seq(), 0);
    assert_eq!(h.scene.front_slot(), 0);

    // Even after `mark_queued`, `commit_present(sub, true)` while `gpu_completed_fence == 0`
    // MUST STILL reject publication until `on_gpu_fence_complete(sub0.gpu_fence)` signals!
    h.upload_planned(&layers0);
    h.render_submission(sub0, &layers0);
    assert!(h.scene.mark_queued(sub0));
    assert!(!h.scene.commit_present(sub0, true));
    assert_eq!(h.scene.visible_seq(), 0);
    // An already-queued frame cannot be aborted with `abort_frame`.
    assert!(h.scene.abort_frame(sub0).is_none());

    // Now GPU finishes fence 1 -> publication succeeds!
    let _ = h.scene.on_gpu_fence_complete(sub0.gpu_fence);
    assert!(h.scene.commit_present(sub0, true));
    assert_eq!(h.scene.visible_seq(), 1);
    let stable_front_slot = h.scene.front_slot();
    let stable_front_bytes = h.front_pixels().to_vec();

    // Probe 1b: Drop a QUEUED frame BEFORE GPU fence completion!
    // Slot MUST NOT be reused by the next `begin_frame()` while its fence is incomplete.
    assert!(h.scene.move_window(w1, 24, 18));
    let (sub_drop, layers_drop) = h.scene.begin_frame().unwrap();
    let busy_slot = sub_drop.back_slot;
    assert_ne!(busy_slot, stable_front_slot);
    h.render_submission(sub_drop, &layers_drop);
    assert!(h.scene.mark_queued(sub_drop));
    // Mid-submit second move arrives before present drops.
    assert!(h.scene.move_window(w1, 44, 30));
    // Present is dropped BEFORE `on_gpu_fence_complete(sub_drop.gpu_fence)`!
    assert!(!h.scene.commit_present(sub_drop, false));
    assert_eq!(h.scene.visible_seq(), 1);
    assert_eq!(h.scene.front_slot(), stable_front_slot);
    assert_eq!(h.front_pixels(), stable_front_bytes.as_slice());

    // Next `begin_frame()` while `sub_drop.gpu_fence` is STILL pending MUST pick the OTHER
    // free slot (never `busy_slot`!) and when that third slot is also pinned by capture,
    // `begin_frame()` MUST return `None` rather than reusing `busy_slot`!
    let (sub_retry, layers_retry) = h.scene.begin_frame().unwrap();
    assert_ne!(
        sub_retry.back_slot, busy_slot,
        "queued slot with incomplete GPU fence must never be reused"
    );
    assert_ne!(sub_retry.back_slot, stable_front_slot);

    // Probe 1c: Abort `sub_retry` BEFORE queue submission while a window resizes!
    // Must preserve damage, NOT advance `last_queued_fence`, and clamp retirement back to
    // `sub_drop.gpu_fence` (not the cancelled `sub_retry.gpu_fence` which will never signal!).
    let old_gen = h.scene.window(w1).unwrap().backing_gen;
    let new_gen = h.scene.resize_window(w1, 40, 28).unwrap();
    h.set_source(w1, new_gen, 40, 28, [50, 220, 120, 255]);
    assert_eq!(h.scene.retired_backings().len(), 1);
    assert_eq!(
        h.scene.retired_backings()[0].retire_after_gpu_fence,
        sub_retry.gpu_fence
    );

    let aborted = h
        .scene
        .abort_frame(sub_retry)
        .expect("unqueued plan must abort");
    assert_eq!(aborted.aborted_fence, sub_retry.gpu_fence);
    assert_eq!(aborted.fallback_fence, sub_drop.gpu_fence);
    // Still pending because `sub_drop.gpu_fence` hasn't finished on the GPU yet!
    assert!(aborted.freed_backings.is_empty());
    assert_eq!(h.scene.retired_backings().len(), 1);
    assert_eq!(
        h.scene.retired_backings()[0].retire_after_gpu_fence,
        sub_drop.gpu_fence
    );
    assert_eq!(h.scene.last_queued_fence(), sub_drop.gpu_fence);
    let _ = layers_retry;

    // Now the earlier dropped frame's GPU fence completes -> BOTH `old_gen` retirement is
    // reclaimed (proving cancellation didn't leak!) AND `busy_slot` becomes eligible again!
    let freed = h.scene.on_gpu_fence_complete(sub_drop.gpu_fence);
    assert_eq!(freed.len(), 1);
    assert_eq!(freed[0].backing_gen, old_gen);
    assert!(h.scene.retired_backings().is_empty());

    // Final retry succeeds and matches independent full redraw with both moves + resize!
    let final_sub = h.step_frame(true).unwrap();
    assert_eq!(h.scene.visible_seq(), 2);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    let _ = final_sub;

    // Also verify cancelling the very last frame when `gpu_completed_fence == last_queued_fence`:
    // retiring a window during a cancelled plan frees it immediately on `abort_frame`!
    assert!(h.scene.move_window(w1, 50, 36));
    let (sub_cancel, _) = h.scene.begin_frame().unwrap();
    assert!(h.scene.unmap_window(w1));
    let aborted_last = h.scene.abort_frame(sub_cancel).unwrap();
    assert_eq!(aborted_last.freed_backings.len(), 1);
    assert!(h.scene.retired_backings().is_empty());

    // Astra Turn 60 Probe (1): stale aborted plan handle MUST NOT queue/abort/present a retry
    // plan that starts with identical slot, fence, and damage epoch!
    let (plan_stale, _) = h.scene.begin_frame().unwrap();
    assert!(h.scene.abort_frame(plan_stale).is_some());
    let (plan_fresh, layers_fresh) = h.scene.begin_frame().unwrap();
    assert_eq!(plan_stale.back_slot, plan_fresh.back_slot);
    assert_eq!(plan_stale.gpu_fence, plan_fresh.gpu_fence);
    assert_eq!(
        plan_stale.submitted_damage_epoch,
        plan_fresh.submitted_damage_epoch
    );
    assert_ne!(plan_stale.plan_serial(), plan_fresh.plan_serial());
    assert!(!h.scene.mark_queued(plan_stale));
    assert!(h.scene.abort_frame(plan_stale).is_none());
    assert!(!h.scene.commit_present(plan_stale, true));
    h.render_submission(plan_fresh, &layers_fresh);
    assert!(h.scene.mark_queued(plan_fresh));
    let _ = h.scene.on_gpu_fence_complete(plan_fresh.gpu_fence);
    assert!(!h.scene.commit_present(plan_stale, true));
    assert!(h.scene.commit_present(plan_fresh, true));

    // Astra Turn 60 Probe (2): identical freshly constructed scenes at the same geometry MUST NOT
    // accept each other's `FrameSubmission` handles (protects across mode rebuilds!).
    let mut scene_a = CompositorScene::new(96, 64);
    let mut scene_b = CompositorScene::new(96, 64);
    let (sub_a, _) = scene_a.begin_frame().unwrap();
    let (sub_b, _) = scene_b.begin_frame().unwrap();
    assert!(!scene_a.mark_queued(sub_b));
    assert!(scene_a.abort_frame(sub_b).is_none());
    assert!(!scene_b.mark_queued(sub_a));
    assert!(scene_a.mark_queued(sub_a));
    let _ = scene_a.on_gpu_fence_complete(sub_a.gpu_fence);
    assert!(!scene_a.commit_present(sub_b, true));
    assert!(scene_a.commit_present(sub_a, true));
    assert!(scene_b.abort_frame(sub_b).is_some());
}

#[test]
fn opaque_capture_leases_enforce_unique_readers_slot_generation_and_two_flips() {
    let mut h = SimHarness::new(96, 64);
    let w1 = HostWindowId(1);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w1,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: "Canvas".into(),
        dst_x: 8,
        dst_y: 8,
        width: 24,
        height: 20,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g1 = h.scene.window(w1).unwrap().backing_gen;
    h.set_source(w1, g1, 24, 20, [240, 80, 30, 255]);

    assert!(h.step_frame(true).is_some());

    // Two concurrent capture readers on the same visible front frame get distinct reader IDs.
    let lease_a = h.scene.acquire_capture_lease();
    let lease_b = h.scene.acquire_capture_lease();
    assert_eq!(lease_a.slot(), lease_b.slot());
    assert_ne!(lease_a.reader_id(), lease_b.reader_id());
    let pinned_slot = lease_a.slot();
    let captured_bytes = h.slots[pinned_slot].clone();
    assert_eq!(captured_bytes, h.independent_full_redraw());
    assert_eq!(h.scene.slot_capture_pins()[pinned_slot], 2);

    // Releasing lease_a consumes it (single-use at compile time!) and leaves lease_b pinning
    // the slot across 2 subsequent flips!
    assert!(h.scene.release_capture_lease(lease_a).is_ok());
    assert_eq!(h.scene.slot_capture_pins()[pinned_slot], 1);

    // Flip #1 while lease_b is still held.
    assert!(h.scene.move_window(w1, 32, 16));
    let sub1 = h.step_frame(true).unwrap();
    assert_ne!(sub1.back_slot, pinned_slot);
    assert_eq!(h.slots[pinned_slot], captured_bytes);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());

    // Flip #2 while lease_b is still held.
    assert!(h.scene.move_window(w1, 56, 28));
    let sub2 = h.step_frame(true).unwrap();
    assert_ne!(sub2.back_slot, pinned_slot);
    assert_eq!(h.slots[pinned_slot], captured_bytes);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());

    // A lease acquired from a different scene MUST fail AND return the lease intact so the
    // owning scene can still release it and drain cleanly to zero live leases!
    let mut other_scene = CompositorScene::new(96, 64);
    let foreign_lease = other_scene.acquire_capture_lease();
    assert_eq!(other_scene.active_capture_lease_count(), 1);
    let returned_foreign = h
        .scene
        .release_capture_lease(foreign_lease)
        .expect_err("foreign-scene lease must be rejected and returned intact");
    assert_eq!(h.scene.slot_capture_pins()[pinned_slot], 1);
    assert!(other_scene.release_capture_lease(returned_foreign).is_ok());
    assert_eq!(other_scene.active_capture_lease_count(), 0);
    assert_eq!(other_scene.slot_capture_pins(), [0, 0, 0]);

    // Release lease_b -> slot_capture_pins returns cleanly to [0, 0, 0].
    assert!(h.scene.release_capture_lease(lease_b).is_ok());
    assert_eq!(h.scene.slot_capture_pins(), [0, 0, 0]);
    assert_eq!(h.scene.active_capture_lease_count(), 0);

    // Verify slot_gen advances when `pinned_slot` is reused & promoted again for a later frame.
    let old_gen = h.scene.acquire_capture_lease();
    let prev_slot = old_gen.slot();
    let prev_slot_gen = old_gen.slot_gen();
    assert!(h.scene.release_capture_lease(old_gen).is_ok());
    // Flip 3 times so `prev_slot` cycles back to front_slot with a new slot_gen.
    let mut cycled_gen = None;
    for step in 0..6 {
        assert!(h.scene.move_window(w1, 10 + step * 6, 10 + step * 4));
        assert!(h.step_frame(true).is_some());
        if h.scene.front_slot() == prev_slot {
            let fresh = h.scene.acquire_capture_lease();
            cycled_gen = Some(fresh.slot_gen());
            assert!(h.scene.release_capture_lease(fresh).is_ok());
            break;
        }
    }
    assert!(
        cycled_gen.is_some_and(|g| g > prev_slot_gen),
        "re-presenting a cycled slot must strictly advance slot_gen"
    );
}

#[test]
fn multi_button_pointer_capture_keyboard_release_and_menu_target_across_apps() {
    let mut shell = ShellFocusState::new();
    let mut keys = KeyRecipientTracker::new();
    let mut h = SimHarness::new(160, 120);

    let run_native = shell.start_run("editor", "Editor", 1, false, AppCapabilities::default());
    let run_guest = shell.start_run("firefox", "Firefox", 1, false, AppCapabilities::default());

    let w_native = shell
        .map_window(
            run_native,
            0,
            WindowKind::Normal,
            ModalScope::None,
            false,
            false,
            Some(MenuOwnerId(501)),
        )
        .unwrap();
    let w_guest = shell
        .map_window(
            run_guest,
            0,
            WindowKind::Normal,
            ModalScope::None,
            true,
            true,
            None,
        )
        .unwrap();

    // Map into CompositorScene with the exact authoritative IDs from ShellFocusState.
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_native,
        run_id: run_native,
        menu_owner: Some(MenuOwnerId(501)),
        provider: WindowProvider::Native { node_id: 1 },
        title: "Editor".into(),
        dst_x: 10,
        dst_y: 10,
        width: 50,
        height: 50,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_guest,
        run_id: run_guest,
        menu_owner: None,
        provider: WindowProvider::GuestV2 {
            vm_binding_id: 4,
            guest_window_id: 1000,
        },
        title: "Firefox".into(),
        dst_x: 80,
        dst_y: 10,
        width: 60,
        height: 50,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));

    // Focus native A via ShellFocusState and sync z-order into scene.
    assert_eq!(shell.focus_window(w_native), Some(w_native));
    h.scene.sync_z_order(&[w_guest, w_native], Some(w_native));
    let snap_a = shell.snapshot(1);
    assert_eq!(snap_a.effective_target, Some(w_native));
    assert_eq!(snap_a.menu_owner, Some(MenuOwnerId(501)));
    let menu_token_a = MenuClickToken {
        owner: MenuOwnerId(501),
        focus_gen: snap_a.focus_gen,
        menu_rev: 1,
    };

    // Press key 'K' while native A is focused.
    let kd = keys.on_key_down(
        KeyDownInput {
            key_code: 37,
            is_repeat: false,
            matches_host_global: false,
            one_shot_global: false,
            intercept_in_guest: false,
            matches_focused_menu_shortcut: false,
        },
        &snap_a,
    );
    assert_eq!(kd, KeyDownDecision::DeliverToNative(w_native));

    // Astra's Probe 6: press button 1 on native A, drag over guest B, press button 2 over guest B,
    // then release button 1 BEFORE releasing button 2!
    assert_eq!(h.scene.pointer_down(20, 20, 1), Some(w_native));
    assert_eq!(h.scene.pointer_down(100, 25, 2), Some(w_native));
    assert_eq!(h.scene.focused_window(), Some(w_native));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(501)));
    assert!(shell.validate_menu_click(menu_token_a, 1));

    // Releasing button 1 MUST deliver to w_native and KEEP capture alive until button 2 releases!
    assert_eq!(h.scene.pointer_up(1), Some(w_native));
    assert_eq!(
        h.scene
            .pointer_capture()
            .map(|c| (c.window_id, c.pressed_buttons)),
        Some((w_native, 1 << 2))
    );
    // Releasing button 2 delivers to w_native and ends capture.
    assert_eq!(h.scene.pointer_up(2), Some(w_native));
    assert_eq!(h.scene.pointer_capture(), None);

    // Key 'K' release STILL delivers to original native A recipient even after dragging across B!
    assert_eq!(keys.on_key_up(37), KeyUpDecision::DeliverToNative(w_native));

    // Hold another key on A, then click guest B to focus B: blur releases held key cleanly to A,
    // menu target switches away from A (None for guest), and A's stale MenuClickToken is rejected!
    assert_eq!(
        keys.on_key_down(
            KeyDownInput {
                key_code: 38,
                is_repeat: false,
                matches_host_global: false,
                one_shot_global: false,
                intercept_in_guest: false,
                matches_focused_menu_shortcut: false,
            },
            &snap_a,
        ),
        KeyDownDecision::DeliverToNative(w_native)
    );
    assert_eq!(h.scene.pointer_down(100, 25, 1), Some(w_guest));
    assert_eq!(shell.focus_window(w_guest), Some(w_guest));
    let blur_released = keys.release_for_blur(w_native);
    assert_eq!(
        blur_released,
        vec![(38, KeyRecipient::NativeWindow(w_native))]
    );
    assert_eq!(keys.on_key_up(38), KeyUpDecision::Swallow);
    let snap_b = shell.snapshot(1);
    assert_eq!(snap_b.effective_target, Some(w_guest));
    assert_eq!(snap_b.menu_owner, None);
    assert!(!shell.validate_menu_click(menu_token_a, 1));
    assert_eq!(h.scene.pointer_up(1), Some(w_guest));
}

#[test]
fn one_pixel_change_outside_frosted_glass_edge_updates_inside_glass_to_match_full_redraw() {
    let mut h = SimHarness::new(96, 64);

    // Translucent frosted glass window covering x=[32..72), y=[16..48) with blur radius 4.
    let w_glass = HostWindowId(50);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_glass,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 50 },
        title: "GlassPanel".into(),
        dst_x: 32,
        dst_y: 16,
        width: 40,
        height: 32,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 4,
    }));
    let g_glass = h.scene.window(w_glass).unwrap().backing_gen;
    // Translucent premultiplied frost tint (alpha = 120 -> 0 < alpha < 255).
    h.set_source(w_glass, g_glass, 40, 32, [40, 50, 60, 120]);

    // Warm ALL 3 swapchain slots (each starts with initial full-screen damage) so every slot
    // reaches `pending_damage == None` before testing the 1-px edge mutation!
    for _ in 0..SWAPCHAIN_SLOTS {
        assert!(h.step_frame(true).is_some());
    }
    assert!(
        h.step_frame(true).is_none(),
        "all 3 slots must be completely clean after warmup"
    );
    let before = h.front_pixels().to_vec();
    assert_eq!(before, h.independent_full_redraw());

    // Mutate ONE SINGLE BACKGROUND PIXEL strictly OUTSIDE the glass edge at (31, 30) —
    // 1 pixel to the left of glass.x == 32!
    h.set_bg_pixel(31, 30, [255, 240, 20, 255]);
    h.scene.mark_background_dirty(PixelRect::new(31, 30, 1, 1));

    let sub = h.step_frame(true).unwrap();
    // With all 3 slots warmed, damage MUST be the exact halo-expanded minimal rect (31,26,5,9)
    // and read_bounds MUST be (27,22,13,17) — NEVER full-screen and NEVER unexpanded (31,30,1,1)!
    assert_eq!(
        sub.damage,
        PixelRect::new(31, 26, 5, 9),
        "expected exact halo-expanded damage into frosted glass interior"
    );
    assert_eq!(
        sub.read_bounds,
        PixelRect::new(27, 22, 13, 17),
        "expected exact pre-frost clean backdrop read bounds"
    );

    // Pixels strictly INSIDE the glass near the left edge (32, 30) MUST have changed from `before`
    // due to the 1-px change at (31, 30), AND the ENTIRE framebuffer must match the independent
    // full-screen redraw byte-for-byte!
    let inside_off = (30usize * 96 + 32) * 4;
    assert_ne!(
        &h.front_pixels()[inside_off..inside_off + 4],
        &before[inside_off..inside_off + 4],
        "frosted pixel inside glass must reflect 1-px background change just outside edge"
    );
    assert_eq!(
        h.front_pixels(),
        h.independent_full_redraw().as_slice(),
        "incremental frosted glass rebuild must match independent full redraw byte-for-byte"
    );
}

#[test]
fn animated_window_120_commits_causes_zero_uploads_of_static_sibling() {
    let mut h = SimHarness::new(128, 96);
    let w_static = HostWindowId(1);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_static,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: "StaticDoc".into(),
        dst_x: 6,
        dst_y: 6,
        width: 44,
        height: 44,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_static = h.scene.window(w_static).unwrap().backing_gen;
    h.set_source(w_static, g_static, 44, 44, [30, 90, 180, 255]);

    let w_anim = HostWindowId(1002);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_anim,
        run_id: RunId(2),
        menu_owner: None,
        provider: WindowProvider::GuestV2 {
            vm_binding_id: 3,
            guest_window_id: 2001,
        },
        title: "Animated".into(),
        dst_x: 60,
        dst_y: 20,
        width: 48,
        height: 48,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_anim = h.scene.window(w_anim).unwrap().backing_gen;
    h.set_source(w_anim, g_anim, 48, 48, [10, 20, 30, 255]);

    assert!(h.step_frame(true).is_some());
    assert_eq!(h.upload_counts[&w_static], 1);
    assert_eq!(h.upload_counts[&w_anim], 1);

    for frame in 1..=120u32 {
        let color = [(frame * 2) as u8, (frame * 3) as u8, 200, 255];
        h.set_source(w_anim, g_anim, 48, 48, color);
        assert!(h.scene.mark_content_dirty(w_anim, g_anim, None));
        assert!(h.step_frame(true).is_some());
    }

    assert_eq!(
        h.upload_counts[&w_static], 1,
        "static sibling must have ZERO uploads across 120 animated sibling commits"
    );
    assert_eq!(h.upload_counts[&w_anim], 121);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
}

#[test]
fn capture_backpressure_retains_unpresented_damage_until_release() {
    let mut h = SimHarness::new(96, 64);
    let w1 = HostWindowId(1);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w1,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: "Doc".into(),
        dst_x: 8,
        dst_y: 8,
        width: 24,
        height: 20,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g1 = h.scene.window(w1).unwrap().backing_gen;
    h.set_source(w1, g1, 24, 20, [210, 60, 80, 255]);

    // Step through slots so we pin BOTH non-front slots via two active capture leases:
    // flip 1 -> front=1 (pin slot 1), flip 2 -> front=2 (pin slot 2), flip 3 -> front=0 (unpinned).
    assert!(h.step_frame(true).is_some());
    let lease_a = h.scene.acquire_capture_lease();
    assert_eq!(lease_a.slot(), h.scene.front_slot());

    assert!(h.scene.move_window(w1, 16, 12));
    assert!(h.step_frame(true).is_some());
    let lease_b = h.scene.acquire_capture_lease();
    assert_eq!(lease_b.slot(), h.scene.front_slot());
    assert_ne!(lease_a.slot(), lease_b.slot());

    assert!(h.scene.move_window(w1, 24, 16));
    assert!(h.step_frame(true).is_some());
    assert_ne!(h.scene.front_slot(), lease_a.slot());
    assert_ne!(h.scene.front_slot(), lease_b.slot());
    assert!(!h.scene.has_unpresented_damage());

    // Now BOTH non-front slots are pinned! Apply a final window move (no further input will arrive).
    assert!(h.scene.move_window(w1, 56, 32));
    assert!(
        h.scene.has_unpresented_damage(),
        "new damage must be reported unpresented while non-front slots are pinned"
    );
    assert!(
        h.scene.begin_frame().is_none(),
        "begin_frame must refuse to overwrite either capture-pinned non-front slot"
    );
    // Back-pressure MUST NOT look idle!
    assert!(h.scene.has_unpresented_damage());

    // Release one capture lease with ZERO subsequent input -> pending move reaches screen cleanly!
    assert!(h.scene.release_capture_lease(lease_a).is_ok());
    assert!(h.scene.has_unpresented_damage());
    let final_sub = h
        .step_frame(true)
        .expect("unpinned slot must now present pending damage");
    assert_eq!(final_sub.back_slot, h.scene.front_slot());
    assert!(!h.scene.has_unpresented_damage());
    assert_eq!(
        h.front_pixels(),
        h.independent_full_redraw().as_slice(),
        "last change before back-pressure must reach the visible front once capture drops"
    );
    assert!(h.scene.release_capture_lease(lease_b).is_ok());
}

#[test]
fn large_partial_frost_replans_full_screen_without_halo_error() {
    // Exact Astra Turn 62 scenario:
    // 1920x1080 desktop with a bright vertical stripe at x=135 on a dark background,
    // opaque 1600x904 app at (150, 90) underneath a full-screen radius-7 frosted glass pane.
    let (w, h_px) = (1920u32, 1080u32);
    let mut h = SimHarness::new(w, h_px);
    for y in 0..h_px as usize {
        for x in 0..w as usize {
            let off = (y * w as usize + x) * 4;
            if x == 135 {
                h.bg[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
            } else {
                h.bg[off..off + 4].copy_from_slice(&[20, 30, 45, 255]);
            }
        }
    }

    let w_app = HostWindowId(10);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_app,
        run_id: RunId(10),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 10 },
        title: "App".into(),
        dst_x: 150,
        dst_y: 90,
        width: 1600,
        height: 904,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let g_app = h.scene.window(w_app).unwrap().backing_gen;
    h.set_source(w_app, g_app, 1600, 904, [40, 80, 120, 255]);

    let w_glass = HostWindowId(20);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w_glass,
        run_id: RunId(20),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 20 },
        title: "Glass".into(),
        dst_x: 0,
        dst_y: 0,
        width: w,
        height: h_px,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 7,
    }));
    let g_glass = h.scene.window(w_glass).unwrap().backing_gen;
    // Premultiplied translucent frost overlay (alpha = 128).
    h.set_source(w_glass, g_glass, w, h_px, [32, 48, 64, 128]);

    // Warm all 3 swapchain slots cleanly.
    for _ in 0..3 {
        assert!(h.step_frame(true).is_some());
    }

    // Mutate ONLY the opaque app inside the screen.
    h.set_source(w_app, g_app, 1600, 904, [120, 60, 40, 255]);
    assert!(h.scene.mark_content_dirty(w_app, g_app, None));

    let (partial_sub, _partial_layers) = h.scene.begin_frame().unwrap();
    assert_eq!(partial_sub.damage, PixelRect::new(143, 83, 1614, 918));
    assert_eq!(partial_sub.read_bounds, PixelRect::new(136, 76, 1628, 932));
    let rb = partial_sub.read_bounds;
    let rb_aligned = ((rb.width as u64 * rb.height as u64 * 4) + 4095) & !4095;
    let gop_scratch_8mib = 8u64 << 20;
    assert!(
        rb_aligned * 2 > gop_scratch_8mib,
        "two work areas ({}) must exceed 8 MiB gop_scratch ({})",
        rb_aligned * 2,
        gop_scratch_8mib
    );

    // Replan to full-screen damage + all visible layers; old partial handle is invalidated.
    let (full_sub, full_layers) = h
        .scene
        .replan_full_screen(partial_sub)
        .expect("replan_full_screen must succeed on unqueued partial plan");
    assert_eq!(full_sub.damage, PixelRect::new(0, 0, w, h_px));
    assert_eq!(full_sub.read_bounds, PixelRect::new(0, 0, w, h_px));
    assert_eq!(full_layers.len(), 2);
    assert!(!h.scene.mark_queued(partial_sub));

    h.upload_planned(&full_layers);
    h.render_submission(full_sub, &full_layers);
    assert!(h.scene.mark_queued(full_sub));
    let _ = h.scene.on_gpu_fence_complete(full_sub.gpu_fence);
    assert!(h.scene.commit_present(full_sub, true));

    let oracle = h.independent_full_redraw();
    let probe_off = (500usize * w as usize + 136) * 4;
    assert_eq!(
        &h.front_pixels()[probe_off..probe_off + 4],
        &oracle[probe_off..probe_off + 4],
        "halo edge pixel (136, 500) must have zero clamping error after full-screen replan"
    );
    assert_eq!(
        h.front_pixels(),
        oracle.as_slice(),
        "replanned full-screen frosted frame must match standalone oracle with 0 pixel errors"
    );
}

#[test]
fn transactional_resize_alloc_failure_preserves_old_backing_and_repaints_on_retry() {
    use cranos_runtime::vram_layout::{TextureFootprint, UiVramPool, VramAllocError};

    let mut scene = CompositorScene::new(128, 96);
    let win = HostWindowId(1);
    assert!(scene.map_window(WindowMapSpec {
        id: win,
        run_id: RunId(1),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 1 },
        title: "Resizable".into(),
        dst_x: 0,
        dst_y: 0,
        width: 64,
        height: 64,
        translucent: false,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    let old_gen = scene.window(win).unwrap().backing_gen;
    let fp_old = TextureFootprint::compute(64, 64, 4, false).unwrap();
    let fp_new = TextureFootprint::compute(128, 96, 4, false).unwrap();
    // Pool fits old + blocker, NOT old + blocker + new -> forces resize alloc failure.
    let cap = fp_old.pitch_size + fp_new.pitch_size;
    let mut pool = UiVramPool::new(64 << 20, cap);
    let old_alloc = pool.alloc(fp_old.pitch_size, 4096, old_gen).unwrap();
    let blocker = pool.alloc(fp_new.pitch_size - 4096, 4096, 999).unwrap();

    // Attempt transactional resize (reserve replacement BEFORE mutating scene or retiring old).
    let attempt = pool.alloc(fp_new.pitch_size, 4096, scene.next_backing_gen());
    assert_eq!(attempt, Err(VramAllocError::OutOfSpace));
    // Old backing & scene dimensions remain 100% intact!
    assert_eq!(scene.window(win).unwrap().surface_w, 64);
    assert_eq!(scene.window(win).unwrap().surface_h, 64);
    assert_eq!(scene.window(win).unwrap().backing_gen, old_gen);
    assert_eq!(pool.pending_retire_count(), 0);
    assert_eq!(pool.live_count(), 2);

    // Free blocker and retry resize -> allocates replacement FIRST, then resizes scene and
    // retires old backing at the active GPU fence.
    assert!(pool.free_live_handle(blocker.handle()));
    let new_alloc = pool
        .alloc(fp_new.pitch_size, 4096, scene.next_backing_gen())
        .unwrap();
    let rf = scene.active_retire_fence();
    let new_gen = scene.resize_window(win, 128, 96).unwrap();
    assert_eq!(new_gen, new_alloc.backing_gen);
    assert!(pool.retire_handle(old_alloc.handle(), rf, None));
    assert_eq!(pool.live_count(), 1);
    assert_eq!(pool.pending_retire_count(), 1);

    let (sub, _) = scene.begin_frame().unwrap();
    assert!(scene.mark_queued(sub));
    let _ = scene.on_gpu_fence_complete(sub.gpu_fence);
    assert!(scene.commit_present(sub, true));
    assert_eq!(pool.reclaim(scene.gpu_completed_fence(), &[0, 0, 0]), 1);
    assert_eq!(pool.live_bytes(), fp_new.pitch_size);
    assert_eq!(pool.pending_retire_count(), 0);
}

#[test]
fn a_shadow_layer_changes_its_strength_without_an_upload() {
    let mut scene = CompositorScene::new(320, 200);
    let (shadow, window) = (HostWindowId(1 << 62), HostWindowId(7));
    for (id, rect, translucent, opacity) in [
        (shadow, PixelRect::new(20, 20, 140, 120), true, 78),
        (window, PixelRect::new(40, 40, 100, 80), false, 255),
    ] {
        assert!(scene.map_window(WindowMapSpec {
            id,
            run_id: RunId(id.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: id.0 },
            title: String::new(),
            dst_x: rect.x as i32,
            dst_y: rect.y as i32,
            width: rect.width,
            height: rect.height,
            translucent,
            opacity,
            backdrop_blur_radius: 0,
        }));
    }
    // Each of the three slots draws the first picture once.
    for _ in 0..SWAPCHAIN_SLOTS {
        if let Some((sub, layers)) = scene.begin_frame() {
            for layer in layers.iter().filter(|l| l.needs_upload) {
                assert!(scene.mark_layer_uploaded(
                    layer.window_id,
                    layer.backing_gen,
                    layer.content_rev
                ));
            }
            assert!(scene.mark_queued(sub));
            let _ = scene.on_gpu_fence_complete(sub.gpu_fence);
            assert!(scene.commit_present(sub, true));
        }
    }
    assert!(!scene.set_opacity(shadow, 78));
    assert!(scene.set_opacity(shadow, 142));
    let (sub, layers) = scene.begin_frame().unwrap();
    assert_eq!(sub.damage, PixelRect::new(20, 20, 140, 120));
    assert!(layers.iter().all(|l| !l.needs_upload));
    assert_eq!(
        layers
            .iter()
            .map(|l| (l.window_id, l.opacity))
            .collect::<Vec<_>>(),
        [(shadow, 142), (window, 255)]
    );
}

struct SurfaceRingHarness {
    w: u32,
    h: u32,
    primary: Vec<u8>,
    slots: [Vec<u8>; SWAPCHAIN_SLOTS],
    front_slot: usize,
    flips: u64,
    tracker: SurfaceDamageTracker,
    surfaces: HashMap<u64, TestSurface>,
    last_layers: Vec<SurfaceLayerInput>,
}

impl SurfaceRingHarness {
    fn new(w: u32, h: u32) -> Self {
        let mut primary = vec![0u8; (w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 4;
                primary[off] = ((x * 3 + y) % 256) as u8;
                primary[off + 1] = ((x + y * 5) % 256) as u8;
                primary[off + 2] = ((x * 7 + y * 2) % 256) as u8;
                primary[off + 3] = 255;
            }
        }
        Self {
            w,
            h,
            primary,
            slots: [
                solid_rgba(w, h, [0, 0, 0, 255]),
                solid_rgba(w, h, [0, 0, 0, 255]),
                solid_rgba(w, h, [0, 0, 0, 255]),
            ],
            front_slot: 0,
            flips: 0,
            tracker: SurfaceDamageTracker::new(w, h),
            surfaces: HashMap::new(),
            last_layers: Vec::new(),
        }
    }

    fn back_slot(&self) -> usize {
        ((self.flips + 1) % SWAPCHAIN_SLOTS as u64) as usize
    }

    fn set_surface_pattern(&mut self, id: u64, w: u32, h: u32, base: [u8; 4], premul: bool) {
        let mut pixels = vec![0u8; (w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 4;
                let a = base[3];
                let r = base[0].wrapping_add(((x * 5 + y) % 37) as u8);
                let g = base[1].wrapping_add(((x + y * 3) % 37) as u8);
                let b = base[2].wrapping_add(((x * 2 + y * 7) % 37) as u8);
                if premul {
                    pixels[off] = ((u32::from(r) * u32::from(a) + 127) / 255) as u8;
                    pixels[off + 1] = ((u32::from(g) * u32::from(a) + 127) / 255) as u8;
                    pixels[off + 2] = ((u32::from(b) * u32::from(a) + 127) / 255) as u8;
                    pixels[off + 3] = a;
                } else {
                    pixels[off] = r;
                    pixels[off + 1] = g;
                    pixels[off + 2] = b;
                    pixels[off + 3] = 255;
                }
            }
        }
        self.surfaces.insert(
            id,
            TestSurface {
                width: w,
                height: h,
                pixels,
            },
        );
    }

    fn paint_surface_subrect(&mut self, id: u64, rect: PixelRect, color: [u8; 4]) {
        let surf = self.surfaces.get_mut(&id).expect("missing surface");
        for y in rect.y..rect.bottom().min(surf.height) {
            for x in rect.x..rect.right().min(surf.width) {
                let off = ((y as usize) * (surf.width as usize) + (x as usize)) * 4;
                surf.pixels[off..off + 4].copy_from_slice(&color);
            }
        }
    }

    fn paint_primary_subrect(&mut self, rect: PixelRect, color: [u8; 4]) {
        for y in rect.y..rect.bottom().min(self.h) {
            for x in rect.x..rect.right().min(self.w) {
                let off = ((y as usize) * (self.w as usize) + (x as usize)) * 4;
                self.primary[off..off + 4].copy_from_slice(&color);
            }
        }
    }

    fn independent_full_cpu_reference(&self) -> Vec<u8> {
        let w = self.w as usize;
        let h = self.h as usize;
        let mut out = self.primary.clone();
        for layer in &self.last_layers {
            let Some(src) = self.surfaces.get(&layer.id) else {
                continue;
            };
            for y in 0..h {
                let sy = y as i32 - layer.dst_y;
                if sy < 0 || sy >= layer.height as i32 || sy >= src.height as i32 {
                    continue;
                }
                for x in 0..w {
                    let sx = x as i32 - layer.dst_x;
                    if sx < 0 || sx >= layer.width as i32 || sx >= src.width as i32 {
                        continue;
                    }
                    let so = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
                    let doff = (y * w + x) * 4;
                    if !layer.transparent {
                        out[doff..doff + 4].copy_from_slice(&src.pixels[so..so + 4]);
                    } else {
                        let sa = u32::from(src.pixels[so + 3]);
                        if sa == 255 {
                            out[doff..doff + 4].copy_from_slice(&src.pixels[so..so + 4]);
                        } else if sa > 0 {
                            let inv = 255 - sa;
                            for c in 0..4 {
                                let sc = u32::from(src.pixels[so + c]);
                                let dc = u32::from(out[doff + c]);
                                out[doff + c] = (sc + (dc * inv + 127) / 255).min(255) as u8;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn composite_and_flip(
        &mut self,
        layers: &[SurfaceLayerInput],
        expand_transparent: bool,
        flip_ok: bool,
    ) -> Option<cranos_runtime::compositor::SurfaceCompositePlan> {
        let _ = self.tracker.sync_surfaces(layers);
        self.last_layers = layers.to_vec();
        let slot = self.back_slot();
        let plan = self.tracker.plan_slot(slot, expand_transparent)?;
        let surfaces = &self.surfaces;
        apply_surface_plan_rgba(
            &mut self.slots[slot],
            self.w,
            self.h,
            &self.primary,
            &plan,
            |id| {
                surfaces
                    .get(&id)
                    .map(|s| (s.pixels.as_slice(), s.width, s.height))
            },
        );
        self.tracker.commit_slot_rendered(slot, plan.damage_epoch);
        if flip_ok {
            self.front_slot = slot;
            self.flips += 1;
            self.tracker.commit_slot_presented(slot);
        }
        Some(plan)
    }

    fn front_pixels(&self) -> &[u8] {
        &self.slots[self.front_slot]
    }
}

#[test]
fn surface_damage_tracker_propagates_move_resize_local_rect_and_z_order_damage() {
    let mut tracker = SurfaceDamageTracker::new(200, 150);

    // Warm all 3 slots without re-dirtying earlier slots:
    // - Frame 0 (full) cleans slot 0;
    // - Frames 1..2 use a 1x1 damage inside (10, 20) so slots 1 and 2 are also warmed,
    //   then a final render on slot 0 cleans slot 0 to `None` while slots 1 & 2 hold at most 1x1.
    let initial = [
        SurfaceLayerInput {
            id: 1,
            dst_x: 10,
            dst_y: 20,
            width: 40,
            height: 30,
            transparent: false,
            content_dirty: SurfaceContentDirty::Full,
        },
        SurfaceLayerInput {
            id: 2,
            dst_x: 120,
            dst_y: 80,
            width: 50,
            height: 40,
            transparent: false,
            content_dirty: SurfaceContentDirty::Full,
        },
    ];
    let _ = tracker.sync_surfaces(&initial);
    let p0 = tracker.plan_slot(0, true).expect("initial slot 0");
    assert_eq!(p0.damage, PixelRect::new(0, 0, 200, 150));
    tracker.commit_slot_rendered(0, p0.damage_epoch);
    tracker.commit_slot_presented(0);
    assert_eq!(tracker.plan_slot(0, true), None);

    // 1. Move window 1 from (10,20,40,30) -> (30,25,40,30): damage MUST be old ∪ new = (10,20,60,35).
    let moved = [
        SurfaceLayerInput {
            id: 1,
            dst_x: 30,
            dst_y: 25,
            width: 40,
            height: 30,
            transparent: false,
            content_dirty: SurfaceContentDirty::Clean,
        },
        SurfaceLayerInput {
            id: 2,
            dst_x: 120,
            dst_y: 80,
            width: 50,
            height: 40,
            transparent: false,
            content_dirty: SurfaceContentDirty::Clean,
        },
    ];
    let delta = tracker.sync_surfaces(&moved).expect("move produces damage");
    assert_eq!(delta, PixelRect::new(10, 20, 60, 35));
    let plan = tracker.plan_slot(0, true).expect("moved frame plan");
    assert_eq!(plan.damage, PixelRect::new(10, 20, 60, 35));
    assert!(plan.needs_primary);
    // Window 2 does NOT intersect (10,20,60,35) so it must be omitted completely!
    assert_eq!(plan.layers.len(), 1);
    assert_eq!(plan.layers[0].id, 1);
    tracker.commit_slot_rendered(0, plan.damage_epoch);
    tracker.commit_slot_presented(0);

    // Warm slot 1 with its initial full frame so slot 1 becomes clean (`None`).
    tracker.mark_primary_dirty(Some(PixelRect::new(120, 80, 1, 1)));
    let warm1 = tracker.plan_slot(1, true).expect("warm slot 1");
    assert_eq!(warm1.damage, PixelRect::new(0, 0, 200, 150));
    tracker.commit_slot_rendered(1, warm1.damage_epoch);
    tracker.commit_slot_presented(1);

    // 2. Resize window 2 shrink (120,80,50,40) -> (120,80,30,20): damage MUST be old ∪ new = (120,80,50,40).
    let resized = [
        moved[0],
        SurfaceLayerInput {
            id: 2,
            dst_x: 120,
            dst_y: 80,
            width: 30,
            height: 20,
            transparent: false,
            content_dirty: SurfaceContentDirty::Clean,
        },
    ];
    let delta_shrink = tracker
        .sync_surfaces(&resized)
        .expect("shrink produces damage");
    assert_eq!(delta_shrink, PixelRect::new(120, 80, 50, 40));

    // Slot 1 was clean before the shrink, so slot 1 sees strictly the shrink damage (120,80,50,40).
    let plan_s1 = tracker.plan_slot(1, true).expect("slot 1 shrink damage");
    assert_eq!(plan_s1.damage, PixelRect::new(120, 80, 50, 40));
    tracker.commit_slot_rendered(1, plan_s1.damage_epoch);
    tracker.commit_slot_presented(1);

    // Now move window 1 AND shrink window 2 across two frames without touching slot 0:
    // slot 0 accumulates the union of BOTH changes!
    let moved_again = [
        SurfaceLayerInput {
            dst_x: 10,
            dst_y: 20,
            ..resized[0]
        },
        resized[1],
    ];
    let delta_m2 = tracker.sync_surfaces(&moved_again).expect("second move");
    assert_eq!(delta_m2, PixelRect::new(10, 20, 60, 35));
    let plan_s0_union = tracker
        .plan_slot(0, true)
        .expect("slot 0 union of shrink + move");
    assert_eq!(plan_s0_union.damage, PixelRect::new(10, 20, 160, 100));
    tracker.commit_slot_rendered(0, plan_s0_union.damage_epoch);
    tracker.commit_slot_presented(0);

    // 3. Non-overlapping z-order swap (window 1 at (10,20) vs window 2 at (120,80)) -> ZERO damage!
    let swapped_disjoint = [moved_again[1], moved_again[0]];
    assert_eq!(tracker.sync_surfaces(&swapped_disjoint), None);
    assert_eq!(tracker.plan_slot(0, true), None);

    // 4. Local dirty rect inside window 1 (local (5,4,10,8) -> screen (15,24,10,8)) is completely
    // occluded by opaque window 1 -> needs_primary == false and ONLY window 1 is blitted!
    let local_dirty = [
        moved_again[1],
        SurfaceLayerInput {
            content_dirty: SurfaceContentDirty::Rect(PixelRect::new(5, 4, 10, 8)),
            ..moved_again[0]
        },
    ];
    let delta_local = tracker
        .sync_surfaces(&local_dirty)
        .expect("local dirty rect");
    assert_eq!(delta_local, PixelRect::new(15, 24, 10, 8));
    let plan_local = tracker.plan_slot(0, true).expect("local rect plan");
    assert_eq!(plan_local.damage, PixelRect::new(15, 24, 10, 8));
    assert!(
        !plan_local.needs_primary,
        "opaque window fully covers its own interior damage"
    );
    assert_eq!(plan_local.layers.len(), 1);
    assert_eq!(plan_local.layers[0].id, 1);
    assert_eq!(plan_local.layers[0].clip, PixelRect::new(15, 24, 10, 8));
    assert_eq!(plan_local.layers[0].src_x, 5);
    assert_eq!(plan_local.layers[0].src_y, 4);
}

#[test]
fn surface_damage_tracker_partial_compositing_matches_cpu_reference_across_ring_slots() {
    for expand_transparent in [false, true] {
        let mut h = SurfaceRingHarness::new(160, 120);
        // Surface 1: opaque editor window.
        h.set_surface_pattern(1, 56, 44, [40, 110, 190, 255], false);
        // Surface 2: translucent glass overlay overlapping surface 1.
        h.set_surface_pattern(2, 48, 36, [220, 90, 60, 140], true);
        // Surface 3: opaque window partially offscreen at bottom-right.
        h.set_surface_pattern(3, 50, 40, [60, 180, 90, 255], false);

        let mut layers = vec![
            SurfaceLayerInput {
                id: 1,
                dst_x: 12,
                dst_y: 14,
                width: 56,
                height: 44,
                transparent: false,
                content_dirty: SurfaceContentDirty::Full,
            },
            SurfaceLayerInput {
                id: 2,
                dst_x: 44,
                dst_y: 26,
                width: 48,
                height: 36,
                transparent: true,
                content_dirty: SurfaceContentDirty::Full,
            },
            SurfaceLayerInput {
                id: 3,
                dst_x: 130,
                dst_y: 96,
                width: 50,
                height: 40,
                transparent: false,
                content_dirty: SurfaceContentDirty::Full,
            },
        ];

        // Warm all 3 ring slots (frame 0 full, frames 1..2 tiny 1x1 interior pixel inside
        // window 3's upcoming sub-rect so slots 1, 2, and 0 all hold a complete base image).
        assert!(
            h.composite_and_flip(&layers, expand_transparent, true)
                .is_some()
        );
        assert_eq!(
            h.front_pixels(),
            h.independent_full_cpu_reference().as_slice()
        );
        for l in &mut layers {
            l.content_dirty = SurfaceContentDirty::Clean;
        }
        for _ in 1..SWAPCHAIN_SLOTS {
            layers[2].content_dirty = SurfaceContentDirty::Rect(PixelRect::new(6, 4, 1, 1));
            assert!(
                h.composite_and_flip(&layers, expand_transparent, true)
                    .is_some()
            );
            assert_eq!(
                h.front_pixels(),
                h.independent_full_cpu_reference().as_slice()
            );
            layers[2].content_dirty = SurfaceContentDirty::Clean;
        }

        // Idle frame MUST skip cleanly with zero damage.
        assert!(
            h.composite_and_flip(&layers, expand_transparent, true)
                .is_none()
        );

        // Step A: Partial interior update inside opaque window 3 (strictly outside window 2).
        let sub = PixelRect::new(6, 4, 14, 12);
        h.paint_surface_subrect(3, sub, [250, 230, 30, 255]);
        layers[2].content_dirty = SurfaceContentDirty::Rect(sub);
        let plan_a = h
            .composite_and_flip(&layers, expand_transparent, true)
            .expect("partial update must composite");
        assert_eq!(plan_a.damage, PixelRect::new(136, 100, 14, 12));
        assert!(!plan_a.needs_primary);
        assert_eq!(plan_a.layers.len(), 1);
        assert_eq!(plan_a.layers[0].id, 3);
        assert_eq!(
            h.front_pixels(),
            h.independent_full_cpu_reference().as_slice()
        );
        layers[2].content_dirty = SurfaceContentDirty::Clean;

        // Step B: Move translucent window 2 across 4 frames (including negative off-screen origin).
        for (nx, ny) in [(52, 32), (24, 18), (-12, -8), (38, 22)] {
            layers[1].dst_x = nx;
            layers[1].dst_y = ny;
            let plan = h
                .composite_and_flip(&layers, expand_transparent, true)
                .expect("translucent move must composite");
            assert!(plan.damaged_pixels() > 0);
            assert_eq!(
                h.front_pixels(),
                h.independent_full_cpu_reference().as_slice()
            );
        }

        // Step C: Update a small primary background region partially underneath translucent window 2.
        let bg_rect = PixelRect::new(30, 20, 20, 16);
        h.paint_primary_subrect(bg_rect, [15, 240, 200, 255]);
        h.tracker.mark_primary_dirty(Some(bg_rect));
        let plan_c = h
            .composite_and_flip(&layers, expand_transparent, true)
            .expect("primary dirty under translucent must composite");
        if expand_transparent {
            // Must expand to cover all of translucent window 2 so no double-blending occurs.
            assert!(plan_c.damage.contains_rect(PixelRect::new(38, 22, 48, 36)));
        }
        assert_eq!(
            h.front_pixels(),
            h.independent_full_cpu_reference().as_slice()
        );

        // Step D: Swap overlapping z-order (put opaque window 1 ABOVE translucent window 2).
        layers.swap(0, 1);
        let plan_d = h
            .composite_and_flip(&layers, expand_transparent, true)
            .expect("overlapping z-order swap must composite");
        assert!(plan_d.damaged_pixels() > 0);
        assert_eq!(
            h.front_pixels(),
            h.independent_full_cpu_reference().as_slice()
        );

        // Step E: Resize window 1 larger & move partially offscreen, then close window 2 completely.
        h.set_surface_pattern(1, 72, 54, [90, 60, 210, 255], false);
        layers[1].dst_x = -16;
        layers[1].dst_y = 20;
        layers[1].width = 72;
        layers[1].height = 54;
        layers[1].content_dirty = SurfaceContentDirty::Full;
        assert!(
            h.composite_and_flip(&layers, expand_transparent, true)
                .is_some()
        );
        assert_eq!(
            h.front_pixels(),
            h.independent_full_cpu_reference().as_slice()
        );
        layers[1].content_dirty = SurfaceContentDirty::Clean;

        // Remove translucent window 2.
        layers.remove(0);
        assert!(
            h.composite_and_flip(&layers, expand_transparent, true)
                .is_some()
        );
        assert_eq!(
            h.front_pixels(),
            h.independent_full_cpu_reference().as_slice()
        );

        // Subsequent idle frame skips with zero damage!
        assert!(
            h.composite_and_flip(&layers, expand_transparent, true)
                .is_none()
        );
    }
}

#[test]
fn surface_damage_tracker_zero_damage_skip_and_busy_flip_retry_preservation() {
    let mut h = SurfaceRingHarness::new(120, 80);
    h.set_surface_pattern(10, 40, 30, [180, 50, 90, 255], false);
    let mut layers = vec![SurfaceLayerInput {
        id: 10,
        dst_x: 16,
        dst_y: 12,
        width: 40,
        height: 30,
        transparent: false,
        content_dirty: SurfaceContentDirty::Full,
    }];

    // Initial render succeeds, flip is deferred (`skipped_busy`: flip_ok = false).
    let slot_before = h.back_slot();
    let plan0 = h
        .composite_and_flip(&layers, true, false)
        .expect("initial frame must plan");
    assert_eq!(plan0.back_slot, slot_before);
    assert!(h.tracker.has_unpresented_damage());

    // Calling render again on the SAME unflipped slot with zero new damage skips re-compositing!
    layers[0].content_dirty = SurfaceContentDirty::Clean;
    assert_eq!(
        h.composite_and_flip(&layers, true, false),
        None,
        "already-rendered back slot with zero new damage must not re-composite"
    );
    assert!(h.tracker.has_unpresented_damage());

    // Busy flip retry now succeeds -> front advances and subsequent idle frames skip cleanly!
    h.front_slot = slot_before;
    h.flips += 1;
    h.tracker.commit_slot_presented(slot_before);
    assert!(!h.tracker.has_unpresented_damage());
    assert_eq!(
        h.front_pixels(),
        h.independent_full_cpu_reference().as_slice()
    );

    for _ in 0..5 {
        assert_eq!(
            h.composite_and_flip(&layers, true, true),
            None,
            "idle ticks after present must skip compositing"
        );
    }
}
