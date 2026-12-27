use std::collections::HashMap;

use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectFlags, BackdropEffectSpec, BackdropGrant, BackdropGrantTable,
    BackdropPassSpec, BackdropRejectReason, BackdropScratchPool, MAX_BACKDROP_PASSES,
    MAX_CUMULATIVE_MARGIN_PX, MAX_UNIFORM_BYTES, ScratchSizeClass, TRUSTED_FROST_BOX_DIGEST,
    validate_backdrop_effect,
};
use cranos_runtime::compositor::{
    CompositorScene, PixelRect, SWAPCHAIN_SLOTS, WindowMapSpec, WindowProvider,
    rebuild_damaged_rect, solid_rgba,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};

struct BackdropSurface {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

struct IsolationHarness {
    w: u32,
    h: u32,
    bg: Vec<u8>,
    scene: CompositorScene,
    slots: [Vec<u8>; SWAPCHAIN_SLOTS],
    sources: HashMap<(HostWindowId, u64), BackdropSurface>,
}

impl IsolationHarness {
    fn new(w: u32, h: u32) -> Self {
        let mut bg = vec![0u8; (w as usize) * (h as usize) * 4];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let off = (y * w as usize + x) * 4;
                bg[off] = ((x * 2 + y) % 200) as u8;
                bg[off + 1] = ((x + y * 3) % 200) as u8;
                bg[off + 2] = ((40 + x + y) % 220) as u8;
                bg[off + 3] = 255;
            }
        }
        Self {
            w,
            h,
            bg,
            scene: CompositorScene::new(w, h),
            slots: [
                solid_rgba(w, h, [0, 0, 0, 255]),
                solid_rgba(w, h, [0, 0, 0, 255]),
                solid_rgba(w, h, [0, 0, 0, 255]),
            ],
            sources: HashMap::new(),
        }
    }

    fn set_source(&mut self, id: HostWindowId, color: [u8; 4]) {
        let win = self.scene.window(id).expect("mapped window");
        self.sources.insert(
            (id, win.backing_gen),
            BackdropSurface {
                width: win.surface_w,
                height: win.surface_h,
                pixels: solid_rgba(win.surface_w, win.surface_h, color),
            },
        );
    }

    fn set_source_pixels(&mut self, id: HostWindowId, pixels: Vec<u8>) {
        let win = self.scene.window(id).expect("mapped window");
        assert_eq!(
            pixels.len(),
            (win.surface_w as usize) * (win.surface_h as usize) * 4
        );
        self.sources.insert(
            (id, win.backing_gen),
            BackdropSurface {
                width: win.surface_w,
                height: win.surface_h,
                pixels,
            },
        );
    }

    fn set_bg_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        let off = ((y as usize) * (self.w as usize) + (x as usize)) * 4;
        self.bg[off..off + 4].copy_from_slice(&rgba);
    }

    fn step_frame(&mut self) -> Option<cranos_runtime::compositor::FrameSubmission> {
        let (sub, layers) = self.scene.begin_frame()?;
        for layer in &layers {
            if layer.needs_upload {
                assert!(self.scene.mark_layer_uploaded(
                    layer.window_id,
                    layer.backing_gen,
                    layer.content_rev
                ));
            }
        }
        let back = &mut self.slots[sub.back_slot];
        let sources = &self.sources;
        rebuild_damaged_rect(
            back,
            self.w,
            self.h,
            sub.damage,
            sub.read_bounds,
            &self.bg,
            &layers,
            |wid, bgen| {
                sources
                    .get(&(wid, bgen))
                    .map(|s| (s.pixels.as_slice(), s.width, s.height))
            },
        );
        assert!(self.scene.mark_queued(sub));
        let _ = self.scene.on_gpu_fence_complete(sub.gpu_fence);
        assert!(self.scene.commit_present(sub, true));
        Some(sub)
    }

    fn warm_all_slots(&mut self) {
        for _ in 0..SWAPCHAIN_SLOTS {
            assert!(self.step_frame().is_some());
        }
        assert!(self.step_frame().is_none());
    }

    fn front_pixels(&self) -> &[u8] {
        &self.slots[self.scene.front_slot()]
    }

    fn front_pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let off = ((y as usize) * (self.w as usize) + (x as usize)) * 4;
        let px = &self.front_pixels()[off..off + 4];
        [px[0], px[1], px[2], px[3]]
    }

    fn independent_stacked_full_redraw(&self) -> Vec<u8> {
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
            let r = win.effective_backdrop_margin_px() as usize;
            if r > 0 {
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
                        let dp = (y * w + x) * 4;
                        for c in 0..4 {
                            hpass[dp + c] = ((acc[c] + cnt / 2) / cnt) as u8;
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
                    let y0 = y.saturating_sub(r);
                    let y1 = (y + r + 1).min(h);
                    let cnt = (y1 - y0) as u32;
                    for x in 0..w {
                        let sx_i = x as i32 - win.dst_x;
                        if sx_i < 0 || sx_i >= win.src_crop.width as i32 {
                            continue;
                        }
                        let sx = win.src_crop.x + sx_i as u32;
                        let sp = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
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
                        let dp = (y * w + x) * 4;
                        for c in 0..4 {
                            blurred[dp + c] = ((acc[c] + cnt / 2) / cnt) as u8;
                        }
                    }
                }
                out = blurred;
            }
            let blend = win.translucent || win.opacity < 255;
            for y in 0..h {
                let sy_i = y as i32 - win.dst_y;
                if sy_i < 0 || sy_i >= win.src_crop.height as i32 {
                    continue;
                }
                let sy = win.src_crop.y + sy_i as u32;
                for x in 0..w {
                    let sx_i = x as i32 - win.dst_x;
                    if sx_i < 0 || sx_i >= win.src_crop.width as i32 {
                        continue;
                    }
                    let sx = win.src_crop.x + sx_i as u32;
                    let sp = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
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
}

#[test]
fn fail_closed_validation_rejects_prohibited_ops_limits_and_ungranted_clients() {
    let client = BackdropClientId(42);
    let grant = BackdropGrant::standard(client);

    // 1. Valid boundary spec: exactly 4 passes, 64 px cumulative margin, 256 B uniform, read-only.
    let valid_boundary = BackdropEffectSpec {
        passes: vec![
            BackdropPassSpec {
                shader_digest: 1,
                sampling_margin_px: 16,
                scale_shift: 0,
            },
            BackdropPassSpec {
                shader_digest: 2,
                sampling_margin_px: 16,
                scale_shift: 1,
            },
            BackdropPassSpec {
                shader_digest: 3,
                sampling_margin_px: 16,
                scale_shift: 2,
            },
            BackdropPassSpec {
                shader_digest: 4,
                sampling_margin_px: 16,
                scale_shift: 0,
            },
        ],
        uniform_bytes: MAX_UNIFORM_BYTES,
        flags: BackdropEffectFlags::READ_ONLY,
        protected_fallback_rgba: Some([11, 22, 33, 40]),
    };
    let ok = validate_backdrop_effect(&valid_boundary, grant).expect("boundary spec must pass");
    assert_eq!(ok.pass_count(), MAX_BACKDROP_PASSES);
    assert_eq!(ok.cumulative_margin_px(), MAX_CUMULATIVE_MARGIN_PX);
    assert_eq!(ok.uniform_bytes(), MAX_UNIFORM_BYTES);
    // Protected fallback alpha MUST be forced opaque (255).
    assert_eq!(ok.protected_fallback_rgba(), [11, 22, 33, 255]);

    // 2. Denied capabilities: readback, storage writes, atomics, queries MUST fail closed!
    let mut denied_readback = valid_boundary.clone();
    denied_readback.flags.cpu_readback = true;
    assert_eq!(
        validate_backdrop_effect(&denied_readback, grant),
        Err(BackdropRejectReason::ReadbackDenied)
    );

    let mut denied_storage = valid_boundary.clone();
    denied_storage.flags.storage_write = true;
    assert_eq!(
        validate_backdrop_effect(&denied_storage, grant),
        Err(BackdropRejectReason::StorageWriteDenied)
    );

    let mut denied_atomics = valid_boundary.clone();
    denied_atomics.flags.atomics = true;
    assert_eq!(
        validate_backdrop_effect(&denied_atomics, grant),
        Err(BackdropRejectReason::AtomicsDenied)
    );

    let mut denied_queries = valid_boundary.clone();
    denied_queries.flags.queries = true;
    assert_eq!(
        validate_backdrop_effect(&denied_queries, grant),
        Err(BackdropRejectReason::QueriesDenied)
    );

    // 3. Pass count limits: 0 passes and > 4 passes rejected.
    let empty_passes = BackdropEffectSpec {
        passes: Vec::new(),
        uniform_bytes: 0,
        flags: BackdropEffectFlags::READ_ONLY,
        protected_fallback_rgba: None,
    };
    assert_eq!(
        validate_backdrop_effect(&empty_passes, grant),
        Err(BackdropRejectReason::EmptyPassList)
    );

    let mut five_passes = valid_boundary.clone();
    five_passes.passes.push(BackdropPassSpec {
        shader_digest: 5,
        sampling_margin_px: 0,
        scale_shift: 0,
    });
    assert_eq!(
        validate_backdrop_effect(&five_passes, grant),
        Err(BackdropRejectReason::TooManyPasses {
            requested: 5,
            max: 4
        })
    );

    // 4. Cumulative sampling margin > 64 px rejected (including u32 overflow protection).
    let mut margin_65 = valid_boundary.clone();
    margin_65.passes[3].sampling_margin_px = 17;
    assert_eq!(
        validate_backdrop_effect(&margin_65, grant),
        Err(BackdropRejectReason::SamplingMarginExceeded {
            requested_px: 65,
            max_px: 64
        })
    );

    // 5. Uniform block > 256 B rejected.
    let mut big_uniform = valid_boundary.clone();
    big_uniform.uniform_bytes = MAX_UNIFORM_BYTES + 1;
    assert_eq!(
        validate_backdrop_effect(&big_uniform, grant),
        Err(BackdropRejectReason::UniformBlockTooLarge {
            requested_bytes: 257,
            max_bytes: 256,
        })
    );

    // 6. Untrusted zero shader digest rejected.
    let mut zero_digest = valid_boundary.clone();
    zero_digest.passes[1].shader_digest = 0;
    assert_eq!(
        validate_backdrop_effect(&zero_digest, grant),
        Err(BackdropRejectReason::UntrustedShaderDigest)
    );

    // 7. Per-app grant enforcement: ungranted client is rejected fail-closed; misconfigured
    //    grants cannot exceed hard static caps; revoked client is rejected immediately.
    let mut table = BackdropGrantTable::new();
    assert_eq!(
        table.validate_for_client(client, &valid_boundary),
        Err(BackdropRejectReason::CapabilityNotGranted)
    );
    table.grant(BackdropGrant {
        client_id: client,
        max_passes: 99,
        max_margin_px: 512,
        max_scratch_bytes: u64::MAX,
    });
    // Static limits MUST still clamp an overly generous grant!
    assert_eq!(
        table.validate_for_client(client, &five_passes),
        Err(BackdropRejectReason::TooManyPasses {
            requested: 5,
            max: 4
        })
    );
    assert_eq!(
        table.validate_for_client(client, &margin_65),
        Err(BackdropRejectReason::SamplingMarginExceeded {
            requested_px: 65,
            max_px: 64
        })
    );
    assert!(table.validate_for_client(client, &valid_boundary).is_ok());

    assert!(table.revoke(client));
    assert_eq!(
        table.validate_for_client(client, &valid_boundary),
        Err(BackdropRejectReason::CapabilityNotGranted)
    );
}

#[test]
fn stacked_translucency_propagates_damage_upward_and_matches_full_redraw() {
    let mut h = IsolationHarness::new(140, 100);
    let c1 = BackdropClientId(10);
    let c2 = BackdropClientId(20);
    h.scene.grant_backdrop(BackdropGrant::standard(c1));
    h.scene.grant_backdrop(BackdropGrant::standard(c2));

    // Bottom translucent glass panel L1 covering x=[20..80), y=[16..64), radius = 4.
    let w1 = HostWindowId(101);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w1,
        run_id: RunId(c1.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 101 },
        title: "GlassLower".into(),
        dst_x: 20,
        dst_y: 16,
        width: 60,
        height: 48,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    h.set_source(w1, [30, 50, 70, 110]);
    h.scene
        .set_window_backdrop_effect(w1, BackdropEffectSpec::box_frost(4))
        .expect("L1 granted backdrop");

    // Top stacked translucent glass panel L2 covering x=[40..104), y=[26..78), radius = 3.
    let w2 = HostWindowId(102);
    assert!(h.scene.map_window(WindowMapSpec {
        id: w2,
        run_id: RunId(c2.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 102 },
        title: "GlassUpper".into(),
        dst_x: 40,
        dst_y: 26,
        width: 64,
        height: 52,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    h.set_source(w2, [80, 30, 50, 120]);
    h.scene
        .set_window_backdrop_effect(w2, BackdropEffectSpec::box_frost(3))
        .expect("L2 granted backdrop");

    h.warm_all_slots();
    let before = h.front_pixels().to_vec();
    assert_eq!(before, h.independent_stacked_full_redraw());

    // Mutate a 3x9 background strip at x=[34..37), y=[36..45): strictly outside L2's direct
    // sampling radius (x=36 is 4 px left of L2's x=40 edge, beyond L2's r=3!), so L2 can ONLY
    // see this change via stacked L1->L2 propagation:
    // - L1 (r=4) expands (34,36,3,9) -> (30,32,11,17), reaching x=40 inside L2;
    // - L2 (r=3) propagates upward -> (30,29,14,23), reaching x=43 inside L2;
    // - Top-to-bottom read_bounds expands by r=3 then r=4 -> (23,22,28,37).
    for y in 36..45u32 {
        for x in 34..37u32 {
            h.set_bg_pixel(x, y, [255, 250, 10, 255]);
        }
    }
    h.scene.mark_background_dirty(PixelRect::new(34, 36, 3, 9));

    let sub = h.step_frame().expect("stacked upward damage frame");
    assert_eq!(sub.damage, PixelRect::new(30, 29, 14, 23));
    assert_eq!(sub.read_bounds, PixelRect::new(23, 22, 28, 37));

    // Pixel (41, 40) lies strictly inside L2 (5 px right of the mutated strip, unreachable
    // by L2's own r=3 without stacked L1->L2 upward propagation!) and MUST have updated!
    let off_l2 = (40usize * 140 + 41) * 4;
    assert_ne!(
        &h.front_pixels()[off_l2..off_l2 + 4],
        &before[off_l2..off_l2 + 4],
        "stacked upper glass pixel must reflect upward-propagated damage from lower glass"
    );
    assert_eq!(
        h.front_pixels(),
        h.independent_stacked_full_redraw().as_slice(),
        "incremental stacked translucency rebuild must match independent full redraw byte-for-byte"
    );
}

#[test]
fn protected_content_substitution_prevents_secret_leak_across_stacked_backdrop_layers() {
    let run_scene = |secret_a: [u8; 4], secret_b: [u8; 4]| -> (Vec<u8>, u64) {
        let mut h = IsolationHarness::new(160, 120);
        let c_prot = BackdropClientId(1);
        let c_plain = BackdropClientId(2);
        let c_glass1 = BackdropClientId(3);
        let c_glass2 = BackdropClientId(4);
        h.scene.grant_backdrop(BackdropGrant::standard(c_glass1));
        h.scene.grant_backdrop(BackdropGrant::standard(c_glass2));

        // 1. Protected surface P covering x=[20..80), y=[20..70) filled with secret checkerboard.
        let w_prot = HostWindowId(1);
        assert!(h.scene.map_window(WindowMapSpec {
            id: w_prot,
            run_id: RunId(c_prot.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 1 },
            title: "PasswordVault".into(),
            dst_x: 20,
            dst_y: 20,
            width: 60,
            height: 50,
            translucent: false,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        let mut prot_px = vec![0u8; 60 * 50 * 4];
        for y in 0..50usize {
            for x in 0..60usize {
                let off = (y * 60 + x) * 4;
                let c = if (x + y) % 2 == 0 { secret_a } else { secret_b };
                prot_px[off..off + 4].copy_from_slice(&c);
            }
        }
        h.set_source_pixels(w_prot, prot_px);
        assert!(h.scene.set_window_protected(w_prot, true));

        // 2. Plain translucent window (NO backdrop effect) partially over P: tests that taint
        //    persists through plain alpha-blending and cannot bypass protected redaction!
        let w_plain = HostWindowId(2);
        assert!(h.scene.map_window(WindowMapSpec {
            id: w_plain,
            run_id: RunId(c_plain.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 2 },
            title: "PlainTint".into(),
            dst_x: 50,
            dst_y: 20,
            width: 35,
            height: 50,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(w_plain, [20, 20, 20, 90]);

        // 3. Translucent backdrop glass G1 overlapping the right half of P (and extending right
        //    onto unprotected background x=[80..135)), radius = 6!
        let w_g1 = HostWindowId(3);
        assert!(h.scene.map_window(WindowMapSpec {
            id: w_g1,
            run_id: RunId(c_glass1.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 3 },
            title: "GlassOverlay1".into(),
            dst_x: 45,
            dst_y: 16,
            width: 90,
            height: 64,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(w_g1, [35, 45, 55, 130]);
        let mut spec1 = BackdropEffectSpec::box_frost(6);
        spec1.protected_fallback_rgba = Some([24, 28, 36, 255]);
        h.scene.set_window_backdrop_effect(w_g1, spec1).unwrap();

        // 4. Second stacked backdrop glass G2 sitting above G1 and reaching across P's edge,
        //    radius = 5!
        let w_g2 = HostWindowId(4);
        assert!(h.scene.map_window(WindowMapSpec {
            id: w_g2,
            run_id: RunId(c_glass2.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 4 },
            title: "GlassOverlay2".into(),
            dst_x: 35,
            dst_y: 45,
            width: 80,
            height: 55,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(w_g2, [50, 30, 60, 120]);
        let mut spec2 = BackdropEffectSpec::box_frost(5);
        spec2.protected_fallback_rgba = Some([24, 28, 36, 255]);
        h.scene.set_window_backdrop_effect(w_g2, spec2).unwrap();

        assert!(h.step_frame().is_some());
        (h.front_pixels().to_vec(), h.scene.protected_substitutions())
    };

    // Information-flow non-interference proof: render identical scenes with two completely
    // opposite secret patterns inside the protected surface!
    let (frame_secret_1, subs_1) = run_scene([255, 0, 255, 255], [0, 255, 0, 255]);
    let (frame_secret_2, subs_2) = run_scene([5, 10, 15, 255], [240, 220, 180, 255]);
    assert!(
        subs_1 >= 2,
        "both stacked backdrop layers must record protected substitution"
    );
    assert_eq!(subs_1, subs_2);

    // A. Uncovered pixels of protected window P (e.g. x=[20..35), y=[20..45)) MUST still display
    //    the real protected content on screen (so the user sees their password/DRM window!).
    let uncovered_off = (30usize * 160 + 25) * 4;
    assert_ne!(
        &frame_secret_1[uncovered_off..uncovered_off + 4],
        &frame_secret_2[uncovered_off..uncovered_off + 4],
        "uncovered protected window region must still render real protected pixels"
    );

    // B. EVERY SINGLE PIXEL covered by backdrop glass G1 (x=[45..135), y=[16..80)) OR stacked
    //    backdrop glass G2 (x=[35..115), y=[45..100)) — including directly on top of P AND
    //    inside the ±6 px blur halo adjacent to P's border — MUST be 100% BIT-EXACT between
    //    the two completely different secret patterns (ZERO leaked bits)!
    for y in 0..120usize {
        for x in 0..160usize {
            let in_g1 = (45..135).contains(&x) && (16..80).contains(&y);
            let in_g2 = (35..115).contains(&x) && (45..100).contains(&y);
            if in_g1 || in_g2 {
                let off = (y * 160 + x) * 4;
                assert_eq!(
                    &frame_secret_1[off..off + 4],
                    &frame_secret_2[off..off + 4],
                    "protected content leaked into backdrop pixel ({x}, {y})"
                );
            }
        }
    }

    // C. Non-protected backdrop region strictly outside P's influence (e.g. x=115, y=30 inside G1,
    //    35 px right of P) MUST still sample the real non-protected background!
    let mut h_bg_a = IsolationHarness::new(160, 120);
    let mut h_bg_b = IsolationHarness::new(160, 120);
    for (h, bg_col) in [
        (&mut h_bg_a, [10, 20, 30, 255]),
        (&mut h_bg_b, [230, 240, 250, 255]),
    ] {
        h.bg = solid_rgba(160, 120, bg_col);
        let c = BackdropClientId(7);
        h.scene.grant_backdrop(BackdropGrant::standard(c));
        let wp = HostWindowId(1);
        assert!(h.scene.map_window(WindowMapSpec {
            id: wp,
            run_id: RunId(1),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 1 },
            title: "Prot".into(),
            dst_x: 10,
            dst_y: 10,
            width: 40,
            height: 40,
            translucent: false,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(wp, [255, 0, 0, 255]);
        assert!(h.scene.set_window_protected(wp, true));

        let wg = HostWindowId(2);
        assert!(h.scene.map_window(WindowMapSpec {
            id: wg,
            run_id: RunId(c.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 2 },
            title: "Glass".into(),
            dst_x: 30,
            dst_y: 10,
            width: 100,
            height: 60,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(wg, [30, 30, 30, 120]);
        h.scene
            .set_window_backdrop_effect(wg, BackdropEffectSpec::box_frost(4))
            .unwrap();
        assert!(h.step_frame().is_some());
    }
    // Over non-protected background at (110, 30), G1 reflects the real background change!
    assert_ne!(h_bg_a.front_pixel(110, 30), h_bg_b.front_pixel(110, 30));
    // Directly over protected window at (35, 30), G1 reflects ONLY redaction (identical!).
    assert_eq!(h_bg_a.front_pixel(35, 30), h_bg_b.front_pixel(35, 30));
}

#[test]
fn scratch_pool_enforces_size_class_and_global_caps_and_reclaims_on_100_client_deaths() {
    // 1. Direct size-class, per-surface, and global cap enforcement.
    let mut pool = BackdropScratchPool::with_class_caps(
        12 << 20, // 12 MiB global cap
        8 << 20,  // 8 MiB per-surface cap
        [2, 2, 1, 1],
    );
    let c1 = BackdropClientId(1);
    let c2 = BackdropClientId(2);

    // Oversized > 8 MiB per-surface cap rejected fail-closed.
    assert_eq!(
        pool.acquire(c1, HostWindowId(1), 9 << 20, 16 << 20),
        Err(BackdropRejectReason::PerSurfaceScratchCapExceeded {
            requested_bytes: 16 << 20,
            cap_bytes: 8 << 20,
        })
    );
    // Size-class exhaustion on Small (cap = 2 slots of 256 KiB).
    let l1 = pool
        .acquire(c1, HostWindowId(1), 100 << 10, 8 << 20)
        .unwrap();
    let l2 = pool
        .acquire(c1, HostWindowId(2), 200 << 10, 8 << 20)
        .unwrap();
    assert_eq!(l1.class(), ScratchSizeClass::Small);
    assert_eq!(l2.class(), ScratchSizeClass::Small);
    assert_eq!(
        pool.acquire(c2, HostWindowId(3), 128 << 10, 8 << 20),
        Err(BackdropRejectReason::SizeClassExhausted {
            class: ScratchSizeClass::Small,
        })
    );
    // Large (8 MiB) + Medium (2 MiB) + 2*Small (512 KiB) = 10.5 MiB <= 12 MiB fits,
    // then another Medium (2 MiB) exceeds global 12 MiB cap!
    let l3 = pool.acquire(c2, HostWindowId(4), 6 << 20, 8 << 20).unwrap();
    assert_eq!(l3.class(), ScratchSizeClass::Large);
    let l4 = pool.acquire(c2, HostWindowId(5), 1 << 20, 8 << 20).unwrap();
    assert_eq!(l4.class(), ScratchSizeClass::Medium);
    assert_eq!(
        pool.acquire(c2, HostWindowId(6), 1 << 20, 8 << 20),
        Err(BackdropRejectReason::GlobalScratchCapExceeded {
            requested_bytes: 2 << 20,
            available_bytes: (12 << 20) - ((8 << 20) + (2 << 20) + (512 << 10)),
            cap_bytes: 12 << 20,
        })
    );
    assert!(pool.release(l1));
    assert!(pool.release(l2));
    assert_eq!(pool.reclaim_client(c2), (8 << 20) + (2 << 20));
    assert_eq!(pool.stats().used_bytes, 0);
    assert_eq!(pool.stats().live_leases, 0);
    assert_eq!(pool.stats().class_used_slots, [0, 0, 0, 0]);

    // 2. End-to-end CompositorScene 100-cycle client spawn -> grant -> multi-window backdrop
    //    allocation -> client crash/death churn: ZERO leaked scratch bytes or grants!
    let mut scene = CompositorScene::with_backdrop_pool(
        1920,
        1080,
        BackdropScratchPool::new(24 << 20, 16 << 20),
    );
    let mut next_wid = 1000u64;
    for cycle in 1..=100u64 {
        let client = BackdropClientId(cycle);
        scene.grant_backdrop(BackdropGrant::standard(client));

        let wid_a = HostWindowId(next_wid);
        next_wid += 1;
        let wid_b = HostWindowId(next_wid);
        next_wid += 1;
        for (wid, w, h) in [(wid_a, 400, 300), (wid_b, 800, 600)] {
            assert!(scene.map_window(WindowMapSpec {
                id: wid,
                run_id: RunId(client.0),
                menu_owner: None,
                provider: WindowProvider::Native { node_id: wid.0 },
                title: "Ephemeral".into(),
                dst_x: 20,
                dst_y: 20,
                width: w,
                height: h,
                translucent: true,
                opacity: 255,
                backdrop_blur_radius: 0,
            }));
            scene
                .set_window_backdrop_effect(
                    wid,
                    BackdropEffectSpec {
                        passes: vec![
                            BackdropPassSpec {
                                shader_digest: TRUSTED_FROST_BOX_DIGEST,
                                sampling_margin_px: 12,
                                scale_shift: 1,
                            },
                            BackdropPassSpec {
                                shader_digest: TRUSTED_FROST_BOX_DIGEST ^ 1,
                                sampling_margin_px: 12,
                                scale_shift: 1,
                            },
                        ],
                        uniform_bytes: 64,
                        flags: BackdropEffectFlags::READ_ONLY,
                        protected_fallback_rgba: None,
                    },
                )
                .expect("client backdrop reservation must succeed");
        }
        assert!(scene.backdrop_scratch_stats().used_bytes > 0);
        assert_eq!(scene.backdrop_scratch_stats().live_leases, 2);

        // Simulate abrupt client death without graceful window close!
        let freed = scene.on_client_died(client);
        assert!(
            freed > 0,
            "cycle {cycle}: client death must reclaim scratch bytes"
        );
        let st = scene.backdrop_scratch_stats();
        assert_eq!(
            st.used_bytes, 0,
            "cycle {cycle}: leaked scratch bytes after client death"
        );
        assert_eq!(
            st.live_leases, 0,
            "cycle {cycle}: leaked scratch lease after client death"
        );
        assert_eq!(st.class_used_slots, [0, 0, 0, 0]);
        assert!(!scene.backdrop_grants().is_granted(client));
        assert!(scene.windows().is_empty());
    }
    let final_stats = scene.backdrop_scratch_stats();
    assert_eq!(final_stats.used_bytes, 0);
    assert_eq!(final_stats.client_death_reclaims, 100);
    assert_eq!(final_stats.total_allocs, 200);
    assert_eq!(final_stats.total_reclaims, 200);
}

#[test]
fn zero_margin_backdrop_redacts_protected_and_revoke_or_oversized_resize_degrades_cleanly() {
    // 1. Even a 0-px margin backdrop shader (e.g. tint/color-matrix) MUST substitute protected
    //    content beneath it so protected pixels never bleed through.
    let run_zero_margin = |secret: [u8; 4]| -> Vec<u8> {
        let mut h = IsolationHarness::new(96, 64);
        let client = BackdropClientId(9);
        h.scene.grant_backdrop(BackdropGrant::standard(client));

        let wp = HostWindowId(1);
        assert!(h.scene.map_window(WindowMapSpec {
            id: wp,
            run_id: RunId(1),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 1 },
            title: "Secret".into(),
            dst_x: 10,
            dst_y: 10,
            width: 40,
            height: 40,
            translucent: false,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(wp, secret);
        assert!(h.scene.set_window_protected(wp, true));

        let wb = HostWindowId(2);
        assert!(h.scene.map_window(WindowMapSpec {
            id: wb,
            run_id: RunId(client.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 2 },
            title: "ZeroMarginTint".into(),
            dst_x: 20,
            dst_y: 10,
            width: 40,
            height: 40,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
        h.set_source(wb, [40, 60, 80, 128]);
        h.scene
            .set_window_backdrop_effect(
                wb,
                BackdropEffectSpec {
                    passes: vec![BackdropPassSpec {
                        shader_digest: 0xDEAD_BEEF,
                        sampling_margin_px: 0,
                        scale_shift: 0,
                    }],
                    uniform_bytes: 16,
                    flags: BackdropEffectFlags::READ_ONLY,
                    protected_fallback_rgba: Some([18, 22, 28, 255]),
                },
            )
            .expect("0-margin backdrop effect must validate");
        assert!(h.step_frame().is_some());
        h.front_pixels().to_vec()
    };

    let f_a = run_zero_margin([255, 0, 128, 255]);
    let f_b = run_zero_margin([0, 255, 64, 255]);
    for y in 10..50usize {
        for x in 20..60usize {
            let off = (y * 96 + x) * 4;
            assert_eq!(&f_a[off..off + 4], &f_b[off..off + 4]);
        }
    }
    // Uncovered left strip x=[10..20) still renders real protected content.
    let uncovered = (25usize * 96 + 15) * 4;
    assert_ne!(
        &f_a[uncovered..uncovered + 4],
        &f_b[uncovered..uncovered + 4]
    );

    // 2. Resizing a backdrop window past its per-surface scratch cap degrades cleanly and
    //    reclaims scratch; revoking a client's grant immediately clears effects + scratch.
    let mut scene = CompositorScene::with_backdrop_pool(
        1920,
        1080,
        BackdropScratchPool::new(16 << 20, 2 << 20), // 2 MiB per-surface cap
    );
    let client = BackdropClientId(77);
    scene.grant_backdrop(BackdropGrant {
        client_id: client,
        max_passes: 4,
        max_margin_px: 32,
        max_scratch_bytes: 2 << 20,
    });
    let wid = HostWindowId(500);
    assert!(scene.map_window(WindowMapSpec {
        id: wid,
        run_id: RunId(client.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 500 },
        title: "ResizableGlass".into(),
        dst_x: 0,
        dst_y: 0,
        width: 200,
        height: 200,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    }));
    scene
        .set_window_backdrop_effect(wid, BackdropEffectSpec::box_frost(8))
        .expect("200x200 fits inside 2 MiB cap");
    assert!(scene.backdrop_scratch_stats().used_bytes > 0);
    assert!(scene.window(wid).unwrap().has_backdrop_effect());

    // Resize to 1920x1080 (requires > 16 MiB ping-pong, exceeding 2 MiB cap) -> degrades cleanly!
    assert!(scene.resize_window(wid, 1920, 1080).is_some());
    assert!(!scene.window(wid).unwrap().has_backdrop_effect());
    assert_eq!(scene.backdrop_scratch_stats().used_bytes, 0);
    assert!(scene.backdrop_denied_requests() >= 1);

    // Resize back down, re-attach, then revoke grant -> strips effect + reclaims scratch.
    assert!(scene.resize_window(wid, 160, 120).is_some());
    scene
        .set_window_backdrop_effect(wid, BackdropEffectSpec::box_frost(4))
        .expect("160x120 fits");
    let reclaimed = scene.revoke_backdrop(client);
    assert!(reclaimed > 0);
    assert!(!scene.window(wid).unwrap().has_backdrop_effect());
    assert_eq!(scene.backdrop_scratch_stats().used_bytes, 0);
    assert_eq!(
        scene.set_window_backdrop_effect(wid, BackdropEffectSpec::box_frost(4)),
        Err(BackdropRejectReason::CapabilityNotGranted)
    );
}
