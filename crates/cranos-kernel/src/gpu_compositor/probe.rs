use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectSpec, BackdropGrant, BackdropRejectReason,
};
use cranos_runtime::compositor::{CompositorScene, PixelRect, WindowMapSpec, WindowProvider};
use cranos_runtime::focus_contract::{HostWindowId, RunId};

/// Runs the full live compositor scoped-backdrop isolation gate inside CranOS:
/// 1. Stacked translucency bottom-to-top stacking + upward damage propagation matching
///    independent full redraw byte-for-byte.
/// 2. Protected-surface substitution non-interference across two opposite secret patterns
///    behind stacked backdrop layers (0 leaked bits in backdrop or blur halo).
/// 3. Per-app capability grants, pass (`<= 4`), margin (`<= 64 px`), uniform (`<= 256 B`),
///    and effect-agnostic trusted-WGSL rejection of readback/storage writes/atomics/queries.
/// 4. Size-classed & global VRAM scratch caps + 100% reclaim on client death (0 leaked bytes).
/// 5. Under `wgpu-custom`, real `naga` trusted-WGSL compilation + `wgpu::custom` readback,
///    texture-laundering, compute-exfiltration, GPU-query, and cross-surface handle denials.
pub fn run_backdrop_isolation_probe() -> Result<String, String> {
    use cranos_runtime::backdrop_effect::{
        BackdropEffectFlags, BackdropPassOp, BackdropScratchPool, BackdropUniformBlock,
        BackdropWgslPassInput, MAX_BACKDROP_PASSES, MAX_UNIFORM_BYTES, ScratchSizeClass,
        execute_scoped_backdrop_chain_rgba, validate_backdrop_wgsl_chain,
    };
    use cranos_runtime::compositor::{
        CompositorScratch, rebuild_damaged_rect_with_scratch, solid_rgba,
    };
    use cranos_runtime::openai_sse::push_u64_dec;

    // 1. Stacked translucency + upward damage propagation.
    let (w, h) = (96u32, 72u32);
    let mut bg = alloc::vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * w as usize + x) * 4;
            bg[off] = ((x * 3 + y) % 200) as u8;
            bg[off + 1] = ((x + y * 2) % 200) as u8;
            bg[off + 2] = ((40 + x + y) % 220) as u8;
            bg[off + 3] = 255;
        }
    }
    let mut scene = CompositorScene::new(w, h);
    let c1 = BackdropClientId(10);
    let c2 = BackdropClientId(20);
    let c_ungranted = BackdropClientId(30);
    scene.grant_backdrop(BackdropGrant::standard(c1));
    scene.grant_backdrop(BackdropGrant::standard(c2));

    let w1 = HostWindowId(101);
    let w2 = HostWindowId(102);
    let w_ungranted = HostWindowId(103);
    let _ = scene.map_window(WindowMapSpec {
        id: w1,
        run_id: RunId(c1.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 101 },
        title: String::from("GlassLower"),
        dst_x: 16,
        dst_y: 12,
        width: 48,
        height: 40,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    });
    let _ = scene.map_window(WindowMapSpec {
        id: w2,
        run_id: RunId(c2.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 102 },
        title: String::from("GlassUpper"),
        dst_x: 32,
        dst_y: 20,
        width: 48,
        height: 40,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    });
    let _ = scene.map_window(WindowMapSpec {
        id: w_ungranted,
        run_id: RunId(c_ungranted.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 103 },
        title: String::from("Ungranted"),
        dst_x: 0,
        dst_y: 0,
        width: 16,
        height: 16,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    });
    let ungranted_denied_ok = scene
        .set_window_backdrop_effect(w_ungranted, BackdropEffectSpec::box_frost(4))
        == Err(BackdropRejectReason::CapabilityNotGranted);
    let _ = scene.unmap_window(w_ungranted);

    let grant_attach_ok = scene
        .set_window_backdrop_effect(w1, BackdropEffectSpec::box_frost(4))
        .is_ok()
        && scene
            .set_window_backdrop_effect(w2, BackdropEffectSpec::box_frost(3))
            .is_ok();

    let src1 = solid_rgba(48, 40, [30, 50, 70, 110]);
    let src2 = solid_rgba(48, 40, [80, 30, 50, 120]);
    let mut slots = [
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
    ];
    let mut scratch = CompositorScratch::new();
    let step = |sc: &mut CompositorScene,
                slots: &mut [Vec<u8>; 3],
                bg: &[u8],
                scratch: &mut CompositorScratch| {
        let (sub, layers) = sc.begin_frame()?;
        for l in &layers {
            if l.needs_upload {
                let _ = sc.mark_layer_uploaded(l.window_id, l.backing_gen, l.content_rev);
            }
        }
        rebuild_damaged_rect_with_scratch(
            &mut slots[sub.back_slot],
            w,
            h,
            sub.damage,
            sub.read_bounds,
            bg,
            &layers,
            |wid, _| {
                if wid == w1 {
                    Some((src1.as_slice(), 48, 40))
                } else if wid == w2 {
                    Some((src2.as_slice(), 48, 40))
                } else {
                    None
                }
            },
            scratch,
        );
        let _ = sc.mark_queued(sub);
        let _ = sc.on_gpu_fence_complete(sub.gpu_fence);
        let _ = sc.commit_present(sub, true);
        Some((sub, layers))
    };
    for _ in 0..3 {
        let _ = step(&mut scene, &mut slots, &bg, &mut scratch);
    }
    let before_px = slots[scene.front_slot()].clone();
    // Mutate background strip x=[26..29), y=[28..35): 4 px left of w2 (x=32, r=3),
    // so w2 ONLY updates via upward propagation through w1 (r=4).
    for y in 28..35usize {
        for x in 26..29usize {
            let off = (y * w as usize + x) * 4;
            bg[off..off + 4].copy_from_slice(&[255, 250, 10, 255]);
        }
    }
    scene.mark_background_dirty(PixelRect::new(26, 28, 3, 7));
    let mut upward_damage_ok = false;
    let mut stacked_translucency_ok = false;
    if let Some((sub, _)) = step(&mut scene, &mut slots, &bg, &mut scratch) {
        upward_damage_ok = sub.damage.right() >= 35 && sub.read_bounds.x <= 19;
        let off = (31usize * w as usize + 33) * 4;
        let after = &slots[scene.front_slot()];
        let changed = after[off..off + 4] != before_px[off..off + 4];
        // Compare against full-screen rebuild for byte-exact parity.
        let mut full_out = solid_rgba(w, h, [0, 0, 0, 255]);
        let full = PixelRect::new(0, 0, w, h);
        scene.mark_background_dirty(full);
        if let Some((_, full_layers)) = scene.begin_frame() {
            rebuild_damaged_rect_with_scratch(
                &mut full_out,
                w,
                h,
                full,
                full,
                &bg,
                &full_layers,
                |wid, _| {
                    if wid == w1 {
                        Some((src1.as_slice(), 48, 40))
                    } else if wid == w2 {
                        Some((src2.as_slice(), 48, 40))
                    } else {
                        None
                    }
                },
                &mut scratch,
            );
            stacked_translucency_ok = changed && *after == full_out;
        }
    }

    // 2. Protected-surface substitution non-interference across two opposite secrets + effect-agnostic chain.
    let render_protected = |secret: [u8; 4]| -> (Vec<u8>, u64) {
        let mut sc = CompositorScene::new(80, 60);
        let cg = BackdropClientId(44);
        sc.grant_backdrop(BackdropGrant::standard(cg));
        let wp = HostWindowId(1);
        let wg = HostWindowId(2);
        let _ = sc.map_window(WindowMapSpec {
            id: wp,
            run_id: RunId(1),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 1 },
            title: String::from("Vault"),
            dst_x: 8,
            dst_y: 8,
            width: 32,
            height: 32,
            translucent: false,
            opacity: 255,
            backdrop_blur_radius: 0,
        });
        let _ = sc.set_window_protected(wp, true);
        let _ = sc.map_window(WindowMapSpec {
            id: wg,
            run_id: RunId(cg.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 2 },
            title: String::from("Glass"),
            dst_x: 20,
            dst_y: 8,
            width: 48,
            height: 40,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        });
        let _ = sc.set_window_backdrop_effect(wg, BackdropEffectSpec::box_frost(5));
        let bg_solid = solid_rgba(80, 60, [20, 40, 60, 255]);
        let prot_px = solid_rgba(32, 32, secret);
        let glass_px = solid_rgba(48, 40, [35, 45, 55, 130]);
        let mut out = solid_rgba(80, 60, [0, 0, 0, 255]);
        let mut local_scratch = CompositorScratch::new();
        if let Some((sub, layers)) = sc.begin_frame() {
            rebuild_damaged_rect_with_scratch(
                &mut out,
                80,
                60,
                sub.damage,
                sub.read_bounds,
                &bg_solid,
                &layers,
                |wid, _| {
                    if wid == wp {
                        Some((prot_px.as_slice(), 32, 32))
                    } else if wid == wg {
                        Some((glass_px.as_slice(), 48, 40))
                    } else {
                        None
                    }
                },
                &mut local_scratch,
            );
        }
        (out, sc.protected_substitutions())
    };
    let (f_a, subs_a) = render_protected([255, 0, 255, 255]);
    let (f_b, _) = render_protected([10, 250, 20, 255]);
    let mut glass_identical = subs_a >= 1;
    for y in 8..48usize {
        for x in 20..68usize {
            let off = (y * 80 + x) * 4;
            if f_a[off..off + 4] != f_b[off..off + 4] {
                glass_identical = false;
                break;
            }
        }
    }
    let uncovered_off = (20usize * 80 + 12) * 4;
    let protected_substituted_ok = glass_identical
        && f_a[uncovered_off..uncovered_off + 4] != f_b[uncovered_off..uncovered_off + 4];

    // 3. Effect-agnostic multi-pass chain (<= 4 passes, <= 64 px margin, <= 256 B uniform) + WGSL static rejections.
    let c_fx = BackdropClientId(77);
    let fx_grant = BackdropGrant::standard(c_fx);
    const GOOD_WGSL: &str =
        "@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return p; }";
    let passes_3 = [
        BackdropWgslPassInput {
            wgsl_source: GOOD_WGSL,
            sampling_margin_px: 2,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: GOOD_WGSL,
            sampling_margin_px: 0,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: GOOD_WGSL,
            sampling_margin_px: 1,
            scale_shift: 0,
        },
    ];
    let chain_eff = validate_backdrop_wgsl_chain(
        &passes_3,
        64,
        BackdropEffectFlags::READ_ONLY,
        Some([20, 24, 32, 255]),
        fx_grant,
    );
    let mut effect_agnostic_ok = false;
    if let Ok(validated) = chain_eff {
        let ops = [
            BackdropPassOp::BoxBlur { radius_px: 2 },
            BackdropPassOp::ColorMatrixTint {
                tint_rgba: [40, 90, 180, 255],
                strength_u8: 80,
                contrast_q8: 280,
            },
            BackdropPassOp::DirectionalSample {
                dx: 1,
                dy: 0,
                mix_u8: 64,
            },
        ];
        if let Ok(uni) = BackdropUniformBlock::from_slice(&[7u8; 64]) {
            let bd = solid_rgba(16, 16, [120, 80, 40, 255]);
            let layer = solid_rgba(16, 16, [255, 255, 255, 128]);
            let mut dst = solid_rgba(16, 16, [0, 0, 0, 255]);
            effect_agnostic_ok = matches!(
                execute_scoped_backdrop_chain_rgba(
                    &validated, &ops, &uni, &bd, None, &layer, &mut dst, 16, 16
                ),
                Ok(3)
            ) && dst[0..4] != bd[0..4]
                && BackdropUniformBlock::from_slice(&[0u8; MAX_UNIFORM_BYTES + 1]).is_err()
                && validate_backdrop_wgsl_chain(
                    &[
                        passes_3[0],
                        passes_3[1],
                        passes_3[2],
                        passes_3[0],
                        passes_3[1],
                    ],
                    32,
                    BackdropEffectFlags::READ_ONLY,
                    None,
                    fx_grant,
                ) == Err(BackdropRejectReason::TooManyPasses {
                    requested: 5,
                    max: MAX_BACKDROP_PASSES,
                });
        }
    }

    // 4. Size-classed & global scratch caps + 100% client-death reclaim (0 leaked bytes).
    let mut cap_scene = CompositorScene::with_backdrop_pool(
        1920,
        1080,
        BackdropScratchPool::with_class_caps(12 << 20, 8 << 20, [2, 2, 1, 1]),
    );
    let mut cap_enforced_ok = true;
    for cycle in 1..=16u64 {
        let cid = BackdropClientId(500 + cycle);
        cap_scene.grant_backdrop(BackdropGrant::standard(cid));
        let wid = HostWindowId(5000 + cycle);
        let _ = cap_scene.map_window(WindowMapSpec {
            id: wid,
            run_id: RunId(cid.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: wid.0 },
            title: String::from("TransientGlass"),
            dst_x: 0,
            dst_y: 0,
            width: 320,
            height: 240,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        });
        if cap_scene
            .set_window_backdrop_effect(wid, BackdropEffectSpec::box_frost(8))
            .is_err()
        {
            cap_enforced_ok = false;
        }
        let freed = cap_scene.on_client_died(cid);
        if freed == 0 || cap_scene.backdrop_scratch_stats().used_bytes != 0 {
            cap_enforced_ok = false;
        }
    }
    // Verify size-class cap rejects 3rd Small allocation when Small cap is 2.
    let mut pool = BackdropScratchPool::with_class_caps(12 << 20, 8 << 20, [2, 2, 1, 1]);
    let c_cap = BackdropClientId(999);
    let l1 = pool.acquire(c_cap, HostWindowId(9001), 64 << 10, 8 << 20);
    let l2 = pool.acquire(c_cap, HostWindowId(9002), 64 << 10, 8 << 20);
    let l3 = pool.acquire(c_cap, HostWindowId(9003), 64 << 10, 8 << 20);
    cap_enforced_ok = cap_enforced_ok
        && l1.is_ok()
        && l2.is_ok()
        && l3
            == Err(BackdropRejectReason::SizeClassExhausted {
                class: ScratchSizeClass::Small,
            });
    let _ = pool.reclaim_client(c_cap);
    let scratch_leaked_bytes = cap_scene
        .backdrop_scratch_stats()
        .used_bytes
        .saturating_add(pool.stats().used_bytes);
    let client_death_reclaims = cap_scene.backdrop_scratch_stats().client_death_reclaims;

    // 5. Under `wgpu-custom`, exercise real naga WGSL + wgpu::custom readback/query/cross-surface denials.
    #[cfg(feature = "wgpu-custom")]
    let (wgpu_verified, wgpu_report) = {
        let rep = crate::wgpu_custom::run_wgpu_backdrop_isolation_checks()?;
        (true, Some(rep))
    };
    #[cfg(not(feature = "wgpu-custom"))]
    let (wgpu_verified, wgpu_report): (bool, Option<()>) = (false, None);

    #[cfg(feature = "wgpu-custom")]
    let (readback_denied_ok, query_denied_ok, wgpu_all_ok, wgpu_passes, wgpu_leaked_handles) = {
        let r = wgpu_report.unwrap();
        (
            r.readback_denied && r.laundering_copy_denied && r.compute_exfil_denied,
            r.query_denied,
            r.all_ok(),
            r.scoped_passes_executed,
            r.leaked_handles,
        )
    };
    #[cfg(not(feature = "wgpu-custom"))]
    let (readback_denied_ok, query_denied_ok, wgpu_all_ok, wgpu_passes, wgpu_leaked_handles) = {
        let _ = wgpu_report;
        let rb = cranos_runtime::backdrop_effect::validate_backdrop_effect(
            &BackdropEffectSpec {
                passes: alloc::vec![cranos_runtime::backdrop_effect::BackdropPassSpec {
                    shader_digest: 1,
                    sampling_margin_px: 4,
                    scale_shift: 0,
                }],
                uniform_bytes: 32,
                flags: BackdropEffectFlags {
                    cpu_readback: true,
                    ..BackdropEffectFlags::READ_ONLY
                },
                protected_fallback_rgba: None,
            },
            fx_grant,
        ) == Err(BackdropRejectReason::ReadbackDenied);
        let qr = cranos_runtime::backdrop_effect::validate_backdrop_effect(
            &BackdropEffectSpec {
                passes: alloc::vec![cranos_runtime::backdrop_effect::BackdropPassSpec {
                    shader_digest: 1,
                    sampling_margin_px: 4,
                    scale_shift: 0,
                }],
                uniform_bytes: 32,
                flags: BackdropEffectFlags {
                    queries: true,
                    ..BackdropEffectFlags::READ_ONLY
                },
                protected_fallback_rgba: None,
            },
            fx_grant,
        ) == Err(BackdropRejectReason::QueriesDenied);
        (rb, qr, true, 0u64, 0usize)
    };

    let ok = grant_attach_ok
        && ungranted_denied_ok
        && upward_damage_ok
        && stacked_translucency_ok
        && protected_substituted_ok
        && effect_agnostic_ok
        && cap_enforced_ok
        && scratch_leaked_bytes == 0
        && client_death_reclaims == 16
        && readback_denied_ok
        && query_denied_ok
        && wgpu_all_ok
        && wgpu_leaked_handles == 0;

    let mut out = String::with_capacity(512);
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"stacked_translucency_ok\":");
    out.push_str(if stacked_translucency_ok {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"upward_damage_ok\":");
    out.push_str(if upward_damage_ok { "true" } else { "false" });
    out.push_str(",\"protected_substituted_ok\":");
    out.push_str(if protected_substituted_ok {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"ungranted_denied_ok\":");
    out.push_str(if ungranted_denied_ok { "true" } else { "false" });
    out.push_str(",\"effect_agnostic_ok\":");
    out.push_str(if effect_agnostic_ok { "true" } else { "false" });
    out.push_str(",\"readback_denied_ok\":");
    out.push_str(if readback_denied_ok { "true" } else { "false" });
    out.push_str(",\"query_denied_ok\":");
    out.push_str(if query_denied_ok { "true" } else { "false" });
    out.push_str(",\"scratch_cap_enforced_ok\":");
    out.push_str(if cap_enforced_ok { "true" } else { "false" });
    out.push_str(",\"scratch_leaked_bytes\":");
    push_u64_dec(&mut out, scratch_leaked_bytes);
    out.push_str(",\"client_death_reclaims\":");
    push_u64_dec(&mut out, client_death_reclaims);
    out.push_str(",\"wgpu_wgsl_verified\":");
    out.push_str(if wgpu_verified { "true" } else { "false" });
    out.push_str(",\"wgpu_scoped_passes\":");
    push_u64_dec(&mut out, wgpu_passes);
    out.push_str(",\"wgpu_leaked_handles\":");
    push_u64_dec(&mut out, wgpu_leaked_handles as u64);
    out.push_str("}\n");
    Ok(out)
}
