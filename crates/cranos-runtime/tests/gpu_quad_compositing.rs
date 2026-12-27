#![forbid(unsafe_code)]

use cranos_runtime::backdrop_effect::validate_backdrop_wgsl_source;
use cranos_runtime::compositor::{
    PixelRect, SurfaceContentDirty, composite_layer_rgba, solid_rgba,
};
use cranos_runtime::quad_compositor::{
    QUAD_COMPOSITE_UNIFORM_BYTES, QUAD_COMPOSITE_WGSL, QuadCompositeUniform, QuadDamageCompositor,
    QuadFramePlan, QuadLayerDesc, rasterize_quad_draw_pitched_rgba,
};

fn reference_full_composite(
    w: u32,
    h: u32,
    primary: &[u8],
    layers: &[(QuadLayerDesc, &[u8])],
) -> Vec<u8> {
    let mut out = primary.to_vec();
    let full = PixelRect::new(0, 0, w, h);
    for (desc, px) in layers {
        composite_layer_rgba(
            &mut out,
            w,
            h,
            full,
            px,
            desc.width,
            desc.height,
            PixelRect::new(0, 0, desc.width, desc.height),
            desc.dst_x,
            desc.dst_y,
            255,
            desc.transparent,
        );
    }
    out
}

#[test]
fn quad_wgsl_policy_uniform_roundtrip_and_ndc_vertices() {
    let digest = validate_backdrop_wgsl_source(QUAD_COMPOSITE_WGSL)
        .expect("QUAD_COMPOSITE_WGSL must satisfy restricted read-only WGSL policy");
    assert_ne!(digest, 0);

    let u = QuadCompositeUniform {
        dst_x: -12,
        dst_y: 24,
        dst_w: 160,
        dst_h: 90,
        src_x: 4,
        src_y: 8,
        src_w: 160,
        src_h: 90,
    };
    let enc = u.to_le_bytes();
    assert_eq!(enc.len(), QUAD_COMPOSITE_UNIFORM_BYTES);
    assert_eq!(QuadCompositeUniform::from_le_bytes(&enc), Some(u));

    let ndc = u.to_ndc_uv_f32_bytes(320, 180, 160, 90);
    assert_eq!(ndc.len(), QUAD_COMPOSITE_UNIFORM_BYTES);
}

#[test]
fn quad_compositor_multilayer_zorder_damage_culling_and_bit_exact_premul_parity() {
    let (w, h) = (160u32, 120u32);
    let mut comp = QuadDamageCompositor::new(w, h);
    let mut plan = QuadFramePlan::default();

    let primary = solid_rgba(w, h, [18, 28, 44, 255]);
    let mut win_a = solid_rgba(64, 48, [40, 120, 200, 255]);
    let win_b = solid_rgba(64, 48, [90, 30, 50, 128]);
    let win_c = solid_rgba(32, 32, [200, 180, 20, 255]);

    let make_layers = |dirty_a: SurfaceContentDirty,
                       dirty_b: SurfaceContentDirty,
                       dirty_c: SurfaceContentDirty| {
        [
            QuadLayerDesc {
                id: 1,
                dst_x: 16,
                dst_y: 16,
                width: 64,
                height: 48,
                transparent: false,
                backdrop_margin_px: 0,
                content_dirty: dirty_a,
            },
            QuadLayerDesc {
                id: 2,
                dst_x: 40,
                dst_y: 28,
                width: 64,
                height: 48,
                transparent: true,
                backdrop_margin_px: 0,
                content_dirty: dirty_b,
            },
            QuadLayerDesc {
                id: 3,
                dst_x: 120,
                dst_y: 80,
                width: 32,
                height: 32,
                transparent: false,
                backdrop_margin_px: 0,
                content_dirty: dirty_c,
            },
        ]
    };

    let mut slots = [
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
    ];

    let apply_plan = |dst: &mut [u8], p: &QuadFramePlan, wa: &[u8], wb: &[u8], wc: &[u8]| {
        for draw in &p.draws {
            let (src, sw, sh) = match draw.surface_id {
                0 => (primary.as_slice(), w, h),
                1 => (wa, 64, 48),
                2 => (wb, 64, 48),
                3 => (wc, 32, 32),
                _ => continue,
            };
            rasterize_quad_draw_pitched_rgba(
                dst,
                w,
                h,
                w as usize * 4,
                src,
                sw,
                sh,
                sw as usize * 4,
                draw.scissor,
                draw.uniform,
                draw.transparent,
            );
        }
    };

    // Render initial full frame on slot 0 so slot 0 holds the baseline scene cleanly.
    let initial_layers = make_layers(
        SurfaceContentDirty::Full,
        SurfaceContentDirty::Full,
        SurfaceContentDirty::Full,
    );
    comp.sync_layers(&initial_layers);
    assert!(comp.plan_quad_frame_into(0, &mut plan));
    assert_eq!(plan.gpu_quad_draws(), 4);
    assert_eq!(plan.culled_layers, 0);
    apply_plan(&mut slots[0], &plan, &win_a, &win_b, &win_c);
    comp.commit_slot_rendered(0, plan.damage_epoch);
    comp.commit_slot_presented(0);

    // Idle frame with zero damage must skip cleanly (0 GPU quad draws).
    let clean_layers = make_layers(
        SurfaceContentDirty::Clean,
        SurfaceContentDirty::Clean,
        SurfaceContentDirty::Clean,
    );
    assert!(comp.sync_layers(&clean_layers).is_none());
    assert!(!comp.plan_quad_frame_into(0, &mut plan));

    // Mutate a small 12x12 local region inside win_a that overlaps translucent win_b,
    // strictly inside win_a's opaque bounds!
    // - Primary is occluded by opaque win_a (`needs_primary == false`)!
    // - Untouched win_c at (120, 80) is culled (`culled_layers == 1`)!
    // - Scissored translucent win_b blends strictly inside damage without double-blending!
    for y in 20..32usize {
        for x in 32..44usize {
            let off = (y * 64 + x) * 4;
            win_a[off..off + 4].copy_from_slice(&[240, 220, 40, 255]);
        }
    }
    let partial_layers = make_layers(
        SurfaceContentDirty::Rect(PixelRect::new(32, 20, 12, 12)),
        SurfaceContentDirty::Clean,
        SurfaceContentDirty::Clean,
    );
    let dmg = comp.sync_layers(&partial_layers).expect("partial damage");
    assert_eq!(dmg, PixelRect::new(48, 36, 12, 12));

    assert!(comp.plan_quad_frame_into(0, &mut plan));
    assert!(!plan.needs_primary, "opaque win_a covers damage");
    assert_eq!(plan.culled_layers, 1, "untouched win_c must be culled");
    assert_eq!(
        plan.gpu_quad_draws(),
        2,
        "only win_a + scissored win_b draw"
    );
    assert_eq!(plan.draws[0].surface_id, 1);
    assert_eq!(plan.draws[0].scissor, PixelRect::new(48, 36, 12, 12));
    assert_eq!(plan.draws[1].surface_id, 2);
    assert_eq!(plan.draws[1].scissor, PixelRect::new(48, 36, 12, 12));
    assert!(plan.draws[1].transparent);

    apply_plan(&mut slots[0], &plan, &win_a, &win_b, &win_c);
    comp.commit_slot_rendered(0, plan.damage_epoch);
    comp.commit_slot_presented(0);

    let expected = reference_full_composite(
        w,
        h,
        &primary,
        &[
            (partial_layers[0], win_a.as_slice()),
            (partial_layers[1], win_b.as_slice()),
            (partial_layers[2], win_c.as_slice()),
        ],
    );
    assert_eq!(
        slots[0], expected,
        "scissored GPU textured-quad partial update must match full reference redraw byte-for-byte"
    );

    // Also verify pitched (128-byte aligned Turing row stride) rasterization matches tight packing!
    let pitch = (w as usize * 4).next_multiple_of(128);
    let mut pitched_dst = vec![0u8; pitch * h as usize];
    for y in 0..h as usize {
        pitched_dst[y * pitch..y * pitch + w as usize * 4]
            .copy_from_slice(&primary[y * w as usize * 4..(y + 1) * w as usize * 4]);
    }
    comp.mark_full_damage();
    assert!(comp.plan_quad_frame_into(1, &mut plan));
    for draw in &plan.draws {
        let (src, sw, sh) = match draw.surface_id {
            0 => (primary.as_slice(), w, h),
            1 => (win_a.as_slice(), 64, 48),
            2 => (win_b.as_slice(), 64, 48),
            3 => (win_c.as_slice(), 32, 32),
            _ => continue,
        };
        rasterize_quad_draw_pitched_rgba(
            &mut pitched_dst,
            w,
            h,
            pitch,
            src,
            sw,
            sh,
            sw as usize * 4,
            draw.scissor,
            draw.uniform,
            draw.transparent,
        );
    }
    for y in 0..h as usize {
        assert_eq!(
            &pitched_dst[y * pitch..y * pitch + w as usize * 4],
            &expected[y * w as usize * 4..(y + 1) * w as usize * 4],
            "pitched row {y} must match tight reference byte-for-byte"
        );
    }
}

#[test]
fn upward_damage_propagation_resize_and_zorder_invalidation() {
    let (w, h) = (160u32, 120u32);
    let mut comp = QuadDamageCompositor::new(w, h);
    let mut plan = QuadFramePlan::default();

    let layers = [
        QuadLayerDesc {
            id: 10,
            dst_x: 20,
            dst_y: 20,
            width: 50,
            height: 40,
            transparent: true,
            backdrop_margin_px: 4,
            content_dirty: SurfaceContentDirty::Full,
        },
        QuadLayerDesc {
            id: 20,
            dst_x: 38,
            dst_y: 26,
            width: 50,
            height: 40,
            transparent: true,
            backdrop_margin_px: 3,
            content_dirty: SurfaceContentDirty::Full,
        },
    ];
    comp.sync_layers(&layers);
    assert!(comp.plan_quad_frame_into(0, &mut plan));
    comp.commit_slot_rendered(0, plan.damage_epoch);
    comp.commit_slot_presented(0);

    // Mutate primary background at x=[32..35) — 4 px left of layer 20 (x=38, r=3):
    // propagates upward through layer 10 (r=4 -> reaches x=39 inside layer 20) into layer 20 (r=3 -> x=42)!
    comp.mark_primary_dirty(Some(PixelRect::new(32, 32, 3, 6)));
    assert!(comp.plan_quad_frame_into(0, &mut plan));
    assert!(
        plan.damage.right() >= 42,
        "upward propagation into layer 20"
    );
    assert_eq!(plan.gpu_quad_draws(), 3, "primary + layer 10 + layer 20");
    comp.commit_slot_rendered(0, plan.damage_epoch);
    comp.commit_slot_presented(0);

    // Z-order reorder damages the overlapping intersection between layer 10 and layer 20.
    let swapped = [
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers[1]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers[0]
        },
    ];
    let swap_dmg = comp.sync_layers(&swapped).expect("z-order swap damage");
    assert_eq!(swap_dmg, PixelRect::new(38, 26, 32, 34));

    // Resize invalidates all slots cleanly to full new dimensions.
    comp.resize(320, 240);
    assert!(comp.plan_quad_frame_into(0, &mut plan));
    assert_eq!(plan.damage, PixelRect::new(0, 0, 320, 240));
    assert!(plan.needs_primary);
}
