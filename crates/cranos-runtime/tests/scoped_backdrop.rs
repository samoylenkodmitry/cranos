#![forbid(unsafe_code)]

use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectFlags, BackdropEffectSpec, BackdropGrant, BackdropPassOp,
    BackdropRejectReason, BackdropScratchPool, BackdropUniformBlock, BackdropWgslPassInput,
    MAX_BACKDROP_PASSES, MAX_CUMULATIVE_MARGIN_PX, MAX_UNIFORM_BYTES, ScratchSizeClass,
    execute_scoped_backdrop_chain_rgba, validate_backdrop_wgsl_chain,
    validate_backdrop_wgsl_source,
};
use cranos_runtime::compositor::{
    CompositorScene, CompositorScratch, PixelRect, SWAPCHAIN_SLOTS, WindowMapSpec, WindowProvider,
    rebuild_damaged_rect_with_scratch, solid_rgba,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};

const VALID_TINT_WGSL: &str = r#"
// Comment mentioning atomicAdd and textureStore must not trigger false positives!
/* Nested /* block comment mentioning var<storage, read_write> and @compute */ */
struct Params {
    tint: vec4<f32>,
    weights: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: Params;
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureSample(backdrop_tex, backdrop_smp, pos.xy);
    return vec4<f32>(mix(c.rgb, params.tint.rgb, params.weights.x), 1.0);
}
"#;

const VALID_OFFSET_WGSL: &str = r#"
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@fragment fn fs_offset(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureSample(backdrop_tex, backdrop_smp, pos.xy + vec2<f32>(1.0, 0.0));
}
"#;

#[test]
fn trusted_wgsl_static_policy_rejects_storage_writes_atomics_compute_queries_and_caps() {
    let digest_a = validate_backdrop_wgsl_source(VALID_TINT_WGSL).expect("valid read-only WGSL");
    let digest_b = validate_backdrop_wgsl_source(VALID_OFFSET_WGSL).expect("valid offset WGSL");
    assert_ne!(digest_a, 0);
    assert_ne!(digest_b, 0);
    assert_ne!(digest_a, digest_b);

    // Writable storage buffer rejected fail-closed.
    assert_eq!(
        validate_backdrop_wgsl_source(
            "@group(0) @binding(0) var<storage, read_write> buf: array<u32>; @fragment fn f() {}"
        ),
        Err(BackdropRejectReason::StorageWriteDenied)
    );
    // Writable storage texture and textureStore rejected fail-closed.
    assert_eq!(
        validate_backdrop_wgsl_source(
            "@group(0) @binding(0) var img: texture_storage_2d<rgba8unorm, write>; @fragment fn f() { textureStore(img, vec2<i32>(0), vec4<f32>(1.0)); }"
        ),
        Err(BackdropRejectReason::StorageWriteDenied)
    );
    // Atomics rejected fail-closed.
    assert_eq!(
        validate_backdrop_wgsl_source(
            "struct S { a: atomic<u32> }; @fragment fn f() { let _ = atomicAdd(&x, 1u); }"
        ),
        Err(BackdropRejectReason::AtomicsDenied)
    );
    // Compute stage rejected fail-closed.
    assert_eq!(
        validate_backdrop_wgsl_source("@compute @workgroup_size(1) fn cs() {}"),
        Err(BackdropRejectReason::ComputeStageDenied)
    );
    // Queries / ray queries / subgroups rejected fail-closed.
    assert_eq!(
        validate_backdrop_wgsl_source("@fragment fn f() { var rq: ray_query; }"),
        Err(BackdropRejectReason::QueriesDenied)
    );
    assert_eq!(
        validate_backdrop_wgsl_source("@fragment fn f() { let b = subgroupBallot(true); }"),
        Err(BackdropRejectReason::QueriesDenied)
    );
    // Empty or NUL-containing WGSL rejected fail-closed.
    assert_eq!(
        validate_backdrop_wgsl_source("   "),
        Err(BackdropRejectReason::UntrustedShaderDigest)
    );
    assert_eq!(
        validate_backdrop_wgsl_source("@fragment fn f() {}\0"),
        Err(BackdropRejectReason::UntrustedShaderDigest)
    );

    // Uniform payload cap: 256 B allowed, 257 B rejected.
    let uni_256 = BackdropUniformBlock::from_slice(&[0x5Au8; MAX_UNIFORM_BYTES])
        .expect("256 B uniform block fits");
    assert_eq!(uni_256.len(), MAX_UNIFORM_BYTES);
    assert_eq!(
        BackdropUniformBlock::from_slice(&[0x5Au8; MAX_UNIFORM_BYTES + 1]),
        Err(BackdropRejectReason::UniformBlockTooLarge {
            requested_bytes: MAX_UNIFORM_BYTES + 1,
            max_bytes: MAX_UNIFORM_BYTES,
        })
    );

    let grant = BackdropGrant::standard(BackdropClientId(11));
    let four_passes = [
        BackdropWgslPassInput {
            wgsl_source: VALID_TINT_WGSL,
            sampling_margin_px: 16,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: VALID_OFFSET_WGSL,
            sampling_margin_px: 16,
            scale_shift: 1,
        },
        BackdropWgslPassInput {
            wgsl_source: VALID_TINT_WGSL,
            sampling_margin_px: 16,
            scale_shift: 2,
        },
        BackdropWgslPassInput {
            wgsl_source: VALID_OFFSET_WGSL,
            sampling_margin_px: 16,
            scale_shift: 0,
        },
    ];
    let ok = validate_backdrop_wgsl_chain(
        &four_passes,
        MAX_UNIFORM_BYTES,
        BackdropEffectFlags::READ_ONLY,
        Some([12, 16, 20, 0]),
        grant,
    )
    .expect("4 passes, 64 px cumulative margin, 256 B uniform pass");
    assert_eq!(ok.pass_count(), MAX_BACKDROP_PASSES);
    assert_eq!(ok.cumulative_margin_px(), MAX_CUMULATIVE_MARGIN_PX);
    assert_eq!(ok.protected_fallback_rgba(), [12, 16, 20, 255]);

    // 5 passes rejected.
    let five_passes = [
        four_passes[0],
        four_passes[1],
        four_passes[2],
        four_passes[3],
        four_passes[0],
    ];
    assert_eq!(
        validate_backdrop_wgsl_chain(
            &five_passes,
            32,
            BackdropEffectFlags::READ_ONLY,
            None,
            grant,
        ),
        Err(BackdropRejectReason::TooManyPasses {
            requested: 5,
            max: MAX_BACKDROP_PASSES,
        })
    );

    // Cumulative margin > 64 px rejected.
    let mut margin_65 = four_passes;
    margin_65[3].sampling_margin_px = 17;
    assert_eq!(
        validate_backdrop_wgsl_chain(&margin_65, 32, BackdropEffectFlags::READ_ONLY, None, grant),
        Err(BackdropRejectReason::SamplingMarginExceeded {
            requested_px: 65,
            max_px: MAX_CUMULATIVE_MARGIN_PX,
        })
    );

    // Denied CPU readback flag fails closed.
    assert_eq!(
        validate_backdrop_wgsl_chain(
            &four_passes[..1],
            32,
            BackdropEffectFlags {
                cpu_readback: true,
                ..BackdropEffectFlags::READ_ONLY
            },
            None,
            grant,
        ),
        Err(BackdropRejectReason::ReadbackDenied)
    );
}

#[test]
fn effect_agnostic_multipass_chain_redacts_protected_content_before_pass_zero() {
    let grant = BackdropGrant::standard(BackdropClientId(22));
    let passes = [
        BackdropWgslPassInput {
            wgsl_source: VALID_TINT_WGSL,
            sampling_margin_px: 3,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: VALID_OFFSET_WGSL,
            sampling_margin_px: 2,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: VALID_TINT_WGSL,
            sampling_margin_px: 0,
            scale_shift: 0,
        },
    ];
    let validated = validate_backdrop_wgsl_chain(
        &passes,
        64,
        BackdropEffectFlags::READ_ONLY,
        Some([28, 32, 40, 10]),
        grant,
    )
    .expect("3-pass effect-agnostic chain validates");
    let ops = [
        BackdropPassOp::BoxBlur { radius_px: 3 },
        BackdropPassOp::DirectionalSample {
            dx: 2,
            dy: -1,
            mix_u8: 96,
        },
        BackdropPassOp::ColorMatrixTint {
            tint_rgba: [40, 120, 220, 255],
            strength_u8: 90,
            contrast_q8: 300,
        },
    ];
    let uni = BackdropUniformBlock::from_slice(&[3u8; 64]).unwrap();

    let (w, h) = (48u32, 32u32);
    let mut protected_mask = vec![0u8; (w * h) as usize];
    for y in 4..28usize {
        for x in 4..24usize {
            protected_mask[y * w as usize + x] = 1;
        }
    }
    let layer = solid_rgba(w, h, [200, 210, 220, 120]);

    let run = |secret: [u8; 4]| -> Vec<u8> {
        let mut bd = solid_rgba(w, h, [60, 90, 140, 255]);
        for y in 4..28usize {
            for x in 4..24usize {
                let off = (y * w as usize + x) * 4;
                bd[off..off + 4].copy_from_slice(&secret);
            }
        }
        let mut dst = solid_rgba(w, h, [0, 0, 0, 255]);
        let executed = execute_scoped_backdrop_chain_rgba(
            &validated,
            &ops,
            &uni,
            &bd,
            Some(&protected_mask),
            &layer,
            &mut dst,
            w,
            h,
        )
        .expect("3-pass chain executes");
        assert_eq!(executed, 3);
        dst
    };

    // Bit-exact non-interference across ALL pixels (including the ±5 px combined blur + offset
    // halo around the protected rectangle!) between two completely opposite secret patterns.
    let dst_a = run([255, 0, 255, 255]);
    let dst_b = run([0, 255, 0, 255]);
    assert_eq!(dst_a, dst_b);

    // Rejects any pass op whose runtime margin exceeds its validated pass declaration.
    let mut bad_ops = ops;
    bad_ops[0] = BackdropPassOp::BoxBlur { radius_px: 4 };
    let mut dst_err = solid_rgba(w, h, [0, 0, 0, 255]);
    assert_eq!(
        execute_scoped_backdrop_chain_rgba(
            &validated,
            &bad_ops,
            &uni,
            &dst_a,
            None,
            &layer,
            &mut dst_err,
            w,
            h,
        ),
        Err(BackdropRejectReason::SamplingMarginExceeded {
            requested_px: 4,
            max_px: 3,
        })
    );
}

#[test]
fn stacked_translucency_upward_damage_grants_and_client_death_reclaim_gate() {
    let (w, h) = (128u32, 96u32);
    let mut scene = CompositorScene::with_backdrop_pool(
        w,
        h,
        BackdropScratchPool::with_class_caps(12 << 20, 8 << 20, [2, 2, 1, 1]),
    );
    let c_low = BackdropClientId(1);
    let c_high = BackdropClientId(2);
    let c_denied = BackdropClientId(3);
    scene.grant_backdrop(BackdropGrant::standard(c_low));
    scene.grant_backdrop(BackdropGrant::standard(c_high));

    let w_low = HostWindowId(10);
    let w_high = HostWindowId(20);
    let w_denied = HostWindowId(30);
    for (wid, cid, x, y) in [
        (w_low, c_low, 16, 16),
        (w_high, c_high, 36, 24),
        (w_denied, c_denied, 8, 8),
    ] {
        assert!(scene.map_window(WindowMapSpec {
            id: wid,
            run_id: RunId(cid.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: wid.0 },
            title: "Panel".into(),
            dst_x: x,
            dst_y: y,
            width: 56,
            height: 44,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        }));
    }

    // Ungranted client fails closed and allocates 0 scratch bytes.
    assert_eq!(
        scene.set_window_backdrop_effect(w_denied, BackdropEffectSpec::box_frost(6)),
        Err(BackdropRejectReason::CapabilityNotGranted)
    );
    assert_eq!(scene.backdrop_scratch_stats().used_bytes, 0);
    assert!(scene.unmap_window(w_denied));

    // Granted stacked windows reserve size-classed scratch and propagate damage upward.
    scene
        .set_window_backdrop_effect(w_low, BackdropEffectSpec::box_frost(4))
        .unwrap();
    scene
        .set_window_backdrop_effect(w_high, BackdropEffectSpec::box_frost(3))
        .unwrap();
    assert_eq!(scene.backdrop_scratch_stats().live_leases, 2);
    assert_eq!(
        scene.backdrop_scratch_stats().class_used_slots[ScratchSizeClass::Small.index()],
        2
    );

    let mut bg = solid_rgba(w, h, [20, 30, 40, 255]);
    let src_low = solid_rgba(56, 44, [40, 60, 80, 120]);
    let src_high = solid_rgba(56, 44, [90, 40, 60, 120]);
    let mut slots = [
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
    ];
    let mut scratch = CompositorScratch::new();
    for _ in 0..SWAPCHAIN_SLOTS {
        let (sub, layers) = scene.begin_frame().unwrap();
        for l in &layers {
            if l.needs_upload {
                scene.mark_layer_uploaded(l.window_id, l.backing_gen, l.content_rev);
            }
        }
        rebuild_damaged_rect_with_scratch(
            &mut slots[sub.back_slot],
            w,
            h,
            sub.damage,
            sub.read_bounds,
            &bg,
            &layers,
            |wid, _| match wid {
                id if id == w_low => Some((src_low.as_slice(), 56, 44)),
                id if id == w_high => Some((src_high.as_slice(), 56, 44)),
                _ => None,
            },
            &mut scratch,
        );
        assert!(scene.mark_queued(sub));
        let _ = scene.on_gpu_fence_complete(sub.gpu_fence);
        assert!(scene.commit_present(sub, true));
    }

    // Mutate background 4 px left of w_high (x=30..33): only reaches w_high via w_low (r=4) -> w_high (r=3).
    for y in 30..38usize {
        for x in 30..33usize {
            let off = (y * w as usize + x) * 4;
            bg[off..off + 4].copy_from_slice(&[250, 240, 20, 255]);
        }
    }
    scene.mark_background_dirty(PixelRect::new(30, 30, 3, 8));
    let (sub, _) = scene.begin_frame().unwrap();
    assert!(
        sub.damage.right() >= 39,
        "damage must propagate into w_high"
    );
    assert!(
        sub.read_bounds.x <= 23,
        "read_bounds must expand top-to-bottom across both margins"
    );
    let _ = scene.abort_frame(sub);

    // Client death immediately reclaims 100% of scratch bytes, size-class slots, and grants.
    let freed_low = scene.on_client_died(c_low);
    let freed_high = scene.on_client_died(c_high);
    assert!(freed_low > 0 && freed_high > 0);
    let st = scene.backdrop_scratch_stats();
    assert_eq!(st.used_bytes, 0);
    assert_eq!(st.live_leases, 0);
    assert_eq!(st.class_used_slots, [0, 0, 0, 0]);
    assert_eq!(scene.backdrop_grants().active_grant_count(), 0);
}
