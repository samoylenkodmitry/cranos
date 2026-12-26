use super::*;

fn ref_blend_px(r: u8, g: u8, b: u8, a: u8, dst: u32, bgrx: bool) -> u32 {
    if a == 0 {
        return dst;
    }
    if a == 255 {
        return pack_rgba_px(&[r, g, b, 255], bgrx);
    }
    let sa = a as u32;
    let inv = 255 - sa;
    let (dr, dg, db) = unpack_rgb_px(dst, bgrx);
    let or = ((r as u32 * sa + dr as u32 * inv + 127) / 255) as u8;
    let og = ((g as u32 * sa + dg as u32 * inv + 127) / 255) as u8;
    let ob = ((b as u32 * sa + db as u32 * inv + 127) / 255) as u8;
    if bgrx {
        (ob as u32) | ((og as u32) << 8) | ((or as u32) << 16)
    } else {
        (or as u32) | ((og as u32) << 8) | ((ob as u32) << 16)
    }
}

fn baseline_blend_solid_row(dst: &mut [u32], r: u8, g: u8, b: u8, a: u8, bgrx: bool) {
    let sa = a as u32;
    let inv = 255 - sa;
    let sr = r as u32 * sa;
    let sg = g as u32 * sa;
    let sb = b as u32 * sa;
    for px in dst.iter_mut() {
        let (dr, dg, db) = unpack_rgb_px(*px, bgrx);
        let or = exact_div255(sr + dr as u32 * inv);
        let og = exact_div255(sg + dg as u32 * inv);
        let ob = exact_div255(sb + db as u32 * inv);
        *px = if bgrx {
            (ob as u32) | ((og as u32) << 8) | ((or as u32) << 16)
        } else {
            (or as u32) | ((og as u32) << 8) | ((ob as u32) << 16)
        };
    }
}

fn baseline_composite_rgba_row_transparent(src: &[u8], dst: &mut [u32], bgrx: bool) {
    let count = dst.len().min(src.len() / 4);
    for col in 0..count {
        let s = &src[col * 4..col * 4 + 4];
        let a = s[3];
        if a == 0 {
            continue;
        }
        if a == 255 {
            dst[col] = pack_rgba_px(s, bgrx);
            continue;
        }
        let sa = a as u32;
        let inv = 255 - sa;
        let (dr, dg, db) = unpack_rgb_px(dst[col], bgrx);
        let or = exact_div255(s[0] as u32 * sa + dr as u32 * inv);
        let og = exact_div255(s[1] as u32 * sa + dg as u32 * inv);
        let ob = exact_div255(s[2] as u32 * sa + db as u32 * inv);
        dst[col] = if bgrx {
            (ob as u32) | ((og as u32) << 8) | ((or as u32) << 16)
        } else {
            (or as u32) | ((og as u32) << 8) | ((ob as u32) << 16)
        };
    }
}

#[test]
fn exact_div255_matches_integer_division_for_full_domain() {
    for x in 0u32..=255 * 255 {
        assert_eq!(exact_div255(x), ((x + 127) / 255) as u8, "x={x}");
    }
}

#[test]
fn swar_kernels_match_reference_for_every_alpha_0_to_255_and_channel_corners() {
    let corners = [0u8, 1, 2, 127, 128, 253, 254, 255];
    for bgrx in [false, true] {
        let mut base_dst = Vec::with_capacity(corners.len() * corners.len());
        for &dr in &corners {
            for &db in &corners {
                let dg = dr.wrapping_add(db);
                base_dst.push(pack_rgba_px(&[dr, dg, db, 255], bgrx) | 0xA500_0000);
            }
        }
        for a in 0u8..=255 {
            let (r, g, b) = (255 - a, (a.wrapping_mul(3)), a);
            let expected: Vec<u32> = base_dst
                .iter()
                .map(|&d| ref_blend_px(r, g, b, a, d, bgrx))
                .collect();

            let mut solid = base_dst.clone();
            blend_solid_row_scalar(&mut solid, r, g, b, a, bgrx);
            assert_eq!(solid, expected, "solid bgrx={bgrx} a={a}");

            let src_rgba: Vec<u8> = (0..base_dst.len()).flat_map(|_| [r, g, b, a]).collect();
            let mut trans = base_dst.clone();
            composite_rgba_row_transparent_scalar(&src_rgba, &mut trans, bgrx);
            assert_eq!(trans, expected, "transparent bgrx={bgrx} a={a}");

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut avx_solid = base_dst.clone();
                unsafe {
                    blend_solid_row_avx2(avx_solid.as_mut_ptr(), avx_solid.len(), r, g, b, a, bgrx);
                }
                assert_eq!(avx_solid, expected, "avx2 solid bgrx={bgrx} a={a}");

                let mut avx_trans = base_dst.clone();
                unsafe {
                    composite_rgba_row_transparent_avx2(
                        src_rgba.as_ptr(),
                        avx_trans.as_mut_ptr(),
                        avx_trans.len(),
                        bgrx,
                    );
                }
                assert_eq!(avx_trans, expected, "avx2 trans bgrx={bgrx} a={a}");
            }
        }
    }
}

#[test]
fn scalar_and_avx2_blend_match_reference_across_formats_and_all_lengths_0_to_33() {
    for bgrx in [false, true] {
        for len in 0usize..=33 {
            let base_dst: Vec<u32> = (0..len)
                .map(|i| {
                    let r = ((i * 53 + 17) & 0xFF) as u8;
                    let g = ((i * 97 + 41) & 0xFF) as u8;
                    let b = ((i * 193 + 73) & 0xFF) as u8;
                    let hi = if i.is_multiple_of(2) {
                        0xFF00_0000
                    } else {
                        0xA500_0000
                    };
                    pack_rgba_px(&[r, g, b, 255], bgrx) | hi
                })
                .collect();

            // 1. Solid alpha fill (transparent, shadows, translucent overlays, opaque).
            for &(r, g, b, a) in &[
                (10u8, 20, 30, 0),
                (0, 0, 0, 44),
                (0, 0, 0, 88),
                (56, 189, 248, 36),
                (255, 128, 1, 254),
                (240, 120, 60, 255),
            ] {
                let expected: Vec<u32> = base_dst
                    .iter()
                    .map(|&d| ref_blend_px(r, g, b, a, d, bgrx))
                    .collect();
                let mut scalar = base_dst.clone();
                blend_solid_row_scalar(&mut scalar, r, g, b, a, bgrx);
                assert_eq!(scalar, expected);

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut avx = base_dst.clone();
                    unsafe {
                        blend_solid_row_avx2(avx.as_mut_ptr(), avx.len(), r, g, b, a, bgrx);
                    }
                    assert_eq!(avx, expected);
                }
            }

            // 2. Opaque RGBA row conversion.
            let opaque_src: Vec<u8> = (0..len)
                .flat_map(|i| [((i * 29) & 255) as u8, ((i * 71) & 255) as u8, 200, 255])
                .collect();
            let expected_opaque: Vec<u32> = (0..len)
                .map(|i| pack_rgba_px(&opaque_src[i * 4..i * 4 + 4], bgrx))
                .collect();
            let mut opaque_out = base_dst.clone();
            composite_rgba_row_opaque_scalar(&opaque_src, &mut opaque_out, bgrx);
            assert_eq!(opaque_out, expected_opaque);

            // 3. Transparent RGBA composite: all-opaque, all-transparent, and mixed edge spans.
            let patterns: [Vec<u8>; 3] = [
                opaque_src,
                (0..len).flat_map(|_| [12u8, 34, 56, 0]).collect(),
                (0..len)
                    .flat_map(|i| {
                        let a = [0u8, 1, 44, 127, 128, 247, 254, 255][i % 8];
                        [
                            ((i * 37 + 11) & 255) as u8,
                            ((i * 83 + 23) & 255) as u8,
                            ((i * 149 + 5) & 255) as u8,
                            a,
                        ]
                    })
                    .collect(),
            ];
            for src in &patterns {
                let expected: Vec<u32> = (0..len)
                    .map(|i| {
                        ref_blend_px(
                            src[i * 4],
                            src[i * 4 + 1],
                            src[i * 4 + 2],
                            src[i * 4 + 3],
                            base_dst[i],
                            bgrx,
                        )
                    })
                    .collect();
                let mut scalar = base_dst.clone();
                composite_rgba_row_transparent_scalar(src, &mut scalar, bgrx);
                assert_eq!(scalar, expected);

                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut avx = base_dst.clone();
                    unsafe {
                        composite_rgba_row_transparent_avx2(
                            src.as_ptr(),
                            avx.as_mut_ptr(),
                            avx.len(),
                            bgrx,
                        );
                    }
                    assert_eq!(avx, expected);
                }
            }
        }
    }
}

#[test]
#[ignore]
fn bench_blend_scalar_1080p_abab() {
    use std::hint::black_box;
    use std::time::Instant;

    const PX: usize = 1920 * 1080;
    let init_dst: Vec<u32> = (0..PX)
        .map(|i| ((i as u32).wrapping_mul(2654435761)) & 0x00FF_FFFF)
        .collect();
    let src_mixed: Vec<u8> = (0..PX)
        .flat_map(|i| {
            let a = [0u8, 44, 128, 220, 255][i % 5];
            [(i & 255) as u8, ((i >> 3) & 255) as u8, 180, a]
        })
        .collect();

    let mut solid_a = [0u128; 2];
    let mut solid_b = [0u128; 2];
    for p in 0..2 {
        let mut d_a = init_dst.clone();
        let t0 = Instant::now();
        baseline_blend_solid_row(black_box(&mut d_a), 56, 189, 248, 88, black_box(true));
        solid_a[p] = t0.elapsed().as_nanos();

        let mut d_b = init_dst.clone();
        let t1 = Instant::now();
        blend_solid_row_scalar(black_box(&mut d_b), 56, 189, 248, 88, black_box(true));
        solid_b[p] = t1.elapsed().as_nanos();
        assert_eq!(d_a, d_b);
    }

    let mut trans_a = [0u128; 2];
    let mut trans_b = [0u128; 2];
    for p in 0..2 {
        let mut d_a = init_dst.clone();
        let t0 = Instant::now();
        baseline_composite_rgba_row_transparent(
            black_box(&src_mixed),
            black_box(&mut d_a),
            black_box(true),
        );
        trans_a[p] = t0.elapsed().as_nanos();

        let mut d_b = init_dst.clone();
        let t1 = Instant::now();
        composite_rgba_row_transparent_scalar(
            black_box(&src_mixed),
            black_box(&mut d_b),
            black_box(true),
        );
        trans_b[p] = t1.elapsed().as_nanos();
        assert_eq!(d_a, d_b);
    }

    let sa = (solid_a[0] + solid_a[1]) as f64 / 2.0;
    let sb = (solid_b[0] + solid_b[1]) as f64 / 2.0;
    let ta = (trans_a[0] + trans_a[1]) as f64 / 2.0;
    let tb = (trans_b[0] + trans_b[1]) as f64 / 2.0;
    println!(
        "1080p blend_solid_row_scalar ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms | speedup={:.2}x",
        solid_a[0] as f64 / 1e6,
        solid_a[1] as f64 / 1e6,
        sa / 1e6,
        solid_b[0] as f64 / 1e6,
        solid_b[1] as f64 / 1e6,
        sb / 1e6,
        sa / sb,
    );
    println!(
        "1080p composite_rgba_row_transparent_scalar ABAB: baseline=[{:.3}ms, {:.3}ms] avg={:.3}ms | optimized=[{:.3}ms, {:.3}ms] avg={:.3}ms | speedup={:.2}x",
        trans_a[0] as f64 / 1e6,
        trans_a[1] as f64 / 1e6,
        ta / 1e6,
        trans_b[0] as f64 / 1e6,
        trans_b[1] as f64 / 1e6,
        tb / 1e6,
        ta / tb,
    );
}
