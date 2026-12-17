//! Bit-exact RGBA/RGBX alpha-blending row kernels (scalar and AVX2).
//!
//! Uses exact `div255(x) = ((x + 128) + ((x + 128) >> 8)) >> 8`, which matches
//! `(x + 127) / 255` for every `(src, dst, alpha)` triple in `0..=255` without
//! integer division.

#[cfg(all(target_arch = "x86_64", any(feature = "avx2", test)))]
use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_and_si256, _mm256_blendv_epi8, _mm256_cmpeq_epi8,
    _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_mullo_epi16, _mm256_packus_epi16,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8,
    _mm256_setr_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    _mm256_storeu_si256, _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
};

#[inline]
pub fn pack_rgba_px(src: &[u8], bgrx: bool) -> u32 {
    if bgrx {
        (src[2] as u32) | ((src[1] as u32) << 8) | ((src[0] as u32) << 16)
    } else {
        (src[0] as u32) | ((src[1] as u32) << 8) | ((src[2] as u32) << 16)
    }
}

#[inline]
pub fn unpack_rgb_px(px: u32, bgrx: bool) -> (u8, u8, u8) {
    if bgrx {
        (
            ((px >> 16) & 0xFF) as u8,
            ((px >> 8) & 0xFF) as u8,
            (px & 0xFF) as u8,
        )
    } else {
        (
            (px & 0xFF) as u8,
            ((px >> 8) & 0xFF) as u8,
            ((px >> 16) & 0xFF) as u8,
        )
    }
}

#[inline]
pub fn exact_div255(x: u32) -> u8 {
    let t = x + 128;
    ((t + (t >> 8)) >> 8) as u8
}

#[inline]
pub fn blend_solid_px(dst: u32, sr: u32, sg: u32, sb: u32, inv: u32, bgrx: bool) -> u32 {
    let (dr, dg, db) = unpack_rgb_px(dst, bgrx);
    let or = exact_div255(sr + dr as u32 * inv);
    let og = exact_div255(sg + dg as u32 * inv);
    let ob = exact_div255(sb + db as u32 * inv);
    if bgrx {
        (ob as u32) | ((og as u32) << 8) | ((or as u32) << 16)
    } else {
        (or as u32) | ((og as u32) << 8) | ((ob as u32) << 16)
    }
}

#[inline]
pub fn blend_rgba_px(src: &[u8], dst: u32, bgrx: bool) -> u32 {
    let a = src[3];
    if a == 0 {
        return dst;
    }
    if a == 255 {
        return pack_rgba_px(src, bgrx);
    }
    let sa = a as u32;
    let inv = 255 - sa;
    let (dr, dg, db) = unpack_rgb_px(dst, bgrx);
    let or = exact_div255(src[0] as u32 * sa + dr as u32 * inv);
    let og = exact_div255(src[1] as u32 * sa + dg as u32 * inv);
    let ob = exact_div255(src[2] as u32 * sa + db as u32 * inv);
    if bgrx {
        (ob as u32) | ((og as u32) << 8) | ((or as u32) << 16)
    } else {
        (or as u32) | ((og as u32) << 8) | ((ob as u32) << 16)
    }
}

pub fn blend_solid_row_scalar(dst: &mut [u32], r: u8, g: u8, b: u8, a: u8, bgrx: bool) {
    let sa = a as u32;
    let inv = 255 - sa;
    let sr = r as u32 * sa;
    let sg = g as u32 * sa;
    let sb = b as u32 * sa;
    for px in dst.iter_mut() {
        *px = blend_solid_px(*px, sr, sg, sb, inv, bgrx);
    }
}

pub fn composite_rgba_row_transparent_scalar(src: &[u8], dst: &mut [u32], bgrx: bool) {
    let count = dst.len().min(src.len() / 4);
    for col in 0..count {
        dst[col] = blend_rgba_px(&src[col * 4..col * 4 + 4], dst[col], bgrx);
    }
}

/// Blends constant `(r, g, b, a)` over `count` pixels in `dst` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported and `dst` is valid for `count` `u32` reads/writes.
#[cfg(all(target_arch = "x86_64", any(feature = "avx2", test)))]
#[target_feature(enable = "avx2")]
pub unsafe fn blend_solid_row_avx2(
    dst: *mut u32,
    count: usize,
    r: u8,
    g: u8,
    b: u8,
    a: u8,
    bgrx: bool,
) {
    let sa = a as u32;
    let inv = 255 - sa;
    let sr = r as u32 * sa;
    let sg = g as u32 * sa;
    let sb = b as u32 * sa;
    let (c0, c1, c2) = if bgrx {
        ((sb + 128) as i16, (sg + 128) as i16, (sr + 128) as i16)
    } else {
        ((sr + 128) as i16, (sg + 128) as i16, (sb + 128) as i16)
    };
    let zero = _mm256_setzero_si256();
    let inv16 = _mm256_set1_epi16(inv as i16);
    let bias16 = _mm256_setr_epi16(
        c0, c1, c2, 0, c0, c1, c2, 0, c0, c1, c2, 0, c0, c1, c2, 0,
    );
    let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);

    let mut i = 0usize;
    while i + 8 <= count {
        let d = unsafe { _mm256_loadu_si256(dst.add(i) as *const __m256i) };
        let d_lo = _mm256_unpacklo_epi8(d, zero);
        let d_hi = _mm256_unpackhi_epi8(d, zero);
        let t_lo = _mm256_add_epi16(_mm256_mullo_epi16(d_lo, inv16), bias16);
        let t_hi = _mm256_add_epi16(_mm256_mullo_epi16(d_hi, inv16), bias16);
        let o_lo = _mm256_srli_epi16(_mm256_add_epi16(t_lo, _mm256_srli_epi16(t_lo, 8)), 8);
        let o_hi = _mm256_srli_epi16(_mm256_add_epi16(t_hi, _mm256_srli_epi16(t_hi, 8)), 8);
        let out = _mm256_and_si256(_mm256_packus_epi16(o_lo, o_hi), rgb_mask);
        unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, out) };
        i += 8;
    }
    while i < count {
        unsafe {
            let p = dst.add(i);
            p.write(blend_solid_px(*p, sr, sg, sb, inv, bgrx));
        }
        i += 1;
    }
}

/// Composites `count` straight-alpha RGBA8 pixels over `dst` using AVX2 with
/// all-opaque (`a == 255`) and all-transparent (`a == 0`) 8-pixel fast paths.
///
/// # Safety
/// Caller must ensure AVX2 is supported, `src` is valid for `count * 4` byte reads,
/// and `dst` is valid for `count` `u32` reads/writes.
#[cfg(all(target_arch = "x86_64", any(feature = "avx2", test)))]
#[target_feature(enable = "avx2")]
pub unsafe fn composite_rgba_row_transparent_avx2(
    src: *const u8,
    dst: *mut u32,
    count: usize,
    bgrx: bool,
) {
    let shuf_opaque: __m256i = if bgrx {
        _mm256_setr_epi8(
            2, 1, 0, -128, 6, 5, 4, -128, 10, 9, 8, -128, 14, 13, 12, -128,
            2, 1, 0, -128, 6, 5, 4, -128, 10, 9, 8, -128, 14, 13, 12, -128,
        )
    } else {
        _mm256_setr_epi8(
            0, 1, 2, -128, 4, 5, 6, -128, 8, 9, 10, -128, 12, 13, 14, -128,
            0, 1, 2, -128, 4, 5, 6, -128, 8, 9, 10, -128, 12, 13, 14, -128,
        )
    };
    let alpha_bcast = _mm256_setr_epi8(
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
    );
    let zero = _mm256_setzero_si256();
    let all_ff = _mm256_set1_epi8(-1);
    let v255 = _mm256_set1_epi16(255);
    let v128 = _mm256_set1_epi16(128);
    let rgb_mask = _mm256_set1_epi32(0x00FF_FFFFu32 as i32);
    const ALPHA_BITS: i32 = 0x8888_8888u32 as i32;

    let mut i = 0usize;
    while i + 8 <= count {
        let s = unsafe { _mm256_loadu_si256(src.add(i * 4) as *const __m256i) };
        let eq_ff = _mm256_movemask_epi8(_mm256_cmpeq_epi8(s, all_ff));
        if (eq_ff & ALPHA_BITS) == ALPHA_BITS {
            let p = _mm256_shuffle_epi8(s, shuf_opaque);
            unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, p) };
            i += 8;
            continue;
        }
        let eq_zero = _mm256_movemask_epi8(_mm256_cmpeq_epi8(s, zero));
        if (eq_zero & ALPHA_BITS) == ALPHA_BITS {
            i += 8;
            continue;
        }
        let s_ord = _mm256_shuffle_epi8(s, shuf_opaque);
        let a_b = _mm256_shuffle_epi8(s, alpha_bcast);
        let d = unsafe { _mm256_loadu_si256(dst.add(i) as *const __m256i) };

        let s_lo = _mm256_unpacklo_epi8(s_ord, zero);
        let s_hi = _mm256_unpackhi_epi8(s_ord, zero);
        let d_lo = _mm256_unpacklo_epi8(d, zero);
        let d_hi = _mm256_unpackhi_epi8(d, zero);
        let a_lo = _mm256_unpacklo_epi8(a_b, zero);
        let a_hi = _mm256_unpackhi_epi8(a_b, zero);
        let inv_lo = _mm256_sub_epi16(v255, a_lo);
        let inv_hi = _mm256_sub_epi16(v255, a_hi);

        let t_lo = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_mullo_epi16(s_lo, a_lo), _mm256_mullo_epi16(d_lo, inv_lo)),
            v128,
        );
        let t_hi = _mm256_add_epi16(
            _mm256_add_epi16(_mm256_mullo_epi16(s_hi, a_hi), _mm256_mullo_epi16(d_hi, inv_hi)),
            v128,
        );
        let o_lo = _mm256_srli_epi16(_mm256_add_epi16(t_lo, _mm256_srli_epi16(t_lo, 8)), 8);
        let o_hi = _mm256_srli_epi16(_mm256_add_epi16(t_hi, _mm256_srli_epi16(t_hi, 8)), 8);
        let blended = _mm256_and_si256(_mm256_packus_epi16(o_lo, o_hi), rgb_mask);
        let out = _mm256_blendv_epi8(blended, d, _mm256_cmpeq_epi8(a_b, zero));
        unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, out) };
        i += 8;
    }
    while i < count {
        let s = unsafe { core::slice::from_raw_parts(src.add(i * 4), 4) };
        unsafe {
            let p = dst.add(i);
            p.write(blend_rgba_px(s, *p, bgrx));
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn exact_div255_matches_integer_division_for_full_domain() {
        for x in 0u32..=255 * 255 {
            assert_eq!(exact_div255(x), ((x + 127) / 255) as u8, "x={x}");
        }
    }

    #[test]
    fn scalar_and_avx2_blend_match_reference_across_formats_and_lengths() {
        for bgrx in [false, true] {
            for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
                let base_dst: Vec<u32> = (0..len)
                    .map(|i| {
                        let r = ((i * 53 + 17) & 0xFF) as u8;
                        let g = ((i * 97 + 41) & 0xFF) as u8;
                        let b = ((i * 193 + 73) & 0xFF) as u8;
                        let hi = if i % 2 == 0 { 0xFF00_0000 } else { 0xA500_0000 };
                        pack_rgba_px(&[r, g, b, 255], bgrx) | hi
                    })
                    .collect();

                // 1. Solid alpha fill (shadows + translucent overlays).
                for &(r, g, b, a) in &[
                    (0u8, 0, 0, 44),
                    (0, 0, 0, 88),
                    (56, 189, 248, 36),
                    (255, 128, 1, 254),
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

                // 2. Transparent RGBA composite: all-opaque, all-transparent, and mixed edge spans.
                let patterns: [Vec<u8>; 3] = [
                    // All opaque
                    (0..len)
                        .flat_map(|i| [((i * 29) & 255) as u8, ((i * 71) & 255) as u8, 200, 255])
                        .collect(),
                    // All transparent
                    (0..len).flat_map(|_| [12u8, 34, 56, 0]).collect(),
                    // Mixed: opaque, transparent, AA corners, frosted 0.97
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
}
