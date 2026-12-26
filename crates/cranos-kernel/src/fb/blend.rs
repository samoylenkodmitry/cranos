//! Bit-exact RGBA/RGBX alpha-blending row kernels (scalar and AVX2).
//!
//! Uses exact `div255(x) = ((x + 128) + ((x + 128) >> 8)) >> 8`, which matches
//! `(x + 127) / 255` for every `(src, dst, alpha)` triple in `0..=255` without
//! integer division.

#[cfg(all(target_arch = "x86_64", any(feature = "avx2", test)))]
use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_and_si256, _mm256_blendv_epi8, _mm256_cmpeq_epi8,
    _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_mullo_epi16, _mm256_packus_epi16,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi16,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
};

#[cfg(any(feature = "avx2", test))]
#[inline]
pub fn pack_rgba_px(src: &[u8], bgrx: bool) -> u32 {
    if bgrx {
        (src[2] as u32) | ((src[1] as u32) << 8) | ((src[0] as u32) << 16)
    } else {
        (src[0] as u32) | ((src[1] as u32) << 8) | ((src[2] as u32) << 16)
    }
}

#[inline]
const fn pack_rgb_const<const BGRX: bool>(r: u8, g: u8, b: u8) -> u32 {
    if BGRX {
        (b as u32) | ((g as u32) << 8) | ((r as u32) << 16)
    } else {
        (r as u32) | ((g as u32) << 8) | ((b as u32) << 16)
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

#[cfg(test)]
#[inline]
pub fn exact_div255(x: u32) -> u8 {
    let t = x + 128;
    ((t + (t >> 8)) >> 8) as u8
}

#[inline]
const fn swar_blend_solid_px(dst: u32, bias_rb: u32, bias_g: u32, inv: u32) -> u32 {
    // Each 16-bit lane holds at most `255 * (255 - a) + 255 * a + 128 = 65_153`,
    // and `t + (t >> 8) <= 65_407 < 65_536`, so lanes never carry into one another.
    let t_rb = (dst & 0x00FF_00FF) * inv + bias_rb;
    let o_rb = ((t_rb + ((t_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
    let t_g = ((dst >> 8) & 0xFF) * inv + bias_g;
    let o_g = (t_g + (t_g >> 8)) & 0x0000_FF00;
    o_rb | o_g
}

/// Blends constant `(r, g, b, a)` over `dst` using branchless SWAR RB+G arithmetic.
pub fn blend_solid_row_scalar(dst: &mut [u32], r: u8, g: u8, b: u8, a: u8, bgrx: bool) {
    if a == 0 || dst.is_empty() {
        return;
    }
    if a == 255 {
        let packed = if bgrx {
            pack_rgb_const::<true>(r, g, b)
        } else {
            pack_rgb_const::<false>(r, g, b)
        };
        dst.fill(packed);
        return;
    }
    let sa = u32::from(a);
    let inv = 255 - sa;
    let sr = u32::from(r) * sa;
    let sg = u32::from(g) * sa;
    let sb = u32::from(b) * sa;
    let bias_rb = if bgrx {
        ((sr + 128) << 16) | (sb + 128)
    } else {
        ((sb + 128) << 16) | (sr + 128)
    };
    let bias_g = sg + 128;
    for px in dst.iter_mut() {
        *px = swar_blend_solid_px(*px, bias_rb, bias_g, inv);
    }
}

fn composite_rgba_row_opaque_scalar_fmt<const BGRX: bool>(src: &[u8], dst: &mut [u32]) {
    let (src_px, _) = src.as_chunks::<4>();
    let count = dst.len().min(src_px.len());
    for (&s, px) in src_px[..count].iter().zip(dst[..count].iter_mut()) {
        *px = pack_rgb_const::<BGRX>(s[0], s[1], s[2]);
    }
}

/// Converts opaque RGBA8 pixels in `src` into packed `BGRX8`/`RGBX8` pixels in `dst`.
pub fn composite_rgba_row_opaque_scalar(src: &[u8], dst: &mut [u32], bgrx: bool) {
    if bgrx {
        composite_rgba_row_opaque_scalar_fmt::<true>(src, dst);
    } else {
        composite_rgba_row_opaque_scalar_fmt::<false>(src, dst);
    }
}

fn composite_rgba_row_transparent_scalar_fmt<const BGRX: bool>(src: &[u8], dst: &mut [u32]) {
    let (src_px, _) = src.as_chunks::<4>();
    let count = dst.len().min(src_px.len());
    for (&s, px) in src_px[..count].iter().zip(dst[..count].iter_mut()) {
        let a = s[3];
        if a == 0 {
            continue;
        }
        if a == 255 {
            *px = pack_rgb_const::<BGRX>(s[0], s[1], s[2]);
            continue;
        }
        let sa = u32::from(a);
        let inv = 255 - sa;
        let d = *px;
        let s_rb = if BGRX {
            (u32::from(s[0]) << 16) | u32::from(s[2])
        } else {
            (u32::from(s[2]) << 16) | u32::from(s[0])
        };
        let t_rb = s_rb * sa + (d & 0x00FF_00FF) * inv + 0x0080_0080;
        let o_rb = ((t_rb + ((t_rb >> 8) & 0x00FF_00FF)) >> 8) & 0x00FF_00FF;
        let t_g = u32::from(s[1]) * sa + ((d >> 8) & 0xFF) * inv + 128;
        let o_g = (t_g + (t_g >> 8)) & 0x0000_FF00;
        *px = o_rb | o_g;
    }
}

/// Composites straight-alpha RGBA8 pixels in `src` over packed `dst` pixels.
pub fn composite_rgba_row_transparent_scalar(src: &[u8], dst: &mut [u32], bgrx: bool) {
    if bgrx {
        composite_rgba_row_transparent_scalar_fmt::<true>(src, dst);
    } else {
        composite_rgba_row_transparent_scalar_fmt::<false>(src, dst);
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
    if a == 0 || count == 0 {
        return;
    }
    if a == 255 {
        let packed = if bgrx {
            pack_rgb_const::<true>(r, g, b)
        } else {
            pack_rgb_const::<false>(r, g, b)
        };
        let fill = _mm256_set1_epi32(packed as i32);
        let mut i = 0usize;
        while i + 8 <= count {
            unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, fill) };
            i += 8;
        }
        while i < count {
            unsafe { dst.add(i).write(packed) };
            i += 1;
        }
        return;
    }
    let sa = u32::from(a);
    let inv = 255 - sa;
    let sr = u32::from(r) * sa;
    let sg = u32::from(g) * sa;
    let sb = u32::from(b) * sa;
    let (c0, c1, c2) = if bgrx {
        ((sb + 128) as i16, (sg + 128) as i16, (sr + 128) as i16)
    } else {
        ((sr + 128) as i16, (sg + 128) as i16, (sb + 128) as i16)
    };
    let zero = _mm256_setzero_si256();
    let inv16 = _mm256_set1_epi16(inv as i16);
    let bias16 = _mm256_setr_epi16(c0, c1, c2, 0, c0, c1, c2, 0, c0, c1, c2, 0, c0, c1, c2, 0);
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
    if i < count {
        let bias_rb = if bgrx {
            ((sr + 128) << 16) | (sb + 128)
        } else {
            ((sb + 128) << 16) | (sr + 128)
        };
        let bias_g = sg + 128;
        while i < count {
            unsafe {
                let p = dst.add(i);
                p.write(swar_blend_solid_px(*p, bias_rb, bias_g, inv));
            }
            i += 1;
        }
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
    if count == 0 {
        return;
    }
    let shuf_opaque: __m256i = if bgrx {
        _mm256_setr_epi8(
            2, 1, 0, -128, 6, 5, 4, -128, 10, 9, 8, -128, 14, 13, 12, -128, 2, 1, 0, -128, 6, 5, 4,
            -128, 10, 9, 8, -128, 14, 13, 12, -128,
        )
    } else {
        _mm256_setr_epi8(
            0, 1, 2, -128, 4, 5, 6, -128, 8, 9, 10, -128, 12, 13, 14, -128, 0, 1, 2, -128, 4, 5, 6,
            -128, 8, 9, 10, -128, 12, 13, 14, -128,
        )
    };
    let alpha_bcast = _mm256_setr_epi8(
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11,
        11, 15, 15, 15, 15,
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
            _mm256_add_epi16(
                _mm256_mullo_epi16(s_lo, a_lo),
                _mm256_mullo_epi16(d_lo, inv_lo),
            ),
            v128,
        );
        let t_hi = _mm256_add_epi16(
            _mm256_add_epi16(
                _mm256_mullo_epi16(s_hi, a_hi),
                _mm256_mullo_epi16(d_hi, inv_hi),
            ),
            v128,
        );
        let o_lo = _mm256_srli_epi16(_mm256_add_epi16(t_lo, _mm256_srli_epi16(t_lo, 8)), 8);
        let o_hi = _mm256_srli_epi16(_mm256_add_epi16(t_hi, _mm256_srli_epi16(t_hi, 8)), 8);
        let blended = _mm256_and_si256(_mm256_packus_epi16(o_lo, o_hi), rgb_mask);
        let out = _mm256_blendv_epi8(blended, d, _mm256_cmpeq_epi8(a_b, zero));
        unsafe { _mm256_storeu_si256(dst.add(i) as *mut __m256i, out) };
        i += 8;
    }
    if i < count {
        let rem = count - i;
        let tail_src = unsafe { core::slice::from_raw_parts(src.add(i * 4), rem * 4) };
        let tail_dst = unsafe { core::slice::from_raw_parts_mut(dst.add(i), rem) };
        composite_rgba_row_transparent_scalar(tail_src, tail_dst, bgrx);
    }
}

#[cfg(test)]
#[path = "tests/blend.rs"]
mod tests;
