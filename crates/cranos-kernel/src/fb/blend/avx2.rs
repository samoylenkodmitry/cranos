use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_and_si256, _mm256_blendv_epi8, _mm256_cmpeq_epi8,
    _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_mullo_epi16, _mm256_packus_epi16,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi16,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256,
    _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
};

use super::scalar::{composite_rgba_row_transparent_scalar, pack_rgb_const, swar_blend_solid_px};

/// Blends constant `(r, g, b, a)` over `count` pixels in `dst` using AVX2.
///
/// # Safety
/// Caller must ensure AVX2 is supported and `dst` is valid for `count` `u32` reads/writes.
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
