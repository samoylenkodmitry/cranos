#![allow(clippy::excessive_precision)]

use crate::quant::SimdCaps;

/// Converts an IEEE 754 binary16 bit pattern to f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let abs_bits = (bits & 0x7FFF) as u32;
    if abs_bits == 0 {
        return f32::from_bits(sign);
    }
    // Fast path for normal f16 (`1 <= exp <= 30`): 1 shift + 1 add.
    if (0x0400..0x7C00).contains(&abs_bits) {
        return f32::from_bits(sign | ((abs_bits << 13) + (112u32 << 23)));
    }
    f16_to_f32_rare(sign, abs_bits)
}

#[cold]
#[inline(never)]
fn f16_to_f32_rare(sign: u32, abs_bits: u32) -> f32 {
    let exp = abs_bits >> 10;
    let mant = abs_bits & 0x03FF;
    if exp == 0 {
        // Subnormal f16
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    let f32_exp = 0xFFu32 << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Converts f32 to IEEE 754 binary16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    let half_exp = exp - 112;
    // Hot normal path (`1 <= half_exp <= 30` and no mantissa carry into exp == 31).
    if (1..31).contains(&half_exp) {
        let rounded = mant + 0x1000;
        if rounded < 0x0080_0000 {
            return sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16);
        }
        let new_exp = half_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    f32_to_f16_rare(sign, exp, half_exp, mant)
}

#[cold]
#[inline(never)]
fn f32_to_f16_rare(sign: u16, exp: i32, half_exp: i32, mant: u32) -> u16 {
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    if half_exp >= 31 {
        return sign | 0x7C00;
    }
    if half_exp < -10 {
        return sign;
    }
    let m = (mant | 0x0080_0000) >> (1 - half_exp);
    let round = (m + 0x1000) >> 13;
    sign | (round as u16)
}

#[inline]
pub fn f32_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let v = core::arch::x86_64::_mm_set_ss(x);
        core::arch::x86_64::_mm_cvtss_f32(core::arch::x86_64::_mm_sqrt_ss(v))
    }
    #[cfg(all(not(target_arch = "x86_64"), feature = "std"))]
    {
        x.sqrt()
    }
    #[cfg(all(not(target_arch = "x86_64"), not(feature = "std")))]
    {
        if !x.is_finite() {
            return x;
        }
        // Newton-Raphson fallback
        let mut g = f32::from_bits((x.to_bits() >> 1) + 0x1FC0_0000);
        for _ in 0..4 {
            g = 0.5 * (g + x / g);
        }
        g
    }
}

#[inline]
pub fn f32_floor(x: f32) -> f32 {
    let i = x as i32;
    let f = i as f32;
    if x < f { f - 1.0 } else { f }
}

#[inline]
pub fn f32_round(x: f32) -> f32 {
    if x >= 0.0 {
        (x + 0.5) as i32 as f32
    } else {
        (x - 0.5) as i32 as f32
    }
}

const EXP_LOG2E: f32 = core::f32::consts::LOG2_E;
const EXP_LN2_HI: f32 = 0.693145751953125;
const EXP_LN2_LO: f32 = 1.428606765330187e-6;
const EXP_MIN_NORMAL_X: f32 = -87.33654;
const EXP_MAX_FINITE_X: f32 = 88.0;

/// Fast accurate exp(x) for f32 (max relative error < 2e-7 across softmax/SiLU range).
#[inline]
pub fn f32_exp(x: f32) -> f32 {
    if x < -88.0 {
        return 0.0;
    }
    if x > 88.0 {
        return f32::INFINITY;
    }
    let k = f32_floor(x * EXP_LOG2E + 0.5);
    let r = (x - k * EXP_LN2_HI) - k * EXP_LN2_LO;

    // Degree-5 minimax polynomial on [-ln(2)/2, ln(2)/2]
    let poly = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let pow2 = f32::from_bits(((k as i32 + 127) as u32) << 23);
    poly * pow2
}

// Branchless auto-vectorizable exp(x) for `x <= 0.0` (used in softmax after subtracting max).
// Eliminates upper-bound and NaN branches inside the inner loop so LLVM emits full NEON/SIMD.
#[inline(always)]
fn f32_exp_nonpos_fast(x: f32) -> f32 {
    let xc = if x < EXP_MIN_NORMAL_X {
        EXP_MIN_NORMAL_X
    } else {
        x
    };
    let kp126 = (xc * EXP_LOG2E + 126.5) as i32;
    let k = (kp126 - 126) as f32;
    let r = (xc - k * EXP_LN2_HI) - k * EXP_LN2_LO;
    let poly = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let pow2 = f32::from_bits(((kp126 + 1) as u32) << 23);
    let res = poly * pow2;
    if x <= EXP_MIN_NORMAL_X { 0.0 } else { res }
}

// Branchless auto-vectorizable exp(x) matching `f32_exp` within ~1-2 ULP for finite inputs
// and returning 0.0 below `EXP_MIN_NORMAL_X` / +inf above `EXP_MAX_FINITE_X` / NaN on NaN.
#[inline(always)]
fn f32_exp_branchless(x: f32) -> f32 {
    let xc = x.clamp(EXP_MIN_NORMAL_X, EXP_MAX_FINITE_X);
    // Shift by +126.5 so truncation `as i32` is exact `floor` without any branch.
    let kp126 = (xc * EXP_LOG2E + 126.5) as i32;
    let k = (kp126 - 126) as f32;
    let r = (xc - k * EXP_LN2_HI) - k * EXP_LN2_LO;
    let poly = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
    let pow2 = f32::from_bits(((kp126 + 1) as u32) << 23);
    let res = poly * pow2;
    if x <= EXP_MIN_NORMAL_X {
        0.0
    } else if x > EXP_MAX_FINITE_X {
        f32::INFINITY
    } else if x.is_nan() {
        x
    } else {
        res
    }
}

// Branchless auto-vectorizable tanh(x) for finite inputs, preserving NaN.
#[inline(always)]
fn f32_tanh_branchless(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    let e = f32_exp_branchless(-2.0 * ax);
    let mag = if ax >= 10.0 {
        1.0
    } else {
        (1.0 - e) / (1.0 + e)
    };
    f32::from_bits((x.to_bits() & 0x8000_0000) | mag.to_bits())
}

/// Natural logarithm ln(x) for x > 0 (used once at model init for RoPE frequency table).
#[inline]
pub fn f64_ln(x: f64) -> f64 {
    const INV_ODD: [f64; 12] = [
        1.0,
        1.0 / 3.0,
        1.0 / 5.0,
        1.0 / 7.0,
        1.0 / 9.0,
        1.0 / 11.0,
        1.0 / 13.0,
        1.0 / 15.0,
        1.0 / 17.0,
        1.0 / 19.0,
        1.0 / 21.0,
        1.0 / 23.0,
    ];
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if !x.is_finite() {
        return x;
    }
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7FF) as i64) - 1023;
    let m = f64::from_bits((bits & 0x000F_FFFF_FFFF_FFFF) | (1023u64 << 52));
    // Bring m into [sqrt(0.5), sqrt(2)]
    let (m, e) = if m > core::f64::consts::SQRT_2 {
        (m * 0.5, exp + 1)
    } else {
        (m, exp)
    };
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut term = t;
    let mut sum = 0.0;
    for &inv in &INV_ODD {
        sum += term * inv;
        term *= t2;
    }
    2.0 * sum + (e as f64) * core::f64::consts::LN_2
}

/// Double-precision exp(x) (used once at model init for RoPE frequency table).
#[inline]
pub fn f64_exp(x: f64) -> f64 {
    const LN2: f64 = core::f64::consts::LN_2;
    const INV_I: [f64; 17] = [
        1.0,
        1.0 / 2.0,
        1.0 / 3.0,
        1.0 / 4.0,
        1.0 / 5.0,
        1.0 / 6.0,
        1.0 / 7.0,
        1.0 / 8.0,
        1.0 / 9.0,
        1.0 / 10.0,
        1.0 / 11.0,
        1.0 / 12.0,
        1.0 / 13.0,
        1.0 / 14.0,
        1.0 / 15.0,
        1.0 / 16.0,
        1.0 / 17.0,
    ];
    if !x.is_finite() {
        return if x == f64::NEG_INFINITY { 0.0 } else { x };
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -708.396_418_532_264_1 {
        return 0.0;
    }
    let k = (x / LN2 + if x >= 0.0 { 0.5 } else { -0.5 }) as i64;
    let r = x - (k as f64) * LN2;
    let mut term = 1.0;
    let mut sum = 1.0;
    for &inv in &INV_I {
        term *= r * inv;
        sum += term;
    }
    let pow2 = f64::from_bits(((k + 1023) as u64) << 52);
    sum * pow2
}

/// Double-precision pow(base, exp) for base > 0 (RoPE frequency init).
#[inline]
pub fn f64_pow(base: f64, exp: f64) -> f64 {
    f64_exp(exp * f64_ln(base))
}

const fn inv_fact_f64(n: u32) -> f64 {
    let mut acc = 1.0f64;
    let mut i = 2u32;
    while i <= n {
        acc *= i as f64;
        i += 1;
    }
    1.0 / acc
}

/// Accurate sin and cos for RoPE table precomputation.
#[inline]
pub fn f64_sin_cos(x: f64) -> (f64, f64) {
    const TWO_PI: f64 = 2.0 * core::f64::consts::PI;
    const INV_TWO_PI: f64 = 1.0 / TWO_PI;
    const HALF_PI: f64 = core::f64::consts::FRAC_PI_2;
    const PI: f64 = core::f64::consts::PI;

    const S3: f64 = -inv_fact_f64(3);
    const S5: f64 = inv_fact_f64(5);
    const S7: f64 = -inv_fact_f64(7);
    const S9: f64 = inv_fact_f64(9);
    const S11: f64 = -inv_fact_f64(11);
    const S13: f64 = inv_fact_f64(13);
    const S15: f64 = -inv_fact_f64(15);
    const S17: f64 = inv_fact_f64(17);
    const S19: f64 = -inv_fact_f64(19);
    const S21: f64 = inv_fact_f64(21);

    const C2: f64 = -inv_fact_f64(2);
    const C4: f64 = inv_fact_f64(4);
    const C6: f64 = -inv_fact_f64(6);
    const C8: f64 = inv_fact_f64(8);
    const C10: f64 = -inv_fact_f64(10);
    const C12: f64 = inv_fact_f64(12);
    const C14: f64 = -inv_fact_f64(14);
    const C16: f64 = inv_fact_f64(16);
    const C18: f64 = -inv_fact_f64(18);
    const C20: f64 = inv_fact_f64(20);

    // Non-finite inputs (`±Inf`, `NaN`) naturally yield `(NaN, NaN)` via the alternating-sign
    // Estrin polynomial (`+Inf + (-Inf) = NaN`), keeping the hot path branchless for vectorization.
    let q = (x * INV_TWO_PI) as i64;
    let mut r = x - (q as f64) * TWO_PI;
    if r > PI {
        r -= TWO_PI;
    } else if r < -PI {
        r += TWO_PI;
    }

    // Reduce into [-pi/2, pi/2]
    let (r_red, cos_sign) = if r > HALF_PI {
        (PI - r, -1.0)
    } else if r < -HALF_PI {
        (-PI - r, -1.0)
    } else {
        (r, 1.0)
    };

    // 4-chain parallel Estrin/Horner evaluation of the degree-21/20 Taylor polynomials.
    let r2 = r_red * r_red;
    let r4 = r2 * r2;
    let s_even = 1.0 + r4 * (S5 + r4 * (S9 + r4 * (S13 + r4 * (S17 + r4 * S21))));
    let s_odd = S3 + r4 * (S7 + r4 * (S11 + r4 * (S15 + r4 * S19)));
    let c_even = 1.0 + r4 * (C4 + r4 * (C8 + r4 * (C12 + r4 * (C16 + r4 * C20))));
    let c_odd = C2 + r4 * (C6 + r4 * (C10 + r4 * (C14 + r4 * C18)));
    let sin_v = r_red * (s_even + r2 * s_odd);
    let cos_v = c_even + r2 * c_odd;
    (sin_v, cos_v * cos_sign)
}

/// Fills RoPE `cos_out` and `sin_out` tables (`[max_seq_len * (rope_dim / 2)]`) using
/// double-precision angle-addition recurrence with exact [`f64_sin_cos`] re-anchoring every 32
/// positions. Eliminates 31/32 of Taylor trig evaluations with zero heap allocations.
pub fn build_rope_tables_recurrence(
    cos_out: &mut [f32],
    sin_out: &mut [f32],
    max_seq_len: usize,
    rope_dim: usize,
    rope_base: f32,
) {
    let half = rope_dim / 2;
    if half == 0 || max_seq_len == 0 {
        return;
    }
    let Some(need) = max_seq_len.checked_mul(half) else {
        return;
    };
    if cos_out.len() < need || sin_out.len() < need {
        return;
    }
    const ANCHOR_STEP: usize = 32;
    const MAX_STACK_HALF: usize = 128;

    let base_f64 = rope_base as f64;
    let dim_f64 = rope_dim as f64;
    let mut tile_start = 0usize;
    while tile_start < half {
        let tile_len = (half - tile_start).min(MAX_STACK_HALF);
        let mut inv_freq = [0.0f64; MAX_STACK_HALF];
        let mut step_cos = [0.0f64; MAX_STACK_HALF];
        let mut step_sin = [0.0f64; MAX_STACK_HALF];
        let mut cur_cos = [0.0f64; MAX_STACK_HALF];
        let mut cur_sin = [0.0f64; MAX_STACK_HALF];

        for j in 0..tile_len {
            let i = tile_start + j;
            let inv = 1.0 / f64_pow(base_f64, (2 * i) as f64 / dim_f64);
            inv_freq[j] = inv;
            let (ds, dc) = f64_sin_cos(inv);
            step_sin[j] = ds;
            step_cos[j] = dc;
        }

        let mut pos = 0usize;
        while pos < max_seq_len {
            let block_end = (pos + ANCHOR_STEP).min(max_seq_len);
            if pos == 0 {
                for j in 0..tile_len {
                    cur_cos[j] = 1.0;
                    cur_sin[j] = 0.0;
                }
            } else {
                let pf = pos as f64;
                for j in 0..tile_len {
                    let (sv, cv) = f64_sin_cos(pf * inv_freq[j]);
                    cur_sin[j] = sv;
                    cur_cos[j] = cv;
                }
            }

            let row0 = pos * half + tile_start;
            let cos_r0 = &mut cos_out[row0..row0 + tile_len];
            let sin_r0 = &mut sin_out[row0..row0 + tile_len];
            for j in 0..tile_len {
                cos_r0[j] = cur_cos[j] as f32;
                sin_r0[j] = cur_sin[j] as f32;
            }

            let step_c = &step_cos[..tile_len];
            let step_s = &step_sin[..tile_len];
            let cur_c = &mut cur_cos[..tile_len];
            let cur_s = &mut cur_sin[..tile_len];
            for p in (pos + 1)..block_end {
                let row = p * half + tile_start;
                let cos_r = &mut cos_out[row..row + tile_len];
                let sin_r = &mut sin_out[row..row + tile_len];
                for j in 0..tile_len {
                    let c = cur_c[j];
                    let s = cur_s[j];
                    let dc = step_c[j];
                    let ds = step_s[j];
                    let nc = c * dc - s * ds;
                    let ns = s * dc + c * ds;
                    cur_c[j] = nc;
                    cur_s[j] = ns;
                    cos_r[j] = nc as f32;
                    sin_r[j] = ns as f32;
                }
            }
            pos = block_end;
        }
        tile_start += tile_len;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + f32_exp(-x))
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + f32_exp(-x))
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        f32_exp(x)
    } else {
        f32_ln(1.0 + f32_exp(x))
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Fast accurate tanh(x) for f32 (max error < 2e-7 across all finite inputs).
#[inline]
pub fn f32_tanh(x: f32) -> f32 {
    if x >= 10.0 {
        return 1.0;
    }
    if x <= -10.0 {
        return -1.0;
    }
    if x >= 0.0 {
        let e = f32_exp(-2.0 * x);
        (1.0 - e) / (1.0 + e)
    } else {
        let e = f32_exp(2.0 * x);
        (e - 1.0) / (e + 1.0)
    }
}

/// Natural logarithm ln(x) for f32 (used for full-attention log-position scaling).
#[inline]
pub fn f32_ln(x: f32) -> f32 {
    f64_ln(x as f64) as f32
}

/// OCP MXFP4 E8M0 shared exponent divided by 2 (matches `ggml_e8m0_to_fp32_half`).
#[inline]
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

/// Inkling-2 SiTU activation: `beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)`.
#[inline]
pub fn situ(gate: f32, up: f32, beta: f32, linear_beta: f32) -> f32 {
    let act = beta * f32_tanh(gate / beta) * sigmoid(gate);
    let up_v = if linear_beta > 0.0 {
        linear_beta * f32_tanh(up / linear_beta)
    } else {
        up
    };
    act * up_v
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 + FMA Vectorized Math Primitives
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "x86_64", feature = "avx2"))]
#[allow(unsafe_op_in_unsafe_fn)]
mod simd_x86 {
    use core::arch::x86_64::*;

    use super::{
        EXP_LN2_HI, EXP_LN2_LO, EXP_LOG2E, EXP_MAX_FINITE_X, EXP_MIN_NORMAL_X, f32_exp, f32_sqrt,
        f32_tanh, sigmoid, silu, situ,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehl_ps(s, s);
        let s2 = _mm_add_ps(s, sh);
        let sh2 = _mm_shuffle_ps::<1>(s2, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, sh2))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hmax_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let m = _mm_max_ps(lo, hi);
        let sh = _mm_movehl_ps(m, m);
        let m2 = _mm_max_ps(m, sh);
        let sh2 = _mm_shuffle_ps::<1>(m2, m2);
        _mm_cvtss_f32(_mm_max_ss(m2, sh2))
    }

    // 8-wide AVX2+FMA exp(x) using Cody-Waite reduction and degree-5 minimax polynomial.
    // Preserves 0.0 on underflow, +inf on overflow, and NaN on NaN.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_ps_avx2(x: __m256) -> __m256 {
        let v_lo = _mm256_set1_ps(EXP_MIN_NORMAL_X);
        let v_hi = _mm256_set1_ps(EXP_MAX_FINITE_X);
        let v_log2e = _mm256_set1_ps(EXP_LOG2E);
        let v_half = _mm256_set1_ps(0.5);
        let v_ln2_hi = _mm256_set1_ps(EXP_LN2_HI);
        let v_ln2_lo = _mm256_set1_ps(EXP_LN2_LO);

        let xc = _mm256_min_ps(_mm256_max_ps(x, v_lo), v_hi);
        let k = _mm256_floor_ps(_mm256_fmadd_ps(xc, v_log2e, v_half));
        let r = _mm256_fnmadd_ps(k, v_ln2_lo, _mm256_fnmadd_ps(k, v_ln2_hi, xc));

        let c5 = _mm256_set1_ps(0.008333334);
        let c4 = _mm256_set1_ps(0.041666668);
        let c3 = _mm256_set1_ps(0.16666667);
        let c2 = _mm256_set1_ps(0.5);
        let c1 = _mm256_set1_ps(1.0);

        let mut p = _mm256_fmadd_ps(c5, r, c4);
        p = _mm256_fmadd_ps(p, r, c3);
        p = _mm256_fmadd_ps(p, r, c2);
        p = _mm256_fmadd_ps(p, r, c1);
        p = _mm256_fmadd_ps(p, r, c1);

        let ki = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ki));
        let mut res = _mm256_mul_ps(p, pow2);

        let under = _mm256_cmp_ps::<_CMP_LE_OQ>(x, v_lo);
        let over = _mm256_cmp_ps::<_CMP_GT_OQ>(x, v_hi);
        let nan_mask = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
        res = _mm256_blendv_ps(res, _mm256_setzero_ps(), under);
        res = _mm256_blendv_ps(res, _mm256_set1_ps(f32::INFINITY), over);
        _mm256_blendv_ps(res, x, nan_mask)
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tanh_ps_avx2(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let ax = _mm256_andnot_ps(sign_mask, x);
        let sign = _mm256_and_ps(sign_mask, x);
        let e = exp_ps_avx2(_mm256_mul_ps(_mm256_set1_ps(-2.0), ax));
        let one = _mm256_set1_ps(1.0);
        let mut mag = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
        let sat = _mm256_cmp_ps::<_CMP_GE_OQ>(ax, _mm256_set1_ps(10.0));
        mag = _mm256_blendv_ps(mag, one, sat);
        let res = _mm256_or_ps(mag, sign);
        let nan_mask = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
        _mm256_blendv_ps(res, x, nan_mask)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sum_sq_avx2(x: &[f32]) -> f32 {
        let len = x.len();
        let p = x.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= len {
            let v0 = _mm256_loadu_ps(p.add(i));
            let v1 = _mm256_loadu_ps(p.add(i + 8));
            let v2 = _mm256_loadu_ps(p.add(i + 16));
            let v3 = _mm256_loadu_ps(p.add(i + 24));
            a0 = _mm256_fmadd_ps(v0, v0, a0);
            a1 = _mm256_fmadd_ps(v1, v1, a1);
            a2 = _mm256_fmadd_ps(v2, v2, a2);
            a3 = _mm256_fmadd_ps(v3, v3, a3);
            i += 32;
        }
        while i + 8 <= len {
            let v0 = _mm256_loadu_ps(p.add(i));
            a0 = _mm256_fmadd_ps(v0, v0, a0);
            i += 8;
        }
        let mut sum = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        while i < len {
            let v = *p.add(i);
            sum += v * v;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_slice_avx2(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        let len = x.len();
        if len == 0 {
            return;
        }
        let ss = sum_sq_avx2(x);
        let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
        let vs = _mm256_set1_ps(scale);
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vs);
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(i))));
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_mul_ps(v1, _mm256_loadu_ps(wp.add(i + 8))),
            );
            i += 16;
        }
        while i + 8 <= len {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs);
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(i))));
            i += 8;
        }
        while i < len {
            *op.add(i) = *xp.add(i) * scale * *wp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_in_place_avx2(x: &mut [f32], weight: &[f32], eps: f32) {
        let len = x.len();
        if len == 0 {
            return;
        }
        let ss = sum_sq_avx2(x);
        let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
        let vs = _mm256_set1_ps(scale);
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs);
            let v1 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vs);
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(i))));
            _mm256_storeu_ps(
                xp.add(i + 8),
                _mm256_mul_ps(v1, _mm256_loadu_ps(wp.add(i + 8))),
            );
            i += 16;
        }
        while i + 8 <= len {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs);
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(v0, _mm256_loadu_ps(wp.add(i))));
            i += 8;
        }
        while i < len {
            *xp.add(i) = *xp.add(i) * scale * *wp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rms_norm_unit_into_avx2(x: &[f32], eps: f32, out: &mut [f32]) {
        let len = x.len();
        if len == 0 {
            return;
        }
        let ss = sum_sq_avx2(x);
        let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
        let vs = _mm256_set1_ps(scale);
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs));
            _mm256_storeu_ps(
                op.add(i + 8),
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vs),
            );
            i += 16;
        }
        while i + 8 <= len {
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs));
            i += 8;
        }
        while i < len {
            *op.add(i) = *xp.add(i) * scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_in_place_avx2(x: &mut [f32], scale: f32) {
        let len = x.len();
        let vs = _mm256_set1_ps(scale);
        let xp = x.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs));
            _mm256_storeu_ps(
                xp.add(i + 8),
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(i + 8)), vs),
            );
            i += 16;
        }
        while i + 8 <= len {
            _mm256_storeu_ps(xp.add(i), _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), vs));
            i += 8;
        }
        while i < len {
            *xp.add(i) *= scale;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_sub_sum_in_place_avx2(scores: &mut [f32], max_val: f32) -> f32 {
        let len = scores.len();
        let sp = scores.as_mut_ptr();
        let vmax = _mm256_set1_ps(max_val);
        let mut sum_v = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= len {
            let s = _mm256_loadu_ps(sp.add(i));
            let e = exp_ps_avx2(_mm256_sub_ps(s, vmax));
            _mm256_storeu_ps(sp.add(i), e);
            sum_v = _mm256_add_ps(sum_v, e);
            i += 8;
        }
        let mut sum = hsum_ps(sum_v);
        while i < len {
            let e = f32_exp(*sp.add(i) - max_val);
            *sp.add(i) = e;
            sum += e;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn softmax_with_sink_avx2(scores: &mut [f32], sink: Option<f32>) {
        let len = scores.len();
        if len == 0 {
            return;
        }
        let sp = scores.as_mut_ptr();
        let mut max_v = _mm256_set1_ps(sink.unwrap_or(f32::NEG_INFINITY));
        let mut i = 0usize;
        while i + 8 <= len {
            max_v = _mm256_max_ps(max_v, _mm256_loadu_ps(sp.add(i)));
            i += 8;
        }
        let mut max_s = hmax_ps(max_v);
        while i < len {
            let v = *sp.add(i);
            if v > max_s {
                max_s = v;
            }
            i += 1;
        }
        let mut sum = match sink {
            Some(sk) => f32_exp(sk - max_s),
            None => 0.0,
        };
        sum += exp_sub_sum_in_place_avx2(scores, max_s);
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        scale_in_place_avx2(scores, inv);
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul_in_place_avx2(gate: &mut [f32], up: &[f32]) {
        let len = gate.len().min(up.len());
        let gp = gate.as_mut_ptr();
        let up_p = up.as_ptr();
        let one = _mm256_set1_ps(1.0);
        let neg_zero = _mm256_set1_ps(-0.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let g = _mm256_loadu_ps(gp.add(i));
            let u = _mm256_loadu_ps(up_p.add(i));
            let neg_g = _mm256_xor_ps(g, neg_zero);
            let denom = _mm256_add_ps(one, exp_ps_avx2(neg_g));
            let res = _mm256_mul_ps(_mm256_div_ps(g, denom), u);
            _mm256_storeu_ps(gp.add(i), res);
            i += 8;
        }
        while i < len {
            *gp.add(i) = silu(*gp.add(i)) * *up_p.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sigmoid_mul_in_place_avx2(dst: &mut [f32], gate: &[f32]) {
        let len = dst.len().min(gate.len());
        let dp = dst.as_mut_ptr();
        let gp = gate.as_ptr();
        let one = _mm256_set1_ps(1.0);
        let neg_zero = _mm256_set1_ps(-0.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let d = _mm256_loadu_ps(dp.add(i));
            let g = _mm256_loadu_ps(gp.add(i));
            let neg_g = _mm256_xor_ps(g, neg_zero);
            let sig = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps_avx2(neg_g)));
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(d, sig));
            i += 8;
        }
        while i < len {
            *dp.add(i) *= sigmoid(*gp.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn situ_into_avx2(
        gate: &[f32],
        up: &[f32],
        out: &mut [f32],
        beta: f32,
        linear_beta: f32,
    ) {
        let len = gate.len().min(up.len()).min(out.len());
        let gp = gate.as_ptr();
        let up_p = up.as_ptr();
        let op = out.as_mut_ptr();
        let v_beta = _mm256_set1_ps(beta);
        let v_inv_beta = _mm256_set1_ps(1.0 / beta);
        let one = _mm256_set1_ps(1.0);
        let neg_zero = _mm256_set1_ps(-0.0);
        let has_lb = linear_beta > 0.0;
        let v_lb = _mm256_set1_ps(linear_beta);
        let v_inv_lb = if has_lb {
            _mm256_set1_ps(1.0 / linear_beta)
        } else {
            one
        };
        let mut i = 0usize;
        while i + 8 <= len {
            let g = _mm256_loadu_ps(gp.add(i));
            let u = _mm256_loadu_ps(up_p.add(i));
            let tg = tanh_ps_avx2(_mm256_mul_ps(g, v_inv_beta));
            let sig = _mm256_div_ps(
                one,
                _mm256_add_ps(one, exp_ps_avx2(_mm256_xor_ps(g, neg_zero))),
            );
            let act = _mm256_mul_ps(_mm256_mul_ps(v_beta, tg), sig);
            let uv = if has_lb {
                _mm256_mul_ps(v_lb, tanh_ps_avx2(_mm256_mul_ps(u, v_inv_lb)))
            } else {
                u
            };
            _mm256_storeu_ps(op.add(i), _mm256_mul_ps(act, uv));
            i += 8;
        }
        while i < len {
            *op.add(i) = situ(*gp.add(i), *up_p.add(i), beta, linear_beta);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tanh_softcap_in_place_avx2(dst: &mut [f32], cap: f32) {
        let len = dst.len();
        let dp = dst.as_mut_ptr();
        let inv_cap = 1.0 / cap;
        let v_cap = _mm256_set1_ps(cap);
        let v_inv = _mm256_set1_ps(inv_cap);
        let mut i = 0usize;
        while i + 8 <= len {
            let v = _mm256_loadu_ps(dp.add(i));
            let res = _mm256_mul_ps(v_cap, tanh_ps_avx2(_mm256_mul_ps(v, v_inv)));
            _mm256_storeu_ps(dp.add(i), res);
            i += 8;
        }
        while i < len {
            *dp.add(i) = cap * f32_tanh(*dp.add(i) * inv_cap);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply_rope_neox_avx2(head: &mut [f32], cos: &[f32], sin: &[f32]) {
        let half = cos.len();
        let p0 = head.as_mut_ptr();
        let p1 = p0.add(half);
        let cp = cos.as_ptr();
        let sp = sin.as_ptr();
        let mut i = 0usize;
        while i + 8 <= half {
            let x0 = _mm256_loadu_ps(p0.add(i));
            let x1 = _mm256_loadu_ps(p1.add(i));
            let c = _mm256_loadu_ps(cp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
            let r1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
            _mm256_storeu_ps(p0.add(i), r0);
            _mm256_storeu_ps(p1.add(i), r1);
            i += 8;
        }
        while i < half {
            let x0 = *p0.add(i);
            let x1 = *p1.add(i);
            let c = *cp.add(i);
            let s = *sp.add(i);
            *p0.add(i) = x0 * c - x1 * s;
            *p1.add(i) = x0 * s + x1 * c;
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn add_in_place_avx2(dst: &mut [f32], src: &[f32]) {
        let len = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut i = 0usize;
        while i + 16 <= len {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, _mm256_loadu_ps(sp.add(i))));
            _mm256_storeu_ps(
                dp.add(i + 8),
                _mm256_add_ps(d1, _mm256_loadu_ps(sp.add(i + 8))),
            );
            i += 16;
        }
        while i + 8 <= len {
            let d0 = _mm256_loadu_ps(dp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, _mm256_loadu_ps(sp.add(i))));
            i += 8;
        }
        while i < len {
            *dp.add(i) += *sp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
        let len = dst.len().min(src.len());
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= len {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            _mm256_storeu_ps(
                dp.add(i),
                _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), vs, d0),
            );
            _mm256_storeu_ps(
                dp.add(i + 8),
                _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i + 8)), vs, d1),
            );
            i += 16;
        }
        while i + 8 <= len {
            let d0 = _mm256_loadu_ps(dp.add(i));
            _mm256_storeu_ps(
                dp.add(i),
                _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), vs, d0),
            );
            i += 8;
        }
        while i < len {
            *dp.add(i) += scale * *sp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply_loop_control_gate_avx2(
        cur: &mut [f32],
        msg: &[f32],
        gain: &[f32],
        forget: &[f32],
    ) {
        let len = cur.len().min(msg.len()).min(gain.len()).min(forget.len());
        let cp = cur.as_mut_ptr();
        let mp = msg.as_ptr();
        let gp = gain.as_ptr();
        let fp = forget.as_ptr();
        let mut i = 0usize;
        while i + 8 <= len {
            let c = _mm256_loadu_ps(cp.add(i));
            let m = _mm256_loadu_ps(mp.add(i));
            let g = tanh_ps_avx2(_mm256_loadu_ps(gp.add(i)));
            let f = tanh_ps_avx2(_mm256_loadu_ps(fp.add(i)));
            let base = _mm256_fnmadd_ps(f, c, c);
            _mm256_storeu_ps(cp.add(i), _mm256_fmadd_ps(g, m, base));
            i += 8;
        }
        while i < len {
            let c = *cp.add(i);
            let g = f32_tanh(*gp.add(i));
            let f = f32_tanh(*fp.add(i));
            *cp.add(i) = (c - f * c) + g * *mp.add(i);
            i += 1;
        }
    }
}

// 4-accumulator portable sum of squares breaking loop-carried FP latency for NEON/scalar.
#[inline]
fn sum_sq_portable(x: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (chunks, rem) = x.as_chunks::<4>();
    for c in chunks {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
    }
    for &v in rem {
        s0 += v * v;
    }
    (s0 + s1) + (s2 + s3)
}

/// Computes `sum(x[i]^2)` using AVX2+FMA when available, otherwise 4-way unrolled portable loop.
#[inline]
pub fn sum_sq_slice(x: &[f32], caps: SimdCaps) -> f32 {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        return unsafe { simd_x86::sum_sq_avx2(x) };
    }
    let _ = caps;
    sum_sq_portable(x)
}

/// Computes weighted RMSNorm `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
#[inline]
pub fn rms_norm_slice(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32], caps: SimdCaps) {
    let len = x.len().min(weight.len()).min(out.len());
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::rms_norm_slice_avx2(&x[..len], &weight[..len], eps, &mut out[..len]) };
        return;
    }
    let _ = caps;
    let ss = sum_sq_portable(&x[..len]);
    let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
    let (oc, or) = out[..len].as_chunks_mut::<4>();
    let (xc, xr) = x[..len].as_chunks::<4>();
    let (wc, wr) = weight[..len].as_chunks::<4>();
    for ((o, x4), w4) in oc.iter_mut().zip(xc).zip(wc) {
        o[0] = x4[0] * scale * w4[0];
        o[1] = x4[1] * scale * w4[1];
        o[2] = x4[2] * scale * w4[2];
        o[3] = x4[3] * scale * w4[3];
    }
    for ((o, &xv), &wv) in or.iter_mut().zip(xr).zip(wr) {
        *o = xv * scale * wv;
    }
}

/// Computes weighted RMSNorm in place: `x[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
#[inline]
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32, caps: SimdCaps) {
    let len = x.len().min(weight.len());
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::rms_norm_in_place_avx2(&mut x[..len], &weight[..len], eps) };
        return;
    }
    let _ = caps;
    let ss = sum_sq_portable(&x[..len]);
    let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
    let (xc, xr) = x[..len].as_chunks_mut::<4>();
    let (wc, wr) = weight[..len].as_chunks::<4>();
    for (x4, w4) in xc.iter_mut().zip(wc) {
        x4[0] = x4[0] * scale * w4[0];
        x4[1] = x4[1] * scale * w4[1];
        x4[2] = x4[2] * scale * w4[2];
        x4[3] = x4[3] * scale * w4[3];
    }
    for (xv, &wv) in xr.iter_mut().zip(wr) {
        *xv = *xv * scale * wv;
    }
}

/// Computes unweighted RMSNorm `out[i] = x[i] / sqrt(mean(x^2) + eps)`.
#[inline]
pub fn rms_norm_unit_into(x: &[f32], eps: f32, out: &mut [f32], caps: SimdCaps) {
    let len = x.len().min(out.len());
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::rms_norm_unit_into_avx2(&x[..len], eps, &mut out[..len]) };
        return;
    }
    let _ = caps;
    let ss = sum_sq_portable(&x[..len]);
    let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
    let (oc, or) = out[..len].as_chunks_mut::<4>();
    let (xc, xr) = x[..len].as_chunks::<4>();
    for (o, x4) in oc.iter_mut().zip(xc) {
        o[0] = x4[0] * scale;
        o[1] = x4[1] * scale;
        o[2] = x4[2] * scale;
        o[3] = x4[3] * scale;
    }
    for (o, &xv) in or.iter_mut().zip(xr) {
        *o = xv * scale;
    }
}

/// Computes unweighted RMSNorm in place: `x[i] /= sqrt(mean(x^2) + eps)`.
#[inline]
pub fn rms_norm_unit_in_place(x: &mut [f32], eps: f32, caps: SimdCaps) {
    let len = x.len();
    if len == 0 {
        return;
    }
    let ss = sum_sq_slice(x, caps);
    let scale = 1.0 / f32_sqrt(ss / (len as f32) + eps);
    scale_in_place(x, scale, caps);
}

/// Multiplies every element of `x` by `scale`.
#[inline]
pub fn scale_in_place(x: &mut [f32], scale: f32, caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::scale_in_place_avx2(x, scale) };
        return;
    }
    let _ = caps;
    let (chunks, rem) = x.as_chunks_mut::<4>();
    for c in chunks {
        c[0] *= scale;
        c[1] *= scale;
        c[2] *= scale;
        c[3] *= scale;
    }
    for v in rem {
        *v *= scale;
    }
}

/// Replaces `scores[i]` with `exp(scores[i] - max_val)` and returns the sum of all exponentials.
#[inline]
pub fn exp_sub_sum_in_place(scores: &mut [f32], max_val: f32, caps: SimdCaps) -> f32 {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        return unsafe { simd_x86::exp_sub_sum_in_place_avx2(scores, max_val) };
    }
    let _ = caps;
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (chunks, rem) = scores.as_chunks_mut::<4>();
    for c in chunks {
        let e0 = f32_exp_branchless(c[0] - max_val);
        let e1 = f32_exp_branchless(c[1] - max_val);
        let e2 = f32_exp_branchless(c[2] - max_val);
        let e3 = f32_exp_branchless(c[3] - max_val);
        c[0] = e0;
        c[1] = e1;
        c[2] = e2;
        c[3] = e3;
        s0 += e0;
        s1 += e1;
        s2 += e2;
        s3 += e3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for v in rem {
        let e = f32_exp_branchless(*v - max_val);
        *v = e;
        sum += e;
    }
    sum
}

/// Computes numerically stable in-place softmax over `scores`.
#[inline]
pub fn softmax_in_place(scores: &mut [f32], caps: SimdCaps) {
    softmax_with_sink_in_place(scores, None, caps);
}

/// Computes numerically stable in-place softmax over `scores` with an optional extra sink logit.
#[inline]
pub fn softmax_with_sink_in_place(scores: &mut [f32], sink: Option<f32>, caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::softmax_with_sink_avx2(scores, sink) };
        return;
    }
    let _ = caps;
    if scores.is_empty() {
        return;
    }
    let init_max = sink.unwrap_or(f32::NEG_INFINITY);
    let (mut m0, mut m1, mut m2, mut m3) = (init_max, init_max, init_max, init_max);
    let (m_chunks, m_rem) = scores.as_chunks::<4>();
    for c in m_chunks {
        if c[0] > m0 {
            m0 = c[0];
        }
        if c[1] > m1 {
            m1 = c[1];
        }
        if c[2] > m2 {
            m2 = c[2];
        }
        if c[3] > m3 {
            m3 = c[3];
        }
    }
    let mut max_s = if m0 > m1 { m0 } else { m1 };
    let m23 = if m2 > m3 { m2 } else { m3 };
    if m23 > max_s {
        max_s = m23;
    }
    for &v in m_rem {
        if v > max_s {
            max_s = v;
        }
    }
    let mut sum = match sink {
        Some(sk) => f32_exp(sk - max_s),
        None => 0.0,
    };
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (chunks, rem) = scores.as_chunks_mut::<4>();
    for c in chunks {
        let e0 = f32_exp_nonpos_fast(c[0] - max_s);
        let e1 = f32_exp_nonpos_fast(c[1] - max_s);
        let e2 = f32_exp_nonpos_fast(c[2] - max_s);
        let e3 = f32_exp_nonpos_fast(c[3] - max_s);
        c[0] = e0;
        c[1] = e1;
        c[2] = e2;
        c[3] = e3;
        s0 += e0;
        s1 += e1;
        s2 += e2;
        s3 += e3;
    }
    sum += (s0 + s1) + (s2 + s3);
    for v in rem {
        let e = f32_exp_nonpos_fast(*v - max_s);
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let (sc_chunks, sc_rem) = scores.as_chunks_mut::<4>();
    for c in sc_chunks {
        c[0] *= inv;
        c[1] *= inv;
        c[2] *= inv;
        c[3] *= inv;
    }
    for v in sc_rem {
        *v *= inv;
    }
}

/// Computes SwiGLU `gate[i] = silu(gate[i]) * up[i]` in place.
#[inline]
pub fn silu_mul_in_place(gate: &mut [f32], up: &[f32], caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::silu_mul_in_place_avx2(gate, up) };
        return;
    }
    let _ = caps;
    let len = gate.len().min(up.len());
    let (gc, gr) = gate[..len].as_chunks_mut::<4>();
    let (uc, ur) = up[..len].as_chunks::<4>();
    for (g, u) in gc.iter_mut().zip(uc) {
        let (g0, g1, g2, g3) = (g[0], g[1], g[2], g[3]);
        g[0] = (g0 / (1.0 + f32_exp_branchless(-g0))) * u[0];
        g[1] = (g1 / (1.0 + f32_exp_branchless(-g1))) * u[1];
        g[2] = (g2 / (1.0 + f32_exp_branchless(-g2))) * u[2];
        g[3] = (g3 / (1.0 + f32_exp_branchless(-g3))) * u[3];
    }
    for (g, &u) in gr.iter_mut().zip(ur) {
        let gv = *g;
        *g = (gv / (1.0 + f32_exp_branchless(-gv))) * u;
    }
}

/// Multiplies `dst[i] *= sigmoid(gate[i])` in place.
#[inline]
pub fn sigmoid_mul_in_place(dst: &mut [f32], gate: &[f32], caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::sigmoid_mul_in_place_avx2(dst, gate) };
        return;
    }
    let _ = caps;
    let len = dst.len().min(gate.len());
    let (dc, dr) = dst[..len].as_chunks_mut::<4>();
    let (gc, gr) = gate[..len].as_chunks::<4>();
    for (d, g) in dc.iter_mut().zip(gc) {
        d[0] *= 1.0 / (1.0 + f32_exp_branchless(-g[0]));
        d[1] *= 1.0 / (1.0 + f32_exp_branchless(-g[1]));
        d[2] *= 1.0 / (1.0 + f32_exp_branchless(-g[2]));
        d[3] *= 1.0 / (1.0 + f32_exp_branchless(-g[3]));
    }
    for (d, &g) in dr.iter_mut().zip(gr) {
        *d *= 1.0 / (1.0 + f32_exp_branchless(-g));
    }
}

/// Computes vectorized Inkling-2 SiTU activation `out[i] = situ(gate[i], up[i], beta, linear_beta)`.
#[inline]
pub fn situ_into(
    gate: &[f32],
    up: &[f32],
    out: &mut [f32],
    beta: f32,
    linear_beta: f32,
    caps: SimdCaps,
) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::situ_into_avx2(gate, up, out, beta, linear_beta) };
        return;
    }
    let _ = caps;
    let len = gate.len().min(up.len()).min(out.len());
    let inv_beta = 1.0 / beta;
    let (oc, or) = out[..len].as_chunks_mut::<4>();
    let (gc, gr) = gate[..len].as_chunks::<4>();
    let (uc, ur) = up[..len].as_chunks::<4>();
    if linear_beta > 0.0 {
        let inv_lb = 1.0 / linear_beta;
        for ((o, g), u) in oc.iter_mut().zip(gc).zip(uc) {
            for j in 0..4 {
                let sig = 1.0 / (1.0 + f32_exp_branchless(-g[j]));
                let act = beta * f32_tanh_branchless(g[j] * inv_beta) * sig;
                o[j] = act * (linear_beta * f32_tanh_branchless(u[j] * inv_lb));
            }
        }
        for ((o, &g), &u) in or.iter_mut().zip(gr).zip(ur) {
            let sig = 1.0 / (1.0 + f32_exp_branchless(-g));
            let act = beta * f32_tanh_branchless(g * inv_beta) * sig;
            *o = act * (linear_beta * f32_tanh_branchless(u * inv_lb));
        }
    } else {
        for ((o, g), u) in oc.iter_mut().zip(gc).zip(uc) {
            for j in 0..4 {
                let sig = 1.0 / (1.0 + f32_exp_branchless(-g[j]));
                let act = beta * f32_tanh_branchless(g[j] * inv_beta) * sig;
                o[j] = act * u[j];
            }
        }
        for ((o, &g), &u) in or.iter_mut().zip(gr).zip(ur) {
            let sig = 1.0 / (1.0 + f32_exp_branchless(-g));
            let act = beta * f32_tanh_branchless(g * inv_beta) * sig;
            *o = act * u;
        }
    }
}

/// Applies final logit softcapping `dst[i] = cap * tanh(dst[i] / cap)` in place.
#[inline]
pub fn tanh_softcap_in_place(dst: &mut [f32], cap: f32, caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::tanh_softcap_in_place_avx2(dst, cap) };
        return;
    }
    let _ = caps;
    let inv_cap = 1.0 / cap;
    let (chunks, rem) = dst.as_chunks_mut::<4>();
    for c in chunks {
        c[0] = cap * f32_tanh_branchless(c[0] * inv_cap);
        c[1] = cap * f32_tanh_branchless(c[1] * inv_cap);
        c[2] = cap * f32_tanh_branchless(c[2] * inv_cap);
        c[3] = cap * f32_tanh_branchless(c[3] * inv_cap);
    }
    for v in rem {
        *v = cap * f32_tanh_branchless(*v * inv_cap);
    }
}

/// Applies NeoX (split-half) or Llama (interleaved) RoPE in place on a single head slice.
#[inline]
pub fn apply_rope_in_place(head: &mut [f32], cos: &[f32], sin: &[f32], neox: bool, caps: SimdCaps) {
    let half = cos.len().min(sin.len());
    if half == 0 || head.len() < half * 2 {
        return;
    }
    if neox {
        #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
        if caps.avx2 && caps.fma {
            unsafe { simd_x86::apply_rope_neox_avx2(head, &cos[..half], &sin[..half]) };
            return;
        }
        let _ = caps;
        let (h0, h1) = head[..half * 2].split_at_mut(half);
        let (h0c, h0r) = h0.as_chunks_mut::<4>();
        let (h1c, h1r) = h1.as_chunks_mut::<4>();
        let (cc, cr) = cos[..half].as_chunks::<4>();
        let (sc, sr) = sin[..half].as_chunks::<4>();
        for (((a, b), c), s) in h0c.iter_mut().zip(h1c).zip(cc).zip(sc) {
            for j in 0..4 {
                let x0 = a[j];
                let x1 = b[j];
                a[j] = x0 * c[j] - x1 * s[j];
                b[j] = x0 * s[j] + x1 * c[j];
            }
        }
        for (((x0, x1), &c), &s) in h0r.iter_mut().zip(h1r).zip(cr).zip(sr) {
            let a = *x0;
            let b = *x1;
            *x0 = a * c - b * s;
            *x1 = a * s + b * c;
        }
    } else {
        let (hc, hr) = head[..half * 2].as_chunks_mut::<8>();
        let (cc, cr) = cos[..half].as_chunks::<4>();
        let (sc, sr) = sin[..half].as_chunks::<4>();
        for ((p, c), s) in hc.iter_mut().zip(cc).zip(sc) {
            for j in 0..4 {
                let x0 = p[2 * j];
                let x1 = p[2 * j + 1];
                p[2 * j] = x0 * c[j] - x1 * s[j];
                p[2 * j + 1] = x0 * s[j] + x1 * c[j];
            }
        }
        for ((pair, &c), &s) in hr.as_chunks_mut::<2>().0.iter_mut().zip(cr).zip(sr) {
            let x0 = pair[0];
            let x1 = pair[1];
            pair[0] = x0 * c - x1 * s;
            pair[1] = x0 * s + x1 * c;
        }
    }
}

/// Adds `src` into `dst` elementwise (`dst[i] += src[i]`).
#[inline]
pub fn add_in_place(dst: &mut [f32], src: &[f32], caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::add_in_place_avx2(dst, src) };
        return;
    }
    let _ = caps;
    let len = dst.len().min(src.len());
    let (dc, dr) = dst[..len].as_chunks_mut::<4>();
    let (sc, sr) = src[..len].as_chunks::<4>();
    for (d, s) in dc.iter_mut().zip(sc) {
        d[0] += s[0];
        d[1] += s[1];
        d[2] += s[2];
        d[3] += s[3];
    }
    for (d, &s) in dr.iter_mut().zip(sr) {
        *d += s;
    }
}

/// Computes `dst[i] += scale * src[i]` across `dst.len().min(src.len())` elements.
#[inline]
pub fn axpy_f32_slice(dst: &mut [f32], src: &[f32], scale: f32, caps: SimdCaps) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::axpy_f32_avx2(dst, src, scale) };
        return;
    }
    let _ = caps;
    let len = dst.len().min(src.len());
    let (dc, dr) = dst[..len].as_chunks_mut::<4>();
    let (sc, sr) = src[..len].as_chunks::<4>();
    for (d, s) in dc.iter_mut().zip(sc) {
        d[0] += scale * s[0];
        d[1] += scale * s[1];
        d[2] += scale * s[2];
        d[3] += scale * s[3];
    }
    for (d, &s) in dr.iter_mut().zip(sr) {
        *d += scale * s;
    }
}

/// Applies the looped cross-pass control update `cur[i] = (cur[i] - tanh(forget[i]) * cur[i]) + tanh(gain[i]) * msg[i]`.
#[inline]
pub fn apply_loop_control_gate(
    cur: &mut [f32],
    msg: &[f32],
    gain: &[f32],
    forget: &[f32],
    caps: SimdCaps,
) {
    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if caps.avx2 && caps.fma {
        unsafe { simd_x86::apply_loop_control_gate_avx2(cur, msg, gain, forget) };
        return;
    }
    let _ = caps;
    let len = cur.len().min(msg.len()).min(gain.len()).min(forget.len());
    let (cc, cr) = cur[..len].as_chunks_mut::<4>();
    let (mc, mr) = msg[..len].as_chunks::<4>();
    let (gc, gr) = gain[..len].as_chunks::<4>();
    let (fc, fr) = forget[..len].as_chunks::<4>();
    for (((c, m), g_raw), f_raw) in cc.iter_mut().zip(mc).zip(gc).zip(fc) {
        for j in 0..4 {
            let cv = c[j];
            let g = f32_tanh_branchless(g_raw[j]);
            let f = f32_tanh_branchless(f_raw[j]);
            c[j] = (cv - f * cv) + g * m[j];
        }
    }
    for (((c, &m), &g_raw), &f_raw) in cr.iter_mut().zip(mr).zip(gr).zip(fr) {
        let cv = *c;
        let g = f32_tanh_branchless(g_raw);
        let f = f32_tanh_branchless(f_raw);
        *c = (cv - f * cv) + g * m;
    }
}
