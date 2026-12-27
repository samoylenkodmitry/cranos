//! RouteCrack 2.0 draftless speculative decoding engine (`#![no_std]`).
//!
//! Ported from `synchopate/llama-modchip` (`speculative/cpp/rc_arbiter_l1.h`):
//! - 832 B cache-line-aligned `10 -> 16 -> 1` ClippedReLU L1 micro-arbiter
//! - O(1) Two-Zone 3-gram suffix index (Hot Zone <= 16K + Cold Zone)
//! - Stockfish-PVS Zobrist transposition tables (`tt6`/`tt5`/`tt4`/`tt3`) with history gravity
//! - Marginal expected `tokens/ms` horizon selector (up to 5 draft tokens per verification pass)
//! - Zero-allocation single-pass top-k MoE expert selector (`select_top_k_indices`)

#![allow(clippy::excessive_precision)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::gguf::push_u64_dec;

pub const RC2_MAX_DRAFT: usize = 5;
const HOT_ZONE_WINDOW: usize = 16_384;
const SUFFIX_BUCKETS: usize = 16_384; // power of 2
const SUFFIX_SLOTS: usize = 4;
const TT_SIZE: usize = 4_096; // power of 2 per order

#[derive(Clone, Copy, Debug)]
pub struct Rc2StepFeatures {
    pub mtp_p1: f32,
    pub mtp_margin: f32,
    pub suffix_match_len: f32,
    pub suffix_hit_count: f32,
    pub zone_is_hot: f32,
    pub sf_tt_wins: f32,
    pub sf_tt_history: f32,
    pub depth_d: f32,
    pub recent_accept_ema: f32,
    pub is_structural_tok: f32,
}

impl Default for Rc2StepFeatures {
    fn default() -> Self {
        Self {
            mtp_p1: 0.0,
            mtp_margin: 0.0,
            suffix_match_len: 0.0,
            suffix_hit_count: 0.0,
            zone_is_hot: 0.0,
            sf_tt_wins: 0.0,
            sf_tt_history: 0.0,
            depth_d: 0.0,
            recent_accept_ema: 0.72,
            is_structural_tok: 0.0,
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Rc2L1ArbiterWeights {
    pub w1_col: [[f32; 16]; 10], // 640 B
    pub b1: [f32; 16],           // 64 B
    pub w2: [f32; 16],           // 64 B
    pub b2: f32,
    pub cost_conservatism: f32,
    pub mtp_pass_cost: f32,
    pub rollback_cost: f32,
    pub fastpath_q0_min: f32,
    pub stem_probe_q0_min: f32,
    pub target_batch_cost: [f32; 6],
}

const _: () = assert!(core::mem::size_of::<Rc2L1ArbiterWeights>() == 832);

/// Profile 2 from `rc_arbiter_l1.h`: Medium/Fast Non-MTP MoE (26B–30B, e.g., Inkling-2-Mini).
pub const RC2_DRAFTLESS_ARBITER: Rc2L1ArbiterWeights = Rc2L1ArbiterWeights {
    w1_col: [
        [
            2.693240, 0.350000, 0.850000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.000000, -0.250000, 0.000000, 0.000000, 0.500000, -0.950000, -2.400000,
        ],
        [
            0.250000, 1.350000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.900000, -2.200000, 2.105263, 1.550000, 0.950000, 1.850000,
            -0.850000, 0.000000, -0.300000, 0.000000, 1.450000, 0.500000, -1.600000, -2.800000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.300000, 0.350000, 1.350000, 0.300000,
            -0.900000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.650000, 0.000000, -0.800000,
            0.000000, 0.200000, 0.000000, 0.550000, 0.350000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.850000, -1.500000, 0.000000, 0.000000, 0.000000, 0.000000,
            -0.800000, 1.400000, 0.000000, 0.650000, 0.000000, 0.400000, -1.200000, -2.200000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.950000, -2.200000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.000000, 1.600000, -0.200000, -0.250000, 0.000000, 0.000000,
            1.300000, 0.000000, 0.000000, 0.000000, 0.750000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.350000, -1.450000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.650000, 0.000000, 0.000000, 0.000000, 0.250000, 0.000000,
            0.000000, 0.000000, 0.000000, 0.950000, 0.350000, 0.000000, 0.000000, -0.900000,
        ],
    ],
    b1: [
        -1.693240, -0.180000, -0.950000, -0.420000, -1.105263, -1.020000, -0.820000, -0.880000,
        -0.220000, -0.620000, -0.080000, -0.850000, -0.880000, -1.100000, 1.050000, 0.920000,
    ],
    w2: [
        2.191400, 1.187900, 1.525700, -2.312700, 3.102300, 2.042000, 1.510700, 1.522000, -1.056300,
        2.150000, -4.665400, 0.962100, 1.956500, 0.615700, -2.661800, -3.851400,
    ],
    b2: -1.109000,
    cost_conservatism: 1.05200,
    mtp_pass_cost: 0.00000,
    rollback_cost: 0.03000,
    fastpath_q0_min: 0.00000,
    stem_probe_q0_min: 1.00000,
    target_batch_cost: [1.000000, 1.315000, 1.625000, 1.930000, 2.230000, 2.525000],
};

/// Profile 3 from `rc_arbiter_l1.h`: Bandwidth-bound ultra-large MoE (> 35 GiB).
pub const RC2_HEAVY_MOE_DRAFTLESS_ARBITER: Rc2L1ArbiterWeights = Rc2L1ArbiterWeights {
    w1_col: [
        [
            2.898551, 0.350000, 0.850000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.000000, -0.250000, 0.000000, 0.000000, 0.500000, -0.950000, -2.400000,
        ],
        [
            0.250000, 1.350000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.900000, -2.200000, 2.399232, 1.550000, 0.950000, 1.850000,
            -0.850000, 0.000000, -0.300000, 0.000000, 1.450000, 0.500000, -1.600000, -2.800000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.300000, 0.350000, 1.350000, 0.300000,
            -0.900000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.650000, 0.000000, -0.800000,
            0.000000, 0.200000, 0.000000, 0.550000, 0.350000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.850000, -1.500000, 0.000000, 0.000000, 0.000000, 0.000000,
            -0.800000, 1.400000, 0.000000, 0.650000, 0.000000, 0.400000, -1.200000, -2.200000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.950000, -2.200000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.000000, 1.600000, -0.200000, -0.250000, 0.000000, 0.000000,
            1.300000, 0.000000, 0.000000, 0.000000, 0.750000, 0.000000, 0.000000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000,
            0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.350000, -1.450000, 0.000000,
        ],
        [
            0.000000, 0.000000, 0.650000, 0.000000, 0.000000, 0.000000, 0.250000, 0.000000,
            0.000000, 0.000000, 0.000000, 0.950000, 0.350000, 0.000000, 0.000000, -0.900000,
        ],
    ],
    b1: [
        -1.898551, -0.180000, -0.950000, -0.420000, -1.399232, -1.020000, -0.820000, -0.880000,
        -0.220000, -0.620000, -0.080000, -0.850000, -0.880000, -1.100000, 1.050000, 0.920000,
    ],
    w2: [
        1.625200, 1.460000, 1.951400, -1.981800, 2.974600, 1.273200, 1.579900, 1.490200, -1.651900,
        2.250000, -4.753300, 1.610000, 1.915700, 0.635500, -2.750300, -4.283000,
    ],
    b2: -1.180000,
    cost_conservatism: 1.08440,
    mtp_pass_cost: 0.00000,
    rollback_cost: 0.03200,
    fastpath_q0_min: 0.00000,
    stem_probe_q0_min: 1.00000,
    target_batch_cost: [1.000000, 1.395000, 1.785000, 2.170000, 2.550000, 2.925000],
};

/// Selects up to `k` highest-scoring indices from `scores` in a single O(N) zero-allocation pass.
/// Results are sorted descending by score with deterministic lower-index tie-breaking.
/// Non-NaN entries always outrank `NaN`; returns the number of selected slots (`<= k.min(scores.len())`).
#[inline]
pub fn select_top_k_indices(
    scores: &[f32],
    k: usize,
    out_idx: &mut [usize],
    out_val: &mut [f32],
) -> usize {
    let cap = k.min(scores.len()).min(out_idx.len()).min(out_val.len());
    if cap == 0 {
        return 0;
    }
    let mut filled = 0usize;
    let mut pos = 0usize;
    while pos < scores.len() && filled < cap {
        let val = scores[pos];
        if !val.is_nan() {
            let mut ins = filled;
            while ins > 0 && val > out_val[ins - 1] {
                out_val[ins] = out_val[ins - 1];
                out_idx[ins] = out_idx[ins - 1];
                ins -= 1;
            }
            out_val[ins] = val;
            out_idx[ins] = pos;
            filled += 1;
        }
        pos += 1;
    }
    if filled < cap || pos >= scores.len() {
        return filled;
    }

    let mut thresh = out_val[cap - 1];
    let (chunks, rem) = scores[pos..].as_chunks::<8>();
    let mut base = pos;
    for c in chunks {
        let m01 = c[0].max(c[1]);
        let m23 = c[2].max(c[3]);
        let m45 = c[4].max(c[5]);
        let m67 = c[6].max(c[7]);
        let cmax = m01.max(m23).max(m45.max(m67));
        if cmax > thresh {
            for (lane, &val) in c.iter().enumerate() {
                if val > thresh {
                    let mut ins = cap - 1;
                    while ins > 0 && val > out_val[ins - 1] {
                        out_val[ins] = out_val[ins - 1];
                        out_idx[ins] = out_idx[ins - 1];
                        ins -= 1;
                    }
                    out_val[ins] = val;
                    out_idx[ins] = base + lane;
                    thresh = out_val[cap - 1];
                }
            }
        }
        base += 8;
    }
    for (lane, &val) in rem.iter().enumerate() {
        if val > thresh {
            let mut ins = cap - 1;
            while ins > 0 && val > out_val[ins - 1] {
                out_val[ins] = out_val[ins - 1];
                out_idx[ins] = out_idx[ins - 1];
                ins -= 1;
            }
            out_val[ins] = val;
            out_idx[ins] = base + lane;
            thresh = out_val[cap - 1];
        }
    }
    filled
}

#[inline]
fn sanitize_feature(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn fast_sigmoid(z: f32) -> f32 {
    if z.is_nan() || z <= -12.0 {
        return 0.000006;
    }
    if z >= 12.0 {
        return 0.999994;
    }
    let x = -z * core::f32::consts::LOG2_E;
    let t = x as i32;
    let xi = t - i32::from((t as f32) > x);
    let f = x - (xi as f32);
    let p = 1.0
        + f * (0.69315309
            + f * (0.24015362 + f * (0.05582825 + f * (0.00898898 + f * 0.00187682))));
    let bits = ((xi + 127) as u32) << 23;
    let scale = f32::from_bits(bits);
    1.0 / (1.0 + p * scale)
}

#[cfg(all(target_arch = "x86_64", feature = "avx2"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn arbiter_logit_avx2(x: &[f32; 10], w: &Rc2L1ArbiterWeights) -> f32 {
    use core::arch::x86_64::*;

    let mut h0 = unsafe { _mm256_load_ps(w.b1.as_ptr()) };
    let mut h1 = unsafe { _mm256_load_ps(w.b1.as_ptr().add(8)) };
    for j in 0..10 {
        let vx = _mm256_set1_ps(x[j]);
        let col = w.w1_col[j].as_ptr();
        let c0 = unsafe { _mm256_load_ps(col) };
        let c1 = unsafe { _mm256_load_ps(col.add(8)) };
        h0 = _mm256_fmadd_ps(vx, c0, h0);
        h1 = _mm256_fmadd_ps(vx, c1, h1);
    }
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    h0 = _mm256_min_ps(_mm256_max_ps(h0, zero), one);
    h1 = _mm256_min_ps(_mm256_max_ps(h1, zero), one);

    let p0 = _mm256_mul_ps(h0, unsafe { _mm256_load_ps(w.w2.as_ptr()) });
    let p1 = _mm256_mul_ps(h1, unsafe { _mm256_load_ps(w.w2.as_ptr().add(8)) });
    let s8 = _mm256_add_ps(p0, p1);
    let hi = _mm256_extractf128_ps::<1>(s8);
    let lo = _mm256_castps256_ps128(s8);
    let s4 = _mm_add_ps(lo, hi);
    let sh = _mm_movehl_ps(s4, s4);
    let s2 = _mm_add_ps(s4, sh);
    let sh2 = _mm_shuffle_ps::<1>(s2, s2);
    w.b2 + _mm_cvtss_f32(_mm_add_ss(s2, sh2))
}

#[cfg(all(target_arch = "x86_64", feature = "avx2"))]
#[inline]
fn has_avx2_fma() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let caps = crate::quant::SimdCaps::detect();
            let ok = caps.avx2 && caps.fma;
            STATE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

/// Evaluates the 832 B `10 -> 16 -> 1` ClippedReLU L1 micro-arbiter.
#[inline]
pub fn predict_accept_prob(f: &Rc2StepFeatures, w: &Rc2L1ArbiterWeights) -> f32 {
    let x = [
        sanitize_feature(f.mtp_p1),
        sanitize_feature(f.mtp_margin),
        sanitize_feature(f.suffix_match_len),
        sanitize_feature(f.suffix_hit_count),
        sanitize_feature(f.zone_is_hot),
        sanitize_feature(f.sf_tt_wins),
        sanitize_feature(f.sf_tt_history),
        sanitize_feature(f.depth_d),
        sanitize_feature(f.recent_accept_ema),
        sanitize_feature(f.is_structural_tok),
    ];

    #[cfg(all(target_arch = "x86_64", feature = "avx2"))]
    if has_avx2_fma() {
        let z = unsafe { arbiter_logit_avx2(&x, w) };
        return fast_sigmoid(z);
    }

    let mut h = w.b1;
    for (&xj, col) in x.iter().zip(&w.w1_col) {
        if xj != 0.0 {
            for (hi, &ci) in h.iter_mut().zip(col) {
                *hi += xj * ci;
            }
        }
    }
    let mut prod = [0.0f32; 16];
    for ((dst, &hi), &w2i) in prod.iter_mut().zip(&h).zip(&w.w2) {
        // IEEE maxNum/minNum maps NaN -> 0.0 (unlike `f32::clamp`, which propagates NaN).
        #[expect(clippy::manual_clamp)]
        let act = hi.max(0.0).min(1.0);
        *dst = act * w2i;
    }
    let mut s8 = [0.0f32; 8];
    for i in 0..8 {
        s8[i] = prod[i] + prod[i + 8];
    }
    let mut s4 = [0.0f32; 4];
    for i in 0..4 {
        s4[i] = s8[i] + s8[i + 4];
    }
    let s2_0 = s4[0] + s4[2];
    let s2_1 = s4[1] + s4[3];
    fast_sigmoid(w.b2 + (s2_0 + s2_1))
}

#[inline]
fn expected_cycle_cost(
    k: usize,
    n_mtp_passes: usize,
    p_all_accepted: f32,
    w: &Rc2L1ArbiterWeights,
) -> f32 {
    let kc = k.min(5);
    let rb = if kc > 0 {
        w.rollback_cost * (1.0 - p_all_accepted)
    } else {
        0.0
    };
    (n_mtp_passes as f32) * w.mtp_pass_cost + w.target_batch_cost[kc] + rb
}

#[inline]
pub fn should_append_token(
    d: usize,
    q_d: f32,
    io_e_tok: &mut f32,
    io_p_surv: &mut f32,
    w: &Rc2L1ArbiterWeights,
) -> bool {
    if d >= RC2_MAX_DRAFT {
        return false;
    }
    let prev_cost = expected_cycle_cost(d, 0, *io_p_surv, w);
    let next_surv = *io_p_surv * q_d;
    let next_tok = *io_e_tok + next_surv;
    let raw_next_cost = expected_cycle_cost(d + 1, 0, next_surv, w);
    let adj_next_cost = prev_cost + (raw_next_cost - prev_cost) * w.cost_conservatism;

    if next_tok * prev_cost > *io_e_tok * adj_next_cost {
        *io_e_tok = next_tok;
        *io_p_surv = next_surv;
        true
    } else {
        false
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_3gram(a: u32, b: u32, c: u32) -> usize {
    let h = mix64((a as u64) ^ ((b as u64).rotate_left(21)) ^ ((c as u64).rotate_left(42)));
    (h as usize) & (SUFFIX_BUCKETS - 1)
}

#[inline]
fn zobrist_order<const ORDER: usize>(tokens: &[u32]) -> (usize, u32) {
    let mut h = 0x9e3779b97f4a7c15u64;
    let slice = &tokens[..ORDER];
    for (i, &tok) in slice.iter().enumerate() {
        let k = mix64(((tok as u64) << 16) ^ (i as u64).wrapping_mul(0x517cc1b727220a95));
        h = h.rotate_left(13) ^ k;
    }
    let idx = (h as usize) & (TT_SIZE - 1);
    let tag = ((h >> 32) as u32) | 1; // non-zero tag marks occupied
    (idx, tag)
}

#[inline]
fn zobrist_ngram(tokens: &[u32]) -> (usize, u32) {
    match tokens.len() {
        3 => zobrist_order::<3>(tokens),
        4 => zobrist_order::<4>(tokens),
        5 => zobrist_order::<5>(tokens),
        6 => zobrist_order::<6>(tokens),
        _ => {
            let mut h = 0x9e3779b97f4a7c15u64;
            for (i, &tok) in tokens.iter().enumerate() {
                let k = mix64(((tok as u64) << 16) ^ (i as u64).wrapping_mul(0x517cc1b727220a95));
                h = h.rotate_left(13) ^ k;
            }
            let idx = (h as usize) & (TT_SIZE - 1);
            let tag = ((h >> 32) as u32) | 1;
            (idx, tag)
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SuffixBucket {
    pos: [u32; SUFFIX_SLOTS],
    len: u8,
    cursor: u8,
}

#[derive(Clone, Copy, Default)]
struct TtEntry {
    tag: u32,
    next_tok: u32,
    wins: u16,
    history: i16,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct RouteCrackStats {
    pub spec_rounds: u64,
    pub direct_rounds: u64,
    pub total_drafted: u64,
    pub total_accepted: u64,
}

impl RouteCrackStats {
    pub fn accept_pct(&self) -> u32 {
        (self.total_accepted * 100)
            .checked_div(self.total_drafted)
            .unwrap_or(0) as u32
    }

    /// Writes compact JSON telemetry into `out` with zero heap allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"spec_rounds\":");
        push_u64_dec(out, self.spec_rounds);
        out.push_str(",\"direct_rounds\":");
        push_u64_dec(out, self.direct_rounds);
        out.push_str(",\"total_drafted\":");
        push_u64_dec(out, self.total_drafted);
        out.push_str(",\"total_accepted\":");
        push_u64_dec(out, self.total_accepted);
        out.push_str(",\"accept_pct\":");
        push_u64_dec(out, self.accept_pct() as u64);
        out.push('}');
    }
}

/// Complete draftless RouteCrack 2.0 speculative token proposer + telemetry.
pub struct RouteCrackEngine {
    arbiter: Rc2L1ArbiterWeights,
    history: Vec<u32>,
    suffix_table: Vec<SuffixBucket>,
    tt: Vec<TtEntry>, // flat [4 orders (3..=6) * TT_SIZE]
    recent_accept_ema: f32,
    pub stats: RouteCrackStats,
}

impl RouteCrackEngine {
    pub fn new(heavy_moe: bool) -> Self {
        Self {
            arbiter: if heavy_moe {
                RC2_HEAVY_MOE_DRAFTLESS_ARBITER
            } else {
                RC2_DRAFTLESS_ARBITER
            },
            history: Vec::with_capacity(4096),
            suffix_table: vec![SuffixBucket::default(); SUFFIX_BUCKETS],
            tt: vec![TtEntry::default(); 4 * TT_SIZE],
            recent_accept_ema: 0.72,
            stats: RouteCrackStats::default(),
        }
    }

    pub fn clear(&mut self) {
        self.history.clear();
        self.suffix_table.fill(SuffixBucket::default());
        self.tt.fill(TtEntry::default());
        self.recent_accept_ema = 0.72;
        self.stats = RouteCrackStats::default();
    }

    /// Indexes a slice of committed tokens (prompt or verified output).
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let prev_len = self.history.len();
        self.history.extend_from_slice(tokens);
        let new_len = self.history.len();
        let start = prev_len.max(3);
        let hist = self.history.as_slice();
        for n in start..new_len {
            let bucket = hash_3gram(hist[n - 3], hist[n - 2], hist[n - 1]);
            let slot = &mut self.suffix_table[bucket];
            let c = (slot.cursor as usize) & (SUFFIX_SLOTS - 1);
            slot.pos[c] = n as u32;
            slot.cursor = ((c + 1) & (SUFFIX_SLOTS - 1)) as u8;
            if (slot.len as usize) < SUFFIX_SLOTS {
                slot.len += 1;
            }
        }
    }

    #[inline]
    fn write_tt_entry(entry: &mut TtEntry, tag: u32, tok: u32) {
        if entry.tag == tag && entry.next_tok == tok {
            entry.wins = entry.wins.saturating_add(1).min(16);
            entry.history = (entry.history as i32 + 64).min(512) as i16;
        } else {
            entry.tag = tag;
            entry.next_tok = tok;
            entry.wins = 1;
            entry.history = 48;
        }
    }

    fn push_token(&mut self, tok: u32, reinforce_tt: bool) {
        let n = self.history.len();
        if n >= 3 {
            let bucket = hash_3gram(
                self.history[n - 3],
                self.history[n - 2],
                self.history[n - 1],
            );
            let slot = &mut self.suffix_table[bucket];
            let c = (slot.cursor as usize) & (SUFFIX_SLOTS - 1);
            slot.pos[c] = n as u32;
            slot.cursor = ((c + 1) & (SUFFIX_SLOTS - 1)) as u8;
            if (slot.len as usize) < SUFFIX_SLOTS {
                slot.len += 1;
            }
            if reinforce_tt {
                if n >= 6 {
                    let tail = &self.history[n - 6..n];
                    let (i3, t3) = zobrist_order::<3>(&tail[3..6]);
                    let (i4, t4) = zobrist_order::<4>(&tail[2..6]);
                    let (i5, t5) = zobrist_order::<5>(&tail[1..6]);
                    let (i6, t6) = zobrist_order::<6>(tail);
                    for (order_idx, (idx, tag)) in
                        [(0, (i3, t3)), (1, (i4, t4)), (2, (i5, t5)), (3, (i6, t6))]
                    {
                        Self::write_tt_entry(&mut self.tt[order_idx * TT_SIZE + idx], tag, tok);
                    }
                } else {
                    let tail = &self.history[..n];
                    let (i3, t3) = zobrist_order::<3>(&tail[n - 3..n]);
                    Self::write_tt_entry(&mut self.tt[i3], t3, tok);
                    if n >= 4 {
                        let (i4, t4) = zobrist_order::<4>(&tail[n - 4..n]);
                        Self::write_tt_entry(&mut self.tt[TT_SIZE + i4], t4, tok);
                    }
                    if n >= 5 {
                        let (i5, t5) = zobrist_order::<5>(&tail[n - 5..n]);
                        Self::write_tt_entry(&mut self.tt[2 * TT_SIZE + i5], t5, tok);
                    }
                }
            }
        }
        self.history.push(tok);
    }

    // Queries the Two-Zone 3-gram suffix index against a materialized trailing window `tail`
    // (the last `tail.len() >= 3` tokens of `[history..., draft...]`, where `total = history.len() + draft.len()`).
    fn query_suffix_tail(&self, tail: &[u32], total: usize) -> Option<(u32, usize, usize, bool)> {
        let tlen = tail.len();
        if tlen < 3 {
            return None;
        }
        let hlen = self.history.len();
        let a = tail[tlen - 3];
        let b = tail[tlen - 2];
        let c = tail[tlen - 1];
        let bucket = &self.suffix_table[hash_3gram(a, b, c)];
        let cnt = bucket.len as usize;
        if cnt == 0 {
            return None;
        }

        let mut best_tok = 0u32;
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let mut cand_toks = [0u32; SUFFIX_SLOTS];
        let mut n_cands = 0usize;

        for &pos_u32 in &bucket.pos[..cnt] {
            let p = pos_u32 as usize;
            if p < 3 || p >= hlen {
                continue;
            }
            if self.history[p - 3] != a || self.history[p - 2] != b || self.history[p - 1] != c {
                continue;
            }
            let max_mlen = 10.min(p).min(tlen);
            let mut mlen = 3usize;
            while mlen < max_mlen && self.history[p - mlen - 1] == tail[tlen - mlen - 1] {
                mlen += 1;
            }
            let next_tok = self.history[p];
            cand_toks[n_cands] = next_tok;
            n_cands += 1;
            if mlen > best_len || (mlen == best_len && p > best_pos) {
                best_len = mlen;
                best_pos = p;
                best_tok = next_tok;
            }
        }
        if best_len < 3 {
            return None;
        }
        let mut hits = 0usize;
        for &tok in &cand_toks[..n_cands] {
            if tok == best_tok {
                hits += 1;
            }
        }
        let is_hot = total.saturating_sub(best_pos) <= HOT_ZONE_WINDOW;
        Some((best_tok, best_len, hits, is_hot))
    }

    // Queries Stockfish Zobrist TT (`tt6` -> `tt5` -> `tt4` -> `tt3`) directly over `tail`.
    fn query_tt_tail(&self, tail: &[u32]) -> Option<(u32, u16, i16, usize)> {
        let tlen = tail.len();
        if tlen >= 6 {
            let (idx, tag) = zobrist_order::<6>(&tail[tlen - 6..tlen]);
            let e = self.tt[3 * TT_SIZE + idx];
            if e.tag == tag && e.wins > 0 {
                return Some((e.next_tok, e.wins, e.history, 6));
            }
        }
        if tlen >= 5 {
            let (idx, tag) = zobrist_order::<5>(&tail[tlen - 5..tlen]);
            let e = self.tt[2 * TT_SIZE + idx];
            if e.tag == tag && e.wins > 0 {
                return Some((e.next_tok, e.wins, e.history, 5));
            }
        }
        if tlen >= 4 {
            let (idx, tag) = zobrist_order::<4>(&tail[tlen - 4..tlen]);
            let e = self.tt[TT_SIZE + idx];
            if e.tag == tag && e.wins > 0 {
                return Some((e.next_tok, e.wins, e.history, 4));
            }
        }
        if tlen >= 3 {
            let (idx, tag) = zobrist_order::<3>(&tail[tlen - 3..tlen]);
            let e = self.tt[idx];
            if e.tag == tag && e.wins > 0 {
                return Some((e.next_tok, e.wins, e.history, 3));
            }
        }
        None
    }

    /// Proposes 0..=5 lossless speculative draft tokens on the stack with zero heap allocations.
    pub fn propose_draft_array(&self) -> ([u32; RC2_MAX_DRAFT], usize) {
        let mut drafted = [0u32; RC2_MAX_DRAFT];
        let mut drafted_len = 0usize;
        let hlen = self.history.len();
        if hlen < 3 {
            return (drafted, 0);
        }
        // Materialize at most the last 10 history tokens + up to 5 draft tokens on the stack
        // so both suffix matching and Zobrist TT lookup operate on one contiguous slice.
        let mut tail = [0u32; 16];
        let base = hlen.min(10);
        tail[..base].copy_from_slice(&self.history[hlen - base..hlen]);
        let mut tlen = base;

        let mut e_tok = 1.0f32;
        let mut p_surv = 1.0f32;

        for d in 0..RC2_MAX_DRAFT {
            let window = &tail[..tlen];
            let suf = self.query_suffix_tail(window, hlen + d);
            let tt = self.query_tt_tail(window);

            let (cand_tok, feat) = match (suf, tt) {
                (None, None) => break,
                (Some((st, mlen, hits, is_hot)), Some((tt_tok, wins, hist, order))) => {
                    let agree = st == tt_tok;
                    let (tok, cert, margin) = if agree {
                        let c =
                            (0.55 + 0.04 * (mlen as f32) + 0.05 * (wins.min(4) as f32)).min(0.98);
                        (st, c, (0.50 + 0.08 * (hits.min(4) as f32)).min(0.95))
                    } else if mlen >= order {
                        let c =
                            (0.45 + 0.05 * (mlen as f32) + 0.04 * (hits.min(4) as f32)).min(0.92);
                        (st, c, 0.35)
                    } else {
                        let c =
                            (0.45 + 0.07 * (wins.min(4) as f32) + 0.03 * (order as f32)).min(0.92);
                        (tt_tok, c, 0.35)
                    };
                    (
                        tok,
                        Rc2StepFeatures {
                            mtp_p1: cert,
                            mtp_margin: margin,
                            suffix_match_len: (mlen as f32 / 10.0).min(1.0),
                            suffix_hit_count: (hits as f32 / 4.0).min(1.0),
                            zone_is_hot: if is_hot { 1.0 } else { 0.0 },
                            sf_tt_wins: (wins as f32 / 4.0).min(1.0),
                            sf_tt_history: (hist as f32 / 512.0).clamp(-1.0, 1.0),
                            depth_d: (d as f32) / 4.0,
                            recent_accept_ema: self.recent_accept_ema,
                            is_structural_tok: if agree { 1.0 } else { 0.0 },
                        },
                    )
                }
                (Some((st, mlen, hits, is_hot)), None) => {
                    let cert =
                        (0.42 + 0.055 * (mlen as f32) + 0.05 * (hits.min(4) as f32)).min(0.94);
                    let margin = (0.25 + 0.12 * (hits.min(4) as f32)).min(0.85);
                    (
                        st,
                        Rc2StepFeatures {
                            mtp_p1: cert,
                            mtp_margin: margin,
                            suffix_match_len: (mlen as f32 / 10.0).min(1.0),
                            suffix_hit_count: (hits as f32 / 4.0).min(1.0),
                            zone_is_hot: if is_hot { 1.0 } else { 0.0 },
                            sf_tt_wins: 0.0,
                            sf_tt_history: 0.0,
                            depth_d: (d as f32) / 4.0,
                            recent_accept_ema: self.recent_accept_ema,
                            is_structural_tok: 0.0,
                        },
                    )
                }
                (None, Some((tt_tok, wins, hist, order))) => {
                    let cert =
                        (0.45 + 0.08 * (wins.min(4) as f32) + 0.03 * (order as f32)).min(0.92);
                    let margin = (0.30 + 0.10 * (wins.min(4) as f32)).min(0.85);
                    (
                        tt_tok,
                        Rc2StepFeatures {
                            mtp_p1: cert,
                            mtp_margin: margin,
                            suffix_match_len: 0.0,
                            suffix_hit_count: 0.0,
                            zone_is_hot: 1.0,
                            sf_tt_wins: (wins as f32 / 4.0).min(1.0),
                            sf_tt_history: (hist as f32 / 512.0).clamp(-1.0, 1.0),
                            depth_d: (d as f32) / 4.0,
                            recent_accept_ema: self.recent_accept_ema,
                            is_structural_tok: 0.0,
                        },
                    )
                }
            };

            let q_d = predict_accept_prob(&feat, &self.arbiter);
            if should_append_token(d, q_d, &mut e_tok, &mut p_surv, &self.arbiter) {
                drafted[drafted_len] = cand_tok;
                drafted_len += 1;
                tail[tlen] = cand_tok;
                tlen += 1;
            } else {
                break;
            }
        }
        (drafted, drafted_len)
    }

    /// Writes up to `out_draft.len().min(RC2_MAX_DRAFT)` speculative draft tokens into `out_draft`.
    pub fn propose_draft_into_slice(&self, out_draft: &mut [u32]) -> usize {
        if out_draft.is_empty() {
            return 0;
        }
        let (arr, len) = self.propose_draft_array();
        let copy_len = len.min(out_draft.len());
        out_draft[..copy_len].copy_from_slice(&arr[..copy_len]);
        copy_len
    }

    /// Proposes 0..=5 lossless speculative draft tokens gated by the 832 B L1 micro-arbiter.
    pub fn propose_draft(&self, out_draft: &mut Vec<u32>) {
        out_draft.clear();
        let (arr, len) = self.propose_draft_array();
        out_draft.extend_from_slice(&arr[..len]);
    }

    /// Records the result of a decode step (either direct or speculative).
    /// `committed` holds all accepted tokens in order (`accepted` matching draft tokens + 1 final target token).
    pub fn record_step(&mut self, proposed: &[u32], accepted: usize, committed: &[u32]) {
        if proposed.is_empty() {
            self.stats.direct_rounds += 1;
        } else {
            self.stats.spec_rounds += 1;
            self.stats.total_drafted += proposed.len() as u64;
            self.stats.total_accepted += accepted as u64;

            let ratio = (accepted as f32) / (proposed.len() as f32);
            self.recent_accept_ema = 0.85 * self.recent_accept_ema + 0.15 * ratio;

            // Penalize Stockfish Zobrist TT on the first rejected draft token (stack-allocated context).
            if accepted < proposed.len() {
                let rej_tok = proposed[accepted];
                let hlen = self.history.len();
                let total_before_rej = hlen + accepted;
                let clen = total_before_rej.min(6);
                let mut ctx = [0u32; 6];
                let start = total_before_rej - clen;
                for (i, slot) in ctx.iter_mut().enumerate().take(clen) {
                    let idx = start + i;
                    *slot = if idx < hlen {
                        self.history[idx]
                    } else {
                        proposed[idx - hlen]
                    };
                }
                for order in 3..=clen {
                    let (idx, tag) = zobrist_ngram(&ctx[clen - order..clen]);
                    let e = &mut self.tt[(order - 3) * TT_SIZE + idx];
                    if e.tag == tag && e.next_tok == rej_tok {
                        e.wins = e.wins.saturating_sub(1);
                        e.history = (e.history as i32 - 96).max(-512) as i16;
                    }
                }
            }
        }

        for &tok in committed {
            self.push_token(tok, true);
        }
    }
}
