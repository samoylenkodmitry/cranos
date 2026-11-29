//! RouteCrack 2.0 draftless speculative decoding engine (`#![no_std]`).
//!
//! Ported from `synchopate/llama-modchip` (`speculative/cpp/rc_arbiter_l1.h`):
//! - 832 B cache-line-aligned `10 -> 16 -> 1` ClippedReLU L1 micro-arbiter
//! - O(1) Two-Zone 3-gram suffix index (Hot Zone <= 16K + Cold Zone)
//! - Stockfish-PVS Zobrist transposition tables (`tt6`/`tt5`/`tt4`/`tt3`) with history gravity
//! - Marginal expected `tokens/ms` horizon selector (up to 5 draft tokens per verification pass)

use alloc::vec;
use alloc::vec::Vec;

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
        [2.693240, 0.350000, 0.850000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -0.250000, 0.000000, 0.000000, 0.500000, -0.950000, -2.400000],
        [0.250000, 1.350000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.900000, -2.200000, 2.105263, 1.550000, 0.950000, 1.850000, -0.850000, 0.000000, -0.300000, 0.000000, 1.450000, 0.500000, -1.600000, -2.800000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.300000, 0.350000, 1.350000, 0.300000, -0.900000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.650000, 0.000000, -0.800000, 0.000000, 0.200000, 0.000000, 0.550000, 0.350000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.850000, -1.500000, 0.000000, 0.000000, 0.000000, 0.000000, -0.800000, 1.400000, 0.000000, 0.650000, 0.000000, 0.400000, -1.200000, -2.200000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.950000, -2.200000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.000000, 1.600000, -0.200000, -0.250000, 0.000000, 0.000000, 1.300000, 0.000000, 0.000000, 0.000000, 0.750000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.350000, -1.450000, 0.000000],
        [0.000000, 0.000000, 0.650000, 0.000000, 0.000000, 0.000000, 0.250000, 0.000000, 0.000000, 0.000000, 0.000000, 0.950000, 0.350000, 0.000000, 0.000000, -0.900000],
    ],
    b1: [-1.693240, -0.180000, -0.950000, -0.420000, -1.105263, -1.020000, -0.820000, -0.880000, -0.220000, -0.620000, -0.080000, -0.850000, -0.880000, -1.100000, 1.050000, 0.920000],
    w2: [2.191400, 1.187900, 1.525700, -2.312700, 3.102300, 2.042000, 1.510700, 1.522000, -1.056300, 2.150000, -4.665400, 0.962100, 1.956500, 0.615700, -2.661800, -3.851400],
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
        [2.898551, 0.350000, 0.850000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, -0.250000, 0.000000, 0.000000, 0.500000, -0.950000, -2.400000],
        [0.250000, 1.350000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.900000, -2.200000, 2.399232, 1.550000, 0.950000, 1.850000, -0.850000, 0.000000, -0.300000, 0.000000, 1.450000, 0.500000, -1.600000, -2.800000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.300000, 0.350000, 1.350000, 0.300000, -0.900000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.650000, 0.000000, -0.800000, 0.000000, 0.200000, 0.000000, 0.550000, 0.350000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.850000, -1.500000, 0.000000, 0.000000, 0.000000, 0.000000, -0.800000, 1.400000, 0.000000, 0.650000, 0.000000, 0.400000, -1.200000, -2.200000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.950000, -2.200000, 0.450000, 0.000000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.000000, 1.600000, -0.200000, -0.250000, 0.000000, 0.000000, 1.300000, 0.000000, 0.000000, 0.000000, 0.750000, 0.000000, 0.000000, 0.000000],
        [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 1.350000, -1.450000, 0.000000],
        [0.000000, 0.000000, 0.650000, 0.000000, 0.000000, 0.000000, 0.250000, 0.000000, 0.000000, 0.000000, 0.000000, 0.950000, 0.350000, 0.000000, 0.000000, -0.900000],
    ],
    b1: [-1.898551, -0.180000, -0.950000, -0.420000, -1.399232, -1.020000, -0.820000, -0.880000, -0.220000, -0.620000, -0.080000, -0.850000, -0.880000, -1.100000, 1.050000, 0.920000],
    w2: [1.625200, 1.460000, 1.951400, -1.981800, 2.974600, 1.273200, 1.579900, 1.490200, -1.651900, 2.250000, -4.753300, 1.610000, 1.915700, 0.635500, -2.750300, -4.283000],
    b2: -1.180000,
    cost_conservatism: 1.08440,
    mtp_pass_cost: 0.00000,
    rollback_cost: 0.03200,
    fastpath_q0_min: 0.00000,
    stem_probe_q0_min: 1.00000,
    target_batch_cost: [1.000000, 1.395000, 1.785000, 2.170000, 2.550000, 2.925000],
};

#[inline]
fn sanitize_feature(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn fast_sigmoid(z: f32) -> f32 {
    if !(z > -12.0) {
        return 0.000006;
    }
    if z >= 12.0 {
        return 0.999994;
    }
    let x = -z * 1.4426950408889634f32;
    let xi = if x >= 0.0 {
        x as i32
    } else {
        let t = x as i32;
        if (t as f32) > x { t - 1 } else { t }
    };
    let f = x - (xi as f32);
    let p = 1.0
        + f * (0.69315309
            + f * (0.24015362
                + f * (0.05582825 + f * (0.00898898 + f * 0.00187682))));
    let bits = ((xi + 127) as u32) << 23;
    let scale = f32::from_bits(bits);
    1.0 / (1.0 + p * scale)
}

/// Evaluates the 832 B `10 -> 16 -> 1` ClippedReLU L1 micro-arbiter.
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

    let mut h = w.b1;
    for j in 0..10 {
        let xj = x[j];
        if xj != 0.0 {
            let col = &w.w1_col[j];
            for i in 0..16 {
                h[i] += xj * col[i];
            }
        }
    }
    let mut prod = [0.0f32; 16];
    for i in 0..16 {
        let hi = if !(h[i] > 0.0) {
            0.0
        } else if h[i] >= 1.0 {
            1.0
        } else {
            h[i]
        };
        prod[i] = hi * w.w2[i];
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
fn expected_cycle_cost(k: usize, n_mtp_passes: usize, p_all_accepted: f32, w: &Rc2L1ArbiterWeights) -> f32 {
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
fn zobrist_ngram(tokens: &[u32]) -> (usize, u32) {
    let mut h = 0x9e3779b97f4a7c15u64;
    for (i, &tok) in tokens.iter().enumerate() {
        let k = mix64(((tok as u64) << 16) ^ (i as u64).wrapping_mul(0x517cc1b727220a95));
        h = h.rotate_left(13) ^ k;
    }
    let idx = (h as usize) & (TT_SIZE - 1);
    let tag = ((h >> 32) as u32) | 1; // non-zero tag marks occupied
    (idx, tag)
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
        if self.total_drafted == 0 {
            0
        } else {
            ((self.total_accepted * 100) / self.total_drafted) as u32
        }
    }
}

/// Complete draftless RouteCrack 2.0 speculative token proposer + telemetry.
pub struct RouteCrackEngine {
    arbiter: Rc2L1ArbiterWeights,
    history: Vec<u32>,
    suffix_table: Vec<SuffixBucket>,
    tt: [Vec<TtEntry>; 4], // orders 3, 4, 5, 6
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
            tt: [
                vec![TtEntry::default(); TT_SIZE],
                vec![TtEntry::default(); TT_SIZE],
                vec![TtEntry::default(); TT_SIZE],
                vec![TtEntry::default(); TT_SIZE],
            ],
            recent_accept_ema: 0.72,
            stats: RouteCrackStats::default(),
        }
    }

    pub fn clear(&mut self) {
        self.history.clear();
        for b in &mut self.suffix_table {
            *b = SuffixBucket::default();
        }
        for tbl in &mut self.tt {
            for e in tbl.iter_mut() {
                *e = TtEntry::default();
            }
        }
        self.recent_accept_ema = 0.72;
        self.stats = RouteCrackStats::default();
    }

    /// Indexes a slice of committed tokens (prompt or verified output).
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push_token(tok, false);
        }
    }

    fn push_token(&mut self, tok: u32, reinforce_tt: bool) {
        let n = self.history.len();
        if n >= 3 {
            let bucket = hash_3gram(self.history[n - 3], self.history[n - 2], self.history[n - 1]);
            let slot = &mut self.suffix_table[bucket];
            let c = (slot.cursor as usize) % SUFFIX_SLOTS;
            slot.pos[c] = n as u32;
            slot.cursor = ((c + 1) % SUFFIX_SLOTS) as u8;
            if (slot.len as usize) < SUFFIX_SLOTS {
                slot.len += 1;
            }
        }
        if reinforce_tt {
            for order in 3..=6usize {
                if n >= order {
                    let (idx, tag) = zobrist_ngram(&self.history[n - order..n]);
                    let e = &mut self.tt[order - 3][idx];
                    if e.tag == tag && e.next_tok == tok {
                        e.wins = e.wins.saturating_add(1).min(16);
                        e.history = (e.history as i32 + 64).min(512) as i16;
                    } else {
                        e.tag = tag;
                        e.next_tok = tok;
                        e.wins = 1;
                        e.history = 48;
                    }
                }
            }
        }
        self.history.push(tok);
    }

    /// Queries the Two-Zone 3-gram suffix index for a virtual sequence `[history..., draft...]`.
    fn query_suffix(&self, draft: &[u32]) -> Option<(u32, usize, usize, bool)> {
        let total = self.history.len() + draft.len();
        if total < 3 {
            return None;
        }
        let get_tok = |idx: usize| -> u32 {
            if idx < self.history.len() {
                self.history[idx]
            } else {
                draft[idx - self.history.len()]
            }
        };
        let a = get_tok(total - 3);
        let b = get_tok(total - 2);
        let c = get_tok(total - 1);
        let bucket = &self.suffix_table[hash_3gram(a, b, c)];
        let cnt = bucket.len as usize;
        if cnt == 0 {
            return None;
        }

        let mut best_tok = 0u32;
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        let mut cands = [(0u32, 0usize); SUFFIX_SLOTS];
        let mut n_cands = 0usize;

        for s in 0..cnt {
            let p = bucket.pos[s] as usize;
            if p < 3 || p >= self.history.len() {
                continue;
            }
            if self.history[p - 3] != a || self.history[p - 2] != b || self.history[p - 1] != c {
                continue;
            }
            let mut mlen = 3usize;
            while mlen < 10 && p >= mlen + 1 && total >= mlen + 1 {
                if self.history[p - mlen - 1] == get_tok(total - mlen - 1) {
                    mlen += 1;
                } else {
                    break;
                }
            }
            let next_tok = self.history[p];
            cands[n_cands] = (next_tok, mlen);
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
        for &(tok, _) in &cands[..n_cands] {
            if tok == best_tok {
                hits += 1;
            }
        }
        let is_hot = total.saturating_sub(best_pos) <= HOT_ZONE_WINDOW;
        Some((best_tok, best_len, hits, is_hot))
    }

    /// Queries Stockfish Zobrist TT (`tt6` -> `tt5` -> `tt4` -> `tt3`).
    fn query_tt(&self, draft: &[u32]) -> Option<(u32, u16, i16, usize)> {
        let total = self.history.len() + draft.len();
        let mut window = [0u32; 6];
        for order in (3..=6usize).rev() {
            if total < order {
                continue;
            }
            for i in 0..order {
                let idx = total - order + i;
                window[i] = if idx < self.history.len() {
                    self.history[idx]
                } else {
                    draft[idx - self.history.len()]
                };
            }
            let (idx, tag) = zobrist_ngram(&window[..order]);
            let e = self.tt[order - 3][idx];
            if e.tag == tag && e.wins > 0 {
                return Some((e.next_tok, e.wins, e.history, order));
            }
        }
        None
    }

    /// Proposes 0..=5 lossless speculative draft tokens gated by the 832 B L1 micro-arbiter.
    pub fn propose_draft(&self, out_draft: &mut Vec<u32>) {
        out_draft.clear();
        if self.history.len() < 3 {
            return;
        }
        let mut e_tok = 1.0f32;
        let mut p_surv = 1.0f32;

        for d in 0..RC2_MAX_DRAFT {
            let suf = self.query_suffix(out_draft);
            let tt = self.query_tt(out_draft);

            let (cand_tok, feat) = match (suf, tt) {
                (None, None) => break,
                (Some((st, mlen, hits, is_hot)), Some((tt_tok, wins, hist, order))) => {
                    let agree = st == tt_tok;
                    let (tok, cert, margin) = if agree {
                        let c = (0.55 + 0.04 * (mlen as f32) + 0.05 * (wins.min(4) as f32)).min(0.98);
                        (st, c, (0.50 + 0.08 * (hits.min(4) as f32)).min(0.95))
                    } else if mlen >= order {
                        let c = (0.45 + 0.05 * (mlen as f32) + 0.04 * (hits.min(4) as f32)).min(0.92);
                        (st, c, 0.35)
                    } else {
                        let c = (0.45 + 0.07 * (wins.min(4) as f32) + 0.03 * (order as f32)).min(0.92);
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
                    let cert = (0.42 + 0.055 * (mlen as f32) + 0.05 * (hits.min(4) as f32)).min(0.94);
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
                    let cert = (0.45 + 0.08 * (wins.min(4) as f32) + 0.03 * (order as f32)).min(0.92);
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
                out_draft.push(cand_tok);
            } else {
                break;
            }
        }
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

            // Penalize Stockfish Zobrist TT on the first rejected draft token.
            if accepted < proposed.len() {
                let rej_tok = proposed[accepted];
                let mut ctx = Vec::with_capacity(6);
                let total_before_rej = self.history.len() + accepted;
                for order in 3..=6usize {
                    if total_before_rej < order {
                        continue;
                    }
                    ctx.clear();
                    for i in 0..order {
                        let idx = total_before_rej - order + i;
                        ctx.push(if idx < self.history.len() {
                            self.history[idx]
                        } else {
                            proposed[idx - self.history.len()]
                        });
                    }
                    let (idx, tag) = zobrist_ngram(&ctx);
                    let e = &mut self.tt[order - 3][idx];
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
