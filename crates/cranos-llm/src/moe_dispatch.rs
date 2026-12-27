//! Zero-allocation per-layer MoE routing, deduplication, budget pruning, and GPU descriptor packing.
//!
//! Pure, host-testable counterpart of the per-layer dispatch path executed 40 times per token
//! inside the bare-metal Qwen4-35B-A3B hybrid GPU+CPU engine. Eliminates per-layer stack zeroing
//! (~13 KiB/layer) and compresses sysmem descriptor writes to only the active hit ranges.

use alloc::string::String;

use crate::gguf::push_u64_dec;

/// Maximum token batch size supported by the batched GPU MoE pipeline.
pub const MOE_MAX_BATCH: usize = 8;
/// Number of experts routed per token by Qwen4-35B-A3B.
pub const MOE_TOP_K: usize = 8;
/// Maximum number of experts per layer supported by the fast lookup table.
pub const MOE_MAX_EXPERTS: usize = 256;
/// Maximum unique routed experts across one batch (`MOE_MAX_BATCH * MOE_TOP_K`).
pub const MOE_MAX_UNIQ: usize = 64;
/// Byte size of the coherent GPU `exp_desc` sysmem descriptor table.
pub const EXP_DESC_BYTES: usize = 4096;

const OFF_U_VA: usize = 512;
const OFF_D_VA: usize = 1024;
const OFF_MASK: usize = 1536;
const OFF_TOKW: usize = 2048;

/// Compact GPU upload & flush plan produced by [`MoeDispatchScratch::plan_layer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeDispatchPlan {
    /// Number of unique kept experts that hit the VRAM cache.
    pub hit_cnt: usize,
    /// Number of unique kept experts that missed VRAM and must run on CPU.
    pub miss_cnt: usize,
    /// Compact `(byte_offset, byte_len)` slices inside `exp_desc` that must be copied to sysmem.
    pub write_ranges: [(usize, usize); 5],
    /// Number of valid entries in `write_ranges`.
    pub write_range_cnt: usize,
    /// Start offset in `exp_desc` covering all written bytes for a single sysmem flush.
    pub flush_off: usize,
    /// Byte length from `flush_off` to flush so one fence/flush covers all written ranges.
    pub flush_len: usize,
}

impl MoeDispatchPlan {
    /// Writes a compact JSON representation of this dispatch plan into `out` with zero heap allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"hit_cnt\":");
        push_u64_dec(out, self.hit_cnt as u64);
        out.push_str(",\"miss_cnt\":");
        push_u64_dec(out, self.miss_cnt as u64);
        out.push_str(",\"write_range_cnt\":");
        push_u64_dec(out, self.write_range_cnt as u64);
        out.push_str(",\"flush_off\":");
        push_u64_dec(out, self.flush_off as u64);
        out.push_str(",\"flush_len\":");
        push_u64_dec(out, self.flush_len as u64);
        out.push('}');
    }
}

/// Reusable per-engine scratch holding MoE routing state across layers with zero heap allocations
/// and zero per-layer full-table zeroing.
pub struct MoeDispatchScratch {
    eid_to_u: [i8; MOE_MAX_EXPERTS],
    u_eid: [usize; MOE_MAX_UNIQ],
    u_mask: [u32; MOE_MAX_UNIQ],
    u_w: [[f32; MOE_MAX_BATCH]; MOE_MAX_UNIQ],
    u_wsum: [f32; MOE_MAX_UNIQ],
    u_hit: [Option<(u64, u64, u64)>; MOE_MAX_UNIQ],
    keep: [bool; MOE_MAX_UNIQ],
    uva_tmp: [u64; MOE_MAX_UNIQ],
    msk_tmp: [u32; MOE_MAX_UNIQ],
    miss_eids: [usize; MOE_MAX_UNIQ],
    miss_masks: [u32; MOE_MAX_UNIQ],
    miss_w: [[f32; MOE_MAX_BATCH]; MOE_MAX_UNIQ],
    miss_w1: [f32; MOE_TOP_K],
    exp_desc: [u8; EXP_DESC_BYTES],
}

impl Default for MoeDispatchScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn wr32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
fn wr_tokw_row(buf: &mut [u8], off: usize, weights: &[f32; MOE_MAX_BATCH]) {
    let dst = &mut buf[off..off + MOE_MAX_BATCH * 4];
    for (slot, &w) in dst.as_chunks_mut::<4>().0.iter_mut().zip(weights) {
        *slot = w.to_bits().to_le_bytes();
    }
}

impl MoeDispatchScratch {
    /// Creates a pre-initialized zero-allocation MoE dispatch scratch table.
    pub const fn new() -> Self {
        Self {
            eid_to_u: [-1; MOE_MAX_EXPERTS],
            u_eid: [0; MOE_MAX_UNIQ],
            u_mask: [0; MOE_MAX_UNIQ],
            u_w: [[0.0; MOE_MAX_BATCH]; MOE_MAX_UNIQ],
            u_wsum: [0.0; MOE_MAX_UNIQ],
            u_hit: [None; MOE_MAX_UNIQ],
            keep: [true; MOE_MAX_UNIQ],
            uva_tmp: [0; MOE_MAX_UNIQ],
            msk_tmp: [0; MOE_MAX_UNIQ],
            miss_eids: [0; MOE_MAX_UNIQ],
            miss_masks: [0; MOE_MAX_UNIQ],
            miss_w: [[0.0; MOE_MAX_BATCH]; MOE_MAX_UNIQ],
            miss_w1: [0.0; MOE_TOP_K],
            exp_desc: [0; EXP_DESC_BYTES],
        }
    }

    /// Returns the full 4 KiB staged GPU descriptor buffer (active ranges described by [`MoeDispatchPlan`]).
    #[inline]
    pub fn exp_desc(&self) -> &[u8; EXP_DESC_BYTES] {
        &self.exp_desc
    }

    /// Returns the active CPU-miss expert IDs produced by the most recent [`Self::plan_layer`] call.
    #[inline]
    pub fn miss_eids(&self, miss_cnt: usize) -> &[usize] {
        &self.miss_eids[..miss_cnt.min(MOE_MAX_UNIQ)]
    }

    /// Returns the per-miss active token bitmasks for grouped (`b_tok > 1`) CPU evaluation.
    #[inline]
    pub fn miss_masks(&self, miss_cnt: usize) -> &[u32] {
        &self.miss_masks[..miss_cnt.min(MOE_MAX_UNIQ)]
    }

    /// Returns the per-miss `[MOE_MAX_BATCH]` token weights for grouped (`b_tok > 1`) CPU evaluation.
    #[inline]
    pub fn miss_weights(&self, miss_cnt: usize) -> &[[f32; MOE_MAX_BATCH]] {
        &self.miss_w[..miss_cnt.min(MOE_MAX_UNIQ)]
    }

    /// Returns the compact single-token (`b_tok == 1`) CPU-miss weights.
    #[inline]
    pub fn miss_weights_b1(&self, miss_cnt: usize) -> &[f32] {
        &self.miss_w1[..miss_cnt.min(MOE_TOP_K)]
    }

    /// Deduplicates routed `(top_idx, top_w)` entries, queries VRAM hits via `lookup_hit(eid, hit_weight)`,
    /// applies optional `spec_budget` pruning (pinning all token `t = 0` experts), partitions CPU misses,
    /// and encodes compact GPU `exp_desc` ranges with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_layer<F>(
        &mut self,
        b_tok: usize,
        top_idx: &[u32],
        top_w: &[f32],
        spec_budget: usize,
        has_gpu_cache: bool,
        merged_gu: bool,
        mut lookup_hit: F,
    ) -> MoeDispatchPlan
    where
        F: FnMut(usize, u16) -> Option<(u64, u64, u64)>,
    {
        let b_clamped = b_tok.min(MOE_MAX_BATCH);
        if b_clamped == 0
            || top_idx.len() < b_clamped * MOE_TOP_K
            || top_w.len() < b_clamped * MOE_TOP_K
        {
            return MoeDispatchPlan {
                hit_cnt: 0,
                miss_cnt: 0,
                write_ranges: [(0, 0); 5],
                write_range_cnt: 0,
                flush_off: 0,
                flush_len: 0,
            };
        }

        if b_clamped == 1 {
            return self.plan_layer_b1(
                &top_idx[..MOE_TOP_K],
                &top_w[..MOE_TOP_K],
                has_gpu_cache,
                merged_gu,
                lookup_hit,
            );
        }

        // General B = 2..=8 deduplication touching only the `n_uniq` allocated slots.
        let mut n_uniq = 0usize;
        if spec_budget == 0 {
            // Fast lossless path: skip `u_wsum`, `keep`, and `u_hit` staging, fusing lookup + emit.
            for (t, (row_idx, row_w)) in top_idx[..b_clamped * MOE_TOP_K]
                .as_chunks::<MOE_TOP_K>()
                .0
                .iter()
                .zip(top_w[..b_clamped * MOE_TOP_K].as_chunks::<MOE_TOP_K>().0)
                .enumerate()
            {
                let bit = 1u32 << t;
                for (&raw_eid, &w) in row_idx.iter().zip(row_w) {
                    let eid = (raw_eid as usize).min(MOE_MAX_EXPERTS - 1);
                    let slot = self.eid_to_u[eid];
                    let u = if slot >= 0 {
                        slot as usize
                    } else {
                        let nu = n_uniq;
                        self.eid_to_u[eid] = nu as i8;
                        self.u_eid[nu] = eid;
                        self.u_mask[nu] = 0;
                        self.u_w[nu] = [0.0; MOE_MAX_BATCH];
                        n_uniq += 1;
                        nu
                    };
                    self.u_mask[u] |= bit;
                    self.u_w[u][t] = w;
                }
            }
            for &eid in &self.u_eid[..n_uniq] {
                self.eid_to_u[eid] = -1;
            }
            let mut hit_cnt = 0usize;
            let mut miss_cnt = 0usize;
            for u in 0..n_uniq {
                let eid = self.u_eid[u];
                let mask = self.u_mask[u];
                if let Some((gva, uva, dva)) = lookup_hit(eid, mask.count_ones() as u16) {
                    wr64(&mut self.exp_desc, hit_cnt * 8, gva);
                    if merged_gu {
                        self.uva_tmp[hit_cnt] = uva;
                        self.msk_tmp[hit_cnt] = mask;
                    } else {
                        wr64(&mut self.exp_desc, OFF_U_VA + hit_cnt * 8, uva);
                    }
                    wr64(&mut self.exp_desc, OFF_D_VA + hit_cnt * 8, dva);
                    wr32(&mut self.exp_desc, OFF_MASK + hit_cnt * 4, mask);
                    wr_tokw_row(
                        &mut self.exp_desc,
                        OFF_TOKW + hit_cnt * MOE_MAX_BATCH * 4,
                        &self.u_w[u],
                    );
                    hit_cnt += 1;
                } else {
                    self.miss_eids[miss_cnt] = eid;
                    self.miss_masks[miss_cnt] = mask;
                    self.miss_w[miss_cnt] = self.u_w[u];
                    miss_cnt += 1;
                }
            }
            return self.finalize_exp_desc(hit_cnt, miss_cnt, has_gpu_cache, merged_gu);
        }

        for (t, (row_idx, row_w)) in top_idx[..b_clamped * MOE_TOP_K]
            .as_chunks::<MOE_TOP_K>()
            .0
            .iter()
            .zip(top_w[..b_clamped * MOE_TOP_K].as_chunks::<MOE_TOP_K>().0)
            .enumerate()
        {
            let bit = 1u32 << t;
            for (&raw_eid, &w) in row_idx.iter().zip(row_w) {
                let eid = (raw_eid as usize).min(MOE_MAX_EXPERTS - 1);
                let slot = self.eid_to_u[eid];
                let u = if slot >= 0 {
                    slot as usize
                } else {
                    let nu = n_uniq;
                    self.eid_to_u[eid] = nu as i8;
                    self.u_eid[nu] = eid;
                    self.u_mask[nu] = 0;
                    self.u_w[nu] = [0.0; MOE_MAX_BATCH];
                    self.u_wsum[nu] = 0.0;
                    self.keep[nu] = true;
                    n_uniq += 1;
                    nu
                };
                self.u_mask[u] |= bit;
                self.u_w[u][t] = w;
                self.u_wsum[u] += w;
            }
        }

        // Reset only the `n_uniq` touched lookup entries immediately.
        for &eid in &self.u_eid[..n_uniq] {
            self.eid_to_u[eid] = -1;
        }

        for u in 0..n_uniq {
            self.u_hit[u] = lookup_hit(self.u_eid[u], self.u_mask[u].count_ones() as u16);
        }

        // Optional MoE-Spec approximate verification budget (OFF by default: spec_budget == 0).
        // Always pins every expert of token t=0 so rejected anchor tokens remain 100% exact.
        if n_uniq > spec_budget {
            let mut pinned = 0usize;
            let mut cand = [0usize; MOE_MAX_UNIQ];
            let mut nc = 0usize;
            for u in 0..n_uniq {
                if (self.u_mask[u] & 1) != 0 {
                    pinned += 1;
                } else {
                    cand[nc] = u;
                    nc += 1;
                    self.keep[u] = false;
                }
            }
            let extra = spec_budget.saturating_sub(pinned);
            for a_i in 0..extra.min(nc) {
                let mut best = a_i;
                for b_i in (a_i + 1)..nc {
                    let ub = cand[b_i];
                    let ubest = cand[best];
                    let better = self.u_wsum[ub] > self.u_wsum[ubest]
                        || (self.u_wsum[ub] == self.u_wsum[ubest]
                            && self.u_hit[ub].is_some()
                            && self.u_hit[ubest].is_none());
                    if better {
                        best = b_i;
                    }
                }
                cand.swap(a_i, best);
                self.keep[cand[a_i]] = true;
            }
            // Single-pass token sum + bitmask rescale preserving exact ascending-`u` addition order.
            let mut sw = [0.0f32; MOE_MAX_BATCH];
            let valid_mask = ((1u32 << b_clamped) - 1) & !1u32;
            for u in 0..n_uniq {
                if self.keep[u] {
                    let mut m = self.u_mask[u] & valid_mask;
                    while m != 0 {
                        let t = m.trailing_zeros() as usize;
                        sw[t] += self.u_w[u][t];
                        m &= m - 1;
                    }
                }
            }
            let mut inv = [0.0f32; MOE_MAX_BATCH];
            let mut rescale_mask = 0u32;
            for t in 1..b_clamped {
                if sw[t] > 0.0 && (sw[t] - 1.0).abs() > 1e-5 {
                    inv[t] = 1.0 / sw[t];
                    rescale_mask |= 1u32 << t;
                }
            }
            if rescale_mask != 0 {
                for u in 0..n_uniq {
                    if self.keep[u] {
                        let mut m = self.u_mask[u] & rescale_mask;
                        while m != 0 {
                            let t = m.trailing_zeros() as usize;
                            self.u_w[u][t] *= inv[t];
                            m &= m - 1;
                        }
                    }
                }
            }
        }

        let mut hit_cnt = 0usize;
        let mut miss_cnt = 0usize;
        for u in 0..n_uniq {
            if !self.keep[u] {
                continue;
            }
            if let Some((gva, uva, dva)) = self.u_hit[u] {
                let mask = self.u_mask[u];
                wr64(&mut self.exp_desc, hit_cnt * 8, gva);
                if merged_gu {
                    self.uva_tmp[hit_cnt] = uva;
                    self.msk_tmp[hit_cnt] = mask;
                } else {
                    wr64(&mut self.exp_desc, OFF_U_VA + hit_cnt * 8, uva);
                }
                wr64(&mut self.exp_desc, OFF_D_VA + hit_cnt * 8, dva);
                wr32(&mut self.exp_desc, OFF_MASK + hit_cnt * 4, mask);
                wr_tokw_row(
                    &mut self.exp_desc,
                    OFF_TOKW + hit_cnt * MOE_MAX_BATCH * 4,
                    &self.u_w[u],
                );
                hit_cnt += 1;
            } else {
                self.miss_eids[miss_cnt] = self.u_eid[u];
                self.miss_masks[miss_cnt] = self.u_mask[u];
                self.miss_w[miss_cnt] = self.u_w[u];
                miss_cnt += 1;
            }
        }

        self.finalize_exp_desc(hit_cnt, miss_cnt, has_gpu_cache, merged_gu)
    }

    #[inline]
    fn plan_layer_b1<F>(
        &mut self,
        top_idx: &[u32],
        top_w: &[f32],
        has_gpu_cache: bool,
        merged_gu: bool,
        mut lookup_hit: F,
    ) -> MoeDispatchPlan
    where
        F: FnMut(usize, u16) -> Option<(u64, u64, u64)>,
    {
        // Fast single-token decode path: touches <= 8 entries, skips 64x8 weight matrix & spec_budget.
        let mut n_uniq = 0usize;
        let mut w1 = [0.0f32; MOE_TOP_K];
        for (&raw_eid, &w) in top_idx[..MOE_TOP_K].iter().zip(&top_w[..MOE_TOP_K]) {
            let eid = (raw_eid as usize).min(MOE_MAX_EXPERTS - 1);
            let slot = self.eid_to_u[eid];
            let u = if slot >= 0 {
                slot as usize
            } else {
                let nu = n_uniq;
                self.eid_to_u[eid] = nu as i8;
                self.u_eid[nu] = eid;
                n_uniq += 1;
                nu
            };
            w1[u] = w;
        }
        for &eid in &self.u_eid[..n_uniq] {
            self.eid_to_u[eid] = -1;
        }

        let mut hit_cnt = 0usize;
        let mut miss_cnt = 0usize;
        for (&eid, &w) in self.u_eid[..n_uniq].iter().zip(&w1[..n_uniq]) {
            if let Some((gva, uva, dva)) = lookup_hit(eid, 1) {
                wr64(&mut self.exp_desc, hit_cnt * 8, gva);
                if merged_gu {
                    self.uva_tmp[hit_cnt] = uva;
                    self.msk_tmp[hit_cnt] = 1;
                } else {
                    wr64(&mut self.exp_desc, OFF_U_VA + hit_cnt * 8, uva);
                }
                wr64(&mut self.exp_desc, OFF_D_VA + hit_cnt * 8, dva);
                wr32(&mut self.exp_desc, OFF_MASK + hit_cnt * 4, 1);
                let tokw_off = OFF_TOKW + hit_cnt * MOE_MAX_BATCH * 4;
                let mut row_bytes = [0u8; MOE_MAX_BATCH * 4];
                row_bytes[..4].copy_from_slice(&w.to_bits().to_le_bytes());
                self.exp_desc[tokw_off..tokw_off + MOE_MAX_BATCH * 4].copy_from_slice(&row_bytes);
                hit_cnt += 1;
            } else {
                self.miss_eids[miss_cnt] = eid;
                self.miss_w1[miss_cnt] = w;
                miss_cnt += 1;
            }
        }

        self.finalize_exp_desc(hit_cnt, miss_cnt, has_gpu_cache, merged_gu)
    }

    #[inline]
    fn finalize_exp_desc(
        &mut self,
        hit_cnt: usize,
        miss_cnt: usize,
        has_gpu_cache: bool,
        merged_gu: bool,
    ) -> MoeDispatchPlan {
        if !has_gpu_cache {
            return MoeDispatchPlan {
                hit_cnt,
                miss_cnt,
                write_ranges: [(0, 0); 5],
                write_range_cnt: 0,
                flush_off: 0,
                flush_len: 0,
            };
        }
        if hit_cnt == 0 {
            wr32(&mut self.exp_desc, OFF_MASK, 0);
            let len = if merged_gu {
                wr32(&mut self.exp_desc, OFF_MASK + 4, 0);
                8
            } else {
                4
            };
            let mut ranges = [(0, 0); 5];
            ranges[0] = (OFF_MASK, len);
            return MoeDispatchPlan {
                hit_cnt: 0,
                miss_cnt,
                write_ranges: ranges,
                write_range_cnt: 1,
                flush_off: OFF_MASK,
                flush_len: len,
            };
        }
        let tokw_len = hit_cnt * MOE_MAX_BATCH * 4;
        if merged_gu {
            for k in 0..hit_cnt {
                wr64(&mut self.exp_desc, (hit_cnt + k) * 8, self.uva_tmp[k]);
                wr32(
                    &mut self.exp_desc,
                    OFF_MASK + (hit_cnt + k) * 4,
                    self.msk_tmp[k],
                );
            }
            MoeDispatchPlan {
                hit_cnt,
                miss_cnt,
                write_ranges: [
                    (0, hit_cnt * 16),
                    (OFF_D_VA, hit_cnt * 8),
                    (OFF_MASK, hit_cnt * 8),
                    (OFF_TOKW, tokw_len),
                    (0, 0),
                ],
                write_range_cnt: 4,
                flush_off: 0,
                flush_len: OFF_TOKW + tokw_len,
            }
        } else {
            MoeDispatchPlan {
                hit_cnt,
                miss_cnt,
                write_ranges: [
                    (0, hit_cnt * 8),
                    (OFF_U_VA, hit_cnt * 8),
                    (OFF_D_VA, hit_cnt * 8),
                    (OFF_MASK, hit_cnt * 4),
                    (OFF_TOKW, tokw_len),
                ],
                write_range_cnt: 5,
                flush_off: 0,
                flush_len: OFF_TOKW + tokw_len,
            }
        }
    }
}
