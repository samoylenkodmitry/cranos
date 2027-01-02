use crate::nvgpu_qwen4::state::HcGpu;
use crate::nvgpu_qwen4::vram::{ChainBuilder, wr32, wr64, wrf32};
use crate::nvgpu_qwen4_b_kernels as qkb;

use super::ctx::GraphEmitCtx;

impl GraphEmitCtx<'_> {
    // Fused dsum inside norm/silu/pre_mix eliminates 240 extra quantize QMDs in Q4_0 mode!
    pub(in super::super) fn push_hc_mix_tail(
        &self,
        cb: &mut ChainBuilder<'_>,
        hc: &HcGpu,
        out_tap: u64,
        tap_stride: u32,
    ) -> usize {
        let a = &self.eng.a;
        let q4k = self.eng.q4k;
        let di_slot = self.push_mm_dense(
            cb,
            hc.di,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            a.hc_lo,
            self.lo_stride,
            self.hc_dim,
            self.bt,
        );

        let nb_lo = self.bt * (self.lr / 32);
        let mut sp = [0u8; 56];
        wr64(&mut sp, 0, a.hc_lo);
        wr64(&mut sp, 8, 0);
        wr64(&mut sp, 16, a.act_qs);
        wr64(&mut sp, 24, a.act_ds);
        wr64(&mut sp, 32, if hc.up.is_q4 { a.act_dsum } else { 0 });
        wr32(&mut sp, 40, self.lr);
        wr32(&mut sp, 44, self.lo_stride);
        wr32(&mut sp, 48, self.bt);
        wrf32(&mut sp, 52, 0.25);
        cb.push(
            &qkb::K_Q4_HC_LO_SILU_QUANT_B,
            q4k.hc_lo_silu_q_b,
            nb_lo.div_ceil(4),
            128,
            &sp,
        );

        self.push_mm_dense(
            cb,
            hc.up,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            a.hc_gate,
            self.hc_dim,
            self.lr,
            self.bt,
        );

        let nb_dim = self.bt * (self.dim / 32);
        let mut mp = [0u8; 68];
        wr64(&mut mp, 0, a.hc_xn);
        wr64(&mut mp, 8, a.hc_gate);
        wr64(&mut mp, 16, a.cur);
        wr64(&mut mp, 24, a.act_qs);
        wr64(&mut mp, 32, a.act_ds);
        wr64(&mut mp, 40, if self.eng.dense_q4 { a.act_dsum } else { 0 });
        wr64(&mut mp, 48, out_tap);
        wr32(&mut mp, 56, tap_stride);
        wr32(&mut mp, 60, self.dim);
        wr32(&mut mp, 64, self.bt);
        cb.push(
            &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
            q4k.hc_pre_mix_q_b,
            nb_dim.div_ceil(4),
            128,
            &mp,
        );
        di_slot
    }

    pub(in super::super) fn push_hc_mix(
        &self,
        cb: &mut ChainBuilder<'_>,
        hc: &HcGpu,
        out_tap: u64,
        tap_stride: u32,
    ) {
        let a = &self.eng.a;
        let mut p = [0u8; 60];
        wr64(&mut p, 0, a.res_hc);
        wr64(&mut p, 8, hc.norm);
        wr64(&mut p, 16, a.hc_xn);
        wr64(&mut p, 24, a.act_qs);
        wr64(&mut p, 32, a.act_ds);
        wr64(&mut p, 40, if hc.di.is_q4 { a.act_dsum } else { 0 });
        wr32(&mut p, 48, self.dim);
        wr32(&mut p, 52, self.bt);
        wrf32(&mut p, 56, self.eps);
        cb.push(
            &qkb::K_Q4_HC_NORM_QUANT_B,
            self.eng.q4k.hc_norm_q_b,
            self.bt * 4,
            256,
            &p,
        );
        self.push_hc_mix_tail(cb, hc, out_tap, tap_stride);
    }
}
