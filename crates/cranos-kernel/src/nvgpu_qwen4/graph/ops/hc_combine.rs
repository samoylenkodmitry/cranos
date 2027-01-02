use crate::nvgpu_qwen4::vram::{ChainBuilder, wr32, wr64, wrf32};
use crate::nvgpu_qwen4_b_kernels as qkb;

use super::ctx::GraphEmitCtx;

impl GraphEmitCtx<'_> {
    #[expect(clippy::too_many_arguments)]
    pub(in super::super) fn push_combine_nq(
        &self,
        cb: &mut ChainBuilder<'_>,
        bout: u64,
        miss: u64,
        extra: u64,
        egate: u64,
        w_norm: u64,
        need_dsum: bool,
        out_tok0: u32,
    ) -> usize {
        let a = &self.eng.a;
        let mut pa = [0u8; 120];
        wr64(&mut pa, 0, a.res_hc);
        wr64(&mut pa, 8, bout);
        wr64(&mut pa, 16, miss);
        wr64(&mut pa, 24, a.hc_lo);
        wr32(&mut pa, 32, self.lo_stride);
        wr32(&mut pa, 36, self.lr);
        wrf32(&mut pa, 40, 0.25);
        wr64(&mut pa, 48, extra);
        wr64(&mut pa, 56, egate);
        wr64(&mut pa, 64, w_norm);
        wr64(&mut pa, 72, a.hc_xn);
        wr64(&mut pa, 80, a.act_qs);
        wr64(&mut pa, 88, a.act_ds);
        wr64(&mut pa, 96, if need_dsum { a.act_dsum } else { 0 });
        wr32(&mut pa, 104, self.dim);
        wr32(&mut pa, 108, self.bt);
        wr32(&mut pa, 112, out_tok0);
        wrf32(&mut pa, 116, self.eps);
        cb.push(
            &qkb::K_Q4_HC_COMBINE_NORM_QUANT_B,
            self.eng.q4k.hc_combine_nq_b,
            self.bt * 4,
            256,
            &pa,
        )
    }

    pub(in super::super) fn push_combine(
        &self,
        cb: &mut ChainBuilder<'_>,
        bout: u64,
        extra: u64,
        egate: u64,
    ) -> usize {
        let a = &self.eng.a;
        let mut pa = [0u8; 64];
        wr64(&mut pa, 0, a.res_hc);
        wr64(&mut pa, 8, bout);
        wr64(&mut pa, 16, a.hc_lo);
        wr32(&mut pa, 24, self.lo_stride);
        wr32(&mut pa, 28, self.lr);
        wrf32(&mut pa, 32, 0.25);
        // pad @ 36..40 (8-byte alignment for p_extra)
        wr64(&mut pa, 40, extra);
        wr64(&mut pa, 48, egate);
        wr32(&mut pa, 56, self.dim);
        wr32(&mut pa, 60, self.bt);
        cb.push(
            &qkb::K_Q4_HC_COMBINE_B,
            self.eng.q4k.hc_combine_b,
            (self.bt * self.dim).div_ceil(128),
            128,
            &pa,
        )
    }
}
