use crate::nvgpu_card::GpuSysBuf;
use crate::{nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};

use super::super::kernels::{DenseMat, HC_COUNT, push_mm_dense_qmd};
use super::super::state::{HcGpu, NvGpuQwen4};
use super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::cache::GraphBuildJob;

pub(super) struct GraphEmitCtx<'a> {
    pub(super) eng: &'a NvGpuQwen4,
    pub(super) b_tok: usize,
    pub(super) bt: u32,
    pub(super) cm_u: u32,
    pub(super) dim: u32,
    pub(super) hc_dim: u32,
    pub(super) lr: u32,
    pub(super) lo_stride: u32,
    pub(super) cdim: u32,
    pub(super) zdim: u32,
    pub(super) vocab: u32,
    pub(super) eps: f32,
    pub(super) kpool_u: u32,
    pub(super) top_pools_u: u32,
    pub(super) gv: u64,
    pub(super) gsys: &'a GpuSysBuf,
    pub(super) msys: &'a GpuSysBuf,
    pub(super) ts_va: u64,
    pub(super) qmd_prof: bool,
}

impl<'a> GraphEmitCtx<'a> {
    pub(super) fn new(eng: &'a NvGpuQwen4, job: &GraphBuildJob) -> Self {
        let b_tok = job.b_tok;
        let bt = b_tok as u32;
        let cm_u: u32 = if job.commit { bt } else { 0 };
        let lr = eng.hc_low_rank as u32;
        let slot = job.slot;
        Self {
            eng,
            b_tok,
            bt,
            cm_u,
            dim: eng.embed_dim as u32,
            hc_dim: eng.hc_dim as u32,
            lr,
            lo_stride: lr + HC_COUNT as u32,
            cdim: eng.ssm_conv_dim as u32,
            zdim: eng.ssm_d_inner as u32,
            vocab: eng.vocab_size as u32,
            eps: eng.rms_eps,
            kpool_u: eng.idx_kpool as u32,
            top_pools_u: (eng.idx_top_k / eng.idx_kpool) as u32,
            gv: eng.graphs[slot].vram_va,
            gsys: &eng.graphs[slot].sys,
            msys: &eng.graphs[slot].moe_sys,
            ts_va: if job.qmd_prof { eng.ts_sys.gpu_va() } else { 0 },
            qmd_prof: job.qmd_prof,
        }
    }

    pub(super) fn push_quant(
        &self,
        cb: &mut ChainBuilder<'_>,
        src: u64,
        dsum: u64,
        nblk: u32,
    ) -> usize {
        let a = &self.eng.a;
        let mut p = [0u8; 36];
        wr64(&mut p, 0, src);
        wr64(&mut p, 8, a.act_qs);
        wr64(&mut p, 16, a.act_ds);
        wr64(&mut p, 24, dsum);
        wr32(&mut p, 32, nblk);
        cb.push(
            &qk2::K_Q4_QUANT_Q8_0_ROWS,
            self.eng.q4k.quant_q8_rows,
            nblk.div_ceil(4),
            128,
            &p,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn push_mm_dense(
        &self,
        cb: &mut ChainBuilder<'_>,
        mat: DenseMat,
        xqs: u64,
        xds: u64,
        xdsum: u64,
        out: u64,
        rows: u32,
        cols: u32,
        b: u32,
    ) -> usize {
        push_mm_dense_qmd(
            cb,
            self.eng.q4k.mm,
            mat,
            xqs,
            xds,
            xdsum,
            out,
            rows,
            cols,
            b,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn push_mm_bf16_ex(
        &self,
        cb: &mut ChainBuilder<'_>,
        w: u64,
        x: u64,
        out: u64,
        w_extra: u64,
        out_extra: u64,
        rows: u32,
        cols: u32,
        b: u32,
    ) -> usize {
        let q4k = self.eng.q4k;
        if w_extra != 0 || (cols >= 512 && rows < 512) {
            let mut p = [0u8; 52];
            wr64(&mut p, 0, w);
            wr64(&mut p, 8, x);
            wr64(&mut p, 16, out);
            wr64(&mut p, 24, w_extra);
            wr64(&mut p, 32, out_extra);
            wr32(&mut p, 40, rows);
            wr32(&mut p, 44, cols);
            wr32(&mut p, 48, b);
            let gx = rows.div_ceil(2) + u32::from(w_extra != 0);
            cb.push(&qk2::K_MATMUL_BF16_B_SK4, q4k.mm_bf16_b_sk4, gx, 128, &p)
        } else {
            let mut p = [0u8; 36];
            wr64(&mut p, 0, w);
            wr64(&mut p, 8, x);
            wr64(&mut p, 16, out);
            wr32(&mut p, 24, rows);
            wr32(&mut p, 28, cols);
            wr32(&mut p, 32, b);
            cb.push(
                &qk2::K_MATMUL_BF16_B,
                q4k.mm_bf16_b,
                rows.div_ceil(8),
                128,
                &p,
            )
        }
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn push_mm_bf16(
        &self,
        cb: &mut ChainBuilder<'_>,
        w: u64,
        x: u64,
        out: u64,
        rows: u32,
        cols: u32,
        b: u32,
    ) -> usize {
        self.push_mm_bf16_ex(cb, w, x, out, 0, 0, rows, cols, b)
    }

    // Fused dsum inside norm/silu/pre_mix eliminates 240 extra quantize QMDs in Q4_0 mode!
    pub(super) fn push_hc_mix_tail(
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

    pub(super) fn push_hc_mix(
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

    #[expect(clippy::too_many_arguments)]
    pub(super) fn push_combine_nq(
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

    pub(super) fn push_combine(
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
