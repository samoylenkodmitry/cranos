use crate::nvgpu_qwen4::{ChainBuilder, DenseMat, push_mm_dense_qmd, wr32, wr64, wrf32};
use crate::nvgpu_qwen4_b_kernels as qkb;
use crate::nvgpu_qwen4_v2_kernels as qk2;

use super::types::NvGpuDFlash2;

impl NvGpuDFlash2 {
    #[inline]
    pub(super) fn push_dense(
        &self,
        cb: &mut ChainBuilder<'_>,
        mat: DenseMat,
        out: u64,
        rows: u32,
        cols: u32,
        bt: u32,
    ) {
        push_mm_dense_qmd(
            cb,
            self.k.mm,
            mat,
            self.act_qs,
            self.act_ds,
            self.act_dsum,
            out,
            rows,
            cols,
            bt,
        );
    }

    #[inline]
    pub(super) fn push_quant(
        &self,
        cb: &mut ChainBuilder<'_>,
        src: u64,
        need_dsum: bool,
        nblk: u32,
    ) {
        let mut p = [0u8; 36];
        wr64(&mut p, 0, src);
        wr64(&mut p, 8, self.act_qs);
        wr64(&mut p, 16, self.act_ds);
        wr64(&mut p, 24, if need_dsum { self.act_dsum } else { 0 });
        wr32(&mut p, 32, nblk);
        cb.push(
            &qk2::K_Q4_QUANT_Q8_0_ROWS,
            self.k.quant_q8,
            nblk.div_ceil(4),
            128,
            &p,
        );
    }

    #[inline]
    pub(super) fn push_rmsnorm_q(
        &self,
        cb: &mut ChainBuilder<'_>,
        src_w: (u64, u64),
        out_dsum: (u64, u64),
        dim: u32,
        bt: u32,
    ) {
        let mut p = [0u8; 60];
        wr64(&mut p, 0, src_w.0);
        wr64(&mut p, 8, src_w.1);
        wr64(&mut p, 16, out_dsum.0);
        wr64(&mut p, 24, self.act_qs);
        wr64(&mut p, 32, self.act_ds);
        wr64(&mut p, 40, out_dsum.1);
        wr32(&mut p, 48, dim);
        wr32(&mut p, 52, bt);
        wrf32(&mut p, 56, self.eps);
        cb.push(&qkb::K_Q4_RMSNORM_QUANT_B, self.k.rmsnorm_q_b, bt, 256, &p);
    }

    #[inline]
    pub(super) fn push_conv(
        &self,
        cb: &mut ChainBuilder<'_>,
        hid_base: (u64, u64),
        out_ds: (u64, u64),
        bs: u32,
        side: u32,
    ) {
        let dim = self.embed_dim as u32;
        let mut p = [0u8; 52];
        wr64(&mut p, 0, hid_base.0);
        wr64(&mut p, 8, self.dyn_va);
        wr64(&mut p, 16, hid_base.1);
        wr64(&mut p, 24, out_ds.0);
        wr64(&mut p, 32, out_ds.1);
        wr32(&mut p, 40, dim);
        wr32(&mut p, 44, bs);
        wr32(&mut p, 48, side);
        cb.push(
            &qk2::K_Q4_DFLASH2_CONV,
            self.k.conv,
            (dim * bs).div_ceil(128),
            128,
            &p,
        );
    }
}
