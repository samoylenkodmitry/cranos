use crate::nvgpu_qwen4::kernels::{DenseMat, push_mm_dense_qmd};
use crate::nvgpu_qwen4::vram::{ChainBuilder, wr32, wr64};
use crate::nvgpu_qwen4_v2_kernels as qk2;

use super::ctx::GraphEmitCtx;

impl GraphEmitCtx<'_> {
    pub(in super::super) fn push_quant(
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
    pub(in super::super) fn push_mm_dense(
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
    pub(in super::super) fn push_mm_bf16_ex(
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
    pub(in super::super) fn push_mm_bf16(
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
}
