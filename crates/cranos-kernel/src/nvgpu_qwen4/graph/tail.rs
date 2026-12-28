use crate::nvgpu_qwen4_b_kernels as qkb;
use alloc::string::String;

use super::super::config::HeadMode;
use super::super::kernels::SLOT_STRIDE;
use super::super::state::NvGpuQwen4;
use super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::cache::GraphBuildJob;
use super::ops::GraphEmitCtx;

impl GraphEmitCtx<'_> {
    fn emit_output_tail(
        &self,
        cb: &mut ChainBuilder<'_>,
        job: &mut GraphBuildJob,
    ) -> Result<usize, String> {
        let a = &self.eng.a;
        let q4k = self.eng.q4k;
        let head = job.head;

        // Tail: optional output_hc + 248,320-row lm_head + batched argmax.
        let tail_first_add = job.seg_first_add;
        let tail_first_skip = job.seg_first_skip;
        let tail_last_slot = match head {
            HeadMode::None => job.last_combine_slot,
            HeadMode::Last | HeadMode::All => {
                let (b_head, res_off) = if head == HeadMode::Last {
                    (1u32, ((self.b_tok - 1) * self.eng.hc_dim * 4) as u64)
                } else {
                    (self.bt, 0u64)
                };
                if let Some(add_slot) = job.prev_fused_add.take() {
                    let down_slot = self.push_mm_bf16(
                        cb,
                        a.out_hc_down,
                        a.hc_xn,
                        a.hc_lo,
                        self.lr,
                        self.hc_dim,
                        b_head,
                    );
                    let down_va = self.gv + (down_slot * SLOT_STRIDE) as u64;
                    self.gsys.patch_qmd(add_slot * SLOT_STRIDE, |q| {
                        q.set_dependent(down_va);
                    })?;
                } else {
                    let mut onp = [0u8; 60];
                    wr64(&mut onp, 0, a.res_hc + res_off);
                    wr64(&mut onp, 8, a.out_hc_norm);
                    wr64(&mut onp, 16, a.hc_xn);
                    wr64(&mut onp, 24, a.act_qs);
                    wr64(&mut onp, 32, a.act_ds);
                    wr64(&mut onp, 40, 0);
                    wr32(&mut onp, 48, self.dim);
                    wr32(&mut onp, 52, b_head);
                    wrf32(&mut onp, 56, self.eps);
                    cb.push(
                        &qkb::K_Q4_HC_NORM_QUANT_B,
                        q4k.hc_norm_q_b,
                        b_head * 4,
                        256,
                        &onp,
                    );
                    self.push_mm_bf16(
                        cb,
                        a.out_hc_down,
                        a.hc_xn,
                        a.hc_lo,
                        self.lr,
                        self.hc_dim,
                        b_head,
                    );
                }
                let nb_lo = b_head * (self.lr / 32);
                let mut osp = [0u8; 56];
                wr64(&mut osp, 0, a.hc_lo);
                wr64(&mut osp, 8, a.hc_lo_silu);
                wr64(&mut osp, 16, a.act_qs);
                wr64(&mut osp, 24, a.act_ds);
                wr64(&mut osp, 32, 0);
                wr32(&mut osp, 40, self.lr);
                wr32(&mut osp, 44, self.lr);
                wr32(&mut osp, 48, b_head);
                wrf32(&mut osp, 52, 0.25);
                cb.push(
                    &qkb::K_Q4_HC_LO_SILU_QUANT_B,
                    q4k.hc_lo_silu_q_b,
                    nb_lo.div_ceil(4),
                    128,
                    &osp,
                );
                self.push_mm_bf16(
                    cb,
                    a.out_hc_up,
                    a.hc_lo_silu,
                    a.hc_gate,
                    self.hc_dim,
                    self.lr,
                    b_head,
                );
                let nb_dim = b_head * (self.dim / 32);
                let mut omp = [0u8; 68];
                wr64(&mut omp, 0, a.hc_xn);
                wr64(&mut omp, 8, a.hc_gate);
                wr64(&mut omp, 16, a.cur);
                wr64(&mut omp, 24, a.act_qs);
                wr64(&mut omp, 32, a.act_ds);
                wr64(&mut omp, 40, if a.lm_head.is_q4 { a.act_dsum } else { 0 });
                wr64(&mut omp, 48, 0);
                wr32(&mut omp, 56, 0);
                wr32(&mut omp, 60, self.dim);
                wr32(&mut omp, 64, b_head);
                cb.push(
                    &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
                    q4k.hc_pre_mix_q_b,
                    nb_dim.div_ceil(4),
                    128,
                    &omp,
                );
                self.push_mm_dense(
                    cb, a.lm_head, a.act_qs, a.act_ds, a.act_dsum, a.logits, self.vocab, self.dim,
                    b_head,
                );
                let mut amp = [0u8; 24];
                wr64(&mut amp, 0, a.logits);
                wr64(&mut amp, 8, a.argmax_sys_va);
                wr32(&mut amp, 16, self.vocab);
                wr32(&mut amp, 20, b_head);
                cb.push(&qkb::K_Q4_ARGMAX_F32_B, q4k.argmax_b, b_head, 256, &amp)
            }
        };
        cb.check()?;
        self.gsys.patch_qmd(tail_last_slot * SLOT_STRIDE, |q| {
            q.set_release0(self.eng.sem_va, 0);
        })?;

        job.tail_first_add = tail_first_add;
        job.tail_first_skip = tail_first_skip;
        job.tail_last_slot = tail_last_slot;
        Ok(cb.count * SLOT_STRIDE)
    }
}

impl NvGpuQwen4 {
    pub(super) fn emit_graph_slice(
        &self,
        job: &mut GraphBuildJob,
        layer_lo: usize,
        layer_hi: usize,
        emit_tail: bool,
    ) -> Result<usize, String> {
        let ctx = GraphEmitCtx::new(self, job);
        let cp = job
            .cb_cp
            .take()
            .expect("q4 graph build chain checkpoint missing");
        let mut cb =
            ChainBuilder::from_checkpoint(ctx.gv, ctx.gsys, self.graph_cap, ctx.ts_va, 0, cp);

        for (il, lg) in self.lgpus.iter().enumerate().take(layer_hi).skip(layer_lo) {
            ctx.emit_layer_ple_and_mixer(
                &mut cb,
                lg,
                &mut job.ple_hpos_off,
                &mut job.prev_fused_add,
                &mut job.qsa_patches,
            )?;
            ctx.emit_layer_ffn_and_moe(&mut cb, il, lg, job)?;
        }

        if !emit_tail {
            cb.check_err()?;
            job.cb_cp = Some(cb.into_checkpoint());
            return Ok(0);
        }

        let gbytes = ctx.emit_output_tail(&mut cb, job)?;
        job.cb_cp = Some(cb.into_checkpoint());
        Ok(gbytes)
    }
}
