use crate::{nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;

use super::super::config::HeadMode;
use super::super::kernels::SLOT_STRIDE;
use super::super::state::{LayerGpu, LayerHandoff};
use super::super::vram::{ChainBuilder, wr32, wr64};
use super::cache::GraphBuildJob;
use super::ops::GraphEmitCtx;

impl GraphEmitCtx<'_> {
    pub(super) fn emit_layer_ffn_and_moe(
        &self,
        cb: &mut ChainBuilder<'_>,
        il: usize,
        lg: &LayerGpu,
        job: &mut GraphBuildJob,
    ) -> Result<(), String> {
        let a = &self.eng.a;
        let q4k = self.eng.q4k;
        let sem_va = self.eng.sem_va;
        let head = job.head;

        // Fuse attention residual combine with FFN HC per-stream RMSNorm + Q8_0 quant (-40 drains/step).
        self.push_combine_nq(
            cb,
            a.block_out,
            0,
            0,
            0,
            lg.hc_ffn.norm,
            lg.hc_ffn.di.is_q4,
            0,
        );
        self.push_hc_mix_tail(cb, &lg.hc_ffn, a.cur_sys_va, self.dim);
        self.push_mm_bf16_ex(
            cb,
            lg.router,
            a.cur,
            a.router,
            lg.shexp_inp,
            a.shexp_scalar,
            256,
            self.dim,
            self.bt,
        );
        let mut rp = [0u8; 28];
        wr64(&mut rp, 0, a.router);
        wr64(&mut rp, 8, a.top_idx_sys_va);
        wr64(&mut rp, 16, a.top_w_sys_va);
        wr32(&mut rp, 24, self.bt);
        cb.push(
            &qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B,
            q4k.router_top8_b,
            self.bt,
            256,
            &rp,
        );
        let pre_last = cb.end_segment();
        self.gsys.patch_qmd(pre_last * SLOT_STRIDE, |q| {
            q.set_release0(sem_va, 0);
        })?;

        // ASYNC shared-expert segment (chains directly into 4 dynamic sysmem MoE QMDs if cached!).
        let shexp_first = self.push_mm_dense(
            cb,
            lg.shexp_gu,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            a.shexp_gu,
            1024,
            self.dim,
            self.bt,
        );
        let nb_sh = self.bt * 16;
        let mut swp = [0u8; 52];
        wr64(&mut swp, 0, a.shexp_gu);
        wr64(&mut swp, 8, a.shexp_qs);
        wr64(&mut swp, 16, a.shexp_ds);
        wr64(&mut swp, 24, 0);
        wr64(&mut swp, 32, a.block_out);
        wr32(&mut swp, 40, (self.bt * self.dim) / 4);
        wr32(&mut swp, 44, 512);
        wr32(&mut swp, 48, self.bt);
        cb.push(
            &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
            q4k.swiglu_ilv_q,
            nb_sh.div_ceil(4),
            128,
            &swp,
        );
        self.push_mm_dense(
            cb,
            lg.shexp_d,
            a.shexp_qs,
            a.shexp_ds,
            0,
            a.shexp_out,
            self.dim,
            512,
            self.bt,
        );
        let shexp_last = cb.end_segment();

        let (mut g_cta, mut u_cta, mut d_cta) = (0u32, 0u32, 0u32);
        if lg.has_gpu_cache {
            let moff = il * 4 * SLOT_STRIDE;
            let mslice = self.msys.slice(moff, 4 * SLOT_STRIDE);
            let mts_va = if self.qmd_prof {
                self.ts_va + ((self.eng.graph_cap + il * 4) * 16) as u64
            } else {
                0
            };
            let mut mcb = ChainBuilder::with_prof(
                mslice.gpu_va(),
                &mslice,
                4,
                mts_va,
                (self.eng.graph_cap + il * 4) as u32,
            );
            let merged_gu = lg.gate_ty == lg.up_ty;
            let (gb, gp, gnsb, grpc) = q4k.moe_gu(lg.gate_ty, self.dim);
            g_cta = 512u32.div_ceil(grpc);
            let mut gup = [0u8; 52];
            wr64(&mut gup, 0, a.slot_g_sys_va);
            wr64(&mut gup, 8, a.slot_mask_sys_va);
            wr64(&mut gup, 16, a.act_qs);
            wr64(&mut gup, 24, a.act_ds);
            wr64(&mut gup, 32, a.moe_gate);
            wr32(&mut gup, 40, 512);
            wr32(&mut gup, 44, gnsb);
            wr32(&mut gup, 48, self.bt);
            mcb.push(gb, gp, g_cta, 128, &gup);

            if merged_gu {
                u_cta = g_cta;
            } else {
                let (ub, up, unsb, urpc) = q4k.moe_gu(lg.up_ty, self.dim);
                u_cta = 512u32.div_ceil(urpc);
                wr64(&mut gup, 0, a.slot_u_sys_va);
                wr64(&mut gup, 32, a.moe_up);
                wr32(&mut gup, 44, unsb);
                mcb.push(ub, up, u_cta, 128, &gup);
            }

            let mut sqp = [0u8; 52];
            wr64(&mut sqp, 0, a.moe_gate);
            wr64(&mut sqp, 8, a.moe_up);
            wr64(&mut sqp, 16, a.moe_qs);
            wr64(&mut sqp, 24, a.moe_ds);
            wr64(&mut sqp, 32, a.slot_mask_sys_va);
            wr32(&mut sqp, 40, 512);
            wr32(&mut sqp, 44, self.bt);
            wr32(&mut sqp, 48, 1); // patched: hit_cnt
            mcb.push(
                &qk2::K_Q4_SILU_MUL_QUANT_SLOT,
                q4k.silu_mul_q_slot,
                (self.bt * 16).div_ceil(4),
                128,
                &sqp,
            );

            let (db, dp, dnsb, drpc) = q4k.moe_dn(lg.down_ty, 512);
            d_cta = self.dim.div_ceil(drpc);
            let mut dnp = [0u8; 60];
            wr64(&mut dnp, 0, a.slot_d_sys_va);
            wr64(&mut dnp, 8, a.slot_mask_sys_va);
            wr64(&mut dnp, 16, a.slot_tokw_sys_va);
            wr64(&mut dnp, 24, a.moe_qs);
            wr64(&mut dnp, 32, a.moe_ds);
            wr64(&mut dnp, 40, a.block_out);
            wr32(&mut dnp, 48, self.dim);
            wr32(&mut dnp, 52, dnsb);
            wr32(&mut dnp, 56, self.bt);
            mcb.push(db, dp, d_cta, 128, &dnp);
            mcb.check()?;
            let last_idx = if merged_gu { 2 } else { 3 };
            if self.qmd_prof {
                job.moe_names[il * 4..il * 4 + last_idx + 1]
                    .copy_from_slice(&mcb.names[..=last_idx]);
            }
            mslice.patch_qmd(last_idx * SLOT_STRIDE, |q| {
                q.set_release0(sem_va, 0);
            })?;
            self.gsys.patch_qmd(shexp_last * SLOT_STRIDE, |q| {
                q.set_dependent(mslice.gpu_va());
            })?;
        } else {
            self.gsys.patch_qmd(shexp_last * SLOT_STRIDE, |q| {
                q.set_release0(sem_va, 0);
            })?;
        }

        job.handoffs.push(LayerHandoff {
            layer_idx: il,
            has_gpu_cache: lg.has_gpu_cache,
            merged_gu: lg.has_gpu_cache && lg.gate_ty == lg.up_ty,
            g_cta,
            u_cta,
            d_cta,
            pre_first_add: job.seg_first_add,
            pre_first_skip: job.seg_first_skip,
            pre_last,
            shexp_first,
            shexp_last_nocache: shexp_last,
        });

        // Fuse optional CPU-miss add + FFN residual combine + next layer/tail HC RMSNorm + Q8_0 (-40 hit / -80 miss drains/step).
        let next_fuse = match self.eng.lgpus.get(il + 1) {
            Some(next) if next.ple.is_none() => {
                Some((next.hc_attn.norm, next.hc_attn.di.is_q4, 0u32))
            }
            None if head != HeadMode::None => {
                let tok0 = if head == HeadMode::Last {
                    self.bt - 1
                } else {
                    0
                };
                Some((a.out_hc_norm, false, tok0))
            }
            _ => None,
        };
        if let Some((w_norm, need_dsum, tok0)) = next_fuse {
            job.seg_first_add = self.push_combine_nq(
                cb,
                a.block_out,
                a.moe_out_sys_va,
                a.shexp_out,
                a.shexp_scalar,
                w_norm,
                need_dsum,
                tok0,
            );
            job.last_combine_slot = self.push_combine_nq(
                cb,
                a.block_out,
                0,
                a.shexp_out,
                a.shexp_scalar,
                w_norm,
                need_dsum,
                tok0,
            );
            job.seg_first_skip = job.last_combine_slot;
            job.prev_fused_add = Some(job.seg_first_add);
        } else {
            let mut ad = [0u8; 20];
            wr64(&mut ad, 0, a.block_out);
            wr64(&mut ad, 8, a.moe_out_sys_va);
            wr32(&mut ad, 16, self.bt * self.dim);
            job.seg_first_add = cb.push(
                &qk2::K_Q4_F32_ADD_B,
                q4k.f32_add_b,
                (self.bt * self.dim).div_ceil(128),
                128,
                &ad,
            );
            job.last_combine_slot = self.push_combine(cb, a.block_out, a.shexp_out, a.shexp_scalar);
            job.seg_first_skip = job.last_combine_slot;
        }
        Ok(())
    }
}
