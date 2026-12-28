use crate::{nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;
use alloc::vec::Vec;

use super::super::kernels::SLOT_STRIDE;
use super::super::state::{LayerGpu, MixerGpu, QsaPatch};
use super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::ops::GraphEmitCtx;

impl GraphEmitCtx<'_> {
    pub(super) fn emit_layer_ple_and_mixer(
        &self,
        cb: &mut ChainBuilder<'_>,
        lg: &LayerGpu,
        ple_hpos_off: &mut Option<usize>,
        prev_fused_add: &mut Option<usize>,
        qsa_patches: &mut Vec<QsaPatch>,
    ) -> Result<(), String> {
        let a = &self.eng.a;
        let q4k = self.eng.q4k;
        if let Some(ple) = &lg.ple {
            self.push_quant(
                cb,
                a.ple_sys_va,
                if self.eng.dense_q4 { a.act_dsum } else { 0 },
                self.bt * (self.dim / 32),
            );
            self.push_mm_dense(
                cb,
                ple.key,
                a.act_qs,
                a.act_ds,
                a.act_dsum,
                a.ple_key,
                self.hc_dim,
                self.dim,
                self.bt,
            );
            self.push_mm_dense(
                cb, ple.val, a.act_qs, a.act_ds, a.act_dsum, a.ple_val, self.dim, self.dim, self.bt,
            );
            let mut pp = [0u8; 92];
            wr64(&mut pp, 0, a.res_hc);
            wr64(&mut pp, 8, a.ple_key);
            wr64(&mut pp, 16, a.ple_val);
            wr64(&mut pp, 24, ple.nk);
            wr64(&mut pp, 32, ple.nq);
            wr64(&mut pp, 40, ple.nc);
            wr64(&mut pp, 48, ple.conv);
            wr64(&mut pp, 56, a.ple_hist);
            wr64(&mut pp, 64, a.ple_tmp_norm);
            wr32(&mut pp, 72, 0); // patched: hpos
            wr32(&mut pp, 76, self.dim);
            wr32(&mut pp, 80, self.bt);
            wr32(&mut pp, 84, self.cm_u);
            wrf32(&mut pp, 88, self.eps);
            let ps = cb.push(&qkb::K_Q4_PLE_GATE_CONV_ADD_B, q4k.ple_conv_b, 4, 256, &pp);
            *ple_hpos_off = Some(cb.param_off(ps, 72));
        }

        // Attention / DeltaNet HC mix (+ zero-copy DFlash2 attn_mix.cur tap capture!)
        let (tap_va, tap_stride) = match lg.tap_slot {
            Some(ts) => (
                a.tap_va + (ts * self.eng.embed_dim * 4) as u64,
                self.dim * 5,
            ),
            None => (0, 0),
        };
        if let Some(add_slot) = prev_fused_add.take() {
            let di_slot = self.push_hc_mix_tail(cb, &lg.hc_attn, tap_va, tap_stride);
            let di_va = self.gv + (di_slot * SLOT_STRIDE) as u64;
            self.gsys.patch_qmd(add_slot * SLOT_STRIDE, |q| {
                q.set_dependent(di_va);
            })?;
        } else {
            self.push_hc_mix(cb, &lg.hc_attn, tap_va, tap_stride);
        }

        match &lg.mixer {
            MixerGpu::DeltaNet {
                qkvz,
                ba,
                conv,
                dt,
                a: sa,
                norm,
                out,
                cstate,
                sstate,
                save_qkvz,
                save_conv,
                save_ba,
            } => {
                self.push_mm_dense(
                    cb,
                    *qkvz,
                    a.act_qs,
                    a.act_ds,
                    a.act_dsum,
                    *save_qkvz,
                    self.cdim + self.zdim,
                    self.dim,
                    self.bt,
                );
                self.push_mm_bf16(cb, *ba, a.cur, *save_ba, 64, self.dim, self.bt);
                let mut cp = [0u8; 60];
                wr64(&mut cp, 0, *save_qkvz);
                wr64(&mut cp, 8, *cstate);
                wr64(&mut cp, 16, *conv);
                wr64(&mut cp, 24, *save_conv);
                wr64(&mut cp, 32, a.z_out);
                wr32(&mut cp, 40, self.cdim);
                wr32(&mut cp, 44, self.zdim);
                wr32(&mut cp, 48, self.bt);
                wr32(&mut cp, 52, self.cm_u);
                wrf32(&mut cp, 56, self.eps);
                cb.push(
                    &qkb::K_Q4_GDN_CONV_SILU_B,
                    q4k.gdn_conv_b,
                    self.cdim.div_ceil(128),
                    128,
                    &cp,
                );

                let mut gp = [0u8; 92];
                wr64(&mut gp, 0, *save_conv);
                wr64(&mut gp, 8, a.z_out);
                wr64(&mut gp, 16, *save_ba);
                wr64(&mut gp, 24, *dt);
                wr64(&mut gp, 32, *sa);
                wr64(&mut gp, 40, *norm);
                wr64(&mut gp, 48, *sstate);
                wr64(&mut gp, 56, a.act_qs);
                wr64(&mut gp, 64, a.act_ds);
                wr64(
                    &mut gp,
                    72,
                    if out.is_q4 && self.bt == 1 {
                        a.act_dsum
                    } else {
                        0
                    },
                );
                wr32(&mut gp, 80, self.bt);
                wr32(&mut gp, 84, self.cm_u);
                wrf32(&mut gp, 88, self.eps);
                cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);

                self.push_mm_dense(
                    cb,
                    *out,
                    a.act_qs,
                    a.act_ds,
                    a.act_dsum,
                    a.block_out,
                    self.dim,
                    self.zdim,
                    self.bt,
                );
            }
            MixerGpu::Qsa {
                wqkv,
                wo,
                qn,
                kn,
                ik_proj,
                iq_proj,
                iq_norm,
                ik_norm,
                kc,
                vc,
                idx_acc,
                idx_pool,
                save_k,
            } => {
                self.push_mm_bf16(cb, *ik_proj, a.cur, *save_k, 128, self.dim, self.bt);
                let mut ip = [0u8; 64];
                wr64(&mut ip, 0, *save_k);
                wr64(&mut ip, 8, *idx_acc);
                wr64(&mut ip, 16, *idx_pool);
                wr64(&mut ip, 24, *ik_norm);
                wr64(&mut ip, 32, a.rope_cos);
                wr64(&mut ip, 40, a.rope_sin);
                wr32(&mut ip, 48, 0); // patched: pos0
                wr32(&mut ip, 52, self.bt);
                wr32(&mut ip, 56, self.cm_u);
                wrf32(&mut ip, 60, self.eps);
                let idx_slot = cb.push(
                    &qkb::K_Q4_IDX_POOL_UPDATE_B,
                    q4k.idx_pool_upd_b,
                    1,
                    128,
                    &ip,
                );

                self.push_mm_dense(
                    cb, *wqkv, a.act_qs, a.act_ds, a.act_dsum, a.q_full, 9216, self.dim, self.bt,
                );

                let mut np = [0u8; 92];
                wr64(&mut np, 0, a.q_full);
                wr64(&mut np, 8, a.q_full + (8192 * 4) as u64);
                wr64(&mut np, 16, a.q_full + (8704 * 4) as u64);
                wr64(&mut np, 24, *qn);
                wr64(&mut np, 32, *kn);
                wr64(&mut np, 40, a.q_out);
                wr64(&mut np, 48, *kc);
                wr64(&mut np, 56, *vc);
                wr64(&mut np, 64, a.rope_cos);
                wr64(&mut np, 72, a.rope_sin);
                wr32(&mut np, 80, 0); // patched: pos0
                wr32(&mut np, 84, self.bt);
                wrf32(&mut np, 88, self.eps);
                let nr_slot = cb.push(
                    &qkb::K_Q4_QSA_NORM_ROPE_KV_B,
                    q4k.qsa_norm_rope_b,
                    self.bt * 18,
                    256,
                    &np,
                );

                // Parallel in-chain GPU sparse indexer (bypassed when pos0 + bt <= 2048).
                let idx_q_slot =
                    self.push_mm_bf16(cb, *iq_proj, a.cur, a.idx_q_raw, 512, self.dim, self.bt);
                let mut sp = [0u8; 68];
                wr64(&mut sp, 0, a.idx_q_raw);
                wr64(&mut sp, 8, *iq_norm);
                wr64(&mut sp, 16, *idx_pool);
                wr64(&mut sp, 24, a.rope_cos);
                wr64(&mut sp, 32, a.rope_sin);
                wr64(&mut sp, 40, a.idx_scores);
                wr32(&mut sp, 48, self.eng.max_pools as u32);
                wr32(&mut sp, 52, 0); // patched: pos0
                wr32(&mut sp, 56, 1); // patched: n_pool_max
                wr32(&mut sp, 60, self.bt);
                wrf32(&mut sp, 64, self.eps);
                let idx_sc_slot = cb.push(
                    &qkb::K_Q4_IDX_SCORE_POOLS_B,
                    q4k.idx_score_b,
                    self.bt,
                    128,
                    &sp,
                );

                let mut tp = [0u8; 44];
                wr64(&mut tp, 0, a.idx_scores);
                wr32(&mut tp, 8, self.eng.max_pools as u32);
                // pad @ 12..16 (8-byte alignment for p_sel!)
                wr64(&mut tp, 16, a.idx_sel);
                wr32(&mut tp, 24, self.eng.sel_stride as u32);
                wr32(&mut tp, 28, 0); // patched: pos0
                wr32(&mut tp, 32, self.top_pools_u);
                wr32(&mut tp, 36, self.kpool_u);
                wr32(&mut tp, 40, self.bt);
                let idx_top_slot =
                    cb.push(&qkb::K_Q4_IDX_TOP_POOLS_B, q4k.idx_top_b, self.bt, 256, &tp);

                let mut ap = [0u8; 84];
                wr64(&mut ap, 0, a.q_out);
                wr64(&mut ap, 8, a.q_full);
                wr64(&mut ap, 16, *kc);
                wr64(&mut ap, 24, *vc);
                wr64(&mut ap, 32, a.act_qs);
                wr64(&mut ap, 40, a.act_ds);
                wr64(
                    &mut ap,
                    48,
                    if wo.is_q4 && self.bt == 1 {
                        a.act_dsum
                    } else {
                        0
                    },
                );
                wr64(&mut ap, 56, 0); // patched: sel_idx (0 dense / idx_sel sparse)
                wr32(&mut ap, 64, self.eng.sel_stride as u32);
                wr32(&mut ap, 68, 0); // patched: pos0
                wr32(&mut ap, 72, self.top_pools_u);
                wr32(&mut ap, 76, self.kpool_u);
                wr32(&mut ap, 80, self.bt);
                let att_slot = cb.push(
                    &qkb::K_Q4_QSA_ATTN_F16_HD256_B,
                    q4k.qsa_attn_b,
                    self.bt * 16,
                    256,
                    &ap,
                );
                // Cross-CTA split-K (sk=8, 128 CTAs reusing dead `a.hc_xn`) armed for B=1 seq_len >= 512.
                let (sk_part_slot, sk_sel_off, sk_pos_off) = if self.bt == 1 {
                    let mut skp = [0u8; 56];
                    wr64(&mut skp, 0, a.q_out);
                    wr64(&mut skp, 8, *kc);
                    wr64(&mut skp, 16, *vc);
                    wr64(&mut skp, 24, a.hc_xn);
                    wr64(&mut skp, 32, 0); // patched: sel_idx
                    wr32(&mut skp, 40, 0); // patched: pos0
                    wr32(&mut skp, 44, self.top_pools_u);
                    wr32(&mut skp, 48, self.kpool_u);
                    wr32(&mut skp, 52, 3); // sk = 8
                    let sp_slot = cb.push(
                        &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART,
                        q4k.qsa_attn_sk_part,
                        16 * 8,
                        256,
                        &skp,
                    );
                    let mut skr = [0u8; 44];
                    wr64(&mut skr, 0, a.hc_xn);
                    wr64(&mut skr, 8, a.q_full);
                    wr64(&mut skr, 16, a.act_qs);
                    wr64(&mut skr, 24, a.act_ds);
                    wr64(&mut skr, 32, if wo.is_q4 { a.act_dsum } else { 0 });
                    wr32(&mut skr, 40, 3); // sk = 8
                    cb.push(
                        &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE,
                        q4k.qsa_attn_sk_reduce,
                        16,
                        32,
                        &skr,
                    );
                    (
                        Some(sp_slot),
                        cb.param_off(sp_slot, 32),
                        cb.param_off(sp_slot, 40),
                    )
                } else {
                    (None, 0, 0)
                };
                let wo_slot = self.push_mm_dense(
                    cb,
                    *wo,
                    a.act_qs,
                    a.act_ds,
                    a.act_dsum,
                    a.block_out,
                    self.dim,
                    4096,
                    self.bt,
                );

                // Wire initially dense + single-CTA (nr_slot -> att_slot -> wo_slot).
                let att_va = self.gv + (att_slot * SLOT_STRIDE) as u64;
                let wo_va = self.gv + (wo_slot * SLOT_STRIDE) as u64;
                self.gsys.patch_qmd(nr_slot * SLOT_STRIDE, |q| {
                    q.set_dependent(att_va);
                })?;
                if sk_part_slot.is_some() {
                    self.gsys.patch_qmd(att_slot * SLOT_STRIDE, |q| {
                        q.set_dependent(wo_va);
                    })?;
                }
                qsa_patches.push(QsaPatch {
                    norm_rope_slot: nr_slot,
                    idx_q_slot,
                    idx_sc_slot,
                    idx_top_slot,
                    attn_slot: att_slot,
                    sk_part_slot,
                    idx_pos_off: cb.param_off(idx_slot, 48),
                    norm_pos_off: cb.param_off(nr_slot, 80),
                    idx_sc_pos_off: cb.param_off(idx_sc_slot, 52),
                    idx_top_pos_off: cb.param_off(idx_top_slot, 28),
                    attn_sel_off: cb.param_off(att_slot, 56),
                    attn_pos_off: cb.param_off(att_slot, 68),
                    sk_sel_off,
                    sk_pos_off,
                });
            }
        }
        Ok(())
    }
}
