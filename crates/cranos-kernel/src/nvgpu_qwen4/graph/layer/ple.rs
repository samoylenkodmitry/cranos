use alloc::string::String;
use alloc::vec::Vec;

use crate::nvgpu_qwen4_b_kernels as qkb;

use super::super::super::kernels::SLOT_STRIDE;
use super::super::super::state::{LayerGpu, MixerGpu, QsaPatch};
use super::super::super::vram::{ChainBuilder, wr32, wr64, wrf32};
use super::super::ops::GraphEmitCtx;
use super::deltanet::DeltaNetSpec;
use super::qsa::QsaSpec;

impl GraphEmitCtx<'_> {
    pub(in crate::nvgpu_qwen4::graph) fn emit_layer_ple_and_mixer(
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

        match lg.mixer {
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
                self.emit_deltanet_mixer(
                    cb,
                    DeltaNetSpec {
                        qkvz,
                        ba,
                        conv,
                        dt,
                        sa,
                        norm,
                        out,
                        cstate,
                        sstate,
                        save_qkvz,
                        save_conv,
                        save_ba,
                    },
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
                self.emit_qsa_mixer(
                    cb,
                    QsaSpec {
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
                    },
                    qsa_patches,
                )?;
            }
        }
        Ok(())
    }
}
