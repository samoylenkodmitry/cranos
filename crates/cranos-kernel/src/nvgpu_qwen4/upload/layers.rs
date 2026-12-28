use crate::nvgpu_dflash2::DFlash2DiskLoader;
use crate::nvgpu_exec::ComputeState;
use alloc::string::String;
use cranos_llm::{Qwen4ExpModel, Qwen4Mixer};

use super::super::state::{HcGpu, LayerGpu, MixerGpu, PleGpu};
use super::super::vram::{
    DenseMatDst, alloc_dense_mat, upload_as_bf16, upload_dense_group, upload_dense_mat,
    upload_dense_mat_slice, upload_f32, upload_f32_as_bf16,
};
use super::job::Qwen4UploadJob;
use super::stages::{Q4_LM_HEAD_ROW_STEP, Q4LayerPartial, Q4UploadStage};

impl Qwen4UploadJob {
    pub(super) fn upload_base_weights(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
    ) -> Result<Q4UploadStage, String> {
        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
        slabs.a.rope_cos = upload_f32(st, &mut slabs.w_slab, &m.rope_cos)?;
        slabs.a.rope_sin = upload_f32(st, &mut slabs.w_slab, &m.rope_sin)?;
        slabs.a.out_hc_norm = upload_f32(st, &mut slabs.w_slab, &m.output_hc.norm)?;
        slabs.a.out_hc_down =
            upload_as_bf16(st, &mut slabs.w_slab, m.output_hc.down.unwrap(), stg)?;
        slabs.a.out_hc_up = upload_as_bf16(st, &mut slabs.w_slab, m.output_hc.up, stg)?;
        slabs.a.lm_head = alloc_dense_mat(&mut slabs.w_slab, m.output, self.cfg.dense_q4)?;
        Ok(Q4UploadStage::UploadLmHead { r_done: 0 })
    }

    pub(super) fn step_upload_lm_head(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        mut r_done: usize,
    ) -> Result<Q4UploadStage, String> {
        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
        let lm = slabs.a.lm_head;
        let rows = m.output.rows;
        if r_done < rows {
            let take = (rows - r_done).min(Q4_LM_HEAD_ROW_STEP);
            upload_dense_mat_slice(
                st,
                m.output,
                lm.is_q4,
                DenseMatDst {
                    qs: lm.qs,
                    ds: lm.ds,
                    base_blk: 0,
                },
                r_done..r_done + take,
                stg,
            )?;
            r_done += take;
        }
        Ok(if r_done >= rows {
            Q4UploadStage::UploadLayer {
                li: 0,
                sub: 0,
                partial: Q4LayerPartial::empty(),
            }
        } else {
            Q4UploadStage::UploadLmHead { r_done }
        })
    }

    pub(super) fn step_upload_layer(
        &mut self,
        st: &mut ComputeState,
        m: &Qwen4ExpModel<'_>,
        li: usize,
        sub: u8,
        mut partial: Q4LayerPartial,
    ) -> Result<Q4UploadStage, String> {
        if li >= m.layers.len() {
            return Ok(if self.cfg.dflash_enabled {
                if let Some(loader) = DFlash2DiskLoader::start_if_needed() {
                    Q4UploadStage::DFlash2Disk(loader)
                } else {
                    Q4UploadStage::DFlash2Start
                }
            } else {
                Q4UploadStage::CacheStart
            });
        }
        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
        let dense_q4 = self.cfg.dense_q4;
        let l = &m.layers[li];
        let c = &m.config;
        match sub {
            0 => {
                partial.hc_attn = Some(HcGpu {
                    norm: upload_f32(st, &mut slabs.w_slab, &l.hc_attn.norm)?,
                    di: upload_dense_mat(
                        st,
                        &mut slabs.w_slab,
                        l.hc_attn.down_inject.unwrap(),
                        dense_q4,
                        stg,
                    )?,
                    up: upload_dense_mat(st, &mut slabs.w_slab, l.hc_attn.up, dense_q4, stg)?,
                });
                Ok(Q4UploadStage::UploadLayer {
                    li,
                    sub: 1,
                    partial,
                })
            }
            1 => {
                partial.hc_ffn = Some(HcGpu {
                    norm: upload_f32(st, &mut slabs.w_slab, &l.hc_ffn.norm)?,
                    di: upload_dense_mat(
                        st,
                        &mut slabs.w_slab,
                        l.hc_ffn.down_inject.unwrap(),
                        dense_q4,
                        stg,
                    )?,
                    up: upload_dense_mat(st, &mut slabs.w_slab, l.hc_ffn.up, dense_q4, stg)?,
                });
                Ok(Q4UploadStage::UploadLayer {
                    li,
                    sub: 2,
                    partial,
                })
            }
            2 => {
                let ple = if let Some(p) = &l.ple {
                    Some(PleGpu {
                        key: upload_dense_mat(st, &mut slabs.w_slab, p.key, dense_q4, stg)?,
                        val: upload_dense_mat(st, &mut slabs.w_slab, p.value, dense_q4, stg)?,
                        nk: upload_f32(st, &mut slabs.w_slab, &p.norm_key)?,
                        nq: upload_f32(st, &mut slabs.w_slab, &p.norm_query)?,
                        nc: upload_f32(st, &mut slabs.w_slab, &p.norm_conv)?,
                        conv: upload_f32(st, &mut slabs.w_slab, &p.conv1d)?,
                    })
                } else {
                    None
                };
                partial.ple = Some(ple);
                Ok(Q4UploadStage::UploadLayer {
                    li,
                    sub: 3,
                    partial,
                })
            }
            3 => {
                let mixer = match &l.mixer {
                    Qwen4Mixer::DeltaNet(d) => MixerGpu::DeltaNet {
                        qkvz: upload_dense_mat(
                            st,
                            &mut slabs.w_slab,
                            d.qkv_gate.unwrap(),
                            dense_q4,
                            stg,
                        )?,
                        ba: upload_as_bf16(st, &mut slabs.w_slab, d.beta_alpha.unwrap(), stg)?,
                        conv: upload_f32(st, &mut slabs.w_slab, &d.conv1d)?,
                        dt: upload_f32(st, &mut slabs.w_slab, &d.dt_bias)?,
                        a: upload_f32(st, &mut slabs.w_slab, &d.ssm_a)?,
                        norm: upload_f32(st, &mut slabs.w_slab, &d.ssm_norm)?,
                        out: upload_dense_mat(st, &mut slabs.w_slab, d.ssm_out, dense_q4, stg)?,
                        cstate: slabs.conv_base + (l.recr_slot * c.ssm_conv_dim * 3 * 4) as u64,
                        sstate: slabs.state_slab_va + (l.recr_slot * 32 * 128 * 128 * 4) as u64,
                        save_qkvz: slabs.gdn_save_qkvz_base
                            + (l.recr_slot as u64) * slabs.gdn_qkvz_stride,
                        save_conv: slabs.gdn_save_conv_base
                            + (l.recr_slot as u64) * slabs.gdn_conv_stride,
                        save_ba: slabs.gdn_save_ba_base
                            + (l.recr_slot as u64) * slabs.gdn_ba_stride,
                    },
                    Qwen4Mixer::Qsa(q) => {
                        let kpool = c.idx_kpool.max(1);
                        let max_pools = (self.effective_max_seq / kpool).max(1);
                        let idx_pool_layer_bytes = (max_pools * 128 * 2) as u64;
                        let slot_base = slabs.kv_slab_va
                            + (l.attn_slot as u64)
                                * (2 * slabs.kv_layer_bytes + idx_pool_layer_bytes);
                        MixerGpu::Qsa {
                            wqkv: upload_dense_group(
                                st,
                                &mut slabs.w_slab,
                                &[q.wq, q.wk, q.wv],
                                dense_q4,
                                stg,
                            )?,
                            wo: upload_dense_mat(st, &mut slabs.w_slab, q.wo, dense_q4, stg)?,
                            qn: upload_f32(st, &mut slabs.w_slab, &q.q_norm)?,
                            kn: upload_f32(st, &mut slabs.w_slab, &q.k_norm)?,
                            ik_proj: upload_as_bf16(
                                st,
                                &mut slabs.w_slab,
                                q.idx_k_proj.unwrap(),
                                stg,
                            )?,
                            iq_proj: upload_as_bf16(
                                st,
                                &mut slabs.w_slab,
                                q.idx_q_proj.unwrap(),
                                stg,
                            )?,
                            iq_norm: upload_f32(st, &mut slabs.w_slab, &q.idx_q_norm)?,
                            ik_norm: upload_f32(st, &mut slabs.w_slab, &q.idx_k_norm)?,
                            kc: slot_base,
                            vc: slot_base + slabs.kv_layer_bytes,
                            idx_pool: slot_base + 2 * slabs.kv_layer_bytes,
                            idx_acc: slabs.idx_acc_base + (l.attn_slot * 128 * 4) as u64,
                            save_k: slabs.idx_save_k_base
                                + (l.attn_slot as u64) * slabs.idx_k_stride,
                        }
                    }
                };
                partial.mixer = Some(mixer);
                Ok(Q4UploadStage::UploadLayer {
                    li,
                    sub: 4,
                    partial,
                })
            }
            _ => {
                let router = upload_as_bf16(st, &mut slabs.w_slab, l.ffn_gate_inp, stg)?;
                let shexp_inp = upload_f32_as_bf16(
                    st,
                    &mut slabs.w_slab,
                    l.ffn_gate_inp_shexp.as_ref().unwrap(),
                    stg,
                )?;
                let shexp_gu = upload_dense_group(
                    st,
                    &mut slabs.w_slab,
                    &[l.ffn_gate_shexp.unwrap(), l.ffn_up_shexp.unwrap()],
                    dense_q4,
                    stg,
                )?;
                let shexp_d =
                    upload_dense_mat(st, &mut slabs.w_slab, l.ffn_down_shexp.unwrap(), false, stg)?;
                self.lgpus.push(LayerGpu {
                    hc_attn: partial.hc_attn.unwrap(),
                    hc_ffn: partial.hc_ffn.unwrap(),
                    ple: partial.ple.unwrap(),
                    mixer: partial.mixer.unwrap(),
                    router,
                    shexp_inp,
                    shexp_gu,
                    shexp_d,
                    gate_ty: l.ffn_gate_exps.ty,
                    up_ty: l.ffn_up_exps.ty,
                    down_ty: l.ffn_down_exps.ty,
                    has_gpu_cache: false,
                    tap_slot: None,
                });
                Ok(Q4UploadStage::UploadLayer {
                    li: li + 1,
                    sub: 0,
                    partial: Q4LayerPartial::empty(),
                })
            }
        }
    }
}
