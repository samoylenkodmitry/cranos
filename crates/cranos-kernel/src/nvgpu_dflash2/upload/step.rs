use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;

use cranos_llm::Qwen4ExpModel;
use cranos_llm::math::build_rope_tables_recurrence;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::{UploadStage, VramSlab, upload_dense_group, upload_dense_mat, upload_f32};

use super::super::types::{DfLayerGpu, NvGpuDFlash2, as_q4};
use super::job::DFlash2UploadJob;

impl DFlash2UploadJob {
    #[inline(never)]
    pub(crate) fn step(
        &mut self,
        st: &mut ComputeState,
        target: &Qwen4ExpModel<'_>,
        stg: &mut UploadStage,
        budget_ns: u64,
    ) -> Option<Result<Box<NvGpuDFlash2>, String>> {
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        while self.alloc_step < 5 {
            match self.alloc_step {
                0 => {
                    let sz = (self.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    match st.step_vram_slab(&mut self.alloc_waiting, sz, 2 << 20) {
                        Ok(Some((va, _))) => self.w_slab = Some(VramSlab::from_base(va, sz)),
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                1 => match st.step_vram_slab(&mut self.alloc_waiting, self.kv_total, 2 << 20) {
                    Ok(Some((va, _))) => self.kv_slab_va = va,
                    Ok(None) => return None,
                    Err(e) => return Some(Err(e)),
                },
                2 => {
                    let sz = (self.scr_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                    match st.step_vram_slab(&mut self.alloc_waiting, sz, 2 << 20) {
                        Ok(Some((va, _))) => self.scr = Some(VramSlab::from_base(va, sz)),
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                3 => {
                    match st.step_sys_buf(&mut self.alloc_waiting, self.graph_bytes as u64, 4096) {
                        Ok(Some(buf)) => self.graph_sys = Some(buf),
                        Ok(None) => return None,
                        Err(e) => return Some(Err(e)),
                    }
                }
                _ => match st.step_sys_buf(&mut self.alloc_waiting, 81920, 4096) {
                    Ok(Some(buf)) => {
                        self.sys = Some(buf);
                        st.flush_tlb();
                    }
                    Ok(None) => return None,
                    Err(e) => return Some(Err(e)),
                },
            }
            self.alloc_step += 1;
            if cpu::now_nanos() >= deadline {
                return None;
            }
        }
        if self.kv_zero_off < self.kv_total as usize {
            while self.kv_zero_off < self.kv_total as usize && cpu::now_nanos() < deadline {
                let take = (self.kv_total as usize - self.kv_zero_off).min(8 << 20);
                if let Err(e) = st.zero_vram_range(self.kv_slab_va + self.kv_zero_off as u64, take)
                {
                    return Some(Err(e));
                }
                self.kv_zero_off += take;
            }
            return None;
        }
        if !self.base_uploaded {
            let model = self.model.as_ref().expect("dflash2 model missing");
            let w_slab = self.w_slab.as_mut().expect("dflash2 w_slab missing");
            let c = &model.config;
            let rope_half = c.rope_dim / 2;
            let rope_elems = self.max_seq_len * rope_half;
            let mut rope_tbl = vec![0.0f32; rope_elems * 2];
            let (cos_tbl, sin_tbl) = rope_tbl.split_at_mut(rope_elems);
            build_rope_tables_recurrence(
                cos_tbl,
                sin_tbl,
                self.max_seq_len,
                c.rope_dim,
                c.rope_base,
            );
            let res: Result<(), String> = (|| {
                self.cos_va = upload_f32(st, w_slab, cos_tbl)?;
                self.sin_va = upload_f32(st, w_slab, sin_tbl)?;
                self.fc = upload_dense_mat(st, w_slab, as_q4(model.fc), self.df_q4, stg)?;
                self.enc_output_norm = upload_f32(st, w_slab, model.enc_output_norm)?;
                self.output_norm = upload_f32(st, w_slab, model.output_norm)?;
                self.selector_hidden =
                    upload_dense_mat(st, w_slab, as_q4(model.selector_hidden), false, stg)?;
                Ok(())
            })();
            if let Err(e) = res {
                return Some(Err(e));
            }
            self.base_uploaded = true;
            return None;
        }
        let n_layers = self.model.as_ref().map_or(0, |m| m.layers.len());
        if self.next_layer < n_layers {
            let il = self.next_layer;
            let model = self.model.as_ref().expect("dflash2 model missing");
            let w_slab = self.w_slab.as_mut().expect("dflash2 w_slab missing");
            let l = &model.layers[il];
            let kb = self.kv_slab_va + (il as u64) * 2 * self.kv_layer_bytes;
            let layer: Result<DfLayerGpu, String> = (|| {
                Ok(DfLayerGpu {
                    attn_norm: upload_f32(st, w_slab, l.attn_norm)?,
                    attn_conv_base: upload_f32(st, w_slab, l.attn_conv_base)?,
                    attn_conv_proj: upload_dense_mat(
                        st,
                        w_slab,
                        as_q4(l.attn_conv_proj),
                        false,
                        stg,
                    )?,
                    wqkv: upload_dense_group(
                        st,
                        w_slab,
                        &[as_q4(l.wk), as_q4(l.wv), as_q4(l.wq)],
                        self.df_q4,
                        stg,
                    )?,
                    wo: upload_dense_mat(st, w_slab, as_q4(l.wo), self.df_q4, stg)?,
                    q_norm: upload_f32(st, w_slab, l.q_norm)?,
                    k_norm: upload_f32(st, w_slab, l.k_norm)?,
                    ffn_norm: upload_f32(st, w_slab, l.ffn_norm)?,
                    ffn_conv_base: upload_f32(st, w_slab, l.ffn_conv_base)?,
                    ffn_conv_proj: upload_dense_mat(
                        st,
                        w_slab,
                        as_q4(l.ffn_conv_proj),
                        false,
                        stg,
                    )?,
                    ffn_gu: upload_dense_group(
                        st,
                        w_slab,
                        &[as_q4(l.ffn_gate), as_q4(l.ffn_up)],
                        self.df_q4,
                        stg,
                    )?,
                    ffn_down: upload_dense_mat(st, w_slab, as_q4(l.ffn_down), self.df_q4, stg)?,
                    kc_ring: kb,
                    vc_ring: kb + self.kv_layer_bytes,
                })
            })();
            match layer {
                Ok(lg) => {
                    self.layers.push(lg);
                    self.next_layer += 1;
                    return None;
                }
                Err(e) => return Some(Err(e)),
            }
        }
        Some(self.finish(st, target))
    }
}
