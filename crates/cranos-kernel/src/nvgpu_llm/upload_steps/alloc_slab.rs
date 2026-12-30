use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::DenseQ8View;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::VramSlab;

use super::super::LayerGpu;
use super::super::repack::alloc_q8_in_slab;
use super::super::upload::{DenseStage, DenseUploadJob};

impl DenseUploadJob {
    pub(super) fn step_alloc_slab(
        &mut self,
        st: &mut ComputeState,
        view: Option<&DenseQ8View<'_>>,
        idx: u8,
        mut waiting: bool,
    ) -> Result<bool, String> {
        let c = &self.config;
        let dim = c.embed_dim;
        let ffn = c.ffn_dim;
        let nh = c.n_heads;
        let nkvh = c.n_kv_heads;
        let hd = c.head_dim;
        let kv_dim = nkvh * hd;
        let vocab = c.vocab_size;
        let max_act = dim.max(ffn);
        match idx {
            0 => {
                let sz = ((self.chunk_blocks * 34) as u64 + (2 << 20) - 1) & !((2 << 20) - 1);
                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)? else {
                    self.stage = DenseStage::AllocSlab { idx, waiting };
                    self.waiting_card_rpc = true;
                    return Ok(false);
                };
                self.allocated = true;
                self.raw_stage_va = va;
                self.stage = DenseStage::AllocSlab {
                    idx: 1,
                    waiting: false,
                };
            }
            1 => {
                let sz = (self.w_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)? else {
                    self.stage = DenseStage::AllocSlab { idx, waiting };
                    self.waiting_card_rpc = true;
                    return Ok(false);
                };
                self.w_slab = Some(VramSlab::from_base(va, sz));
                self.stage = DenseStage::AllocSlab {
                    idx: 2,
                    waiting: false,
                };
            }
            2 => {
                let kv_alloc =
                    ((self.kv_total_bytes as u64).max(4096) + (2 << 20) - 1) & !((2 << 20) - 1);
                let Some((va, _)) = st.step_vram_slab(&mut waiting, kv_alloc, 2 << 20)? else {
                    self.stage = DenseStage::AllocSlab { idx, waiting };
                    self.waiting_card_rpc = true;
                    return Ok(false);
                };
                self.kv_slab_va = va;
                self.stage = DenseStage::AllocSlab {
                    idx: 3,
                    waiting: false,
                };
            }
            3 => {
                let sz = (self.act_bytes + (2 << 20) - 1) & !((2 << 20) - 1);
                let Some((va, _)) = st.step_vram_slab(&mut waiting, sz, 2 << 20)? else {
                    self.stage = DenseStage::AllocSlab { idx, waiting };
                    self.waiting_card_rpc = true;
                    return Ok(false);
                };
                let mut act_slab = VramSlab::from_base(va, sz);
                self.x_va = act_slab.alloc((dim * 4) as u64, 256)?;
                self.q_va = act_slab.alloc((nh * hd * 4) as u64, 256)?;
                self.k_va = act_slab.alloc((kv_dim * 4) as u64, 256)?;
                self.v_va = act_slab.alloc((kv_dim * 4) as u64, 256)?;
                self.aout_va = act_slab.alloc((nh * hd * 4) as u64, 256)?;
                self.gate_va = act_slab.alloc((ffn * 4) as u64, 256)?;
                self.up_va = act_slab.alloc((ffn * 4) as u64, 256)?;
                self.act_qs_va = act_slab.alloc(max_act as u64, 256)?;
                self.act_ds_va = act_slab.alloc(((max_act / 32) * 4) as u64, 256)?;
                self.logits_va = act_slab.alloc((vocab * 4) as u64, 256)?;
                self.graph_vram_va = act_slab.alloc(self.graph_bytes as u64, 256)?;
                self.stage = DenseStage::AllocSlab {
                    idx: 4,
                    waiting: false,
                };
            }
            4 => {
                let Some(buf) = st.step_sys_buf(&mut waiting, 4096, 4096)? else {
                    self.stage = DenseStage::AllocSlab { idx, waiting };
                    self.waiting_card_rpc = true;
                    return Ok(false);
                };
                self.argmax_sys = Some(buf);
                self.stage = DenseStage::AllocSlab {
                    idx: 5,
                    waiting: false,
                };
            }
            _ => {
                let Some(buf) = st.step_sys_buf(&mut waiting, self.graph_bytes as u64, 4096)?
                else {
                    self.stage = DenseStage::AllocSlab { idx, waiting };
                    self.waiting_card_rpc = true;
                    return Ok(false);
                };
                self.graph_sys = Some(buf);
                st.flush_tlb();
                self.alloc_done_ms = (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
                let mut w_slab = self
                    .w_slab
                    .take()
                    .ok_or_else(|| String::from("dense upload missing w_slab"))?;
                if let Some(plan) = self.stream_plan.take() {
                    self.layout_stream_slab(w_slab, plan)?;
                    self.stage = DenseStage::UploadBaseF32 { which: 1 };
                } else {
                    let view = view.ok_or_else(|| {
                        String::from("dense Q8_0 view missing during slab layout")
                    })?;
                    self.tok_embd = alloc_q8_in_slab(&mut w_slab, view.token_embd)?;
                    self.out_norm_va = w_slab.alloc((view.output_norm.len() * 4) as u64, 256)?;
                    self.lm_head = alloc_q8_in_slab(&mut w_slab, view.output)?;
                    self.rope_cos_va = w_slab.alloc((view.rope_cos.len() * 4) as u64, 256)?;
                    self.rope_sin_va = w_slab.alloc((view.rope_sin.len() * 4) as u64, 256)?;
                    let mut layers_gpu = Vec::with_capacity(self.n_layers);
                    for (li, l) in view.layers.iter().enumerate() {
                        let kv_base = self.kv_slab_va + (li as u64) * 2 * self.kv_layer_bytes;
                        layers_gpu.push(LayerGpu {
                            attn_norm: w_slab.alloc((l.attn_norm.len() * 4) as u64, 256)?,
                            q: alloc_q8_in_slab(&mut w_slab, l.attn_q)?,
                            k: alloc_q8_in_slab(&mut w_slab, l.attn_k)?,
                            v: alloc_q8_in_slab(&mut w_slab, l.attn_v)?,
                            o: alloc_q8_in_slab(&mut w_slab, l.attn_output)?,
                            ffn_norm: w_slab.alloc((l.ffn_norm.len() * 4) as u64, 256)?,
                            gate: alloc_q8_in_slab(&mut w_slab, l.ffn_gate)?,
                            up: alloc_q8_in_slab(&mut w_slab, l.ffn_up)?,
                            down: alloc_q8_in_slab(&mut w_slab, l.ffn_down)?,
                            kc: kv_base,
                            vc: kv_base + self.kv_layer_bytes,
                        });
                    }
                    self.layers_gpu = layers_gpu;
                    self.stage = DenseStage::UploadBaseF32 { which: 0 };
                }
            }
        }
        Ok(true)
    }
}
