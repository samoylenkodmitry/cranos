use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::GgmlType;
use cranos_llm::math::build_rope_tables_recurrence;
use cranos_llm::stream_plan::{
    DenseQ8StreamPlan, StreamNormSpan, StreamTensorSpan, dequant_1d_f32_into,
};

use super::LayerGpu;
use super::repack::{alloc_q8_len_in_slab, repack_q8_phys_chunk};
use super::upload::{DenseStage, DenseUploadJob, StreamItemKind, StreamUploadItem};
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4::VramSlab;

fn push_q8_item(items: &mut Vec<StreamUploadItem>, span: StreamTensorSpan, dst: super::Q8MatGpu) {
    items.push(StreamUploadItem {
        file_off: span.file_offset,
        byte_len: span.byte_len,
        kind: StreamItemKind::Q8 { dst },
    });
}

fn push_norm_item(items: &mut Vec<StreamUploadItem>, span: StreamNormSpan, dst_va: u64) {
    items.push(StreamUploadItem {
        file_off: span.file_offset,
        byte_len: span.byte_len,
        kind: StreamItemKind::Norm {
            dst_va,
            elems: span.elems,
            ty: span.ty,
        },
    });
}

impl DenseUploadJob {
    pub(super) fn step_map_arena(&mut self, st: &mut ComputeState, waiting: bool) -> bool {
        if self.arena_pa == 0 || self.arena_cap == 0 {
            self.arena_gpu_va = 0;
        } else if let Some(va) = st.weights_window_va(self.arena_pa, self.arena_cap) {
            self.arena_gpu_va = va;
        } else if waiting {
            let Some(ans) = st.poll_model_arena_ro() else {
                self.waiting_card_rpc = true;
                return false;
            };
            match ans {
                Ok(va) => self.arena_gpu_va = va,
                Err(e) => {
                    kprintln!(
                        "[nvgpu-llm] host arena map skipped ({}); using staged DMA",
                        e
                    );
                    self.arena_gpu_va = 0;
                }
            }
        } else {
            match st.start_model_arena_ro(self.arena_pa, self.arena_cap) {
                Ok(Some(va)) => self.arena_gpu_va = va,
                Ok(None) => {
                    self.stage = DenseStage::MapArena { waiting: true };
                    self.waiting_card_rpc = true;
                    return false;
                }
                Err(e) => {
                    kprintln!(
                        "[nvgpu-llm] host arena map skipped ({}); using staged DMA",
                        e
                    );
                    self.arena_gpu_va = 0;
                }
            }
        }
        self.stage = DenseStage::AllocSlab {
            idx: 0,
            waiting: false,
        };
        true
    }

    pub(super) fn step_upload_stream_rope(
        &mut self,
        st: &mut ComputeState,
        which: u8,
    ) -> Result<(), String> {
        let half = self.config.head_dim / 2;
        let rope_elems = self.max_seq_len * half;
        match which {
            1 => {
                self.norm_scratch.clear();
                self.norm_scratch.resize(rope_elems * 2, 0.0);
                let (cos, sin) = self.norm_scratch.split_at_mut(rope_elems);
                build_rope_tables_recurrence(
                    cos,
                    sin,
                    self.max_seq_len,
                    self.config.head_dim,
                    self.config.rope_freq_base,
                );
                self.stage = DenseStage::UploadBaseF32 { which: 2 };
            }
            2 => {
                let cos = &self.norm_scratch[..rope_elems];
                let bytes = unsafe {
                    core::slice::from_raw_parts(cos.as_ptr() as *const u8, cos.len() * 4)
                };
                st.upload_bytes_to_vram(self.rope_cos_va, bytes)?;
                self.stage = DenseStage::UploadBaseF32 { which: 3 };
            }
            _ => {
                let sin = &self.norm_scratch[rope_elems..rope_elems * 2];
                let bytes = unsafe {
                    core::slice::from_raw_parts(sin.as_ptr() as *const u8, sin.len() * 4)
                };
                st.upload_bytes_to_vram(self.rope_sin_va, bytes)?;
                self.norm_scratch = Vec::new();
                self.stage = DenseStage::ZeroKv { off: 0 };
            }
        }
        Ok(())
    }

    pub(super) fn layout_stream_slab(
        &mut self,
        mut w_slab: VramSlab,
        plan: DenseQ8StreamPlan,
    ) -> Result<(), String> {
        let mut items = Vec::with_capacity(plan.layers.len() * 9 + 3);
        self.tok_embd = alloc_q8_len_in_slab(&mut w_slab, plan.token_embd.byte_len)?;
        push_q8_item(&mut items, plan.token_embd, self.tok_embd);

        self.out_norm_va = w_slab.alloc((plan.output_norm.elems * 4) as u64, 256)?;
        push_norm_item(&mut items, plan.output_norm, self.out_norm_va);

        if plan.tied_output {
            self.lm_head = self.tok_embd;
        } else {
            self.lm_head = alloc_q8_len_in_slab(&mut w_slab, plan.output.byte_len)?;
            push_q8_item(&mut items, plan.output, self.lm_head);
        }

        let rope_elems = self.max_seq_len * (self.config.head_dim / 2);
        self.rope_cos_va = w_slab.alloc((rope_elems * 4) as u64, 256)?;
        self.rope_sin_va = w_slab.alloc((rope_elems * 4) as u64, 256)?;

        let mut layers_gpu = Vec::with_capacity(self.n_layers);
        for (li, l) in plan.layers.iter().enumerate() {
            let kv_base = self.kv_slab_va + (li as u64) * 2 * self.kv_layer_bytes;
            let attn_norm = w_slab.alloc((l.attn_norm.elems * 4) as u64, 256)?;
            let q = alloc_q8_len_in_slab(&mut w_slab, l.attn_q.byte_len)?;
            let k = alloc_q8_len_in_slab(&mut w_slab, l.attn_k.byte_len)?;
            let v = alloc_q8_len_in_slab(&mut w_slab, l.attn_v.byte_len)?;
            let o = alloc_q8_len_in_slab(&mut w_slab, l.attn_output.byte_len)?;
            let ffn_norm = w_slab.alloc((l.ffn_norm.elems * 4) as u64, 256)?;
            let gate = alloc_q8_len_in_slab(&mut w_slab, l.ffn_gate.byte_len)?;
            let up = alloc_q8_len_in_slab(&mut w_slab, l.ffn_up.byte_len)?;
            let down = alloc_q8_len_in_slab(&mut w_slab, l.ffn_down.byte_len)?;
            push_norm_item(&mut items, l.attn_norm, attn_norm);
            push_q8_item(&mut items, l.attn_q, q);
            push_q8_item(&mut items, l.attn_k, k);
            push_q8_item(&mut items, l.attn_v, v);
            push_q8_item(&mut items, l.attn_output, o);
            push_norm_item(&mut items, l.ffn_norm, ffn_norm);
            push_q8_item(&mut items, l.ffn_gate, gate);
            push_q8_item(&mut items, l.ffn_up, up);
            push_q8_item(&mut items, l.ffn_down, down);
            layers_gpu.push(LayerGpu {
                attn_norm,
                q,
                k,
                v,
                o,
                ffn_norm,
                gate,
                up,
                down,
                kc: kv_base,
                vc: kv_base + self.kv_layer_bytes,
            });
        }
        items.sort_by_key(|it| it.file_off);
        self.layers_gpu = layers_gpu;
        self.stream_items = items;
        Ok(())
    }

    pub(super) fn step_stream_item(
        &mut self,
        st: &mut ComputeState,
        idx: usize,
        mut blk_done: usize,
        ready_bytes: u64,
    ) -> Result<bool, String> {
        let item = self.stream_items[idx];
        match item.kind {
            StreamItemKind::Norm { dst_va, elems, ty } => {
                let end_off = (item.file_off + item.byte_len) as u64;
                if end_off > ready_bytes {
                    return Ok(false);
                }
                let raw = unsafe {
                    core::slice::from_raw_parts(
                        (self.arena_pa + item.file_off as u64) as *const u8,
                        item.byte_len,
                    )
                };
                if ty == GgmlType::F32 && item.byte_len >= elems * 4 {
                    st.upload_bytes_to_vram(dst_va, &raw[..elems * 4])?;
                } else {
                    dequant_1d_f32_into(ty, elems, raw, &mut self.norm_scratch);
                    let bytes = unsafe {
                        core::slice::from_raw_parts(
                            self.norm_scratch.as_ptr() as *const u8,
                            self.norm_scratch.len() * 4,
                        )
                    };
                    st.upload_bytes_to_vram(dst_va, bytes)?;
                }
                self.stage = if idx + 1 < self.stream_items.len() {
                    DenseStage::UploadStreamItems {
                        idx: idx + 1,
                        blk_done: 0,
                    }
                } else {
                    self.norm_scratch = Vec::new();
                    DenseStage::BuildGraph
                };
                Ok(true)
            }
            StreamItemKind::Q8 { dst } => {
                let total_blks = item.byte_len / 34;
                if blk_done >= total_blks {
                    self.stage = if idx + 1 < self.stream_items.len() {
                        DenseStage::UploadStreamItems {
                            idx: idx + 1,
                            blk_done: 0,
                        }
                    } else {
                        self.norm_scratch = Vec::new();
                        DenseStage::BuildGraph
                    };
                    return Ok(true);
                }
                let start_off = (item.file_off + blk_done * 34) as u64;
                if ready_bytes <= start_off {
                    return Ok(false);
                }
                let avail_blks =
                    ((ready_bytes - start_off) as usize / 34).min(total_blks - blk_done);
                if avail_blks == 0 {
                    return Ok(false);
                }
                if avail_blks < self.chunk_blocks && blk_done + avail_blks < total_blks {
                    return Ok(false);
                }
                let take = avail_blks.min(self.chunk_blocks);
                repack_q8_phys_chunk(
                    st,
                    self.arena_pa + start_off,
                    dst,
                    blk_done,
                    take,
                    self.raw_stage_va,
                    self.arena_pa,
                    self.arena_cap,
                    self.arena_gpu_va,
                )?;
                blk_done += take;
                self.stage = if blk_done >= total_blks {
                    if idx + 1 < self.stream_items.len() {
                        DenseStage::UploadStreamItems {
                            idx: idx + 1,
                            blk_done: 0,
                        }
                    } else {
                        self.norm_scratch = Vec::new();
                        DenseStage::BuildGraph
                    }
                } else {
                    DenseStage::UploadStreamItems { idx, blk_done }
                };
                Ok(true)
            }
        }
    }
}
