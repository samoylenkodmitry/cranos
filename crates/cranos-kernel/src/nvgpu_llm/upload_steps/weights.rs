use alloc::string::String;

use cranos_llm::DenseQ8View;
use cranos_runtime::vram_layout::VRAM_ZERO_SEED_BYTES;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;

use super::super::repack::repack_q8_chunk;
use super::super::upload::{DenseStage, DenseUploadJob, KV_ZERO_STEP_BYTES};

impl DenseUploadJob {
    pub(super) fn step_upload_base_f32(
        &mut self,
        st: &mut ComputeState,
        view: Option<&DenseQ8View<'_>>,
        which: u8,
    ) -> Result<(), String> {
        if self.streaming_mode {
            return self.step_upload_stream_rope(st, which);
        }
        let view =
            view.ok_or_else(|| String::from("dense Q8_0 view missing during base f32 upload"))?;
        let (dst_va, data): (u64, &[f32]) = match which {
            0 => (self.out_norm_va, view.output_norm),
            1 => (self.rope_cos_va, view.rope_cos),
            _ => (self.rope_sin_va, view.rope_sin),
        };
        let bytes =
            unsafe { core::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        st.upload_bytes_to_vram(dst_va, bytes)?;
        self.stage = if which < 2 {
            DenseStage::UploadBaseF32 { which: which + 1 }
        } else {
            DenseStage::ZeroKv { off: 0 }
        };
        Ok(())
    }

    pub(super) fn step_zero_kv(
        &mut self,
        st: &mut ComputeState,
        mut off: usize,
    ) -> Result<(), String> {
        let next_after_kv = if self.streaming_mode {
            DenseStage::UploadStreamItems {
                idx: 0,
                blk_done: 0,
            }
        } else {
            DenseStage::UploadBase {
                which: 0,
                blk_done: 0,
            }
        };
        if off >= self.kv_total_bytes {
            self.kv_done_ms = (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
            self.stage = next_after_kv;
            return Ok(());
        }
        let zero_step = if self.streaming_mode {
            (KV_ZERO_STEP_BYTES / 2).max(VRAM_ZERO_SEED_BYTES)
        } else {
            KV_ZERO_STEP_BYTES
        };
        off = st.step_zero_vram_range(self.kv_slab_va, self.kv_total_bytes, off, zero_step)?;
        self.stage = if off >= self.kv_total_bytes {
            self.kv_done_ms = (cpu::now_nanos().saturating_sub(self.t0) / 1_000_000) as u32;
            next_after_kv
        } else {
            DenseStage::ZeroKv { off }
        };
        Ok(())
    }

    pub(super) fn step_upload_base_q8(
        &mut self,
        st: &mut ComputeState,
        view: Option<&DenseQ8View<'_>>,
        which: u8,
        mut blk_done: usize,
    ) -> Result<(), String> {
        let view =
            view.ok_or_else(|| String::from("dense Q8_0 view missing during base upload"))?;
        let (raw, mat) = match which {
            0 => (view.token_embd, self.tok_embd),
            _ => (view.output, self.lm_head),
        };
        let total_blks = raw.len() / 34;
        if blk_done < total_blks {
            let take = (total_blks - blk_done).min(self.chunk_blocks);
            repack_q8_chunk(
                st,
                raw,
                mat,
                blk_done,
                take,
                self.raw_stage_va,
                self.arena_pa,
                self.arena_cap,
                self.arena_gpu_va,
            )?;
            blk_done += take;
        }
        if blk_done >= total_blks {
            self.stage = if which == 0 {
                DenseStage::UploadBase {
                    which: 1,
                    blk_done: 0,
                }
            } else {
                DenseStage::UploadLayer {
                    li: 0,
                    which: 0,
                    blk_done: 0,
                }
            };
        } else {
            self.stage = DenseStage::UploadBase { which, blk_done };
        }
        Ok(())
    }

    pub(super) fn step_upload_layer(
        &mut self,
        st: &mut ComputeState,
        view: Option<&DenseQ8View<'_>>,
        li: usize,
        which: u8,
        mut blk_done: usize,
    ) -> Result<(), String> {
        if li >= self.n_layers {
            self.stage = DenseStage::BuildGraph;
            return Ok(());
        }
        let view =
            view.ok_or_else(|| String::from("dense Q8_0 view missing during layer upload"))?;
        let l = &view.layers[li];
        let lg = self.layers_gpu[li];
        if which == 0 && blk_done == 0 {
            let an = unsafe {
                core::slice::from_raw_parts(
                    l.attn_norm.as_ptr() as *const u8,
                    l.attn_norm.len() * 4,
                )
            };
            st.upload_bytes_to_vram(lg.attn_norm, an)?;
            let fnm = unsafe {
                core::slice::from_raw_parts(l.ffn_norm.as_ptr() as *const u8, l.ffn_norm.len() * 4)
            };
            st.upload_bytes_to_vram(lg.ffn_norm, fnm)?;
        }
        let (raw, mat) = match which {
            0 => (l.attn_q, lg.q),
            1 => (l.attn_k, lg.k),
            2 => (l.attn_v, lg.v),
            3 => (l.attn_output, lg.o),
            4 => (l.ffn_gate, lg.gate),
            5 => (l.ffn_up, lg.up),
            _ => (l.ffn_down, lg.down),
        };
        let total_blks = raw.len() / 34;
        if blk_done < total_blks {
            let take = (total_blks - blk_done).min(self.chunk_blocks);
            repack_q8_chunk(
                st,
                raw,
                mat,
                blk_done,
                take,
                self.raw_stage_va,
                self.arena_pa,
                self.arena_cap,
                self.arena_gpu_va,
            )?;
            blk_done += take;
        }
        if blk_done >= total_blks {
            self.stage = if which < 6 {
                DenseStage::UploadLayer {
                    li,
                    which: which + 1,
                    blk_done: 0,
                }
            } else if li + 1 < self.n_layers {
                DenseStage::UploadLayer {
                    li: li + 1,
                    which: 0,
                    blk_done: 0,
                }
            } else {
                DenseStage::BuildGraph
            };
        } else {
            self.stage = DenseStage::UploadLayer {
                li,
                which,
                blk_done,
            };
        }
        Ok(())
    }
}
