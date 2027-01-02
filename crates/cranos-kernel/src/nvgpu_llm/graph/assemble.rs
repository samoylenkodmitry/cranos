use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::NvGpuLlm;
use super::super::forward;
use super::super::repack::{wr_f32_le, wr32_le, wr64_le};
use super::super::upload::DenseUploadJob;
use super::builder::{GraphBuilder, MatVecCtx};
use super::layer::{LayerGraphCtx, push_layer};
use crate::cpu;
use crate::kprintln;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_kernels;

impl DenseUploadJob {
    #[inline(never)]
    pub(in super::super) fn finish_graph(
        &mut self,
        st: &mut ComputeState,
    ) -> Result<Box<NvGpuLlm>, String> {
        let dim = self.config.embed_dim;
        let vocab = self.config.vocab_size;
        let rms_norm_eps = self.config.rms_norm_eps;
        let max_seq = self.max_seq_len;
        let n_layers = self.n_layers;
        let nb_dim = (dim / 32) as u32;
        let total_slots = 1 + n_layers * 13 + 3;

        let graph_sys = self
            .graph_sys
            .take()
            .ok_or_else(|| String::from("dense upload missing graph_sys"))?;
        let argmax_sys = self
            .argmax_sys
            .take()
            .ok_or_else(|| String::from("dense upload missing argmax_sys"))?;
        let argmax_sys_va = argmax_sys.gpu_va();

        let ks = st.kernels;
        let mv = MatVecCtx {
            prog_va: ks.matvec_q8_0_dp4a,
            act_qs_va: self.act_qs_va,
            act_ds_va: self.act_ds_va,
        };
        let layer_ctx = LayerGraphCtx::from_job(self, ks, mv);
        let mut gb = GraphBuilder::new(self.graph_vram_va, &graph_sys, total_slots);

        let mut ep = [0u8; 32];
        wr64_le(&mut ep, 0, self.tok_embd.qs_va);
        wr64_le(&mut ep, 8, self.tok_embd.ds_va);
        wr64_le(&mut ep, 16, self.x_va);
        wr32_le(&mut ep, 24, 0);
        wr32_le(&mut ep, 28, dim as u32);
        let emb_slot = gb.push(
            &nvgpu_kernels::K_EMBED_Q8_0_F32,
            ks.embed_q8_0_f32,
            (dim as u32).div_ceil(128),
            128,
            &ep,
        );
        let tok_patch_off = gb.param_byte_off(emb_slot, 24);

        let mut rope_pos_offs = Vec::with_capacity(n_layers);
        let mut attn_seq_offs = Vec::with_capacity(n_layers);
        let mut last_layer_down_slot = 0usize;

        for lg in &self.layers_gpu {
            let slots = push_layer(&mut gb, &layer_ctx, lg);
            rope_pos_offs.push(slots.rope_pos_off);
            attn_seq_offs.push(slots.attn_seq_off);
            last_layer_down_slot = slots.down_slot;
        }

        let mut onp = [0u8; 40];
        wr64_le(&mut onp, 0, self.x_va);
        wr64_le(&mut onp, 8, self.out_norm_va);
        wr64_le(&mut onp, 16, mv.act_qs_va);
        wr64_le(&mut onp, 24, mv.act_ds_va);
        wr32_le(&mut onp, 32, dim as u32);
        wr_f32_le(&mut onp, 36, rms_norm_eps);
        let output_norm_slot = gb.push(
            &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
            ks.rms_norm_quant_q8_0,
            1,
            256,
            &onp,
        );
        gb.push_matvec(&mv, self.lm_head, self.logits_va, vocab, nb_dim, 0);

        let mut amp = [0u8; 20];
        wr64_le(&mut amp, 0, self.logits_va);
        wr64_le(&mut amp, 8, argmax_sys_va);
        wr32_le(&mut amp, 16, vocab as u32);
        let argmax_slot = gb.push(&nvgpu_kernels::K_ARGMAX_F32, ks.argmax_f32, 1, 256, &amp);
        let qmd_count = gb.finish(st.model_sem_va())?;

        graph_sys.flush(0, self.graph_bytes);
        st.dma_copy_sync(self.graph_vram_va, graph_sys.gpu_va(), self.graph_bytes)?;
        let upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
        let vram_used_mib = st.vram_used_mib();
        kprintln!(
            "[nvgpu-llm] built {} chained QMDs in VRAM ({} ms so far)",
            qmd_count,
            upload_ms,
        );

        Ok(Box::new(NvGpuLlm {
            n_layers,
            vocab_size: vocab,
            max_seq_len: max_seq,
            upload_ms,
            vram_used_mib,
            graph_sys,
            graph_vram_va: self.graph_vram_va,
            last_layer_down_slot,
            output_norm_slot,
            argmax_slot,
            tok_patch_off,
            rope_pos_offs,
            attn_seq_offs,
            tail_with_logits: true,
            down_release_armed: false,
            patch_copies: Vec::with_capacity(n_layers * 2 + 4),
            forward: forward::Forward::default(),
            logits_va: self.logits_va,
            argmax_sys,
        }))
    }
}
