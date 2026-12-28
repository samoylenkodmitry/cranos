use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::Model;

use super::forward;
use super::repack::{wr_f32_le, wr32_le, wr64_le};
use super::upload::DenseUploadJob;
use super::{NvGpuLlm, Q8MatGpu, SLOT_STRIDE};
use crate::cpu;
use crate::kprintln;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{ComputeState, QmdV203, init_cbuf0_header};
use crate::nvgpu_kernels::{self, NvKernelBlob};

struct GraphBuilder<'a> {
    base_va: u64,
    sys: &'a GpuSysBuf,
    count: usize,
    cap: usize,
    pending_qmd: Option<(usize, QmdV203)>,
    err: Option<String>,
}

impl<'a> GraphBuilder<'a> {
    fn push(
        &mut self,
        kern: &NvKernelBlob,
        prog_va: u64,
        grid_x: u32,
        block_x: u32,
        params: &[u8],
    ) -> usize {
        let idx = self.count;
        assert!(idx < self.cap, "QMD graph capacity exceeded");
        self.count += 1;

        let slot_off = idx * SLOT_STRIDE;
        let qmd_va = self.base_va + slot_off as u64;
        let cbuf_va = qmd_va + 256;

        // Flush previous QMD once with `dependent` already linked (zero 256B RMWs during build).
        if let Some((prev_off, mut prev_qmd)) = self.pending_qmd.take() {
            prev_qmd.set_dependent(qmd_va);
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(prev_off, &prev_qmd.bytes)
            {
                self.err = Some(e);
            }
        }

        let mut cbuf = [0u8; 512];
        init_cbuf0_header(&mut cbuf, grid_x, block_x);
        let poff = kern.param_off as usize;
        cbuf[poff..poff + params.len()].copy_from_slice(params);
        if self.err.is_none()
            && let Err(e) = self.sys.write_bytes(slot_off + 256, &cbuf)
        {
            self.err = Some(e);
        }

        let qmd = QmdV203::build_kernel(kern, prog_va, cbuf_va, grid_x, block_x);
        self.pending_qmd = Some((slot_off, qmd));
        idx
    }

    fn finish(mut self, tail_sem_va: u64) -> Result<usize, String> {
        if let Some((last_off, mut last_qmd)) = self.pending_qmd.take() {
            last_qmd.set_release0(tail_sem_va, 0);
            if self.err.is_none()
                && let Err(e) = self.sys.write_bytes(last_off, &last_qmd.bytes)
            {
                self.err = Some(e);
            }
        }
        match self.err {
            Some(e) => Err(e),
            None => Ok(self.count),
        }
    }

    fn param_byte_off(&self, slot: usize, param_rel_off: usize) -> usize {
        slot * SLOT_STRIDE + 256 + 0x160 + param_rel_off
    }
}

trait SqrtApprox {
    fn sqrt_approx(self) -> f32;
}

impl SqrtApprox for f32 {
    fn sqrt_approx(self) -> f32 {
        // Exact IEEE sqrt for head_dim=128 without libm.
        let mut x = self * 0.5;
        for _ in 0..8 {
            x = 0.5 * (x + self / x);
        }
        x
    }
}

impl DenseUploadJob {
    #[inline(never)]
    pub(super) fn finish_graph(
        &mut self,
        st: &mut ComputeState,
        model: &Model<'_>,
    ) -> Result<Box<NvGpuLlm>, String> {
        let c = &model.config;
        let dim = c.embed_dim;
        let ffn = c.ffn_dim;
        let nh = c.n_heads;
        let nkvh = c.n_kv_heads;
        let hd = c.head_dim;
        let kv_dim = nkvh * hd;
        let vocab = c.vocab_size;
        let max_seq = self.max_seq_len;
        let n_layers = self.n_layers;
        let nb_dim = (dim / 32) as u32;
        let nb_ffn = (ffn / 32) as u32;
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
        let mut gb = GraphBuilder {
            base_va: self.graph_vram_va,
            sys: &graph_sys,
            count: 0,
            cap: total_slots,
            pending_qmd: None,
            err: None,
        };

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

        let attn_scale = 1.0f32 / (128.0f32).sqrt_approx();
        let rope_pairs = ((nh + nkvh) * (hd / 2)) as u32;
        let rope_neox = if c.rope_neox { 1u32 } else { 0u32 };
        let act_qs_va = self.act_qs_va;
        let act_ds_va = self.act_ds_va;

        let push_mv = |gb: &mut GraphBuilder,
                       m: Q8MatGpu,
                       out_va: u64,
                       rows: usize,
                       nb: u32,
                       add_res: u32|
         -> usize {
            let mut mp = [0u8; 52];
            wr64_le(&mut mp, 0, m.qs_va);
            wr64_le(&mut mp, 8, m.ds_va);
            wr64_le(&mut mp, 16, act_qs_va);
            wr64_le(&mut mp, 24, act_ds_va);
            wr64_le(&mut mp, 32, out_va);
            wr32_le(&mut mp, 40, rows as u32);
            wr32_le(&mut mp, 44, nb);
            wr32_le(&mut mp, 48, add_res);
            gb.push(
                &nvgpu_kernels::K_MATVEC_Q8_0_DP4A,
                ks.matvec_q8_0_dp4a,
                (rows as u32).div_ceil(4),
                128,
                &mp,
            )
        };

        for lg in &self.layers_gpu {
            let mut rp = [0u8; 40];
            wr64_le(&mut rp, 0, self.x_va);
            wr64_le(&mut rp, 8, lg.attn_norm);
            wr64_le(&mut rp, 16, act_qs_va);
            wr64_le(&mut rp, 24, act_ds_va);
            wr32_le(&mut rp, 32, dim as u32);
            wr_f32_le(&mut rp, 36, c.rms_norm_eps);
            gb.push(
                &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
                ks.rms_norm_quant_q8_0,
                1,
                256,
                &rp,
            );

            push_mv(&mut gb, lg.q, self.q_va, nh * hd, nb_dim, 0);
            push_mv(&mut gb, lg.k, self.k_va, kv_dim, nb_dim, 0);
            push_mv(&mut gb, lg.v, self.v_va, kv_dim, nb_dim, 0);

            let mut kp = [0u8; 76];
            wr64_le(&mut kp, 0, self.q_va);
            wr64_le(&mut kp, 8, self.k_va);
            wr64_le(&mut kp, 16, self.v_va);
            wr64_le(&mut kp, 24, lg.kc);
            wr64_le(&mut kp, 32, lg.vc);
            wr64_le(&mut kp, 40, self.rope_cos_va);
            wr64_le(&mut kp, 48, self.rope_sin_va);
            wr32_le(&mut kp, 56, nh as u32);
            wr32_le(&mut kp, 60, nkvh as u32);
            wr32_le(&mut kp, 64, hd as u32);
            wr32_le(&mut kp, 68, 0);
            wr32_le(&mut kp, 72, rope_neox);
            let rs = gb.push(
                &nvgpu_kernels::K_ROPE_KV_STORE_F16,
                ks.rope_kv_store_f16,
                rope_pairs.div_ceil(128),
                128,
                &kp,
            );
            rope_pos_offs.push(gb.param_byte_off(rs, 68));

            let mut ap = [0u8; 48];
            wr64_le(&mut ap, 0, self.q_va);
            wr64_le(&mut ap, 8, lg.kc);
            wr64_le(&mut ap, 16, lg.vc);
            wr64_le(&mut ap, 24, self.aout_va);
            wr32_le(&mut ap, 32, (nh / nkvh) as u32);
            wr32_le(&mut ap, 36, kv_dim as u32);
            wr32_le(&mut ap, 40, 1);
            wr_f32_le(&mut ap, 44, attn_scale);
            let aslot = gb.push(
                &nvgpu_kernels::K_GQA_ATTN_F16_HD128,
                ks.gqa_attn_f16_hd128,
                nh as u32,
                1024,
                &ap,
            );
            attn_seq_offs.push(gb.param_byte_off(aslot, 40));

            let mut qp = [0u8; 28];
            wr64_le(&mut qp, 0, self.aout_va);
            wr64_le(&mut qp, 8, act_qs_va);
            wr64_le(&mut qp, 16, act_ds_va);
            wr32_le(&mut qp, 24, ((nh * hd) / 32) as u32);
            gb.push(
                &nvgpu_kernels::K_QUANT_F32_TO_Q8_0,
                ks.quant_f32_to_q8_0,
                (((nh * hd) / 32) as u32).div_ceil(4),
                128,
                &qp,
            );

            push_mv(&mut gb, lg.o, self.x_va, dim, ((nh * hd) / 32) as u32, 1);

            wr64_le(&mut rp, 8, lg.ffn_norm);
            gb.push(
                &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
                ks.rms_norm_quant_q8_0,
                1,
                256,
                &rp,
            );

            push_mv(&mut gb, lg.gate, self.gate_va, ffn, nb_dim, 0);
            push_mv(&mut gb, lg.up, self.up_va, ffn, nb_dim, 0);

            let mut sp = [0u8; 36];
            wr64_le(&mut sp, 0, self.gate_va);
            wr64_le(&mut sp, 8, self.up_va);
            wr64_le(&mut sp, 16, act_qs_va);
            wr64_le(&mut sp, 24, act_ds_va);
            wr32_le(&mut sp, 32, nb_ffn);
            gb.push(
                &nvgpu_kernels::K_SWIGLU_QUANT_Q8_0,
                ks.swiglu_quant_q8_0,
                nb_ffn.div_ceil(4),
                128,
                &sp,
            );

            last_layer_down_slot = push_mv(&mut gb, lg.down, self.x_va, dim, nb_ffn, 1);
        }

        let mut onp = [0u8; 40];
        wr64_le(&mut onp, 0, self.x_va);
        wr64_le(&mut onp, 8, self.out_norm_va);
        wr64_le(&mut onp, 16, act_qs_va);
        wr64_le(&mut onp, 24, act_ds_va);
        wr32_le(&mut onp, 32, dim as u32);
        wr_f32_le(&mut onp, 36, c.rms_norm_eps);
        let output_norm_slot = gb.push(
            &nvgpu_kernels::K_RMS_NORM_QUANT_Q8_0,
            ks.rms_norm_quant_q8_0,
            1,
            256,
            &onp,
        );
        push_mv(&mut gb, self.lm_head, self.logits_va, vocab, nb_dim, 0);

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
