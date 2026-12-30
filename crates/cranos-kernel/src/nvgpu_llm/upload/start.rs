use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::Model;
use cranos_llm::stream_plan::DenseQ8StreamPlan;

use crate::{cpu, kprintln, mem};

use super::super::repack::{align256, f32_slab_bytes, q8_slab_bytes, q8_slab_bytes_len};
use super::super::{Q8MatGpu, SLOT_STRIDE};
use super::types::{DenseStage, DenseUploadConfig, DenseUploadJob};

fn compute_act_and_graph_bytes(c: &DenseUploadConfig, n_layers: usize) -> (u64, usize) {
    let dim = c.embed_dim;
    let ffn = c.ffn_dim;
    let nh = c.n_heads;
    let nkvh = c.n_kv_heads;
    let hd = c.head_dim;
    let kv_dim = nkvh * hd;
    let vocab = c.vocab_size;
    let max_act = dim.max(ffn);
    let total_slots = 1 + n_layers * 13 + 3;
    let graph_bytes = total_slots * SLOT_STRIDE;
    let act_bytes = align256((dim * 4) as u64)
        + align256((nh * hd * 4) as u64) * 2
        + align256((kv_dim * 4) as u64) * 2
        + align256((ffn * 4) as u64) * 2
        + align256(max_act as u64)
        + align256(((max_act / 32) * 4) as u64)
        + align256((vocab * 4) as u64)
        + align256(graph_bytes as u64)
        + (1 << 20);
    (act_bytes, graph_bytes)
}

fn arena_window_range() -> (u64, u64) {
    if let Some(w) = mem::model_weights_window() {
        (w.hpa(), w.bytes())
    } else {
        let (p, cap) = mem::model_arena_cap_range();
        (p, cap as u64)
    }
}

impl DenseUploadJob {
    fn new_common(
        config: DenseUploadConfig,
        n_layers: usize,
        w_bytes: u64,
        streaming_mode: bool,
        stream_plan: Option<DenseQ8StreamPlan>,
    ) -> Box<Self> {
        let kv_dim = config.n_kv_heads * config.head_dim;
        let max_seq = config.requested_max_seq;
        let kv_layer_bytes = align256((max_seq * kv_dim * 2) as u64);
        let kv_total_bytes = ((n_layers as u64) * 2 * kv_layer_bytes) as usize;
        let (act_bytes, graph_bytes) = compute_act_and_graph_bytes(&config, n_layers);
        let (arena_pa, arena_cap) = arena_window_range();
        let zero_mat = Q8MatGpu { qs_va: 0, ds_va: 0 };
        Box::new(Self {
            t0: cpu::now_nanos(),
            config,
            n_layers,
            max_seq_len: max_seq,
            arena_pa,
            arena_cap,
            arena_gpu_va: 0,
            w_bytes,
            kv_layer_bytes,
            kv_total_bytes,
            act_bytes,
            raw_stage_va: 0,
            chunk_blocks: 1,
            w_slab: None,
            kv_slab_va: 0,
            tok_embd: zero_mat,
            out_norm_va: 0,
            lm_head: zero_mat,
            rope_cos_va: 0,
            rope_sin_va: 0,
            layers_gpu: Vec::with_capacity(n_layers),
            streaming_mode,
            stream_plan,
            stream_items: Vec::new(),
            norm_scratch: Vec::new(),
            x_va: 0,
            q_va: 0,
            k_va: 0,
            v_va: 0,
            aout_va: 0,
            gate_va: 0,
            up_va: 0,
            act_qs_va: 0,
            act_ds_va: 0,
            logits_va: 0,
            argmax_sys: None,
            graph_sys: None,
            graph_vram_va: 0,
            graph_bytes,
            built_llm: None,
            stage: DenseStage::ResetArena,
            waiting_card_rpc: false,
            boosted: false,
            allocated: false,
            finished: false,
            max_substep_us: 0,
            max_substep: "none",
            map_done_ms: 0,
            alloc_done_ms: 0,
            kv_done_ms: 0,
        })
    }

    #[inline(never)]
    pub(super) fn start(model: &Model<'_>) -> Result<Option<Box<Self>>, String> {
        let Some(view) = model.dense_q8_view() else {
            kprintln!(
                "[nvgpu-llm] '{}' ({}) is not pure-Q8_0 head_dim=128; staying on CPU",
                model.config.name,
                model.config.arch
            );
            return Ok(None);
        };
        let c = &model.config;
        let n_layers = view.layers.len();
        let mut w_bytes = f32_slab_bytes(view.output_norm.len())
            + f32_slab_bytes(view.rope_cos.len())
            + f32_slab_bytes(view.rope_sin.len())
            + q8_slab_bytes(view.token_embd)?
            + q8_slab_bytes(view.output)?;
        for l in &view.layers {
            w_bytes += f32_slab_bytes(l.attn_norm.len())
                + f32_slab_bytes(l.ffn_norm.len())
                + q8_slab_bytes(l.attn_q)?
                + q8_slab_bytes(l.attn_k)?
                + q8_slab_bytes(l.attn_v)?
                + q8_slab_bytes(l.attn_output)?
                + q8_slab_bytes(l.ffn_gate)?
                + q8_slab_bytes(l.ffn_up)?
                + q8_slab_bytes(l.ffn_down)?;
        }
        w_bytes += 2 << 20;

        let config = DenseUploadConfig {
            name: c.name.clone(),
            embed_dim: c.embed_dim,
            ffn_dim: c.ffn_dim,
            n_heads: c.n_heads,
            n_kv_heads: c.n_kv_heads,
            head_dim: c.head_dim,
            vocab_size: c.vocab_size,
            requested_max_seq: c.max_seq_len,
            rms_norm_eps: c.rms_norm_eps,
            rope_freq_base: c.rope_freq_base,
            rope_neox: c.rope_neox,
        };
        Ok(Some(Self::new_common(
            config, n_layers, w_bytes, false, None,
        )))
    }

    #[inline(never)]
    pub(super) fn start_streaming(plan: DenseQ8StreamPlan) -> Result<Box<Self>, String> {
        let n_layers = plan.layers.len();
        let rope_elems = plan.max_seq_len.saturating_mul(plan.head_dim / 2);
        let mut w_bytes = f32_slab_bytes(plan.output_norm.elems)
            + f32_slab_bytes(rope_elems) * 2
            + q8_slab_bytes_len(plan.token_embd.byte_len)?;
        if !plan.tied_output {
            w_bytes += q8_slab_bytes_len(plan.output.byte_len)?;
        }
        for l in &plan.layers {
            w_bytes += f32_slab_bytes(l.attn_norm.elems)
                + f32_slab_bytes(l.ffn_norm.elems)
                + q8_slab_bytes_len(l.attn_q.byte_len)?
                + q8_slab_bytes_len(l.attn_k.byte_len)?
                + q8_slab_bytes_len(l.attn_v.byte_len)?
                + q8_slab_bytes_len(l.attn_output.byte_len)?
                + q8_slab_bytes_len(l.ffn_gate.byte_len)?
                + q8_slab_bytes_len(l.ffn_up.byte_len)?
                + q8_slab_bytes_len(l.ffn_down.byte_len)?;
        }
        w_bytes += 2 << 20;

        let config = DenseUploadConfig {
            name: plan.name.clone(),
            embed_dim: plan.embed_dim,
            ffn_dim: plan.ffn_dim,
            n_heads: plan.n_heads,
            n_kv_heads: plan.n_kv_heads,
            head_dim: plan.head_dim,
            vocab_size: plan.vocab_size,
            requested_max_seq: plan.max_seq_len,
            rms_norm_eps: plan.rms_norm_eps,
            rope_freq_base: plan.rope_freq_base,
            rope_neox: plan.rope_neox,
        };
        Ok(Self::new_common(
            config,
            n_layers,
            w_bytes,
            true,
            Some(plan),
        ))
    }
}
