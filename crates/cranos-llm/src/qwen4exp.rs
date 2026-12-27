use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufFile};
use crate::math::{
    add_in_place, apply_rope_in_place, axpy_f32_slice, build_rope_tables_recurrence,
    exp_sub_sum_in_place, f16_to_f32, f32_exp, f32_sqrt, rms_norm_in_place, rms_norm_slice,
    scale_in_place, sigmoid, sigmoid_mul_in_place, silu, silu_fast, silu_in_place,
    silu_mul_in_place, softmax_in_place, softplus, sum_sq_slice,
};
use crate::model::{ParallelRunner, matmul_f32_batch_ptr};
use crate::quant::{
    QuantInput, SimdCaps, axpy_f16_vec_group4, dequantize_row, dot_f16_vec_group4, dot_f32_vec,
    f32_to_f16_slice, matmul_batch_row_range, matmul_batch_row_range_ptr, matvec_row_range,
    needs_q8_0, needs_q8_k,
};

#[derive(Clone, Copy, Debug)]
pub struct Qwen4Mat<'a> {
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub data: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
pub struct Qwen4Exp3d<'a> {
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub n_experts: usize,
    pub expert_bytes: usize,
    pub data: &'a [u8],
}

impl<'a> Qwen4Exp3d<'a> {
    #[inline]
    pub fn expert_slice(&self, e: usize) -> &'a [u8] {
        let off = e * self.expert_bytes;
        &self.data[off..off + self.expert_bytes]
    }
}

#[derive(Clone, Debug)]
pub struct Qwen4ExpConfig {
    pub arch: String,
    pub name: String,
    pub n_layers: usize,
    pub embed_dim: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub hc_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub idx_n_heads: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub idx_kpool: usize,
    pub ssm_d_conv: usize,
    pub ssm_d_state: usize,
    pub ssm_n_k_heads: usize,
    pub ssm_n_v_heads: usize,
    pub ssm_d_inner: usize,
    pub ssm_conv_dim: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub ff_exp: usize,
    pub ff_shexp: usize,
    pub expert_weights_scale: f32,
    pub is_recr: Vec<bool>,
    pub n_recr_layers: usize,
    pub n_attn_layers: usize,
    pub ple_layer: Option<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_n_heads: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token_id: u32,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub total_weight_bytes: u64,
}

pub struct Qwen4HcWeights<'a> {
    pub norm: Vec<f32>,
    pub down_inject: Option<Qwen4Mat<'a>>,
    pub down: Option<Qwen4Mat<'a>>,
    pub inject: Option<Qwen4Mat<'a>>,
    pub up: Qwen4Mat<'a>,
}

pub struct Qwen4PleWeights<'a> {
    pub key: Qwen4Mat<'a>,
    pub value: Qwen4Mat<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv1d: Vec<f32>, // [hc_dim * ple_conv_kernel]
}

pub struct Qwen4DeltaNetWeights<'a> {
    pub qkv_gate: Option<Qwen4Mat<'a>>,
    pub qkv: Option<Qwen4Mat<'a>>,
    pub gate: Option<Qwen4Mat<'a>>,
    pub beta_alpha: Option<Qwen4Mat<'a>>,
    pub beta: Option<Qwen4Mat<'a>>,
    pub alpha: Option<Qwen4Mat<'a>>,
    pub conv1d: Vec<f32>,  // [ssm_conv_dim * ssm_d_conv]
    pub dt_bias: Vec<f32>, // [ssm_n_v_heads]
    pub ssm_a: Vec<f32>,   // [ssm_n_v_heads]
    pub ssm_norm: Vec<f32>,
    pub ssm_out: Qwen4Mat<'a>,
}

pub struct Qwen4QsaWeights<'a> {
    pub wq: Qwen4Mat<'a>,
    pub wk: Qwen4Mat<'a>,
    pub wv: Qwen4Mat<'a>,
    pub wo: Qwen4Mat<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub idx_q_proj: Option<Qwen4Mat<'a>>,
    pub idx_k_proj: Option<Qwen4Mat<'a>>,
    pub idx_q_norm: Vec<f32>,
    pub idx_k_norm: Vec<f32>,
    pub compress_ratio: usize,
}

pub enum Qwen4Mixer<'a> {
    DeltaNet(Qwen4DeltaNetWeights<'a>),
    Qsa(Qwen4QsaWeights<'a>),
}

pub struct Qwen4Layer<'a> {
    pub hc_attn: Qwen4HcWeights<'a>,
    pub hc_ffn: Qwen4HcWeights<'a>,
    pub ple: Option<Qwen4PleWeights<'a>>,
    pub mixer: Qwen4Mixer<'a>,
    pub recr_slot: usize,
    pub attn_slot: usize,
    pub ffn_gate_inp: Qwen4Mat<'a>,
    pub ffn_gate_exps: Qwen4Exp3d<'a>,
    pub ffn_up_exps: Qwen4Exp3d<'a>,
    pub ffn_down_exps: Qwen4Exp3d<'a>,
    pub ffn_gate_inp_shexp: Option<Vec<f32>>,
    pub ffn_gate_shexp: Option<Qwen4Mat<'a>>,
    pub ffn_up_shexp: Option<Qwen4Mat<'a>>,
    pub ffn_down_shexp: Option<Qwen4Mat<'a>>,
}

pub struct Qwen4MtpWeights<'a> {
    pub layer: Qwen4Layer<'a>,
    pub eh_proj: Qwen4Mat<'a>,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub hc_head: Qwen4HcWeights<'a>,
}

pub struct Qwen4ExpModel<'a> {
    pub config: Qwen4ExpConfig,
    pub caps: SimdCaps,
    pub token_embd: Qwen4Mat<'a>,
    pub per_layer_embd: Option<Qwen4Mat<'a>>,
    pub per_layer_embd_scale: f32,
    pub output_hc: Qwen4HcWeights<'a>,
    pub output: Qwen4Mat<'a>,
    pub layers: Vec<Qwen4Layer<'a>>,
    pub mtp: Option<Qwen4MtpWeights<'a>>,
    pub rope_cos: Vec<f32>, // [max_seq_len * (rope_dim / 2)]
    pub rope_sin: Vec<f32>,
}

/// Reusable per-slot scratch for parallel CPU MoE expert evaluation (shared with hybrid GPU path).
pub struct Qwen4MoeScratch {
    pub cur_q: QuantInput,
    pub gates: Vec<f32>, // [n_used * ff_exp]
    pub ups: Vec<f32>,   // [n_used * ff_exp]
    pub outs: Vec<f32>,  // [n_used * embed_dim]
    pub slot_qs: Vec<QuantInput>,
}

impl Qwen4MoeScratch {
    pub fn new(embed_dim: usize, ff_exp: usize, n_used: usize) -> Self {
        Self::new_for_types(embed_dim, ff_exp, n_used, true, true, true, true)
    }

    fn new_for_types(
        embed_dim: usize,
        ff_exp: usize,
        n_used: usize,
        cur_q8_0: bool,
        cur_q8_k: bool,
        down_q8_0: bool,
        down_q8_k: bool,
    ) -> Self {
        let mut slot_qs = Vec::with_capacity(n_used);
        let d0 = if down_q8_0 { ff_exp } else { 0 };
        let dk = if down_q8_k { ff_exp } else { 0 };
        for _ in 0..n_used {
            slot_qs.push(QuantInput::with_capacities(d0, dk));
        }
        Self {
            cur_q: QuantInput::with_capacities(
                if cur_q8_0 { embed_dim } else { 0 },
                if cur_q8_k { embed_dim } else { 0 },
            ),
            gates: vec![0.0; n_used * ff_exp],
            ups: vec![0.0; n_used * ff_exp],
            outs: vec![0.0; n_used * embed_dim],
            slot_qs,
        }
    }
}

#[derive(Clone, Copy)]
struct Qwen4ScratchDims {
    hc_dim: usize,
    embed_dim: usize,
    hc_low_rank: usize,
    hc_count: usize,
    ple_emb_len: usize,
    phase_base: usize,
    ssm_conv_dim: usize,
    ssm_d_inner: usize,
    ssm_n_v_heads: usize,
    q_dim: usize,
    kv_dim: usize,
    idx_k_len: usize,
    idx_q_len: usize,
    n_experts: usize,
    ff_shexp: usize,
    shexp_out_len: usize,
    mtp_eh_len: usize,
}

struct Qwen4PrefixSlices<'a> {
    res_hc: &'a mut [f32],
    cur: &'a mut [f32],
    block_out: &'a mut [f32],
    ple_emb: &'a mut [f32],
    phase: &'a mut [f32],
}

struct Qwen4PlePhase<'a> {
    ple_key: &'a mut [f32],
    ple_val: &'a mut [f32],
    ple_gated: &'a mut [f32],
    ple_normed: &'a mut [f32],
    ple_qnorm: &'a mut [f32],
}

struct Qwen4DeltaNetPhase<'a> {
    qkv_buf: &'a mut [f32],
    z_buf: &'a mut [f32],
    ba_buf: &'a mut [f32],
    conv_out: &'a mut [f32],
    ssm_out: &'a mut [f32],
}

impl Qwen4ScratchDims {
    #[inline]
    fn split_prefix<'a>(&self, scratch: &'a mut [f32]) -> Qwen4PrefixSlices<'a> {
        let (prefix, phase) = scratch.split_at_mut(self.phase_base);
        let (res_hc, rest) = prefix.split_at_mut(self.hc_dim);
        let (cur, rest) = rest.split_at_mut(self.embed_dim);
        let (block_out, ple_emb) = rest.split_at_mut(self.embed_dim);
        Qwen4PrefixSlices {
            res_hc,
            cur,
            block_out,
            ple_emb: &mut ple_emb[..self.ple_emb_len],
            phase,
        }
    }

    #[inline]
    fn split_hc<'a>(&self, phase: &'a mut [f32]) -> (&'a mut [f32], &'a mut [f32], &'a mut [f32]) {
        let (hc_xn, rest) = phase.split_at_mut(self.hc_dim);
        let (hc_lo_inj, rest) = rest.split_at_mut(self.hc_low_rank + self.hc_count);
        let (hc_gate, _) = rest.split_at_mut(self.hc_dim);
        (hc_xn, hc_lo_inj, hc_gate)
    }

    #[inline]
    fn split_ple<'a>(&self, phase: &'a mut [f32]) -> Qwen4PlePhase<'a> {
        let (ple_key, rest) = phase.split_at_mut(self.hc_dim);
        let (ple_val, rest) = rest.split_at_mut(self.embed_dim);
        let (ple_gated, rest) = rest.split_at_mut(self.hc_dim);
        let (ple_normed, rest) = rest.split_at_mut(self.hc_dim);
        let (ple_qnorm, _) = rest.split_at_mut(self.embed_dim);
        Qwen4PlePhase {
            ple_key,
            ple_val,
            ple_gated,
            ple_normed,
            ple_qnorm,
        }
    }

    #[inline]
    fn split_deltanet<'a>(&self, phase: &'a mut [f32]) -> Qwen4DeltaNetPhase<'a> {
        let (qkv_buf, rest) = phase.split_at_mut(self.ssm_conv_dim + self.ssm_d_inner);
        let (z_buf, rest) = rest.split_at_mut(self.ssm_d_inner);
        let (ba_buf, rest) = rest.split_at_mut(self.ssm_n_v_heads * 2);
        let (conv_out, rest) = rest.split_at_mut(self.ssm_conv_dim);
        let (ssm_out, _) = rest.split_at_mut(self.ssm_d_inner);
        Qwen4DeltaNetPhase {
            qkv_buf,
            z_buf,
            ba_buf,
            conv_out,
            ssm_out,
        }
    }

    #[inline]
    fn split_qsa<'a>(&self, phase: &'a mut [f32]) -> Qwen4QsaPhase<'a> {
        let (q_full, rest) = phase.split_at_mut(self.q_dim * 2);
        let (q_buf, rest) = rest.split_at_mut(self.q_dim);
        let (k_buf, rest) = rest.split_at_mut(self.kv_dim);
        let (v_buf, rest) = rest.split_at_mut(self.kv_dim);
        let (attn_gate, rest) = rest.split_at_mut(self.q_dim);
        let (attn_out, rest) = rest.split_at_mut(self.q_dim);
        let (idx_k_raw, rest) = rest.split_at_mut(self.idx_k_len);
        let (idx_q, _) = rest.split_at_mut(self.idx_q_len);
        Qwen4QsaPhase {
            q_full,
            q_buf,
            k_buf,
            v_buf,
            attn_gate,
            attn_out,
            idx_k_raw,
            idx_q,
        }
    }

    #[inline]
    fn split_moe<'a>(
        &self,
        phase: &'a mut [f32],
    ) -> (&'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32]) {
        let (router_logits, rest) = phase.split_at_mut(self.n_experts);
        let (shexp_gate, rest) = rest.split_at_mut(self.ff_shexp);
        let (shexp_up, rest) = rest.split_at_mut(self.ff_shexp);
        let (shexp_out, _) = rest.split_at_mut(self.shexp_out_len);
        (router_logits, shexp_gate, shexp_up, shexp_out)
    }

    #[inline]
    fn split_mtp<'a>(&self, phase: &'a mut [f32]) -> (&'a mut [f32], &'a mut [f32]) {
        let (hc_xn, rest) = phase.split_at_mut(self.hc_dim);
        let (mtp_eh_buf, _) = rest.split_at_mut(self.mtp_eh_len);
        (hc_xn, mtp_eh_buf)
    }
}

struct Qwen4QsaPhase<'a> {
    q_full: &'a mut [f32],
    q_buf: &'a mut [f32],
    k_buf: &'a mut [f32],
    v_buf: &'a mut [f32],
    attn_gate: &'a mut [f32],
    attn_out: &'a mut [f32],
    idx_k_raw: &'a mut [f32],
    idx_q: &'a mut [f32],
}

pub struct Qwen4ExpState {
    pub pos: usize,
    pub token_history: Vec<u32>,
    // Recurrent Gated DeltaNet state (per recurrent layer)
    conv_states: Vec<f32>, // [n_recr * conv_dim * (d_conv - 1)]
    ssm_states: Vec<f32>,  // [n_recr * n_v_heads * d_state * d_state]
    // PLE dilated conv ring buffer (for single PLE layer)
    ple_hist: Vec<f32>, // [hist * hc_dim]
    ple_hist_pos: usize,
    ple_hist_len: usize,
    // QSA full-attention F16 KV cache (per QSA layer)
    k_cache: Vec<u16>, // [n_attn * max_seq_len * kv_dim]
    v_cache: Vec<u16>,
    // QSA pooled indexer keys (per QSA layer)
    idx_pool_acc: Vec<f32>, // [n_attn * idx_head_dim]
    idx_pooled_k: Vec<u16>, // [n_attn * max_pools * idx_head_dim]
    max_pools: usize,
    idx_scores: Vec<(f32, usize)>,
    idx_pool_bits: Vec<u64>,
    idx_sel_toks: Vec<usize>,
    // Flat arena overlaying mutually exclusive per-phase f32 scratch buffers (1 heap allocation).
    dims: Qwen4ScratchDims,
    scratch: Vec<f32>,
    quant_in: QuantInput,
    moe_scratch: Qwen4MoeScratch,
    mtp_eh_qs: Vec<QuantInput>,
}

struct Qwen4QuantNeeds {
    q8_0: bool,
    q8_k: bool,
    moe_cur_q8_0: bool,
    moe_cur_q8_k: bool,
    moe_down_q8_0: bool,
    moe_down_q8_k: bool,
    mtp_eh_q8_0: bool,
    mtp_eh_q8_k: bool,
    has_mtp: bool,
}

impl Qwen4QuantNeeds {
    const ALL: Self = Self {
        q8_0: true,
        q8_k: true,
        moe_cur_q8_0: true,
        moe_cur_q8_k: true,
        moe_down_q8_0: true,
        moe_down_q8_k: true,
        mtp_eh_q8_0: true,
        mtp_eh_q8_k: true,
        has_mtp: true,
    };

    fn mark_main(&mut self, ty: GgmlType) {
        if needs_q8_0(ty) {
            self.q8_0 = true;
        }
        if needs_q8_k(ty) {
            self.q8_k = true;
        }
    }

    fn mark_hc(&mut self, hc: &Qwen4HcWeights<'_>) {
        self.mark_main(hc.up.ty);
        if let Some(m) = hc.down_inject {
            self.mark_main(m.ty);
        }
        if let Some(m) = hc.down {
            self.mark_main(m.ty);
        }
        if let Some(m) = hc.inject {
            self.mark_main(m.ty);
        }
    }

    fn mark_layer(&mut self, l: &Qwen4Layer<'_>) {
        self.mark_hc(&l.hc_attn);
        self.mark_hc(&l.hc_ffn);
        if let Some(p) = &l.ple {
            self.mark_main(p.key.ty);
            self.mark_main(p.value.ty);
        }
        match &l.mixer {
            Qwen4Mixer::DeltaNet(d) => {
                if let Some(m) = d.qkv_gate {
                    self.mark_main(m.ty);
                }
                if let Some(m) = d.qkv {
                    self.mark_main(m.ty);
                }
                if let Some(m) = d.gate {
                    self.mark_main(m.ty);
                }
                if let Some(m) = d.beta_alpha {
                    self.mark_main(m.ty);
                }
                if let Some(m) = d.beta {
                    self.mark_main(m.ty);
                }
                if let Some(m) = d.alpha {
                    self.mark_main(m.ty);
                }
                self.mark_main(d.ssm_out.ty);
            }
            Qwen4Mixer::Qsa(q) => {
                self.mark_main(q.wq.ty);
                self.mark_main(q.wk.ty);
                self.mark_main(q.wv.ty);
                self.mark_main(q.wo.ty);
                if let Some(m) = q.idx_q_proj {
                    self.mark_main(m.ty);
                }
                if let Some(m) = q.idx_k_proj {
                    self.mark_main(m.ty);
                }
            }
        }
        self.mark_main(l.ffn_gate_inp.ty);
        if let Some(m) = l.ffn_gate_shexp {
            self.mark_main(m.ty);
        }
        if let Some(m) = l.ffn_up_shexp {
            self.mark_main(m.ty);
        }
        if let Some(m) = l.ffn_down_shexp {
            self.mark_main(m.ty);
        }
        for ty in [l.ffn_gate_exps.ty, l.ffn_up_exps.ty] {
            if needs_q8_0(ty) {
                self.moe_cur_q8_0 = true;
            }
            if needs_q8_k(ty) {
                self.moe_cur_q8_k = true;
            }
        }
        if needs_q8_0(l.ffn_down_exps.ty) {
            self.moe_down_q8_0 = true;
        }
        if needs_q8_k(l.ffn_down_exps.ty) {
            self.moe_down_q8_k = true;
        }
    }

    fn from_model(model: &Qwen4ExpModel<'_>) -> Self {
        let mut needs = Self {
            q8_0: false,
            q8_k: false,
            moe_cur_q8_0: false,
            moe_cur_q8_k: false,
            moe_down_q8_0: false,
            moe_down_q8_k: false,
            mtp_eh_q8_0: false,
            mtp_eh_q8_k: false,
            has_mtp: model.mtp.is_some(),
        };
        needs.mark_hc(&model.output_hc);
        needs.mark_main(model.output.ty);
        for l in &model.layers {
            needs.mark_layer(l);
        }
        if let Some(mtp) = &model.mtp {
            needs.mark_layer(&mtp.layer);
            needs.mark_hc(&mtp.hc_head);
            if needs_q8_0(mtp.eh_proj.ty) {
                needs.mtp_eh_q8_0 = true;
            }
            if needs_q8_k(mtp.eh_proj.ty) {
                needs.mtp_eh_q8_k = true;
            }
        }
        needs
    }
}

impl Qwen4ExpState {
    pub fn new(c: &Qwen4ExpConfig) -> Self {
        Self::new_with_counts(
            c,
            c.n_recr_layers,
            c.n_attn_layers,
            c.ple_layer.is_some(),
            Qwen4QuantNeeds::ALL,
        )
    }

    /// Allocates inference state tailored to the weight quantization types actually present in `model`,
    /// skipping unused `Q8_0`/`Q8_K` input scratch buffers and unused MTP scratch.
    pub fn new_for_model(model: &Qwen4ExpModel<'_>) -> Self {
        let c = &model.config;
        Self::new_with_counts(
            c,
            c.n_recr_layers,
            c.n_attn_layers,
            c.ple_layer.is_some(),
            Qwen4QuantNeeds::from_model(model),
        )
    }

    pub fn new_mtp(c: &Qwen4ExpConfig) -> Self {
        Self::new_with_counts(c, 0, 1, false, Qwen4QuantNeeds::ALL)
    }

    fn new_with_counts(
        c: &Qwen4ExpConfig,
        n_recr_layers: usize,
        n_attn_layers: usize,
        has_ple: bool,
        q_needs: Qwen4QuantNeeds,
    ) -> Self {
        let conv_hist = c.ssm_d_conv.saturating_sub(1);
        let kv_dim = c.n_kv_heads * c.head_dim;
        let q_dim = c.n_heads * c.head_dim;
        let ple_hist_len = if has_ple {
            c.ple_conv_kernel.saturating_sub(1) * c.ple_ngram_size
        } else {
            0
        };
        let max_pools = c.max_seq_len.checked_div(c.idx_kpool).unwrap_or(0);
        let has_recr = n_recr_layers > 0;
        let has_attn = n_attn_layers > 0;
        let has_idx = has_attn && c.idx_kpool > 1;
        let has_shexp = c.ff_shexp > 0;
        let max_q_dim = c
            .hc_dim
            .max(c.embed_dim * 2)
            .max(if has_recr { c.ssm_d_inner } else { 0 })
            .max(if has_attn { q_dim } else { 0 })
            .max(c.embed_dim)
            .max(c.ff_shexp);

        let ple_emb_len = if has_ple { c.embed_dim } else { 0 };
        let phase_base = c.hc_dim + 2 * c.embed_dim + ple_emb_len;
        let idx_k_len = if has_idx { c.idx_head_dim } else { 0 };
        let idx_q_len = if has_idx && max_pools > 0 {
            c.idx_n_heads * c.idx_head_dim
        } else {
            0
        };
        let shexp_out_len = if has_shexp { c.embed_dim } else { 0 };
        let ff_shexp = if has_shexp { c.ff_shexp } else { 0 };
        let mtp_eh_len = c.hc_count * 2 * c.embed_dim;

        let phase_hc = 2 * c.hc_dim + c.hc_low_rank + c.hc_count;
        let phase_ple = if has_ple {
            3 * c.hc_dim + 2 * c.embed_dim
        } else {
            0
        };
        let phase_dn = if has_recr {
            2 * c.ssm_conv_dim + 3 * c.ssm_d_inner + c.ssm_n_v_heads * 2
        } else {
            0
        };
        let phase_qsa = if has_attn {
            5 * q_dim + 2 * kv_dim + idx_k_len + idx_q_len
        } else {
            0
        };
        let phase_moe = c.n_experts + 2 * ff_shexp + shexp_out_len;
        let phase_mtp = c.hc_dim + mtp_eh_len;
        let scratch_len = phase_base
            + phase_hc
                .max(phase_ple)
                .max(phase_dn)
                .max(phase_qsa)
                .max(phase_moe)
                .max(phase_mtp);

        let dims = Qwen4ScratchDims {
            hc_dim: c.hc_dim,
            embed_dim: c.embed_dim,
            hc_low_rank: c.hc_low_rank,
            hc_count: c.hc_count,
            ple_emb_len,
            phase_base,
            ssm_conv_dim: c.ssm_conv_dim,
            ssm_d_inner: c.ssm_d_inner,
            ssm_n_v_heads: c.ssm_n_v_heads,
            q_dim,
            kv_dim,
            idx_k_len,
            idx_q_len,
            n_experts: c.n_experts,
            ff_shexp,
            shexp_out_len,
            mtp_eh_len,
        };

        Self {
            pos: 0,
            token_history: Vec::with_capacity(if has_ple { c.max_seq_len } else { 0 }),
            conv_states: vec![0.0; n_recr_layers * c.ssm_conv_dim * conv_hist],
            ssm_states: vec![0.0; n_recr_layers * c.ssm_n_v_heads * c.ssm_d_state * c.ssm_d_state],
            ple_hist: vec![0.0; ple_hist_len * c.hc_dim],
            ple_hist_pos: 0,
            ple_hist_len,
            k_cache: vec![0u16; n_attn_layers * c.max_seq_len * kv_dim],
            v_cache: vec![0u16; n_attn_layers * c.max_seq_len * kv_dim],
            idx_pool_acc: if has_idx {
                vec![0.0; n_attn_layers * c.idx_head_dim]
            } else {
                Vec::new()
            },
            idx_pooled_k: if has_idx && max_pools > 0 {
                vec![0u16; n_attn_layers * max_pools * c.idx_head_dim]
            } else {
                Vec::new()
            },
            max_pools,
            idx_scores: Vec::with_capacity(if has_idx { max_pools } else { 0 }),
            idx_pool_bits: if has_idx && max_pools > 0 {
                vec![0u64; max_pools.div_ceil(64)]
            } else {
                Vec::new()
            },
            idx_sel_toks: Vec::with_capacity(if has_idx && max_pools > 0 {
                c.idx_top_k + c.idx_kpool
            } else {
                0
            }),
            dims,
            scratch: vec![0.0; scratch_len],
            quant_in: QuantInput::with_capacities(
                if q_needs.q8_0 { max_q_dim } else { 0 },
                if q_needs.q8_k { max_q_dim } else { 0 },
            ),
            moe_scratch: Qwen4MoeScratch::new_for_types(
                c.embed_dim,
                c.ff_exp,
                c.n_experts_used,
                q_needs.moe_cur_q8_0,
                q_needs.moe_cur_q8_k,
                q_needs.moe_down_q8_0,
                q_needs.moe_down_q8_k,
            ),
            mtp_eh_qs: if q_needs.has_mtp {
                let d0 = if q_needs.mtp_eh_q8_0 {
                    c.embed_dim * 2
                } else {
                    0
                };
                let dk = if q_needs.mtp_eh_q8_k {
                    c.embed_dim * 2
                } else {
                    0
                };
                let mut qs = Vec::with_capacity(c.hc_count);
                for _ in 0..c.hc_count {
                    qs.push(QuantInput::with_capacities(d0, dk));
                }
                qs
            } else {
                Vec::new()
            },
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.token_history.clear();
        self.conv_states.fill(0.0);
        self.ssm_states.fill(0.0);
        self.ple_hist.fill(0.0);
        self.ple_hist_pos = 0;
        self.idx_pool_acc.fill(0.0);
    }

    pub fn res_hc(&self) -> &[f32] {
        &self.scratch[..self.dims.hc_dim]
    }

    pub fn idx_pool_acc(&self) -> &[f32] {
        &self.idx_pool_acc
    }

    pub fn restore_idx_pool_acc(&mut self, saved: &[f32]) {
        let len = self.idx_pool_acc.len().min(saved.len());
        self.idx_pool_acc[..len].copy_from_slice(&saved[..len]);
    }
}

#[inline]
fn push_usize(buf: &mut String, mut n: usize) {
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&digits[i..]) {
        buf.push_str(s);
    }
}

#[inline]
fn arch_key<'b>(buf: &'b mut String, arch: &str, suffix: &str) -> &'b str {
    buf.clear();
    buf.push_str(arch);
    buf.push('.');
    buf.push_str(suffix);
    buf
}

#[inline]
fn blk_key<'b>(buf: &'b mut String, il: usize, suffix: &str) -> &'b str {
    buf.clear();
    buf.push_str("blk.");
    push_usize(buf, il);
    buf.push('.');
    buf.push_str(suffix);
    buf
}

#[allow(clippy::too_many_arguments)]
fn load_layer<'a>(
    gguf: &GgufFile<'a>,
    key_buf: &mut String,
    hc_prefix: &mut String,
    il: usize,
    is_recr_layer: bool,
    has_ple: bool,
    recr_slot: usize,
    attn_slot: usize,
    compress_ratio: usize,
) -> Result<(Qwen4Layer<'a>, u64), &'static str> {
    let mut layer_bytes = 0u64;
    let hc_attn = load_hc(gguf, key_buf, blk_key(hc_prefix, il, "hc_attn"), true)?;
    let hc_ffn = load_hc(gguf, key_buf, blk_key(hc_prefix, il, "hc_ffn"), true)?;
    for hc in [&hc_attn, &hc_ffn] {
        layer_bytes += hc.up.data.len() as u64
            + hc.down_inject.map_or(0, |m| m.data.len() as u64)
            + hc.down.map_or(0, |m| m.data.len() as u64)
            + hc.inject.map_or(0, |m| m.data.len() as u64);
    }

    let ple = if has_ple {
        let key = load_mat(gguf, blk_key(key_buf, il, "ple_key.weight"))?;
        let value = load_mat(gguf, blk_key(key_buf, il, "ple_value.weight"))?;
        layer_bytes += (key.data.len() + value.data.len()) as u64;
        Some(Qwen4PleWeights {
            key,
            value,
            norm_key: load_f32_all(gguf, blk_key(key_buf, il, "ple_norm_key.weight"))?,
            norm_query: load_f32_all(gguf, blk_key(key_buf, il, "ple_norm_query.weight"))?,
            norm_conv: load_f32_all(gguf, blk_key(key_buf, il, "ple_norm_conv.weight"))?,
            conv1d: load_f32_all(gguf, blk_key(key_buf, il, "ple_conv1d.weight"))?,
        })
    } else {
        None
    };

    let mixer = if is_recr_layer {
        let (qkv_gate, qkv, gate) =
            if let Some(m) = load_opt_mat(gguf, blk_key(key_buf, il, "attn_qkv_gate.weight")) {
                (Some(m), None, None)
            } else {
                (
                    None,
                    Some(load_mat(gguf, blk_key(key_buf, il, "attn_qkv.weight"))?),
                    Some(load_mat(gguf, blk_key(key_buf, il, "attn_gate.weight"))?),
                )
            };
        let (beta_alpha, beta, alpha) =
            if let Some(m) = load_opt_mat(gguf, blk_key(key_buf, il, "ssm_beta_alpha.weight")) {
                (Some(m), None, None)
            } else {
                (
                    None,
                    Some(load_mat(gguf, blk_key(key_buf, il, "ssm_beta.weight"))?),
                    Some(load_mat(gguf, blk_key(key_buf, il, "ssm_alpha.weight"))?),
                )
            };
        let conv1d = load_f32_all(gguf, blk_key(key_buf, il, "ssm_conv1d.weight"))?;
        let dt_bias = load_f32_all(gguf, blk_key(key_buf, il, "ssm_dt.bias"))?;
        let ssm_a = load_f32_all(gguf, blk_key(key_buf, il, "ssm_a"))?;
        let ssm_norm = load_f32_all(gguf, blk_key(key_buf, il, "ssm_norm.weight"))?;
        let ssm_out = load_mat(gguf, blk_key(key_buf, il, "ssm_out.weight"))?;
        layer_bytes += qkv_gate.map_or(0, |m| m.data.len() as u64)
            + qkv.map_or(0, |m| m.data.len() as u64)
            + gate.map_or(0, |m| m.data.len() as u64)
            + beta_alpha.map_or(0, |m| m.data.len() as u64)
            + beta.map_or(0, |m| m.data.len() as u64)
            + alpha.map_or(0, |m| m.data.len() as u64)
            + ssm_out.data.len() as u64;
        Qwen4Mixer::DeltaNet(Qwen4DeltaNetWeights {
            qkv_gate,
            qkv,
            gate,
            beta_alpha,
            beta,
            alpha,
            conv1d,
            dt_bias,
            ssm_a,
            ssm_norm,
            ssm_out,
        })
    } else {
        let wq = load_mat(gguf, blk_key(key_buf, il, "attn_q.weight"))?;
        let wk = load_mat(gguf, blk_key(key_buf, il, "attn_k.weight"))?;
        let wv = load_mat(gguf, blk_key(key_buf, il, "attn_v.weight"))?;
        let wo = load_mat(gguf, blk_key(key_buf, il, "attn_output.weight"))?;
        let q_norm = load_f32_all(gguf, blk_key(key_buf, il, "attn_q_norm.weight"))?;
        let k_norm = load_f32_all(gguf, blk_key(key_buf, il, "attn_k_norm.weight"))?;
        let idx_q_proj = load_opt_mat(gguf, blk_key(key_buf, il, "indexer.q_proj.weight"));
        let idx_k_proj = load_opt_mat(gguf, blk_key(key_buf, il, "indexer.k_proj.weight"));
        let idx_q_norm = if idx_q_proj.is_some() {
            load_f32_all(gguf, blk_key(key_buf, il, "indexer.q_norm.weight"))?
        } else {
            Vec::new()
        };
        let idx_k_norm = if idx_k_proj.is_some() {
            load_f32_all(gguf, blk_key(key_buf, il, "indexer.k_norm.weight"))?
        } else {
            Vec::new()
        };
        layer_bytes += (wq.data.len() + wk.data.len() + wv.data.len() + wo.data.len()) as u64
            + idx_q_proj.map_or(0, |m| m.data.len() as u64)
            + idx_k_proj.map_or(0, |m| m.data.len() as u64);
        Qwen4Mixer::Qsa(Qwen4QsaWeights {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            idx_q_proj,
            idx_k_proj,
            idx_q_norm,
            idx_k_norm,
            compress_ratio,
        })
    };

    let ffn_gate_inp = load_mat(gguf, blk_key(key_buf, il, "ffn_gate_inp.weight"))?;
    let ffn_gate_exps = load_exp3d(gguf, blk_key(key_buf, il, "ffn_gate_exps.weight"))?;
    let ffn_up_exps = load_exp3d(gguf, blk_key(key_buf, il, "ffn_up_exps.weight"))?;
    let ffn_down_exps = load_exp3d(gguf, blk_key(key_buf, il, "ffn_down_exps.weight"))?;
    let ffn_gate_shexp = load_opt_mat(gguf, blk_key(key_buf, il, "ffn_gate_shexp.weight"));
    let ffn_up_shexp = load_opt_mat(gguf, blk_key(key_buf, il, "ffn_up_shexp.weight"));
    let ffn_down_shexp = load_opt_mat(gguf, blk_key(key_buf, il, "ffn_down_shexp.weight"));
    let ffn_gate_inp_shexp = if ffn_gate_shexp.is_some() {
        Some(load_f32_all(
            gguf,
            blk_key(key_buf, il, "ffn_gate_inp_shexp.weight"),
        )?)
    } else {
        None
    };
    layer_bytes += (ffn_gate_inp.data.len()
        + ffn_gate_exps.data.len()
        + ffn_up_exps.data.len()
        + ffn_down_exps.data.len()) as u64
        + ffn_gate_shexp.map_or(0, |m| m.data.len() as u64)
        + ffn_up_shexp.map_or(0, |m| m.data.len() as u64)
        + ffn_down_shexp.map_or(0, |m| m.data.len() as u64);

    Ok((
        Qwen4Layer {
            hc_attn,
            hc_ffn,
            ple,
            mixer,
            recr_slot,
            attn_slot,
            ffn_gate_inp,
            ffn_gate_exps,
            ffn_up_exps,
            ffn_down_exps,
            ffn_gate_inp_shexp,
            ffn_gate_shexp,
            ffn_up_shexp,
            ffn_down_shexp,
        },
        layer_bytes,
    ))
}

fn load_mat<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<Qwen4Mat<'a>, &'static str> {
    let (info, data) = gguf.tensor_bytes(name).ok_or("missing qwen4exp weight")?;
    let cols = info.dims[0];
    let rows = if info.n_dims >= 2 { info.dims[1] } else { 1 };
    Ok(Qwen4Mat {
        ty: info.ty,
        cols,
        rows,
        data,
    })
}

fn load_opt_mat<'a>(gguf: &GgufFile<'a>, name: &str) -> Option<Qwen4Mat<'a>> {
    let (info, data) = gguf.tensor_bytes(name)?;
    let cols = info.dims[0];
    let rows = if info.n_dims >= 2 { info.dims[1] } else { 1 };
    Some(Qwen4Mat {
        ty: info.ty,
        cols,
        rows,
        data,
    })
}

fn load_exp3d<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<Qwen4Exp3d<'a>, &'static str> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or("missing qwen4exp 3D expert")?;
    if info.n_dims < 3 {
        return Err("expected 3D expert tensor");
    }
    let cols = info.dims[0];
    let rows = info.dims[1];
    let n_experts = info.dims[2];
    let expert_bytes = rows * info.ty.row_bytes(cols);
    Ok(Qwen4Exp3d {
        ty: info.ty,
        cols,
        rows,
        n_experts,
        expert_bytes,
        data,
    })
}

fn load_f32_all(gguf: &GgufFile<'_>, name: &str) -> Result<Vec<f32>, &'static str> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or("missing qwen4exp f32 tensor")?;
    let total = info.dims[0] * info.dims[1] * info.dims[2] * info.dims[3];
    if info.ty == GgmlType::F32 && data.len() >= total.saturating_mul(4) {
        let mut out = Vec::with_capacity(total);
        for c in data[..total * 4].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*c));
        }
        return Ok(out);
    }
    let mut out = vec![0.0f32; total];
    dequantize_row(info.ty, data, &mut out);
    Ok(out)
}

#[inline]
fn prefix_key<'b>(buf: &'b mut String, prefix: &str, suffix: &str) -> &'b str {
    buf.clear();
    buf.push_str(prefix);
    buf.push_str(suffix);
    buf
}

fn load_hc<'a>(
    gguf: &GgufFile<'a>,
    key_buf: &mut String,
    prefix: &str,
    need_inject: bool,
) -> Result<Qwen4HcWeights<'a>, &'static str> {
    let norm = load_f32_all(gguf, prefix_key(key_buf, prefix, "_norm.weight"))?;
    let up = load_mat(gguf, prefix_key(key_buf, prefix, "_up.weight"))?;
    let (down_inject, down, inject) = if need_inject {
        if let Some(m) = load_opt_mat(gguf, prefix_key(key_buf, prefix, "_down_inject.weight")) {
            (Some(m), None, None)
        } else {
            let d = load_mat(gguf, prefix_key(key_buf, prefix, "_down.weight"))?;
            let inj = load_mat(gguf, prefix_key(key_buf, prefix, "_inject.weight"))?;
            (None, Some(d), Some(inj))
        }
    } else {
        let d = load_mat(gguf, prefix_key(key_buf, prefix, "_down.weight"))?;
        (None, Some(d), None)
    };
    Ok(Qwen4HcWeights {
        norm,
        down_inject,
        down,
        inject,
        up,
    })
}

#[inline]
fn prepare_quant_caps(x: &[f32], q: &mut QuantInput, types: &[GgmlType], caps: SimdCaps) {
    let mut want_q8_0 = false;
    let mut want_q8_k = false;
    for &t in types {
        if needs_q8_0(t) {
            want_q8_0 = true;
        }
        if needs_q8_k(t) {
            want_q8_k = true;
        }
    }
    if want_q8_0 {
        q.prepare_q8_0(x);
    }
    if want_q8_k {
        q.prepare_q8_k_fast(x, caps);
    }
}

#[inline]
fn l2_norm_in_place(x: &mut [f32], eps: f32, caps: SimdCaps) {
    // Matches build_gdn_l2_norm: scale(rms_norm(x, eps / n), 1 / sqrt(n)) = x / sqrt(sum(x^2) + eps).
    let ss = sum_sq_slice(x, caps);
    let inv = 1.0 / f32_sqrt(ss + eps);
    scale_in_place(x, inv, caps);
}

fn matvec_par(
    w: Qwen4Mat<'_>,
    x: &[f32],
    q: &QuantInput,
    out: &mut [f32],
    caps: SimdCaps,
    runner: &dyn ParallelRunner,
) {
    let rows = w.rows;
    let cols = w.cols;
    let workers = runner.worker_count().max(1);
    if workers == 1 || rows < 64 {
        matvec_row_range(w.ty, w.data, cols, 0, rows, x, q, &mut out[..rows], caps);
        return;
    }
    let out_addr = out.as_mut_ptr() as usize;
    runner.run_parallel(&|wid, total| {
        let chunk = (rows.div_ceil(total) + 3) & !3;
        let s = (wid * chunk).min(rows);
        let e = (s + chunk).min(rows);
        if s < e {
            let dst =
                unsafe { core::slice::from_raw_parts_mut((out_addr as *mut f32).add(s), e - s) };
            matvec_row_range(w.ty, w.data, cols, s, e, x, q, dst, caps);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn matvec_pair_par(
    wa: Qwen4Mat<'_>,
    wb: Qwen4Mat<'_>,
    x: &[f32],
    q: &QuantInput,
    a_out: &mut [f32],
    b_out: &mut [f32],
    caps: SimdCaps,
    runner: &dyn ParallelRunner,
) {
    let ra = wa.rows;
    let rb = wb.rows;
    let total_rows = ra + rb;
    if total_rows == 0 {
        return;
    }
    let workers = runner.worker_count().max(1);
    if workers == 1 || total_rows < 64 {
        matvec_row_range(wa.ty, wa.data, wa.cols, 0, ra, x, q, &mut a_out[..ra], caps);
        matvec_row_range(wb.ty, wb.data, wb.cols, 0, rb, x, q, &mut b_out[..rb], caps);
        return;
    }
    let a_addr = a_out.as_mut_ptr() as usize;
    let b_addr = b_out.as_mut_ptr() as usize;
    runner.run_parallel(&|wid, total| {
        let chunk = ((total_rows.div_ceil(total) + 3) & !3).max(4);
        let s = (wid * chunk).min(total_rows);
        let e = (s + chunk).min(total_rows);
        if s >= e {
            return;
        }
        if s < ra {
            let ea = e.min(ra);
            let dst =
                unsafe { core::slice::from_raw_parts_mut((a_addr as *mut f32).add(s), ea - s) };
            matvec_row_range(wa.ty, wa.data, wa.cols, s, ea, x, q, dst, caps);
        }
        if e > ra {
            let sb = s.saturating_sub(ra);
            let eb = e - ra;
            let dst =
                unsafe { core::slice::from_raw_parts_mut((b_addr as *mut f32).add(sb), eb - sb) };
            matvec_row_range(wb.ty, wb.data, wb.cols, sb, eb, x, q, dst, caps);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn matvec_qkv_par(
    wq: Qwen4Mat<'_>,
    wk: Qwen4Mat<'_>,
    wv: Qwen4Mat<'_>,
    x: &[f32],
    q: &QuantInput,
    q_out: &mut [f32],
    k_out: &mut [f32],
    v_out: &mut [f32],
    caps: SimdCaps,
    runner: &dyn ParallelRunner,
) {
    let rq = wq.rows;
    let rk = wk.rows;
    let rv = wv.rows;
    let rqk = rq + rk;
    let total_rows = rqk + rv;
    if total_rows == 0 {
        return;
    }
    let workers = runner.worker_count().max(1);
    if workers == 1 || total_rows < 64 {
        matvec_row_range(wq.ty, wq.data, wq.cols, 0, rq, x, q, &mut q_out[..rq], caps);
        matvec_row_range(wk.ty, wk.data, wk.cols, 0, rk, x, q, &mut k_out[..rk], caps);
        matvec_row_range(wv.ty, wv.data, wv.cols, 0, rv, x, q, &mut v_out[..rv], caps);
        return;
    }
    let q_addr = q_out.as_mut_ptr() as usize;
    let k_addr = k_out.as_mut_ptr() as usize;
    let v_addr = v_out.as_mut_ptr() as usize;
    runner.run_parallel(&|wid, total| {
        let chunk = ((total_rows.div_ceil(total) + 3) & !3).max(4);
        let s = (wid * chunk).min(total_rows);
        let e = (s + chunk).min(total_rows);
        if s >= e {
            return;
        }
        if s < rq {
            let eq = e.min(rq);
            let dst =
                unsafe { core::slice::from_raw_parts_mut((q_addr as *mut f32).add(s), eq - s) };
            matvec_row_range(wq.ty, wq.data, wq.cols, s, eq, x, q, dst, caps);
        }
        if e > rq && s < rqk {
            let ks = s.saturating_sub(rq);
            let ke = e.min(rqk) - rq;
            let dst =
                unsafe { core::slice::from_raw_parts_mut((k_addr as *mut f32).add(ks), ke - ks) };
            matvec_row_range(wk.ty, wk.data, wk.cols, ks, ke, x, q, dst, caps);
        }
        if e > rqk {
            let vs = s.saturating_sub(rqk);
            let ve = e - rqk;
            let dst =
                unsafe { core::slice::from_raw_parts_mut((v_addr as *mut f32).add(vs), ve - vs) };
            matvec_row_range(wv.ty, wv.data, wv.cols, vs, ve, x, q, dst, caps);
        }
    });
}

fn matmul_batch_rows_par(
    w: Qwen4Mat<'_>,
    x_buf: &[f32],
    x_qs: &mut [QuantInput],
    b: usize,
    out_buf: &mut [f32],
    caps: SimdCaps,
    runner: &dyn ParallelRunner,
) {
    let cols = w.cols;
    let rows = w.rows;
    if b == 0 || rows == 0 {
        return;
    }
    let want_q8_0 = needs_q8_0(w.ty);
    let want_q8_k = needs_q8_k(w.ty);
    if want_q8_0 || want_q8_k {
        for (t, xq) in x_qs.iter_mut().take(b).enumerate() {
            let x = &x_buf[t * cols..(t + 1) * cols];
            if want_q8_0 {
                xq.prepare_q8_0(x);
            }
            if want_q8_k {
                xq.prepare_q8_k_fast(x, caps);
            }
        }
    }
    let workers = runner.worker_count().max(1);
    let f32_aligned = w.ty == GgmlType::F32
        && (w.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
        && w.data.len() >= rows * cols * 4;
    let out_addr = out_buf.as_mut_ptr() as usize;

    let run_range = |rs: usize, re: usize| {
        if f32_aligned {
            let wf =
                unsafe { core::slice::from_raw_parts(w.data.as_ptr() as *const f32, rows * cols) };
            unsafe {
                matmul_f32_batch_ptr(wf, cols, rs, re, x_buf, cols, b, out_addr as *mut f32, rows);
            }
            return;
        }
        let mut xf: [&[f32]; 8] = [&[]; 8];
        let mut xq: [&QuantInput; 8] = [&x_qs[0]; 8];
        let n_b = b.min(8);
        for t in 0..n_b {
            xf[t] = &x_buf[t * cols..(t + 1) * cols];
            xq[t] = &x_qs[t];
        }
        unsafe {
            matmul_batch_row_range_ptr(
                w.ty,
                w.data,
                cols,
                rs,
                re,
                &xf[..n_b],
                &xq[..n_b],
                out_addr as *mut f32,
                rows,
                caps,
            );
        }
    };

    if workers == 1 || rows < 64 {
        run_range(0, rows);
        return;
    }
    runner.run_parallel(&|wid, total| {
        let chunk = ((rows.div_ceil(total) + 3) & !3).max(4);
        let s = (wid * chunk).min(rows);
        let e = (s + chunk).min(rows);
        if s < e {
            run_range(s, e);
        }
    });
}

impl<'a> Qwen4ExpModel<'a> {
    pub fn load(
        gguf: &GgufFile<'a>,
        arch: String,
        name: String,
        max_seq_len: usize,
    ) -> Result<Self, &'static str> {
        let mut key_buf = String::with_capacity(64);
        let mut hc_prefix = String::with_capacity(40);
        let arch_k = |buf: &mut String, s: &str| {
            let _ = arch_key(buf, &arch, s);
        };

        let block_count = {
            arch_k(&mut key_buf, "block_count");
            gguf.get_u64(&key_buf)
                .ok_or("missing qwen4exp block_count")? as usize
        };
        let nextn = {
            arch_k(&mut key_buf, "nextn_predict_layers");
            gguf.get_u64(&key_buf).unwrap_or(0) as usize
        };
        let n_layers = block_count.saturating_sub(nextn);
        if n_layers == 0 {
            return Err("qwen4exp n_layers is zero");
        }
        let embed_dim = {
            arch_k(&mut key_buf, "embedding_length");
            gguf.get_u64(&key_buf).ok_or("missing embedding_length")? as usize
        };
        let hc_count = {
            arch_k(&mut key_buf, "hyper_connection.count");
            gguf.get_u64(&key_buf).unwrap_or(4) as usize
        };
        if hc_count == 0 || hc_count > 8 {
            return Err("qwen4exp hc_count out of supported range 1..=8");
        }
        let hc_low_rank = {
            arch_k(&mut key_buf, "hyper_connection.low_rank");
            gguf.get_u64(&key_buf).unwrap_or(256) as usize
        };
        let hc_dim = hc_count * embed_dim;
        let rms_norm_eps = {
            arch_k(&mut key_buf, "attention.layer_norm_rms_epsilon");
            gguf.get_f32(&key_buf).unwrap_or(1e-6)
        };
        let rope_dim = {
            arch_k(&mut key_buf, "rope.dimension_count");
            gguf.get_u64(&key_buf).unwrap_or(64) as usize
        };
        let rope_freq_base = {
            arch_k(&mut key_buf, "rope.freq_base");
            gguf.get_f32(&key_buf).unwrap_or(10_000_000.0)
        };
        let n_heads = {
            arch_k(&mut key_buf, "attention.head_count");
            gguf.get_u64(&key_buf).ok_or("missing head_count")? as usize
        };
        let n_kv_heads = {
            arch_k(&mut key_buf, "attention.head_count_kv");
            gguf.get_u64(&key_buf).unwrap_or(2) as usize
        };
        let head_dim = {
            arch_k(&mut key_buf, "attention.key_length");
            gguf.get_u64(&key_buf).unwrap_or(256) as usize
        };
        if n_heads == 0 || n_kv_heads == 0 || n_heads < n_kv_heads || head_dim == 0 {
            return Err("qwen4exp invalid attention head geometry");
        }
        let ctx_len = {
            arch_k(&mut key_buf, "context_length");
            gguf.get_u64(&key_buf)
                .map(|v| (v as usize).min(max_seq_len))
                .unwrap_or(max_seq_len)
        };

        let idx_n_heads = {
            arch_k(&mut key_buf, "attention.indexer.head_count");
            gguf.get_u64(&key_buf).unwrap_or(4) as usize
        };
        let idx_head_dim = {
            arch_k(&mut key_buf, "attention.indexer.key_length");
            gguf.get_u64(&key_buf).unwrap_or(128) as usize
        };
        if idx_head_dim > 256 {
            return Err("qwen4exp idx_head_dim exceeds 256");
        }
        let idx_top_k = {
            arch_k(&mut key_buf, "attention.indexer.top_k");
            gguf.get_u64(&key_buf).unwrap_or(2048) as usize
        };
        let compress_ratios_slice = gguf.get_arch_u32_slice(&arch, "attention.compress_ratios");
        let mut cr_scratch = Vec::new();
        let compress_ratios: &[u32] = if let Some(s) = compress_ratios_slice {
            s
        } else if gguf.read_arch_u32_or_array_into(
            &arch,
            "attention.compress_ratios",
            block_count,
            &mut cr_scratch,
        ) {
            &cr_scratch
        } else {
            &[]
        };
        let idx_kpool = compress_ratios
            .iter()
            .take(n_layers)
            .copied()
            .find(|&r| r > 0)
            .unwrap_or(0) as usize;

        let ssm_d_conv = {
            arch_k(&mut key_buf, "ssm.conv_kernel");
            gguf.get_u64(&key_buf).unwrap_or(4) as usize
        };
        let ssm_d_state = {
            arch_k(&mut key_buf, "ssm.state_size");
            gguf.get_u64(&key_buf).unwrap_or(128) as usize
        };
        let ssm_n_k_heads = {
            arch_k(&mut key_buf, "ssm.group_count");
            gguf.get_u64(&key_buf).unwrap_or(16) as usize
        };
        let ssm_n_v_heads = {
            arch_k(&mut key_buf, "ssm.time_step_rank");
            gguf.get_u64(&key_buf).unwrap_or(32) as usize
        };
        if ssm_n_v_heads > 64 {
            return Err("qwen4exp ssm_n_v_heads exceeds 64");
        }
        let ssm_d_inner = {
            arch_k(&mut key_buf, "ssm.inner_size");
            gguf.get_u64(&key_buf)
                .unwrap_or((ssm_n_v_heads * ssm_d_state) as u64) as usize
        };
        let ssm_conv_dim = 2 * ssm_n_k_heads * ssm_d_state + ssm_n_v_heads * ssm_d_state;

        let n_experts = {
            arch_k(&mut key_buf, "expert_count");
            gguf.get_u64(&key_buf).ok_or("missing expert_count")? as usize
        };
        let n_experts_used = {
            arch_k(&mut key_buf, "expert_used_count");
            gguf.get_u64(&key_buf).unwrap_or(8) as usize
        };
        if n_experts_used > 16 {
            return Err("qwen4exp n_experts_used exceeds 16");
        }
        let mut ff_exp_scratch = Vec::new();
        let ff_exp = {
            arch_k(&mut key_buf, "expert_feed_forward_length");
            if let Some(s) = gguf.get_u32_slice(&key_buf) {
                s.first().copied().unwrap_or(512) as usize
            } else if gguf.read_u32_or_array_into(&key_buf, block_count, &mut ff_exp_scratch) {
                ff_exp_scratch.first().copied().unwrap_or(512) as usize
            } else {
                512
            }
        };
        let ff_shexp = {
            arch_k(&mut key_buf, "expert_shared_feed_forward_length");
            gguf.get_u64(&key_buf).unwrap_or(512) as usize
        };
        let expert_weights_scale = {
            arch_k(&mut key_buf, "expert_weights_scale");
            gguf.get_f32(&key_buf).unwrap_or(0.0)
        };

        let full_attn_interval = {
            arch_k(&mut key_buf, "full_attention_interval");
            gguf.get_u64(&key_buf).unwrap_or(4).max(1) as usize
        };
        let mut is_recr = Vec::with_capacity(n_layers);
        {
            arch_k(&mut key_buf, "attention.recurrent_layers");
            if let Some(arr) = gguf.get_bool_slice(&key_buf) {
                for i in 0..n_layers {
                    is_recr.push(
                        arr.get(i)
                            .copied()
                            .unwrap_or((i + 1) % full_attn_interval != 0),
                    );
                }
            } else if gguf.read_bool_array_into(&key_buf, &mut is_recr) {
                is_recr.truncate(n_layers);
                while is_recr.len() < n_layers {
                    let i = is_recr.len();
                    is_recr.push((i + 1) % full_attn_interval != 0);
                }
            } else {
                for i in 0..n_layers {
                    is_recr.push((i + 1) % full_attn_interval != 0);
                }
            }
        }

        let ple_layer = {
            arch_k(&mut key_buf, "ple.layers");
            if let Some(s) = gguf.get_u32_slice(&key_buf) {
                s.first().copied()
            } else if gguf.read_u32_or_array_into(&key_buf, 1, &mut ff_exp_scratch) {
                ff_exp_scratch.first().copied()
            } else {
                None
            }
            .map(|v| v as usize)
            .filter(|&l| l < n_layers)
        };
        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if ple_layer.is_some() {
            let ng = {
                arch_k(&mut key_buf, "ple.ngram_size");
                gguf.get_u64(&key_buf).unwrap_or(3) as usize
            };
            let hpg = {
                arch_k(&mut key_buf, "ple.heads_per_ngram");
                gguf.get_u64(&key_buf).unwrap_or(8) as usize
            };
            let nh = ng.saturating_sub(1) * hpg;
            let hd = {
                arch_k(&mut key_buf, "embedding_length_per_layer_input");
                gguf.get_u64(&key_buf)
                    .or_else(|| {
                        arch_k(&mut key_buf, "embedding_length_per_layer");
                        gguf.get_u64(&key_buf)
                    })
                    .unwrap_or(128) as usize
            };
            let ck = {
                arch_k(&mut key_buf, "ple.conv_kernel");
                gguf.get_u64(&key_buf).unwrap_or(4) as usize
            };
            if ck == 0 || ck > 9 {
                return Err("qwen4exp ple_conv_kernel out of range 1..=9");
            }
            let eos = {
                arch_k(&mut key_buf, "ple.eos_token_id");
                gguf.get_u64(&key_buf).unwrap_or(248044) as u32
            };
            let mult = {
                arch_k(&mut key_buf, "ple.layer_multipliers");
                gguf.get_u64_array(&key_buf)
                    .ok_or("missing ple.layer_multipliers")?
            };
            let offs = {
                arch_k(&mut key_buf, "ple.head_offsets");
                gguf.get_u64_array(&key_buf)
                    .ok_or("missing ple.head_offsets")?
            };
            let vsz = {
                arch_k(&mut key_buf, "ple.head_vocab_sizes");
                gguf.get_u64_array(&key_buf)
                    .ok_or("missing ple.head_vocab_sizes")?
            };
            if mult.len() < ng || offs.len() < nh || vsz.len() < nh {
                return Err("short ple metadata array");
            }
            (ng, hpg, nh, hd, ck, eos, mult, offs, vsz)
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        };

        let token_embd = load_mat(gguf, "token_embd.weight")?;
        let vocab_size = token_embd.rows;
        let tied_out = gguf.tensor_bytes("output.weight").is_none();
        let output = load_opt_mat(gguf, "output.weight").unwrap_or(token_embd);
        let output_hc = load_hc(gguf, &mut key_buf, "output_hc", false)?;

        let per_layer_embd = if ple_layer.is_some() {
            Some(load_mat(gguf, "per_layer_token_embd.weight")?)
        } else {
            None
        };
        let per_layer_embd_scale =
            if let Some((info, data)) = gguf.tensor_bytes("per_layer_token_embd.scale") {
                let mut s = [1.0f32; 1];
                dequantize_row(info.ty, data, &mut s);
                s[0]
            } else {
                1.0f32
            };

        let mut total_weight_bytes = token_embd.data.len() as u64;
        if !tied_out {
            total_weight_bytes += output.data.len() as u64;
        }
        if let Some(ple_t) = per_layer_embd {
            total_weight_bytes += ple_t.data.len() as u64;
        }
        total_weight_bytes +=
            output_hc.up.data.len() as u64 + output_hc.down.map_or(0, |m| m.data.len() as u64);

        let mut layers = Vec::with_capacity(n_layers);
        let mut n_recr_layers = 0usize;
        let mut n_attn_layers = 0usize;

        for (il, &recr) in is_recr.iter().enumerate().take(n_layers) {
            let (recr_slot, attn_slot) = if recr {
                let s = n_recr_layers;
                n_recr_layers += 1;
                (s, 0)
            } else {
                let s = n_attn_layers;
                n_attn_layers += 1;
                (0, s)
            };
            let cr = compress_ratios.get(il).copied().unwrap_or(0) as usize;
            let (layer, layer_bytes) = load_layer(
                gguf,
                &mut key_buf,
                &mut hc_prefix,
                il,
                recr,
                ple_layer == Some(il),
                recr_slot,
                attn_slot,
                cr,
            )?;
            total_weight_bytes += layer_bytes;
            layers.push(layer);
        }

        let mtp = if let Some(eh_proj) = load_opt_mat(
            gguf,
            blk_key(&mut key_buf, n_layers, "nextn.eh_proj.weight"),
        ) {
            let cr = compress_ratios
                .get(n_layers)
                .copied()
                .unwrap_or(idx_kpool as u32) as usize;
            let (layer, _) = load_layer(
                gguf,
                &mut key_buf,
                &mut hc_prefix,
                n_layers,
                false,
                false,
                0,
                0,
                cr,
            )?;
            let enorm = load_f32_all(gguf, blk_key(&mut key_buf, n_layers, "nextn.enorm.weight"))?;
            let hnorm = load_f32_all(gguf, blk_key(&mut key_buf, n_layers, "nextn.hnorm.weight"))?;
            let hc_head = load_hc(
                gguf,
                &mut key_buf,
                blk_key(&mut hc_prefix, n_layers, "nextn.hc_head"),
                false,
            )?;
            Some(Qwen4MtpWeights {
                layer,
                eh_proj,
                enorm,
                hnorm,
                hc_head,
            })
        } else {
            None
        };

        // Precompute partial NeoX IMRoPE table for 1D text positions via f64 recurrence
        // with exact re-anchoring every 32 positions (zero temporary heap allocations).
        let half = rope_dim / 2;
        let mut rope_cos = vec![0.0f32; ctx_len * half];
        let mut rope_sin = vec![0.0f32; ctx_len * half];
        build_rope_tables_recurrence(
            &mut rope_cos,
            &mut rope_sin,
            ctx_len,
            rope_dim,
            rope_freq_base,
        );

        let config = Qwen4ExpConfig {
            arch,
            name,
            n_layers,
            embed_dim,
            hc_count,
            hc_low_rank,
            hc_dim,
            vocab_size,
            max_seq_len: ctx_len,
            rms_norm_eps,
            rope_dim,
            rope_freq_base,
            n_heads,
            n_kv_heads,
            head_dim,
            idx_n_heads,
            idx_head_dim,
            idx_top_k,
            idx_kpool,
            ssm_d_conv,
            ssm_d_state,
            ssm_n_k_heads,
            ssm_n_v_heads,
            ssm_d_inner,
            ssm_conv_dim,
            n_experts,
            n_experts_used,
            ff_exp,
            ff_shexp,
            expert_weights_scale,
            is_recr,
            n_recr_layers,
            n_attn_layers,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            total_weight_bytes,
        };

        Ok(Self {
            config,
            caps: SimdCaps::detect(),
            token_embd,
            per_layer_embd,
            per_layer_embd_scale,
            output_hc,
            output,
            layers,
            mtp,
            rope_cos,
            rope_sin,
        })
    }

    /// Approximate active weight bytes read per decode token (always-active + `n_experts_used` experts + `lm_head`).
    pub fn bytes_per_token(&self) -> u64 {
        let mut bytes = self.output.data.len() as u64
            + self.output_hc.up.data.len() as u64
            + self.output_hc.down.map_or(0, |m| m.data.len() as u64);
        let k = self.config.n_experts_used as u64;
        for l in &self.layers {
            for hc in [&l.hc_attn, &l.hc_ffn] {
                bytes += hc.up.data.len() as u64
                    + hc.down_inject.map_or(0, |m| m.data.len() as u64)
                    + hc.down.map_or(0, |m| m.data.len() as u64)
                    + hc.inject.map_or(0, |m| m.data.len() as u64);
            }
            if let Some(p) = &l.ple {
                bytes += (p.key.data.len() + p.value.data.len()) as u64;
            }
            match &l.mixer {
                Qwen4Mixer::DeltaNet(d) => {
                    bytes += d.qkv_gate.map_or(0, |m| m.data.len() as u64)
                        + d.qkv.map_or(0, |m| m.data.len() as u64)
                        + d.gate.map_or(0, |m| m.data.len() as u64)
                        + d.beta_alpha.map_or(0, |m| m.data.len() as u64)
                        + d.beta.map_or(0, |m| m.data.len() as u64)
                        + d.alpha.map_or(0, |m| m.data.len() as u64)
                        + d.ssm_out.data.len() as u64;
                }
                Qwen4Mixer::Qsa(q) => {
                    bytes += (q.wq.data.len() + q.wk.data.len() + q.wv.data.len() + q.wo.data.len())
                        as u64;
                }
            }
            bytes += l.ffn_gate_inp.data.len() as u64
                + k * (l.ffn_gate_exps.expert_bytes
                    + l.ffn_up_exps.expert_bytes
                    + l.ffn_down_exps.expert_bytes) as u64
                + l.ffn_gate_shexp.map_or(0, |m| m.data.len() as u64)
                + l.ffn_up_shexp.map_or(0, |m| m.data.len() as u64)
                + l.ffn_down_shexp.map_or(0, |m| m.data.len() as u64);
        }
        bytes
    }

    /// Dequantizes the embedding vector for `token` into `out[..embed_dim]`.
    pub fn lookup_token_embd(&self, token: u32, out: &mut [f32]) {
        let tok = (token as usize).min(self.config.vocab_size - 1);
        let stride = self.token_embd.ty.row_bytes(self.token_embd.cols);
        let row = &self.token_embd.data[tok * stride..(tok + 1) * stride];
        dequantize_row(self.token_embd.ty, row, &mut out[..self.config.embed_dim]);
    }

    /// Gathers the `ple_n_heads` n-gram hash embedding rows for `token` given preceding
    /// sequence tokens (`prev_tokens` oldest-first, excluding `token`).
    pub fn lookup_ple_embd(&self, prev_tokens: &[u32], token: u32, out: &mut [f32]) {
        let Some(table) = self.per_layer_embd else {
            return;
        };
        let c = &self.config;
        let ng = c.ple_ngram_size;
        let per_gram = c.ple_heads_per_ngram;
        let eos = c.ple_eos_token_id as u64;
        let row_bytes = table.ty.row_bytes(table.cols);
        let hd = c.ple_head_dim;

        let mut ctx = [eos; 8];
        ctx[0] = token as u64;
        let mut cut = false;
        let n_prev = prev_tokens.len();
        for s in 1..ng {
            if !cut && s <= n_prev {
                let pt = prev_tokens[n_prev - s] as u64;
                if pt == eos {
                    cut = true;
                } else {
                    ctx[s] = pt;
                }
            } else {
                cut = true;
            }
        }

        for n in 2..=ng {
            let mut mixed = ctx[0].wrapping_mul(c.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(c.ple_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row_idx =
                    ((mixed % c.ple_head_vocab_sizes[h_i]) + c.ple_head_offsets[h_i]) as usize;
                let src = &table.data[row_idx * row_bytes..(row_idx + 1) * row_bytes];
                let dst = &mut out[h_i * hd..(h_i + 1) * hd];
                dequantize_row(table.ty, src, dst);
            }
        }
        if self.per_layer_embd_scale != 1.0 {
            scale_in_place(
                &mut out[..c.ple_n_heads * hd],
                self.per_layer_embd_scale,
                self.caps,
            );
        }
    }

    /// Evaluates the `n_experts_used` selected routed experts for `layer_idx` in parallel
    /// and writes their weighted sum to `out[..embed_dim]`. Shared by CPU & hybrid GPU offload.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_routed_experts(
        &self,
        layer_idx: usize,
        cur: &[f32],
        top_idx: &[usize],
        top_w: &[f32],
        out: &mut [f32],
        runner: &dyn ParallelRunner,
        scratch: &mut Qwen4MoeScratch,
    ) {
        let Some(layer) = self.layers.get(layer_idx) else {
            return;
        };
        self.eval_routed_experts_layer(layer, cur, top_idx, top_w, out, runner, scratch, true);
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_routed_experts_layer(
        &self,
        l: &Qwen4Layer<'_>,
        cur: &[f32],
        top_idx: &[usize],
        top_w: &[f32],
        out: &mut [f32],
        runner: &dyn ParallelRunner,
        scratch: &mut Qwen4MoeScratch,
        prepare_cur: bool,
    ) {
        let embed = self.config.embed_dim;
        let ff = self.config.ff_exp;
        if cur.len() < embed || out.len() < embed {
            return;
        }
        let k = top_idx.len().min(top_w.len()).min(scratch.slot_qs.len());
        if k == 0 {
            out[..embed].fill(0.0);
            return;
        }
        let caps = self.caps;

        if prepare_cur {
            prepare_quant_caps(
                cur,
                &mut scratch.cur_q,
                &[l.ffn_gate_exps.ty, l.ffn_up_exps.ty],
                caps,
            );
        }

        let gate_exps = l.ffn_gate_exps;
        let up_exps = l.ffn_up_exps;
        let down_exps = l.ffn_down_exps;
        let gates_addr = scratch.gates.as_mut_ptr() as usize;
        let outs_addr = scratch.outs.as_mut_ptr() as usize;
        let slot_qs_addr = scratch.slot_qs.as_mut_ptr() as usize;
        let cur_q: &QuantInput = &scratch.cur_q;
        let workers = runner.worker_count().max(1);

        // Single-worker fast path: contiguous sequential matvecs with L1-local buffers (no 16-row thrash).
        if workers == 1 {
            out[..embed].fill(0.0);
            for slot in 0..k {
                let eid = top_idx[slot];
                let gw = gate_exps.expert_slice(eid);
                let uw = up_exps.expert_slice(eid);
                let dw = down_exps.expert_slice(eid);
                let g_buf = &mut scratch.gates[..ff];
                let u_buf = &mut scratch.ups[..ff];
                let o_buf = &mut scratch.outs[..embed];
                matvec_row_range(gate_exps.ty, gw, embed, 0, ff, cur, cur_q, g_buf, caps);
                matvec_row_range(up_exps.ty, uw, embed, 0, ff, cur, cur_q, u_buf, caps);
                silu_mul_in_place(g_buf, u_buf, caps);
                prepare_quant_caps(g_buf, &mut scratch.slot_qs[0], &[down_exps.ty], caps);
                matvec_row_range(
                    down_exps.ty,
                    dw,
                    ff,
                    0,
                    embed,
                    g_buf,
                    &scratch.slot_qs[0],
                    o_buf,
                    caps,
                );
                axpy_f32_slice(&mut out[..embed], o_buf, top_w[slot], caps);
            }
            return;
        }

        // Flatten `(expert_slot, 16-row tile)` contiguously across every worker whenever `k` is not
        // an exact multiple of `workers`, eliminating idle cores and 2x tail stragglers while keeping
        // contiguous sequential weight streams and fusing weighted down reduction into `out` stripes.
        if k < workers || !k.is_multiple_of(workers) {
            const TILE: usize = 16;
            const STACK_CHUNK: usize = 256;
            let ff_tiles = ff.div_ceil(TILE);
            let total_ff = k * ff_tiles;
            runner.run_parallel(&|wid, total| {
                let n_w = total.max(1);
                let t_lo = wid * total_ff / n_w;
                let t_hi = (wid + 1) * total_ff / n_w;
                let mut u_buf = [0.0f32; STACK_CHUNK];
                let mut cur_t = t_lo;
                while cur_t < t_hi {
                    let slot = cur_t / ff_tiles;
                    let slot_end = ((slot + 1) * ff_tiles).min(t_hi);
                    let r0 = (cur_t % ff_tiles) * TILE;
                    let r1 = ((slot_end - slot * ff_tiles) * TILE).min(ff);
                    let eid = top_idx[slot];
                    let gw = gate_exps.expert_slice(eid);
                    let uw = up_exps.expert_slice(eid);
                    let mut tr0 = r0;
                    while tr0 < r1 {
                        let tr1 = (tr0 + STACK_CHUNK).min(r1);
                        let rlen = tr1 - tr0;
                        let g_dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (gates_addr as *mut f32).add(slot * ff + tr0),
                                rlen,
                            )
                        };
                        matvec_row_range(
                            gate_exps.ty,
                            gw,
                            embed,
                            tr0,
                            tr1,
                            cur,
                            cur_q,
                            g_dst,
                            caps,
                        );
                        matvec_row_range(
                            up_exps.ty,
                            uw,
                            embed,
                            tr0,
                            tr1,
                            cur,
                            cur_q,
                            &mut u_buf[..rlen],
                            caps,
                        );
                        silu_mul_in_place(g_dst, &u_buf[..rlen], caps);
                        tr0 = tr1;
                    }
                    cur_t = slot_end;
                }
            });
            let gates_ro = scratch.gates.as_ptr() as usize;
            if k * ff > 8_192 {
                runner.run_parallel(&|wid, total| {
                    let step = total.max(1);
                    let mut slot = wid;
                    while slot < k {
                        let g_full = unsafe {
                            core::slice::from_raw_parts((gates_ro as *const f32).add(slot * ff), ff)
                        };
                        let sq = unsafe { &mut *(slot_qs_addr as *mut QuantInput).add(slot) };
                        prepare_quant_caps(g_full, sq, &[down_exps.ty], caps);
                        slot += step;
                    }
                });
            } else {
                for slot in 0..k {
                    let g_full = &scratch.gates[slot * ff..(slot + 1) * ff];
                    prepare_quant_caps(g_full, &mut scratch.slot_qs[slot], &[down_exps.ty], caps);
                }
            }
            let slot_qs_ro = scratch.slot_qs.as_ptr() as usize;
            let out_addr = out.as_mut_ptr() as usize;
            let emb_tiles = embed.div_ceil(TILE);
            runner.run_parallel(&|wid, total| {
                let n_w = total.max(1);
                let t_lo = wid * emb_tiles / n_w;
                let t_hi = (wid + 1) * emb_tiles / n_w;
                if t_lo >= t_hi {
                    return;
                }
                let s0 = t_lo * TILE;
                let s1 = (t_hi * TILE).min(embed);
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add(s0), s1 - s0)
                };
                dst.fill(0.0);
                let mut o_buf = [0.0f32; STACK_CHUNK];
                for slot in 0..k {
                    let eid = top_idx[slot];
                    let w = top_w[slot];
                    let dw = down_exps.expert_slice(eid);
                    let g_full = unsafe {
                        core::slice::from_raw_parts((gates_ro as *const f32).add(slot * ff), ff)
                    };
                    let sq = unsafe { &*(slot_qs_ro as *const QuantInput).add(slot) };
                    let mut r0 = s0;
                    while r0 < s1 {
                        let r1 = (r0 + STACK_CHUNK).min(s1);
                        let rlen = r1 - r0;
                        matvec_row_range(
                            down_exps.ty,
                            dw,
                            ff,
                            r0,
                            r1,
                            g_full,
                            sq,
                            &mut o_buf[..rlen],
                            caps,
                        );
                        let off = r0 - s0;
                        axpy_f32_slice(&mut dst[off..off + rlen], &o_buf[..rlen], w, caps);
                        r0 = r1;
                    }
                }
            });
            return;
        }

        // Exact-divisor multi-worker fast path (`k % workers == 0`): single SMP barrier for
        // gate + up + SwiGLU + quant + down with contiguous sequential weight streams.
        let ups_addr = scratch.ups.as_mut_ptr() as usize;
        runner.run_parallel(&|wid, total| {
            let step = total.max(1);
            let mut slot = wid;
            while slot < k {
                let eid = top_idx[slot];
                let gw = gate_exps.expert_slice(eid);
                let uw = up_exps.expert_slice(eid);
                let g_dst = unsafe {
                    core::slice::from_raw_parts_mut((gates_addr as *mut f32).add(slot * ff), ff)
                };
                let u_dst = unsafe {
                    core::slice::from_raw_parts_mut((ups_addr as *mut f32).add(slot * ff), ff)
                };
                let o_dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (outs_addr as *mut f32).add(slot * embed),
                        embed,
                    )
                };
                let sq = unsafe { &mut *(slot_qs_addr as *mut QuantInput).add(slot) };

                matvec_row_range(gate_exps.ty, gw, embed, 0, ff, cur, cur_q, g_dst, caps);
                matvec_row_range(up_exps.ty, uw, embed, 0, ff, cur, cur_q, u_dst, caps);
                silu_mul_in_place(g_dst, u_dst, caps);
                prepare_quant_caps(g_dst, sq, &[down_exps.ty], caps);
                matvec_row_range(
                    down_exps.ty,
                    down_exps.expert_slice(eid),
                    ff,
                    0,
                    embed,
                    g_dst,
                    sq,
                    o_dst,
                    caps,
                );
                slot += step;
            }
        });

        out[..embed].fill(0.0);
        for slot in 0..k {
            let src = &scratch.outs[slot * embed..(slot + 1) * embed];
            axpy_f32_slice(&mut out[..embed], src, top_w[slot], caps);
        }
    }
}

/// Reusable zero-allocation scratchpad for grouped batched CPU MoE evaluation (`B = 1..=8`).
pub struct Qwen4GroupedMoeScratch {
    x_qs: [QuantInput; 8],
    mid_f32: Vec<f32>,
    mid_sq: Vec<QuantInput>,
    embed: usize,
    ff: usize,
}

impl Qwen4GroupedMoeScratch {
    pub fn new(embed: usize, ff: usize, _max_workers: usize) -> Self {
        const MAX_PAIRS: usize = 64; // <= 8 tokens * 8 routed experts
        let x_qs = core::array::from_fn(|_| QuantInput::with_max_dim(embed));
        let mut mid_sq = Vec::with_capacity(MAX_PAIRS);
        for _ in 0..MAX_PAIRS {
            mid_sq.push(QuantInput::with_max_dim(ff));
        }
        Self {
            x_qs,
            mid_f32: alloc::vec![0.0f32; MAX_PAIRS * ff],
            mid_sq,
            embed,
            ff,
        }
    }

    fn ensure(&mut self, embed: usize, ff: usize) {
        if embed == self.embed && ff == self.ff {
            return;
        }
        *self = Self::new(embed, ff, 1);
    }
}

impl<'a> Qwen4ExpModel<'a> {
    /// Evaluates unique missed experts for a batch of `b_tok` (`1..=8`) tokens on CPU with zero
    /// per-call heap allocations. Splits output rows evenly across all cores in disjoint cache-line
    /// stripes (`32` rows/core for `gate`/`up`, `128` rows/core for `down`) and processes 16/32-row
    /// L1D-resident weight tiles across all active tokens so every missed expert streams from DDR4
    /// exactly once per batch with zero reduction overhead and zero load-balance stragglers.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_routed_experts_grouped(
        &self,
        layer_idx: usize,
        cur_batch: &[f32], // [b_tok * embed]
        b_tok: usize,
        miss_eids: &[usize],
        miss_masks: &[u32],
        miss_weights: &[[f32; 8]],
        out: &mut [f32], // [b_tok * embed], zeroed by caller
        runner: &dyn ParallelRunner,
        scratch: &mut Qwen4GroupedMoeScratch,
    ) {
        let n_exp = miss_eids
            .len()
            .min(miss_masks.len())
            .min(miss_weights.len())
            .min(64);
        let b_tok = b_tok.min(8);
        if n_exp == 0 || b_tok == 0 {
            return;
        }
        let Some(l) = self.layers.get(layer_idx) else {
            return;
        };
        let embed = self.config.embed_dim;
        if cur_batch.len() < b_tok * embed || out.len() < b_tok * embed {
            return;
        }
        let ff = self.config.ff_exp;
        let caps = self.caps;
        let gate_exps = l.ffn_gate_exps;
        let up_exps = l.ffn_up_exps;
        let down_exps = l.ffn_down_exps;
        let workers = runner.worker_count().max(1);
        scratch.ensure(embed, ff);

        // Flatten active (expert, token) pairs once on stack (max 64 = 8 * 8).
        let mut exp_pstart = [0u8; 64];
        let mut exp_plen = [0u8; 64];
        let mut active_exps = [0u8; 64];
        let mut n_active_exps = 0usize;
        let mut pair_tok = [0u8; 64];
        let mut pair_wt = [0.0f32; 64];
        let mut n_pairs = 0usize;
        for e in 0..n_exp {
            exp_pstart[e] = n_pairs as u8;
            let m = miss_masks[e];
            let mut cnt = 0u8;
            for (t, &wt) in miss_weights[e].iter().enumerate().take(b_tok) {
                if ((m >> t) & 1) != 0 && n_pairs < 64 {
                    pair_tok[n_pairs] = t as u8;
                    pair_wt[n_pairs] = wt;
                    n_pairs += 1;
                    cnt += 1;
                }
            }
            exp_plen[e] = cnt;
            if cnt > 0 {
                active_exps[n_active_exps] = e as u8;
                n_active_exps += 1;
            }
        }
        if n_pairs == 0 {
            return;
        }

        // Quantize all B input rows once into preallocated buffers.
        let x_qs_addr = scratch.x_qs.as_mut_ptr() as usize;
        if b_tok >= 4 && workers >= 2 && embed >= 1024 {
            runner.run_parallel(&|wid, total| {
                let step = total.max(1);
                let mut t = wid;
                while t < b_tok {
                    let q = unsafe { &mut *(x_qs_addr as *mut QuantInput).add(t) };
                    prepare_quant_caps(
                        &cur_batch[t * embed..(t + 1) * embed],
                        q,
                        &[gate_exps.ty, up_exps.ty],
                        caps,
                    );
                    t += step;
                }
            });
        } else {
            for t in 0..b_tok {
                prepare_quant_caps(
                    &cur_batch[t * embed..(t + 1) * embed],
                    &mut scratch.x_qs[t],
                    &[gate_exps.ty, up_exps.ty],
                    caps,
                );
            }
        }

        let mid_addr = scratch.mid_f32.as_mut_ptr() as usize;
        let msq_addr = scratch.mid_sq.as_mut_ptr() as usize;
        let out_addr = out.as_mut_ptr() as usize;

        // Pass 1: gate + up + SwiGLU flattened across `(active_expert, 16-row tile)` so 100% of
        // workers stay evenly busy for any core count `1..=32` while unpacking each Q4_K/Q6_K
        // weight block ONCE across all active tokens for that expert.
        const FF_TILE: usize = 16;
        let ff_tiles = ff.div_ceil(FF_TILE);
        let total_ff_tiles = n_active_exps * ff_tiles;
        let pass1_work = |wid: usize, total: usize| {
            let n_w = total.max(1);
            let t_lo = wid * total_ff_tiles / n_w;
            let t_hi = (wid + 1) * total_ff_tiles / n_w;
            if t_lo >= t_hi {
                return;
            }
            let mut g_tile = [0.0f32; 8 * FF_TILE];
            let mut u_tile = [0.0f32; 8 * FF_TILE];
            let mut cur_t = t_lo;
            while cur_t < t_hi {
                let ae = cur_t / ff_tiles;
                let ae_end = ((ae + 1) * ff_tiles).min(t_hi);
                let r0 = (cur_t % ff_tiles) * FF_TILE;
                let r1 = ((ae_end - ae * ff_tiles) * FF_TILE).min(ff);
                let e = active_exps[ae] as usize;
                let plen = exp_plen[e] as usize;
                let ps = exp_pstart[e] as usize;
                let eid = miss_eids[e];
                let gw = gate_exps.expert_slice(eid);
                let uw = up_exps.expert_slice(eid);

                let mut x_f_arr: [&[f32]; 8] = [&[]; 8];
                let mut x_q_arr: [&QuantInput; 8] =
                    [unsafe { &*(x_qs_addr as *const QuantInput) }; 8];
                for k in 0..plen {
                    let t = pair_tok[ps + k] as usize;
                    x_f_arr[k] = &cur_batch[t * embed..(t + 1) * embed];
                    x_q_arr[k] = unsafe { &*(x_qs_addr as *const QuantInput).add(t) };
                }

                let mut tr0 = r0;
                while tr0 < r1 {
                    let tr1 = (tr0 + FF_TILE).min(r1);
                    let rlen = tr1 - tr0;
                    matmul_batch_row_range(
                        gate_exps.ty,
                        gw,
                        embed,
                        tr0,
                        tr1,
                        &x_f_arr[..plen],
                        &x_q_arr[..plen],
                        &mut g_tile[..plen * FF_TILE],
                        FF_TILE,
                        caps,
                    );
                    matmul_batch_row_range(
                        up_exps.ty,
                        uw,
                        embed,
                        tr0,
                        tr1,
                        &x_f_arr[..plen],
                        &x_q_arr[..plen],
                        &mut u_tile[..plen * FF_TILE],
                        FF_TILE,
                        caps,
                    );
                    if rlen == FF_TILE {
                        silu_mul_in_place(
                            &mut g_tile[..plen * FF_TILE],
                            &u_tile[..plen * FF_TILE],
                            caps,
                        );
                    }
                    for k in 0..plen {
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (mid_addr as *mut f32).add((ps + k) * ff + tr0),
                                rlen,
                            )
                        };
                        let base = k * FF_TILE;
                        if rlen != FF_TILE {
                            silu_mul_in_place(
                                &mut g_tile[base..base + rlen],
                                &u_tile[base..base + rlen],
                                caps,
                            );
                        }
                        dst.copy_from_slice(&g_tile[base..base + rlen]);
                    }
                    tr0 = tr1;
                }
                cur_t = ae_end;
            }
        };
        if workers > 1 {
            runner.run_parallel(&pass1_work);
        } else {
            pass1_work(0, 1);
        }

        // Pass 2: quantize all active SwiGLU intermediates (<= 64 * 512 f32s).
        if workers >= 2 && n_pairs > 4 {
            runner.run_parallel(&|wid, total| {
                let step = total.max(1);
                let mut pi = wid;
                while pi < n_pairs {
                    let g_full = unsafe {
                        core::slice::from_raw_parts((mid_addr as *const f32).add(pi * ff), ff)
                    };
                    let sq = unsafe { &mut *(msq_addr as *mut QuantInput).add(pi) };
                    prepare_quant_caps(g_full, sq, &[down_exps.ty], caps);
                    pi += step;
                }
            });
        } else {
            for pi in 0..n_pairs {
                let g_full = &scratch.mid_f32[pi * ff..(pi + 1) * ff];
                prepare_quant_caps(g_full, &mut scratch.mid_sq[pi], &[down_exps.ty], caps);
            }
        }

        // Pass 3: down projection directly into disjoint 16-row-aligned `out[t * embed + s0..s1]`
        // stripes, unpacking each down weight block once across all `plen` active tokens.
        const EMB_TILE: usize = 16;
        const DOWN_SUB: usize = 32;
        let emb_tiles = embed.div_ceil(EMB_TILE);
        let pass3_work = |wid: usize, total: usize| {
            let n_w = total.max(1);
            let t_lo = wid * emb_tiles / n_w;
            let t_hi = (wid + 1) * emb_tiles / n_w;
            if t_lo >= t_hi {
                return;
            }
            let s0 = t_lo * EMB_TILE;
            let s1 = (t_hi * EMB_TILE).min(embed);
            let mut o_tile = [0.0f32; 8 * DOWN_SUB];
            for &e_u8 in active_exps.iter().take(n_active_exps) {
                let e = e_u8 as usize;
                let plen = exp_plen[e] as usize;
                let ps = exp_pstart[e] as usize;
                let dw = down_exps.expert_slice(miss_eids[e]);
                let mut g_f_arr: [&[f32]; 8] = [&[]; 8];
                let mut sq_arr: [&QuantInput; 8] =
                    [unsafe { &*(msq_addr as *const QuantInput) }; 8];
                for k in 0..plen {
                    let pi = ps + k;
                    g_f_arr[k] = unsafe {
                        core::slice::from_raw_parts((mid_addr as *const f32).add(pi * ff), ff)
                    };
                    sq_arr[k] = unsafe { &*(msq_addr as *const QuantInput).add(pi) };
                }
                let mut r0 = s0;
                while r0 < s1 {
                    let r1 = (r0 + DOWN_SUB).min(s1);
                    let rlen = r1 - r0;
                    matmul_batch_row_range(
                        down_exps.ty,
                        dw,
                        ff,
                        r0,
                        r1,
                        &g_f_arr[..plen],
                        &sq_arr[..plen],
                        &mut o_tile[..plen * DOWN_SUB],
                        DOWN_SUB,
                        caps,
                    );
                    for k in 0..plen {
                        let pi = ps + k;
                        let t = pair_tok[pi] as usize;
                        let wt = pair_wt[pi];
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(t * embed + r0),
                                rlen,
                            )
                        };
                        let base = k * DOWN_SUB;
                        axpy_f32_slice(dst, &o_tile[base..base + rlen], wt, caps);
                    }
                    r0 = r1;
                }
            }
        };
        if workers > 1 {
            runner.run_parallel(&pass3_work);
        } else {
            pass3_work(0, 1);
        }
    }
}

impl<'a> Qwen4ExpModel<'a> {
    #[allow(clippy::too_many_arguments)]
    fn run_hc_mix(
        &self,
        hc_w: &Qwen4HcWeights<'_>,
        res_hc: &[f32],
        xn: &mut [f32],
        lo_inj: &mut [f32],
        gate: &mut [f32],
        mixed: &mut [f32],
        inject_out: Option<&mut [f32]>,
        q_in: &mut QuantInput,
        runner: &dyn ParallelRunner,
    ) {
        let c = &self.config;
        let embed = c.embed_dim;
        let hc = c.hc_count;
        let inv_hc = 1.0 / (hc as f32);
        let lr = c.hc_low_rank;
        let eps = c.rms_norm_eps;

        for s in 0..hc {
            let off = s * embed;
            rms_norm_slice(
                &res_hc[off..off + embed],
                &hc_w.norm[off..off + embed],
                eps,
                &mut xn[off..off + embed],
                self.caps,
            );
        }

        if let Some(di) = hc_w.down_inject {
            prepare_quant_caps(xn, q_in, &[di.ty], self.caps);
            matvec_par(di, xn, q_in, &mut lo_inj[..lr + hc], self.caps, runner);
            scale_in_place(&mut lo_inj[..lr + hc], inv_hc, self.caps);
            if let Some(inj) = inject_out {
                inj[..hc].copy_from_slice(&lo_inj[lr..lr + hc]);
            }
        } else {
            let down = hc_w.down.unwrap();
            let mut tys = [down.ty; 2];
            let n_ty = if let Some(iw) = hc_w.inject {
                tys[1] = iw.ty;
                2
            } else {
                1
            };
            prepare_quant_caps(xn, q_in, &tys[..n_ty], self.caps);
            matvec_par(down, xn, q_in, &mut lo_inj[..lr], self.caps, runner);
            scale_in_place(&mut lo_inj[..lr], inv_hc, self.caps);
            if let (Some(iw), Some(inj)) = (hc_w.inject, inject_out) {
                matvec_par(iw, xn, q_in, &mut inj[..hc], self.caps, runner);
                scale_in_place(&mut inj[..hc], inv_hc, self.caps);
            }
        }

        silu_in_place(&mut lo_inj[..lr], self.caps);
        prepare_quant_caps(&lo_inj[..lr], q_in, &[hc_w.up.ty], self.caps);
        matvec_par(hc_w.up, &lo_inj[..lr], q_in, gate, self.caps, runner);

        if hc == 0 {
            mixed[..embed].fill(0.0);
            return;
        }
        let hc_dim = hc * embed;
        sigmoid_mul_in_place(&mut xn[..hc_dim], &gate[..hc_dim], self.caps);
        mixed[..embed].copy_from_slice(&xn[..embed]);
        for s in 1..hc {
            let off = s * embed;
            add_in_place(&mut mixed[..embed], &xn[off..off + embed], self.caps);
        }
        scale_in_place(&mut mixed[..embed], inv_hc, self.caps);
    }

    #[inline]
    fn run_hc_combine(&self, res_hc: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let embed = self.config.embed_dim;
        let hc = self.config.hc_count;
        for s in 0..hc {
            let w = 2.0 * sigmoid(inject[s]);
            axpy_f32_slice(
                &mut res_hc[s * embed..(s + 1) * embed],
                &block_out[..embed],
                w,
                self.caps,
            );
        }
    }

    fn run_ple(
        &self,
        ple: &Qwen4PleWeights<'_>,
        state: &mut Qwen4ExpState,
        runner: &dyn ParallelRunner,
    ) {
        let c = &self.config;
        let embed = c.embed_dim;
        let hc = c.hc_count;
        let hc_dim = c.hc_dim;
        let eps = c.rms_norm_eps;
        let inv_sqrt_d = 1.0 / f32_sqrt(embed as f32);

        let pfx = state.dims.split_prefix(&mut state.scratch);
        let res_hc = pfx.res_hc;
        let ple_emb = pfx.ple_emb;
        let ple_ph = state.dims.split_ple(pfx.phase);
        let ple_key = ple_ph.ple_key;
        let ple_val = ple_ph.ple_val;
        let ple_gated = ple_ph.ple_gated;
        let ple_normed = ple_ph.ple_normed;
        let ple_qnorm = ple_ph.ple_qnorm;

        prepare_quant_caps(
            ple_emb,
            &mut state.quant_in,
            &[ple.key.ty, ple.value.ty],
            self.caps,
        );
        matvec_pair_par(
            ple.key,
            ple.value,
            ple_emb,
            &state.quant_in,
            ple_key,
            ple_val,
            self.caps,
            runner,
        );

        for s in 0..hc {
            let off = s * embed;
            rms_norm_in_place(
                &mut ple_key[off..off + embed],
                &ple.norm_key[off..off + embed],
                eps,
                self.caps,
            );
            rms_norm_slice(
                &res_hc[off..off + embed],
                &ple.norm_query[off..off + embed],
                eps,
                ple_qnorm,
                self.caps,
            );
            let dot = dot_f32_vec(&ple_key[off..off + embed], ple_qnorm, self.caps) * inv_sqrt_d;
            let sgn = if dot > 0.0 {
                1.0f32
            } else if dot < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let mag = f32_sqrt(if dot < 0.0 { -dot } else { dot }.max(1e-6));
            let gate = sigmoid(sgn * mag);
            let g_dst = &mut ple_gated[off..off + embed];
            g_dst.copy_from_slice(&ple_val[..embed]);
            scale_in_place(g_dst, gate, self.caps);
            rms_norm_slice(
                g_dst,
                &ple.norm_conv[off..off + embed],
                eps,
                &mut ple_normed[off..off + embed],
                self.caps,
            );
        }

        let kern = c.ple_conv_kernel;
        let dil = c.ple_ngram_size;
        let hist = state.ple_hist_len;
        let hpos = state.ple_hist_pos;
        let mut tap_bases = [0usize; 8];
        for (k, slot) in tap_bases
            .iter_mut()
            .enumerate()
            .take(kern.saturating_sub(1))
        {
            *slot = ((hpos + k * dil) % hist) * hc_dim;
        }
        let w = &ple.conv1d;
        if kern == 4 {
            let t0 = &state.ple_hist[tap_bases[0]..tap_bases[0] + hc_dim];
            let t1 = &state.ple_hist[tap_bases[1]..tap_bases[1] + hc_dim];
            let t2 = &state.ple_hist[tap_bases[2]..tap_bases[2] + hc_dim];
            let (w_chunks, _) = w[..hc_dim * 4].as_chunks::<4>();
            for (((((dst, &gated), &xn), (&h0, &h1)), &h2), wc) in res_hc[..hc_dim]
                .iter_mut()
                .zip(&ple_gated[..hc_dim])
                .zip(&ple_normed[..hc_dim])
                .zip(t0.iter().zip(t1))
                .zip(t2)
                .zip(w_chunks)
            {
                let acc = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * xn;
                *dst += gated + silu_fast(acc);
            }
        } else {
            for ch in 0..hc_dim {
                let wb = ch * kern;
                let mut acc = 0.0f32;
                for k in 0..kern.saturating_sub(1) {
                    acc += w[wb + k] * state.ple_hist[tap_bases[k] + ch];
                }
                let xn = ple_normed[ch];
                acc += w[wb + kern - 1] * xn;
                res_hc[ch] += ple_gated[ch] + silu(acc);
            }
        }
        if hist > 0 {
            let write_base = hpos * hc_dim;
            state.ple_hist[write_base..write_base + hc_dim].copy_from_slice(ple_normed);
            state.ple_hist_pos = (hpos + 1) % hist;
        }
    }

    fn run_deltanet(
        &self,
        dn: &Qwen4DeltaNetWeights<'_>,
        recr_slot: usize,
        state: &mut Qwen4ExpState,
        runner: &dyn ParallelRunner,
    ) {
        let c = &self.config;
        let conv_dim = c.ssm_conv_dim;
        let d_inner = c.ssm_d_inner;
        let d_conv = c.ssm_d_conv;
        let hist = d_conv - 1;
        let n_k = c.ssm_n_k_heads;
        let n_v = c.ssm_n_v_heads;
        let sd = c.ssm_d_state;
        let eps = c.rms_norm_eps;
        let caps = self.caps;

        let pfx = state.dims.split_prefix(&mut state.scratch);
        let cur = pfx.cur;
        let block_out = pfx.block_out;
        let dn_ph = state.dims.split_deltanet(pfx.phase);
        let qkv_buf = dn_ph.qkv_buf;
        let z_buf = dn_ph.z_buf;
        let ba_buf = dn_ph.ba_buf;
        let conv_out = dn_ph.conv_out;
        let ssm_out = dn_ph.ssm_out;

        // Quantize `cur` ONCE across qkv/gate and beta/alpha projections (eliminates 30 redundant quant passes/tok).
        {
            let mut tys = [GgmlType::F32; 4];
            let mut n_tys = 0usize;
            if let Some(m) = dn.qkv_gate {
                tys[n_tys] = m.ty;
                n_tys += 1;
            } else {
                tys[n_tys] = dn.qkv.unwrap().ty;
                n_tys += 1;
                tys[n_tys] = dn.gate.unwrap().ty;
                n_tys += 1;
            }
            if let Some(ba) = dn.beta_alpha {
                tys[n_tys] = ba.ty;
                n_tys += 1;
            } else {
                tys[n_tys] = dn.beta.unwrap().ty;
                n_tys += 1;
                tys[n_tys] = dn.alpha.unwrap().ty;
                n_tys += 1;
            }
            prepare_quant_caps(cur, &mut state.quant_in, &tys[..n_tys], caps);
        }

        if let Some(m) = dn.qkv_gate {
            matvec_par(
                m,
                cur,
                &state.quant_in,
                &mut qkv_buf[..conv_dim + d_inner],
                caps,
                runner,
            );
            z_buf.copy_from_slice(&qkv_buf[conv_dim..conv_dim + d_inner]);
        } else {
            let wqkv = dn.qkv.unwrap();
            let wg = dn.gate.unwrap();
            matvec_pair_par(
                wqkv,
                wg,
                cur,
                &state.quant_in,
                &mut qkv_buf[..conv_dim],
                z_buf,
                caps,
                runner,
            );
        }

        if let Some(ba) = dn.beta_alpha {
            matvec_row_range(
                ba.ty,
                ba.data,
                ba.cols,
                0,
                n_v * 2,
                cur,
                &state.quant_in,
                &mut ba_buf[..n_v * 2],
                caps,
            );
        } else {
            let wb = dn.beta.unwrap();
            let wa = dn.alpha.unwrap();
            matvec_row_range(
                wb.ty,
                wb.data,
                wb.cols,
                0,
                n_v,
                cur,
                &state.quant_in,
                &mut ba_buf[..n_v],
                caps,
            );
            matvec_row_range(
                wa.ty,
                wa.data,
                wa.cols,
                0,
                n_v,
                cur,
                &state.quant_in,
                &mut ba_buf[n_v..n_v * 2],
                caps,
            );
        }

        let mut beta = [0.0f32; 64];
        let mut decay = [0.0f32; 64];
        for h in 0..n_v {
            beta[h] = sigmoid(ba_buf[h]);
            let g = softplus(ba_buf[n_v + h] + dn.dt_bias[h]) * dn.ssm_a[h];
            decay[h] = f32_exp(g);
        }

        // Causal depthwise conv1d + vectorized SiLU (`conv_out = sum * sigmoid(sum)`).
        let cbase = recr_slot * conv_dim * hist;
        let cstate = &mut state.conv_states[cbase..cbase + conv_dim * hist];
        let cw = &dn.conv1d;
        if d_conv == 4 {
            let (s_chunks, _) = cstate.as_chunks_mut::<3>();
            let (w_chunks, _) = cw[..conv_dim * 4].as_chunks::<4>();
            for (((qkv_v, out_v), sc), wc) in qkv_buf[..conv_dim]
                .iter_mut()
                .zip(&mut conv_out[..conv_dim])
                .zip(s_chunks)
                .zip(w_chunks)
            {
                let x = *qkv_v;
                let s0 = sc[0];
                let s1 = sc[1];
                let s2 = sc[2];
                let sum = s0 * wc[0] + s1 * wc[1] + s2 * wc[2] + x * wc[3];
                sc[0] = s1;
                sc[1] = s2;
                sc[2] = x;
                *qkv_v = sum;
                *out_v = sum;
            }
        } else {
            for ch in 0..conv_dim {
                let x = qkv_buf[ch];
                let sb = ch * hist;
                let wb = ch * d_conv;
                let mut sum = 0.0f32;
                for k in 0..hist {
                    sum += cstate[sb + k] * cw[wb + k];
                }
                sum += x * cw[wb + hist];
                if hist > 0 {
                    for k in 0..hist - 1 {
                        cstate[sb + k] = cstate[sb + k + 1];
                    }
                    cstate[sb + hist - 1] = x;
                }
                qkv_buf[ch] = sum;
                conv_out[ch] = sum;
            }
        }
        sigmoid_mul_in_place(&mut conv_out[..conv_dim], &qkv_buf[..conv_dim], caps);

        let k_off = n_k * sd;
        let v_off = 2 * n_k * sd;
        for h in 0..n_k {
            l2_norm_in_place(&mut conv_out[h * sd..(h + 1) * sd], eps, caps);
            l2_norm_in_place(
                &mut conv_out[k_off + h * sd..k_off + (h + 1) * sd],
                eps,
                caps,
            );
        }

        // Gated DeltaNet recurrent step across n_v = 32 heads (parallelized across workers).
        // Crucial: ggml_gated_delta_net uses iq = iv % n_k, ik = iv % n_k (modulo, not iv / 2).
        let scale = 1.0 / f32_sqrt(sd as f32);
        let sbase = recr_slot * n_v * sd * sd;
        let s_addr = unsafe { state.ssm_states.as_mut_ptr().add(sbase) } as usize;
        let out_addr = ssm_out.as_mut_ptr() as usize;
        let conv_out_ro: &[f32] = conv_out;
        let z_buf_ro: &[f32] = z_buf;
        let ssm_norm: &[f32] = &dn.ssm_norm;

        let deltanet_work = |wid: usize, total: usize| {
            let mut h = wid;
            while h < n_v {
                let hk = h % n_k;
                let qh = &conv_out_ro[hk * sd..(hk + 1) * sd];
                let kh = &conv_out_ro[k_off + hk * sd..k_off + (hk + 1) * sd];
                let vh = &conv_out_ro[v_off + h * sd..v_off + (h + 1) * sd];
                let dec = decay[h];
                let bv = beta[h];
                let mat = unsafe {
                    core::slice::from_raw_parts_mut((s_addr as *mut f32).add(h * sd * sd), sd * sd)
                };
                let oh = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add(h * sd), sd)
                };
                for j in 0..sd {
                    let row = &mut mat[j * sd..(j + 1) * sd];
                    let pred = dot_f32_vec(row, kh, caps) * dec;
                    let d = (vh[j] - pred) * bv;
                    for (r, &k) in row.iter_mut().zip(kh) {
                        *r = *r * dec + d * k;
                    }
                    oh[j] = dot_f32_vec(row, qh, caps) * scale;
                }
                // Gated RMSNorm with sigmoid(z) (qwen4exp diff vs Qwen3.5 silu).
                rms_norm_in_place(oh, ssm_norm, eps, caps);
                let zh = &z_buf_ro[h * sd..(h + 1) * sd];
                sigmoid_mul_in_place(oh, zh, caps);
                h += total;
            }
        };
        if runner.worker_count() > 1 {
            runner.run_parallel(&deltanet_work);
        } else {
            deltanet_work(0, 1);
        }

        prepare_quant_caps(ssm_out, &mut state.quant_in, &[dn.ssm_out.ty], caps);
        matvec_par(
            dn.ssm_out,
            ssm_out,
            &state.quant_in,
            block_out,
            caps,
            runner,
        );
    }

    fn run_qsa(
        &self,
        qsa: &Qwen4QsaWeights<'_>,
        attn_slot: usize,
        pos: usize,
        state: &mut Qwen4ExpState,
        runner: &dyn ParallelRunner,
    ) {
        let c = &self.config;
        let nh = c.n_heads;
        let nkv = c.n_kv_heads;
        let hd = c.head_dim;
        let kv_dim = nkv * hd;
        let kv_group = nh / nkv;
        let half = c.rope_dim / 2;
        let eps = c.rms_norm_eps;
        let caps = self.caps;
        let seq_len = pos + 1;
        let rc = &self.rope_cos[pos * half..(pos + 1) * half];
        let rs = &self.rope_sin[pos * half..(pos + 1) * half];

        let pfx = state.dims.split_prefix(&mut state.scratch);
        let cur = pfx.cur;
        let block_out = pfx.block_out;
        let qph = state.dims.split_qsa(pfx.phase);

        // Quantize `cur` once across indexer projections and Q/K/V weights.
        {
            let mut tys = [
                qsa.wq.ty,
                qsa.wk.ty,
                qsa.wv.ty,
                GgmlType::F32,
                GgmlType::F32,
            ];
            let mut n_tys = 3usize;
            if let Some(m) = qsa.idx_k_proj {
                tys[n_tys] = m.ty;
                n_tys += 1;
            }
            if let Some(m) = qsa.idx_q_proj {
                tys[n_tys] = m.ty;
                n_tys += 1;
            }
            prepare_quant_caps(cur, &mut state.quant_in, &tys[..n_tys], caps);
        }

        // Update QSA pooled indexer key cache (exact mean-of-4 -> rms_norm -> IMRoPE(first_pos)).
        let use_sparse = if let (Some(ik_proj), Some(iq_proj)) = (qsa.idx_k_proj, qsa.idx_q_proj)
            && qsa.compress_ratio > 1
        {
            let kpool = qsa.compress_ratio;
            let id = c.idx_head_dim;
            let acc_base = attn_slot * id;
            matvec_row_range(
                ik_proj.ty,
                ik_proj.data,
                ik_proj.cols,
                0,
                id,
                cur,
                &state.quant_in,
                &mut qph.idx_k_raw[..id],
                caps,
            );
            let in_pool = pos % kpool;
            if in_pool == 0 {
                state.idx_pool_acc[acc_base..acc_base + id].copy_from_slice(&qph.idx_k_raw[..id]);
            } else {
                add_in_place(
                    &mut state.idx_pool_acc[acc_base..acc_base + id],
                    &qph.idx_k_raw[..id],
                    caps,
                );
            }
            if in_pool + 1 == kpool {
                let pool_idx = pos / kpool;
                let first_pos = pool_idx * kpool;
                let inv = 1.0 / (kpool as f32);
                let mut tmp = [0.0f32; 256];
                let t = &mut tmp[..id];
                t.copy_from_slice(&state.idx_pool_acc[acc_base..acc_base + id]);
                scale_in_place(t, inv, caps);
                rms_norm_in_place(t, &qsa.idx_k_norm, eps, caps);
                let frc = &self.rope_cos[first_pos * half..(first_pos + 1) * half];
                let frs = &self.rope_sin[first_pos * half..(first_pos + 1) * half];
                apply_rope_in_place(t, frc, frs, true, caps);
                let dst_off = (attn_slot * state.max_pools + pool_idx) * id;
                f32_to_f16_slice(t, &mut state.idx_pooled_k[dst_off..dst_off + id], caps);
            }

            let n_pool = (seq_len / kpool).min(state.max_pools);
            let top_pools = c.idx_top_k / kpool;
            if n_pool > top_pools {
                let inh = c.idx_n_heads;
                matvec_par(
                    iq_proj,
                    cur,
                    &state.quant_in,
                    &mut qph.idx_q[..inh * id],
                    caps,
                    runner,
                );
                for h in 0..inh {
                    let qh = &mut qph.idx_q[h * id..(h + 1) * id];
                    rms_norm_in_place(qh, &qsa.idx_q_norm, eps, caps);
                    apply_rope_in_place(qh, rc, rs, true, caps);
                }
                let iscale = 1.0 / f32_sqrt(id as f32);
                state.idx_scores.clear();
                let pbase = attn_slot * state.max_pools * id;
                for b in 0..n_pool {
                    let kp = &state.idx_pooled_k[pbase + b * id..pbase + (b + 1) * id];
                    let mut sc = 0.0f32;
                    let mut h = 0usize;
                    while h < inh {
                        let g_cnt = (inh - h).min(4);
                        let mut q_arr: [&[f32]; 4] = [&[]; 4];
                        for g in 0..g_cnt {
                            q_arr[g] = &qph.idx_q[(h + g) * id..(h + g + 1) * id];
                        }
                        let mut dots = [0.0f32; 4];
                        dot_f16_vec_group4(kp, &q_arr[..g_cnt], &mut dots, caps);
                        for &d in &dots[..g_cnt] {
                            if d > 0.0 {
                                sc += d;
                            }
                        }
                        h += g_cnt;
                    }
                    state.idx_scores.push((sc * iscale, b));
                }
                state.idx_scores.select_nth_unstable_by(top_pools, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                let n_words = n_pool.div_ceil(64);
                state.idx_pool_bits[..n_words].fill(0);
                for &(_, b) in &state.idx_scores[..top_pools] {
                    state.idx_pool_bits[b >> 6] |= 1u64 << (b & 63);
                }
                state.idx_sel_toks.clear();
                for (wi, &word_ro) in state.idx_pool_bits[..n_words].iter().enumerate() {
                    let mut w = word_ro;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let b = (wi << 6) + bit;
                        let base_t = b * kpool;
                        for off in 0..kpool {
                            state.idx_sel_toks.push(base_t + off);
                        }
                    }
                }
                for t in n_pool * kpool..seq_len {
                    state.idx_sel_toks.push(t);
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        matvec_qkv_par(
            qsa.wq,
            qsa.wk,
            qsa.wv,
            cur,
            &state.quant_in,
            qph.q_full,
            qph.k_buf,
            qph.v_buf,
            caps,
            runner,
        );

        // De-interleave [q_h (256) | gate_h (256)] per head, apply Q/K RMSNorm and partial NeoX IMRoPE.
        for h in 0..nh {
            let src = h * 2 * hd;
            let dst = h * hd;
            qph.q_buf[dst..dst + hd].copy_from_slice(&qph.q_full[src..src + hd]);
            qph.attn_gate[dst..dst + hd].copy_from_slice(&qph.q_full[src + hd..src + 2 * hd]);
            rms_norm_in_place(&mut qph.q_buf[dst..dst + hd], &qsa.q_norm, eps, caps);
            apply_rope_in_place(&mut qph.q_buf[dst..dst + hd], rc, rs, true, caps);
        }
        for h in 0..nkv {
            let dst = h * hd;
            rms_norm_in_place(&mut qph.k_buf[dst..dst + hd], &qsa.k_norm, eps, caps);
            apply_rope_in_place(&mut qph.k_buf[dst..dst + hd], rc, rs, true, caps);
        }

        let kv_layer_base = attn_slot * c.max_seq_len * kv_dim;
        let kv_pos_off = kv_layer_base + pos * kv_dim;
        f32_to_f16_slice(
            qph.k_buf,
            &mut state.k_cache[kv_pos_off..kv_pos_off + kv_dim],
            caps,
        );
        f32_to_f16_slice(
            qph.v_buf,
            &mut state.v_cache[kv_pos_off..kv_pos_off + kv_dim],
            caps,
        );

        let k_layer = &state.k_cache[kv_layer_base..kv_layer_base + seq_len * kv_dim];
        let v_layer = &state.v_cache[kv_layer_base..kv_layer_base + seq_len * kv_dim];
        let q_buf: &[f32] = qph.q_buf;
        let attn_gate: &[f32] = qph.attn_gate;
        let sel_toks: &[usize] = &state.idx_sel_toks;
        let out_addr = qph.attn_out.as_mut_ptr() as usize;
        let attn_scale = 1.0 / f32_sqrt(hd as f32);
        let workers = runner.worker_count().max(1);
        let group_max = (nh / workers).clamp(1, 4).min(kv_group.max(1));
        let sub_per_kv = kv_group.max(1).div_ceil(group_max);
        let total_jobs = nkv * sub_per_kv;

        // 64-position L1-resident Flash-GQA online softmax (eliminates 2–8 MiB `scores` heap buffer).
        let head_work = |wid: usize, total: usize| {
            const TILE: usize = 64;
            let mut job = wid;
            while job < total_jobs {
                let kv_h = job / sub_per_kv;
                let sub = job % sub_per_kv;
                let h_start = kv_h * kv_group + sub * group_max;
                let h_end = (h_start + group_max).min(((kv_h + 1) * kv_group).min(nh));
                if h_start >= h_end {
                    job += total;
                    continue;
                }
                let g_cnt = h_end - h_start;
                let kvh_off = kv_h * hd;
                let n_att = if use_sparse { sel_toks.len() } else { seq_len };

                let mut q_arr: [&[f32]; 4] = [&[]; 4];
                for (g, slot) in q_arr.iter_mut().enumerate().take(g_cnt) {
                    let h = h_start + g;
                    *slot = &q_buf[h * hd..(h + 1) * hd];
                }
                let q_group = &q_arr[..g_cnt];

                let out_span = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(h_start * hd),
                        g_cnt * hd,
                    )
                };
                out_span.fill(0.0);
                let mut out_storage: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
                let mut out_rest = out_span;
                for slot in out_storage.iter_mut().take(g_cnt) {
                    let (head, tail) = out_rest.split_at_mut(hd);
                    *slot = head;
                    out_rest = tail;
                }
                let out_group = &mut out_storage[..g_cnt];

                let mut m = [f32::NEG_INFINITY; 4];
                let mut l = [0.0f32; 4];
                let mut scores_tile = [[0.0f32; TILE]; 4];
                let mut t0 = 0usize;
                while t0 < n_att {
                    let step = (n_att - t0).min(TILE);
                    let mut tile_max = [f32::NEG_INFINITY; 4];
                    for i in 0..step {
                        let t = if use_sparse { sel_toks[t0 + i] } else { t0 + i };
                        let kh = &k_layer[t * kv_dim + kvh_off..t * kv_dim + kvh_off + hd];
                        let mut dots = [0.0f32; 4];
                        dot_f16_vec_group4(kh, q_group, &mut dots, caps);
                        for g in 0..g_cnt {
                            let s = dots[g] * attn_scale;
                            scores_tile[g][i] = s;
                            if s > tile_max[g] {
                                tile_max[g] = s;
                            }
                        }
                    }

                    for g in 0..g_cnt {
                        let m_new = if tile_max[g] > m[g] {
                            tile_max[g]
                        } else {
                            m[g]
                        };
                        if m_new == f32::NEG_INFINITY
                            && !scores_tile[g][..step].iter().any(|v| v.is_nan())
                        {
                            scores_tile[g][..step].fill(0.0);
                            continue;
                        }
                        if m_new > m[g] && l[g] > 0.0 {
                            let alpha = f32_exp(m[g] - m_new);
                            l[g] *= alpha;
                            scale_in_place(out_group[g], alpha, caps);
                        }
                        let tile_sum =
                            exp_sub_sum_in_place(&mut scores_tile[g][..step], m_new, caps);
                        l[g] += tile_sum;
                        m[g] = m_new;
                    }

                    for i in 0..step {
                        let mut w = [0.0f32; 4];
                        let mut any_nz = false;
                        for (g, w_slot) in w.iter_mut().enumerate().take(g_cnt) {
                            let wg = scores_tile[g][i];
                            *w_slot = wg;
                            if wg != 0.0 {
                                any_nz = true;
                            }
                        }
                        if any_nz {
                            let t = if use_sparse { sel_toks[t0 + i] } else { t0 + i };
                            let vh = &v_layer[t * kv_dim + kvh_off..t * kv_dim + kvh_off + hd];
                            axpy_f16_vec_group4(out_group, vh, &w, caps);
                        }
                    }
                    t0 += step;
                }

                for (g, out_h) in out_group.iter_mut().enumerate().take(g_cnt) {
                    let inv_l = if l[g] > 0.0 { 1.0 / l[g] } else { 0.0 };
                    scale_in_place(out_h, inv_l, caps);
                    let h = h_start + g;
                    let gh = &attn_gate[h * hd..(h + 1) * hd];
                    sigmoid_mul_in_place(out_h, gh, caps);
                }
                job += total;
            }
        };

        if seq_len >= 16 && runner.worker_count() > 1 {
            runner.run_parallel(&head_work);
        } else {
            head_work(0, 1);
        }

        prepare_quant_caps(qph.attn_out, &mut state.quant_in, &[qsa.wo.ty], caps);
        matvec_par(
            qsa.wo,
            qph.attn_out,
            &state.quant_in,
            block_out,
            caps,
            runner,
        );
    }

    fn run_moe_ffn(
        &self,
        l: &Qwen4Layer<'_>,
        state: &mut Qwen4ExpState,
        runner: &dyn ParallelRunner,
    ) {
        let c = &self.config;
        let ne = c.n_experts;
        let k = c.n_experts_used;
        let caps = self.caps;

        let pfx = state.dims.split_prefix(&mut state.scratch);
        let cur = pfx.cur;
        let block_out = pfx.block_out;
        let (router_logits, shexp_gate, shexp_up, shexp_out) = state.dims.split_moe(pfx.phase);

        // Quantize `cur` once across router, routed experts, and shared expert.
        {
            let mut tys = [
                l.ffn_gate_inp.ty,
                l.ffn_gate_exps.ty,
                l.ffn_up_exps.ty,
                GgmlType::F32,
                GgmlType::F32,
            ];
            let mut n_tys = 3usize;
            if let Some(m) = l.ffn_gate_shexp {
                tys[n_tys] = m.ty;
                n_tys += 1;
            }
            if let Some(m) = l.ffn_up_shexp {
                tys[n_tys] = m.ty;
                n_tys += 1;
            }
            prepare_quant_caps(cur, &mut state.moe_scratch.cur_q, &tys[..n_tys], caps);
        }

        // Router: softmax over all experts, top-k selection, renormalize.
        matvec_row_range(
            l.ffn_gate_inp.ty,
            l.ffn_gate_inp.data,
            l.ffn_gate_inp.cols,
            0,
            ne,
            cur,
            &state.moe_scratch.cur_q,
            &mut router_logits[..ne],
            caps,
        );
        softmax_in_place(&mut router_logits[..ne], caps);

        let mut top_idx = [0usize; 16];
        let mut top_w = [0.0f32; 16];
        let picked = crate::routecrack::select_top_k_indices(
            &router_logits[..ne],
            k,
            &mut top_idx,
            &mut top_w,
        );
        let mut w_sum = 0.0f32;
        for &w in &top_w[..picked] {
            w_sum += w;
        }
        // Matches llama.cpp build_moe_ffn F16 min-normal clamp (6.103515625e-5 = 2^-14).
        let inv_w = 1.0 / w_sum.max(f16_to_f32(0x0400));
        let scale = if c.expert_weights_scale != 0.0 {
            inv_w * c.expert_weights_scale
        } else {
            inv_w
        };
        for w in top_w.iter_mut().take(k) {
            *w *= scale;
        }

        self.eval_routed_experts_layer(
            l,
            cur,
            &top_idx[..k],
            &top_w[..k],
            block_out,
            runner,
            &mut state.moe_scratch,
            false,
        );

        // Sigmoid-gated shared expert.
        if let (Some(wg), Some(wu), Some(wd), Some(wgate_inp)) = (
            l.ffn_gate_shexp,
            l.ffn_up_shexp,
            l.ffn_down_shexp,
            l.ffn_gate_inp_shexp.as_deref(),
        ) {
            let sff = c.ff_shexp;
            matvec_pair_par(
                wg,
                wu,
                cur,
                &state.moe_scratch.cur_q,
                shexp_gate,
                shexp_up,
                caps,
                runner,
            );
            silu_mul_in_place(&mut shexp_gate[..sff], &shexp_up[..sff], caps);
            prepare_quant_caps(shexp_gate, &mut state.quant_in, &[wd.ty], caps);
            matvec_par(wd, shexp_gate, &state.quant_in, shexp_out, caps, runner);
            let sgate = sigmoid(dot_f32_vec(wgate_inp, cur, caps));
            axpy_f32_slice(
                &mut block_out[..c.embed_dim],
                &shexp_out[..c.embed_dim],
                sgate,
                caps,
            );
        }
    }

    pub fn forward_token(
        &self,
        token: u32,
        state: &mut Qwen4ExpState,
        runner: &dyn ParallelRunner,
        compute_logits: bool,
        logits_out: &mut [f32],
    ) -> Result<(), &'static str> {
        let c = &self.config;
        let pos = state.pos;
        if pos >= c.max_seq_len {
            return Err("KV cache context window full");
        }
        if compute_logits && logits_out.len() < c.vocab_size {
            return Err("logits buffer too small");
        }

        // Gather PLE n-gram embedding BEFORE pushing `token` to history.
        if c.ple_layer.is_some() {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            self.lookup_ple_embd(&state.token_history, token, pfx.ple_emb);
            state.token_history.push(token);
        }

        // Init hc parallel streams as identical copies of token embedding.
        {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            self.lookup_token_embd(token, pfx.cur);
            for s in 0..c.hc_count {
                let off = s * c.embed_dim;
                pfx.res_hc[off..off + c.embed_dim].copy_from_slice(pfx.cur);
            }
        }

        let mut inject = [0.0f32; 8];
        for il in 0..c.n_layers {
            if runner.worker_count() == 1 || (il & 3) == 0 {
                runner.poll_progress();
            }
            if runner.is_cancelled() {
                return Err(crate::model::CANCELLED_ERR);
            }
            let layer = &self.layers[il];
            if let Some(ple) = &layer.ple {
                self.run_ple(ple, state, runner);
            }

            {
                let pfx = state.dims.split_prefix(&mut state.scratch);
                let (hc_xn, hc_lo_inj, hc_gate) = state.dims.split_hc(pfx.phase);
                self.run_hc_mix(
                    &layer.hc_attn,
                    pfx.res_hc,
                    hc_xn,
                    hc_lo_inj,
                    hc_gate,
                    pfx.cur,
                    Some(&mut inject[..c.hc_count]),
                    &mut state.quant_in,
                    runner,
                );
            }

            match &layer.mixer {
                Qwen4Mixer::DeltaNet(dn) => self.run_deltanet(dn, layer.recr_slot, state, runner),
                Qwen4Mixer::Qsa(qsa) => self.run_qsa(qsa, layer.attn_slot, pos, state, runner),
            }

            {
                let pfx = state.dims.split_prefix(&mut state.scratch);
                self.run_hc_combine(pfx.res_hc, pfx.block_out, &inject[..c.hc_count]);
            }

            {
                let pfx = state.dims.split_prefix(&mut state.scratch);
                let (hc_xn, hc_lo_inj, hc_gate) = state.dims.split_hc(pfx.phase);
                self.run_hc_mix(
                    &layer.hc_ffn,
                    pfx.res_hc,
                    hc_xn,
                    hc_lo_inj,
                    hc_gate,
                    pfx.cur,
                    Some(&mut inject[..c.hc_count]),
                    &mut state.quant_in,
                    runner,
                );
            }

            self.run_moe_ffn(layer, state, runner);

            {
                let pfx = state.dims.split_prefix(&mut state.scratch);
                self.run_hc_combine(pfx.res_hc, pfx.block_out, &inject[..c.hc_count]);
            }
        }

        state.pos += 1;

        if compute_logits {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            let (hc_xn, hc_lo_inj, hc_gate) = state.dims.split_hc(pfx.phase);
            self.run_hc_mix(
                &self.output_hc,
                pfx.res_hc,
                hc_xn,
                hc_lo_inj,
                hc_gate,
                pfx.cur,
                None,
                &mut state.quant_in,
                runner,
            );
            prepare_quant_caps(pfx.cur, &mut state.quant_in, &[self.output.ty], self.caps);
            matvec_par(
                self.output,
                pfx.cur,
                &state.quant_in,
                &mut logits_out[..c.vocab_size],
                self.caps,
                runner,
            );
        }

        Ok(())
    }

    /// Advances the optional built-in `blk.{n_layers}` NextN/MTP QSA block for `(token, prev_res_hc)`
    /// at KV position `pos`, updating `state.res_hc` for chaining and optionally collapsing to `out_cur`.
    pub fn mtp_step_hidden(
        &self,
        token: u32,
        prev_res_hc: &[f32],
        pos: usize,
        state: &mut Qwen4ExpState,
        runner: &dyn ParallelRunner,
        out_cur: Option<&mut [f32]>,
    ) -> Result<(), &'static str> {
        let mtp = self.mtp.as_ref().ok_or("model has no MTP layer")?;
        let c = &self.config;
        let dim = c.embed_dim;
        if c.hc_count < 2 || prev_res_hc.len() < c.hc_dim {
            return Err("invalid MTP residual width");
        }
        if pos >= c.max_seq_len {
            return Err("MTP KV cache context window full");
        }
        let eps = c.rms_norm_eps;
        {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            let (hc_xn, mtp_eh_buf) = state.dims.split_mtp(pfx.phase);
            rms_norm_slice(
                &prev_res_hc[..c.hc_dim],
                &mtp.hnorm,
                eps,
                &mut hc_xn[..c.hc_dim],
                self.caps,
            );
            self.lookup_token_embd(token, &mut pfx.cur[..dim]);
            rms_norm_in_place(&mut pfx.cur[..dim], &mtp.enorm, eps, self.caps);
            for s in 0..c.hc_count {
                let eh_in = &mut mtp_eh_buf[s * 2 * dim..(s + 1) * 2 * dim];
                eh_in[..dim].copy_from_slice(&pfx.cur[..dim]);
                eh_in[dim..2 * dim].copy_from_slice(&hc_xn[s * dim..(s + 1) * dim]);
            }
            matmul_batch_rows_par(
                mtp.eh_proj,
                &mtp_eh_buf[..c.hc_count * 2 * dim],
                &mut state.mtp_eh_qs,
                c.hc_count,
                &mut pfx.res_hc[..c.hc_count * dim],
                self.caps,
                runner,
            );
        }
        let mut inject = [0.0f32; 8];
        {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            let (hc_xn, hc_lo_inj, hc_gate) = state.dims.split_hc(pfx.phase);
            self.run_hc_mix(
                &mtp.layer.hc_attn,
                pfx.res_hc,
                hc_xn,
                hc_lo_inj,
                hc_gate,
                pfx.cur,
                Some(&mut inject[..c.hc_count]),
                &mut state.quant_in,
                runner,
            );
        }
        let Qwen4Mixer::Qsa(qsa) = &mtp.layer.mixer else {
            return Err("MTP mixer is not QSA");
        };
        self.run_qsa(qsa, 0, pos, state, runner);
        {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            self.run_hc_combine(pfx.res_hc, pfx.block_out, &inject[..c.hc_count]);
        }
        {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            let (hc_xn, hc_lo_inj, hc_gate) = state.dims.split_hc(pfx.phase);
            self.run_hc_mix(
                &mtp.layer.hc_ffn,
                pfx.res_hc,
                hc_xn,
                hc_lo_inj,
                hc_gate,
                pfx.cur,
                Some(&mut inject[..c.hc_count]),
                &mut state.quant_in,
                runner,
            );
        }
        self.run_moe_ffn(&mtp.layer, state, runner);
        {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            self.run_hc_combine(pfx.res_hc, pfx.block_out, &inject[..c.hc_count]);
        }
        if let Some(dst) = out_cur {
            let pfx = state.dims.split_prefix(&mut state.scratch);
            let (hc_xn, hc_lo_inj, hc_gate) = state.dims.split_hc(pfx.phase);
            self.run_hc_mix(
                &mtp.hc_head,
                pfx.res_hc,
                hc_xn,
                hc_lo_inj,
                hc_gate,
                &mut dst[..dim],
                None,
                &mut state.quant_in,
                runner,
            );
        }
        Ok(())
    }
}
