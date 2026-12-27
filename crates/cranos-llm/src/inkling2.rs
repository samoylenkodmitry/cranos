//! Native bare-metal (`#![no_std]`) Inkling-2 & Inkling-2-Loop (Looped MoE) architecture
//! with Apple LoopCD (`arXiv:2610.02185`), batched prefill / speculative verification,
//! and exact short-convolution + KV-cache rollback for RouteCrack 2.0.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufFile};
use crate::math::{
    add_in_place, apply_loop_control_gate, axpy_f32_slice, exp_sub_sum_in_place, f32_exp, f32_ln,
    f32_sqrt, rms_norm_in_place, rms_norm_unit_in_place, rms_norm_unit_into, scale_in_place,
    sigmoid_mul_in_place, situ_into, softmax_in_place, sum_sq_slice, tanh_softcap_in_place,
};
use crate::model::{ParallelRunner, matmul_f32_batch_ptr};
use crate::quant::{
    QuantInput, SimdCaps, axpy_f16_vec_group4, dequantize_row, dot_f16_vec_group4, dot_f32_vec,
    f32_to_f16_slice, matmul_batch_row_range_ptr, matvec_row_range, needs_q8_0, needs_q8_k,
};

pub const INKLING2_MAX_BATCH: usize = 32;
pub const INKLING2_MAX_SPEC_BATCH: usize = 6;
const MAX_BLOCKS: usize = 8;
const CTRL_BATCH: usize = 8;

/// Apple LoopCD (`arXiv:2610.02185`) extrapolation mode for looped transformers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoopCdMode {
    /// Disabled: bit-identical baseline 3-pass inference.
    Off,
    /// Eq. 2 zero-overhead hidden-state extrapolation before Coda (`omega = 0.40`, `ref_pass = 1`).
    Hidden { omega: f32, ref_pass: usize },
    /// Eq. 3 fixed logit extrapolation with auxiliary Coda (`omega = 0.50`, `ref_pass = 0`).
    LogitsFixed { omega: f32, ref_pass: usize },
    /// Eq. 4 adaptive margin-gated logit extrapolation (`omega = 0.50`, `ref_pass = 0`).
    LogitsAdaptive { omega: f32, ref_pass: usize },
}

impl LoopCdMode {
    pub const fn off() -> Self {
        Self::Off
    }

    pub const fn hidden_default() -> Self {
        Self::Hidden {
            omega: 0.40,
            ref_pass: 1,
        }
    }

    pub const fn logits_fixed_default() -> Self {
        Self::LogitsFixed {
            omega: 0.50,
            ref_pass: 0,
        }
    }

    pub const fn logits_adaptive_default() -> Self {
        Self::LogitsAdaptive {
            omega: 0.50,
            ref_pass: 0,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "OFF",
            Self::Hidden { .. } => "Hidden",
            Self::LogitsFixed { .. } => "Logits",
            Self::LogitsAdaptive { .. } => "Adaptive",
        }
    }

    pub const fn uses_aux_epilogue(self) -> bool {
        matches!(self, Self::LogitsFixed { .. } | Self::LogitsAdaptive { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitsMode {
    None,
    Last,
    All,
}

#[derive(Clone, Copy, Debug)]
struct WeightMatrix<'a> {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    data: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
struct WeightMatrix3D<'a> {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    expert_bytes: usize,
    data: &'a [u8],
}

impl<'a> WeightMatrix3D<'a> {
    #[inline]
    fn expert(&self, e: usize) -> WeightMatrix<'a> {
        let start = e * self.expert_bytes;
        WeightMatrix {
            ty: self.ty,
            cols: self.cols,
            rows: self.rows,
            data: &self.data[start..start + self.expert_bytes],
        }
    }
}

#[derive(Clone, Debug)]
pub struct Inkling2Config {
    pub arch: String,
    pub name: String,
    pub n_phys: usize,
    pub n_slots: usize,
    pub loopcd_aux_base: usize,
    pub total_slots: usize,
    pub embed_dim: usize,
    pub n_ff_exp: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: Vec<usize>,
    pub n_heads: Vec<usize>,
    pub n_kv_heads: Vec<usize>,
    pub head_dim: usize,
    pub vocab_size_padded: usize,
    pub vocab_size_unpadded: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub attn_res_block_size: usize,
    pub shortconv_l_cache: usize,
    pub n_relative: usize,
    pub n_relative_extent: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub expert_weights_scale: f32,
    pub final_logit_softcapping: f32,
    pub is_loop: bool,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub gate_rank: usize,
    pub total_weight_bytes: u64,
}

impl Inkling2Config {
    #[inline]
    pub fn slot_phys(&self, il: usize) -> usize {
        if il < self.n_phys {
            il
        } else if il >= self.loopcd_aux_base {
            self.core_end + (il - self.loopcd_aux_base)
        } else {
            self.core_start + (il - self.n_phys) % (self.core_end - self.core_start)
        }
    }

    #[inline]
    pub fn max_kv_dim(&self) -> usize {
        self.n_kv_heads.iter().copied().max().unwrap_or(1) * self.head_dim
    }

    #[inline]
    pub fn max_q_dim(&self) -> usize {
        self.n_heads.iter().copied().max().unwrap_or(1) * self.head_dim
    }

    #[inline]
    pub fn max_ff_exp(&self) -> usize {
        self.n_ff_exp.iter().copied().max().unwrap_or(1)
    }

    #[inline]
    pub fn max_expert_used(&self) -> usize {
        self.n_expert_used.iter().copied().max().unwrap_or(1)
    }

    #[inline]
    pub fn conv_channels(&self) -> usize {
        2 * self.max_kv_dim() + 2 * self.embed_dim
    }
}

struct Inkling2LayerWeights<'a> {
    is_swa: bool,
    n_head: usize,
    n_head_kv: usize,
    n_ff_exp: usize,
    n_expert_used: usize,
    n_extent: usize,
    wq: WeightMatrix<'a>,
    wk: WeightMatrix<'a>,
    wv: WeightMatrix<'a>,
    wo: WeightMatrix<'a>,
    attn_gate: WeightMatrix<'a>,
    attn_rel: WeightMatrix<'a>,
    attn_sink_proj: WeightMatrix<'a>,
    attn_k_conv_proj: Option<WeightMatrix<'a>>,
    attn_v_conv_proj: Option<WeightMatrix<'a>>,
    attn_norm: Option<Vec<f32>>,
    attn_q_inp_norm: Option<Vec<f32>>,
    attn_k_inp_norm: Option<Vec<f32>>,
    attn_v_inp_norm: Option<Vec<f32>>,
    attn_q_clip: Vec<f32>,
    attn_rel_clip: Vec<f32>,
    attn_rel_bias: Vec<f32>,
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate_inp: WeightMatrix<'a>,
    exp_probs_b: Option<Vec<f32>>,
    ffn_gate_up_exps: WeightMatrix3D<'a>,
    ffn_down_exps: WeightMatrix3D<'a>,
}

struct LoopLayerWeights<'a> {
    msg_query: Vec<f32>,              // [4 * embed_dim]
    ctrl_down: [WeightMatrix<'a>; 4], // [2 * embed_dim, gate_rank]
    ctrl_gain: [WeightMatrix<'a>; 4], // [gate_rank, embed_dim]
    ctrl_forget: [WeightMatrix<'a>; 4],
}

pub struct Inkling2Model<'a> {
    pub config: Inkling2Config,
    pub caps: SimdCaps,
    token_embd: WeightMatrix<'a>,
    token_embd_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    output_norm: Vec<f32>,
    output: WeightMatrix<'a>,
    layers: Vec<Inkling2LayerWeights<'a>>,
    loop_layers: Vec<LoopLayerWeights<'a>>,
}

struct Inkling2MoeScratch {
    top_ids: [[usize; 16]; INKLING2_MAX_BATCH],
    top_ws: [[f32; 16]; INKLING2_MAX_BATCH],
    probs: Vec<f32>,
    sel: Vec<f32>,
    exp_to_group: Vec<u16>,
    active_experts: Vec<usize>,
    exp_tok_count: Vec<usize>,
    exp_toks: Vec<[u8; INKLING2_MAX_BATCH]>,
    exp_slots: Vec<[u16; INKLING2_MAX_BATCH]>,
    exp_weights: Vec<[f32; INKLING2_MAX_BATCH]>,
}

impl Inkling2MoeScratch {
    fn new(n_expert: usize, max_exp_used: usize) -> Self {
        let max_active = (INKLING2_MAX_BATCH * max_exp_used).min(n_expert).max(1);
        Self {
            top_ids: [[0usize; 16]; INKLING2_MAX_BATCH],
            top_ws: [[0.0f32; 16]; INKLING2_MAX_BATCH],
            probs: vec![0.0; n_expert],
            sel: vec![0.0; n_expert],
            exp_to_group: vec![u16::MAX; n_expert],
            active_experts: vec![0; max_active],
            exp_tok_count: vec![0; max_active],
            exp_toks: vec![[0u8; INKLING2_MAX_BATCH]; max_active],
            exp_slots: vec![[0u16; INKLING2_MAX_BATCH]; max_active],
            exp_weights: vec![[0.0f32; INKLING2_MAX_BATCH]; max_active],
        }
    }
}

#[derive(Clone, Copy)]
struct Inkling2ArenaDims {
    block_stride: usize,
    embed_dim: usize,
    q_len: usize,
    kv_len: usize,
    r_len: usize,
    sinks_len: usize,
    dyn_len: usize,
    router_len: usize,
    exp_hidden_len: usize,
    ctrl_cat_len: usize,
    ctrl_gate_len: usize,
    ctrl_vec_len: usize,
    has_loop: bool,
    has_loopcd_ref: bool,
}

struct Inkling2CoreSlices<'a> {
    cur: &'a mut [f32],
    blocks: &'a mut [f32],
    proj_out: &'a mut [f32],
    mix_norm_buf: &'a mut [f32],
    inputs: &'a mut [f32],
}

struct Inkling2AttnPhase<'a> {
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    r: &'a mut [f32],
    gate_attn: &'a mut [f32],
    sinks: &'a mut [f32],
    dyn_k: &'a mut [f32],
    dyn_v: &'a mut [f32],
    attn_out: &'a mut [f32],
}

struct Inkling2LoopSlices<'a> {
    prelude_cur: &'a mut [f32],
    prelude_blocks: &'a mut [f32],
    bank_blocks: &'a mut [f32],
    bank_out: &'a mut [f32],
    messages: &'a mut [f32],
    ctrl_cat: &'a mut [f32],
    ctrl_gate: &'a mut [f32],
    ctrl_gain: &'a mut [f32],
    ctrl_forget: &'a mut [f32],
    ref_cur: &'a mut [f32],
    ref_blocks: &'a mut [f32],
}

impl Inkling2ArenaDims {
    #[inline]
    fn split_core<'a>(&self, core: &'a mut [f32]) -> Inkling2CoreSlices<'a> {
        let bs = self.block_stride;
        let (cur, rest) = core.split_at_mut(bs);
        let (blocks, rest) = rest.split_at_mut(MAX_BLOCKS * bs);
        let (proj_out, rest) = rest.split_at_mut(bs);
        let (mix_norm_buf, inputs) = rest.split_at_mut((MAX_BLOCKS + 1) * self.embed_dim);
        Inkling2CoreSlices {
            cur,
            blocks,
            proj_out,
            mix_norm_buf,
            inputs: &mut inputs[..3 * bs],
        }
    }

    #[inline]
    fn split_attn<'a>(&self, phase: &'a mut [f32]) -> Inkling2AttnPhase<'a> {
        let (q, rest) = phase.split_at_mut(self.q_len);
        let (k, rest) = rest.split_at_mut(self.kv_len);
        let (v, rest) = rest.split_at_mut(self.kv_len);
        let (r, rest) = rest.split_at_mut(self.r_len);
        let (gate_attn, rest) = rest.split_at_mut(self.q_len);
        let (sinks, rest) = rest.split_at_mut(self.sinks_len);
        let (dyn_k, rest) = rest.split_at_mut(self.dyn_len);
        let (dyn_v, rest) = rest.split_at_mut(self.dyn_len);
        let (attn_out, _) = rest.split_at_mut(self.q_len);
        Inkling2AttnPhase {
            q,
            k,
            v,
            r,
            gate_attn,
            sinks,
            dyn_k,
            dyn_v,
            attn_out,
        }
    }

    #[inline]
    fn split_moe<'a>(&self, phase: &'a mut [f32]) -> (&'a mut [f32], &'a mut [f32]) {
        let (router_logits, rest) = phase.split_at_mut(self.router_len);
        let (exp_hidden, _) = rest.split_at_mut(self.exp_hidden_len);
        (router_logits, exp_hidden)
    }

    #[inline]
    fn split_loop<'a>(&self, arena: &'a mut [f32]) -> Inkling2LoopSlices<'a> {
        let bs = self.block_stride;
        if !self.has_loop {
            return Inkling2LoopSlices {
                prelude_cur: &mut [],
                prelude_blocks: &mut [],
                bank_blocks: &mut [],
                bank_out: &mut [],
                messages: &mut [],
                ctrl_cat: &mut [],
                ctrl_gate: &mut [],
                ctrl_gain: &mut [],
                ctrl_forget: &mut [],
                ref_cur: &mut [],
                ref_blocks: &mut [],
            };
        }
        let (prelude_cur, rest) = arena.split_at_mut(bs);
        let (prelude_blocks, rest) = rest.split_at_mut(MAX_BLOCKS * bs);
        let (bank_blocks, rest) = rest.split_at_mut(MAX_BLOCKS * bs);
        let (bank_out, rest) = rest.split_at_mut(bs);
        let (messages, rest) = rest.split_at_mut(4 * bs);
        let (ctrl_cat, rest) = rest.split_at_mut(self.ctrl_cat_len);
        let (ctrl_gate, rest) = rest.split_at_mut(self.ctrl_gate_len);
        let (ctrl_gain, rest) = rest.split_at_mut(self.ctrl_vec_len);
        let (ctrl_forget, rest) = rest.split_at_mut(self.ctrl_vec_len);
        let (ref_cur, ref_blocks) = if self.has_loopcd_ref {
            let (rc, rb) = rest.split_at_mut(bs);
            (rc, &mut rb[..MAX_BLOCKS * bs])
        } else {
            (&mut [][..], &mut [][..])
        };
        Inkling2LoopSlices {
            prelude_cur,
            prelude_blocks,
            bank_blocks,
            bank_out,
            messages,
            ctrl_cat,
            ctrl_gate,
            ctrl_gain,
            ctrl_forget,
            ref_cur,
            ref_blocks,
        }
    }
}

pub struct Inkling2State {
    pub pos: usize,
    pub max_seq_len: usize,
    pub loopcd_mode: LoopCdMode,
    slot_kv_cap: Vec<usize>,
    slot_kv_off: Vec<usize>,
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    conv_hist_len: usize,
    conv_slot_stride: usize,
    conv_total_len: usize,
    conv_state: Vec<f32>,
    conv_snaps: Vec<f32>, // [INKLING2_MAX_SPEC_BATCH * conv_total_len]

    // Consolidated zero-alloc scratch arenas (eliminates 30+ separate Vec allocs and 32–128 MiB scores buffer).
    dims: Inkling2ArenaDims,
    core_arena: Vec<f32>,
    phase_arena: Vec<f32>,
    loop_arena: Vec<f32>,
    ctrl_qs: Vec<QuantInput>,
    quant_in: [Vec<QuantInput>; 3],
    exp_quant_in: Vec<QuantInput>, // [max_expert_used.max(INKLING2_MAX_BATCH)]
    moe: Inkling2MoeScratch,
    pub logits_batch: Vec<f32>, // [INKLING2_MAX_BATCH * vocab_size_unpadded]
    logits_ref: Vec<f32>,       // [INKLING2_MAX_BATCH * vocab_size_unpadded]
}

impl Inkling2State {
    pub fn new(cfg: &Inkling2Config) -> Self {
        Self::new_with_quant_flags(cfg, true, true)
    }

    pub(crate) fn new_for_model(model: &Inkling2Model<'_>) -> Self {
        let mut want_q8_0 = needs_q8_0(model.output.ty);
        let mut want_q8_k = needs_q8_k(model.output.ty);
        for l in &model.layers {
            for ty in [
                l.wq.ty,
                l.wk.ty,
                l.wv.ty,
                l.wo.ty,
                l.attn_gate.ty,
                l.attn_rel.ty,
                l.attn_sink_proj.ty,
                l.ffn_gate_inp.ty,
                l.ffn_gate_up_exps.ty,
                l.ffn_down_exps.ty,
            ] {
                want_q8_0 |= needs_q8_0(ty);
                want_q8_k |= needs_q8_k(ty);
            }
            if let Some(m) = l.attn_k_conv_proj {
                want_q8_0 |= needs_q8_0(m.ty);
                want_q8_k |= needs_q8_k(m.ty);
            }
            if let Some(m) = l.attn_v_conv_proj {
                want_q8_0 |= needs_q8_0(m.ty);
                want_q8_k |= needs_q8_k(m.ty);
            }
        }
        for lw in &model.loop_layers {
            for c in 0..4 {
                for m in [lw.ctrl_down[c], lw.ctrl_gain[c], lw.ctrl_forget[c]] {
                    want_q8_0 |= needs_q8_0(m.ty);
                    want_q8_k |= needs_q8_k(m.ty);
                }
            }
        }
        Self::new_with_quant_flags(&model.config, want_q8_0, want_q8_k)
    }

    fn new_with_quant_flags(cfg: &Inkling2Config, want_q8_0: bool, want_q8_k: bool) -> Self {
        let embed_dim = cfg.embed_dim;
        let kv_dim = cfg.max_kv_dim();
        let q_dim = cfg.max_q_dim();
        let n_head = cfg.n_heads.iter().copied().max().unwrap_or(1);
        let n_head_kv = cfg.n_kv_heads.iter().copied().max().unwrap_or(1);
        let max_ff_exp = cfg.max_ff_exp();
        let max_exp_used = cfg.max_expert_used();
        let n_conv = cfg.shortconv_l_cache;
        let conv_hist_len = n_conv - 1;
        let conv_slot_stride = cfg.conv_channels() * conv_hist_len;
        let conv_total_len = cfg.total_slots * conv_slot_stride;

        // SWA slots get n_swa + INKLING2_MAX_BATCH slack so speculative rollback never
        // overwrites any live token inside the sliding window.
        let mut slot_kv_cap = Vec::with_capacity(cfg.total_slots);
        let mut slot_kv_off = Vec::with_capacity(cfg.total_slots);
        let mut total_kv_elems = 0usize;
        for il in 0..cfg.total_slots {
            let ip = cfg.slot_phys(il);
            let cap = if cfg.is_swa[ip] {
                cfg.max_seq_len.min(cfg.n_swa + INKLING2_MAX_BATCH)
            } else {
                cfg.max_seq_len
            };
            slot_kv_cap.push(cap);
            slot_kv_off.push(total_kv_elems);
            total_kv_elems += cap * kv_dim;
        }

        let max_q_in_dim = embed_dim.max(q_dim).max(max_ff_exp);
        let q8_0_in_dim = if want_q8_0 { max_q_in_dim } else { 0 };
        let q8_k_in_dim = if want_q8_k { max_q_in_dim } else { 0 };
        let make_qvec = || {
            let mut v = Vec::with_capacity(INKLING2_MAX_BATCH);
            for _ in 0..INKLING2_MAX_BATCH {
                v.push(QuantInput::with_capacities(q8_0_in_dim, q8_k_in_dim));
            }
            v
        };
        let exp_q_cnt = (INKLING2_MAX_BATCH * max_exp_used).max(INKLING2_MAX_BATCH);
        let q8_0_exp_dim = if want_q8_0 { max_ff_exp } else { 0 };
        let q8_k_exp_dim = if want_q8_k { max_ff_exp } else { 0 };
        let mut exp_quant_in = Vec::with_capacity(exp_q_cnt);
        for _ in 0..exp_q_cnt {
            exp_quant_in.push(QuantInput::with_capacities(q8_0_exp_dim, q8_k_exp_dim));
        }

        let block_stride = INKLING2_MAX_BATCH * embed_dim;
        let is_loop = cfg.is_loop;
        let has_loopcd_ref = is_loop && cfg.n_passes > 1;
        let q_len = INKLING2_MAX_BATCH * q_dim;
        let kv_len = INKLING2_MAX_BATCH * kv_dim;
        let r_len = INKLING2_MAX_BATCH * n_head * cfg.n_relative;
        let sinks_len = INKLING2_MAX_BATCH * n_head;
        let dyn_len = INKLING2_MAX_BATCH * n_head_kv * n_conv;
        let router_len = INKLING2_MAX_BATCH * cfg.n_expert;
        let exp_hidden_len = INKLING2_MAX_BATCH * max_exp_used * max_ff_exp;
        let ctrl_cat_len = CTRL_BATCH * 2 * embed_dim;
        let ctrl_gate_len = CTRL_BATCH * cfg.gate_rank.max(1);
        let ctrl_vec_len = CTRL_BATCH * embed_dim;

        let core_len = (MAX_BLOCKS + 5) * block_stride + (MAX_BLOCKS + 1) * embed_dim;
        let attn_phase_len = 3 * q_len + 2 * kv_len + r_len + sinks_len + 2 * dyn_len;
        let moe_phase_len = router_len + exp_hidden_len;
        let phase_len = attn_phase_len.max(moe_phase_len);
        let loop_len = if is_loop {
            let base = (2 * MAX_BLOCKS + 6) * block_stride
                + ctrl_cat_len
                + ctrl_gate_len
                + 2 * ctrl_vec_len;
            if has_loopcd_ref {
                base + (MAX_BLOCKS + 1) * block_stride
            } else {
                base
            }
        } else {
            0
        };

        let dims = Inkling2ArenaDims {
            block_stride,
            embed_dim,
            q_len,
            kv_len,
            r_len,
            sinks_len,
            dyn_len,
            router_len,
            exp_hidden_len,
            ctrl_cat_len,
            ctrl_gate_len,
            ctrl_vec_len,
            has_loop: is_loop,
            has_loopcd_ref,
        };

        Self {
            pos: 0,
            max_seq_len: cfg.max_seq_len,
            loopcd_mode: LoopCdMode::Off,
            slot_kv_cap,
            slot_kv_off,
            k_cache: vec![0u16; total_kv_elems],
            v_cache: vec![0u16; total_kv_elems],
            conv_hist_len,
            conv_slot_stride,
            conv_total_len,
            conv_state: vec![0.0f32; conv_total_len],
            conv_snaps: vec![0.0f32; INKLING2_MAX_SPEC_BATCH * conv_total_len],
            dims,
            core_arena: vec![0.0; core_len],
            phase_arena: vec![0.0; phase_len],
            loop_arena: if loop_len > 0 {
                vec![0.0; loop_len]
            } else {
                Vec::new()
            },
            ctrl_qs: if is_loop {
                let cmax = (2 * embed_dim).max(cfg.gate_rank);
                let cq0 = if want_q8_0 { cmax } else { 0 };
                let cqk = if want_q8_k { cmax } else { 0 };
                let mut qs = Vec::with_capacity(CTRL_BATCH);
                for _ in 0..CTRL_BATCH {
                    qs.push(QuantInput::with_capacities(cq0, cqk));
                }
                qs
            } else {
                Vec::new()
            },
            quant_in: [make_qvec(), make_qvec(), make_qvec()],
            exp_quant_in,
            moe: Inkling2MoeScratch::new(cfg.n_expert, max_exp_used),
            logits_batch: vec![0.0; INKLING2_MAX_BATCH * cfg.vocab_size_unpadded],
            logits_ref: if has_loopcd_ref {
                vec![0.0; INKLING2_MAX_BATCH * cfg.vocab_size_unpadded]
            } else {
                Vec::new()
            },
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.conv_state.fill(0.0);
        self.conv_snaps.fill(0.0);
    }

    /// Restores exact KV-cache position and short-conv state after batch step `step_idx`
    /// (`0 <= step_idx < batch_len`) during RouteCrack 2.0 partial acceptance rollback.
    pub fn rollback_to_batch_step(&mut self, step_idx: usize, new_pos: usize) {
        if let Some(start) = step_idx.checked_mul(self.conv_total_len)
            && let Some(end) = start.checked_add(self.conv_total_len)
            && end <= self.conv_snaps.len()
        {
            self.conv_state
                .copy_from_slice(&self.conv_snaps[start..end]);
            self.pos = new_pos.min(self.max_seq_len);
        }
    }

    #[inline]
    pub fn logits_for(&self, token_idx: usize, vocab_len: usize) -> &[f32] {
        let s = token_idx * vocab_len;
        &self.logits_batch[s..s + vocab_len]
    }
}

fn load_matrix<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<WeightMatrix<'a>, &'static str> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or("missing inkling2 weight tensor")?;
    let cols = info.dims[0];
    let rows = if info.n_dims >= 2 { info.dims[1] } else { 1 };
    Ok(WeightMatrix {
        ty: info.ty,
        cols,
        rows,
        data,
    })
}

fn load_matrix_3d<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<WeightMatrix3D<'a>, &'static str> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or("missing inkling2 3D expert tensor")?;
    let cols = info.dims[0];
    let rows = info.dims[1];
    let expert_bytes = info.ty.row_bytes(cols) * rows;
    Ok(WeightMatrix3D {
        ty: info.ty,
        cols,
        rows,
        expert_bytes,
        data,
    })
}

fn load_f32_flat_into(
    gguf: &GgufFile<'_>,
    name: &str,
    out: &mut Vec<f32>,
) -> Result<(), &'static str> {
    let (info, data) = gguf
        .tensor_bytes(name)
        .ok_or("missing inkling2 f32 tensor")?;
    let mut total = 1usize;
    for &dim in info.dims.iter().take(info.n_dims as usize) {
        total *= dim;
    }
    if info.ty == GgmlType::F32 && data.len() >= total.saturating_mul(4) {
        out.clear();
        out.reserve(total);
        out.extend(
            data[..total * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
        return Ok(());
    }
    let cols = info.dims[0];
    let rows = total / cols.max(1);
    let row_bytes = info.ty.row_bytes(cols);
    out.resize(total, 0.0);
    for r in 0..rows {
        let src = &data[r * row_bytes..(r + 1) * row_bytes];
        dequantize_row(info.ty, src, &mut out[r * cols..(r + 1) * cols]);
    }
    Ok(())
}

fn load_f32_flat(gguf: &GgufFile<'_>, name: &str) -> Result<Vec<f32>, &'static str> {
    let mut out = Vec::new();
    load_f32_flat_into(gguf, name, &mut out)?;
    Ok(out)
}

fn load_optional_f32_flat(gguf: &GgufFile<'_>, name: &str) -> Option<Vec<f32>> {
    load_f32_flat(gguf, name).ok()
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
fn blk_key<'b>(buf: &'b mut String, layer: usize, suffix: &str) -> &'b str {
    buf.clear();
    buf.push_str("blk.");
    push_usize(buf, layer);
    buf.push('.');
    buf.push_str(suffix);
    buf
}

#[inline]
fn loop_ctrl_key<'b>(buf: &'b mut String, layer: usize, cname: &str, suffix: &str) -> &'b str {
    buf.clear();
    buf.push_str("blk.");
    push_usize(buf, layer);
    buf.push_str(".loop_");
    buf.push_str(cname);
    buf.push('_');
    buf.push_str(suffix);
    buf
}

impl<'a> Inkling2Model<'a> {
    pub fn load(
        gguf: &GgufFile<'a>,
        arch: String,
        name: String,
        max_seq_len: usize,
    ) -> Result<Self, &'static str> {
        let mut key_buf = String::with_capacity(64);
        let n_phys = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "block_count"))
            .ok_or("missing block_count")? as usize;
        let embed_dim = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "embedding_length"))
            .ok_or("missing embedding_length")? as usize;
        let n_expert = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "expert_count"))
            .ok_or("missing expert_count")? as usize;
        let head_dim = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "attention.key_length"))
            .ok_or("missing key_length")? as usize;
        if n_phys == 0 || embed_dim == 0 || n_expert == 0 || head_dim == 0 {
            return Err("inkling2: zero model dimension");
        }

        let mut u32_tmp = Vec::with_capacity(n_phys);
        let mut load_u32_vec =
            |suffix: &str, err: &'static str| -> Result<Vec<usize>, &'static str> {
                let to_usize_vec = |src: &[u32]| {
                    let mut out = Vec::with_capacity(src.len());
                    for &v in src {
                        out.push(v as usize);
                    }
                    out
                };
                if let Some(s) = gguf
                    .get_arch_u32_slice(&arch, suffix)
                    .or_else(|| gguf.get_u32_slice(arch_key(&mut key_buf, &arch, suffix)))
                {
                    return Ok(to_usize_vec(s));
                }
                if gguf.read_arch_u32_or_array_into(&arch, suffix, n_phys, &mut u32_tmp)
                    || gguf.read_u32_or_array_into(
                        arch_key(&mut key_buf, &arch, suffix),
                        n_phys,
                        &mut u32_tmp,
                    )
                {
                    return Ok(to_usize_vec(&u32_tmp));
                }
                Err(err)
            };
        let n_heads = load_u32_vec("attention.head_count", "missing head_count")?;
        let n_kv_heads = load_u32_vec("attention.head_count_kv", "missing head_count_kv")?;
        if n_heads.contains(&0) || n_kv_heads.contains(&0) {
            return Err("inkling2: zero attention head count");
        }
        let n_ff_exp = load_u32_vec(
            "expert_feed_forward_length",
            "missing expert_feed_forward_length",
        )?;
        let n_expert_used = load_u32_vec("expert_used_count", "missing expert_used_count")?;
        if n_expert_used.iter().any(|&k| k > 16 || k > n_expert) {
            return Err("inkling2: expert_used_count exceeds supported bounds");
        }

        let is_swa: Vec<bool> = {
            let k = arch_key(&mut key_buf, &arch, "attention.sliding_window_pattern");
            if let Some(s) = gguf.get_bool_slice(k) {
                s.to_vec()
            } else {
                gguf.get_bool_array(k)
                    .ok_or("missing sliding_window_pattern")?
            }
        };
        if is_swa.len() != n_phys {
            return Err("inkling2: sliding_window_pattern length mismatch");
        }

        let rms_norm_eps = gguf
            .get_f32(arch_key(
                &mut key_buf,
                &arch,
                "attention.layer_norm_rms_epsilon",
            ))
            .unwrap_or(1e-6);
        let qk_clip = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "attention.qk_clip"))
            .ok_or("missing qk_clip")?;
        let attn_res_block_size = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "attn_res.block_size"))
            .ok_or("missing attn_res.block_size")? as usize;
        let shortconv_l_cache = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "shortconv.l_cache"))
            .ok_or("missing shortconv.l_cache")? as usize;
        if attn_res_block_size == 0
            || shortconv_l_cache < 2
            || n_phys.div_ceil(attn_res_block_size) > MAX_BLOCKS
        {
            return Err("inkling2: invalid block_size or shortconv_l_cache");
        }
        let n_relative = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "attention.relative_length"))
            .ok_or("missing relative_length")? as usize;
        let n_relative_extent = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "attention.relative_extent"))
            .ok_or("missing relative_extent")? as usize;
        let relative_clip = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "attention.relative_clip"))
            .ok_or("missing relative_clip")?;
        let log_scale_floor = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "attention.log_scale_floor"))
            .ok_or("missing log_scale_floor")? as usize;
        let log_scale_alpha = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "attention.log_scale_alpha"))
            .ok_or("missing log_scale_alpha")?;
        let n_swa = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "attention.sliding_window"))
            .ok_or("missing sliding_window")? as usize;
        let situ_beta = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "activation.situ_beta"))
            .ok_or("missing situ_beta")?;
        let situ_linear_beta = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "activation.situ_linear_beta"))
            .ok_or("missing situ_linear_beta")?;
        let expert_weights_scale = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "expert_weights_scale"))
            .unwrap_or(1.0);
        let final_logit_softcapping = gguf
            .get_f32(arch_key(&mut key_buf, &arch, "final_logit_softcapping"))
            .unwrap_or(0.0);

        let token_embd = load_matrix(gguf, "token_embd.weight")?;
        let token_embd_norm = load_f32_flat(gguf, "token_embd_norm.weight")?;
        let output_res_query = load_f32_flat(gguf, "output_res_query.weight")?;
        let output_norm = load_f32_flat(gguf, "output_norm.weight")?;
        let output = load_matrix(gguf, "output.weight")?;

        let vocab_size_padded = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "vocab_size"))
            .map(|v| v as usize)
            .unwrap_or(token_embd.rows);
        let vocab_size_unpadded = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "vocab_size_unpadded"))
            .map(|v| v as usize)
            .unwrap_or(vocab_size_padded);

        let ctx_len = gguf
            .get_u64(arch_key(&mut key_buf, &arch, "context_length"))
            .map(|v| (v as usize).min(max_seq_len))
            .unwrap_or(max_seq_len);

        let is_loop = arch == "inkling2_loop";
        let (core_start, core_end, n_passes, gate_rank) = if is_loop {
            let cs = gguf
                .get_u64(arch_key(&mut key_buf, &arch, "loop.start"))
                .ok_or("missing loop.start")? as usize;
            let ce = gguf
                .get_u64(arch_key(&mut key_buf, &arch, "loop.end"))
                .ok_or("missing loop.end")? as usize;
            let np = gguf
                .get_u64(arch_key(&mut key_buf, &arch, "loop.count"))
                .ok_or("missing loop.count")? as usize;
            let gr = gguf
                .get_u64(arch_key(&mut key_buf, &arch, "loop.gate_rank"))
                .ok_or("missing loop.gate_rank")? as usize;
            if ce <= cs || ce > n_phys || np == 0 {
                return Err("inkling2: invalid loop bounds");
            }
            (cs, ce, np, gr)
        } else {
            (0, 0, 1, 0)
        };

        let n_slots = if is_loop {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };
        let loopcd_aux_base = n_slots;
        let total_slots = if is_loop && n_passes > 1 {
            n_slots + (n_phys - core_end)
        } else {
            n_slots
        };

        let mut total_weight_bytes = (token_embd.data.len() + output.data.len()) as u64;
        let mut layers = Vec::with_capacity(n_phys);
        let mut conv_raw = Vec::new();
        for i in 0..n_phys {
            let swa = is_swa[i];
            let wq = load_matrix(gguf, blk_key(&mut key_buf, i, "attn_q.weight"))?;
            let wk = load_matrix(gguf, blk_key(&mut key_buf, i, "attn_k.weight"))?;
            let wv = load_matrix(gguf, blk_key(&mut key_buf, i, "attn_v.weight"))?;
            let wo = load_matrix(gguf, blk_key(&mut key_buf, i, "attn_output.weight"))?;
            let attn_gate = load_matrix(gguf, blk_key(&mut key_buf, i, "attn_gate.weight"))?;
            let attn_rel = load_matrix(gguf, blk_key(&mut key_buf, i, "attn_rel.weight"))?;
            let attn_sink_proj =
                load_matrix(gguf, blk_key(&mut key_buf, i, "attn_sink_proj.weight"))?;

            let (
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_k_conv_proj,
                attn_v_conv_proj,
            ) = if swa {
                (
                    Some(load_f32_flat(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_norm.weight"),
                    )?),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            } else {
                (
                    None,
                    Some(load_f32_flat(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_q_inp_norm.weight"),
                    )?),
                    Some(load_f32_flat(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_k_inp_norm.weight"),
                    )?),
                    Some(load_f32_flat(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_v_inp_norm.weight"),
                    )?),
                    Some(load_matrix(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_k_conv_proj.weight"),
                    )?),
                    Some(load_matrix(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_v_conv_proj.weight"),
                    )?),
                )
            };

            let attn_q_clip = load_f32_flat(gguf, blk_key(&mut key_buf, i, "attn_q_clip.weight"))?;
            let attn_rel_clip =
                load_f32_flat(gguf, blk_key(&mut key_buf, i, "attn_rel_clip.weight"))?;
            let attn_rel_bias =
                load_f32_flat(gguf, blk_key(&mut key_buf, i, "attn_rel_bias.weight"))?;
            let kv_dim_i = n_kv_heads[i] * head_dim;
            let (attn_k_conv, attn_v_conv, attn_post_conv, ffn_post_conv) =
                if shortconv_l_cache == 4 {
                    load_f32_flat_into(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_k_conv.weight"),
                        &mut conv_raw,
                    )?;
                    let kc = transpose_conv4_weights(&conv_raw, kv_dim_i);
                    load_f32_flat_into(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_v_conv.weight"),
                        &mut conv_raw,
                    )?;
                    let vc = transpose_conv4_weights(&conv_raw, kv_dim_i);
                    load_f32_flat_into(
                        gguf,
                        blk_key(&mut key_buf, i, "attn_post_conv.weight"),
                        &mut conv_raw,
                    )?;
                    let apc = transpose_conv4_weights(&conv_raw, embed_dim);
                    load_f32_flat_into(
                        gguf,
                        blk_key(&mut key_buf, i, "ffn_post_conv.weight"),
                        &mut conv_raw,
                    )?;
                    let fpc = transpose_conv4_weights(&conv_raw, embed_dim);
                    (kc, vc, apc, fpc)
                } else {
                    (
                        load_f32_flat(gguf, blk_key(&mut key_buf, i, "attn_k_conv.weight"))?,
                        load_f32_flat(gguf, blk_key(&mut key_buf, i, "attn_v_conv.weight"))?,
                        load_f32_flat(gguf, blk_key(&mut key_buf, i, "attn_post_conv.weight"))?,
                        load_f32_flat(gguf, blk_key(&mut key_buf, i, "ffn_post_conv.weight"))?,
                    )
                };
            let attn_res_query = if i > 0 {
                Some(load_f32_flat(
                    gguf,
                    blk_key(&mut key_buf, i, "attn_res_query.weight"),
                )?)
            } else {
                None
            };
            let ffn_res_query =
                load_f32_flat(gguf, blk_key(&mut key_buf, i, "ffn_res_query.weight"))?;
            let ffn_norm = load_f32_flat(gguf, blk_key(&mut key_buf, i, "ffn_norm.weight"))?;
            let ffn_gate_inp = load_matrix(gguf, blk_key(&mut key_buf, i, "ffn_gate_inp.weight"))?;
            let exp_probs_b =
                load_optional_f32_flat(gguf, blk_key(&mut key_buf, i, "exp_probs_b.bias"));
            let ffn_gate_up_exps =
                load_matrix_3d(gguf, blk_key(&mut key_buf, i, "ffn_gate_up_exps.weight"))?;
            let ffn_down_exps =
                load_matrix_3d(gguf, blk_key(&mut key_buf, i, "ffn_down_exps.weight"))?;

            total_weight_bytes += (wq.data.len()
                + wk.data.len()
                + wv.data.len()
                + wo.data.len()
                + attn_gate.data.len()
                + attn_rel.data.len()
                + attn_sink_proj.data.len()
                + ffn_gate_inp.data.len()
                + ffn_gate_up_exps.data.len()
                + ffn_down_exps.data.len()) as u64;

            layers.push(Inkling2LayerWeights {
                is_swa: swa,
                n_head: n_heads[i],
                n_head_kv: n_kv_heads[i],
                n_ff_exp: n_ff_exp[i],
                n_expert_used: n_expert_used[i],
                n_extent: if swa { n_swa } else { n_relative_extent },
                wq,
                wk,
                wv,
                wo,
                attn_gate,
                attn_rel,
                attn_sink_proj,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_norm,
                attn_q_inp_norm,
                attn_k_inp_norm,
                attn_v_inp_norm,
                attn_q_clip,
                attn_rel_clip,
                attn_rel_bias,
                attn_k_conv,
                attn_v_conv,
                attn_post_conv,
                ffn_post_conv,
                attn_res_query,
                ffn_res_query,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_up_exps,
                ffn_down_exps,
            });
        }

        let mut loop_layers = Vec::new();
        if is_loop {
            loop_layers.reserve(core_end - core_start);
            let ctrls = ["q", "k", "v", "ffn"];
            for il in core_start..core_end {
                let msg_query =
                    load_f32_flat(gguf, blk_key(&mut key_buf, il, "loop_msg_query.weight"))?;
                let mut ctrl_down = [layers[0].ffn_gate_inp; 4];
                let mut ctrl_gain = [layers[0].ffn_gate_inp; 4];
                let mut ctrl_forget = [layers[0].ffn_gate_inp; 4];
                for (c, &cname) in ctrls.iter().enumerate() {
                    ctrl_down[c] = load_matrix(
                        gguf,
                        loop_ctrl_key(&mut key_buf, il, cname, "ctrl_down.weight"),
                    )?;
                    ctrl_gain[c] = load_matrix(
                        gguf,
                        loop_ctrl_key(&mut key_buf, il, cname, "ctrl_gain.weight"),
                    )?;
                    ctrl_forget[c] = load_matrix(
                        gguf,
                        loop_ctrl_key(&mut key_buf, il, cname, "ctrl_forget.weight"),
                    )?;
                    total_weight_bytes += (ctrl_down[c].data.len()
                        + ctrl_gain[c].data.len()
                        + ctrl_forget[c].data.len())
                        as u64;
                }
                loop_layers.push(LoopLayerWeights {
                    msg_query,
                    ctrl_down,
                    ctrl_gain,
                    ctrl_forget,
                });
            }
        }

        Ok(Self {
            config: Inkling2Config {
                arch,
                name,
                n_phys,
                n_slots,
                loopcd_aux_base,
                total_slots,
                embed_dim,
                n_ff_exp,
                n_expert,
                n_expert_used,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size_padded,
                vocab_size_unpadded,
                max_seq_len: ctx_len,
                rms_norm_eps,
                attn_res_block_size,
                shortconv_l_cache,
                n_relative,
                n_relative_extent,
                qk_clip,
                relative_clip,
                log_scale_floor,
                log_scale_alpha,
                n_swa,
                is_swa,
                situ_beta,
                situ_linear_beta,
                expert_weights_scale,
                final_logit_softcapping,
                is_loop,
                core_start,
                core_end,
                n_passes,
                gate_rank,
                total_weight_bytes,
            },
            caps: SimdCaps::detect(),
            token_embd,
            token_embd_norm,
            output_res_query,
            output_norm,
            output,
            layers,
            loop_layers,
        })
    }

    /// Active weight bytes read per generated token (for bandwidth telemetry).
    pub fn bytes_per_token(&self) -> u64 {
        let mut bytes = self.output.data.len() as u64;
        for il in 0..self.config.n_slots {
            let ip = self.config.slot_phys(il);
            let l = &self.layers[ip];
            bytes += (l.wq.data.len()
                + l.wk.data.len()
                + l.wv.data.len()
                + l.wo.data.len()
                + l.attn_gate.data.len()
                + l.attn_rel.data.len()
                + l.attn_sink_proj.data.len()
                + l.ffn_gate_inp.data.len()
                + l.n_expert_used
                    * (l.ffn_gate_up_exps.expert_bytes + l.ffn_down_exps.expert_bytes))
                as u64;
        }
        bytes
    }

    fn prepare_batch_quant(
        src: &[f32],
        dim: usize,
        b: usize,
        q_in: &mut [QuantInput],
        types: &[GgmlType],
        caps: SimdCaps,
    ) {
        let mut want_q8_0 = false;
        let mut want_q8_k = false;
        for &ty in types {
            if needs_q8_0(ty) {
                want_q8_0 = true;
            }
            if needs_q8_k(ty) {
                want_q8_k = true;
            }
        }
        if !want_q8_0 && !want_q8_k {
            return;
        }
        for t in 0..b {
            let x = &src[t * dim..(t + 1) * dim];
            if want_q8_0 {
                q_in[t].prepare_q8_0(x);
            }
            if want_q8_k {
                q_in[t].prepare_q8_k_fast(x, caps);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_batch_parallel(
        &self,
        w: WeightMatrix<'_>,
        x_buf: &[f32],
        q_in: &[QuantInput],
        b: usize,
        out_buf: &mut [f32],
        out_rows_limit: usize,
        runner: &dyn ParallelRunner,
    ) {
        let rows = out_rows_limit.min(w.rows);
        let cols = w.cols;
        let mut x_f32s: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
        let mut x_qs: [&QuantInput; INKLING2_MAX_BATCH] = [&q_in[0]; INKLING2_MAX_BATCH];
        for t in 0..b {
            x_f32s[t] = &x_buf[t * cols..(t + 1) * cols];
            x_qs[t] = &q_in[t];
        }
        let xf = &x_f32s[..b];
        let xq = &x_qs[..b];
        let caps = self.caps;
        let workers = runner.worker_count().max(1);
        let out_addr = out_buf.as_mut_ptr() as usize;
        if b > 1
            && w.ty == GgmlType::F32
            && (w.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
            && w.data.len() >= rows * cols * 4
        {
            let wf =
                unsafe { core::slice::from_raw_parts(w.data.as_ptr() as *const f32, rows * cols) };
            if workers == 1 || rows < 64 {
                unsafe {
                    matmul_f32_batch_ptr(
                        wf,
                        cols,
                        0,
                        rows,
                        x_buf,
                        cols,
                        b,
                        out_addr as *mut f32,
                        rows,
                    );
                }
                return;
            }
            runner.run_parallel(&|wid, total| {
                let chunk_raw = rows.div_ceil(total);
                let chunk = ((chunk_raw + 3) & !3).max(4);
                let start = (wid * chunk).min(rows);
                let end = (start + chunk).min(rows);
                if start < end {
                    unsafe {
                        matmul_f32_batch_ptr(
                            wf,
                            cols,
                            start,
                            end,
                            x_buf,
                            cols,
                            b,
                            out_addr as *mut f32,
                            rows,
                        );
                    }
                }
            });
            return;
        }
        if workers == 1 || rows < 64 {
            unsafe {
                matmul_batch_row_range_ptr(
                    w.ty,
                    w.data,
                    cols,
                    0,
                    rows,
                    xf,
                    xq,
                    out_addr as *mut f32,
                    rows,
                    caps,
                );
            }
            return;
        }
        runner.run_parallel(&|wid, total| {
            let chunk_raw = rows.div_ceil(total);
            let chunk = ((chunk_raw + 3) & !3).max(4);
            let start = (wid * chunk).min(rows);
            let end = (start + chunk).min(rows);
            if start < end {
                unsafe {
                    matmul_batch_row_range_ptr(
                        w.ty,
                        w.data,
                        cols,
                        start,
                        end,
                        xf,
                        xq,
                        out_addr as *mut f32,
                        rows,
                        caps,
                    );
                }
            }
        });
    }

    /// Runs `1..=INKLING2_MAX_BATCH` sequential tokens in a single batched pass.
    /// When `save_conv_snaps` is true (`b <= INKLING2_MAX_SPEC_BATCH`), saves per-step
    /// short-conv snapshots so `state.rollback_to_batch_step(k, pos)` is 100% exact.
    pub fn forward_batch(
        &self,
        tokens: &[u32],
        state: &mut Inkling2State,
        runner: &dyn ParallelRunner,
        logits_mode: LogitsMode,
        save_conv_snaps: bool,
    ) -> Result<(), &'static str> {
        let b = tokens.len();
        if b == 0 {
            return Ok(());
        }
        if b > INKLING2_MAX_BATCH {
            return Err("inkling2: batch exceeds INKLING2_MAX_BATCH");
        }
        if save_conv_snaps && b > INKLING2_MAX_SPEC_BATCH {
            return Err("inkling2: snapshot batch exceeds INKLING2_MAX_SPEC_BATCH");
        }
        let base_pos = state.pos;
        if base_pos + b > self.config.max_seq_len {
            return Err("inkling2: KV cache context window full");
        }

        let embed_dim = self.config.embed_dim;
        let eps = self.config.rms_norm_eps;
        let emb_stride = self.token_embd.ty.row_bytes(self.token_embd.cols);

        // 1. Embeddings + token_embd_norm + log-scale tau(pos)
        let mut tau = [1.0f32; INKLING2_MAX_BATCH];
        {
            let core = state.dims.split_core(&mut state.core_arena);
            for t in 0..b {
                let tok = (tokens[t] as usize).min(self.config.vocab_size_padded - 1);
                let emb_row = &self.token_embd.data[tok * emb_stride..(tok + 1) * emb_stride];
                let dst = &mut core.cur[t * embed_dim..(t + 1) * embed_dim];
                dequantize_row(self.token_embd.ty, emb_row, dst);
                rms_norm_in_place(dst, &self.token_embd_norm, eps, self.caps);

                let ratio = ((base_pos + t + 1) as f32) / (self.config.log_scale_floor as f32);
                if ratio > 1.0 {
                    tau[t] = 1.0 + self.config.log_scale_alpha * f32_ln(ratio);
                }
            }
        }

        let mut blocks_len = 0usize;
        let n_phys = self.config.n_phys;

        if !self.config.is_loop {
            for il in 0..n_phys {
                if runner.is_cancelled() {
                    return Err(crate::model::CANCELLED_ERR);
                }
                self.run_layer(
                    il,
                    il,
                    b,
                    base_pos,
                    &tau,
                    state,
                    &mut blocks_len,
                    None,
                    save_conv_snaps,
                    runner,
                );
            }
            self.run_output_head(b, state, blocks_len, logits_mode, false, runner);
            state.pos = base_pos + b;
            return Ok(());
        }

        let core_start = self.config.core_start;
        let core_end = self.config.core_end;
        let n_passes = self.config.n_passes;
        let loopcd = state.loopcd_mode;
        let (capture_ref, ref_pass) = match loopcd {
            LoopCdMode::Off => (false, usize::MAX),
            LoopCdMode::Hidden { omega, ref_pass }
            | LoopCdMode::LogitsFixed { omega, ref_pass }
            | LoopCdMode::LogitsAdaptive { omega, ref_pass } => (
                omega != 0.0 && n_passes > 1 && ref_pass + 1 < n_passes,
                ref_pass,
            ),
        };

        // 2a. Prelude (layers 0..core_start)
        for il in 0..core_start {
            if runner.is_cancelled() {
                return Err(crate::model::CANCELLED_ERR);
            }
            self.run_layer(
                il,
                il,
                b,
                base_pos,
                &tau,
                state,
                &mut blocks_len,
                None,
                save_conv_snaps,
                runner,
            );
        }

        // Save prelude state (every loop pass starts from here)
        let active_len = b * embed_dim;
        let bs = state.dims.block_stride;
        let prelude_blocks_len = blocks_len;
        {
            let core = state.dims.split_core(&mut state.core_arena);
            let lp = state.dims.split_loop(&mut state.loop_arena);
            lp.prelude_cur[..active_len].copy_from_slice(&core.cur[..active_len]);
            for bi in 0..prelude_blocks_len {
                let off = bi * bs;
                lp.prelude_blocks[off..off + active_len]
                    .copy_from_slice(&core.blocks[off..off + active_len]);
            }
        }

        // 2b. Looped core passes
        let mut ref_blocks_len = 0usize;
        for pass in 0..n_passes {
            let mut bank_len = 0usize;
            if pass > 0 {
                // bank = blocks[prelude_blocks_len + 1 .. blocks_len], bank_out = cur
                let bank_start = prelude_blocks_len + 1;
                let core = state.dims.split_core(&mut state.core_arena);
                let lp = state.dims.split_loop(&mut state.loop_arena);
                if bank_start < blocks_len {
                    bank_len = blocks_len - bank_start;
                    for bi in 0..bank_len {
                        let dst_off = bi * bs;
                        let src_off = (bank_start + bi) * bs;
                        lp.bank_blocks[dst_off..dst_off + active_len]
                            .copy_from_slice(&core.blocks[src_off..src_off + active_len]);
                    }
                }
                lp.bank_out[..active_len].copy_from_slice(&core.cur[..active_len]);
                // Reset cur and blocks back to prelude
                core.cur[..active_len].copy_from_slice(&lp.prelude_cur[..active_len]);
                blocks_len = prelude_blocks_len;
                for bi in 0..prelude_blocks_len {
                    let off = bi * bs;
                    core.blocks[off..off + active_len]
                        .copy_from_slice(&lp.prelude_blocks[off..off + active_len]);
                }
            }

            for ip in core_start..core_end {
                if runner.is_cancelled() {
                    return Err(crate::model::CANCELLED_ERR);
                }
                let il = if pass == 0 {
                    ip
                } else {
                    n_phys + (pass - 1) * (core_end - core_start) + (ip - core_start)
                };
                if pass == 0 {
                    self.run_layer(
                        il,
                        ip,
                        b,
                        base_pos,
                        &tau,
                        state,
                        &mut blocks_len,
                        None,
                        save_conv_snaps,
                        runner,
                    );
                } else {
                    let loop_idx = ip - core_start;
                    let loop_w = &self.loop_layers[loop_idx];
                    // Compute 4 cross-pass messages via depth attention over previous pass bank
                    {
                        let core = state.dims.split_core(&mut state.core_arena);
                        let lp = state.dims.split_loop(&mut state.loop_arena);
                        mix_into_contiguous(
                            lp.bank_blocks,
                            bank_len,
                            bs,
                            &lp.bank_out[..active_len],
                            &loop_w.msg_query,
                            4,
                            b,
                            embed_dim,
                            core.mix_norm_buf,
                            lp.messages,
                            bs,
                            self.caps,
                        );
                    }
                    self.run_layer(
                        il,
                        ip,
                        b,
                        base_pos,
                        &tau,
                        state,
                        &mut blocks_len,
                        Some(loop_idx),
                        save_conv_snaps,
                        runner,
                    );
                }
            }

            if capture_ref && pass == ref_pass {
                let core = state.dims.split_core(&mut state.core_arena);
                let lp = state.dims.split_loop(&mut state.loop_arena);
                lp.ref_cur[..active_len].copy_from_slice(&core.cur[..active_len]);
                ref_blocks_len = blocks_len;
                for bi in 0..ref_blocks_len {
                    let off = bi * bs;
                    lp.ref_blocks[off..off + active_len]
                        .copy_from_slice(&core.blocks[off..off + active_len]);
                }
            }
        }

        // 2c. Apple LoopCD-Hidden (Eq. 2): zero-overhead hidden-state extrapolation before Coda
        if let LoopCdMode::Hidden { omega, .. } = loopcd
            && capture_ref
        {
            let core = state.dims.split_core(&mut state.core_arena);
            let lp = state.dims.split_loop(&mut state.loop_arena);
            extrapolate_in_place(
                &mut core.cur[..active_len],
                &lp.ref_cur[..active_len],
                omega,
            );
            let lim = blocks_len.min(ref_blocks_len);
            for bi in prelude_blocks_len..lim {
                let off = bi * bs;
                extrapolate_in_place(
                    &mut core.blocks[off..off + active_len],
                    &lp.ref_blocks[off..off + active_len],
                    omega,
                );
            }
        }

        // 2d. Epilogue / Coda (layers core_end..n_phys)
        for il in core_end..n_phys {
            if runner.is_cancelled() {
                return Err(crate::model::CANCELLED_ERR);
            }
            self.run_layer(
                il,
                il,
                b,
                base_pos,
                &tau,
                state,
                &mut blocks_len,
                None,
                save_conv_snaps,
                runner,
            );
        }

        // 3. Output head (primary)
        self.run_output_head(b, state, blocks_len, logits_mode, false, runner);

        // 3b. Apple LoopCD-Logits (Eq. 3 Fixed / Eq. 4 Adaptive margin-gated)
        if capture_ref && loopcd.uses_aux_epilogue() {
            let (omega, adaptive) = match loopcd {
                LoopCdMode::LogitsFixed { omega, .. } => (omega, false),
                LoopCdMode::LogitsAdaptive { omega, .. } => (omega, true),
                _ => unreachable!(),
            };
            // Always advance aux Coda slots (KV + conv) so state stays synced across positions.
            let mut aux_blocks_len = ref_blocks_len;
            {
                let core = state.dims.split_core(&mut state.core_arena);
                let lp = state.dims.split_loop(&mut state.loop_arena);
                core.cur[..active_len].copy_from_slice(&lp.ref_cur[..active_len]);
                for bi in 0..aux_blocks_len {
                    let off = bi * bs;
                    core.blocks[off..off + active_len]
                        .copy_from_slice(&lp.ref_blocks[off..off + active_len]);
                }
            }
            for ip in core_end..n_phys {
                if runner.is_cancelled() {
                    return Err(crate::model::CANCELLED_ERR);
                }
                let il_aux = self.config.loopcd_aux_base + (ip - core_end);
                self.run_layer(
                    il_aux,
                    ip,
                    b,
                    base_pos,
                    &tau,
                    state,
                    &mut aux_blocks_len,
                    None,
                    save_conv_snaps,
                    runner,
                );
            }
            if logits_mode != LogitsMode::None {
                self.run_output_head(b, state, aux_blocks_len, logits_mode, true, runner);
                let vocab = self.config.vocab_size_unpadded;
                let (t_start, t_end) = match logits_mode {
                    LogitsMode::Last => (b - 1, b),
                    LogitsMode::All => (0, b),
                    LogitsMode::None => (0, 0),
                };
                let mut exp_chunk = [0.0f32; 256];
                for t in t_start..t_end {
                    let zr = &mut state.logits_batch[t * vocab..(t + 1) * vocab];
                    let z1 = &state.logits_ref[t * vocab..(t + 1) * vocab];
                    let mut w = omega;
                    if adaptive {
                        let (max1, max2) = top2_values(zr);
                        if max1.is_finite() {
                            let mut sum_exp = 0.0f64;
                            let mut off = 0usize;
                            while off < vocab {
                                let len = (vocab - off).min(exp_chunk.len());
                                exp_chunk[..len].copy_from_slice(&zr[off..off + len]);
                                sum_exp +=
                                    exp_sub_sum_in_place(&mut exp_chunk[..len], max1, self.caps)
                                        as f64;
                                off += len;
                            }
                            if sum_exp > 0.0 && sum_exp.is_finite() {
                                let p1 = (1.0 / sum_exp) as f32;
                                let p2 = if max2.is_finite() {
                                    (f32_exp(max2 - max1) as f64 / sum_exp) as f32
                                } else {
                                    0.0
                                };
                                let margin = (p1 - p2).clamp(0.0, 1.0);
                                w = omega * (1.0 - margin);
                            }
                        }
                    }
                    extrapolate_in_place(zr, z1, w);
                }
            }
        }

        state.pos = base_pos + b;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        il: usize,
        ip: usize,
        b: usize,
        base_pos: usize,
        tau: &[f32; INKLING2_MAX_BATCH],
        state: &mut Inkling2State,
        blocks_len: &mut usize,
        loop_idx: Option<usize>,
        save_conv_snaps: bool,
        runner: &dyn ParallelRunner,
    ) {
        if b > 1 || (il & 1) == 0 {
            runner.poll_progress();
        }
        let layer = &self.layers[ip];
        let embed_dim = self.config.embed_dim;
        let head_dim = self.config.head_dim;
        let n_head = layer.n_head;
        let n_head_kv = layer.n_head_kv;
        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let n_rel = self.config.n_relative;
        let n_conv = self.config.shortconv_l_cache;
        let eps = self.config.rms_norm_eps;
        let active_len = b * embed_dim;
        let is_swa = layer.is_swa;
        let bs = state.dims.block_stride;
        let shared_inp = is_swa && loop_idx.is_none();

        // Attention inputs: SWA mixes 1 query, full-attn mixes 3 (Q, K, V)
        {
            let core = state.dims.split_core(&mut state.core_arena);
            if let Some(res_q) = &layer.attn_res_query {
                if is_swa {
                    mix_single_into(
                        core.blocks,
                        *blocks_len,
                        bs,
                        &core.cur[..active_len],
                        res_q,
                        b,
                        embed_dim,
                        core.mix_norm_buf,
                        &mut core.inputs[..active_len],
                        self.caps,
                    );
                    if loop_idx.is_some() {
                        let (a, bc) = core.inputs.split_at_mut(bs);
                        let (b_inp, c_inp) = bc.split_at_mut(bs);
                        b_inp[..active_len].copy_from_slice(&a[..active_len]);
                        c_inp[..active_len].copy_from_slice(&a[..active_len]);
                    }
                } else {
                    mix_into_contiguous(
                        core.blocks,
                        *blocks_len,
                        bs,
                        &core.cur[..active_len],
                        res_q,
                        3,
                        b,
                        embed_dim,
                        core.mix_norm_buf,
                        core.inputs,
                        bs,
                        self.caps,
                    );
                }
            } else {
                core.inputs[..active_len].copy_from_slice(&core.cur[..active_len]);
                if !is_swa || loop_idx.is_some() {
                    core.inputs[bs..bs + active_len].copy_from_slice(&core.cur[..active_len]);
                    core.inputs[2 * bs..2 * bs + active_len]
                        .copy_from_slice(&core.cur[..active_len]);
                }
            }

            // Cross-pass loop controllers on Q, K, V inputs (pass > 0)
            if let Some(lidx) = loop_idx {
                let lw = &self.loop_layers[lidx];
                let lp = state.dims.split_loop(&mut state.loop_arena);
                for j in 0..3 {
                    apply_control(
                        &mut core.inputs[j * bs..j * bs + active_len],
                        &lp.messages[j * bs..j * bs + active_len],
                        lw,
                        j,
                        b,
                        embed_dim,
                        lp.ctrl_cat,
                        lp.ctrl_gate,
                        lp.ctrl_gain,
                        lp.ctrl_forget,
                        &mut state.ctrl_qs,
                        self.caps,
                        runner,
                    );
                }
            }

            // Attention input RMSNorms
            if is_swa {
                let norm_w = layer.attn_norm.as_ref().unwrap();
                let count = if shared_inp { 1 } else { 3 };
                for j in 0..count {
                    let inp = &mut core.inputs[j * bs..j * bs + active_len];
                    for t in 0..b {
                        rms_norm_in_place(
                            &mut inp[t * embed_dim..(t + 1) * embed_dim],
                            norm_w,
                            eps,
                            self.caps,
                        );
                    }
                }
            } else {
                let norms = [
                    layer.attn_q_inp_norm.as_ref().unwrap(),
                    layer.attn_k_inp_norm.as_ref().unwrap(),
                    layer.attn_v_inp_norm.as_ref().unwrap(),
                ];
                for j in 0..3 {
                    let inp = &mut core.inputs[j * bs..j * bs + active_len];
                    for t in 0..b {
                        rms_norm_in_place(
                            &mut inp[t * embed_dim..(t + 1) * embed_dim],
                            norms[j],
                            eps,
                            self.caps,
                        );
                    }
                }
            }

            // Prepare quantized inputs for Q, K, V, R, gate, sink, conv_proj
            Self::prepare_batch_quant(
                &core.inputs[..bs],
                embed_dim,
                b,
                &mut state.quant_in[0],
                &[
                    layer.wq.ty,
                    layer.attn_rel.ty,
                    layer.attn_gate.ty,
                    layer.attn_sink_proj.ty,
                    layer.wk.ty,
                    layer.wv.ty,
                ],
                self.caps,
            );
            if !shared_inp {
                let k_ty = [
                    layer.wk.ty,
                    layer
                        .attn_k_conv_proj
                        .map(|m| m.ty)
                        .unwrap_or(GgmlType::F32),
                ];
                let v_ty = [
                    layer.wv.ty,
                    layer
                        .attn_v_conv_proj
                        .map(|m| m.ty)
                        .unwrap_or(GgmlType::F32),
                ];
                Self::prepare_batch_quant(
                    &core.inputs[bs..2 * bs],
                    embed_dim,
                    b,
                    &mut state.quant_in[1],
                    &k_ty,
                    self.caps,
                );
                Self::prepare_batch_quant(
                    &core.inputs[2 * bs..3 * bs],
                    embed_dim,
                    b,
                    &mut state.quant_in[2],
                    &v_ty,
                    self.caps,
                );
            }
        }

        // Fused single-barrier projection for Q, K, V, R, gate, sink, (dyn_k, dyn_v)
        self.project_attention_inputs(layer, b, shared_inp, state, runner);

        // Short convolutions, clipping, KV store, and 64-position online Flash-GQA with sink.
        let slot_conv_base = il * state.conv_slot_stride;
        {
            let attn = state.dims.split_attn(&mut state.phase_arena);
            let dyn_k_opt = if is_swa {
                None
            } else {
                Some(&attn.dyn_k[..b * n_head_kv * n_conv])
            };
            convolve_batch(
                &mut attn.k[..b * kv_dim],
                &layer.attn_k_conv,
                dyn_k_opt,
                &mut state.conv_state,
                &mut state.conv_snaps,
                state.conv_total_len,
                slot_conv_base,
                kv_dim,
                n_conv,
                head_dim,
                b,
                save_conv_snaps,
            );
            let dyn_v_opt = if is_swa {
                None
            } else {
                Some(&attn.dyn_v[..b * n_head_kv * n_conv])
            };
            convolve_batch(
                &mut attn.v[..b * kv_dim],
                &layer.attn_v_conv,
                dyn_v_opt,
                &mut state.conv_state,
                &mut state.conv_snaps,
                state.conv_total_len,
                slot_conv_base + kv_dim * state.conv_hist_len,
                kv_dim,
                n_conv,
                head_dim,
                b,
                save_conv_snaps,
            );

            let slot_cap = state.slot_kv_cap[il];
            let slot_off = state.slot_kv_off[il];
            let qk_clip = self.config.qk_clip;
            let rel_clip = self.config.relative_clip;

            for t in 0..b {
                let tau_t = if is_swa { 1.0 } else { tau[t] };
                let q_tok = &mut attn.q[t * q_dim..(t + 1) * q_dim];
                for h in 0..n_head {
                    let s = h * head_dim;
                    clip_head_in_place(
                        &mut q_tok[s..s + head_dim],
                        Some(&layer.attn_q_clip[s..s + head_dim]),
                        qk_clip,
                        tau_t,
                        self.caps,
                    );
                }
                let k_tok = &mut attn.k[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..n_head_kv {
                    let s = h * head_dim;
                    clip_head_in_place(&mut k_tok[s..s + head_dim], None, qk_clip, 1.0, self.caps);
                }
                let v_tok = &mut attn.v[t * kv_dim..(t + 1) * kv_dim];
                for h in 0..n_head_kv {
                    let s = h * head_dim;
                    rms_norm_unit_in_place(&mut v_tok[s..s + head_dim], eps, self.caps);
                }
                let r_tok = &mut attn.r[t * n_head * n_rel..(t + 1) * n_head * n_rel];
                for h in 0..n_head {
                    let s = h * n_rel;
                    clip_head_in_place(
                        &mut r_tok[s..s + n_rel],
                        Some(&layer.attn_rel_clip[s..s + n_rel]),
                        rel_clip,
                        tau_t,
                        self.caps,
                    );
                }

                let pos_t = base_pos + t;
                let kv_idx = if is_swa { pos_t % slot_cap } else { pos_t };
                let kv_off = slot_off + kv_idx * kv_dim;
                f32_to_f16_slice(
                    k_tok,
                    &mut state.k_cache[kv_off..kv_off + kv_dim],
                    self.caps,
                );
                f32_to_f16_slice(
                    v_tok,
                    &mut state.v_cache[kv_off..kv_off + kv_dim],
                    self.caps,
                );
            }

            // Grouped-Query Attention with Relative Bias + Per-Query Sinks + Output Gate.
            // Uses 64-position L1-resident stack Flash-GQA online softmax (eliminating 32–128 MiB `scores`).
            let kv_group = (n_head / n_head_kv).max(1);
            let attn_scale = 1.0 / f32_sqrt(head_dim as f32);
            let n_swa = self.config.n_swa;
            let n_extent = layer.n_extent;
            let k_slot = &state.k_cache[slot_off..slot_off + slot_cap * kv_dim];
            let v_slot = &state.v_cache[slot_off..slot_off + slot_cap * kv_dim];
            let q_all = &attn.q[..b * q_dim];
            let r_all = &attn.r[..b * n_head * n_rel];
            let sinks_all = &attn.sinks[..b * n_head];
            let gate_all = &attn.gate_attn[..b * q_dim];
            let rel_bias = &layer.attn_rel_bias;
            let attn_out_addr = attn.attn_out.as_mut_ptr() as usize;
            let caps = self.caps;
            let workers = runner.worker_count().max(1);
            let group_max = ((b * n_head) / workers).clamp(1, 4).min(kv_group);
            let sub_per_kv = kv_group.div_ceil(group_max);
            let groups_per_tok = n_head_kv * sub_per_kv;
            let total_jobs = b * groups_per_tok;

            let attn_work = |wid: usize, total: usize| {
                const TILE: usize = 64;
                let mut job = wid;
                while job < total_jobs {
                    let t = job / groups_per_tok;
                    let g_idx = job % groups_per_tok;
                    let kv_h = g_idx / sub_per_kv;
                    let sub = g_idx % sub_per_kv;
                    let h_start = kv_h * kv_group + sub * group_max;
                    let h_end = (h_start + group_max).min((kv_h + 1) * kv_group);
                    let g_cnt = h_end - h_start;

                    let pos_q = base_pos + t;
                    let start_k = if is_swa {
                        (pos_q + 1).saturating_sub(n_swa)
                    } else {
                        0
                    };
                    let span = pos_q - start_k + 1;
                    let kv_h_off = kv_h * head_dim;

                    let mut q_arr: [&[f32]; 4] = [&[]; 4];
                    let mut r_arr: [&[f32]; 4] = [&[]; 4];
                    let mut m = [f32::NEG_INFINITY; 4];
                    let mut l = [0.0f32; 4];
                    for g in 0..g_cnt {
                        let h = h_start + g;
                        q_arr[g] = &q_all[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                        r_arr[g] = &r_all
                            [t * n_head * n_rel + h * n_rel..t * n_head * n_rel + (h + 1) * n_rel];
                        let sk = sinks_all[t * n_head + h];
                        if sk.is_nan() {
                            m[g] = sk;
                            l[g] = sk;
                        } else if sk > f32::NEG_INFINITY {
                            m[g] = sk;
                            l[g] = 1.0;
                        }
                    }
                    let q_group = &q_arr[..g_cnt];

                    let out_span = unsafe {
                        core::slice::from_raw_parts_mut(
                            (attn_out_addr as *mut f32).add(t * q_dim + h_start * head_dim),
                            g_cnt * head_dim,
                        )
                    };
                    out_span.fill(0.0);
                    let mut out_storage: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
                    let mut rest = out_span;
                    for slot in out_storage.iter_mut().take(g_cnt) {
                        let (head, tail) = rest.split_at_mut(head_dim);
                        *slot = head;
                        rest = tail;
                    }
                    let out_group = &mut out_storage[..g_cnt];

                    let mut scores_tile = [[0.0f32; TILE]; 4];
                    let mut t0 = 0usize;
                    while t0 < span {
                        let step = (span - t0).min(TILE);
                        let mut tile_max = [f32::NEG_INFINITY; 4];
                        #[expect(clippy::needless_range_loop)]
                        for i in 0..step {
                            let pos_k = start_k + t0 + i;
                            let dist = pos_q - pos_k;
                            let kv_idx = if is_swa { pos_k % slot_cap } else { pos_k };
                            let kh = &k_slot
                                [kv_idx * kv_dim + kv_h_off..kv_idx * kv_dim + kv_h_off + head_dim];
                            let mut dots = [0.0f32; 4];
                            dot_f16_vec_group4(kh, q_group, &mut dots, caps);
                            let rel_row = if dist < n_extent {
                                Some(&rel_bias[dist * n_rel..(dist + 1) * n_rel])
                            } else {
                                None
                            };
                            for g in 0..g_cnt {
                                let rel = match rel_row {
                                    Some(rb) => dot_f32_vec(rb, r_arr[g], caps),
                                    None => 0.0,
                                };
                                let s = dots[g] * attn_scale + rel;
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

                        #[expect(clippy::needless_range_loop)]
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
                                let pos_k = start_k + t0 + i;
                                let kv_idx = if is_swa { pos_k % slot_cap } else { pos_k };
                                let vh = &v_slot[kv_idx * kv_dim + kv_h_off
                                    ..kv_idx * kv_dim + kv_h_off + head_dim];
                                axpy_f16_vec_group4(out_group, vh, &w, caps);
                            }
                        }
                        t0 += step;
                    }

                    for (g, out_h) in out_group.iter_mut().enumerate().take(g_cnt) {
                        let inv_l = if l[g] > 0.0 { 1.0 / l[g] } else { 0.0 };
                        scale_in_place(out_h, inv_l, caps);
                        let h = h_start + g;
                        let gh =
                            &gate_all[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                        sigmoid_mul_in_place(out_h, gh, caps);
                    }
                    job += total;
                }
            };

            if (base_pos + b >= 8 || b > 1) && workers > 1 {
                runner.run_parallel(&attn_work);
            } else {
                attn_work(0, 1);
            }

            // Attention output projection `wo @ attn_out`
            Self::prepare_batch_quant(
                attn.attn_out,
                q_dim,
                b,
                &mut state.quant_in[0],
                &[layer.wo.ty],
                self.caps,
            );
            let core = state.dims.split_core(&mut state.core_arena);
            self.matmul_batch_parallel(
                layer.wo,
                attn.attn_out,
                &state.quant_in[0],
                b,
                core.proj_out,
                embed_dim,
                runner,
            );
            convolve_batch(
                &mut core.proj_out[..active_len],
                &layer.attn_post_conv,
                None,
                &mut state.conv_state,
                &mut state.conv_snaps,
                state.conv_total_len,
                slot_conv_base + 2 * kv_dim * state.conv_hist_len,
                embed_dim,
                n_conv,
                1,
                b,
                save_conv_snaps,
            );

            // Block residual boundary: first layer of each block starts a new stream (no `inp_sa` copy!).
            if ip.is_multiple_of(self.config.attn_res_block_size) {
                let bi = *blocks_len;
                let off = bi * bs;
                core.blocks[off..off + active_len].copy_from_slice(&core.cur[..active_len]);
                *blocks_len = bi + 1;
                core.cur[..active_len].copy_from_slice(&core.proj_out[..active_len]);
            } else {
                add_in_place(
                    &mut core.cur[..active_len],
                    &core.proj_out[..active_len],
                    self.caps,
                );
            }

            // MoE FFN: depth attention mix -> optional loop control -> ffn_norm
            mix_single_into(
                core.blocks,
                *blocks_len,
                bs,
                &core.cur[..active_len],
                &layer.ffn_res_query,
                b,
                embed_dim,
                core.mix_norm_buf,
                &mut core.inputs[..active_len],
                self.caps,
            );
            if let Some(lidx) = loop_idx {
                let lw = &self.loop_layers[lidx];
                let lp = state.dims.split_loop(&mut state.loop_arena);
                apply_control(
                    &mut core.inputs[..active_len],
                    &lp.messages[3 * bs..3 * bs + active_len],
                    lw,
                    3,
                    b,
                    embed_dim,
                    lp.ctrl_cat,
                    lp.ctrl_gate,
                    lp.ctrl_gain,
                    lp.ctrl_forget,
                    &mut state.ctrl_qs,
                    self.caps,
                    runner,
                );
            }
            for t in 0..b {
                rms_norm_in_place(
                    &mut core.inputs[t * embed_dim..(t + 1) * embed_dim],
                    &layer.ffn_norm,
                    eps,
                    self.caps,
                );
            }
        }

        // MoE routing + expert execution -> core.proj_out
        if b >= 8 {
            runner.poll_progress();
        }
        self.run_moe_ffn(layer, b, state, runner);

        // FFN post-conv + vectorized residual add directly into `core.cur` (no `ffn_inp` copy!).
        {
            let core = state.dims.split_core(&mut state.core_arena);
            convolve_batch(
                &mut core.proj_out[..active_len],
                &layer.ffn_post_conv,
                None,
                &mut state.conv_state,
                &mut state.conv_snaps,
                state.conv_total_len,
                slot_conv_base + (2 * kv_dim + embed_dim) * state.conv_hist_len,
                embed_dim,
                n_conv,
                1,
                b,
                save_conv_snaps,
            );
            add_in_place(
                &mut core.cur[..active_len],
                &core.proj_out[..active_len],
                self.caps,
            );
        }
    }

    fn project_attention_inputs(
        &self,
        layer: &Inkling2LayerWeights<'_>,
        b: usize,
        shared_inp: bool,
        state: &mut Inkling2State,
        runner: &dyn ParallelRunner,
    ) {
        let embed_dim = self.config.embed_dim;
        let bs = state.dims.block_stride;
        let k_idx = if shared_inp { 0 } else { 1 };
        let v_idx = if shared_inp { 0 } else { 2 };

        let core = state.dims.split_core(&mut state.core_arena);
        let attn = state.dims.split_attn(&mut state.phase_arena);

        let inp0 = &core.inputs[..b * embed_dim];
        let inp1 = &core.inputs[k_idx * bs..k_idx * bs + b * embed_dim];
        let inp2 = &core.inputs[v_idx * bs..v_idx * bs + b * embed_dim];

        let mut x0_f: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
        let mut x1_f: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
        let mut x2_f: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
        let mut x0_q: [&QuantInput; INKLING2_MAX_BATCH] =
            [&state.quant_in[0][0]; INKLING2_MAX_BATCH];
        let mut x1_q: [&QuantInput; INKLING2_MAX_BATCH] =
            [&state.quant_in[k_idx][0]; INKLING2_MAX_BATCH];
        let mut x2_q: [&QuantInput; INKLING2_MAX_BATCH] =
            [&state.quant_in[v_idx][0]; INKLING2_MAX_BATCH];
        for t in 0..b {
            x0_f[t] = &inp0[t * embed_dim..(t + 1) * embed_dim];
            x1_f[t] = &inp1[t * embed_dim..(t + 1) * embed_dim];
            x2_f[t] = &inp2[t * embed_dim..(t + 1) * embed_dim];
            x0_q[t] = &state.quant_in[0][t];
            x1_q[t] = &state.quant_in[k_idx][t];
            x2_q[t] = &state.quant_in[v_idx][t];
        }

        // Pack up to 8 output matrices into one unified row space so all run in ONE barrier.
        let mut mats: [(WeightMatrix<'_>, usize, usize, u8); 8] = [
            (layer.wq, attn.q.as_mut_ptr() as usize, layer.wq.rows, 0),
            (layer.wk, attn.k.as_mut_ptr() as usize, layer.wk.rows, 1),
            (layer.wv, attn.v.as_mut_ptr() as usize, layer.wv.rows, 2),
            (
                layer.attn_rel,
                attn.r.as_mut_ptr() as usize,
                layer.attn_rel.rows,
                0,
            ),
            (
                layer.attn_gate,
                attn.gate_attn.as_mut_ptr() as usize,
                layer.attn_gate.rows,
                0,
            ),
            (
                layer.attn_sink_proj,
                attn.sinks.as_mut_ptr() as usize,
                layer.attn_sink_proj.rows,
                0,
            ),
            (layer.wq, 0, 0, 0),
            (layer.wq, 0, 0, 0),
        ];
        let mut n_mats = 6usize;
        if let Some(mk) = layer.attn_k_conv_proj {
            mats[n_mats] = (mk, attn.dyn_k.as_mut_ptr() as usize, mk.rows, 1);
            n_mats += 1;
        }
        if let Some(mv) = layer.attn_v_conv_proj {
            mats[n_mats] = (mv, attn.dyn_v.as_mut_ptr() as usize, mv.rows, 2);
            n_mats += 1;
        }

        let mut offsets = [0usize; 9];
        for i in 0..n_mats {
            offsets[i + 1] = offsets[i] + mats[i].2;
        }
        let total_rows = offsets[n_mats];
        let caps = self.caps;
        let x0f = &x0_f[..b];
        let x1f = &x1_f[..b];
        let x2f = &x2_f[..b];
        let x0q = &x0_q[..b];
        let x1q = &x1_q[..b];
        let x2q = &x2_q[..b];

        let proj_work = |wid: usize, total: usize| {
            let chunk = ((total_rows.div_ceil(total) + 3) & !3).max(4);
            let s = (wid * chunk).min(total_rows);
            let e = (s + chunk).min(total_rows);
            if s >= e {
                return;
            }
            for i in 0..n_mats {
                let ms = offsets[i];
                let me = offsets[i + 1];
                if e <= ms || s >= me {
                    continue;
                }
                let rs = s.saturating_sub(ms);
                let re = e.min(me) - ms;
                let (w, out_addr, stride, inp_sel) = mats[i];
                if b > 1
                    && w.ty == GgmlType::F32
                    && w.cols == embed_dim
                    && (w.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
                    && w.data.len() >= re * w.cols * 4
                {
                    let wf = unsafe {
                        core::slice::from_raw_parts(w.data.as_ptr() as *const f32, re * w.cols)
                    };
                    let x_buf = match inp_sel {
                        0 => inp0,
                        1 => inp1,
                        _ => inp2,
                    };
                    unsafe {
                        matmul_f32_batch_ptr(
                            wf,
                            w.cols,
                            rs,
                            re,
                            x_buf,
                            embed_dim,
                            b,
                            out_addr as *mut f32,
                            stride,
                        );
                    }
                    continue;
                }
                let (xf, xq) = match inp_sel {
                    0 => (x0f, x0q),
                    1 => (x1f, x1q),
                    _ => (x2f, x2q),
                };
                unsafe {
                    matmul_batch_row_range_ptr(
                        w.ty,
                        w.data,
                        w.cols,
                        rs,
                        re,
                        xf,
                        xq,
                        out_addr as *mut f32,
                        stride,
                        caps,
                    );
                }
            }
        };
        if runner.worker_count() > 1 && total_rows >= 64 {
            runner.run_parallel(&proj_work);
        } else {
            proj_work(0, 1);
        }
    }

    fn run_moe_ffn(
        &self,
        layer: &Inkling2LayerWeights<'_>,
        b: usize,
        state: &mut Inkling2State,
        runner: &dyn ParallelRunner,
    ) {
        let embed_dim = self.config.embed_dim;
        let n_expert = self.config.n_expert;
        let k_used = layer.n_expert_used;
        let n_ff = layer.n_ff_exp;
        let beta = self.config.situ_beta;
        let lb = self.config.situ_linear_beta;
        let w_scale = if self.config.expert_weights_scale != 0.0 {
            self.config.expert_weights_scale
        } else {
            1.0
        };
        let caps = self.caps;

        let core = state.dims.split_core(&mut state.core_arena);
        let (router_logits, exp_hidden) = state.dims.split_moe(&mut state.phase_arena);
        let inp0 = &core.inputs[..b * embed_dim];

        // 1. Router selection per token (exact F32 sigmoid + bias + unbiased renormalization * w_scale)
        let workers = runner.worker_count().max(1);
        let router_w = layer.ffn_gate_inp;

        // Quantize router & expert inputs ONCE across all b tokens.
        Self::prepare_batch_quant(
            inp0,
            embed_dim,
            b,
            &mut state.quant_in[0],
            &[router_w.ty, layer.ffn_gate_up_exps.ty],
            caps,
        );

        if workers > 1 && n_expert >= 64 {
            let mut r_xf: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
            let mut r_xq: [&QuantInput; INKLING2_MAX_BATCH] =
                [&state.quant_in[0][0]; INKLING2_MAX_BATCH];
            for t in 0..b {
                r_xf[t] = &inp0[t * embed_dim..(t + 1) * embed_dim];
                r_xq[t] = &state.quant_in[0][t];
            }
            let r_xfs = &r_xf[..b];
            let r_xqs = &r_xq[..b];
            let out_addr = router_logits.as_mut_ptr() as usize;
            runner.run_parallel(&|wid, total| {
                let chunk = ((n_expert.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(n_expert);
                let e = (s + chunk).min(n_expert);
                if s < e {
                    unsafe {
                        matmul_batch_row_range_ptr(
                            router_w.ty,
                            router_w.data,
                            embed_dim,
                            s,
                            e,
                            r_xfs,
                            r_xqs,
                            out_addr as *mut f32,
                            n_expert,
                            caps,
                        );
                    }
                }
            });
        } else {
            for t in 0..b {
                let x_t = &inp0[t * embed_dim..(t + 1) * embed_dim];
                matvec_row_range(
                    router_w.ty,
                    router_w.data,
                    embed_dim,
                    0,
                    n_expert,
                    x_t,
                    &state.quant_in[0][t],
                    &mut router_logits[t * n_expert..(t + 1) * n_expert],
                    caps,
                );
            }
        }

        let moe = &mut state.moe;
        let probs = &mut moe.probs[..n_expert];
        let sel = &mut moe.sel[..n_expert];
        let bias = layer.exp_probs_b.as_deref();
        for t in 0..b {
            let logits_t = &router_logits[t * n_expert..(t + 1) * n_expert];
            probs.fill(1.0);
            sigmoid_mul_in_place(probs, logits_t, caps);
            if let Some(bv) = bias {
                for ((s, &p), &b_val) in sel.iter_mut().zip(probs.iter()).zip(&bv[..n_expert]) {
                    *s = p + b_val;
                }
            } else {
                sel.copy_from_slice(probs);
            }

            // Pick top-k by selection score descending (lower expert index breaks ties).
            let mut top_sel = [0.0f32; 16];
            let picked = crate::routecrack::select_top_k_indices(
                sel,
                k_used,
                &mut moe.top_ids[t],
                &mut top_sel,
            );
            let mut sum_w = 0.0f32;
            for k in 0..k_used {
                let best_e = if k < picked { moe.top_ids[t][k] } else { 0 };
                moe.top_ids[t][k] = best_e;
                moe.top_ws[t][k] = probs[best_e];
                sum_w += probs[best_e];
            }
            let inv_sum = w_scale / (sum_w + 1e-20);
            for w in moe.top_ws[t].iter_mut().take(k_used) {
                *w *= inv_sum;
            }
        }

        // 2a. Fast single-token path: 2 barriers total across all k_used experts!
        if b == 1 {
            let x_f32 = &inp0[..embed_dim];
            let x_q = &state.quant_in[0][0];
            let ids = &state.moe.top_ids[0][..k_used];
            let ws = &state.moe.top_ws[0][..k_used];

            // Barrier 1: Gate + Up + SiTU across all k_used experts
            let total_pairs = k_used * n_ff;
            let hidden_addr = exp_hidden.as_mut_ptr() as usize;
            let gu = layer.ffn_gate_up_exps;

            let gate_up_work = |wid: usize, total: usize| {
                let chunk = ((total_pairs.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(total_pairs);
                let e = (s + chunk).min(total_pairs);
                if s >= e {
                    return;
                }
                let mut pos = s;
                let mut gate_tmp = [0.0f32; 64];
                let mut up_tmp = [0.0f32; 64];
                while pos < e {
                    let k = pos / n_ff;
                    let r_start = pos % n_ff;
                    let r_end = ((k + 1) * n_ff).min(e) - k * n_ff;
                    let w_exp = gu.expert(ids[k]);
                    let mut r = r_start;
                    while r < r_end {
                        let step = (r_end - r).min(64);
                        matvec_row_range(
                            w_exp.ty,
                            w_exp.data,
                            w_exp.cols,
                            r,
                            r + step,
                            x_f32,
                            x_q,
                            &mut gate_tmp[..step],
                            caps,
                        );
                        matvec_row_range(
                            w_exp.ty,
                            w_exp.data,
                            w_exp.cols,
                            n_ff + r,
                            n_ff + r + step,
                            x_f32,
                            x_q,
                            &mut up_tmp[..step],
                            caps,
                        );
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (hidden_addr as *mut f32).add(k * n_ff + r),
                                step,
                            )
                        };
                        situ_into(&gate_tmp[..step], &up_tmp[..step], dst, beta, lb, caps);
                        r += step;
                    }
                    pos = k * n_ff + r_end;
                }
            };
            if workers > 1 {
                runner.run_parallel(&gate_up_work);
            } else {
                gate_up_work(0, 1);
            }

            // Quantize k_used expert hidden vectors
            let down_ty = layer.ffn_down_exps.ty;
            let want_q8_0 = needs_q8_0(down_ty);
            let want_q8_k = needs_q8_k(down_ty);
            for k in 0..k_used {
                let h = &exp_hidden[k * n_ff..(k + 1) * n_ff];
                if want_q8_0 {
                    state.exp_quant_in[k].prepare_q8_0(h);
                }
                if want_q8_k {
                    state.exp_quant_in[k].prepare_q8_k_fast(h, caps);
                }
            }

            // Barrier 2: Down projections + weighted accumulation directly into core.proj_out
            let hidden_all = &exp_hidden[..k_used * n_ff];
            let exp_qs = &state.exp_quant_in[..k_used];
            let out_addr = core.proj_out.as_mut_ptr() as usize;
            let dn = layer.ffn_down_exps;

            let down_work = |wid: usize, total: usize| {
                let chunk = ((embed_dim.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(embed_dim);
                let e = (s + chunk).min(embed_dim);
                if s >= e {
                    return;
                }
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add(s), e - s)
                };
                dst.fill(0.0);
                let mut tmp = [0.0f32; 64];
                for k in 0..k_used {
                    let w_exp = dn.expert(ids[k]);
                    let h = &hidden_all[k * n_ff..(k + 1) * n_ff];
                    let hq = &exp_qs[k];
                    let wk = ws[k];
                    let mut r = s;
                    while r < e {
                        let step = (e - r).min(64);
                        matvec_row_range(
                            w_exp.ty,
                            w_exp.data,
                            w_exp.cols,
                            r,
                            r + step,
                            h,
                            hq,
                            &mut tmp[..step],
                            caps,
                        );
                        axpy_f32_slice(&mut dst[r - s..r - s + step], &tmp[..step], wk, caps);
                        r += step;
                    }
                }
            };
            if workers > 1 {
                runner.run_parallel(&down_work);
            } else {
                down_work(0, 1);
            }
            return;
        }

        // 2b. Batched multi-token path (prefill & RouteCrack 2.0):
        // Group tokens by active expert so each expert's weights load ONCE per batch,
        // and fuse all active experts into 2 total SMP barriers (gate+up+SiTU, then down)!
        let moe = &mut state.moe;
        let mut n_active = 0usize;
        for t in 0..b {
            for k in 0..k_used {
                let e = moe.top_ids[t][k];
                let g = if moe.exp_to_group[e] == u16::MAX {
                    let idx = n_active;
                    moe.exp_to_group[e] = idx as u16;
                    moe.active_experts[idx] = e;
                    moe.exp_tok_count[idx] = 0;
                    n_active += 1;
                    idx
                } else {
                    moe.exp_to_group[e] as usize
                };
                let m = moe.exp_tok_count[g];
                moe.exp_toks[g][m] = t as u8;
                moe.exp_slots[g][m] = (t * k_used + k) as u16;
                moe.exp_weights[g][m] = moe.top_ws[t][k];
                moe.exp_tok_count[g] = m + 1;
            }
        }
        if n_active == 0 {
            core.proj_out[..b * embed_dim].fill(0.0);
            return;
        }

        // Barrier 1: Fused Gate + Up + SiTU across ALL active experts in a single parallel dispatch!
        let total_pairs = n_active * n_ff;
        let hidden_addr = exp_hidden.as_mut_ptr() as usize;
        let gu = layer.ffn_gate_up_exps;
        let all_x = inp0;
        let all_q = &state.quant_in[0][..b];
        let active_exps_s = &moe.active_experts[..n_active];
        let exp_cnt_s = &moe.exp_tok_count[..n_active];
        let exp_toks_s = &moe.exp_toks[..n_active];
        let exp_slots_s = &moe.exp_slots[..n_active];

        let batch_gu_work = |wid: usize, total: usize| {
            let chunk = ((total_pairs.div_ceil(total) + 3) & !3).max(4);
            let s = (wid * chunk).min(total_pairs);
            let e = (s + chunk).min(total_pairs);
            if s >= e {
                return;
            }
            let mut pos = s;
            const STEP: usize = 32;
            let mut gate_tmp = [0.0f32; INKLING2_MAX_BATCH * STEP];
            let mut up_tmp = [0.0f32; INKLING2_MAX_BATCH * STEP];
            while pos < e {
                let g = pos / n_ff;
                let r_start = pos % n_ff;
                let r_end = ((g + 1) * n_ff).min(e) - g * n_ff;
                let m = exp_cnt_s[g];
                let w_exp = gu.expert(active_exps_s[g]);

                let mut xf: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
                let mut xq: [&QuantInput; INKLING2_MAX_BATCH] = [&all_q[0]; INKLING2_MAX_BATCH];
                for i in 0..m {
                    let t = exp_toks_s[g][i] as usize;
                    xf[i] = &all_x[t * embed_dim..(t + 1) * embed_dim];
                    xq[i] = &all_q[t];
                }
                let xfs = &xf[..m];
                let xqs = &xq[..m];

                let row_stride = w_exp.ty.row_bytes(w_exp.cols);
                let mut r = r_start;
                while r < r_end {
                    let step = (r_end - r).min(STEP);
                    let w_gate_slice = &w_exp.data[r * row_stride..(r + step) * row_stride];
                    let w_up_slice =
                        &w_exp.data[(n_ff + r) * row_stride..(n_ff + r + step) * row_stride];
                    unsafe {
                        matmul_batch_row_range_ptr(
                            w_exp.ty,
                            w_gate_slice,
                            w_exp.cols,
                            0,
                            step,
                            xfs,
                            xqs,
                            gate_tmp.as_mut_ptr(),
                            step,
                            caps,
                        );
                        matmul_batch_row_range_ptr(
                            w_exp.ty,
                            w_up_slice,
                            w_exp.cols,
                            0,
                            step,
                            xfs,
                            xqs,
                            up_tmp.as_mut_ptr(),
                            step,
                            caps,
                        );
                    }
                    for i in 0..m {
                        let slot = exp_slots_s[g][i] as usize;
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (hidden_addr as *mut f32).add(slot * n_ff + r),
                                step,
                            )
                        };
                        let gs = &gate_tmp[i * step..i * step + step];
                        let us = &up_tmp[i * step..i * step + step];
                        situ_into(gs, us, dst, beta, lb, caps);
                    }
                    r += step;
                }
                pos = g * n_ff + r_end;
            }
        };
        if workers > 1 {
            runner.run_parallel(&batch_gu_work);
        } else {
            batch_gu_work(0, 1);
        }

        // Quantize all `b * k_used` hidden vectors for the down projection
        let down_ty = layer.ffn_down_exps.ty;
        let want_q8_0 = needs_q8_0(down_ty);
        let want_q8_k = needs_q8_k(down_ty);
        let total_slots = b * k_used;
        if want_q8_0 || want_q8_k {
            for slot in 0..total_slots {
                let h = &exp_hidden[slot * n_ff..(slot + 1) * n_ff];
                if want_q8_0 {
                    state.exp_quant_in[slot].prepare_q8_0(h);
                }
                if want_q8_k {
                    state.exp_quant_in[slot].prepare_q8_k_fast(h, caps);
                }
            }
        }

        // Barrier 2: Fused Down projection + weighted accumulation directly into `core.proj_out`!
        let hidden_all = &exp_hidden[..total_slots * n_ff];
        let exp_qs = &state.exp_quant_in[..total_slots];
        let out_addr = core.proj_out.as_mut_ptr() as usize;
        let dn = layer.ffn_down_exps;
        let moe = &mut state.moe;
        let active_exps_s = &moe.active_experts[..n_active];
        let exp_cnt_s = &moe.exp_tok_count[..n_active];
        let exp_toks_s = &moe.exp_toks[..n_active];
        let exp_slots_s = &moe.exp_slots[..n_active];
        let exp_wts_s = &moe.exp_weights[..n_active];

        let batch_dn_work = |wid: usize, total: usize| {
            let chunk = ((embed_dim.div_ceil(total) + 3) & !3).max(4);
            let s = (wid * chunk).min(embed_dim);
            let e = (s + chunk).min(embed_dim);
            if s >= e {
                return;
            }
            for t in 0..b {
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(t * embed_dim + s),
                        e - s,
                    )
                };
                dst.fill(0.0);
            }
            const STEP: usize = 32;
            let mut dn_tmp = [0.0f32; INKLING2_MAX_BATCH * STEP];
            for g in 0..n_active {
                let m = exp_cnt_s[g];
                let w_exp = dn.expert(active_exps_s[g]);
                let mut hf: [&[f32]; INKLING2_MAX_BATCH] = [&[]; INKLING2_MAX_BATCH];
                let mut hq: [&QuantInput; INKLING2_MAX_BATCH] = [&exp_qs[0]; INKLING2_MAX_BATCH];
                for i in 0..m {
                    let slot = exp_slots_s[g][i] as usize;
                    hf[i] = &hidden_all[slot * n_ff..(slot + 1) * n_ff];
                    hq[i] = &exp_qs[slot];
                }
                let hfs = &hf[..m];
                let hqs = &hq[..m];

                let row_stride = w_exp.ty.row_bytes(w_exp.cols);
                let mut r = s;
                while r < e {
                    let step = (e - r).min(STEP);
                    let w_dn_slice = &w_exp.data[r * row_stride..(r + step) * row_stride];
                    unsafe {
                        matmul_batch_row_range_ptr(
                            w_exp.ty,
                            w_dn_slice,
                            w_exp.cols,
                            0,
                            step,
                            hfs,
                            hqs,
                            dn_tmp.as_mut_ptr(),
                            step,
                            caps,
                        );
                    }
                    for i in 0..m {
                        let t = exp_toks_s[g][i] as usize;
                        let wt = exp_wts_s[g][i];
                        let dst = unsafe {
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(t * embed_dim + r),
                                step,
                            )
                        };
                        let src = &dn_tmp[i * step..i * step + step];
                        axpy_f32_slice(dst, src, wt, caps);
                    }
                    r += step;
                }
            }
        };
        if workers > 1 {
            runner.run_parallel(&batch_dn_work);
        } else {
            batch_dn_work(0, 1);
        }

        for g in 0..n_active {
            moe.exp_to_group[moe.active_experts[g]] = u16::MAX;
        }
    }

    fn run_output_head(
        &self,
        b: usize,
        state: &mut Inkling2State,
        blocks_len: usize,
        logits_mode: LogitsMode,
        into_ref: bool,
        runner: &dyn ParallelRunner,
    ) {
        if logits_mode == LogitsMode::None {
            return;
        }
        let embed_dim = self.config.embed_dim;
        let eps = self.config.rms_norm_eps;
        let vocab = self.config.vocab_size_unpadded;
        let active_len = b * embed_dim;
        let bs = state.dims.block_stride;

        // Mix only the requested output tokens (`[t_start .. t_start + count]`) densely into
        // `inputs[0..count * embed_dim]`, skipping unused prefill tokens and eliminating copies.
        let (t_start, count) = match logits_mode {
            LogitsMode::Last => (b - 1, 1),
            LogitsMode::All => (0, b),
            LogitsMode::None => return,
        };

        let core = state.dims.split_core(&mut state.core_arena);
        mix_single_range_into(
            core.blocks,
            blocks_len,
            bs,
            &core.cur[..active_len],
            &self.output_res_query,
            t_start,
            count,
            embed_dim,
            core.mix_norm_buf,
            &mut core.inputs[..count * embed_dim],
            self.caps,
        );
        for i in 0..count {
            rms_norm_in_place(
                &mut core.inputs[i * embed_dim..(i + 1) * embed_dim],
                &self.output_norm,
                eps,
                self.caps,
            );
        }

        Self::prepare_batch_quant(
            &core.inputs[..count * embed_dim],
            embed_dim,
            count,
            &mut state.quant_in[0],
            &[self.output.ty],
            self.caps,
        );

        let dst_all = if into_ref {
            &mut state.logits_ref
        } else {
            &mut state.logits_batch
        };
        let dst_slice = &mut dst_all[t_start * vocab..(t_start + count) * vocab];
        self.matmul_batch_parallel(
            self.output,
            &core.inputs[..count * embed_dim],
            &state.quant_in[0],
            count,
            dst_slice,
            vocab,
            runner,
        );

        let cap = self.config.final_logit_softcapping;
        if cap != 0.0 {
            tanh_softcap_in_place(dst_slice, cap, self.caps);
        }
    }
}

#[inline]
fn extrapolate_in_place(cur: &mut [f32], reference: &[f32], omega: f32) {
    let len = cur.len().min(reference.len());
    let (cc, cr) = cur[..len].as_chunks_mut::<4>();
    let (rc, rr) = reference[..len].as_chunks::<4>();
    for (c, r) in cc.iter_mut().zip(rc) {
        c[0] += omega * (c[0] - r[0]);
        c[1] += omega * (c[1] - r[1]);
        c[2] += omega * (c[2] - r[2]);
        c[3] += omega * (c[3] - r[3]);
    }
    for (c, &r) in cr.iter_mut().zip(rr) {
        *c += omega * (*c - r);
    }
}

#[inline]
fn top2_values(vals: &[f32]) -> (f32, f32) {
    let mut max1 = f32::NEG_INFINITY;
    let mut max2 = f32::NEG_INFINITY;
    let (chunks, rem) = vals.as_chunks::<8>();
    for c in chunks {
        let m01 = c[0].max(c[1]);
        let m23 = c[2].max(c[3]);
        let m45 = c[4].max(c[5]);
        let m67 = c[6].max(c[7]);
        let cmax = m01.max(m23).max(m45.max(m67));
        if cmax >= max2 {
            for &val in c {
                if val >= max1 {
                    max2 = max1;
                    max1 = val;
                } else if val > max2 {
                    max2 = val;
                }
            }
        }
    }
    for &val in rem {
        if val >= max1 {
            max2 = max1;
            max1 = val;
        } else if val > max2 {
            max2 = val;
        }
    }
    (max1, max2)
}

fn transpose_conv4_weights(raw: &[f32], n_channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 4 * n_channels];
    let (o0, rest) = out.split_at_mut(n_channels);
    let (o1, rest) = rest.split_at_mut(n_channels);
    let (o2, o3) = rest.split_at_mut(n_channels);
    let (chunks, _) = raw[..4 * n_channels].as_chunks::<4>();
    for ((((dst0, dst1), dst2), dst3), src) in o0
        .iter_mut()
        .zip(o1.iter_mut())
        .zip(o2.iter_mut())
        .zip(o3.iter_mut())
        .zip(chunks)
    {
        *dst0 = src[0];
        *dst1 = src[1];
        *dst2 = src[2];
        *dst3 = src[3];
    }
    out
}

#[inline]
fn clip_head_in_place(
    x: &mut [f32],
    scale_opt: Option<&[f32]>,
    threshold: f32,
    mul_after: f32,
    caps: SimdCaps,
) {
    let ss = if let Some(sc) = scale_opt {
        let len = x.len().min(sc.len());
        let (xc, xr) = x[..len].as_chunks_mut::<4>();
        let (sc_c, sc_r) = sc[..len].as_chunks::<4>();
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (x4, w4) in xc.iter_mut().zip(sc_c) {
            let v0 = x4[0] * w4[0];
            let v1 = x4[1] * w4[1];
            let v2 = x4[2] * w4[2];
            let v3 = x4[3] * w4[3];
            x4[0] = v0;
            x4[1] = v1;
            x4[2] = v2;
            x4[3] = v3;
            s0 += v0 * v0;
            s1 += v1 * v1;
            s2 += v2 * v2;
            s3 += v3 * v3;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (v, &w) in xr.iter_mut().zip(sc_r) {
            let nv = *v * w;
            *v = nv;
            sum += nv * nv;
        }
        sum
    } else {
        sum_sq_slice(x, caps)
    };
    let norm = f32_sqrt(ss);
    let factor = if norm > threshold {
        (threshold / norm) * mul_after
    } else {
        mul_after
    };
    if factor != 1.0 {
        scale_in_place(x, factor, caps);
    }
}

// Depth attention `mix(blocks, cur, query)` writing 1 query output into `out` for all `0..b`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn mix_single_into(
    blocks: &[f32],
    n_blocks: usize,
    block_stride: usize,
    cur: &[f32],
    query: &[f32],
    b: usize,
    embed_dim: usize,
    norm_buf: &mut [f32],
    out: &mut [f32],
    caps: SimdCaps,
) {
    mix_single_range_into(
        blocks,
        n_blocks,
        block_stride,
        cur,
        query,
        0,
        b,
        embed_dim,
        norm_buf,
        out,
        caps,
    );
}

// Depth attention `mix(blocks, cur, query)` for tokens `t_start..t_start + count`,
// writing densely into `out[0..count * embed_dim]`.
#[allow(clippy::too_many_arguments)]
fn mix_single_range_into(
    blocks: &[f32],
    n_blocks: usize,
    block_stride: usize,
    cur: &[f32],
    query: &[f32],
    t_start: usize,
    count: usize,
    embed_dim: usize,
    norm_buf: &mut [f32],
    out: &mut [f32],
    caps: SimdCaps,
) {
    if n_blocks == 0 {
        for i in 0..count {
            let t = t_start + i;
            rms_norm_unit_into(
                &cur[t * embed_dim..(t + 1) * embed_dim],
                1e-6,
                &mut out[i * embed_dim..(i + 1) * embed_dim],
                caps,
            );
        }
        return;
    }

    let n_states = n_blocks + 1;
    let inv_sqrt_d = 1.0 / f32_sqrt(embed_dim as f32);
    let mut scores = [0.0f32; MAX_BLOCKS + 1];

    for i in 0..count {
        let t = t_start + i;
        for bi in 0..n_blocks {
            let off = bi * block_stride + t * embed_dim;
            rms_norm_unit_into(
                &blocks[off..off + embed_dim],
                1e-6,
                &mut norm_buf[bi * embed_dim..(bi + 1) * embed_dim],
                caps,
            );
        }
        rms_norm_unit_into(
            &cur[t * embed_dim..(t + 1) * embed_dim],
            1e-6,
            &mut norm_buf[n_blocks * embed_dim..(n_blocks + 1) * embed_dim],
            caps,
        );

        for s in 0..n_states {
            let st = &norm_buf[s * embed_dim..(s + 1) * embed_dim];
            scores[s] = dot_f32_vec(st, &query[..embed_dim], caps) * inv_sqrt_d;
        }
        softmax_in_place(&mut scores[..n_states], caps);
        let dst = &mut out[i * embed_dim..(i + 1) * embed_dim];
        dst.copy_from_slice(&norm_buf[..embed_dim]);
        scale_in_place(dst, scores[0], caps);
        for s in 1..n_states {
            let ws = scores[s];
            if ws != 0.0 {
                let st = &norm_buf[s * embed_dim..(s + 1) * embed_dim];
                axpy_f32_slice(dst, st, ws, caps);
            }
        }
    }
}

// Depth attention `mix(blocks, cur, query)` writing `n_queries` outputs into contiguous `out`
// where query `q` occupies `out[q * out_stride .. q * out_stride + b * embed_dim]`.
#[allow(clippy::too_many_arguments)]
fn mix_into_contiguous(
    blocks: &[f32],
    n_blocks: usize,
    block_stride: usize,
    cur: &[f32],
    query: &[f32],
    n_queries: usize,
    b: usize,
    embed_dim: usize,
    norm_buf: &mut [f32],
    out: &mut [f32],
    out_stride: usize,
    caps: SimdCaps,
) {
    if n_blocks == 0 {
        for t in 0..b {
            let t_off = t * embed_dim;
            rms_norm_unit_into(
                &cur[t_off..t_off + embed_dim],
                1e-6,
                &mut norm_buf[..embed_dim],
                caps,
            );
            for q in 0..n_queries {
                let dst_off = q * out_stride + t_off;
                out[dst_off..dst_off + embed_dim].copy_from_slice(&norm_buf[..embed_dim]);
            }
        }
        return;
    }

    let n_states = n_blocks + 1;
    let inv_sqrt_d = 1.0 / f32_sqrt(embed_dim as f32);
    let mut scores = [0.0f32; MAX_BLOCKS + 1];

    for t in 0..b {
        for bi in 0..n_blocks {
            let off = bi * block_stride + t * embed_dim;
            rms_norm_unit_into(
                &blocks[off..off + embed_dim],
                1e-6,
                &mut norm_buf[bi * embed_dim..(bi + 1) * embed_dim],
                caps,
            );
        }
        rms_norm_unit_into(
            &cur[t * embed_dim..(t + 1) * embed_dim],
            1e-6,
            &mut norm_buf[n_blocks * embed_dim..(n_blocks + 1) * embed_dim],
            caps,
        );

        for q in 0..n_queries {
            let qv = &query[q * embed_dim..(q + 1) * embed_dim];
            for s in 0..n_states {
                let st = &norm_buf[s * embed_dim..(s + 1) * embed_dim];
                scores[s] = dot_f32_vec(st, qv, caps) * inv_sqrt_d;
            }
            softmax_in_place(&mut scores[..n_states], caps);
            let dst_off = q * out_stride + t * embed_dim;
            let dst = &mut out[dst_off..dst_off + embed_dim];
            dst.copy_from_slice(&norm_buf[..embed_dim]);
            scale_in_place(dst, scores[0], caps);
            for s in 1..n_states {
                let ws = scores[s];
                if ws != 0.0 {
                    let st = &norm_buf[s * embed_dim..(s + 1) * embed_dim];
                    axpy_f32_slice(dst, st, ws, caps);
                }
            }
        }
    }
}

// Batch matrix multiply helper for small controllers: loads aligned F32 weight rows ONCE across
// all tokens in `0..b` (`<= CTRL_BATCH`) and delegates quantized types to `matmul_batch_row_range_ptr`.
#[allow(clippy::too_many_arguments)]
fn matmul_ctrl_range(
    w: WeightMatrix<'_>,
    row_start: usize,
    row_end: usize,
    x_buf: &[f32],
    x_qs: &[QuantInput],
    b: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    caps: SimdCaps,
) {
    let cols = w.cols;
    if w.ty == GgmlType::F32
        && (w.data.as_ptr() as usize).is_multiple_of(core::mem::align_of::<f32>())
        && w.data.len() >= row_end * cols * 4
    {
        let wf =
            unsafe { core::slice::from_raw_parts(w.data.as_ptr() as *const f32, row_end * cols) };
        unsafe {
            matmul_f32_batch_ptr(
                wf, cols, row_start, row_end, x_buf, cols, b, out_ptr, out_stride,
            );
        }
        return;
    }
    let mut xf: [&[f32]; CTRL_BATCH] = [&[]; CTRL_BATCH];
    let mut xq: [&QuantInput; CTRL_BATCH] = [&x_qs[0]; CTRL_BATCH];
    for t in 0..b {
        xf[t] = &x_buf[t * cols..(t + 1) * cols];
        xq[t] = &x_qs[t];
    }
    unsafe {
        matmul_batch_row_range_ptr(
            w.ty,
            w.data,
            cols,
            row_start,
            row_end,
            &xf[..b],
            &xq[..b],
            out_ptr,
            out_stride,
            caps,
        );
    }
}

// Cross-pass loop controller: `(1 - forget) * cur + gain * message`.
#[allow(clippy::too_many_arguments)]
fn apply_control(
    cur: &mut [f32],
    message: &[f32],
    lw: &LoopLayerWeights<'_>,
    ctrl: usize,
    b: usize,
    embed_dim: usize,
    cat: &mut [f32],
    gate: &mut [f32],
    gain: &mut [f32],
    forget: &mut [f32],
    ctrl_qs: &mut [QuantInput],
    caps: SimdCaps,
    runner: &dyn ParallelRunner,
) {
    let w_down = lw.ctrl_down[ctrl];
    let w_gain = lw.ctrl_gain[ctrl];
    let w_forget = lw.ctrl_forget[ctrl];
    let rank = w_down.rows;
    let workers = runner.worker_count().max(1);
    let down_q8_0 = needs_q8_0(w_down.ty);
    let down_q8_k = needs_q8_k(w_down.ty);
    let up_q8_0 = needs_q8_0(w_gain.ty) || needs_q8_0(w_forget.ty);
    let up_q8_k = needs_q8_k(w_gain.ty) || needs_q8_k(w_forget.ty);

    if b == 1 {
        let c_t = &mut cur[..embed_dim];
        let m_t = &message[..embed_dim];
        rms_norm_unit_into(c_t, 1e-6, &mut cat[..embed_dim], caps);
        rms_norm_unit_into(m_t, 1e-6, &mut cat[embed_dim..2 * embed_dim], caps);
        if down_q8_0 {
            ctrl_qs[0].prepare_q8_0(&cat[..2 * embed_dim]);
        }
        if down_q8_k {
            ctrl_qs[0].prepare_q8_k_fast(&cat[..2 * embed_dim], caps);
        }
        let dummy_q = &ctrl_qs[0];
        if workers > 1 && rank >= 32 {
            let cat_s = &cat[..2 * embed_dim];
            let gate_addr = gate.as_mut_ptr() as usize;
            runner.run_parallel(&|wid, total| {
                let chunk = ((rank.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(rank);
                let e = (s + chunk).min(rank);
                if s < e {
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut((gate_addr as *mut f32).add(s), e - s)
                    };
                    matvec_row_range(
                        w_down.ty,
                        w_down.data,
                        w_down.cols,
                        s,
                        e,
                        cat_s,
                        dummy_q,
                        dst,
                        caps,
                    );
                }
            });
        } else {
            matvec_row_range(
                w_down.ty,
                w_down.data,
                w_down.cols,
                0,
                rank,
                &cat[..2 * embed_dim],
                dummy_q,
                &mut gate[..rank],
                caps,
            );
        }

        if up_q8_0 {
            ctrl_qs[0].prepare_q8_0(&gate[..rank]);
        }
        if up_q8_k {
            ctrl_qs[0].prepare_q8_k_fast(&gate[..rank], caps);
        }
        let gate_q = &ctrl_qs[0];
        if workers > 1 && embed_dim >= 256 {
            let g_addr = gain.as_mut_ptr() as usize;
            let f_addr = forget.as_mut_ptr() as usize;
            let gate_s = &gate[..rank];
            runner.run_parallel(&|wid, total| {
                let chunk = ((embed_dim.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(embed_dim);
                let e = (s + chunk).min(embed_dim);
                if s < e {
                    let g_dst = unsafe {
                        core::slice::from_raw_parts_mut((g_addr as *mut f32).add(s), e - s)
                    };
                    let f_dst = unsafe {
                        core::slice::from_raw_parts_mut((f_addr as *mut f32).add(s), e - s)
                    };
                    matvec_row_range(
                        w_gain.ty,
                        w_gain.data,
                        rank,
                        s,
                        e,
                        gate_s,
                        gate_q,
                        g_dst,
                        caps,
                    );
                    matvec_row_range(
                        w_forget.ty,
                        w_forget.data,
                        rank,
                        s,
                        e,
                        gate_s,
                        gate_q,
                        f_dst,
                        caps,
                    );
                }
            });
        } else {
            matvec_row_range(
                w_gain.ty,
                w_gain.data,
                rank,
                0,
                embed_dim,
                &gate[..rank],
                gate_q,
                &mut gain[..embed_dim],
                caps,
            );
            matvec_row_range(
                w_forget.ty,
                w_forget.data,
                rank,
                0,
                embed_dim,
                &gate[..rank],
                gate_q,
                &mut forget[..embed_dim],
                caps,
            );
        }
        apply_loop_control_gate(c_t, m_t, &gain[..embed_dim], &forget[..embed_dim], caps);
        return;
    }

    let mut t0 = 0usize;
    while t0 < b {
        let c_len = (b - t0).min(CTRL_BATCH);
        let cat_stride = 2 * embed_dim;
        for ti in 0..c_len {
            let t = t0 + ti;
            let c_t = &cur[t * embed_dim..(t + 1) * embed_dim];
            let m_t = &message[t * embed_dim..(t + 1) * embed_dim];
            let dst = &mut cat[ti * cat_stride..(ti + 1) * cat_stride];
            rms_norm_unit_into(c_t, 1e-6, &mut dst[..embed_dim], caps);
            rms_norm_unit_into(m_t, 1e-6, &mut dst[embed_dim..cat_stride], caps);
            if down_q8_0 {
                ctrl_qs[ti].prepare_q8_0(dst);
            }
            if down_q8_k {
                ctrl_qs[ti].prepare_q8_k_fast(dst, caps);
            }
        }

        let gate_addr = gate.as_mut_ptr() as usize;
        let cat_active = &cat[..c_len * cat_stride];
        let qs_active = &ctrl_qs[..c_len];
        if workers > 1 && rank >= 32 {
            runner.run_parallel(&|wid, total| {
                let chunk = ((rank.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(rank);
                let e = (s + chunk).min(rank);
                if s < e {
                    matmul_ctrl_range(
                        w_down,
                        s,
                        e,
                        cat_active,
                        qs_active,
                        c_len,
                        gate_addr as *mut f32,
                        rank,
                        caps,
                    );
                }
            });
        } else {
            matmul_ctrl_range(
                w_down,
                0,
                rank,
                cat_active,
                qs_active,
                c_len,
                gate_addr as *mut f32,
                rank,
                caps,
            );
        }

        if up_q8_0 || up_q8_k {
            for (ti, xq) in ctrl_qs.iter_mut().take(c_len).enumerate() {
                let g_t = &gate[ti * rank..(ti + 1) * rank];
                if up_q8_0 {
                    xq.prepare_q8_0(g_t);
                }
                if up_q8_k {
                    xq.prepare_q8_k_fast(g_t, caps);
                }
            }
        }

        let g_addr = gain.as_mut_ptr() as usize;
        let f_addr = forget.as_mut_ptr() as usize;
        let gate_active = &gate[..c_len * rank];
        let qs_active = &ctrl_qs[..c_len];
        let total_rows = 2 * embed_dim;
        if workers > 1 && embed_dim >= 128 {
            runner.run_parallel(&|wid, total| {
                let chunk = ((total_rows.div_ceil(total) + 3) & !3).max(4);
                let s = (wid * chunk).min(total_rows);
                let e = (s + chunk).min(total_rows);
                if s < e {
                    if s < embed_dim {
                        matmul_ctrl_range(
                            w_gain,
                            s,
                            e.min(embed_dim),
                            gate_active,
                            qs_active,
                            c_len,
                            g_addr as *mut f32,
                            embed_dim,
                            caps,
                        );
                    }
                    if e > embed_dim {
                        let fs = s.saturating_sub(embed_dim);
                        let fe = e - embed_dim;
                        matmul_ctrl_range(
                            w_forget,
                            fs,
                            fe,
                            gate_active,
                            qs_active,
                            c_len,
                            f_addr as *mut f32,
                            embed_dim,
                            caps,
                        );
                    }
                }
            });
        } else {
            matmul_ctrl_range(
                w_gain,
                0,
                embed_dim,
                gate_active,
                qs_active,
                c_len,
                g_addr as *mut f32,
                embed_dim,
                caps,
            );
            matmul_ctrl_range(
                w_forget,
                0,
                embed_dim,
                gate_active,
                qs_active,
                c_len,
                f_addr as *mut f32,
                embed_dim,
                caps,
            );
        }

        for ti in 0..c_len {
            let t = t0 + ti;
            let c_t = &mut cur[t * embed_dim..(t + 1) * embed_dim];
            let m_t = &message[t * embed_dim..(t + 1) * embed_dim];
            let go = ti * embed_dim;
            apply_loop_control_gate(
                c_t,
                m_t,
                &gain[go..go + embed_dim],
                &forget[go..go + embed_dim],
                caps,
            );
        }
        t0 += c_len;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn conv4_static_slice(
    tok_buf: &mut [f32],
    h0: &mut [f32],
    h1: &mut [f32],
    h2: &mut [f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    inv_sqrt: f32,
) {
    let (tc, tr) = tok_buf.as_chunks_mut::<4>();
    let (h0c, h0r) = h0.as_chunks_mut::<4>();
    let (h1c, h1r) = h1.as_chunks_mut::<4>();
    let (h2c, h2r) = h2.as_chunks_mut::<4>();
    let (w0c, w0r) = w0.as_chunks::<4>();
    let (w1c, w1r) = w1.as_chunks::<4>();
    let (w2c, w2r) = w2.as_chunks::<4>();
    let (w3c, w3r) = w3.as_chunks::<4>();
    for (((t4, (s0_4, (s1_4, s2_4))), (u0_4, u1_4)), (u2_4, u3_4)) in tc
        .iter_mut()
        .zip(h0c.iter_mut().zip(h1c.iter_mut().zip(h2c.iter_mut())))
        .zip(w0c.iter().zip(w1c.iter()))
        .zip(w2c.iter().zip(w3c.iter()))
    {
        for k in 0..4 {
            let cur_v = t4[k];
            let s0 = s0_4[k];
            let s1 = s1_4[k];
            let s2 = s2_4[k];
            let out = s0 * u0_4[k] + s1 * u1_4[k] + s2 * u2_4[k] + cur_v * u3_4[k];
            s0_4[k] = s1;
            s1_4[k] = s2;
            s2_4[k] = cur_v;
            t4[k] = (cur_v + out) * inv_sqrt;
        }
    }
    for (((t, (s0_r, (s1_r, s2_r))), (&u0, &u1)), (&u2, &u3)) in tr
        .iter_mut()
        .zip(h0r.iter_mut().zip(h1r.iter_mut().zip(h2r.iter_mut())))
        .zip(w0r.iter().zip(w1r.iter()))
        .zip(w2r.iter().zip(w3r.iter()))
    {
        let cur_v = *t;
        let s0 = *s0_r;
        let s1 = *s1_r;
        let s2 = *s2_r;
        let out = s0 * u0 + s1 * u1 + s2 * u2 + cur_v * u3;
        *s0_r = s1;
        *s1_r = s2;
        *s2_r = cur_v;
        *t = (cur_v + out) * inv_sqrt;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn conv4_dynamic_slice(
    tok_buf: &mut [f32],
    h0: &mut [f32],
    h1: &mut [f32],
    h2: &mut [f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    d: [f32; 4],
    inv_sqrt: f32,
) {
    let [d0, d1, d2, d3] = d;
    let (tc, tr) = tok_buf.as_chunks_mut::<4>();
    let (h0c, h0r) = h0.as_chunks_mut::<4>();
    let (h1c, h1r) = h1.as_chunks_mut::<4>();
    let (h2c, h2r) = h2.as_chunks_mut::<4>();
    let (w0c, w0r) = w0.as_chunks::<4>();
    let (w1c, w1r) = w1.as_chunks::<4>();
    let (w2c, w2r) = w2.as_chunks::<4>();
    let (w3c, w3r) = w3.as_chunks::<4>();
    for (((t4, (s0_4, (s1_4, s2_4))), (u0_4, u1_4)), (u2_4, u3_4)) in tc
        .iter_mut()
        .zip(h0c.iter_mut().zip(h1c.iter_mut().zip(h2c.iter_mut())))
        .zip(w0c.iter().zip(w1c.iter()))
        .zip(w2c.iter().zip(w3c.iter()))
    {
        for k in 0..4 {
            let cur_v = t4[k];
            let s0 = s0_4[k];
            let s1 = s1_4[k];
            let s2 = s2_4[k];
            let mut out = s0 * u0_4[k] + s1 * u1_4[k] + s2 * u2_4[k] + cur_v * u3_4[k];
            out += cur_v * d0 + s2 * d1 + s1 * d2 + s0 * d3;
            s0_4[k] = s1;
            s1_4[k] = s2;
            s2_4[k] = cur_v;
            t4[k] = (cur_v + out) * inv_sqrt;
        }
    }
    for (((t, (s0_r, (s1_r, s2_r))), (&u0, &u1)), (&u2, &u3)) in tr
        .iter_mut()
        .zip(h0r.iter_mut().zip(h1r.iter_mut().zip(h2r.iter_mut())))
        .zip(w0r.iter().zip(w1r.iter()))
        .zip(w2r.iter().zip(w3r.iter()))
    {
        let cur_v = *t;
        let s0 = *s0_r;
        let s1 = *s1_r;
        let s2 = *s2_r;
        let mut out = s0 * u0 + s1 * u1 + s2 * u2 + cur_v * u3;
        out += cur_v * d0 + s2 * d1 + s1 * d2 + s0 * d3;
        *s0_r = s1;
        *s1_r = s2;
        *s2_r = cur_v;
        *t = (cur_v + out) * inv_sqrt;
    }
}

// Causal depthwise short convolution with residual + optional per-head dynamic taps.
// For `n_conv == 4`, uses contiguous SoA layout `[tap][channel]` for weights and `[lag][channel]`
// for history so every channel loop auto-vectorizes cleanly with zero gather/scatter.
#[allow(clippy::too_many_arguments)]
fn convolve_batch(
    buf: &mut [f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    conv_state: &mut [f32],
    conv_snaps: &mut [f32],
    conv_total_len: usize,
    base_off: usize,
    n_channels: usize,
    n_conv: usize,
    head_dim: usize,
    b: usize,
    save_snaps: bool,
) {
    let hist_len = n_conv - 1;
    let inv_sqrt = 1.0 / f32_sqrt(((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32);
    let n_heads = if dynamic.is_some() {
        n_channels / head_dim
    } else {
        0
    };

    for t in 0..b {
        let tok_buf = &mut buf[t * n_channels..(t + 1) * n_channels];
        let snap_base = t * conv_total_len + base_off;
        if n_conv == 4 {
            let w0 = &weight[0..n_channels];
            let w1 = &weight[n_channels..2 * n_channels];
            let w2 = &weight[2 * n_channels..3 * n_channels];
            let w3 = &weight[3 * n_channels..4 * n_channels];
            let state_slice = &mut conv_state[base_off..base_off + 3 * n_channels];
            let (h0, rest) = state_slice.split_at_mut(n_channels);
            let (h1, h2) = rest.split_at_mut(n_channels);
            match dynamic {
                None => conv4_static_slice(tok_buf, h0, h1, h2, w0, w1, w2, w3, inv_sqrt),
                Some(dyn_all) => {
                    let dyn_t = &dyn_all[t * n_heads * 4..(t + 1) * n_heads * 4];
                    for h in 0..n_heads {
                        let d = [
                            dyn_t[h * 4],
                            dyn_t[h * 4 + 1],
                            dyn_t[h * 4 + 2],
                            dyn_t[h * 4 + 3],
                        ];
                        let c0 = h * head_dim;
                        let c1 = c0 + head_dim;
                        conv4_dynamic_slice(
                            &mut tok_buf[c0..c1],
                            &mut h0[c0..c1],
                            &mut h1[c0..c1],
                            &mut h2[c0..c1],
                            &w0[c0..c1],
                            &w1[c0..c1],
                            &w2[c0..c1],
                            &w3[c0..c1],
                            d,
                            inv_sqrt,
                        );
                    }
                }
            }
            if save_snaps {
                conv_snaps[snap_base..snap_base + 3 * n_channels]
                    .copy_from_slice(&conv_state[base_off..base_off + 3 * n_channels]);
            }
        } else {
            let dyn_t = dynamic.map(|d| &d[t * n_heads * n_conv..(t + 1) * n_heads * n_conv]);
            for c in 0..n_channels {
                let cur_v = tok_buf[c];
                let ho = base_off + c * hist_len;
                let wo = c * n_conv;
                let mut out = cur_v * weight[wo + hist_len];
                for k in 0..hist_len {
                    out += conv_state[ho + k] * weight[wo + k];
                }
                if let Some(dt) = dyn_t {
                    let dp = &dt[(c / head_dim) * n_conv..];
                    out += cur_v * dp[0];
                    for lag in 1..n_conv {
                        out += conv_state[ho + (n_conv - 1 - lag)] * dp[lag];
                    }
                }
                for k in 0..hist_len - 1 {
                    conv_state[ho + k] = conv_state[ho + k + 1];
                }
                conv_state[ho + hist_len - 1] = cur_v;
                if save_snaps {
                    let so = snap_base + c * hist_len;
                    conv_snaps[so..so + hist_len].copy_from_slice(&conv_state[ho..ho + hist_len]);
                }
                tok_buf[c] = (cur_v + out) * inv_sqrt;
            }
        }
    }
}
