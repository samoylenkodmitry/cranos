use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::gguf::{GgmlType, GgufFile, TensorInfo};
use crate::inkling2::{Inkling2Model, Inkling2State, LogitsMode, LoopCdMode};
use crate::math::{
    add_in_place, apply_rope_in_place, build_rope_tables_recurrence, exp_sub_sum_in_place, f32_exp,
    f32_sqrt, rms_norm_in_place, rms_norm_slice, scale_in_place, silu_mul_in_place,
};
use crate::quant::{
    QuantInput, SimdCaps, axpy_f16_vec_group4, dequantize_row, dot_f16_vec_group4,
    f32_to_f16_slice, matmul_batch_row_range_ptr, matvec_row_range, needs_q8_0, needs_q8_k,
};
use crate::qwen4exp::{Qwen4ExpModel, Qwen4ExpState};
use crate::tokenizer::Tokenizer;

/// Error string returned when a [`ParallelRunner`] reports cancellation mid-forward pass.
pub const CANCELLED_ERR: &str = "inference cancelled";

/// Abstraction over bare-metal SMP spin-barrier pool (`cranos-kernel`) and
/// host `std::thread::scope` (Linux verification & benchmarks).
pub trait ParallelRunner {
    fn worker_count(&self) -> usize;
    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync));
    /// Optional cooperative hook called between transformer layers on Core 0
    /// so bare-metal hosts keep pointer motion and thermal/fan updates live
    /// during long prefill or speculative verification batches.
    fn poll_progress(&self) {}
    /// Returns `true` when the caller has cancelled the in-flight inference turn.
    fn is_cancelled(&self) -> bool {
        false
    }
}

pub struct SerialRunner;

impl ParallelRunner for SerialRunner {
    fn worker_count(&self) -> usize {
        1
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        work(0, 1);
    }
}

#[derive(Clone, Copy, Debug)]
struct WeightMatrix<'a> {
    ty: GgmlType,
    cols: usize,
    rows: usize,
    data: &'a [u8],
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub name: String,
    pub n_layers: usize,
    pub n_logical_layers: usize,
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_neox: bool,
    pub is_moe: bool,
    pub is_looped: bool,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub total_weight_bytes: u64,
}

struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    attn_q: WeightMatrix<'a>,
    attn_k: WeightMatrix<'a>,
    attn_v: WeightMatrix<'a>,
    attn_output: WeightMatrix<'a>,
    attn_q_bias: Option<Vec<f32>>,
    attn_k_bias: Option<Vec<f32>>,
    attn_v_bias: Option<Vec<f32>>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate: WeightMatrix<'a>,
    ffn_up: WeightMatrix<'a>,
    ffn_down: WeightMatrix<'a>,
}

struct DenseWeights<'a> {
    token_embd: WeightMatrix<'a>,
    output_norm: Vec<f32>,
    output: WeightMatrix<'a>,
    layers: Vec<LayerWeights<'a>>,
    rope_cos: Vec<f32>, // [max_seq_len * (head_dim / 2)]
    rope_sin: Vec<f32>,
}

enum ModelBackend<'a> {
    Dense(DenseWeights<'a>),
    Inkling2(Box<Inkling2Model<'a>>),
    Qwen4Exp(Box<Qwen4ExpModel<'a>>),
}

pub struct Model<'a> {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub caps: SimdCaps,
    backend: ModelBackend<'a>,
}

/// Read-only view of a pure-`Q8_0` dense Llama-style model for direct GPU upload.
pub struct DenseQ8LayerView<'a> {
    pub attn_norm: &'a [f32],
    pub attn_q: &'a [u8],
    pub attn_k: &'a [u8],
    pub attn_v: &'a [u8],
    pub attn_output: &'a [u8],
    pub ffn_norm: &'a [f32],
    pub ffn_gate: &'a [u8],
    pub ffn_up: &'a [u8],
    pub ffn_down: &'a [u8],
}

pub struct DenseQ8View<'a> {
    pub token_embd: &'a [u8],
    pub output_norm: &'a [f32],
    pub output: &'a [u8],
    pub rope_cos: &'a [f32],
    pub rope_sin: &'a [f32],
    pub layers: Vec<DenseQ8LayerView<'a>>,
}

impl<'a> Model<'a> {
    /// Returns raw weight slices when the model is a pure-`Q8_0` dense transformer
    /// compatible with the bare-metal Turing `dp4a` GPU backend (`head_dim == 128`,
    /// `embed_dim` and `ffn_dim` multiples of 512, no biases or QK-norm).
    pub fn dense_q8_view(&self) -> Option<DenseQ8View<'_>> {
        let ModelBackend::Dense(d) = &self.backend else {
            return None;
        };
        let c = &self.config;
        if c.head_dim != 128 || !c.embed_dim.is_multiple_of(512) || !c.ffn_dim.is_multiple_of(512) {
            return None;
        }
        if d.token_embd.ty != GgmlType::Q8_0 || d.output.ty != GgmlType::Q8_0 {
            return None;
        }
        let mut layers = Vec::with_capacity(d.layers.len());
        for l in &d.layers {
            if l.attn_q.ty != GgmlType::Q8_0
                || l.attn_k.ty != GgmlType::Q8_0
                || l.attn_v.ty != GgmlType::Q8_0
                || l.attn_output.ty != GgmlType::Q8_0
                || l.ffn_gate.ty != GgmlType::Q8_0
                || l.ffn_up.ty != GgmlType::Q8_0
                || l.ffn_down.ty != GgmlType::Q8_0
                || l.attn_q_bias.is_some()
                || l.attn_k_bias.is_some()
                || l.attn_v_bias.is_some()
                || l.attn_q_norm.is_some()
                || l.attn_k_norm.is_some()
            {
                return None;
            }
            layers.push(DenseQ8LayerView {
                attn_norm: &l.attn_norm,
                attn_q: l.attn_q.data,
                attn_k: l.attn_k.data,
                attn_v: l.attn_v.data,
                attn_output: l.attn_output.data,
                ffn_norm: &l.ffn_norm,
                ffn_gate: l.ffn_gate.data,
                ffn_up: l.ffn_up.data,
                ffn_down: l.ffn_down.data,
            });
        }
        Some(DenseQ8View {
            token_embd: d.token_embd.data,
            output_norm: &d.output_norm,
            output: d.output.data,
            rope_cos: &d.rope_cos,
            rope_sin: &d.rope_sin,
            layers,
        })
    }

    pub fn qwen4exp(&self) -> Option<&Qwen4ExpModel<'a>> {
        match &self.backend {
            ModelBackend::Qwen4Exp(m) => Some(m),
            _ => None,
        }
    }
}

enum KvBuffer {
    Heap(Vec<u16>),
    Arena(&'static mut [u16]),
}

impl core::ops::Deref for KvBuffer {
    type Target = [u16];

    fn deref(&self) -> &[u16] {
        match self {
            Self::Heap(v) => v,
            Self::Arena(s) => s,
        }
    }
}

impl core::ops::DerefMut for KvBuffer {
    fn deref_mut(&mut self) -> &mut [u16] {
        match self {
            Self::Heap(v) => v,
            Self::Arena(s) => s,
        }
    }
}

pub struct KvCache {
    pub max_seq_len: usize,
    kv_dim: usize,
    // F16 KV cache: 2x lower bandwidth than F32, hardware F16C conversion
    k_cache: KvBuffer,
    v_cache: KvBuffer,
    pub pos: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let total = cfg.n_layers * cfg.max_seq_len * kv_dim;
        Self {
            max_seq_len: cfg.max_seq_len,
            kv_dim,
            k_cache: KvBuffer::Heap(vec![0u16; total]),
            v_cache: KvBuffer::Heap(vec![0u16; total]),
            pos: 0,
        }
    }

    pub fn empty(max_seq_len: usize) -> Self {
        Self {
            max_seq_len,
            kv_dim: 0,
            k_cache: KvBuffer::Heap(Vec::new()),
            v_cache: KvBuffer::Heap(Vec::new()),
            pos: 0,
        }
    }

    pub fn clear(&mut self) {
        self.pos = 0;
    }

    /// Returns `true` when both dense K and V backing slices are allocated.
    pub fn is_allocated(&self) -> bool {
        !self.k_cache.is_empty() && !self.v_cache.is_empty()
    }

    #[inline]
    fn offset(&self, layer: usize, pos: usize) -> usize {
        (layer * self.max_seq_len + pos) * self.kv_dim
    }
}

const DENSE_MAX_BATCH: usize = 8;

// Lazily-allocated 8-token batch workspace for weight-reusing dense prefill GEMM.
struct DenseBatchScratch {
    arena: Vec<f32>,
    quant_ins: [QuantInput; DENSE_MAX_BATCH],
    embed: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn: usize,
}

struct DenseBatchSlices<'a> {
    x: &'a mut [f32],
    xb: &'a mut [f32],
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    attn_out: &'a mut [f32],
    proj_out: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
}

impl DenseBatchScratch {
    fn new(cfg: &ModelConfig) -> Self {
        let embed = cfg.embed_dim;
        let ffn = cfg.ffn_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_dim = embed.max(ffn).max(q_dim);
        let per_tok = 3 * embed + 2 * q_dim + 2 * kv_dim + 2 * ffn;
        Self {
            arena: vec![0.0; DENSE_MAX_BATCH * per_tok],
            quant_ins: core::array::from_fn(|_| QuantInput::with_max_dim(max_dim)),
            embed,
            q_dim,
            kv_dim,
            ffn,
        }
    }

    fn parts(&mut self) -> (DenseBatchSlices<'_>, &mut [QuantInput; DENSE_MAX_BATCH]) {
        let e = DENSE_MAX_BATCH * self.embed;
        let qn = DENSE_MAX_BATCH * self.q_dim;
        let kvn = DENSE_MAX_BATCH * self.kv_dim;
        let fn_ = DENSE_MAX_BATCH * self.ffn;
        let (x, rest) = self.arena.split_at_mut(e);
        let (xb, rest) = rest.split_at_mut(e);
        let (q, rest) = rest.split_at_mut(qn);
        let (k, rest) = rest.split_at_mut(kvn);
        let (v, rest) = rest.split_at_mut(kvn);
        let (attn_out, rest) = rest.split_at_mut(qn);
        let (proj_out, rest) = rest.split_at_mut(e);
        let (gate, up) = rest.split_at_mut(fn_);
        (
            DenseBatchSlices {
                x,
                xb,
                q,
                k,
                v,
                attn_out,
                proj_out,
                gate,
                up: &mut up[..fn_],
            },
            &mut self.quant_ins,
        )
    }
}

struct DenseDecodeSlices<'a> {
    x: &'a mut [f32],
    xb: &'a mut [f32],
    q: &'a mut [f32],
    k: &'a mut [f32],
    v: &'a mut [f32],
    attn_out: &'a mut [f32],
    proj_out: &'a mut [f32],
    gate: &'a mut [f32],
    up: &'a mut [f32],
}

fn split_dense_arena(
    arena: &mut [f32],
    embed: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn: usize,
) -> DenseDecodeSlices<'_> {
    let (x, rest) = arena.split_at_mut(embed);
    let (xb, rest) = rest.split_at_mut(embed);
    let (q, rest) = rest.split_at_mut(q_dim);
    let (k, rest) = rest.split_at_mut(kv_dim);
    let (v, rest) = rest.split_at_mut(kv_dim);
    let (attn_out, rest) = rest.split_at_mut(q_dim);
    let (proj_out, rest) = rest.split_at_mut(embed);
    let (gate, up) = rest.split_at_mut(ffn);
    DenseDecodeSlices {
        x,
        xb,
        q,
        k,
        v,
        attn_out,
        proj_out,
        gate,
        up: &mut up[..ffn],
    }
}

/// Pre-allocated per-session inference workspace (zero heap allocations during token decode).
pub struct InferenceState {
    pub kv: KvCache,
    dense_arena: Vec<f32>,
    dense_dims: (usize, usize, usize, usize),
    pub logits: Vec<f32>,
    quant_in: QuantInput,
    dense_batch: Option<DenseBatchScratch>,
    inkling2: Option<Inkling2State>,
    qwen4exp: Option<Qwen4ExpState>,
    vocab_size: usize,
}

impl InferenceState {
    pub fn new(cfg: &ModelConfig) -> Self {
        Self::with_kv(cfg, KvCache::new(cfg))
    }

    /// Returns `true` when dense CPU KV storage is attached.
    pub fn has_dense_kv(&self) -> bool {
        self.kv.is_allocated()
    }

    /// Attaches dense CPU KV arena storage on demand (e.g. when a GPU-first dense load falls back
    /// to CPU inference). No-op if storage is already attached or the model is non-dense.
    pub fn attach_dense_kv(
        &mut self,
        model: &Model<'_>,
        reserve: impl FnOnce(usize) -> Result<&'static mut [u16], &'static str>,
    ) -> Result<(), &'static str> {
        if self.kv.is_allocated() {
            return Ok(());
        }
        let elements = model.dense_kv_elements()?;
        if elements == 0 {
            return Ok(());
        }
        let cfg = &model.config;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let storage = reserve(elements)?;
        if storage.len() != elements {
            return Err("incorrect KV cache reservation");
        }
        let (keys, values) = storage.split_at_mut(elements / 2);
        self.kv = KvCache {
            max_seq_len: cfg.max_seq_len,
            kv_dim,
            k_cache: KvBuffer::Arena(keys),
            v_cache: KvBuffer::Arena(values),
            pos: 0,
        };
        Ok(())
    }

    fn with_kv(cfg: &ModelConfig, kv: KvCache) -> Self {
        let embed = cfg.embed_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ffn = cfg.ffn_dim;
        let max_dim = embed.max(ffn).max(q_dim);
        let arena_len = 3 * embed + 2 * q_dim + 2 * kv_dim + 2 * ffn;
        Self {
            kv,
            dense_arena: vec![0.0; arena_len],
            dense_dims: (embed, q_dim, kv_dim, ffn),
            logits: vec![0.0; cfg.vocab_size],
            quant_in: QuantInput::with_max_dim(max_dim),
            dense_batch: None,
            inkling2: None,
            qwen4exp: None,
            vocab_size: cfg.vocab_size,
        }
    }

    pub fn new_for_model(model: &Model<'_>) -> Self {
        match &model.backend {
            ModelBackend::Dense(_) => Self::new(&model.config),
            ModelBackend::Inkling2(ink) => Self {
                kv: KvCache::empty(ink.config.max_seq_len),
                dense_arena: Vec::new(),
                dense_dims: (0, 0, 0, 0),
                logits: vec![0.0; ink.config.vocab_size_unpadded],
                quant_in: QuantInput::with_max_dim(0),
                dense_batch: None,
                inkling2: Some(Inkling2State::new_for_model(ink)),
                qwen4exp: None,
                vocab_size: ink.config.vocab_size_unpadded,
            },
            ModelBackend::Qwen4Exp(q4) => Self {
                kv: KvCache::empty(q4.config.max_seq_len),
                dense_arena: Vec::new(),
                dense_dims: (0, 0, 0, 0),
                logits: vec![0.0; q4.config.vocab_size],
                quant_in: QuantInput::with_max_dim(0),
                dense_batch: None,
                inkling2: None,
                qwen4exp: Some(Qwen4ExpState::new_for_model(q4)),
                vocab_size: q4.config.vocab_size,
            },
        }
    }

    /// Pre-allocates dense batched-prefill scratch so subsequent `forward_batch`
    /// calls run with zero heap allocations.
    pub fn ensure_batch_scratch(&mut self, model: &Model<'_>) {
        if matches!(model.backend, ModelBackend::Dense(_)) && self.dense_batch.is_none() {
            self.dense_batch = Some(DenseBatchScratch::new(&model.config));
        }
    }

    pub fn reset(&mut self) {
        self.kv.clear();
        if let Some(ink) = &mut self.inkling2 {
            ink.reset();
        }
        if let Some(q4) = &mut self.qwen4exp {
            q4.reset();
        }
    }

    pub fn pos(&self) -> usize {
        if let Some(ink) = &self.inkling2 {
            ink.pos
        } else if let Some(q4) = &self.qwen4exp {
            q4.pos
        } else {
            self.kv.pos
        }
    }

    pub fn set_pos(&mut self, pos: usize) {
        self.kv.pos = pos;
        if let Some(ink) = &mut self.inkling2 {
            ink.pos = pos;
        }
        if let Some(q4) = &mut self.qwen4exp {
            q4.pos = pos;
        }
    }

    pub fn set_loopcd_mode(&mut self, mode: LoopCdMode) {
        if let Some(ink) = &mut self.inkling2 {
            ink.loopcd_mode = mode;
        }
    }

    pub fn loopcd_mode(&self) -> LoopCdMode {
        self.inkling2
            .as_ref()
            .map(|i| i.loopcd_mode)
            .unwrap_or(LoopCdMode::Off)
    }

    /// Rolls back speculative state after accepting `step_idx + 1` tokens in a verification batch.
    pub fn rollback_to_batch_step(&mut self, step_idx: usize, new_pos: usize) {
        self.kv.pos = new_pos;
        if let Some(ink) = &mut self.inkling2 {
            ink.rollback_to_batch_step(step_idx, new_pos);
        }
    }

    /// Mutable logits slice for token `idx` of the most recent `forward_batch(..., LogitsMode::All, ...)`.
    pub fn batch_logits_mut(&mut self, idx: usize) -> &mut [f32] {
        if let Some(ink) = &mut self.inkling2 {
            let s = idx * self.vocab_size;
            &mut ink.logits_batch[s..s + self.vocab_size]
        } else {
            &mut self.logits
        }
    }
}

fn load_matrix_from<'a>(info: &TensorInfo, data: &'a [u8]) -> WeightMatrix<'a> {
    let cols = info.dims[0];
    let rows = if info.n_dims >= 2 { info.dims[1] } else { 1 };
    WeightMatrix {
        ty: info.ty,
        cols,
        rows,
        data,
    }
}

fn load_matrix<'a>(gguf: &GgufFile<'a>, name: &str) -> Result<WeightMatrix<'a>, &'static str> {
    let (info, data) = gguf.tensor_bytes(name).ok_or("missing weight tensor")?;
    Ok(load_matrix_from(info, data))
}

fn load_layer_matrix<'a>(
    gguf: &GgufFile<'a>,
    layer: usize,
    suffix: &str,
) -> Result<WeightMatrix<'a>, &'static str> {
    let (info, data) = gguf
        .tensor_bytes_layer(layer, suffix)
        .ok_or("missing weight tensor")?;
    Ok(load_matrix_from(info, data))
}

fn dequant_1d_f32(info: &TensorInfo, data: &[u8]) -> Vec<f32> {
    let len = info.dims[0];
    if info.ty == GgmlType::F32 && data.len() >= len.saturating_mul(4) {
        let mut out = Vec::with_capacity(len);
        for c in data[..len * 4].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*c));
        }
        return out;
    }
    let mut out = vec![0.0f32; len];
    dequantize_row(info.ty, data, &mut out);
    out
}

fn load_f32_vec(gguf: &GgufFile<'_>, name: &str) -> Result<Vec<f32>, &'static str> {
    let (info, data) = gguf.tensor_bytes(name).ok_or("missing 1D weight tensor")?;
    Ok(dequant_1d_f32(info, data))
}

fn load_layer_f32_vec(
    gguf: &GgufFile<'_>,
    layer: usize,
    suffix: &str,
) -> Result<Vec<f32>, &'static str> {
    let (info, data) = gguf
        .tensor_bytes_layer(layer, suffix)
        .ok_or("missing 1D weight tensor")?;
    Ok(dequant_1d_f32(info, data))
}

fn load_optional_layer_f32_vec(
    gguf: &GgufFile<'_>,
    layer: usize,
    suffix: &str,
) -> Option<Vec<f32>> {
    let (info, data) = gguf.tensor_bytes_layer(layer, suffix)?;
    Some(dequant_1d_f32(info, data))
}

impl<'a> Model<'a> {
    pub fn load(gguf_bytes: &'a [u8], max_seq_len: usize) -> Result<Self, &'static str> {
        let gguf = GgufFile::parse_without_tokenizer(gguf_bytes)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let arch = String::from(gguf.get_str("general.architecture").unwrap_or("qwen3"));
        let name = String::from(gguf.get_str("general.name").unwrap_or("Qwen3"));

        if arch == "inkling2" || arch == "inkling2_loop" {
            let ink = Inkling2Model::load(&gguf, arch.clone(), name.clone(), max_seq_len)?;
            let c = &ink.config;
            let config = ModelConfig {
                arch,
                name,
                n_layers: c.n_phys,
                n_logical_layers: c.n_slots,
                embed_dim: c.embed_dim,
                ffn_dim: c.max_ff_exp(),
                n_heads: c.n_heads[0],
                n_kv_heads: c.n_kv_heads[0],
                head_dim: c.head_dim,
                vocab_size: c.vocab_size_unpadded,
                max_seq_len: c.max_seq_len,
                rms_norm_eps: c.rms_norm_eps,
                rope_freq_base: 0.0,
                rope_neox: false,
                is_moe: true,
                is_looped: c.is_loop,
                n_experts: c.n_expert,
                n_experts_used: c.max_expert_used(),
                total_weight_bytes: c.total_weight_bytes,
            };
            let caps = ink.caps;
            return Ok(Self {
                config,
                tokenizer,
                caps,
                backend: ModelBackend::Inkling2(Box::new(ink)),
            });
        }

        if arch == "qwen4exp" {
            let q4 = Qwen4ExpModel::load(&gguf, arch.clone(), name.clone(), max_seq_len)?;
            let c = &q4.config;
            let config = ModelConfig {
                arch,
                name,
                n_layers: c.n_layers,
                n_logical_layers: c.n_layers,
                embed_dim: c.embed_dim,
                ffn_dim: c.ff_exp,
                n_heads: c.n_heads,
                n_kv_heads: c.n_kv_heads,
                head_dim: c.head_dim,
                vocab_size: c.vocab_size,
                max_seq_len: c.max_seq_len,
                rms_norm_eps: c.rms_norm_eps,
                rope_freq_base: c.rope_freq_base,
                rope_neox: true,
                is_moe: true,
                is_looped: false,
                n_experts: c.n_experts,
                n_experts_used: c.n_experts_used,
                total_weight_bytes: c.total_weight_bytes,
            };
            let caps = q4.caps;
            return Ok(Self {
                config,
                tokenizer,
                caps,
                backend: ModelBackend::Qwen4Exp(Box::new(q4)),
            });
        }

        let n_layers = gguf
            .get_arch_u64(&arch, "block_count")
            .ok_or("missing block_count")? as usize;
        let embed_dim = gguf
            .get_arch_u64(&arch, "embedding_length")
            .ok_or("missing embedding_length")? as usize;
        let ffn_dim = gguf
            .get_arch_u64(&arch, "feed_forward_length")
            .ok_or("missing feed_forward_length")? as usize;
        let n_heads = gguf
            .get_arch_u64(&arch, "attention.head_count")
            .ok_or("missing head_count")? as usize;
        let n_kv_heads = gguf
            .get_arch_u64(&arch, "attention.head_count_kv")
            .unwrap_or(n_heads as u64) as usize;
        if n_layers == 0
            || n_layers > gguf.tensors.len() / 6
            || embed_dim == 0
            || ffn_dim == 0
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
        {
            return Err("invalid dense model dimensions");
        }

        let token_embd = load_matrix(&gguf, "token_embd.weight")?;
        let vocab_size = token_embd.rows;
        if vocab_size == 0 {
            return Err("empty vocabulary");
        }
        let output_norm = load_f32_vec(&gguf, "output_norm.weight")?;
        // Qwen3-0.6B/1.7B/4B tie lm_head to token_embd when output.weight is absent.
        let (tied_output, output) = match load_matrix(&gguf, "output.weight") {
            Ok(m) => (false, m),
            Err(_) => (true, token_embd),
        };

        // Derive head_dim from metadata or blk.0.attn_q.weight rows (CRITICAL for Qwen3!).
        let q0 = load_layer_matrix(&gguf, 0, "attn_q.weight")?;
        let head_dim = gguf
            .get_arch_u64(&arch, "attention.key_length")
            .map(|v| v as usize)
            .unwrap_or_else(|| q0.rows / n_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err("invalid head_dim");
        }

        let rms_norm_eps = gguf
            .get_arch_f32(&arch, "attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_freq_base = gguf
            .get_arch_f32(&arch, "rope.freq_base")
            .unwrap_or(1_000_000.0);
        // Qwen2 / Qwen3 use NeoX split-half RoPE; Llama uses interleaved RoPE.
        let rope_neox =
            arch.starts_with("qwen") || arch.starts_with("gemma") || arch.starts_with("phi");

        let ctx_len = gguf
            .get_arch_u64(&arch, "context_length")
            .map(|v| (v as usize).min(max_seq_len))
            .unwrap_or(max_seq_len);

        let mut layers = Vec::with_capacity(n_layers);
        let mut total_weight_bytes = if tied_output {
            token_embd.data.len() as u64
        } else {
            (token_embd.data.len() + output.data.len()) as u64
        };
        for l in 0..n_layers {
            let attn_norm = load_layer_f32_vec(&gguf, l, "attn_norm.weight")?;
            let attn_q = load_layer_matrix(&gguf, l, "attn_q.weight")?;
            let attn_k = load_layer_matrix(&gguf, l, "attn_k.weight")?;
            let attn_v = load_layer_matrix(&gguf, l, "attn_v.weight")?;
            let attn_output = load_layer_matrix(&gguf, l, "attn_output.weight")?;
            let attn_q_bias = load_optional_layer_f32_vec(&gguf, l, "attn_q.bias");
            let attn_k_bias = load_optional_layer_f32_vec(&gguf, l, "attn_k.bias");
            let attn_v_bias = load_optional_layer_f32_vec(&gguf, l, "attn_v.bias");
            let attn_q_norm = load_optional_layer_f32_vec(&gguf, l, "attn_q_norm.weight");
            let attn_k_norm = load_optional_layer_f32_vec(&gguf, l, "attn_k_norm.weight");
            let ffn_norm = load_layer_f32_vec(&gguf, l, "ffn_norm.weight")?;
            let ffn_gate = load_layer_matrix(&gguf, l, "ffn_gate.weight")?;
            let ffn_up = load_layer_matrix(&gguf, l, "ffn_up.weight")?;
            let ffn_down = load_layer_matrix(&gguf, l, "ffn_down.weight")?;

            total_weight_bytes += (attn_q.data.len()
                + attn_k.data.len()
                + attn_v.data.len()
                + attn_output.data.len()
                + ffn_gate.data.len()
                + ffn_up.data.len()
                + ffn_down.data.len()) as u64;

            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        // Precompute RoPE cos/sin table for positions 0..ctx_len using f64 angle recurrence
        // re-anchored every 32 positions (zero temporary heap allocations).
        let half = head_dim / 2;
        let rope_elems = ctx_len
            .checked_mul(half)
            .ok_or("RoPE table size overflow")?;
        let mut rope_cos = vec![0.0f32; rope_elems];
        let mut rope_sin = vec![0.0f32; rope_elems];
        build_rope_tables_recurrence(
            &mut rope_cos,
            &mut rope_sin,
            ctx_len,
            head_dim,
            rope_freq_base,
        );

        Ok(Self {
            config: ModelConfig {
                arch,
                name,
                n_layers,
                n_logical_layers: n_layers,
                embed_dim,
                ffn_dim,
                n_heads,
                n_kv_heads,
                head_dim,
                vocab_size,
                max_seq_len: ctx_len,
                rms_norm_eps,
                rope_freq_base,
                rope_neox,
                is_moe: false,
                is_looped: false,
                n_experts: 0,
                n_experts_used: 0,
                total_weight_bytes,
            },
            tokenizer,
            caps: SimdCaps::detect(),
            backend: ModelBackend::Dense(DenseWeights {
                token_embd,
                output_norm,
                output,
                layers,
                rope_cos,
                rope_sin,
            }),
        })
    }

    pub fn new_state(&self) -> InferenceState {
        InferenceState::new_for_model(self)
    }

    /// Creates an [`InferenceState`] without reserving dense CPU KV backing storage.
    /// Call [`InferenceState::attach_dense_kv`] before running dense CPU forward passes.
    pub fn new_state_without_dense_kv(&self) -> InferenceState {
        match &self.backend {
            ModelBackend::Dense(_) => {
                InferenceState::with_kv(&self.config, KvCache::empty(self.config.max_seq_len))
            }
            _ => self.new_state(),
        }
    }

    /// Request zeroed F16 storage for both dense attention caches in one
    /// reservation. Recurrent models manage their own specialized state.
    /// Returns the number of `u16` elements needed in the dense KV arena, or `0` for non-dense models.
    pub fn dense_kv_elements(&self) -> Result<usize, &'static str> {
        if !matches!(self.backend, ModelBackend::Dense(_)) {
            return Ok(0);
        }
        let cfg = &self.config;
        let kv_dim = cfg
            .n_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or("KV width overflow")?;
        cfg.n_layers
            .checked_mul(cfg.max_seq_len)
            .and_then(|n| n.checked_mul(kv_dim))
            .and_then(|n| n.checked_mul(2))
            .ok_or("KV cache size overflow")
    }

    pub fn new_state_with_dense_kv(
        &self,
        reserve: impl FnOnce(usize) -> Result<&'static mut [u16], &'static str>,
    ) -> Result<InferenceState, &'static str> {
        let elements = self.dense_kv_elements()?;
        if elements == 0 {
            return Ok(self.new_state());
        }
        let cfg = &self.config;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let storage = reserve(elements)?;
        if storage.len() != elements {
            return Err("incorrect KV cache reservation");
        }
        let (keys, values) = storage.split_at_mut(elements / 2);
        Ok(InferenceState::with_kv(
            cfg,
            KvCache {
                max_seq_len: cfg.max_seq_len,
                kv_dim,
                k_cache: KvBuffer::Arena(keys),
                v_cache: KvBuffer::Arena(values),
                pos: 0,
            },
        ))
    }

    pub fn supports_batched_spec(&self) -> bool {
        matches!(self.backend, ModelBackend::Inkling2(_))
    }

    /// Bytes read from weight matrices per generated token (for memory bandwidth telemetry).
    pub fn bytes_per_token(&self) -> u64 {
        match &self.backend {
            ModelBackend::Inkling2(ink) => ink.bytes_per_token(),
            ModelBackend::Qwen4Exp(q4) => q4.bytes_per_token(),
            ModelBackend::Dense(d) => {
                let mut bytes = d.output.data.len() as u64;
                for l in &d.layers {
                    bytes += (l.attn_q.data.len()
                        + l.attn_k.data.len()
                        + l.attn_v.data.len()
                        + l.attn_output.data.len()
                        + l.ffn_gate.data.len()
                        + l.ffn_up.data.len()
                        + l.ffn_down.data.len()) as u64;
                }
                bytes
            }
        }
    }

    fn prepare_input(x: &[f32], q_in: &mut QuantInput, types: &[GgmlType], caps: SimdCaps) {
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
        if want_q8_0 {
            q_in.prepare_q8_0(x);
        }
        if want_q8_k {
            q_in.prepare_q8_k_fast(x, caps);
        }
    }

    // Parallel matrix-vector multiply: `out = W * x` across all P-cores.
    fn matvec_parallel(
        &self,
        w: WeightMatrix<'_>,
        x: &[f32],
        q_in: &QuantInput,
        out: &mut [f32],
        runner: &dyn ParallelRunner,
    ) {
        let rows = w.rows;
        let cols = w.cols;
        let workers = runner.worker_count().max(1);
        if workers == 1 || rows < 64 {
            matvec_row_range(w.ty, w.data, cols, 0, rows, x, q_in, out, self.caps);
            return;
        }
        // Align chunk boundaries to multiples of 4 rows so the 4-row unrolled SIMD
        // kernel runs cleanly on every worker.
        let out_addr = out.as_mut_ptr() as usize;
        let caps = self.caps;
        runner.run_parallel(&|wid, total| {
            let chunk_raw = rows.div_ceil(total);
            let chunk = ((chunk_raw + 3) & !3).max(4);
            let start = (wid * chunk).min(rows);
            let end = (start + chunk).min(rows);
            if start < end {
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((out_addr as *mut f32).add(start), end - start)
                };
                matvec_row_range(w.ty, w.data, cols, start, end, x, q_in, dst, caps);
            }
        });
    }

    // Fused parallel dispatch for Q, K, V projections sharing a single barrier.
    #[allow(clippy::too_many_arguments)]
    fn matvec_qkv_parallel(
        &self,
        wq: WeightMatrix<'_>,
        wk: WeightMatrix<'_>,
        wv: WeightMatrix<'_>,
        x: &[f32],
        q_in: &QuantInput,
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
        runner: &dyn ParallelRunner,
    ) {
        let total_rows = wq.rows + wk.rows + wv.rows;
        if total_rows == 0 {
            return;
        }
        let rq = wq.rows;
        let rqk = wq.rows + wk.rows;
        let caps = self.caps;
        if runner.worker_count() <= 1 || total_rows < 64 {
            matvec_row_range(wq.ty, wq.data, wq.cols, 0, wq.rows, x, q_in, q_out, caps);
            matvec_row_range(wk.ty, wk.data, wk.cols, 0, wk.rows, x, q_in, k_out, caps);
            matvec_row_range(wv.ty, wv.data, wv.cols, 0, wv.rows, x, q_in, v_out, caps);
            return;
        }
        let q_addr = q_out.as_mut_ptr() as usize;
        let k_addr = k_out.as_mut_ptr() as usize;
        let v_addr = v_out.as_mut_ptr() as usize;

        runner.run_parallel(&|wid, total| {
            let chunk = (total_rows.div_ceil(total) + 3) & !3;
            let s = (wid * chunk).min(total_rows);
            let e = (s + chunk).min(total_rows);
            if s >= e {
                return;
            }
            // Slice of Q
            if s < rq {
                let qs = s;
                let qe = e.min(rq);
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((q_addr as *mut f32).add(qs), qe - qs)
                };
                matvec_row_range(wq.ty, wq.data, wq.cols, qs, qe, x, q_in, dst, caps);
            }
            // Slice of K
            if e > rq && s < rqk {
                let ks = s.saturating_sub(rq);
                let ke = e.min(rqk) - rq;
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((k_addr as *mut f32).add(ks), ke - ks)
                };
                matvec_row_range(wk.ty, wk.data, wk.cols, ks, ke, x, q_in, dst, caps);
            }
            // Slice of V
            if e > rqk {
                let vs = s.saturating_sub(rqk);
                let ve = e - rqk;
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((v_addr as *mut f32).add(vs), ve - vs)
                };
                matvec_row_range(wv.ty, wv.data, wv.cols, vs, ve, x, q_in, dst, caps);
            }
        });
    }

    // Fused parallel dispatch for FFN gate + up projections sharing a single barrier.
    #[allow(clippy::too_many_arguments)]
    fn matvec_pair_parallel(
        &self,
        wa: WeightMatrix<'_>,
        wb: WeightMatrix<'_>,
        x: &[f32],
        q_in: &QuantInput,
        a_out: &mut [f32],
        b_out: &mut [f32],
        runner: &dyn ParallelRunner,
    ) {
        let ra = wa.rows;
        let total_rows = wa.rows + wb.rows;
        if total_rows == 0 {
            return;
        }
        let caps = self.caps;
        if runner.worker_count() <= 1 || total_rows < 64 {
            matvec_row_range(wa.ty, wa.data, wa.cols, 0, wa.rows, x, q_in, a_out, caps);
            matvec_row_range(wb.ty, wb.data, wb.cols, 0, wb.rows, x, q_in, b_out, caps);
            return;
        }
        let a_addr = a_out.as_mut_ptr() as usize;
        let b_addr = b_out.as_mut_ptr() as usize;

        runner.run_parallel(&|wid, total| {
            let chunk = (total_rows.div_ceil(total) + 3) & !3;
            let s = (wid * chunk).min(total_rows);
            let e = (s + chunk).min(total_rows);
            if s >= e {
                return;
            }
            if s < ra {
                let sa = s;
                let ea = e.min(ra);
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((a_addr as *mut f32).add(sa), ea - sa)
                };
                matvec_row_range(wa.ty, wa.data, wa.cols, sa, ea, x, q_in, dst, caps);
            }
            if e > ra {
                let sb = s.saturating_sub(ra);
                let eb = e - ra;
                let dst = unsafe {
                    core::slice::from_raw_parts_mut((b_addr as *mut f32).add(sb), eb - sb)
                };
                matvec_row_range(wb.ty, wb.data, wb.cols, sb, eb, x, q_in, dst, caps);
            }
        });
    }

    // Batched parallel matrix-matrix multiply across `batch` tokens (`out[t*stride + r]`).
    fn matmul_batch_parallel(
        &self,
        w: WeightMatrix<'_>,
        x_f32s: &[&[f32]],
        x_qs: &[&QuantInput],
        out: &mut [f32],
        out_stride: usize,
        runner: &dyn ParallelRunner,
    ) {
        let rows = w.rows;
        let cols = w.cols;
        let out_addr = out.as_mut_ptr() as usize;
        let caps = self.caps;
        let workers = runner.worker_count().max(1);
        if workers == 1 || rows < 64 {
            unsafe {
                matmul_batch_row_range_ptr(
                    w.ty,
                    w.data,
                    cols,
                    0,
                    rows,
                    x_f32s,
                    x_qs,
                    out_addr as *mut f32,
                    out_stride,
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
                        x_f32s,
                        x_qs,
                        out_addr as *mut f32,
                        out_stride,
                        caps,
                    );
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_qkv_batch_parallel(
        &self,
        wq: WeightMatrix<'_>,
        wk: WeightMatrix<'_>,
        wv: WeightMatrix<'_>,
        x_f32s: &[&[f32]],
        x_qs: &[&QuantInput],
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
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
        let q_addr = q_out.as_mut_ptr() as usize;
        let k_addr = k_out.as_mut_ptr() as usize;
        let v_addr = v_out.as_mut_ptr() as usize;
        let caps = self.caps;
        if runner.worker_count() <= 1 || total_rows < 64 {
            unsafe {
                matmul_batch_row_range_ptr(
                    wq.ty,
                    wq.data,
                    wq.cols,
                    0,
                    rq,
                    x_f32s,
                    x_qs,
                    q_addr as *mut f32,
                    rq,
                    caps,
                );
                matmul_batch_row_range_ptr(
                    wk.ty,
                    wk.data,
                    wk.cols,
                    0,
                    rk,
                    x_f32s,
                    x_qs,
                    k_addr as *mut f32,
                    rk,
                    caps,
                );
                matmul_batch_row_range_ptr(
                    wv.ty,
                    wv.data,
                    wv.cols,
                    0,
                    rv,
                    x_f32s,
                    x_qs,
                    v_addr as *mut f32,
                    rv,
                    caps,
                );
            }
            return;
        }

        runner.run_parallel(&|wid, total| {
            let chunk = (total_rows.div_ceil(total) + 3) & !3;
            let s = (wid * chunk).min(total_rows);
            let e = (s + chunk).min(total_rows);
            if s >= e {
                return;
            }
            if s < rq {
                unsafe {
                    matmul_batch_row_range_ptr(
                        wq.ty,
                        wq.data,
                        wq.cols,
                        s,
                        e.min(rq),
                        x_f32s,
                        x_qs,
                        q_addr as *mut f32,
                        rq,
                        caps,
                    );
                }
            }
            if e > rq && s < rqk {
                let ks = s.saturating_sub(rq);
                let ke = e.min(rqk) - rq;
                unsafe {
                    matmul_batch_row_range_ptr(
                        wk.ty,
                        wk.data,
                        wk.cols,
                        ks,
                        ke,
                        x_f32s,
                        x_qs,
                        k_addr as *mut f32,
                        rk,
                        caps,
                    );
                }
            }
            if e > rqk {
                let vs = s.saturating_sub(rqk);
                let ve = e - rqk;
                unsafe {
                    matmul_batch_row_range_ptr(
                        wv.ty,
                        wv.data,
                        wv.cols,
                        vs,
                        ve,
                        x_f32s,
                        x_qs,
                        v_addr as *mut f32,
                        rv,
                        caps,
                    );
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_pair_batch_parallel(
        &self,
        wa: WeightMatrix<'_>,
        wb: WeightMatrix<'_>,
        x_f32s: &[&[f32]],
        x_qs: &[&QuantInput],
        a_out: &mut [f32],
        b_out: &mut [f32],
        runner: &dyn ParallelRunner,
    ) {
        let ra = wa.rows;
        let rb = wb.rows;
        let total_rows = ra + rb;
        if total_rows == 0 {
            return;
        }
        let a_addr = a_out.as_mut_ptr() as usize;
        let b_addr = b_out.as_mut_ptr() as usize;
        let caps = self.caps;
        if runner.worker_count() <= 1 || total_rows < 64 {
            unsafe {
                matmul_batch_row_range_ptr(
                    wa.ty,
                    wa.data,
                    wa.cols,
                    0,
                    ra,
                    x_f32s,
                    x_qs,
                    a_addr as *mut f32,
                    ra,
                    caps,
                );
                matmul_batch_row_range_ptr(
                    wb.ty,
                    wb.data,
                    wb.cols,
                    0,
                    rb,
                    x_f32s,
                    x_qs,
                    b_addr as *mut f32,
                    rb,
                    caps,
                );
            }
            return;
        }

        runner.run_parallel(&|wid, total| {
            let chunk = (total_rows.div_ceil(total) + 3) & !3;
            let s = (wid * chunk).min(total_rows);
            let e = (s + chunk).min(total_rows);
            if s >= e {
                return;
            }
            if s < ra {
                unsafe {
                    matmul_batch_row_range_ptr(
                        wa.ty,
                        wa.data,
                        wa.cols,
                        s,
                        e.min(ra),
                        x_f32s,
                        x_qs,
                        a_addr as *mut f32,
                        ra,
                        caps,
                    );
                }
            }
            if e > ra {
                let sb = s.saturating_sub(ra);
                let eb = e - ra;
                unsafe {
                    matmul_batch_row_range_ptr(
                        wb.ty,
                        wb.data,
                        wb.cols,
                        sb,
                        eb,
                        x_f32s,
                        x_qs,
                        b_addr as *mut f32,
                        rb,
                        caps,
                    );
                }
            }
        });
    }

    // Runs a chunk of `2..=DENSE_MAX_BATCH` prompt tokens through dense transformer layers,
    // reading each Q8_0/IQ4_NL/MXFP4 weight block ONCE across all tokens in the chunk.
    fn forward_dense_batch_chunk(
        &self,
        dense: &DenseWeights<'_>,
        tokens: &[u32],
        state: &mut InferenceState,
        runner: &dyn ParallelRunner,
        compute_last_logits: bool,
    ) -> Result<(), &'static str> {
        let b_cnt = tokens.len();
        debug_assert!((2..=DENSE_MAX_BATCH).contains(&b_cnt));
        let base_pos = state.kv.pos;
        if base_pos + b_cnt > self.config.max_seq_len {
            return Err("KV cache context window full");
        }
        if self.config.vocab_size == 0 {
            return Err("empty vocabulary");
        }

        let embed = self.config.embed_dim;
        let ffn = self.config.ffn_dim;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let half = head_dim / 2;
        let kv_group = n_heads / n_kv_heads;
        let attn_scale = 1.0 / f32_sqrt(head_dim as f32);
        let eps = self.config.rms_norm_eps;
        let rope_neox = self.config.rope_neox;
        let caps = self.caps;

        let mut scratch = state
            .dense_batch
            .take()
            .unwrap_or_else(|| DenseBatchScratch::new(&self.config));
        let (bs, quant_ins) = scratch.parts();

        // 1. Dequantize token embeddings for all tokens in the batch
        let emb_stride = dense.token_embd.ty.row_bytes(dense.token_embd.cols);
        for (t, &token) in tokens.iter().enumerate() {
            let tok = (token as usize).min(self.config.vocab_size - 1);
            let emb_row = &dense.token_embd.data[tok * emb_stride..(tok + 1) * emb_stride];
            dequantize_row(
                dense.token_embd.ty,
                emb_row,
                &mut bs.x[t * embed..(t + 1) * embed],
            );
        }

        // 2. Transformer layers with weight-reusing batched GEMM
        for (l, layer) in dense.layers.iter().enumerate() {
            if runner.worker_count() == 1 || (l & 3) == 0 {
                runner.poll_progress();
            }
            if runner.is_cancelled() {
                state.dense_batch = Some(scratch);
                return Err(CANCELLED_ERR);
            }

            for t in 0..b_cnt {
                rms_norm_slice(
                    &bs.x[t * embed..(t + 1) * embed],
                    &layer.attn_norm,
                    eps,
                    &mut bs.xb[t * embed..(t + 1) * embed],
                    caps,
                );
                Self::prepare_input(
                    &bs.xb[t * embed..(t + 1) * embed],
                    &mut quant_ins[t],
                    &[layer.attn_q.ty, layer.attn_k.ty, layer.attn_v.ty],
                    caps,
                );
            }
            {
                let mut x_refs: [&[f32]; DENSE_MAX_BATCH] = [&[]; DENSE_MAX_BATCH];
                let mut q_refs: [&QuantInput; DENSE_MAX_BATCH] = [&quant_ins[0]; DENSE_MAX_BATCH];
                for t in 0..b_cnt {
                    x_refs[t] = &bs.xb[t * embed..(t + 1) * embed];
                    q_refs[t] = &quant_ins[t];
                }
                self.matmul_qkv_batch_parallel(
                    layer.attn_q,
                    layer.attn_k,
                    layer.attn_v,
                    &x_refs[..b_cnt],
                    &q_refs[..b_cnt],
                    &mut bs.q[..b_cnt * q_dim],
                    &mut bs.k[..b_cnt * kv_dim],
                    &mut bs.v[..b_cnt * kv_dim],
                    runner,
                );
            }

            // Per-token bias, QK-norm, RoPE, and KV-cache store (zero barriers).
            for t in 0..b_cnt {
                let pos = base_pos + t;
                let rope_c = &dense.rope_cos[pos * half..(pos + 1) * half];
                let rope_s = &dense.rope_sin[pos * half..(pos + 1) * half];
                let q_t = &mut bs.q[t * q_dim..(t + 1) * q_dim];
                let k_t = &mut bs.k[t * kv_dim..(t + 1) * kv_dim];
                let v_t = &mut bs.v[t * kv_dim..(t + 1) * kv_dim];

                if let Some(bq) = &layer.attn_q_bias {
                    add_in_place(q_t, bq, caps);
                }
                if let Some(bk) = &layer.attn_k_bias {
                    add_in_place(k_t, bk, caps);
                }
                if let Some(bv) = &layer.attn_v_bias {
                    add_in_place(v_t, bv, caps);
                }
                if let Some(q_norm) = &layer.attn_q_norm {
                    for h in 0..n_heads {
                        rms_norm_in_place(
                            &mut q_t[h * head_dim..(h + 1) * head_dim],
                            q_norm,
                            eps,
                            caps,
                        );
                    }
                }
                if let Some(k_norm) = &layer.attn_k_norm {
                    for h in 0..n_kv_heads {
                        rms_norm_in_place(
                            &mut k_t[h * head_dim..(h + 1) * head_dim],
                            k_norm,
                            eps,
                            caps,
                        );
                    }
                }
                for h in 0..n_heads {
                    apply_rope_in_place(
                        &mut q_t[h * head_dim..(h + 1) * head_dim],
                        rope_c,
                        rope_s,
                        rope_neox,
                        caps,
                    );
                }
                for h in 0..n_kv_heads {
                    apply_rope_in_place(
                        &mut k_t[h * head_dim..(h + 1) * head_dim],
                        rope_c,
                        rope_s,
                        rope_neox,
                        caps,
                    );
                }

                let kv_off = state.kv.offset(l, pos);
                f32_to_f16_slice(k_t, &mut state.kv.k_cache[kv_off..kv_off + kv_dim], caps);
                f32_to_f16_slice(v_t, &mut state.kv.v_cache[kv_off..kv_off + kv_dim], caps);
            }

            // Single-barrier causal Flash-GQA across all `b_cnt` tokens and KV-head groups.
            let layer_kv_base = l * state.kv.max_seq_len * kv_dim;
            let total_seq = base_pos + b_cnt;
            let k_layer = &state.kv.k_cache[layer_kv_base..layer_kv_base + total_seq * kv_dim];
            let v_layer = &state.kv.v_cache[layer_kv_base..layer_kv_base + total_seq * kv_dim];
            let q_all = &bs.q[..b_cnt * q_dim];
            let attn_out_addr = bs.attn_out.as_mut_ptr() as usize;
            let workers = runner.worker_count().max(1);
            let group_max = ((b_cnt * n_heads) / workers).clamp(1, 4).min(kv_group);
            let sub_per_kv = kv_group.div_ceil(group_max);
            let groups_per_tok = n_kv_heads * sub_per_kv;
            let total_jobs = b_cnt * groups_per_tok;

            let attn_batch_work = |wid: usize, total: usize| {
                let mut job = wid;
                while job < total_jobs {
                    let t = job / groups_per_tok;
                    let g_idx = job % groups_per_tok;
                    let kv_h = g_idx / sub_per_kv;
                    let sub = g_idx % sub_per_kv;
                    let h_start = kv_h * kv_group + sub * group_max;
                    let h_end = (h_start + group_max).min((kv_h + 1) * kv_group);
                    let seq_len = base_pos + t + 1;
                    let q_tok = &q_all[t * q_dim..(t + 1) * q_dim];
                    let out_tok_ptr = unsafe { (attn_out_addr as *mut f32).add(t * q_dim) };
                    eval_gqa_sub_group(
                        q_tok,
                        k_layer,
                        v_layer,
                        seq_len,
                        kv_dim,
                        kv_h,
                        h_start,
                        h_end,
                        head_dim,
                        attn_scale,
                        out_tok_ptr,
                        caps,
                    );
                    job += total;
                }
            };
            if (total_seq >= 8 || b_cnt > 1) && workers > 1 {
                runner.run_parallel(&attn_batch_work);
            } else {
                attn_batch_work(0, 1);
            }

            // Batched attention output projection + residual add
            for t in 0..b_cnt {
                Self::prepare_input(
                    &bs.attn_out[t * q_dim..(t + 1) * q_dim],
                    &mut quant_ins[t],
                    &[layer.attn_output.ty],
                    caps,
                );
            }
            {
                let mut x_refs: [&[f32]; DENSE_MAX_BATCH] = [&[]; DENSE_MAX_BATCH];
                let mut q_refs: [&QuantInput; DENSE_MAX_BATCH] = [&quant_ins[0]; DENSE_MAX_BATCH];
                for t in 0..b_cnt {
                    x_refs[t] = &bs.attn_out[t * q_dim..(t + 1) * q_dim];
                    q_refs[t] = &quant_ins[t];
                }
                self.matmul_batch_parallel(
                    layer.attn_output,
                    &x_refs[..b_cnt],
                    &q_refs[..b_cnt],
                    &mut bs.proj_out[..b_cnt * embed],
                    embed,
                    runner,
                );
            }
            for t in 0..b_cnt {
                add_in_place(
                    &mut bs.x[t * embed..(t + 1) * embed],
                    &bs.proj_out[t * embed..(t + 1) * embed],
                    caps,
                );
            }

            // Pre-FFN RMSNorm + fused batched gate/up projection
            for t in 0..b_cnt {
                rms_norm_slice(
                    &bs.x[t * embed..(t + 1) * embed],
                    &layer.ffn_norm,
                    eps,
                    &mut bs.xb[t * embed..(t + 1) * embed],
                    caps,
                );
                Self::prepare_input(
                    &bs.xb[t * embed..(t + 1) * embed],
                    &mut quant_ins[t],
                    &[layer.ffn_gate.ty, layer.ffn_up.ty],
                    caps,
                );
            }
            {
                let mut x_refs: [&[f32]; DENSE_MAX_BATCH] = [&[]; DENSE_MAX_BATCH];
                let mut q_refs: [&QuantInput; DENSE_MAX_BATCH] = [&quant_ins[0]; DENSE_MAX_BATCH];
                for t in 0..b_cnt {
                    x_refs[t] = &bs.xb[t * embed..(t + 1) * embed];
                    q_refs[t] = &quant_ins[t];
                }
                self.matmul_pair_batch_parallel(
                    layer.ffn_gate,
                    layer.ffn_up,
                    &x_refs[..b_cnt],
                    &q_refs[..b_cnt],
                    &mut bs.gate[..b_cnt * ffn],
                    &mut bs.up[..b_cnt * ffn],
                    runner,
                );
            }

            // SwiGLU + batched FFN down projection + residual add
            for t in 0..b_cnt {
                let g = &mut bs.gate[t * ffn..(t + 1) * ffn];
                let u = &bs.up[t * ffn..(t + 1) * ffn];
                silu_mul_in_place(g, u, caps);
                Self::prepare_input(g, &mut quant_ins[t], &[layer.ffn_down.ty], caps);
            }
            {
                let mut x_refs: [&[f32]; DENSE_MAX_BATCH] = [&[]; DENSE_MAX_BATCH];
                let mut q_refs: [&QuantInput; DENSE_MAX_BATCH] = [&quant_ins[0]; DENSE_MAX_BATCH];
                for t in 0..b_cnt {
                    x_refs[t] = &bs.gate[t * ffn..(t + 1) * ffn];
                    q_refs[t] = &quant_ins[t];
                }
                self.matmul_batch_parallel(
                    layer.ffn_down,
                    &x_refs[..b_cnt],
                    &q_refs[..b_cnt],
                    &mut bs.proj_out[..b_cnt * embed],
                    embed,
                    runner,
                );
            }
            for t in 0..b_cnt {
                add_in_place(
                    &mut bs.x[t * embed..(t + 1) * embed],
                    &bs.proj_out[t * embed..(t + 1) * embed],
                    caps,
                );
            }
        }

        state.kv.pos += b_cnt;

        if compute_last_logits {
            let last_x = &bs.x[(b_cnt - 1) * embed..b_cnt * embed];
            let (d_embed, d_q, d_kv, d_ffn) = state.dense_dims;
            let ds = split_dense_arena(&mut state.dense_arena, d_embed, d_q, d_kv, d_ffn);
            rms_norm_slice(last_x, &dense.output_norm, eps, ds.xb, caps);
            Self::prepare_input(ds.xb, &mut state.quant_in, &[dense.output.ty], caps);
            self.matvec_parallel(
                dense.output,
                ds.xb,
                &state.quant_in,
                &mut state.logits,
                runner,
            );
        }

        state.dense_batch = Some(scratch);
        Ok(())
    }

    /// Runs a batch of sequential tokens (`1..=INKLING2_MAX_BATCH`).
    /// On Inkling-2-Loop and Q8_0/IQ4_NL/MXFP4 dense models this uses weight-reusing batched GEMM;
    /// on other dense quantizations it evaluates tokens sequentially.
    pub fn forward_batch(
        &self,
        tokens: &[u32],
        state: &mut InferenceState,
        runner: &dyn ParallelRunner,
        logits_mode: LogitsMode,
        save_conv_snaps: bool,
    ) -> Result<(), &'static str> {
        if tokens.is_empty() {
            return Ok(());
        }
        match &self.backend {
            ModelBackend::Inkling2(ink) => {
                let ink_state = state.inkling2.as_mut().ok_or("missing inkling2 state")?;
                ink.forward_batch(tokens, ink_state, runner, logits_mode, save_conv_snaps)?;
                state.kv.pos = ink_state.pos;
                if logits_mode != LogitsMode::None {
                    let vocab = ink.config.vocab_size_unpadded;
                    let last = tokens.len() - 1;
                    state.logits[..vocab].copy_from_slice(ink_state.logits_for(last, vocab));
                }
                Ok(())
            }
            ModelBackend::Qwen4Exp(q4) => {
                let q4_state = state.qwen4exp.as_mut().ok_or("missing qwen4exp state")?;
                for (i, &tok) in tokens.iter().enumerate() {
                    let want = match logits_mode {
                        LogitsMode::None => false,
                        LogitsMode::Last => i + 1 == tokens.len(),
                        LogitsMode::All => true,
                    };
                    q4.forward_token(tok, q4_state, runner, want, &mut state.logits)?;
                }
                state.kv.pos = q4_state.pos;
                Ok(())
            }
            ModelBackend::Dense(dense) => {
                let has_kquant_batch = dense
                    .layers
                    .first()
                    .is_some_and(|l| matches!(l.ffn_gate.ty, GgmlType::Q4K | GgmlType::Q6K));
                let has_avx2_q8_batch = cfg!(feature = "avx2")
                    && self.caps.avx2
                    && self.caps.fma
                    && self.caps.f16c
                    && dense.layers.first().is_some_and(|l| {
                        matches!(
                            l.ffn_gate.ty,
                            GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Mxfp4
                        )
                    });
                let fast_batch = tokens.len() >= 2
                    && logits_mode != LogitsMode::All
                    && (has_kquant_batch || has_avx2_q8_batch);
                if fast_batch {
                    let total_chunks = tokens.len().div_ceil(DENSE_MAX_BATCH);
                    for (ci, chunk) in tokens.chunks(DENSE_MAX_BATCH).enumerate() {
                        let want_last = logits_mode == LogitsMode::Last && (ci + 1 == total_chunks);
                        if chunk.len() == 1 {
                            self.forward_token(chunk[0], state, runner, want_last)?;
                        } else {
                            self.forward_dense_batch_chunk(dense, chunk, state, runner, want_last)?;
                        }
                    }
                    return Ok(());
                }
                for (i, &tok) in tokens.iter().enumerate() {
                    let want = match logits_mode {
                        LogitsMode::None => false,
                        LogitsMode::Last => i + 1 == tokens.len(),
                        LogitsMode::All => true,
                    };
                    self.forward_token(tok, state, runner, want)?;
                }
                Ok(())
            }
        }
    }

    /// Runs one token through all transformer layers and optionally computes LM head logits.
    /// Pass `compute_logits = false` for intermediate prefill tokens to skip the large
    /// vocab projection!
    pub fn forward_token(
        &self,
        token: u32,
        state: &mut InferenceState,
        runner: &dyn ParallelRunner,
        compute_logits: bool,
    ) -> Result<(), &'static str> {
        let dense = match &self.backend {
            ModelBackend::Inkling2(_) => {
                let mode = if compute_logits {
                    LogitsMode::Last
                } else {
                    LogitsMode::None
                };
                return self.forward_batch(&[token], state, runner, mode, false);
            }
            ModelBackend::Qwen4Exp(q4) => {
                let q4_state = state.qwen4exp.as_mut().ok_or("missing qwen4exp state")?;
                q4.forward_token(token, q4_state, runner, compute_logits, &mut state.logits)?;
                state.kv.pos = q4_state.pos;
                return Ok(());
            }
            ModelBackend::Dense(d) => d,
        };
        let pos = state.kv.pos;
        if pos >= self.config.max_seq_len {
            return Err("KV cache context window full");
        }
        if self.config.vocab_size == 0 {
            return Err("empty vocabulary");
        }
        let tok = (token as usize).min(self.config.vocab_size - 1);
        let ds = split_dense_arena(
            &mut state.dense_arena,
            state.dense_dims.0,
            state.dense_dims.1,
            state.dense_dims.2,
            state.dense_dims.3,
        );

        // 1. Lookup and dequantize token embedding into ds.x.
        let emb_stride = dense.token_embd.ty.row_bytes(dense.token_embd.cols);
        let emb_row = &dense.token_embd.data[tok * emb_stride..(tok + 1) * emb_stride];
        dequantize_row(dense.token_embd.ty, emb_row, ds.x);

        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let head_dim = self.config.head_dim;
        let half = head_dim / 2;
        let attn_scale = 1.0 / f32_sqrt(head_dim as f32);
        let eps = self.config.rms_norm_eps;
        let rope_c = &dense.rope_cos[pos * half..(pos + 1) * half];
        let rope_s = &dense.rope_sin[pos * half..(pos + 1) * half];
        let rope_neox = self.config.rope_neox;
        let caps = self.caps;

        // 2. Transformer layers
        for (l, layer) in dense.layers.iter().enumerate() {
            if runner.worker_count() == 1 || (l & 3) == 0 {
                runner.poll_progress();
            }
            if runner.is_cancelled() {
                return Err(CANCELLED_ERR);
            }
            // Pre-attention RMSNorm
            rms_norm_slice(ds.x, &layer.attn_norm, eps, ds.xb, caps);

            // Quantize normalized hidden state once for fused Q/K/V matvec
            Self::prepare_input(
                ds.xb,
                &mut state.quant_in,
                &[layer.attn_q.ty, layer.attn_k.ty, layer.attn_v.ty],
                caps,
            );
            self.matvec_qkv_parallel(
                layer.attn_q,
                layer.attn_k,
                layer.attn_v,
                ds.xb,
                &state.quant_in,
                ds.q,
                ds.k,
                ds.v,
                runner,
            );

            // Optional QKV biases (Qwen2/2.5)
            if let Some(bq) = &layer.attn_q_bias {
                add_in_place(ds.q, bq, caps);
            }
            if let Some(bk) = &layer.attn_k_bias {
                add_in_place(ds.k, bk, caps);
            }
            if let Some(bv) = &layer.attn_v_bias {
                add_in_place(ds.v, bv, caps);
            }

            // Per-head QK-Norm (Qwen3!)
            if let Some(q_norm) = &layer.attn_q_norm {
                for h in 0..n_heads {
                    let s = h * head_dim;
                    rms_norm_in_place(&mut ds.q[s..s + head_dim], q_norm, eps, caps);
                }
            }
            if let Some(k_norm) = &layer.attn_k_norm {
                for h in 0..n_kv_heads {
                    let s = h * head_dim;
                    rms_norm_in_place(&mut ds.k[s..s + head_dim], k_norm, eps, caps);
                }
            }

            // Rotary Position Embeddings (RoPE) on Q and K
            for h in 0..n_heads {
                apply_rope_in_place(
                    &mut ds.q[h * head_dim..(h + 1) * head_dim],
                    rope_c,
                    rope_s,
                    rope_neox,
                    caps,
                );
            }
            for h in 0..n_kv_heads {
                apply_rope_in_place(
                    &mut ds.k[h * head_dim..(h + 1) * head_dim],
                    rope_c,
                    rope_s,
                    rope_neox,
                    caps,
                );
            }

            // Store K and V into F16 KV cache at (l, pos)
            let kv_off = state.kv.offset(l, pos);
            let kv_dim = state.kv.kv_dim;
            f32_to_f16_slice(ds.k, &mut state.kv.k_cache[kv_off..kv_off + kv_dim], caps);
            f32_to_f16_slice(ds.v, &mut state.kv.v_cache[kv_off..kv_off + kv_dim], caps);

            // Grouped-Query Attention (KV-head-grouped Flash-GQA across all P-cores)
            let seq_len = pos + 1;
            let layer_kv_base = l * state.kv.max_seq_len * kv_dim;
            let k_layer = &state.kv.k_cache[layer_kv_base..layer_kv_base + seq_len * kv_dim];
            let v_layer = &state.kv.v_cache[layer_kv_base..layer_kv_base + seq_len * kv_dim];
            gqa_attention_f16_grouped(
                ds.q,
                k_layer,
                v_layer,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                attn_scale,
                ds.attn_out,
                caps,
                runner,
            );

            // Attention output projection + residual add
            Self::prepare_input(
                ds.attn_out,
                &mut state.quant_in,
                &[layer.attn_output.ty],
                caps,
            );
            self.matvec_parallel(
                layer.attn_output,
                ds.attn_out,
                &state.quant_in,
                ds.proj_out,
                runner,
            );
            add_in_place(ds.x, ds.proj_out, caps);

            // Pre-FFN RMSNorm
            rms_norm_slice(ds.x, &layer.ffn_norm, eps, ds.xb, caps);

            // Fused FFN gate + up projections
            Self::prepare_input(
                ds.xb,
                &mut state.quant_in,
                &[layer.ffn_gate.ty, layer.ffn_up.ty],
                caps,
            );
            self.matvec_pair_parallel(
                layer.ffn_gate,
                layer.ffn_up,
                ds.xb,
                &state.quant_in,
                ds.gate,
                ds.up,
                runner,
            );

            // SwiGLU activation: gate[i] = silu(gate[i]) * up[i]
            silu_mul_in_place(&mut ds.gate[..self.config.ffn_dim], ds.up, caps);

            // FFN down projection + residual add
            Self::prepare_input(ds.gate, &mut state.quant_in, &[layer.ffn_down.ty], caps);
            self.matvec_parallel(
                layer.ffn_down,
                ds.gate,
                &state.quant_in,
                ds.proj_out,
                runner,
            );
            add_in_place(ds.x, ds.proj_out, caps);
        }

        state.kv.pos += 1;

        // 3. Final RMSNorm + LM Head logits (only when predicting next token)
        if compute_logits {
            rms_norm_slice(ds.x, &dense.output_norm, eps, ds.xb, caps);
            Self::prepare_input(ds.xb, &mut state.quant_in, &[dense.output.ty], caps);
            self.matvec_parallel(
                dense.output,
                ds.xb,
                &state.quant_in,
                &mut state.logits,
                runner,
            );
        }

        Ok(())
    }
}

// Evaluates online Flash-GQA over a sub-group of 1..=4 query heads sharing one KV head.
#[allow(clippy::too_many_arguments)]
fn eval_gqa_sub_group(
    q_tok: &[f32],
    k_layer: &[u16],
    v_layer: &[u16],
    seq_len: usize,
    kv_dim: usize,
    kv_h: usize,
    h_start: usize,
    h_end: usize,
    head_dim: usize,
    attn_scale: f32,
    out_tok_ptr: *mut f32,
    caps: SimdCaps,
) {
    const TILE: usize = 64;
    let g_cnt = (h_end - h_start).min(4);
    if g_cnt == 0 {
        return;
    }
    let kv_h_off = kv_h * head_dim;

    let mut q_arr: [&[f32]; 4] = [&[]; 4];
    for (g, slot) in q_arr.iter_mut().enumerate().take(g_cnt) {
        let h = h_start + g;
        *slot = &q_tok[h * head_dim..(h + 1) * head_dim];
    }
    let q_group = &q_arr[..g_cnt];

    let out_span = unsafe {
        core::slice::from_raw_parts_mut(out_tok_ptr.add(h_start * head_dim), g_cnt * head_dim)
    };
    out_span.fill(0.0);
    if seq_len == 0 {
        return;
    }

    let mut out_storage: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
    let mut rest = out_span;
    for slot in out_storage.iter_mut().take(g_cnt) {
        let (head, tail) = rest.split_at_mut(head_dim);
        *slot = head;
        rest = tail;
    }
    let out_group = &mut out_storage[..g_cnt];

    let mut m = [f32::NEG_INFINITY; 4];
    let mut l = [0.0f32; 4];
    let mut scores_tile = [[0.0f32; TILE]; 4];
    let mut t0 = 0usize;

    while t0 < seq_len {
        let step = (seq_len - t0).min(TILE);
        let mut tile_max = [f32::NEG_INFINITY; 4];
        #[expect(clippy::needless_range_loop)]
        for i in 0..step {
            let kv_off = (t0 + i) * kv_dim + kv_h_off;
            let kh = &k_layer[kv_off..kv_off + head_dim];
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
            if m_new == f32::NEG_INFINITY && !scores_tile[g][..step].iter().any(|v| v.is_nan()) {
                scores_tile[g][..step].fill(0.0);
                continue;
            }
            if m_new > m[g] && l[g] > 0.0 {
                let alpha = f32_exp(m[g] - m_new);
                l[g] *= alpha;
                scale_in_place(out_group[g], alpha, caps);
            }
            let tile_sum = exp_sub_sum_in_place(&mut scores_tile[g][..step], m_new, caps);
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
                let kv_off = (t0 + i) * kv_dim + kv_h_off;
                let vh = &v_layer[kv_off..kv_off + head_dim];
                axpy_f16_vec_group4(out_group, vh, &w, caps);
            }
        }

        t0 += step;
    }

    for (out_h, &lg) in out_group.iter_mut().zip(l.iter()) {
        let inv_l = if lg > 0.0 { 1.0 / lg } else { 0.0 };
        scale_in_place(out_h, inv_l, caps);
    }
}

/// Evaluates Grouped-Query Attention for one query token against an F16 KV cache using
/// KV-head-grouped 64-position Flash-GQA tiling with zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_f16_grouped(
    q: &[f32],
    k_layer: &[u16],
    v_layer: &[u16],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    attn_scale: f32,
    out: &mut [f32],
    caps: SimdCaps,
    runner: &dyn ParallelRunner,
) {
    if n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
        return;
    }
    let kv_group = (n_heads / n_kv_heads).max(1);
    let kv_dim = n_kv_heads * head_dim;
    let workers = runner.worker_count().max(1);
    let group_max = (n_heads / workers).clamp(1, 4).min(kv_group);
    let sub_per_kv = kv_group.div_ceil(group_max);
    let total_groups = n_kv_heads * sub_per_kv;
    let out_addr = out.as_mut_ptr() as usize;

    let work = |wid: usize, total: usize| {
        let mut g_idx = wid;
        while g_idx < total_groups {
            let kv_h = g_idx / sub_per_kv;
            let sub = g_idx % sub_per_kv;
            let h_start = kv_h * kv_group + sub * group_max;
            let h_end = (h_start + group_max).min((kv_h + 1) * kv_group);
            eval_gqa_sub_group(
                q,
                k_layer,
                v_layer,
                seq_len,
                kv_dim,
                kv_h,
                h_start,
                h_end,
                head_dim,
                attn_scale,
                out_addr as *mut f32,
                caps,
            );
            g_idx += total;
        }
    };

    if seq_len >= 16 && workers > 1 {
        runner.run_parallel(&work);
    } else {
        work(0, 1);
    }
}

pub struct Sampler {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    rng_state: u64,
}

impl Sampler {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 1.0,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn chat(seed: u64) -> Self {
        Self {
            temperature: 0.5,
            top_k: 40,
            top_p: 0.92,
            // Repeat penalty disabled for chat/tool-calling: Inkling-2 and Qwen3 use
            // structured JSON/code syntax where penalizing repeated quotes or keys corrupts tool args.
            repeat_penalty: 1.0,
            rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Deterministic greedy argmax without altering sampler state (used inside ToolJson/Header).
    pub fn sample_greedy(&self, logits: &[f32]) -> u32 {
        argmax_logits(logits)
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.repeat_penalty > 1.0 {
            let start = recent_tokens.len().saturating_sub(64);
            let window = &recent_tokens[start..];
            // Apply repeat penalty at most ONCE per unique token ID (never compound-divide!).
            let mut seen = [u32::MAX; 64];
            let mut n_seen = 0usize;
            let mut bloom = 0u64;
            let pen = self.repeat_penalty;
            for &tok in window {
                let bit = 1u64 << (tok & 63);
                if (bloom & bit) != 0 && seen[..n_seen].contains(&tok) {
                    continue;
                }
                bloom |= bit;
                if n_seen < seen.len() {
                    seen[n_seen] = tok;
                    n_seen += 1;
                }
                let idx = tok as usize;
                if idx < logits.len() {
                    if logits[idx] > 0.0 {
                        logits[idx] /= pen;
                    } else {
                        logits[idx] *= pen;
                    }
                }
            }
        }

        self.sample_after_penalty(logits)
    }

    /// Samples a token from an immutable `logits` slice without cloning or mutating `logits`,
    /// preserving identical repeat-penalty, greedy, top-k, and top-p results with zero allocations.
    pub fn sample_readonly(&mut self, logits: &[f32], recent_tokens: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.repeat_penalty <= 1.0 || recent_tokens.is_empty() {
            return self.sample_after_penalty(logits);
        }

        let start = recent_tokens.len().saturating_sub(64);
        let window = &recent_tokens[start..];
        let mut pen_ids = [u32::MAX; 64];
        let mut pen_vals = [0.0f32; 64];
        let mut n_pen = 0usize;
        let mut bloom = 0u64;
        let pen = self.repeat_penalty;
        for &tok in window {
            let idx = tok as usize;
            if idx >= logits.len() {
                continue;
            }
            let bit = 1u64 << (tok & 63);
            if (bloom & bit) != 0 && pen_ids[..n_pen].contains(&tok) {
                continue;
            }
            bloom |= bit;
            let raw = logits[idx];
            pen_ids[n_pen] = tok;
            pen_vals[n_pen] = if raw > 0.0 { raw / pen } else { raw * pen };
            n_pen += 1;
        }
        if n_pen == 0 {
            return self.sample_after_penalty(logits);
        }
        let lookup_pen = |i: usize| -> Option<f32> {
            let tok = i as u32;
            let bit = 1u64 << (tok & 63);
            if (bloom & bit) != 0 {
                for j in 0..n_pen {
                    if pen_ids[j] == tok {
                        return Some(pen_vals[j]);
                    }
                }
            }
            None
        };

        if !self.temperature.is_finite() || self.temperature <= 0.01 || self.top_k <= 1 {
            // Fast path: finite `repeat_penalty > 1.0` never increases any finite logit, so if
            // the raw argmax is not penalized, no penalized token can beat it.
            if pen.is_finite() {
                let arg = argmax_logits(logits);
                if lookup_pen(arg as usize).is_none() {
                    return arg;
                }
            }
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            let (chunks, rem) = logits.as_chunks::<8>();
            let mut base = 0usize;
            for c in chunks {
                let m01 = c[0].max(c[1]);
                let m23 = c[2].max(c[3]);
                let m45 = c[4].max(c[5]);
                let m67 = c[6].max(c[7]);
                let cmax = m01.max(m23).max(m45.max(m67));
                if cmax > best_val {
                    for (lane, &raw) in c.iter().enumerate() {
                        if raw > best_val {
                            let v = lookup_pen(base + lane).unwrap_or(raw);
                            if v > best_val {
                                best_val = v;
                                best_idx = base + lane;
                            }
                        }
                    }
                }
                base += 8;
            }
            for (lane, &raw) in rem.iter().enumerate() {
                if raw > best_val {
                    let v = lookup_pen(base + lane).unwrap_or(raw);
                    if v > best_val {
                        best_val = v;
                        best_idx = base + lane;
                    }
                }
            }
            return best_idx as u32;
        }

        let k = self.top_k.min(64).min(logits.len());
        let mut top: [(usize, f32); 64] = [(0, f32::NEG_INFINITY); 64];
        let heap = &mut top[..k];
        for (i, &raw) in logits.iter().take(k).enumerate() {
            let v = lookup_pen(i).unwrap_or(raw);
            if v > f32::NEG_INFINITY {
                heap[i] = (i, v);
            }
        }
        for start_i in (0..(k / 2)).rev() {
            sift_down_min_heap(heap, start_i);
        }
        let mut thresh = heap[0].1;
        let (chunks, rem) = logits[k..].as_chunks::<8>();
        let mut base = k;
        for c in chunks {
            let m01 = c[0].max(c[1]);
            let m23 = c[2].max(c[3]);
            let m45 = c[4].max(c[5]);
            let m67 = c[6].max(c[7]);
            let cmax = m01.max(m23).max(m45.max(m67));
            if cmax > thresh {
                for (lane, &raw) in c.iter().enumerate() {
                    if raw > thresh {
                        let v = lookup_pen(base + lane).unwrap_or(raw);
                        if v > thresh {
                            heap[0] = (base + lane, v);
                            sift_down_min_heap(heap, 0);
                            thresh = heap[0].1;
                        }
                    }
                }
            }
            base += 8;
        }
        for (lane, &raw) in rem.iter().enumerate() {
            if raw > thresh {
                let v = lookup_pen(base + lane).unwrap_or(raw);
                if v > thresh {
                    heap[0] = (base + lane, v);
                    sift_down_min_heap(heap, 0);
                    thresh = heap[0].1;
                }
            }
        }
        self.finish_top_p_sample(&mut top[..k])
    }

    fn sample_after_penalty(&mut self, logits: &[f32]) -> u32 {
        if !self.temperature.is_finite() || self.temperature <= 0.01 || self.top_k <= 1 {
            return argmax_logits(logits);
        }

        // Top-K selection using an 8-wide SIMD-friendly chunk-max prefilter + bounded O(log K) min-heap.
        let k = self.top_k.min(64).min(logits.len());
        let mut top: [(usize, f32); 64] = [(0, f32::NEG_INFINITY); 64];
        let heap = &mut top[..k];
        for (i, &v) in logits.iter().take(k).enumerate() {
            if v > f32::NEG_INFINITY {
                heap[i] = (i, v);
            }
        }
        for start in (0..(k / 2)).rev() {
            sift_down_min_heap(heap, start);
        }
        let mut thresh = heap[0].1;
        let (chunks, rem) = logits[k..].as_chunks::<8>();
        let mut base = k;
        for c in chunks {
            let m01 = c[0].max(c[1]);
            let m23 = c[2].max(c[3]);
            let m45 = c[4].max(c[5]);
            let m67 = c[6].max(c[7]);
            let cmax = m01.max(m23).max(m45.max(m67));
            if cmax > thresh {
                for (lane, &v) in c.iter().enumerate() {
                    if v > thresh {
                        heap[0] = (base + lane, v);
                        sift_down_min_heap(heap, 0);
                        thresh = heap[0].1;
                    }
                }
            }
            base += 8;
        }
        for (lane, &v) in rem.iter().enumerate() {
            if v > thresh {
                heap[0] = (base + lane, v);
                sift_down_min_heap(heap, 0);
                thresh = heap[0].1;
            }
        }
        self.finish_top_p_sample(&mut top[..k])
    }

    fn finish_top_p_sample(&mut self, cand: &mut [(usize, f32)]) -> u32 {
        let k = cand.len();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_v = cand[0].1;
        if !max_v.is_finite() {
            return cand[0].0 as u32;
        }
        let inv_t = 1.0 / self.temperature;
        let mut probs = [0.0f32; 64];
        let mut sum = 0.0f32;
        for i in 0..k {
            let p = f32_exp((cand[i].1 - max_v) * inv_t);
            probs[i] = p;
            sum += p;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return cand[0].0 as u32;
        }

        // Top-P truncation (cum tracks exact left-to-right sum of probs[0..cut]).
        let mut cum = 0.0f32;
        let mut cut = k;
        for (i, p) in probs.iter_mut().take(k).enumerate() {
            *p /= sum;
            cum += *p;
            if cum >= self.top_p {
                cut = i + 1;
                break;
            }
        }
        let r = self.next_f32() * cum;
        let mut acc = 0.0f32;
        for i in 0..cut {
            acc += probs[i];
            if r <= acc {
                return cand[i].0 as u32;
            }
        }
        cand[0].0 as u32
    }
}

#[inline]
fn argmax_logits(logits: &[f32]) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    let (chunks, rem) = logits.as_chunks::<16>();
    let mut base = 0usize;
    for c in chunks {
        let m0 = c[0].max(c[1]).max(c[2].max(c[3]));
        let m1 = c[4].max(c[5]).max(c[6].max(c[7]));
        let m2 = c[8].max(c[9]).max(c[10].max(c[11]));
        let m3 = c[12].max(c[13]).max(c[14].max(c[15]));
        let cmax = m0.max(m1).max(m2.max(m3));
        if cmax > best_val {
            for (lane, &v) in c.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = base + lane;
                }
            }
        }
        base += 16;
    }
    for (lane, &v) in rem.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = base + lane;
        }
    }
    best_idx as u32
}

#[inline]
fn sift_down_min_heap(heap: &mut [(usize, f32)], mut idx: usize) {
    let len = heap.len();
    loop {
        let left = idx * 2 + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let smallest = if right < len && heap[right].1 < heap[left].1 {
            right
        } else {
            left
        };
        if heap[idx].1 <= heap[smallest].1 {
            break;
        }
        heap.swap(idx, smallest);
        idx = smallest;
    }
}

// Computes `out[t * out_stride + r] = dot(wf[r], x_buf[t * x_stride..])` for
// `r in row_start..row_end` and `t in 0..b` using 2-row x 4-token / 4-row x 2-token blocking.
//
// Safety:
// - `wf.len()` must be at least `row_end * cols`.
// - `x_buf.len()` must be at least `(b - 1) * x_stride + cols` when `b > 0`.
// - `out_ptr.add(t * out_stride + r)` must be valid, writable, and uniquely owned by this call.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn matmul_f32_batch_ptr(
    wf: &[f32],
    cols: usize,
    row_start: usize,
    row_end: usize,
    x_buf: &[f32],
    x_stride: usize,
    b: usize,
    out_ptr: *mut f32,
    out_stride: usize,
) {
    if b == 0 || row_start >= row_end || cols == 0 {
        return;
    }
    let mut t_base = 0usize;
    while t_base + 4 <= b {
        let x0 = &x_buf[t_base * x_stride..t_base * x_stride + cols];
        let x1 = &x_buf[(t_base + 1) * x_stride..(t_base + 1) * x_stride + cols];
        let x2 = &x_buf[(t_base + 2) * x_stride..(t_base + 2) * x_stride + cols];
        let x3 = &x_buf[(t_base + 3) * x_stride..(t_base + 3) * x_stride + cols];
        let (x0c, x0r) = x0.as_chunks::<4>();
        let (x1c, x1r) = x1.as_chunks::<4>();
        let (x2c, x2r) = x2.as_chunks::<4>();
        let (x3c, x3r) = x3.as_chunks::<4>();

        let mut r = row_start;
        while r + 2 <= row_end {
            let w0 = &wf[r * cols..(r + 1) * cols];
            let w1 = &wf[(r + 1) * cols..(r + 2) * cols];
            let (w0c, w0r) = w0.as_chunks::<4>();
            let (w1c, w1r) = w1.as_chunks::<4>();
            let (mut a00, mut a01, mut a02, mut a03) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            let (mut a10, mut a11, mut a12, mut a13) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            for (((((p0, p1), q0), q1), q2), q3) in
                w0c.iter().zip(w1c).zip(x0c).zip(x1c).zip(x2c).zip(x3c)
            {
                for j in 0..4 {
                    let v0 = p0[j];
                    let v1 = p1[j];
                    let u0 = q0[j];
                    let u1 = q1[j];
                    let u2 = q2[j];
                    let u3 = q3[j];
                    a00[j] += v0 * u0;
                    a01[j] += v0 * u1;
                    a02[j] += v0 * u2;
                    a03[j] += v0 * u3;
                    a10[j] += v1 * u0;
                    a11[j] += v1 * u1;
                    a12[j] += v1 * u2;
                    a13[j] += v1 * u3;
                }
            }
            let mut s00 = (a00[0] + a00[1]) + (a00[2] + a00[3]);
            let mut s01 = (a01[0] + a01[1]) + (a01[2] + a01[3]);
            let mut s02 = (a02[0] + a02[1]) + (a02[2] + a02[3]);
            let mut s03 = (a03[0] + a03[1]) + (a03[2] + a03[3]);
            let mut s10 = (a10[0] + a10[1]) + (a10[2] + a10[3]);
            let mut s11 = (a11[0] + a11[1]) + (a11[2] + a11[3]);
            let mut s12 = (a12[0] + a12[1]) + (a12[2] + a12[3]);
            let mut s13 = (a13[0] + a13[1]) + (a13[2] + a13[3]);
            for (((((&v0, &v1), &u0), &u1), &u2), &u3) in
                w0r.iter().zip(w1r).zip(x0r).zip(x1r).zip(x2r).zip(x3r)
            {
                s00 += v0 * u0;
                s01 += v0 * u1;
                s02 += v0 * u2;
                s03 += v0 * u3;
                s10 += v1 * u0;
                s11 += v1 * u1;
                s12 += v1 * u2;
                s13 += v1 * u3;
            }
            unsafe {
                *out_ptr.add(t_base * out_stride + r) = s00;
                *out_ptr.add((t_base + 1) * out_stride + r) = s01;
                *out_ptr.add((t_base + 2) * out_stride + r) = s02;
                *out_ptr.add((t_base + 3) * out_stride + r) = s03;
                *out_ptr.add(t_base * out_stride + r + 1) = s10;
                *out_ptr.add((t_base + 1) * out_stride + r + 1) = s11;
                *out_ptr.add((t_base + 2) * out_stride + r + 1) = s12;
                *out_ptr.add((t_base + 3) * out_stride + r + 1) = s13;
            }
            r += 2;
        }
        if r < row_end {
            let w0 = &wf[r * cols..(r + 1) * cols];
            let (w0c, w0r) = w0.as_chunks::<4>();
            let (mut a0, mut a1, mut a2, mut a3) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            for ((((p0, q0), q1), q2), q3) in w0c.iter().zip(x0c).zip(x1c).zip(x2c).zip(x3c) {
                for j in 0..4 {
                    let v0 = p0[j];
                    a0[j] += v0 * q0[j];
                    a1[j] += v0 * q1[j];
                    a2[j] += v0 * q2[j];
                    a3[j] += v0 * q3[j];
                }
            }
            let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
            let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
            let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
            let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
            for ((((&v0, &u0), &u1), &u2), &u3) in w0r.iter().zip(x0r).zip(x1r).zip(x2r).zip(x3r) {
                s0 += v0 * u0;
                s1 += v0 * u1;
                s2 += v0 * u2;
                s3 += v0 * u3;
            }
            unsafe {
                *out_ptr.add(t_base * out_stride + r) = s0;
                *out_ptr.add((t_base + 1) * out_stride + r) = s1;
                *out_ptr.add((t_base + 2) * out_stride + r) = s2;
                *out_ptr.add((t_base + 3) * out_stride + r) = s3;
            }
        }
        t_base += 4;
    }

    let rem_t = b - t_base;
    if rem_t >= 2 {
        let x0 = &x_buf[t_base * x_stride..t_base * x_stride + cols];
        let x1 = &x_buf[(t_base + 1) * x_stride..(t_base + 1) * x_stride + cols];
        let (x0c, x0r) = x0.as_chunks::<4>();
        let (x1c, x1r) = x1.as_chunks::<4>();
        let mut r = row_start;
        while r + 4 <= row_end {
            let w0 = &wf[r * cols..(r + 1) * cols];
            let w1 = &wf[(r + 1) * cols..(r + 2) * cols];
            let w2 = &wf[(r + 2) * cols..(r + 3) * cols];
            let w3 = &wf[(r + 3) * cols..(r + 4) * cols];
            let (mut a00, mut a10, mut a20, mut a30) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            let (mut a01, mut a11, mut a21, mut a31) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            let (w0c, w0r) = w0.as_chunks::<4>();
            let (w1c, w1r) = w1.as_chunks::<4>();
            let (w2c, w2r) = w2.as_chunks::<4>();
            let (w3c, w3r) = w3.as_chunks::<4>();
            for (((((p0, p1), p2), p3), q0), q1) in
                w0c.iter().zip(w1c).zip(w2c).zip(w3c).zip(x0c).zip(x1c)
            {
                for j in 0..4 {
                    let u0 = q0[j];
                    let u1 = q1[j];
                    let v0 = p0[j];
                    let v1 = p1[j];
                    let v2 = p2[j];
                    let v3 = p3[j];
                    a00[j] += v0 * u0;
                    a01[j] += v0 * u1;
                    a10[j] += v1 * u0;
                    a11[j] += v1 * u1;
                    a20[j] += v2 * u0;
                    a21[j] += v2 * u1;
                    a30[j] += v3 * u0;
                    a31[j] += v3 * u1;
                }
            }
            let mut s00 = (a00[0] + a00[1]) + (a00[2] + a00[3]);
            let mut s01 = (a01[0] + a01[1]) + (a01[2] + a01[3]);
            let mut s10 = (a10[0] + a10[1]) + (a10[2] + a10[3]);
            let mut s11 = (a11[0] + a11[1]) + (a11[2] + a11[3]);
            let mut s20 = (a20[0] + a20[1]) + (a20[2] + a20[3]);
            let mut s21 = (a21[0] + a21[1]) + (a21[2] + a21[3]);
            let mut s30 = (a30[0] + a30[1]) + (a30[2] + a30[3]);
            let mut s31 = (a31[0] + a31[1]) + (a31[2] + a31[3]);
            for (((((&v0, &v1), &v2), &v3), &u0), &u1) in
                w0r.iter().zip(w1r).zip(w2r).zip(w3r).zip(x0r).zip(x1r)
            {
                s00 += v0 * u0;
                s01 += v0 * u1;
                s10 += v1 * u0;
                s11 += v1 * u1;
                s20 += v2 * u0;
                s21 += v2 * u1;
                s30 += v3 * u0;
                s31 += v3 * u1;
            }
            unsafe {
                *out_ptr.add(t_base * out_stride + r) = s00;
                *out_ptr.add((t_base + 1) * out_stride + r) = s01;
                *out_ptr.add(t_base * out_stride + r + 1) = s10;
                *out_ptr.add((t_base + 1) * out_stride + r + 1) = s11;
                *out_ptr.add(t_base * out_stride + r + 2) = s20;
                *out_ptr.add((t_base + 1) * out_stride + r + 2) = s21;
                *out_ptr.add(t_base * out_stride + r + 3) = s30;
                *out_ptr.add((t_base + 1) * out_stride + r + 3) = s31;
            }
            r += 4;
        }
        while r < row_end {
            let w0 = &wf[r * cols..(r + 1) * cols];
            let (w0c, w0r) = w0.as_chunks::<4>();
            let (mut a0, mut a1) = ([0.0f32; 4], [0.0f32; 4]);
            for ((p0, q0), q1) in w0c.iter().zip(x0c).zip(x1c) {
                for j in 0..4 {
                    let v0 = p0[j];
                    a0[j] += v0 * q0[j];
                    a1[j] += v0 * q1[j];
                }
            }
            let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
            let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
            for ((&v0, &u0), &u1) in w0r.iter().zip(x0r).zip(x1r) {
                s0 += v0 * u0;
                s1 += v0 * u1;
            }
            unsafe {
                *out_ptr.add(t_base * out_stride + r) = s0;
                *out_ptr.add((t_base + 1) * out_stride + r) = s1;
            }
            r += 1;
        }
        t_base += 2;
    }

    if t_base < b {
        let x0 = &x_buf[t_base * x_stride..t_base * x_stride + cols];
        let (x0c, x0r) = x0.as_chunks::<4>();
        let mut r = row_start;
        while r + 4 <= row_end {
            let w0 = &wf[r * cols..(r + 1) * cols];
            let w1 = &wf[(r + 1) * cols..(r + 2) * cols];
            let w2 = &wf[(r + 2) * cols..(r + 3) * cols];
            let w3 = &wf[(r + 3) * cols..(r + 4) * cols];
            let (mut a0, mut a1, mut a2, mut a3) =
                ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], [0.0f32; 4]);
            let (w0c, w0r) = w0.as_chunks::<4>();
            let (w1c, w1r) = w1.as_chunks::<4>();
            let (w2c, w2r) = w2.as_chunks::<4>();
            let (w3c, w3r) = w3.as_chunks::<4>();
            for ((((p0, p1), p2), p3), q0) in w0c.iter().zip(w1c).zip(w2c).zip(w3c).zip(x0c) {
                for j in 0..4 {
                    let u0 = q0[j];
                    a0[j] += p0[j] * u0;
                    a1[j] += p1[j] * u0;
                    a2[j] += p2[j] * u0;
                    a3[j] += p3[j] * u0;
                }
            }
            let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
            let mut s1 = (a1[0] + a1[1]) + (a1[2] + a1[3]);
            let mut s2 = (a2[0] + a2[1]) + (a2[2] + a2[3]);
            let mut s3 = (a3[0] + a3[1]) + (a3[2] + a3[3]);
            for ((((&v0, &v1), &v2), &v3), &u0) in w0r.iter().zip(w1r).zip(w2r).zip(w3r).zip(x0r) {
                s0 += v0 * u0;
                s1 += v1 * u0;
                s2 += v2 * u0;
                s3 += v3 * u0;
            }
            unsafe {
                *out_ptr.add(t_base * out_stride + r) = s0;
                *out_ptr.add(t_base * out_stride + r + 1) = s1;
                *out_ptr.add(t_base * out_stride + r + 2) = s2;
                *out_ptr.add(t_base * out_stride + r + 3) = s3;
            }
            r += 4;
        }
        while r < row_end {
            let w0 = &wf[r * cols..(r + 1) * cols];
            let (w0c, w0r) = w0.as_chunks::<4>();
            let mut a0 = [0.0f32; 4];
            for (p0, q0) in w0c.iter().zip(x0c) {
                for j in 0..4 {
                    a0[j] += p0[j] * q0[j];
                }
            }
            let mut s0 = (a0[0] + a0[1]) + (a0[2] + a0[3]);
            for (&v0, &u0) in w0r.iter().zip(x0r) {
                s0 += v0 * u0;
            }
            unsafe {
                *out_ptr.add(t_base * out_stride + r) = s0;
            }
            r += 1;
        }
    }
}
