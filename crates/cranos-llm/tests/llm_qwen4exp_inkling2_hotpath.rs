use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use cranos_llm::gguf::{GgmlType, GgufFile};
use cranos_llm::inkling2::{
    INKLING2_MAX_BATCH, INKLING2_MAX_SPEC_BATCH, Inkling2Model, Inkling2State, LogitsMode,
    LoopCdMode,
};
use cranos_llm::math::{
    add_in_place, build_rope_tables_recurrence, exp_sub_sum_in_place, f32_exp, f32_sqrt, f64_pow,
    f64_sin_cos, rms_norm_in_place, rms_norm_slice, rms_norm_unit_into, scale_in_place, sigmoid,
    sigmoid_mul_in_place, silu, softmax_in_place,
};
use cranos_llm::model::{CANCELLED_ERR, ParallelRunner, SerialRunner};
use cranos_llm::quant::{
    SimdCaps, axpy_f16_vec, axpy_f16_vec_group4, dot_f16_vec, dot_f16_vec_group4, dot_f32_vec,
    f32_to_f16_slice,
};
use cranos_llm::qwen4exp::{Qwen4ExpModel, Qwen4ExpState, Qwen4GroupedMoeScratch, Qwen4MoeScratch};

// ---------------------------------------------------------------------------
// Race-free per-thread counting allocator (safe under parallel `--test-threads=8`)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    (count, bytes, res)
}

fn assert_alloc_canary_active() {
    let (n, bytes, boxed) = measure_thread_allocs(|| Box::new([0xA5u8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1 && bytes >= 64,
        "counting allocator canary failed: count={n} bytes={bytes}"
    );
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & runners
// ---------------------------------------------------------------------------

struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0);
        u * 2.0 - 1.0
    }
}

struct ThreadPoolRunner(usize);

impl ParallelRunner for ThreadPoolRunner {
    fn worker_count(&self) -> usize {
        self.0
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        let total = self.0.max(1);
        std::thread::scope(|s| {
            for wid in 1..total {
                s.spawn(move || work(wid, total));
            }
            work(0, total);
        });
    }
}

struct CancelRunner;

impl ParallelRunner for CancelRunner {
    fn worker_count(&self) -> usize {
        1
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        work(0, 1);
    }

    fn is_cancelled(&self) -> bool {
        true
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut best = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(x.is_finite(), "lhs[{i}] non-finite: {x}");
        assert!(y.is_finite(), "rhs[{i}] non-finite: {y}");
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

fn assert_bit_exact(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bit mismatch at {i}: lhs={x} ({:#010x}) vs rhs={y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 binary builder helpers
// ---------------------------------------------------------------------------

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_gguf_str(buf, val);
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_bool_arr(buf: &mut Vec<u8>, key: &str, vals: &[bool]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &b in vals {
        buf.push(u8::from(b));
    }
}

fn push_kv_u32_arr(buf: &mut Vec<u8>, key: &str, vals: &[u32]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn push_kv_u64_arr(buf: &mut Vec<u8>, key: &str, vals: &[u64]) {
    push_gguf_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&10u32.to_le_bytes());
    buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

fn ggml_type_id(ty: GgmlType) -> u32 {
    match ty {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q8_0 => 8,
        _ => panic!("unsupported helper type"),
    }
}

struct GgufBuilder {
    meta: Vec<u8>,
    meta_count: u64,
    info: Vec<u8>,
    data: Vec<u8>,
    tensor_count: u64,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            meta_count: 0,
            info: Vec::new(),
            data: Vec::new(),
            tensor_count: 0,
        }
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        push_kv_str(&mut self.meta, k, v);
        self.meta_count += 1;
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        push_kv_u32(&mut self.meta, k, v);
        self.meta_count += 1;
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        push_kv_f32(&mut self.meta, k, v);
        self.meta_count += 1;
    }

    fn kv_bool_arr(&mut self, k: &str, v: &[bool]) {
        push_kv_bool_arr(&mut self.meta, k, v);
        self.meta_count += 1;
    }

    fn kv_u32_arr(&mut self, k: &str, v: &[u32]) {
        push_kv_u32_arr(&mut self.meta, k, v);
        self.meta_count += 1;
    }

    fn kv_u64_arr(&mut self, k: &str, v: &[u64]) {
        push_kv_u64_arr(&mut self.meta, k, v);
        self.meta_count += 1;
    }

    fn add_f32_tensor(&mut self, name: &str, dims: &[usize], rng: &mut Lcg, scale: f32, bias: f32) {
        let total: usize = dims.iter().product();
        let mut raw = Vec::with_capacity(total * 4);
        for _ in 0..total {
            let v = bias + rng.next_f32() * scale;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.add_raw_tensor(name, dims, GgmlType::F32, &raw);
    }

    fn add_q8_0_tensor(&mut self, name: &str, dims: &[usize], rng: &mut Lcg) {
        let cols = dims[0];
        assert_eq!(cols % 32, 0);
        let rows: usize = dims[1..].iter().product::<usize>().max(1);
        let n_blocks = (cols / 32) * rows;
        let mut raw = Vec::with_capacity(n_blocks * 34);
        let scale_f16: u16 = 0x2900; // ~0.04
        for _ in 0..n_blocks {
            raw.extend_from_slice(&scale_f16.to_le_bytes());
            for _ in 0..32 {
                let q = ((rng.next_u32() % 25) as i8) - 12;
                raw.push(q as u8);
            }
        }
        self.add_raw_tensor(name, dims, GgmlType::Q8_0, &raw);
    }

    fn add_raw_tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType, raw: &[u8]) {
        while !self.data.len().is_multiple_of(32) {
            self.data.push(0);
        }
        let off = self.data.len() as u64;
        self.data.extend_from_slice(raw);
        push_gguf_str(&mut self.info, name);
        self.info
            .extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            self.info.extend_from_slice(&(d as u64).to_le_bytes());
        }
        self.info.extend_from_slice(&ggml_type_id(ty).to_le_bytes());
        self.info.extend_from_slice(&off.to_le_bytes());
        self.tensor_count += 1;
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&self.tensor_count.to_le_bytes());
        out.extend_from_slice(&self.meta_count.to_le_bytes());
        out.extend_from_slice(&self.meta);
        out.extend_from_slice(&self.info);
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend_from_slice(&self.data);
        out
    }
}

// ---------------------------------------------------------------------------
// Synthetic full-feature Qwen4Exp GGUF (DeltaNet + PLE + QSA sparse + MoE + shared + MTP)
// ---------------------------------------------------------------------------

fn build_full_qwen4exp_gguf(seed: u64, with_mtp: bool) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut b = GgufBuilder::new();
    let n_layers = 3usize;
    let block_count = if with_mtp { n_layers + 1 } else { n_layers };
    let embed = 64usize;
    let hc = 4usize;
    let hc_dim = hc * embed;
    let lr = 32usize;
    let vocab = 32usize;
    let n_heads = 8usize;
    let n_kv_heads = 2usize;
    let hd = 32usize;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let idx_nh = 4usize;
    let idx_hd = 32usize;
    let d_conv = 4usize;
    let sd = 32usize;
    let n_k = 2usize;
    let n_v = 4usize;
    let d_inner = n_v * sd;
    let conv_dim = 2 * n_k * sd + n_v * sd;
    let n_experts = 8usize;
    let n_used = 4usize;
    let ff_exp = 64usize;
    let ff_shexp = 64usize;

    b.kv_str("general.architecture", "qwen4exp");
    b.kv_str("general.name", "synthetic-qwen4exp-full");
    b.kv_u32("qwen4exp.block_count", block_count as u32);
    if with_mtp {
        b.kv_u32("qwen4exp.nextn_predict_layers", 1);
    }
    b.kv_u32("qwen4exp.embedding_length", embed as u32);
    b.kv_u32("qwen4exp.hyper_connection.count", hc as u32);
    b.kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32);
    b.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_u32("qwen4exp.rope.dimension_count", 16);
    b.kv_f32("qwen4exp.rope.freq_base", 10_000.0);
    b.kv_u32("qwen4exp.attention.head_count", n_heads as u32);
    b.kv_u32("qwen4exp.attention.head_count_kv", n_kv_heads as u32);
    b.kv_u32("qwen4exp.attention.key_length", hd as u32);
    b.kv_u32("qwen4exp.context_length", 64);
    b.kv_u32("qwen4exp.attention.indexer.head_count", idx_nh as u32);
    b.kv_u32("qwen4exp.attention.indexer.key_length", idx_hd as u32);
    b.kv_u32("qwen4exp.attention.indexer.top_k", 8);
    if with_mtp {
        b.kv_u32_arr("qwen4exp.attention.compress_ratios", &[0, 0, 4, 4]);
    } else {
        b.kv_u32_arr("qwen4exp.attention.compress_ratios", &[0, 0, 4]);
    }
    b.kv_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    b.kv_u32("qwen4exp.ssm.state_size", sd as u32);
    b.kv_u32("qwen4exp.ssm.group_count", n_k as u32);
    b.kv_u32("qwen4exp.ssm.time_step_rank", n_v as u32);
    b.kv_u32("qwen4exp.ssm.inner_size", d_inner as u32);
    b.kv_u32("qwen4exp.expert_count", n_experts as u32);
    b.kv_u32("qwen4exp.expert_used_count", n_used as u32);
    b.kv_u32("qwen4exp.expert_feed_forward_length", ff_exp as u32);
    b.kv_u32(
        "qwen4exp.expert_shared_feed_forward_length",
        ff_shexp as u32,
    );
    b.kv_f32("qwen4exp.expert_weights_scale", 1.0);
    b.kv_bool_arr("qwen4exp.attention.recurrent_layers", &[true, true, false]);
    b.kv_u32_arr("qwen4exp.ple.layers", &[0]);
    b.kv_u32("qwen4exp.ple.ngram_size", 3);
    b.kv_u32("qwen4exp.ple.heads_per_ngram", 2);
    b.kv_u32("qwen4exp.embedding_length_per_layer_input", 16);
    b.kv_u32("qwen4exp.ple.conv_kernel", 4);
    b.kv_u32("qwen4exp.ple.eos_token_id", 0);
    b.kv_u64_arr("qwen4exp.ple.layer_multipliers", &[13, 29, 47]);
    b.kv_u64_arr("qwen4exp.ple.head_offsets", &[0, 8, 16, 24]);
    b.kv_u64_arr("qwen4exp.ple.head_vocab_sizes", &[8, 8, 8, 8]);

    b.add_f32_tensor("token_embd.weight", &[embed, vocab], &mut rng, 0.2, 0.0);
    b.add_f32_tensor("output.weight", &[embed, vocab], &mut rng, 0.2, 0.0);
    b.add_f32_tensor("output_hc_norm.weight", &[hc_dim], &mut rng, 0.05, 1.0);
    b.add_f32_tensor("output_hc_down.weight", &[hc_dim, lr], &mut rng, 0.1, 0.0);
    b.add_f32_tensor("output_hc_up.weight", &[lr, hc_dim], &mut rng, 0.1, 0.0);
    b.add_f32_tensor("per_layer_token_embd.weight", &[16, 32], &mut rng, 0.2, 0.0);
    b.add_f32_tensor("per_layer_token_embd.scale", &[1], &mut rng, 0.0, 0.85);

    let add_hc_pair = |b: &mut GgufBuilder, rng: &mut Lcg, prefix: &str, fused: bool| {
        b.add_f32_tensor(&format!("{prefix}_norm.weight"), &[hc_dim], rng, 0.05, 1.0);
        b.add_f32_tensor(&format!("{prefix}_up.weight"), &[lr, hc_dim], rng, 0.1, 0.0);
        if fused {
            b.add_f32_tensor(
                &format!("{prefix}_down_inject.weight"),
                &[hc_dim, lr + hc],
                rng,
                0.1,
                0.0,
            );
        } else {
            b.add_f32_tensor(
                &format!("{prefix}_down.weight"),
                &[hc_dim, lr],
                rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("{prefix}_inject.weight"),
                &[hc_dim, hc],
                rng,
                0.1,
                0.0,
            );
        }
    };

    for il in 0..block_count {
        let is_recr = il < 2;
        let fused_hc = il != 1;
        add_hc_pair(&mut b, &mut rng, &format!("blk.{il}.hc_attn"), fused_hc);
        add_hc_pair(&mut b, &mut rng, &format!("blk.{il}.hc_ffn"), fused_hc);

        if il == 0 {
            b.add_f32_tensor(
                &format!("blk.{il}.ple_key.weight"),
                &[embed, hc_dim],
                &mut rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.ple_value.weight"),
                &[embed, embed],
                &mut rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.ple_norm_key.weight"),
                &[hc_dim],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.ple_norm_query.weight"),
                &[hc_dim],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.ple_norm_conv.weight"),
                &[hc_dim],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.ple_conv1d.weight"),
                &[4, hc_dim],
                &mut rng,
                0.1,
                0.0,
            );
        }

        if is_recr {
            if il == 0 {
                b.add_q8_0_tensor(
                    &format!("blk.{il}.attn_qkv_gate.weight"),
                    &[embed, conv_dim + d_inner],
                    &mut rng,
                );
                b.add_f32_tensor(
                    &format!("blk.{il}.ssm_beta_alpha.weight"),
                    &[embed, n_v * 2],
                    &mut rng,
                    0.1,
                    0.0,
                );
            } else {
                b.add_f32_tensor(
                    &format!("blk.{il}.attn_qkv.weight"),
                    &[embed, conv_dim],
                    &mut rng,
                    0.1,
                    0.0,
                );
                b.add_f32_tensor(
                    &format!("blk.{il}.attn_gate.weight"),
                    &[embed, d_inner],
                    &mut rng,
                    0.1,
                    0.0,
                );
                b.add_f32_tensor(
                    &format!("blk.{il}.ssm_beta.weight"),
                    &[embed, n_v],
                    &mut rng,
                    0.1,
                    0.0,
                );
                b.add_f32_tensor(
                    &format!("blk.{il}.ssm_alpha.weight"),
                    &[embed, n_v],
                    &mut rng,
                    0.1,
                    0.0,
                );
            }
            b.add_f32_tensor(
                &format!("blk.{il}.ssm_conv1d.weight"),
                &[d_conv, conv_dim],
                &mut rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.ssm_dt.bias"),
                &[n_v],
                &mut rng,
                0.1,
                -0.5,
            );
            b.add_f32_tensor(&format!("blk.{il}.ssm_a"), &[n_v], &mut rng, 0.05, -0.4);
            b.add_f32_tensor(
                &format!("blk.{il}.ssm_norm.weight"),
                &[sd],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_q8_0_tensor(
                &format!("blk.{il}.ssm_out.weight"),
                &[d_inner, embed],
                &mut rng,
            );
        } else {
            b.add_q8_0_tensor(
                &format!("blk.{il}.attn_q.weight"),
                &[embed, q_dim * 2],
                &mut rng,
            );
            b.add_q8_0_tensor(
                &format!("blk.{il}.attn_k.weight"),
                &[embed, kv_dim],
                &mut rng,
            );
            b.add_q8_0_tensor(
                &format!("blk.{il}.attn_v.weight"),
                &[embed, kv_dim],
                &mut rng,
            );
            b.add_q8_0_tensor(
                &format!("blk.{il}.attn_output.weight"),
                &[q_dim, embed],
                &mut rng,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.attn_q_norm.weight"),
                &[hd],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.attn_k_norm.weight"),
                &[hd],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.indexer.q_proj.weight"),
                &[embed, idx_nh * idx_hd],
                &mut rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.indexer.k_proj.weight"),
                &[embed, idx_hd],
                &mut rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.indexer.q_norm.weight"),
                &[idx_hd],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{il}.indexer.k_norm.weight"),
                &[idx_hd],
                &mut rng,
                0.05,
                1.0,
            );
        }

        b.add_f32_tensor(
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[embed, n_experts],
            &mut rng,
            0.2,
            0.0,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[embed, ff_exp, n_experts],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[embed, ff_exp, n_experts],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_down_exps.weight"),
            &[ff_exp, embed, n_experts],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[embed, ff_shexp],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[embed, ff_shexp],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[ff_shexp, embed],
            &mut rng,
        );
        b.add_f32_tensor(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[embed],
            &mut rng,
            0.1,
            0.0,
        );
    }

    if with_mtp {
        b.add_f32_tensor(
            &format!("blk.{n_layers}.nextn.eh_proj.weight"),
            &[embed * 2, embed],
            &mut rng,
            0.1,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{n_layers}.nextn.enorm.weight"),
            &[embed],
            &mut rng,
            0.05,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{n_layers}.nextn.hnorm.weight"),
            &[hc_dim],
            &mut rng,
            0.05,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{n_layers}.nextn.hc_head_norm.weight"),
            &[hc_dim],
            &mut rng,
            0.05,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{n_layers}.nextn.hc_head_down.weight"),
            &[hc_dim, lr],
            &mut rng,
            0.1,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{n_layers}.nextn.hc_head_up.weight"),
            &[lr, hc_dim],
            &mut rng,
            0.1,
            0.0,
        );
    }

    b.finish()
}

// ---------------------------------------------------------------------------
// Synthetic full-feature Inkling-2 & Inkling-2-Loop GGUF builder
// ---------------------------------------------------------------------------

fn build_synthetic_inkling2_gguf(seed: u64, is_loop: bool) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut b = GgufBuilder::new();
    let arch = if is_loop { "inkling2_loop" } else { "inkling2" };
    let n_phys = 4usize;
    let embed = 64usize;
    let n_expert = 8usize;
    let n_used = 2usize;
    let n_ff = 32usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let head_dim = 16usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    let n_conv = 4usize;
    let n_rel = 8usize;
    let n_rel_ext = 16usize;
    let n_swa = 16usize;
    let vocab_padded = 48usize;
    let vocab_unpadded = 40usize;
    let gate_rank = 16usize;
    let is_swa = [true, false, true, false];

    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "synthetic-inkling2");
    b.kv_u32(&format!("{arch}.block_count"), n_phys as u32);
    b.kv_u32(&format!("{arch}.embedding_length"), embed as u32);
    b.kv_u32(&format!("{arch}.expert_count"), n_expert as u32);
    b.kv_u32(&format!("{arch}.attention.key_length"), head_dim as u32);
    b.kv_u32(&format!("{arch}.attention.head_count"), n_head as u32);
    b.kv_u32(&format!("{arch}.attention.head_count_kv"), n_kv as u32);
    b.kv_u32(&format!("{arch}.expert_feed_forward_length"), n_ff as u32);
    b.kv_u32(&format!("{arch}.expert_used_count"), n_used as u32);
    b.kv_bool_arr(&format!("{arch}.attention.sliding_window_pattern"), &is_swa);
    b.kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.kv_f32(&format!("{arch}.attention.qk_clip"), 4.0);
    b.kv_u32(&format!("{arch}.attn_res.block_size"), 2);
    b.kv_u32(&format!("{arch}.shortconv.l_cache"), n_conv as u32);
    b.kv_u32(&format!("{arch}.attention.relative_length"), n_rel as u32);
    b.kv_u32(
        &format!("{arch}.attention.relative_extent"),
        n_rel_ext as u32,
    );
    b.kv_f32(&format!("{arch}.attention.relative_clip"), 4.0);
    b.kv_u32(&format!("{arch}.attention.log_scale_floor"), 8);
    b.kv_f32(&format!("{arch}.attention.log_scale_alpha"), 0.15);
    b.kv_u32(&format!("{arch}.attention.sliding_window"), n_swa as u32);
    b.kv_f32(&format!("{arch}.activation.situ_beta"), 2.0);
    b.kv_f32(&format!("{arch}.activation.situ_linear_beta"), 2.0);
    b.kv_f32(&format!("{arch}.expert_weights_scale"), 1.0);
    b.kv_f32(&format!("{arch}.final_logit_softcapping"), 30.0);
    b.kv_u32(&format!("{arch}.vocab_size"), vocab_padded as u32);
    b.kv_u32(
        &format!("{arch}.vocab_size_unpadded"),
        vocab_unpadded as u32,
    );
    b.kv_u32(&format!("{arch}.context_length"), 64);
    if is_loop {
        b.kv_u32(&format!("{arch}.loop.start"), 1);
        b.kv_u32(&format!("{arch}.loop.end"), 3);
        b.kv_u32(&format!("{arch}.loop.count"), 3);
        b.kv_u32(&format!("{arch}.loop.gate_rank"), gate_rank as u32);
    }

    b.add_f32_tensor(
        "token_embd.weight",
        &[embed, vocab_padded],
        &mut rng,
        0.25,
        0.0,
    );
    b.add_f32_tensor("token_embd_norm.weight", &[embed], &mut rng, 0.05, 1.0);
    b.add_f32_tensor("output_res_query.weight", &[embed], &mut rng, 0.15, 0.0);
    b.add_f32_tensor("output_norm.weight", &[embed], &mut rng, 0.05, 1.0);
    b.add_q8_0_tensor("output.weight", &[embed, vocab_padded], &mut rng);

    for (i, &swa) in is_swa.iter().enumerate() {
        b.add_q8_0_tensor(&format!("blk.{i}.attn_q.weight"), &[embed, q_dim], &mut rng);
        b.add_q8_0_tensor(
            &format!("blk.{i}.attn_k.weight"),
            &[embed, kv_dim],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{i}.attn_v.weight"),
            &[embed, kv_dim],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{i}.attn_output.weight"),
            &[q_dim, embed],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{i}.attn_gate.weight"),
            &[embed, q_dim],
            &mut rng,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.attn_rel.weight"),
            &[embed, n_head * n_rel],
            &mut rng,
            0.15,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.attn_sink_proj.weight"),
            &[embed, n_head],
            &mut rng,
            0.15,
            0.0,
        );
        if swa {
            b.add_f32_tensor(
                &format!("blk.{i}.attn_norm.weight"),
                &[embed],
                &mut rng,
                0.05,
                1.0,
            );
        } else {
            b.add_f32_tensor(
                &format!("blk.{i}.attn_q_inp_norm.weight"),
                &[embed],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{i}.attn_k_inp_norm.weight"),
                &[embed],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{i}.attn_v_inp_norm.weight"),
                &[embed],
                &mut rng,
                0.05,
                1.0,
            );
            b.add_f32_tensor(
                &format!("blk.{i}.attn_k_conv_proj.weight"),
                &[embed, n_kv * n_conv],
                &mut rng,
                0.1,
                0.0,
            );
            b.add_f32_tensor(
                &format!("blk.{i}.attn_v_conv_proj.weight"),
                &[embed, n_kv * n_conv],
                &mut rng,
                0.1,
                0.0,
            );
        }
        b.add_f32_tensor(
            &format!("blk.{i}.attn_q_clip.weight"),
            &[q_dim],
            &mut rng,
            0.05,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.attn_rel_clip.weight"),
            &[n_head * n_rel],
            &mut rng,
            0.05,
            1.0,
        );
        let n_ext = if swa { n_swa } else { n_rel_ext };
        b.add_f32_tensor(
            &format!("blk.{i}.attn_rel_bias.weight"),
            &[n_rel, n_ext],
            &mut rng,
            0.1,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.attn_k_conv.weight"),
            &[n_conv, kv_dim],
            &mut rng,
            0.15,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.attn_v_conv.weight"),
            &[n_conv, kv_dim],
            &mut rng,
            0.15,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.attn_post_conv.weight"),
            &[n_conv, embed],
            &mut rng,
            0.15,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.ffn_post_conv.weight"),
            &[n_conv, embed],
            &mut rng,
            0.15,
            0.0,
        );
        if i > 0 {
            if swa {
                b.add_f32_tensor(
                    &format!("blk.{i}.attn_res_query.weight"),
                    &[embed],
                    &mut rng,
                    0.15,
                    0.0,
                );
            } else {
                b.add_f32_tensor(
                    &format!("blk.{i}.attn_res_query.weight"),
                    &[embed, 3],
                    &mut rng,
                    0.15,
                    0.0,
                );
            }
        }
        b.add_f32_tensor(
            &format!("blk.{i}.ffn_res_query.weight"),
            &[embed],
            &mut rng,
            0.15,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.ffn_norm.weight"),
            &[embed],
            &mut rng,
            0.05,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.ffn_gate_inp.weight"),
            &[embed, n_expert],
            &mut rng,
            0.2,
            0.0,
        );
        b.add_f32_tensor(
            &format!("blk.{i}.exp_probs_b.bias"),
            &[n_expert],
            &mut rng,
            0.05,
            0.0,
        );
        b.add_q8_0_tensor(
            &format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[embed, 2 * n_ff, n_expert],
            &mut rng,
        );
        b.add_q8_0_tensor(
            &format!("blk.{i}.ffn_down_exps.weight"),
            &[n_ff, embed, n_expert],
            &mut rng,
        );
    }

    if is_loop {
        for il in 1..3 {
            b.add_f32_tensor(
                &format!("blk.{il}.loop_msg_query.weight"),
                &[embed, 4],
                &mut rng,
                0.15,
                0.0,
            );
            for cname in ["q", "k", "v", "ffn"] {
                b.add_f32_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                    &[embed * 2, gate_rank],
                    &mut rng,
                    0.1,
                    0.0,
                );
                b.add_f32_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                    &[gate_rank, embed],
                    &mut rng,
                    0.1,
                    0.0,
                );
                b.add_f32_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                    &[gate_rank, embed],
                    &mut rng,
                    0.1,
                    0.0,
                );
            }
        }
    }

    b.finish()
}

// ---------------------------------------------------------------------------
// 1. Parity tests: Qwen4Exp full pipeline + RoPE + DeltaNet + QSA sparse + MTP
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_full_pipeline_serial_vs_parallel_and_rope_parity() {
    let raw = build_full_qwen4exp_gguf(0x5157_454E_0001, true);
    let gguf = GgufFile::parse(&raw).expect("parse qwen4exp gguf");
    let model = Qwen4ExpModel::load(&gguf, "qwen4exp".into(), "test".into(), 64)
        .expect("load full qwen4exp");

    // Verify RoPE table recurrence parity against exact f64_sin_cos reference.
    let half = model.config.rope_dim / 2;
    let mut ref_cos = vec![0.0f32; model.config.max_seq_len * half];
    let mut ref_sin = vec![0.0f32; model.config.max_seq_len * half];
    for i in 0..half {
        let inv = 1.0
            / f64_pow(
                model.config.rope_freq_base as f64,
                (2 * i) as f64 / (model.config.rope_dim as f64),
            );
        for pos in 0..model.config.max_seq_len {
            let (s, c) = f64_sin_cos((pos as f64) * inv);
            ref_sin[pos * half + i] = s as f32;
            ref_cos[pos * half + i] = c as f32;
        }
    }
    assert!(
        max_abs_diff(&ref_cos, &model.rope_cos) < 1e-6,
        "qwen4exp rope_cos parity failed"
    );
    assert!(
        max_abs_diff(&ref_sin, &model.rope_sin) < 1e-6,
        "qwen4exp rope_sin parity failed"
    );

    // Run 14 consecutive tokens (crossing `idx_top_k = 8`, triggering sparse QSA indexer)
    // under SerialRunner vs 4-worker ThreadPoolRunner.
    let mut st_ser = Qwen4ExpState::new(&model.config);
    let mut st_par = Qwen4ExpState::new(&model.config);
    let mut logits_ser = vec![0.0f32; model.config.vocab_size];
    let mut logits_par = vec![0.0f32; model.config.vocab_size];
    let par_runner = ThreadPoolRunner(4);

    for step in 0..14u32 {
        let tok = (step * 7 + 3) % (model.config.vocab_size as u32);
        let need_logits = step == 3 || step == 9 || step == 13;
        model
            .forward_token(
                tok,
                &mut st_ser,
                &SerialRunner,
                need_logits,
                &mut logits_ser,
            )
            .expect("serial forward_token");
        model
            .forward_token(tok, &mut st_par, &par_runner, need_logits, &mut logits_par)
            .expect("parallel forward_token");
        if need_logits {
            let d = max_abs_diff(&logits_ser, &logits_par);
            assert!(d < 1e-4, "step {step} logits serial vs parallel diff={d}");
        }
    }
    assert!(
        max_abs_diff(st_ser.res_hc(), st_par.res_hc()) < 1e-4,
        "res_hc serial vs parallel mismatch"
    );
    assert!(
        max_abs_diff(st_ser.idx_pool_acc(), st_par.idx_pool_acc()) < 1e-5,
        "idx_pool_acc serial vs parallel mismatch"
    );

    // Verify MTP NextN block serial vs parallel parity across dense & sparse positions.
    let mut mtp_ser = Qwen4ExpState::new_mtp(&model.config);
    let mut mtp_par = Qwen4ExpState::new_mtp(&model.config);
    let mut cur_ser = vec![0.0f32; model.config.embed_dim];
    let mut cur_par = vec![0.0f32; model.config.embed_dim];
    let saved_res = st_ser.res_hc().to_vec();
    for p in 0..12usize {
        let tok = (p as u32 * 5 + 1) % (model.config.vocab_size as u32);
        let prev = if p == 0 {
            saved_res.as_slice()
        } else {
            mtp_ser.res_hc()
        };
        let prev_copy = prev.to_vec();
        model
            .mtp_step_hidden(
                tok,
                &prev_copy,
                p,
                &mut mtp_ser,
                &SerialRunner,
                Some(&mut cur_ser),
            )
            .expect("serial mtp");
        model
            .mtp_step_hidden(
                tok,
                &prev_copy,
                p,
                &mut mtp_par,
                &par_runner,
                Some(&mut cur_par),
            )
            .expect("parallel mtp");
        assert!(
            max_abs_diff(&cur_ser, &cur_par) < 1e-4,
            "mtp step {p} serial vs parallel mismatch"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Parity tests: Inkling-2 & Inkling-2-Loop (Last==All bit-exact, LoopCD, Rollback)
// ---------------------------------------------------------------------------

#[test]
fn inkling2_loop_prefill_decode_loopcd_and_rollback_parity() {
    let raw_loop = build_synthetic_inkling2_gguf(0x494E_4B32_0001, true);
    let gguf_loop = GgufFile::parse(&raw_loop).expect("parse inkling2_loop gguf");
    let model = Inkling2Model::load(&gguf_loop, "inkling2_loop".into(), "loop".into(), 64)
        .expect("load inkling2_loop");
    let vocab = model.config.vocab_size_unpadded;

    // 2a. `LogitsMode::Last` must match `LogitsMode::All` final token BIT-FOR-BIT across b=16 and b=32.
    for b_len in [1usize, 7, 16, 32] {
        let toks: Vec<u32> = (0..b_len).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        let mut st_all = Inkling2State::new(&model.config);
        let mut st_last = Inkling2State::new(&model.config);
        model
            .forward_batch(&toks, &mut st_all, &SerialRunner, LogitsMode::All, false)
            .expect("all");
        model
            .forward_batch(&toks, &mut st_last, &SerialRunner, LogitsMode::Last, false)
            .expect("last");
        assert_bit_exact(
            st_all.logits_for(b_len - 1, vocab),
            st_last.logits_for(b_len - 1, vocab),
            &format!("inkling2_loop Last vs All b={b_len}"),
        );
    }

    // 2b. Batched prefill matches token-by-token decode across ALL 4 LoopCD modes.
    let seq = [3u32, 11, 22, 5, 31, 14];
    for mode in [
        LoopCdMode::Off,
        LoopCdMode::hidden_default(),
        LoopCdMode::logits_fixed_default(),
        LoopCdMode::logits_adaptive_default(),
    ] {
        let mut st_batch = Inkling2State::new(&model.config);
        let mut st_single = Inkling2State::new(&model.config);
        st_batch.loopcd_mode = mode;
        st_single.loopcd_mode = mode;
        model
            .forward_batch(&seq, &mut st_batch, &SerialRunner, LogitsMode::All, false)
            .expect("batch");
        for (i, &tok) in seq.iter().enumerate() {
            model
                .forward_batch(
                    &[tok],
                    &mut st_single,
                    &SerialRunner,
                    LogitsMode::Last,
                    false,
                )
                .expect("single");
            let d = max_abs_diff(
                st_batch.logits_for(i, vocab),
                st_single.logits_for(0, vocab),
            );
            assert!(
                d < 1e-4,
                "LoopCdMode={mode:?} step {i} batch vs single diff={d}"
            );
        }
    }

    // 2c. Exact short-conv + KV rollback matches clean prefix continuation BIT-FOR-BIT.
    let prefix = [2u32, 9, 17, 4];
    let spec_batch = [12u32, 25, 33, 6, 19, 28];
    let accepted = 2usize; // keep spec_batch[0..=2], discard spec_batch[3..6]
    let next_tok = 7u32;

    let mut st_rb = Inkling2State::new(&model.config);
    model
        .forward_batch(&prefix, &mut st_rb, &SerialRunner, LogitsMode::None, false)
        .expect("rb prefix");
    let base_pos = st_rb.pos;
    model
        .forward_batch(
            &spec_batch,
            &mut st_rb,
            &SerialRunner,
            LogitsMode::All,
            true,
        )
        .expect("rb spec");
    st_rb.rollback_to_batch_step(accepted, base_pos + accepted + 1);
    model
        .forward_batch(
            &[next_tok],
            &mut st_rb,
            &SerialRunner,
            LogitsMode::Last,
            false,
        )
        .expect("rb next");

    let mut st_clean = Inkling2State::new(&model.config);
    model
        .forward_batch(
            &prefix,
            &mut st_clean,
            &SerialRunner,
            LogitsMode::None,
            false,
        )
        .expect("clean prefix");
    model
        .forward_batch(
            &spec_batch[..=accepted],
            &mut st_clean,
            &SerialRunner,
            LogitsMode::None,
            false,
        )
        .expect("clean accepted");
    model
        .forward_batch(
            &[next_tok],
            &mut st_clean,
            &SerialRunner,
            LogitsMode::Last,
            false,
        )
        .expect("clean next");
    assert_bit_exact(
        st_rb.logits_for(0, vocab),
        st_clean.logits_for(0, vocab),
        "rollback vs clean continuation",
    );

    // 2d. Non-looped `inkling2` + multi-worker ThreadPoolRunner parity.
    let raw_std = build_synthetic_inkling2_gguf(0x494E_4B32_0002, false);
    let gguf_std = GgufFile::parse(&raw_std).expect("parse inkling2 gguf");
    let model_std =
        Inkling2Model::load(&gguf_std, "inkling2".into(), "std".into(), 64).expect("load inkling2");
    let par = ThreadPoolRunner(4);
    let mut s_ser = Inkling2State::new(&model_std.config);
    let mut s_par = Inkling2State::new(&model_std.config);
    model_std
        .forward_batch(&seq, &mut s_ser, &SerialRunner, LogitsMode::Last, false)
        .expect("std ser");
    model_std
        .forward_batch(&seq, &mut s_par, &par, LogitsMode::Last, false)
        .expect("std par");
    assert!(
        max_abs_diff(
            s_ser.logits_for(seq.len() - 1, vocab),
            s_par.logits_for(seq.len() - 1, vocab)
        ) < 1e-4
    );
}

// ---------------------------------------------------------------------------
// 3. Adversarial boundary & fail-closed metadata probes (600+ probes, 0 panics)
// ---------------------------------------------------------------------------

#[test]
fn qwen4exp_and_inkling2_adversarial_probes() {
    let mut probes = 0usize;

    // 3a. Fail-closed metadata probes for Qwen4ExpModel::load
    for &(bc, hc, nh, nkv, hd, neu, ssm_nv, idx_hd) in &[
        (0u32, 4u32, 8u32, 2u32, 32u32, 4u32, 4u32, 32u32),
        (2, 0, 8, 2, 32, 4, 4, 32),
        (2, 9, 8, 2, 32, 4, 4, 32),
        (2, 4, 0, 2, 32, 4, 4, 32),
        (2, 4, 8, 0, 32, 4, 4, 32),
        (2, 4, 2, 4, 32, 4, 4, 32),
        (2, 4, 8, 2, 0, 4, 4, 32),
        (2, 4, 8, 2, 32, 17, 4, 32),
        (2, 4, 8, 2, 32, 4, 65, 32),
        (2, 4, 8, 2, 32, 4, 4, 257),
    ] {
        let mut b = GgufBuilder::new();
        b.kv_str("general.architecture", "qwen4exp");
        b.kv_u32("qwen4exp.block_count", bc);
        b.kv_u32("qwen4exp.embedding_length", 64);
        b.kv_u32("qwen4exp.hyper_connection.count", hc);
        b.kv_u32("qwen4exp.attention.head_count", nh);
        b.kv_u32("qwen4exp.attention.head_count_kv", nkv);
        b.kv_u32("qwen4exp.attention.key_length", hd);
        b.kv_u32("qwen4exp.attention.indexer.key_length", idx_hd);
        b.kv_u32("qwen4exp.ssm.time_step_rank", ssm_nv);
        b.kv_u32("qwen4exp.expert_count", 8);
        b.kv_u32("qwen4exp.expert_used_count", neu);
        let raw = b.finish();
        let gguf = GgufFile::parse(&raw).expect("parse bad qwen4 meta");
        assert!(Qwen4ExpModel::load(&gguf, "qwen4exp".into(), "bad".into(), 64).is_err());
        probes += 1;
    }

    // 3b. Fail-closed metadata probes for Inkling2Model::load
    for &(np, emb, nexp, hd, nh, nkv, neu, bsz, lcache) in &[
        (0u32, 64u32, 8u32, 16u32, 4u32, 2u32, 2u32, 2u32, 4u32),
        (4, 0, 8, 16, 4, 2, 2, 2, 4),
        (4, 64, 0, 16, 4, 2, 2, 2, 4),
        (4, 64, 8, 0, 4, 2, 2, 2, 4),
        (4, 64, 8, 16, 0, 2, 2, 2, 4),
        (4, 64, 8, 16, 4, 0, 2, 2, 4),
        (4, 64, 8, 16, 4, 2, 17, 2, 4),
        (4, 64, 8, 16, 4, 2, 9, 2, 4),
        (4, 64, 8, 16, 4, 2, 2, 0, 4),
        (4, 64, 8, 16, 4, 2, 2, 2, 1),
        (18, 64, 8, 16, 4, 2, 2, 2, 4),
    ] {
        let mut b = GgufBuilder::new();
        b.kv_str("general.architecture", "inkling2");
        b.kv_u32("inkling2.block_count", np);
        b.kv_u32("inkling2.embedding_length", emb);
        b.kv_u32("inkling2.expert_count", nexp);
        b.kv_u32("inkling2.attention.key_length", hd);
        b.kv_u32("inkling2.attention.head_count", nh);
        b.kv_u32("inkling2.attention.head_count_kv", nkv);
        b.kv_u32("inkling2.expert_feed_forward_length", 32);
        b.kv_u32("inkling2.expert_used_count", neu);
        let swa = vec![true; np as usize];
        b.kv_bool_arr("inkling2.attention.sliding_window_pattern", &swa);
        b.kv_f32("inkling2.attention.qk_clip", 4.0);
        b.kv_u32("inkling2.attn_res.block_size", bsz);
        b.kv_u32("inkling2.shortconv.l_cache", lcache);
        let raw = b.finish();
        let gguf = GgufFile::parse(&raw).expect("parse bad inkling2 meta");
        assert!(Inkling2Model::load(&gguf, "inkling2".into(), "bad".into(), 64).is_err());
        probes += 1;
    }

    // 3c. Runtime boundary & randomized adversarial probes across both models (600+ total)
    let raw_q4 = build_full_qwen4exp_gguf(0xAD7E_5A01, false);
    let gguf_q4 = GgufFile::parse(&raw_q4).expect("parse q4");
    let q4 = Qwen4ExpModel::load(&gguf_q4, "qwen4exp".into(), "adv".into(), 16).expect("load q4");
    let mut q4_state = Qwen4ExpState::new(&q4.config);
    let mut q4_logits = vec![0.0f32; q4.config.vocab_size];
    let mut q4_scratch = Qwen4MoeScratch::new(q4.config.embed_dim, q4.config.ff_exp, 4);
    let mut q4_gscratch = Qwen4GroupedMoeScratch::new(q4.config.embed_dim, q4.config.ff_exp, 4);

    let raw_ink = build_synthetic_inkling2_gguf(0xAD7E_5A02, true);
    let gguf_ink = GgufFile::parse(&raw_ink).expect("parse ink");
    let ink =
        Inkling2Model::load(&gguf_ink, "inkling2_loop".into(), "adv".into(), 16).expect("load ink");
    let mut ink_state = Inkling2State::new(&ink.config);

    // Cancel checks
    assert_eq!(
        q4.forward_token(0, &mut q4_state, &CancelRunner, false, &mut []),
        Err(CANCELLED_ERR)
    );
    assert_eq!(
        ink.forward_batch(&[0], &mut ink_state, &CancelRunner, LogitsMode::None, false),
        Err(CANCELLED_ERR)
    );
    probes += 2;

    // Short logits buffer & missing MTP
    assert!(
        q4.forward_token(0, &mut q4_state, &SerialRunner, true, &mut [0.0; 4])
            .is_err()
    );
    assert!(
        q4.mtp_step_hidden(0, &[], 0, &mut q4_state, &SerialRunner, None)
            .is_err()
    );
    probes += 2;

    // Context window full & oversized batch checks
    q4_state.pos = q4.config.max_seq_len;
    assert!(
        q4.forward_token(0, &mut q4_state, &SerialRunner, false, &mut q4_logits)
            .is_err()
    );
    q4_state.reset();

    assert!(
        ink.forward_batch(&[], &mut ink_state, &SerialRunner, LogitsMode::Last, false)
            .is_ok()
    );
    let too_many = vec![0u32; INKLING2_MAX_BATCH + 1];
    assert!(
        ink.forward_batch(
            &too_many,
            &mut ink_state,
            &SerialRunner,
            LogitsMode::None,
            false
        )
        .is_err()
    );
    let too_many_spec = vec![0u32; INKLING2_MAX_SPEC_BATCH + 1];
    assert!(
        ink.forward_batch(
            &too_many_spec,
            &mut ink_state,
            &SerialRunner,
            LogitsMode::None,
            true
        )
        .is_err()
    );
    ink_state.pos = ink.config.max_seq_len;
    assert!(
        ink.forward_batch(&[0], &mut ink_state, &SerialRunner, LogitsMode::Last, false)
            .is_err()
    );
    ink_state.reset();
    probes += 6;

    // 600 randomized edge/boundary probes on MoE, rollback, out-of-range tokens, and slice bounds
    let mut rng = Lcg(0xBAD0_C0DE_0042);
    let cur = vec![0.1f32; q4.config.embed_dim];
    let mut out = vec![0.0f32; q4.config.embed_dim];
    let batch_cur = vec![0.1f32; 8 * q4.config.embed_dim];
    let mut batch_out = vec![0.0f32; 8 * q4.config.embed_dim];
    for i in 0..600usize {
        match i % 6 {
            0 => {
                // k = 0 and mismatched/short slices
                out.fill(9.0);
                q4.eval_routed_experts(0, &cur, &[], &[], &mut out, &SerialRunner, &mut q4_scratch);
                assert!(out.iter().all(|&v| v == 0.0));
                q4.eval_routed_experts(
                    99,
                    &cur,
                    &[0],
                    &[1.0],
                    &mut out,
                    &SerialRunner,
                    &mut q4_scratch,
                );
                q4.eval_routed_experts(
                    0,
                    &cur[..4],
                    &[0],
                    &[1.0],
                    &mut out,
                    &SerialRunner,
                    &mut q4_scratch,
                );
            }
            1 => {
                // Grouped MoE edge cases: b_tok = 0, b_tok > 8, empty/mismatched slices, bad layer
                q4.eval_routed_experts_grouped(
                    0,
                    &batch_cur,
                    0,
                    &[0],
                    &[1],
                    &[[1.0; 8]],
                    &mut batch_out,
                    &SerialRunner,
                    &mut q4_gscratch,
                );
                q4.eval_routed_experts_grouped(
                    0,
                    &batch_cur,
                    12,
                    &[],
                    &[],
                    &[],
                    &mut batch_out,
                    &SerialRunner,
                    &mut q4_gscratch,
                );
                q4.eval_routed_experts_grouped(
                    99,
                    &batch_cur,
                    2,
                    &[0],
                    &[3],
                    &[[0.5; 8]],
                    &mut batch_out,
                    &SerialRunner,
                    &mut q4_gscratch,
                );
                q4.eval_routed_experts_grouped(
                    0,
                    &batch_cur[..8],
                    2,
                    &[0],
                    &[3],
                    &[[0.5; 8]],
                    &mut batch_out,
                    &SerialRunner,
                    &mut q4_gscratch,
                );
            }
            2 => {
                // Out-of-range token ID clamping on both models
                let wild_tok = rng.next_u32() | 0x8000_0000;
                q4_state.reset();
                q4.forward_token(wild_tok, &mut q4_state, &SerialRunner, true, &mut q4_logits)
                    .expect("clamped q4 token");
                assert!(q4_logits.iter().all(|v| v.is_finite()));
            }
            3 => {
                // Out-of-range rollback indices (never panic)
                let bad_step = INKLING2_MAX_SPEC_BATCH + (rng.next_u32() as usize % 32);
                ink_state.rollback_to_batch_step(bad_step, 999);
                ink_state.rollback_to_batch_step(usize::MAX, usize::MAX);
            }
            4 => {
                // restore_idx_pool_acc with short/empty/oversized slices
                q4_state.restore_idx_pool_acc(&[]);
                q4_state.restore_idx_pool_acc(&[0.5; 4]);
                q4_state.restore_idx_pool_acc(&[0.25; 512]);
            }
            _ => {
                // Out-of-range token ID on Inkling-2
                let wild_tok = rng.next_u32() | 0x8000_0000;
                ink_state.reset();
                ink.forward_batch(
                    &[wild_tok],
                    &mut ink_state,
                    &SerialRunner,
                    LogitsMode::Last,
                    false,
                )
                .expect("clamped ink token");
                assert!(
                    ink_state
                        .logits_for(0, ink.config.vocab_size_unpadded)
                        .iter()
                        .all(|v| v.is_finite())
                );
            }
        }
        probes += 1;
    }
    assert!(
        probes >= 600,
        "expected >= 600 adversarial probes, ran {probes}"
    );
}

// ---------------------------------------------------------------------------
// 4. Steady-state zero-allocation canary: (0, 0) allocs/bytes on hot ops
// ---------------------------------------------------------------------------

#[test]
fn steady_state_zero_alloc_canary() {
    assert_alloc_canary_active();

    // 4a. Qwen4Exp full pipeline (DeltaNet + PLE + QSA sparse + MoE + shared + MTP)
    let raw_q4 = build_full_qwen4exp_gguf(0x0000_A110_C001, true);
    let gguf_q4 = GgufFile::parse(&raw_q4).expect("parse q4");
    let q4 = Qwen4ExpModel::load(&gguf_q4, "qwen4exp".into(), "zero".into(), 32).expect("load q4");
    let mut q4_state = Qwen4ExpState::new(&q4.config);
    let mut mtp_state = Qwen4ExpState::new_mtp(&q4.config);
    let mut q4_logits = vec![0.0f32; q4.config.vocab_size];
    let mut mtp_cur = vec![0.0f32; q4.config.embed_dim];
    let mut moe_scratch = Qwen4MoeScratch::new(q4.config.embed_dim, q4.config.ff_exp, 4);
    let mut gmoe_scratch = Qwen4GroupedMoeScratch::new(q4.config.embed_dim, q4.config.ff_exp, 4);
    let moe_in = vec![0.25f32; 8 * q4.config.embed_dim];
    let mut moe_out = vec![0.0f32; 8 * q4.config.embed_dim];

    // Warm up once before measuring.
    q4.forward_token(1, &mut q4_state, &SerialRunner, true, &mut q4_logits)
        .expect("warm q4");
    let warm_res = q4_state.res_hc().to_vec();
    q4_state.reset();

    let (q4_allocs, q4_bytes, ()) = measure_thread_allocs(|| {
        for step in 0..14u32 {
            q4.forward_token(
                step % (q4.config.vocab_size as u32),
                &mut q4_state,
                &SerialRunner,
                step == 13,
                &mut q4_logits,
            )
            .expect("q4 hot");
        }
        for p in 0..4usize {
            q4.mtp_step_hidden(
                p as u32,
                &warm_res,
                p,
                &mut mtp_state,
                &SerialRunner,
                Some(&mut mtp_cur),
            )
            .expect("mtp hot");
        }
        let eids = [0usize, 2, 5, 7];
        let wts = [0.35f32, 0.25, 0.25, 0.15];
        for k in 0..=4usize {
            for _ in 0..16 {
                q4.eval_routed_experts(
                    0,
                    &moe_in[..q4.config.embed_dim],
                    &eids[..k],
                    &wts[..k],
                    &mut moe_out[..q4.config.embed_dim],
                    &SerialRunner,
                    &mut moe_scratch,
                );
            }
        }
        let masks = [0b0101_0101u32, 0b1010_1010, 0b0011_1100, 0b1111_0000];
        let mw = [[0.25f32; 8]; 4];
        for b_tok in [1usize, 4, 8] {
            for _ in 0..8 {
                moe_out[..b_tok * q4.config.embed_dim].fill(0.0);
                q4.eval_routed_experts_grouped(
                    0,
                    &moe_in[..b_tok * q4.config.embed_dim],
                    b_tok,
                    &eids,
                    &masks,
                    &mw,
                    &mut moe_out[..b_tok * q4.config.embed_dim],
                    &SerialRunner,
                    &mut gmoe_scratch,
                );
            }
        }
    });
    assert_eq!(
        (q4_allocs, q4_bytes),
        (0, 0),
        "qwen4exp steady-state hot path allocated: ({q4_allocs}, {q4_bytes})"
    );

    // 4b. Inkling-2-Loop full pipeline (decode + Last b=16 + All+rollback + all 4 LoopCD modes)
    let raw_ink = build_synthetic_inkling2_gguf(0x0000_A110_C002, true);
    let gguf_ink = GgufFile::parse(&raw_ink).expect("parse ink");
    let ink = Inkling2Model::load(&gguf_ink, "inkling2_loop".into(), "zero".into(), 64)
        .expect("load ink");
    let mut ink_state = Inkling2State::new(&ink.config);
    let batch16: [u32; 16] = core::array::from_fn(|i| (i as u32 * 3 + 1) % 40);
    let spec6: [u32; 6] = [2, 7, 13, 19, 23, 29];

    let (ink_allocs, ink_bytes, ()) = measure_thread_allocs(|| {
        for mode in [
            LoopCdMode::Off,
            LoopCdMode::hidden_default(),
            LoopCdMode::logits_fixed_default(),
            LoopCdMode::logits_adaptive_default(),
        ] {
            ink_state.reset();
            ink_state.loopcd_mode = mode;
            ink.forward_batch(
                &batch16,
                &mut ink_state,
                &SerialRunner,
                LogitsMode::Last,
                false,
            )
            .expect("ink b16");
            ink.forward_batch(&[5], &mut ink_state, &SerialRunner, LogitsMode::Last, false)
                .expect("ink b1");
            let base = ink_state.pos;
            ink.forward_batch(&spec6, &mut ink_state, &SerialRunner, LogitsMode::All, true)
                .expect("ink spec6");
            ink_state.rollback_to_batch_step(2, base + 3);
            ink.forward_batch(&[9], &mut ink_state, &SerialRunner, LogitsMode::Last, false)
                .expect("ink post-rb");
        }
    });
    assert_eq!(
        (ink_allocs, ink_bytes),
        (0, 0),
        "inkling2 steady-state hot path allocated: ({ink_allocs}, {ink_bytes})"
    );
}

// ---------------------------------------------------------------------------
// 5. Paired ABAB microbenchmarks (optimized vs pre-optimization baselines)
// ---------------------------------------------------------------------------

fn run_abab<A, B>(
    name: &str,
    iters: usize,
    mut baseline: A,
    mut optimized: B,
    tol: f32,
) -> (f64, f64, f64)
where
    A: FnMut(usize) -> f64,
    B: FnMut(usize) -> f64,
{
    let mut base_times = [0.0f64; 3];
    let mut opt_times = [0.0f64; 3];
    let mut ck_base = 0.0f64;
    let mut ck_opt = 0.0f64;

    // 3 paired ABAB rounds (A-B, B-A, A-B) after 1 warmup call each.
    let _ = std::hint::black_box(baseline(0));
    let _ = std::hint::black_box(optimized(0));
    for round in 0..3 {
        if round % 2 == 0 {
            let t0 = Instant::now();
            let mut acc = 0.0f64;
            for i in 0..iters {
                acc += baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);

            let t1 = Instant::now();
            let mut acc = 0.0f64;
            for i in 0..iters {
                acc += optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);
        } else {
            let t1 = Instant::now();
            let mut acc = 0.0f64;
            for i in 0..iters {
                acc += optimized(i);
            }
            opt_times[round] = t1.elapsed().as_nanos() as f64 / iters as f64;
            ck_opt = std::hint::black_box(acc);

            let t0 = Instant::now();
            let mut acc = 0.0f64;
            for i in 0..iters {
                acc += baseline(i);
            }
            base_times[round] = t0.elapsed().as_nanos() as f64 / iters as f64;
            ck_base = std::hint::black_box(acc);
        }
    }

    assert!(
        ck_base.is_finite() && ck_base.abs() > 1e-9,
        "{name}: zero/nan baseline checksum"
    );
    assert!(
        ck_opt.is_finite() && ck_opt.abs() > 1e-9,
        "{name}: zero/nan opt checksum"
    );
    let rel_err = ((ck_base - ck_opt).abs() / ck_base.abs().max(1.0)) as f32;
    assert!(
        rel_err <= tol,
        "{name}: checksum mismatch base={ck_base} opt={ck_opt} rel_err={rel_err} tol={tol}"
    );

    base_times.sort_by(|a, b| a.total_cmp(b));
    opt_times.sort_by(|a, b| a.total_cmp(b));
    let med_base = base_times[1];
    let med_opt = opt_times[1];
    let speedup = med_base / med_opt.max(1e-9);
    println!(
        "[ABAB] {name:<34} base={med_base:9.1} ns/op | opt={med_opt:9.1} ns/op | speedup={speedup:5.2}x | ck={ck_opt:.6}"
    );
    (med_base, med_opt, speedup)
}

#[test]
fn abab_release_hotpath_benchmarks() {
    let caps = SimdCaps::detect();
    let mut rng = Lcg(0xBEEF_CAFE_2026);

    // Benchmark 1: Qwen4 RoPE table precomputation (build_rope_tables_recurrence vs naive f64_sin_cos)
    {
        let ctx_len = 2048usize;
        let rope_dim = 128usize;
        let half = rope_dim / 2;
        let mut cos_b = vec![0.0f32; ctx_len * half];
        let mut sin_b = vec![0.0f32; ctx_len * half];
        let mut cos_o = vec![0.0f32; ctx_len * half];
        let mut sin_o = vec![0.0f32; ctx_len * half];
        let base_freq = 10_000_000.0f32;

        run_abab(
            "qwen4_rope_init_2048x128",
            4,
            |iter| {
                let mut inv = vec![0.0f64; half];
                for (i, slot) in inv.iter_mut().enumerate() {
                    *slot = 1.0 / f64_pow(base_freq as f64, (2 * i) as f64 / rope_dim as f64);
                }
                for pos in 0..ctx_len {
                    let pf = pos as f64;
                    let row = pos * half;
                    for (i, &w) in inv.iter().enumerate() {
                        let (s, c) = f64_sin_cos(pf * w);
                        sin_b[row + i] = s as f32;
                        cos_b[row + i] = c as f32;
                    }
                }
                let idx = (iter * 97 + 13) % (ctx_len * half);
                (cos_b[idx] + sin_b[idx] + cos_b[ctx_len * half - 1]) as f64
            },
            |iter| {
                build_rope_tables_recurrence(&mut cos_o, &mut sin_o, ctx_len, rope_dim, base_freq);
                let idx = (iter * 97 + 13) % (ctx_len * half);
                (cos_o[idx] + sin_o[idx] + cos_o[ctx_len * half - 1]) as f64
            },
            1e-5,
        );
    }

    // Benchmark 2: Qwen4 DeltaNet fused recurrence (1-dot + 1-RMW fused vs 4-pass scalar)
    {
        let sd = 128usize;
        let n_heads = 8usize;
        let scale = 1.0 / f32_sqrt(sd as f32);
        let init_mat: Vec<f32> = (0..n_heads * sd * sd)
            .map(|_| rng.next_f32() * 0.2)
            .collect();
        let q_all: Vec<f32> = (0..n_heads * sd).map(|_| rng.next_f32() * 0.5).collect();
        let k_all: Vec<f32> = (0..n_heads * sd).map(|_| rng.next_f32() * 0.5).collect();
        let v_all: Vec<f32> = (0..n_heads * sd).map(|_| rng.next_f32() * 0.5).collect();
        let z_all: Vec<f32> = (0..n_heads * sd).map(|_| rng.next_f32() * 1.5).collect();
        let norm_w: Vec<f32> = (0..sd).map(|_| 0.9 + rng.next_f32() * 0.2).collect();
        let mut mat_b = init_mat.clone();
        let mut mat_o = init_mat.clone();
        let mut out_b = vec![0.0f32; n_heads * sd];
        let mut out_o = vec![0.0f32; n_heads * sd];
        let dec = 0.92f32;
        let bv = 0.35f32;

        run_abab(
            "qwen4_deltanet_fused_8x128",
            40,
            |iter| {
                mat_b.copy_from_slice(&init_mat);
                for h in 0..n_heads {
                    let qh = &q_all[h * sd..(h + 1) * sd];
                    let kh = &k_all[h * sd..(h + 1) * sd];
                    let vh = &v_all[h * sd..(h + 1) * sd];
                    let zh = &z_all[h * sd..(h + 1) * sd];
                    let mat = &mut mat_b[h * sd * sd..(h + 1) * sd * sd];
                    let oh = &mut out_b[h * sd..(h + 1) * sd];
                    for j in 0..sd {
                        let row = &mut mat[j * sd..(j + 1) * sd];
                        for v in row.iter_mut() {
                            *v *= dec;
                        }
                        let pred = dot_f32_vec(row, kh, caps);
                        let d = (vh[j] - pred) * bv;
                        for i in 0..sd {
                            row[i] += d * kh[i];
                        }
                        oh[j] = dot_f32_vec(row, qh, caps) * scale;
                    }
                    let mut ss = 0.0f32;
                    for &v in oh.iter() {
                        ss += v * v;
                    }
                    let inv = 1.0 / f32_sqrt(ss / sd as f32 + 1e-6);
                    for i in 0..sd {
                        oh[i] = oh[i] * inv * norm_w[i] * sigmoid(zh[i]);
                    }
                }
                let idx = (iter * 17) % out_b.len();
                (out_b[idx] + out_b[(idx + 31) % out_b.len()]) as f64
            },
            |iter| {
                mat_o.copy_from_slice(&init_mat);
                for h in 0..n_heads {
                    let qh = &q_all[h * sd..(h + 1) * sd];
                    let kh = &k_all[h * sd..(h + 1) * sd];
                    let vh = &v_all[h * sd..(h + 1) * sd];
                    let zh = &z_all[h * sd..(h + 1) * sd];
                    let mat = &mut mat_o[h * sd * sd..(h + 1) * sd * sd];
                    let oh = &mut out_o[h * sd..(h + 1) * sd];
                    for j in 0..sd {
                        let row = &mut mat[j * sd..(j + 1) * sd];
                        let pred = dot_f32_vec(row, kh, caps) * dec;
                        let d = (vh[j] - pred) * bv;
                        for (r, &k) in row.iter_mut().zip(kh) {
                            *r = *r * dec + d * k;
                        }
                        oh[j] = dot_f32_vec(row, qh, caps) * scale;
                    }
                    rms_norm_in_place(oh, &norm_w, 1e-6, caps);
                    sigmoid_mul_in_place(oh, zh, caps);
                }
                let idx = (iter * 17) % out_o.len();
                (out_o[idx] + out_o[(idx + 31) % out_o.len()]) as f64
            },
            1e-4,
        );
    }

    // Benchmark 3: Qwen4 QSA 4-head grouped GQA attention vs per-head scalar
    {
        let nh = 16usize;
        let nkv = 2usize;
        let kv_group = nh / nkv;
        let hd = 128usize;
        let seq_len = 256usize;
        let kv_dim = nkv * hd;
        let attn_scale = 1.0 / f32_sqrt(hd as f32);

        let k_f32: Vec<f32> = (0..seq_len * kv_dim)
            .map(|_| rng.next_f32() * 0.6)
            .collect();
        let v_f32: Vec<f32> = (0..seq_len * kv_dim)
            .map(|_| rng.next_f32() * 0.6)
            .collect();
        let mut k_f16 = vec![0u16; seq_len * kv_dim];
        let mut v_f16 = vec![0u16; seq_len * kv_dim];
        f32_to_f16_slice(&k_f32, &mut k_f16, caps);
        f32_to_f16_slice(&v_f32, &mut v_f16, caps);
        let q_buf: Vec<f32> = (0..nh * hd).map(|_| rng.next_f32() * 0.6).collect();
        let gate_buf: Vec<f32> = (0..nh * hd).map(|_| rng.next_f32() * 1.5).collect();
        let mut sc_b = vec![0.0f32; nh * seq_len];
        let mut sc_o = vec![0.0f32; nh * seq_len];
        let mut out_b = vec![0.0f32; nh * hd];
        let mut out_o = vec![0.0f32; nh * hd];

        run_abab(
            "qwen4_qsa_gqa4_16h_seq256",
            30,
            |iter| {
                for h in 0..nh {
                    let qh = &q_buf[h * hd..(h + 1) * hd];
                    let kvh_off = (h / kv_group) * hd;
                    let sc = &mut sc_b[h * seq_len..(h + 1) * seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let kh = &k_f16[t * kv_dim + kvh_off..t * kv_dim + kvh_off + hd];
                        let s = dot_f16_vec(kh, qh, caps) * attn_scale;
                        sc[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for v in sc.iter_mut() {
                        let e = f32_exp(*v - max_s);
                        *v = e;
                        sum_e += e;
                    }
                    let inv_e = 1.0 / sum_e;
                    let oh = &mut out_b[h * hd..(h + 1) * hd];
                    oh.fill(0.0);
                    for t in 0..seq_len {
                        let vh = &v_f16[t * kv_dim + kvh_off..t * kv_dim + kvh_off + hd];
                        axpy_f16_vec(oh, vh, sc[t] * inv_e, caps);
                    }
                    let gh = &gate_buf[h * hd..(h + 1) * hd];
                    for i in 0..hd {
                        oh[i] *= sigmoid(gh[i]);
                    }
                }
                let idx = (iter * 29) % out_b.len();
                (out_b[idx] + out_b[(idx + 73) % out_b.len()]) as f64
            },
            |iter| {
                out_o.fill(0.0);
                for kv_h in 0..nkv {
                    let kvh_off = kv_h * hd;
                    for sub in 0..(kv_group / 4) {
                        let h_start = kv_h * kv_group + sub * 4;
                        let q_group = [
                            &q_buf[h_start * hd..(h_start + 1) * hd],
                            &q_buf[(h_start + 1) * hd..(h_start + 2) * hd],
                            &q_buf[(h_start + 2) * hd..(h_start + 3) * hd],
                            &q_buf[(h_start + 3) * hd..(h_start + 4) * hd],
                        ];
                        let sc_span = &mut sc_o[h_start * seq_len..(h_start + 4) * seq_len];
                        let (s0, rest) = sc_span.split_at_mut(seq_len);
                        let (s1, rest) = rest.split_at_mut(seq_len);
                        let (s2, s3) = rest.split_at_mut(seq_len);
                        let mut sc_group = [s0, s1, s2, s3];
                        for t in 0..seq_len {
                            let kh = &k_f16[t * kv_dim + kvh_off..t * kv_dim + kvh_off + hd];
                            let mut dots = [0.0f32; 4];
                            dot_f16_vec_group4(kh, &q_group, &mut dots, caps);
                            for g in 0..4 {
                                sc_group[g][t] = dots[g] * attn_scale;
                            }
                        }
                        for sc in sc_group.iter_mut() {
                            softmax_in_place(sc, caps);
                        }
                        let out_span = &mut out_o[h_start * hd..(h_start + 4) * hd];
                        let (o0, rest) = out_span.split_at_mut(hd);
                        let (o1, rest) = rest.split_at_mut(hd);
                        let (o2, o3) = rest.split_at_mut(hd);
                        let mut out_group = [o0, o1, o2, o3];
                        for t in 0..seq_len {
                            let w = [
                                sc_group[0][t],
                                sc_group[1][t],
                                sc_group[2][t],
                                sc_group[3][t],
                            ];
                            if w[0] != 0.0 || w[1] != 0.0 || w[2] != 0.0 || w[3] != 0.0 {
                                let vh = &v_f16[t * kv_dim + kvh_off..t * kv_dim + kvh_off + hd];
                                axpy_f16_vec_group4(&mut out_group, vh, &w, caps);
                            }
                        }
                        for (g, out_h) in out_group.iter_mut().enumerate() {
                            let h = h_start + g;
                            sigmoid_mul_in_place(out_h, &gate_buf[h * hd..(h + 1) * hd], caps);
                        }
                    }
                }
                let idx = (iter * 29) % out_o.len();
                (out_o[idx] + out_o[(idx + 73) % out_o.len()]) as f64
            },
            1e-4,
        );
    }

    // Benchmark 4: Qwen4 HC stream norm + sigmoid mix (vectorized vs scalar)
    {
        let hc = 4usize;
        let embed = 2048usize;
        let hc_dim = hc * embed;
        let inv_hc = 1.0 / hc as f32;
        let res_hc: Vec<f32> = (0..hc_dim).map(|_| rng.next_f32()).collect();
        let norm_w: Vec<f32> = (0..hc_dim).map(|_| 0.9 + rng.next_f32() * 0.2).collect();
        let gate: Vec<f32> = (0..hc_dim).map(|_| rng.next_f32() * 2.0).collect();
        let mut xn_b = vec![0.0f32; hc_dim];
        let mut xn_o = vec![0.0f32; hc_dim];
        let mut mixed_b = vec![0.0f32; embed];
        let mut mixed_o = vec![0.0f32; embed];

        run_abab(
            "qwen4_hc_mix_4x2048",
            400,
            |iter| {
                for s in 0..hc {
                    let off = s * embed;
                    let x = &res_hc[off..off + embed];
                    let w = &norm_w[off..off + embed];
                    let dst = &mut xn_b[off..off + embed];
                    let mut ss = 0.0f32;
                    for &v in x {
                        ss += v * v;
                    }
                    let sc = 1.0 / f32_sqrt(ss / embed as f32 + 1e-6);
                    for i in 0..embed {
                        dst[i] = x[i] * sc * w[i];
                    }
                }
                mixed_b.fill(0.0);
                for s in 0..hc {
                    let off = s * embed;
                    for i in 0..embed {
                        mixed_b[i] += xn_b[off + i] * sigmoid(gate[off + i]);
                    }
                }
                for v in &mut mixed_b {
                    *v *= inv_hc;
                }
                let idx = (iter * 13) % embed;
                (mixed_b[idx] + mixed_b[(idx + 101) % embed]) as f64
            },
            |iter| {
                for s in 0..hc {
                    let off = s * embed;
                    rms_norm_slice(
                        &res_hc[off..off + embed],
                        &norm_w[off..off + embed],
                        1e-6,
                        &mut xn_o[off..off + embed],
                        caps,
                    );
                }
                sigmoid_mul_in_place(&mut xn_o, &gate, caps);
                mixed_o.copy_from_slice(&xn_o[..embed]);
                for s in 1..hc {
                    add_in_place(&mut mixed_o, &xn_o[s * embed..(s + 1) * embed], caps);
                }
                scale_in_place(&mut mixed_o, inv_hc, caps);
                let idx = (iter * 13) % embed;
                (mixed_o[idx] + mixed_o[(idx + 101) % embed]) as f64
            },
            1e-4,
        );
    }

    // Benchmark 5: Inkling-2 output head `LogitsMode::Last` at b=32 (single-token range vs full batch)
    {
        let b = 32usize;
        let n_blocks = 4usize;
        let embed = 1024usize;
        let stride = b * embed;
        let blocks: Vec<f32> = (0..n_blocks * stride).map(|_| rng.next_f32()).collect();
        let cur: Vec<f32> = (0..stride).map(|_| rng.next_f32()).collect();
        let query: Vec<f32> = (0..embed).map(|_| rng.next_f32()).collect();
        let mut norm_buf_b = vec![0.0f32; (n_blocks + 1) * embed];
        let mut norm_buf_o = vec![0.0f32; (n_blocks + 1) * embed];
        let mut out_full = vec![0.0f32; stride];
        let mut out_tail_b = vec![0.0f32; embed];
        let mut out_tail_o = vec![0.0f32; embed];
        let inv_sqrt_d = 1.0 / f32_sqrt(embed as f32);

        run_abab(
            "inkling2_output_head_last_b32",
            100,
            |iter| {
                let mut scores = [0.0f32; 9];
                for t in 0..b {
                    for bi in 0..n_blocks {
                        let off = bi * stride + t * embed;
                        rms_norm_unit_into(
                            &blocks[off..off + embed],
                            1e-6,
                            &mut norm_buf_b[bi * embed..(bi + 1) * embed],
                            caps,
                        );
                    }
                    rms_norm_unit_into(
                        &cur[t * embed..(t + 1) * embed],
                        1e-6,
                        &mut norm_buf_b[n_blocks * embed..(n_blocks + 1) * embed],
                        caps,
                    );
                    for s in 0..=n_blocks {
                        scores[s] =
                            dot_f32_vec(&norm_buf_b[s * embed..(s + 1) * embed], &query, caps)
                                * inv_sqrt_d;
                    }
                    softmax_in_place(&mut scores[..=n_blocks], caps);
                    let dst = &mut out_full[t * embed..(t + 1) * embed];
                    dst.fill(0.0);
                    for s in 0..=n_blocks {
                        cranos_llm::math::axpy_f32_slice(
                            dst,
                            &norm_buf_b[s * embed..(s + 1) * embed],
                            scores[s],
                            caps,
                        );
                    }
                }
                out_tail_b.copy_from_slice(&out_full[(b - 1) * embed..b * embed]);
                let idx = (iter * 19) % embed;
                (out_tail_b[idx] + out_tail_b[(idx + 77) % embed]) as f64
            },
            |iter| {
                let t = b - 1;
                let mut scores = [0.0f32; 9];
                for bi in 0..n_blocks {
                    let off = bi * stride + t * embed;
                    rms_norm_unit_into(
                        &blocks[off..off + embed],
                        1e-6,
                        &mut norm_buf_o[bi * embed..(bi + 1) * embed],
                        caps,
                    );
                }
                rms_norm_unit_into(
                    &cur[t * embed..(t + 1) * embed],
                    1e-6,
                    &mut norm_buf_o[n_blocks * embed..(n_blocks + 1) * embed],
                    caps,
                );
                for s in 0..=n_blocks {
                    scores[s] = dot_f32_vec(&norm_buf_o[s * embed..(s + 1) * embed], &query, caps)
                        * inv_sqrt_d;
                }
                softmax_in_place(&mut scores[..=n_blocks], caps);
                out_tail_o.copy_from_slice(&norm_buf_o[..embed]);
                scale_in_place(&mut out_tail_o, scores[0], caps);
                for s in 1..=n_blocks {
                    if scores[s] != 0.0 {
                        cranos_llm::math::axpy_f32_slice(
                            &mut out_tail_o,
                            &norm_buf_o[s * embed..(s + 1) * embed],
                            scores[s],
                            caps,
                        );
                    }
                }
                let idx = (iter * 19) % embed;
                (out_tail_o[idx] + out_tail_o[(idx + 77) % embed]) as f64
            },
            1e-6,
        );
    }

    // Benchmark 6: Inkling-2 LoopCD-Logits Adaptive softmax margin (chunked vectorized vs scalar f32_exp)
    {
        let vocab = 32_768usize;
        let logits: Vec<f32> = (0..vocab).map(|_| rng.next_f32() * 14.0 - 4.0).collect();
        let mut max1 = f32::NEG_INFINITY;
        for &v in &logits {
            if v > max1 {
                max1 = v;
            }
        }
        let mut chunk = [0.0f32; 256];

        run_abab(
            "inkling2_loopcd_adaptive_32k",
            120,
            |iter| {
                let mut sum_exp = 0.0f64;
                for &val in &logits {
                    sum_exp += f32_exp(val - max1) as f64;
                }
                1.0 / sum_exp + (iter as f64 * 1e-12)
            },
            |iter| {
                let mut sum_exp = 0.0f64;
                let mut off = 0usize;
                while off < vocab {
                    let len = (vocab - off).min(chunk.len());
                    chunk[..len].copy_from_slice(&logits[off..off + len]);
                    sum_exp += exp_sub_sum_in_place(&mut chunk[..len], max1, caps) as f64;
                    off += len;
                }
                1.0 / sum_exp + (iter as f64 * 1e-12)
            },
            1e-5,
        );
    }

    // Benchmark 7: Qwen4 DeltaNet causal conv1d (d_conv=4) + vectorized SiLU over 8192 channels
    {
        let conv_dim = 8192usize;
        let init_qkv: Vec<f32> = (0..conv_dim).map(|_| rng.next_f32() * 1.5).collect();
        let init_hist: Vec<f32> = (0..conv_dim * 3).map(|_| rng.next_f32() * 0.5).collect();
        let cw: Vec<f32> = (0..conv_dim * 4).map(|_| rng.next_f32() * 0.4).collect();
        let mut hist_b = init_hist.clone();
        let mut hist_o = init_hist.clone();
        let mut qkv_o = init_qkv.clone();
        let mut out_b = vec![0.0f32; conv_dim];
        let mut out_o = vec![0.0f32; conv_dim];

        run_abab(
            "qwen4_deltanet_conv4_silu_8192",
            200,
            |iter| {
                hist_b.copy_from_slice(&init_hist);
                for ch in 0..conv_dim {
                    let x = init_qkv[ch];
                    let sb = ch * 3;
                    let wb = ch * 4;
                    let mut sum = 0.0f32;
                    for k in 0..3 {
                        sum += hist_b[sb + k] * cw[wb + k];
                    }
                    sum += x * cw[wb + 3];
                    for k in 0..2 {
                        hist_b[sb + k] = hist_b[sb + k + 1];
                    }
                    hist_b[sb + 2] = x;
                    out_b[ch] = silu(sum);
                }
                let idx = (iter * 37) % conv_dim;
                (out_b[idx] + out_b[(idx + 113) % conv_dim]) as f64
            },
            |iter| {
                hist_o.copy_from_slice(&init_hist);
                qkv_o.copy_from_slice(&init_qkv);
                let (s_chunks, _) = hist_o.as_chunks_mut::<3>();
                let (w_chunks, _) = cw.as_chunks::<4>();
                for (((qkv_v, out_v), sc), wc) in
                    qkv_o.iter_mut().zip(&mut out_o).zip(s_chunks).zip(w_chunks)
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
                sigmoid_mul_in_place(&mut out_o, &qkv_o, caps);
                let idx = (iter * 37) % conv_dim;
                (out_o[idx] + out_o[(idx + 113) % conv_dim]) as f64
            },
            1e-4,
        );
    }
}
