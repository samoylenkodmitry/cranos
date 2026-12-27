use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hint::black_box;
use std::time::Instant;

use cranos_llm::dflash2::{DFlash2DraftQuery, DFlash2Model};
use cranos_llm::gguf::{GgmlType, GgufFile};
use cranos_llm::inkling2::{
    INKLING2_MAX_SPEC_BATCH, Inkling2Model, Inkling2State, LogitsMode, LoopCdMode,
};
use cranos_llm::model::{CANCELLED_ERR, ParallelRunner, Sampler, SerialRunner};
use cranos_llm::quant::SimdCaps;
use cranos_llm::qwen4exp::{Qwen4ExpModel, Qwen4ExpState};
use cranos_llm::tokenizer::{EncodeScratch, Tokenizer, Utf8StreamDecoder};

// ---------------------------------------------------------------------------
// Pure thread-local allocation counter (race-free under `--test-threads=8`)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ =
                    THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        out
    }
}

fn measure_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    TRACK_ALLOCS.with(|t| t.set(false));
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    let out = f();
    TRACK_ALLOCS.with(|t| t.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    (count, bytes, out)
}

fn assert_alloc_canary_active() {
    let (n, bytes, boxed) = measure_thread_allocs(|| black_box(Box::new([0x5Au8; 64])));
    black_box(&boxed);
    assert!(
        n >= 1 && bytes >= 64,
        "thread-local allocation canary failed: ({n}, {bytes})"
    );
}

#[inline]
fn fnv_rot(acc: u64, val: u64) -> u64 {
    (acc ^ val)
        .rotate_left(7)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

// ---------------------------------------------------------------------------
// Deterministic RNG, thread-pool runners, and GGUF synthetic builder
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
        ((self.next_u32() >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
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

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut self.meta, v);
        self.meta_count += 1;
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&4u32.to_le_bytes());
        self.meta.extend_from_slice(&v.to_le_bytes());
        self.meta_count += 1;
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&6u32.to_le_bytes());
        self.meta.extend_from_slice(&v.to_le_bytes());
        self.meta_count += 1;
    }

    fn kv_bool(&mut self, k: &str, v: bool) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&7u32.to_le_bytes());
        self.meta.push(u8::from(v));
        self.meta_count += 1;
    }

    fn kv_str_arr(&mut self, k: &str, vals: &[String]) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&8u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_str(&mut self.meta, s);
        }
        self.meta_count += 1;
    }

    fn kv_i32_arr(&mut self, k: &str, vals: &[i32]) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&5u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.meta.extend_from_slice(&v.to_le_bytes());
        }
        self.meta_count += 1;
    }

    fn kv_u32_arr(&mut self, k: &str, vals: &[u32]) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&4u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.meta.extend_from_slice(&v.to_le_bytes());
        }
        self.meta_count += 1;
    }

    fn kv_u64_arr(&mut self, k: &str, vals: &[u64]) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&10u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.meta.extend_from_slice(&v.to_le_bytes());
        }
        self.meta_count += 1;
    }

    fn kv_bool_arr(&mut self, k: &str, vals: &[bool]) {
        Self::push_str(&mut self.meta, k);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&7u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            self.meta.push(u8::from(b));
        }
        self.meta_count += 1;
    }

    fn add_f32_tensor(&mut self, name: &str, dims: &[usize], rng: &mut Lcg, scale: f32, bias: f32) {
        let total: usize = dims.iter().product();
        let mut raw = Vec::with_capacity(total * 4);
        for _ in 0..total {
            raw.extend_from_slice(&(bias + rng.next_f32() * scale).to_le_bytes());
        }
        self.add_raw_tensor(name, dims, GgmlType::F32, &raw);
    }

    fn add_q8_0_tensor(&mut self, name: &str, dims: &[usize], rng: &mut Lcg) {
        let cols = dims[0];
        let rows: usize = dims[1..].iter().product::<usize>().max(1);
        let nb = (cols / 32) * rows;
        let mut raw = Vec::with_capacity(nb * 34);
        let d_f16: u16 = 0x2900;
        for _ in 0..nb {
            raw.extend_from_slice(&d_f16.to_le_bytes());
            for _ in 0..32 {
                raw.push(((rng.next_u32() % 25) as i8 - 12) as u8);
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
        Self::push_str(&mut self.info, name);
        self.info
            .extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            self.info.extend_from_slice(&(d as u64).to_le_bytes());
        }
        self.info.extend_from_slice(&(ty as u32).to_le_bytes());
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

fn gpt2_byte_to_char() -> [char; 256] {
    let mut b2c = ['\0'; 256];
    let mut is_direct = [false; 256];
    is_direct[33..=126].fill(true);
    is_direct[161..=172].fill(true);
    is_direct[174..=255].fill(true);
    let mut next_cp = 256u32;
    for (b, &direct) in is_direct.iter().enumerate() {
        let cp = if direct {
            b as u32
        } else {
            let v = next_cp;
            next_cp += 1;
            v
        };
        b2c[b] = char::from_u32(cp).unwrap_or('?');
    }
    b2c
}

fn build_synth_tokenizer_gguf(pre: &str, vocab_extra: usize) -> Vec<u8> {
    let b2c = gpt2_byte_to_char();
    let mut tokens = Vec::with_capacity(512 + vocab_extra);
    let mut types = Vec::with_capacity(512 + vocab_extra);
    let mut merges = Vec::new();
    for ch in b2c {
        let mut s = String::new();
        s.push(ch);
        tokens.push(s);
        types.push(1i32);
    }
    let mut add_merge = |a: &str, b: &str| {
        let merged = format!("{a}{b}");
        if !tokens.iter().any(|t| t == &merged) {
            tokens.push(merged);
            types.push(1);
        }
        merges.push(format!("{a} {b}"));
    };
    add_merge("a", "a");
    add_merge("aa", "aa");
    add_merge("aaaa", "aaaa");
    add_merge("aaaaaaaa", "aaaaaaaa");
    add_merge("b", "b");
    add_merge("bb", "bb");
    add_merge("bbbb", "bbbb");
    add_merge("a", "b");
    add_merge("c", "d");
    add_merge("ab", "cd");
    add_merge("f", "u");
    add_merge("fu", "n");
    add_merge("fun", "c");
    add_merge("func", "t");
    add_merge("funct", "i");
    add_merge("functi", "o");
    add_merge("functio", "n");
    add_merge("\u{0120}", "f");
    add_merge("\u{0120}f", "u");
    add_merge("\u{0120}fu", "n");
    add_merge("\u{0120}fun", "c");
    add_merge("\u{0120}func", "t");
    add_merge("\u{0120}funct", "i");
    add_merge("\u{0120}functi", "o");
    add_merge("\u{0120}functio", "n");
    add_merge("t", "h");
    add_merge("th", "e");
    add_merge("\u{0120}", "t");
    add_merge("\u{0120}t", "h");
    add_merge("\u{0120}th", "e");
    add_merge("c", "o");
    add_merge("co", "m");
    add_merge("com", "p");
    add_merge("comp", "u");
    add_merge("compu", "t");
    add_merge("comput", "e");

    // 68-byte ignore_merges single-chunk alphabetic token (> 64 bytes, <= 128 bytes stack limit)
    let long_sp = format!(
        "{}{}",
        b2c[b' ' as usize], "verylongwordpayloadforignoremergesstackverificationpaddingpaddingpad"
    );
    tokens.push(long_sp);
    types.push(1);

    for sp in [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ] {
        tokens.push(String::from(sp));
        types.push(3);
    }
    for i in 0..vocab_extra {
        tokens.push(format!("v_{i:04}"));
        types.push(1);
    }

    let mut b = GgufBuilder::new();
    b.kv_str("tokenizer.ggml.pre", pre);
    b.kv_str_arr("tokenizer.ggml.tokens", &tokens);
    b.kv_str_arr("tokenizer.ggml.merges", &merges);
    b.kv_i32_arr("tokenizer.ggml.token_type", &types);
    b.kv_bool("tokenizer.ggml.add_bos_token", false);
    b.kv_u32("tokenizer.ggml.eos_token_id", (tokens.len() - 1) as u32);
    b.finish()
}

fn build_dflash2_gguf(vocab: usize, rank: usize, top_k: usize) -> Vec<u8> {
    let mut rng = Lcg(0xDF00_7777);
    let n_layers = 2usize;
    let dim = 64usize;
    let ff = 64usize;
    let mut b = GgufBuilder::new();
    b.kv_str("general.architecture", "dflash");
    b.kv_u32("dflash.block_count", n_layers as u32);
    b.kv_u32("dflash.embedding_length", dim as u32);
    b.kv_u32("dflash.feed_forward_length", ff as u32);
    b.kv_u32("dflash.attention.head_count", 4);
    b.kv_u32("dflash.attention.head_count_kv", 2);
    b.kv_u32("dflash.attention.key_length", 16);
    b.kv_u32("dflash.rope.dimension_count", 16);
    b.kv_u32("dflash.selector_rank", rank as u32);
    b.kv_u32("dflash.selector_top_k", top_k as u32);
    b.kv_bool("dflash.attention.causal", true);
    b.kv_u32_arr("dflash.target_layers", &[8, 16, 24, 32, 36]);

    b.add_q8_0_tensor("selector_hidden.weight", &[dim, rank], &mut rng);
    b.add_q8_0_tensor("selector_predecessor.weight", &[rank, vocab], &mut rng);
    b.add_q8_0_tensor("selector_successor.weight", &[rank, vocab], &mut rng);
    b.add_q8_0_tensor("fc.weight", &[dim, dim], &mut rng);
    b.add_f32_tensor("enc.output_norm.weight", &[dim], &mut rng, 0.1, 1.0);
    b.add_f32_tensor("output_norm.weight", &[dim], &mut rng, 0.1, 1.0);
    for il in 0..n_layers {
        b.add_f32_tensor(
            &format!("blk.{il}.attn_norm.weight"),
            &[dim],
            &mut rng,
            0.1,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{il}.attn_conv_base"),
            &[4 * dim],
            &mut rng,
            0.1,
            0.0,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.attn_conv_proj.weight"),
            &[dim, dim],
            &mut rng,
        );
        b.add_q8_0_tensor(&format!("blk.{il}.attn_q.weight"), &[dim, dim], &mut rng);
        b.add_q8_0_tensor(&format!("blk.{il}.attn_k.weight"), &[dim, dim], &mut rng);
        b.add_q8_0_tensor(&format!("blk.{il}.attn_v.weight"), &[dim, dim], &mut rng);
        b.add_q8_0_tensor(
            &format!("blk.{il}.attn_output.weight"),
            &[dim, dim],
            &mut rng,
        );
        b.add_f32_tensor(
            &format!("blk.{il}.attn_q_norm.weight"),
            &[16],
            &mut rng,
            0.1,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{il}.attn_k_norm.weight"),
            &[16],
            &mut rng,
            0.1,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{il}.ffn_norm.weight"),
            &[dim],
            &mut rng,
            0.1,
            1.0,
        );
        b.add_f32_tensor(
            &format!("blk.{il}.ffn_conv_base"),
            &[4 * dim],
            &mut rng,
            0.1,
            0.0,
        );
        b.add_q8_0_tensor(
            &format!("blk.{il}.ffn_conv_proj.weight"),
            &[dim, dim],
            &mut rng,
        );
        b.add_q8_0_tensor(&format!("blk.{il}.ffn_gate.weight"), &[dim, ff], &mut rng);
        b.add_q8_0_tensor(&format!("blk.{il}.ffn_up.weight"), &[dim, ff], &mut rng);
        b.add_q8_0_tensor(&format!("blk.{il}.ffn_down.weight"), &[ff, dim], &mut rng);
    }
    b.finish()
}

fn build_qwen4exp_full_gguf(seed: u64, with_mtp: bool) -> Vec<u8> {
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
    b.kv_str("general.name", "hotpath-qwen4exp");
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

    let add_hc = |b: &mut GgufBuilder, rng: &mut Lcg, prefix: &str, fused: bool| {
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
        add_hc(&mut b, &mut rng, &format!("blk.{il}.hc_attn"), il != 1);
        add_hc(&mut b, &mut rng, &format!("blk.{il}.hc_ffn"), il != 1);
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

fn build_inkling2_loop_gguf(seed: u64, ctrl_q8: bool) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut b = GgufBuilder::new();
    let arch = "inkling2_loop";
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
    let gate_rank = 32usize;
    let is_swa = [true, false, true, false];

    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "hotpath-inkling2-loop");
    b.kv_u32("inkling2_loop.block_count", n_phys as u32);
    b.kv_u32("inkling2_loop.embedding_length", embed as u32);
    b.kv_u32("inkling2_loop.expert_count", n_expert as u32);
    b.kv_u32("inkling2_loop.attention.key_length", head_dim as u32);
    b.kv_u32("inkling2_loop.attention.head_count", n_head as u32);
    b.kv_u32("inkling2_loop.attention.head_count_kv", n_kv as u32);
    b.kv_u32("inkling2_loop.expert_feed_forward_length", n_ff as u32);
    b.kv_u32("inkling2_loop.expert_used_count", n_used as u32);
    b.kv_bool_arr("inkling2_loop.attention.sliding_window_pattern", &is_swa);
    b.kv_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_f32("inkling2_loop.attention.qk_clip", 4.0);
    b.kv_u32("inkling2_loop.attn_res.block_size", 2);
    b.kv_u32("inkling2_loop.shortconv.l_cache", n_conv as u32);
    b.kv_u32("inkling2_loop.attention.relative_length", n_rel as u32);
    b.kv_u32("inkling2_loop.attention.relative_extent", n_rel_ext as u32);
    b.kv_f32("inkling2_loop.attention.relative_clip", 4.0);
    b.kv_u32("inkling2_loop.attention.log_scale_floor", 8);
    b.kv_f32("inkling2_loop.attention.log_scale_alpha", 0.15);
    b.kv_u32("inkling2_loop.attention.sliding_window", n_swa as u32);
    b.kv_f32("inkling2_loop.activation.situ_beta", 2.0);
    b.kv_f32("inkling2_loop.activation.situ_linear_beta", 2.0);
    b.kv_f32("inkling2_loop.expert_weights_scale", 1.0);
    b.kv_f32("inkling2_loop.final_logit_softcapping", 30.0);
    b.kv_u32("inkling2_loop.vocab_size", vocab_padded as u32);
    b.kv_u32("inkling2_loop.vocab_size_unpadded", vocab_unpadded as u32);
    b.kv_u32("inkling2_loop.context_length", 64);
    b.kv_u32("inkling2_loop.loop.start", 1);
    b.kv_u32("inkling2_loop.loop.end", 3);
    b.kv_u32("inkling2_loop.loop.count", 3);
    b.kv_u32("inkling2_loop.loop.gate_rank", gate_rank as u32);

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

    for il in 1..3 {
        b.add_f32_tensor(
            &format!("blk.{il}.loop_msg_query.weight"),
            &[embed, 4],
            &mut rng,
            0.15,
            0.0,
        );
        for cname in ["q", "k", "v", "ffn"] {
            if ctrl_q8 {
                b.add_q8_0_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                    &[embed * 2, gate_rank],
                    &mut rng,
                );
                b.add_q8_0_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                    &[gate_rank, embed],
                    &mut rng,
                );
                b.add_q8_0_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                    &[gate_rank, embed],
                    &mut rng,
                );
            } else {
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

fn ref_sample_readonly_naive(
    logits: &[f32],
    recent_tokens: &[u32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,
    rng_seed: u64,
) -> u32 {
    let mut s = Sampler::chat(rng_seed);
    s.temperature = temp;
    s.top_k = top_k;
    s.top_p = top_p;
    s.repeat_penalty = repeat_penalty;
    let mut buf = logits.to_vec();
    s.sample(&mut buf, recent_tokens)
}

// ---------------------------------------------------------------------------
// 1. Parity tests covering every module & prefix-preserving append JSON helpers
// ---------------------------------------------------------------------------

#[test]
fn parity_dflash2_gguf_json_append_and_errors() {
    let bytes = build_dflash2_gguf(64, 64, 8);
    let gguf = GgufFile::parse(&bytes).expect("parse dflash2 gguf");
    let df = DFlash2Model::from_gguf(&gguf).expect("load dflash2 model");

    // Prefix preservation: append_summary_json_into MUST keep prefix intact
    let mut df_app = String::from("{\"prefix\":1,\"cfg\":");
    df.config.append_summary_json_into(&mut df_app);
    df_app.push('}');
    let mut df_only = String::new();
    df.config.write_summary_json_into(&mut df_only);
    assert_eq!(df_app, format!("{{\"prefix\":1,\"cfg\":{df_only}}}"));

    let mut gg_app = String::from("{\"prefix\":2,\"hdr\":");
    gguf.append_summary_json_into(&mut gg_app);
    gg_app.push('}');
    let mut gg_only = String::new();
    gguf.write_summary_json_into(&mut gg_only);
    assert_eq!(gg_app, format!("{{\"prefix\":2,\"hdr\":{gg_only}}}"));

    // GgufFile new zero-alloc arch accessors
    assert_eq!(gguf.get_arch_u64("dflash", "block_count"), Some(2));
    assert_eq!(gguf.get_arch_bool("dflash", "attention.causal"), Some(true));
    let mut layers_out = Vec::with_capacity(8);
    assert!(gguf.read_arch_u32_or_array_into("dflash", "target_layers", 5, &mut layers_out));
    assert_eq!(layers_out, &[8, 16, 24, 32, 36]);

    // Verify exact error strings without alloc::format!
    let mut wrong_arch = GgufBuilder::new();
    wrong_arch.kv_str("general.architecture", "qwen3");
    let wa_bytes = wrong_arch.finish();
    let wa_gg = GgufFile::parse(&wa_bytes).unwrap();
    let Err(e_arch) = DFlash2Model::from_gguf(&wa_gg) else {
        panic!("expected wrong arch err");
    };
    assert_eq!(e_arch, "expected dflash GGUF, got 'qwen3'");

    // Misaligned F32 error exact match
    let mut shifted = vec![0x00u8];
    shifted.extend_from_slice(&bytes);
    let sh_gg = GgufFile::parse(&shifted[1..]).unwrap();
    let Err(e_align) = DFlash2Model::from_gguf(&sh_gg) else {
        panic!("expected misaligned err");
    };
    assert!(e_align.starts_with("dflash2: misaligned F32 tensor '"));

    // Corrupt block_count & missing tensor error exact matches (zero alloc::format!)
    let mut bad_blocks = GgufBuilder::new();
    bad_blocks.kv_str("general.architecture", "dflash");
    bad_blocks.kv_u32("dflash.block_count", 1);
    bad_blocks.kv_u32_arr("dflash.target_layers", &[0]);
    bad_blocks.add_q8_0_tensor("dummy_0", &[32], &mut Lcg(1));
    let bb_bytes = bad_blocks.finish();
    let bb_gg = GgufFile::parse(&bb_bytes).unwrap();
    let Err(e_blk) = DFlash2Model::from_gguf(&bb_gg) else {
        panic!("expected block_count err");
    };
    assert_eq!(e_blk, "dflash2: block_count 1 exceeds GGUF tensor count 1");

    let mut bad_layer = GgufBuilder::new();
    bad_layer.kv_str("general.architecture", "dflash");
    bad_layer.kv_u32("dflash.block_count", 1);
    bad_layer.kv_u32_arr("dflash.target_layers", &[0]);
    for k in 0..16usize {
        bad_layer.add_q8_0_tensor(&format!("dummy_{k}"), &[32], &mut Lcg(1));
    }
    let bl_bytes = bad_layer.finish();
    let bl_gg = GgufFile::parse(&bl_bytes).unwrap();
    let Err(e_miss) = DFlash2Model::from_gguf(&bl_gg) else {
        panic!("expected missing err");
    };
    assert_eq!(e_miss, "dflash2: missing tensor 'selector_hidden.weight'");

    let mut miss_blk_t = GgufBuilder::new();
    let mut mr = Lcg(9);
    miss_blk_t.kv_str("general.architecture", "dflash");
    miss_blk_t.kv_u32("dflash.block_count", 1);
    miss_blk_t.kv_u32_arr("dflash.target_layers", &[0]);
    miss_blk_t.add_q8_0_tensor("selector_hidden.weight", &[32, 32], &mut mr);
    miss_blk_t.add_q8_0_tensor("selector_predecessor.weight", &[32, 32], &mut mr);
    miss_blk_t.add_q8_0_tensor("selector_successor.weight", &[32, 32], &mut mr);
    miss_blk_t.add_q8_0_tensor("fc.weight", &[32, 32], &mut mr);
    miss_blk_t.add_f32_tensor("enc.output_norm.weight", &[32], &mut mr, 0.1, 1.0);
    miss_blk_t.add_f32_tensor("output_norm.weight", &[32], &mut mr, 0.1, 1.0);
    for k in 0..10usize {
        miss_blk_t.add_q8_0_tensor(&format!("pad_{k}"), &[32], &mut mr);
    }
    let mb_bytes = miss_blk_t.finish();
    let mb_gg = GgufFile::parse(&mb_bytes).unwrap();
    let Err(e_blk_t) = DFlash2Model::from_gguf(&mb_gg) else {
        panic!("expected blk tensor err");
    };
    assert_eq!(e_blk_t, "dflash2: missing tensor 'blk.0.attn_norm.weight'");

    // DFlash2 selector parity
    let q = DFlash2DraftQuery {
        anchor_token: 3,
        n_draft: 5,
        cand_ids: &(0..40u32).map(|i| i % 64).collect::<Vec<_>>(),
        cand_unary: &(0..40).map(|i| (i as f32) * 0.1).collect::<Vec<_>>(),
        gates: &(0..5 * 64)
            .map(|i| ((i % 7) as f32) * 0.2)
            .collect::<Vec<_>>(),
        p_min: 0.1,
    };
    let mut out_vec = Vec::new();
    df.select_greedy_draft(
        3,
        q.n_draft,
        q.cand_ids,
        q.cand_unary,
        q.gates,
        q.p_min,
        &mut out_vec,
    );
    let mut out_slice = [0u32; 8];
    let n = df.select_greedy_draft_into(&q, &mut out_slice);
    assert_eq!(&out_slice[..n], out_vec.as_slice());
}

#[test]
fn parity_tokenizer_ascii_fast_and_stack_bpe() {
    // Verify ASCII whitespace helper covers the exact same bytes 0..128 as char::is_whitespace
    for b in 0..128u8 {
        let is_ascii_ws = b == b' ' || (0x09..=0x0D).contains(&b);
        assert_eq!(is_ascii_ws, (b as char).is_whitespace(), "byte={b}");
    }

    for pre in ["qwen4", "inkling2", "minicpm5", "gpt-4o", "llama"] {
        let bytes = build_synth_tokenizer_gguf(pre, 256);
        let gg = GgufFile::parse(&bytes).expect("parse tok");
        let tok = Tokenizer::from_gguf(&gg).expect("load tok");
        let mut scratch = EncodeScratch::new();
        let mut round_dec = Utf8StreamDecoder::default();
        let mut byte_buf = Vec::with_capacity(128);
        let mut decoded = String::new();

        // Mix <32B, 32..=95B (new stack BPE band!), 65..=128B ignore_merges, >=96B (heap),
        // contractions ('s/'re/'ve/'ll/'d/'m/'t), ASCII, Cyrillic, CJK, emoji, whitespace/newlines
        let corpus = [
            "",
            " ",
            "a",
            "function compute the aaaaaaaa",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", // 60B
            "functionfunctionfunctionfunctionfunctionfunctionfunctionfunc", // 60B non-trivial
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", // 74B
            " verylongwordpayloadforignoremergesstackverificationpaddingpaddingpad", // 68B single ignore_merges token
            "don't you're we've I'm they'll he'd can't 'S 'RE 'VE\r\n\n\t   123456!@#\n",
            "<|im_start|>user\nfn compute_foo_bar_baz() { let a = \"Привет мир 🚀\"; }\n<|im_end|>",
            &"abababababababab".repeat(9), // 144B (>= 96B heap BinaryHeap verification)
        ];

        for &text in &corpus {
            let mut got_into = Vec::new();
            tok.encode_into(text, &mut got_into);
            let mut got_scratch = Vec::new();
            tok.encode_with_scratch(text, &mut got_scratch, &mut scratch);
            assert_eq!(
                got_into, got_scratch,
                "encode mismatch pre={pre} text={text:?}"
            );
            assert_eq!(tok.encode(text), got_into);

            if !text.contains("<|im_") {
                decoded.clear();
                round_dec.clear();
                tok.decode_tokens_into(&got_into, &mut byte_buf, &mut round_dec, &mut decoded);
                assert_eq!(decoded, text, "decode roundtrip mismatch pre={pre}");
            }
        }

        // Tool result delta parity
        let td_alloc = tok.encode_tool_result_delta(tok.im_end_id, "calc", "{\"r\":9}", false);
        let mut td_into = Vec::new();
        tok.encode_tool_result_delta_into(
            tok.im_end_id,
            "calc",
            "{\"r\":9}",
            false,
            &mut td_into,
            &mut scratch,
        );
        assert_eq!(td_alloc, td_into);
    }
}

#[test]
fn parity_sampler_readonly_edge_cases() {
    let mut rng = Lcg(0x5A39_1E01);
    let mut logits = vec![0.0f32; 2_055];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = rng.next_f32() * 9.0;
        if i % 313 == 0 {
            *v = f32::NAN;
        }
    }
    // Find current max index and inject exact ties and penalized cases
    let recent_hits = [17u32, 500, 17, 2001, 2054, 999_999];
    for make_argmax_penalized in [false, true] {
        let mut case_logits = logits.clone();
        if make_argmax_penalized {
            case_logits[17] = 18.0;
            case_logits[500] = 17.5;
            case_logits[88] = 16.0;
        } else {
            case_logits[42] = 18.0;
            case_logits[1042] = 18.0; // tie after 42
            case_logits[17] = 17.5;
        }
        for &(temp, top_k, top_p, rep) in &[
            (0.0f32, 1usize, 1.0f32, 1.0f32),
            (0.0, 1, 1.0, 1.25),
            (0.0, 40, 0.9, 1.8),
            (0.6, 1, 0.9, 1.3),
            (0.7, 32, 0.92, 1.2),
            (0.85, 64, 0.95, 1.5),
            (0.5, 16, 0.8, f32::INFINITY),
        ] {
            let seed = 0x1234_ABCD_0001u64;
            let mut s = Sampler::chat(seed);
            s.temperature = temp;
            s.top_k = top_k;
            s.top_p = top_p;
            s.repeat_penalty = rep;
            let got = s.sample_readonly(&case_logits, &recent_hits);
            let want = ref_sample_readonly_naive(
                &case_logits,
                &recent_hits,
                temp,
                top_k,
                top_p,
                rep,
                seed,
            );
            assert_eq!(
                got, want,
                "sample_readonly mismatch arg_pen={make_argmax_penalized} temp={temp} k={top_k} rep={rep}"
            );
        }
    }

    // Degenerate boundary vectors
    for special in [
        vec![f32::NEG_INFINITY; 32],
        vec![f32::NAN; 32],
        vec![-0.0, 0.0, -0.0, f32::NAN],
        vec![10.0, 10.0, 9.0, 8.0],
    ] {
        for rep in [1.0f32, 1.25, f32::INFINITY] {
            let seed = 777;
            let mut s = Sampler::chat(seed);
            s.temperature = 0.0;
            s.repeat_penalty = rep;
            let got = s.sample_readonly(&special, &[0, 1]);
            let want = ref_sample_readonly_naive(&special, &[0, 1], 0.0, 40, 0.92, rep, seed);
            assert_eq!(got, want, "degenerate greedy mismatch rep={rep}");
        }
    }
}

#[test]
fn parity_qwen4exp_and_inkling2_batched_controllers() {
    let par = ThreadPoolRunner(4);

    // 1. Qwen4Exp full pipeline (sparse QSA indexer > 8 pools + batched MTP across 4 HC streams)
    let raw_q4 = build_qwen4exp_full_gguf(0x0040_BEEF_1111, true);
    let gg_q4 = GgufFile::parse(&raw_q4).expect("parse q4");
    let q4 = Qwen4ExpModel::load(&gg_q4, "qwen4exp".into(), "test".into(), 64).expect("load q4");
    let mut s_ser = Qwen4ExpState::new(&q4.config);
    let mut s_par = Qwen4ExpState::new(&q4.config);
    let mut l_ser = vec![0.0f32; q4.config.vocab_size];
    let mut l_par = vec![0.0f32; q4.config.vocab_size];
    for step in 0..16u32 {
        let tok = (step * 5 + 1) % (q4.config.vocab_size as u32);
        let want = step == 15;
        q4.forward_token(tok, &mut s_ser, &SerialRunner, want, &mut l_ser)
            .expect("q4 ser");
        q4.forward_token(tok, &mut s_par, &par, want, &mut l_par)
            .expect("q4 par");
    }
    let max_q4 = l_ser
        .iter()
        .zip(&l_par)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_q4 < 1e-4, "qwen4exp serial vs parallel diff={max_q4}");

    // MTP step parity across 4 HC streams
    let mut mtp_ser = Qwen4ExpState::new_mtp(&q4.config);
    let mut mtp_par = Qwen4ExpState::new_mtp(&q4.config);
    let mut cur_ser = vec![0.0f32; q4.config.embed_dim];
    let mut cur_par = vec![0.0f32; q4.config.embed_dim];
    let prev_res = s_ser.res_hc().to_vec();
    for p in 0..12usize {
        let tok = (p as u32 * 3 + 2) % (q4.config.vocab_size as u32);
        let prev = if p == 0 {
            prev_res.as_slice()
        } else {
            mtp_ser.res_hc()
        }
        .to_vec();
        q4.mtp_step_hidden(
            tok,
            &prev,
            p,
            &mut mtp_ser,
            &SerialRunner,
            Some(&mut cur_ser),
        )
        .expect("mtp ser");
        q4.mtp_step_hidden(tok, &prev, p, &mut mtp_par, &par, Some(&mut cur_par))
            .expect("mtp par");
        let md = cur_ser
            .iter()
            .zip(&cur_par)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(md < 1e-4, "mtp step {p} serial vs parallel diff={md}");
    }

    // 2. Inkling2_loop batched controller parity (`F32` AND `Q8_0` controllers across b=1 vs b=6 vs b=16, 1w & 4w)
    for ctrl_q8 in [false, true] {
        let raw_ink = build_inkling2_loop_gguf(0x494E_4B00 + u64::from(ctrl_q8), ctrl_q8);
        let gg_ink = GgufFile::parse(&raw_ink).expect("parse ink");
        let ink = Inkling2Model::load(&gg_ink, "inkling2_loop".into(), "loop".into(), 64)
            .expect("load ink");
        let vocab = ink.config.vocab_size_unpadded;
        let seq: [u32; 16] = core::array::from_fn(|i| ((i * 7 + 3) % vocab) as u32);

        for mode in [LoopCdMode::Off, LoopCdMode::logits_adaptive_default()] {
            let mut st_single = Inkling2State::new(&ink.config);
            let mut st_batch = Inkling2State::new(&ink.config);
            let mut st_par = Inkling2State::new(&ink.config);
            st_single.loopcd_mode = mode;
            st_batch.loopcd_mode = mode;
            st_par.loopcd_mode = mode;
            for (i, &t) in seq.iter().enumerate() {
                ink.forward_batch(
                    &[t],
                    &mut st_single,
                    &SerialRunner,
                    if i == 15 {
                        LogitsMode::Last
                    } else {
                        LogitsMode::None
                    },
                    false,
                )
                .expect("ink single");
            }
            ink.forward_batch(&seq, &mut st_batch, &SerialRunner, LogitsMode::Last, false)
                .expect("ink batch");
            ink.forward_batch(&seq, &mut st_par, &par, LogitsMode::Last, false)
                .expect("ink batch par");

            let d1 = st_single
                .logits_for(0, vocab)
                .iter()
                .zip(st_batch.logits_for(15, vocab))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let d2 = st_batch
                .logits_for(15, vocab)
                .iter()
                .zip(st_par.logits_for(15, vocab))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                d1 < 1e-4,
                "ctrl_q8={ctrl_q8} {mode:?} single vs batch16 diff={d1}"
            );
            assert!(d2 < 1e-4, "ctrl_q8={ctrl_q8} {mode:?} ser vs par diff={d2}");
        }
    }
}

#[test]
fn adversarial_probes_fail_closed_zero_panics() {
    let mut probes = 0usize;

    // 1. Corrupt/truncated GGUF + DFlash2 (~200 probes)
    let df_bytes = build_dflash2_gguf(64, 64, 8);
    for len in (0..df_bytes.len().min(300)).step_by(2) {
        if let Ok(gg) = GgufFile::parse(&df_bytes[..len]) {
            let _ = DFlash2Model::from_gguf(&gg);
        }
        probes += 1;
    }

    // 2. Tokenizer short/medium/long/corrupt UTF-8 & OOB IDs (150 probes)
    let tok_bytes = build_synth_tokenizer_gguf("qwen4", 64);
    let gg_tok = GgufFile::parse(&tok_bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gg_tok).unwrap();
    let mut dec = Utf8StreamDecoder::default();
    let mut out_s = String::new();
    let mut ids = Vec::new();
    for i in 0..150usize {
        ids.clear();
        let word = "a".repeat((i % 130) + 1);
        tok.encode_into(&word, &mut ids);
        out_s.clear();
        dec.push_bytes_into(&[0xFF, 0xC0, (i as u8) | 0x80], &mut out_s);
        let _ = tok.decode_token_bytes_to_slice(u32::MAX - i as u32, &mut [0u8; 4]);
        probes += 1;
    }

    // 3. Sampler NaN / Inf / negative temp / bad repeat_penalty (100 probes)
    let mut sampler = Sampler::chat(11);
    for i in 0..100usize {
        sampler.temperature = [f32::NAN, -1.0, 0.0, 0.7, f32::INFINITY][i % 5];
        sampler.repeat_penalty = [0.5, 1.0, 1.25, f32::NAN, f32::INFINITY][i % 5];
        let v = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -0.0, 0.0, 1.5];
        let _ = sampler.sample_readonly(&v[..(i % v.len())], &[0, u32::MAX, 5]);
        probes += 1;
    }

    // 4. Qwen4Exp + Inkling2 runtime bounds, cancellation, OOB tokens (150 probes)
    let q4_bytes = build_qwen4exp_full_gguf(0xAA00, true);
    let gg_q4 = GgufFile::parse(&q4_bytes).unwrap();
    let q4 = Qwen4ExpModel::load(&gg_q4, "qwen4exp".into(), "adv".into(), 16).unwrap();
    let mut q4_st = Qwen4ExpState::new(&q4.config);
    let ink_bytes = build_inkling2_loop_gguf(0xBB00, false);
    let gg_ink = GgufFile::parse(&ink_bytes).unwrap();
    let ink = Inkling2Model::load(&gg_ink, "inkling2_loop".into(), "adv".into(), 16).unwrap();
    let mut ink_st = Inkling2State::new(&ink.config);

    assert_eq!(
        q4.forward_token(0, &mut q4_st, &CancelRunner, false, &mut []),
        Err(CANCELLED_ERR)
    );
    assert_eq!(
        ink.forward_batch(&[0], &mut ink_st, &CancelRunner, LogitsMode::None, false),
        Err(CANCELLED_ERR)
    );
    for i in 0..150usize {
        q4_st.reset();
        let _ = q4.forward_token(
            u32::MAX - i as u32,
            &mut q4_st,
            &SerialRunner,
            false,
            &mut [],
        );
        ink_st.reset();
        ink_st.rollback_to_batch_step(INKLING2_MAX_SPEC_BATCH + (i % 16), i);
        let _ = ink.forward_batch(
            &[u32::MAX - i as u32],
            &mut ink_st,
            &SerialRunner,
            LogitsMode::Last,
            false,
        );
        probes += 1;
    }
    assert!(
        probes >= 550,
        "expected >= 550 adversarial probes, got {probes}"
    );
}

#[test]
fn zero_alloc_canary_10000_steady_state_ops() {
    assert_alloc_canary_active();

    let df_bytes = build_dflash2_gguf(64, 64, 8);
    let df_gg = GgufFile::parse(&df_bytes).unwrap();
    let df = DFlash2Model::from_gguf(&df_gg).unwrap();

    let tok_bytes = build_synth_tokenizer_gguf("qwen4", 128);
    let tok_gg = GgufFile::parse(&tok_bytes).unwrap();
    let tok = Tokenizer::from_gguf(&tok_gg).unwrap();

    let mut json_buf = String::with_capacity(512);
    let mut tok_out = Vec::with_capacity(512);
    let mut scratch = EncodeScratch::new();
    let mut u32_tmp = Vec::with_capacity(16);
    let mut logits = vec![0.0f32; 512];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = ((i * 17) % 97) as f32 * 0.1;
    }
    let mut sampler = Sampler::chat(42);
    sampler.repeat_penalty = 1.25;
    let recent = [10u32, 20, 30, 40, 50];

    let q4_bytes = build_qwen4exp_full_gguf(0xCC01, true);
    let q4_gg = GgufFile::parse(&q4_bytes).unwrap();
    let q4 = Qwen4ExpModel::load(&q4_gg, "qwen4exp".into(), "z".into(), 32).unwrap();
    let mut q4_st = Qwen4ExpState::new(&q4.config);
    let mut mtp_st = Qwen4ExpState::new_mtp(&q4.config);
    let mut q4_logits = vec![0.0f32; q4.config.vocab_size];
    let mut mtp_cur = vec![0.0f32; q4.config.embed_dim];

    let ink_bytes = build_inkling2_loop_gguf(0xDD01, false);
    let ink_gg = GgufFile::parse(&ink_bytes).unwrap();
    let ink = Inkling2Model::load(&ink_gg, "inkling2_loop".into(), "z".into(), 64).unwrap();
    let mut ink_st = Inkling2State::new(&ink.config);

    // Warmup once
    tok.encode_with_scratch(
        "function compute very_long_word_payload_for_ignore_merges_heap_path_verification_12345",
        &mut tok_out,
        &mut scratch,
    );
    q4.forward_token(0, &mut q4_st, &SerialRunner, true, &mut q4_logits)
        .unwrap();
    let prev_res = q4_st.res_hc().to_vec();
    q4_st.reset();
    ink.forward_batch(
        &[1, 2, 3, 4, 5, 6],
        &mut ink_st,
        &SerialRunner,
        LogitsMode::All,
        true,
    )
    .unwrap();
    ink_st.reset();

    let medium_bpe = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"; // 44B stack BPE path!
    let long_im = " verylongwordpayloadforignoremergesstackverificationpaddingpaddingpad"; // 68B single chunk <= 128B stack ignore_merges!
    assert_eq!(
        tok.encode(long_im).len(),
        1,
        "expected 1 whole ignore_merges token"
    );

    let mut ops = 0usize;
    let (allocs, bytes, ()) = measure_thread_allocs(|| {
        for i in 0..2_500usize {
            json_buf.truncate(10);
            df.config.append_summary_json_into(&mut json_buf);
            df_gg.append_summary_json_into(&mut json_buf);
            let _ = df_gg.read_arch_u32_or_array_into("dflash", "target_layers", 5, &mut u32_tmp);

            tok_out.clear();
            tok.encode_into("function compute aaaa ", &mut tok_out);
            tok_out.clear();
            tok.encode_into(medium_bpe, &mut tok_out);
            tok_out.clear();
            tok.encode_into(long_im, &mut tok_out);

            let _ = black_box(sampler.sample_readonly(&logits, &recent));
            sampler.temperature = if (i & 1) == 0 { 0.0 } else { 0.7 };
            ops += 4;
        }
        // Run steady-state inference forward + MTP + Inkling2 batched spec/rollback
        for r in 0..20usize {
            q4_st.reset();
            for step in 0..14u32 {
                q4.forward_token(
                    (step + r as u32) % 32,
                    &mut q4_st,
                    &SerialRunner,
                    step == 13,
                    &mut q4_logits,
                )
                .unwrap();
                ops += 1;
            }
            for p in 0..4usize {
                q4.mtp_step_hidden(
                    p as u32,
                    &prev_res,
                    p,
                    &mut mtp_st,
                    &SerialRunner,
                    Some(&mut mtp_cur),
                )
                .unwrap();
                ops += 1;
            }
            ink_st.reset();
            ink.forward_batch(
                &[1, 2, 3, 4, 5, 6],
                &mut ink_st,
                &SerialRunner,
                LogitsMode::All,
                true,
            )
            .unwrap();
            ink_st.rollback_to_batch_step(2, 3);
            ink.forward_batch(&[7], &mut ink_st, &SerialRunner, LogitsMode::Last, false)
                .unwrap();
            ops += 3;
        }
    });
    assert!(
        ops >= 10_000,
        "expected >= 10,000 steady-state ops, ran {ops}"
    );
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot paths allocated: ({allocs}, {bytes})"
    );
}

// ---------------------------------------------------------------------------
// 4. Paired ABAB `--release` microbenchmarks (non-ignored!)
// ---------------------------------------------------------------------------

fn run_abab_u64<A, B>(name: &str, iters: usize, mut baseline: A, mut optimized: B)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    let rounds = if cfg!(debug_assertions) { 4 } else { 12 };
    let mut base_ns = Vec::with_capacity(rounds);
    let mut opt_ns = Vec::with_capacity(rounds);
    let mut ck_base = 0x1234_5678_9ABC_DEF0u64;
    let mut ck_opt = 0x1234_5678_9ABC_DEF0u64;

    let _ = black_box(baseline(0));
    let _ = black_box(optimized(0));

    for r in 0..rounds {
        if r % 2 == 0 {
            let t0 = Instant::now();
            let mut acc = 0x5555_5555_5555_5555u64;
            for i in 0..iters {
                acc = fnv_rot(acc, baseline(i));
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            ck_base = black_box(acc);

            let t1 = Instant::now();
            let mut acc = 0x5555_5555_5555_5555u64;
            for i in 0..iters {
                acc = fnv_rot(acc, optimized(i));
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            ck_opt = black_box(acc);
        } else {
            let t1 = Instant::now();
            let mut acc = 0x5555_5555_5555_5555u64;
            for i in 0..iters {
                acc = fnv_rot(acc, optimized(i));
            }
            opt_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            ck_opt = black_box(acc);

            let t0 = Instant::now();
            let mut acc = 0x5555_5555_5555_5555u64;
            for i in 0..iters {
                acc = fnv_rot(acc, baseline(i));
            }
            base_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            ck_base = black_box(acc);
        }
    }

    assert_ne!(ck_base, 0, "{name}: zero base checksum");
    assert_eq!(ck_base, ck_opt, "{name}: checksum mismatch");
    base_ns.sort_by(f64::total_cmp);
    opt_ns.sort_by(f64::total_cmp);
    let med_b = base_ns[rounds / 2];
    let med_o = opt_ns[rounds / 2];
    println!(
        "[ABAB] {name:<36} base={med_b:9.1} ns/op | opt={med_o:9.1} ns/op | speedup={:5.2}x | ck={ck_opt:#018x}",
        med_b / med_o.max(1e-9)
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let scale = if cfg!(debug_assertions) { 1 } else { 10 };

    // 1. Sampler::sample_readonly 8-wide SIMD-prefiltered vs naive elementwise penalty scan (vocab=32k)
    {
        let mut rng = Lcg(0x7777_8888);
        let vocab = 32_768usize;
        let mut logits = vec![0.0f32; vocab];
        for v in &mut logits {
            *v = rng.next_f32() * 6.0;
        }
        logits[1234] = 15.0;
        logits[9999] = 14.5;
        let recent: [u32; 32] = core::array::from_fn(|i| ((i * 71 + 5) % vocab) as u32);
        let mut sampler = Sampler::chat(42);
        sampler.temperature = 0.0;
        sampler.repeat_penalty = 1.25;

        let baseline_readonly = |logits: &[f32], rec: &[u32], pen: f32| -> u32 {
            let mut pen_ids = [u32::MAX; 64];
            let mut pen_vals = [0.0f32; 64];
            let mut n_pen = 0usize;
            let mut bloom = 0u64;
            for &tok in rec {
                let idx = tok as usize;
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
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                let tok = i as u32;
                let bit = 1u64 << (tok & 63);
                let mut v = raw;
                if (bloom & bit) != 0 {
                    for j in 0..n_pen {
                        if pen_ids[j] == tok {
                            v = pen_vals[j];
                            break;
                        }
                    }
                }
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            best_idx as u32
        };

        run_abab_u64(
            "sampler_readonly_greedy_reppen_32k",
            12 * scale,
            |_| baseline_readonly(&logits, &recent, 1.25) as u64,
            |_| sampler.sample_readonly(&logits, &recent) as u64,
        );
    }

    // 2. Tokenizer encode_into on 60B BPE chunks (heap Vec+BinaryHeap baseline vs 96B stack fast path)
    {
        let tok_bytes = build_synth_tokenizer_gguf("gpt-4o", 256);
        let gg = GgufFile::parse(&tok_bytes).unwrap();
        let tok = Tokenizer::from_gguf(&gg).unwrap();
        let text = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"; // 60 bytes
        let mut out_b = Vec::with_capacity(64);
        let mut out_o = Vec::with_capacity(64);
        let base_id = tok.encode("a")[0];
        let id_aa = tok.encode("aa")[0];
        let id_aaaa = tok.encode("aaaa")[0];
        let id_8a = tok.encode("aaaaaaaa")[0];
        let id_16a = tok.encode("aaaaaaaaaaaaaaaa")[0];
        let merge_pair = |l: u32, r: u32| -> Option<(u32, u32)> {
            if l == base_id && r == base_id {
                Some((0, id_aa))
            } else if l == id_aa && r == id_aa {
                Some((1, id_aaaa))
            } else if l == id_aaaa && r == id_aaaa {
                Some((2, id_8a))
            } else if l == id_8a && r == id_8a {
                Some((3, id_16a))
            } else {
                None
            }
        };
        let hash_slice = |xs: &[u32]| -> u64 {
            xs.iter()
                .fold(0x1357_2468_ABCD_EF01u64, |acc, &v| fnv_rot(acc, v as u64))
        };

        // Pre-verify identical tokens before timed loop
        let run_heap_ref = |dst: &mut Vec<u32>| {
            dst.clear();
            let n = text.len();
            let mut syms = vec![base_id; n];
            let mut prev: Vec<u32> = (0..n)
                .map(|i| if i == 0 { u32::MAX } else { (i - 1) as u32 })
                .collect();
            let mut next: Vec<u32> = (0..n)
                .map(|i| if i + 1 == n { u32::MAX } else { (i + 1) as u32 })
                .collect();
            let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
            for i in 0..(n - 1) {
                if let Some((rk, _)) = merge_pair(syms[i], syms[i + 1]) {
                    heap.push(Reverse((rk, i as u32)));
                }
            }
            while let Some(Reverse((rk, l))) = heap.pop() {
                let li = l as usize;
                let r = next[li];
                if syms[li] == u32::MAX || r == u32::MAX {
                    continue;
                }
                let ri = r as usize;
                if syms[ri] == u32::MAX {
                    continue;
                }
                let Some((cur_rk, merged)) = merge_pair(syms[li], syms[ri]) else {
                    continue;
                };
                if cur_rk != rk {
                    continue;
                }
                syms[li] = merged;
                syms[ri] = u32::MAX;
                let rr = next[ri];
                next[li] = rr;
                if rr != u32::MAX {
                    prev[rr as usize] = l;
                    if let Some((nrk, _)) = merge_pair(merged, syms[rr as usize]) {
                        heap.push(Reverse((nrk, l)));
                    }
                }
                let ll = prev[li];
                if ll != u32::MAX
                    && let Some((prk, _)) = merge_pair(syms[ll as usize], merged)
                {
                    heap.push(Reverse((prk, ll)));
                }
            }
            let mut cur = 0u32;
            while cur != u32::MAX {
                dst.push(syms[cur as usize]);
                cur = next[cur as usize];
            }
        };
        run_heap_ref(&mut out_b);
        tok.encode_into(text, &mut out_o);
        assert_eq!(out_b, out_o, "60B BPE stack vs heap token mismatch");

        run_abab_u64(
            "tok_bpe_encode_into_60b_stack",
            25 * scale,
            |_| {
                out_b.clear();
                // Pre-optimization path: fresh `encode` / heap BpeScratch vecs + BinaryHeap
                run_heap_ref(&mut out_b);
                hash_slice(&out_b)
            },
            |_| {
                out_o.clear();
                tok.encode_into(text, &mut out_o);
                hash_slice(&out_o)
            },
        );
    }

    // 3. Qwen4Exp sparse indexer index sorting vs O(1)-word bitset emission (n_pool=2048, top=512)
    {
        let n_pool = 2048usize;
        let top_pools = 512usize;
        let kpool = 4usize;
        let mut rng = Lcg(0x9000_0001);
        let orig_scores: Vec<(f32, usize)> =
            (0..n_pool).map(|b| (rng.next_f32() * 10.0, b)).collect();
        let mut sc_b = orig_scores.clone();
        let mut sc_o = orig_scores.clone();
        let mut toks_b = Vec::with_capacity(top_pools * kpool + 8);
        let mut toks_o = Vec::with_capacity(top_pools * kpool + 8);
        let mut bits = vec![0u64; n_pool.div_ceil(64)];

        run_abab_u64(
            "qwen4_sparse_idx_bitset_2048",
            40 * scale,
            |_| {
                sc_b.copy_from_slice(&orig_scores);
                sc_b.select_nth_unstable_by(top_pools, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                toks_b.clear();
                for &(_, b) in &sc_b[..top_pools] {
                    let bt = b * kpool;
                    for off in 0..kpool {
                        toks_b.push(bt + off);
                    }
                }
                toks_b.sort_unstable();
                toks_b
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (i, &v)| acc.wrapping_add(((i + 1) * v) as u64))
            },
            |_| {
                sc_o.copy_from_slice(&orig_scores);
                sc_o.select_nth_unstable_by(top_pools, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                bits.fill(0);
                for &(_, b) in &sc_o[..top_pools] {
                    bits[b >> 6] |= 1u64 << (b & 63);
                }
                toks_o.clear();
                for (wi, &word_ro) in bits.iter().enumerate() {
                    let mut w = word_ro;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        let bt = ((wi << 6) + bit) * kpool;
                        for off in 0..kpool {
                            toks_o.push(bt + off);
                        }
                    }
                }
                toks_o
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (i, &v)| acc.wrapping_add(((i + 1) * v) as u64))
            },
        );
    }

    // 4. Qwen4Exp MTP `eh_proj` across 4 HC streams (`ThreadPoolRunner(2)`: 4 barriers/reads vs 1 batched barrier + 2x4 F32)
    {
        let raw_q4 = build_qwen4exp_full_gguf(0x5555_1111, true);
        let gg_q4 = GgufFile::parse(&raw_q4).unwrap();
        let q4 = Qwen4ExpModel::load(&gg_q4, "qwen4exp".into(), "bench".into(), 32).unwrap();
        let mtp = q4.mtp.as_ref().unwrap();
        let dim = q4.config.embed_dim;
        let hc = q4.config.hc_count;
        let caps = SimdCaps::detect();
        let par2 = ThreadPoolRunner(2);
        let mut rng = Lcg(0xAA33);
        let cur: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
        let hx: Vec<f32> = (0..hc * dim).map(|_| rng.next_f32()).collect();
        let mut tmp_in = vec![0.0f32; 2 * dim];
        let mut buf_in = vec![0.0f32; hc * 2 * dim];
        for s in 0..hc {
            buf_in[s * 2 * dim..s * 2 * dim + dim].copy_from_slice(&cur);
            buf_in[s * 2 * dim + dim..(s + 1) * 2 * dim]
                .copy_from_slice(&hx[s * dim..(s + 1) * dim]);
        }
        let empty_q = cranos_llm::quant::QuantInput::with_max_dim(0);
        let mut out_b = vec![0.0f32; hc * dim];
        let mut out_o = vec![0.0f32; hc * dim];
        let cols = mtp.eh_proj.cols;
        let rows = mtp.eh_proj.rows;
        let wf = unsafe {
            core::slice::from_raw_parts(mtp.eh_proj.data.as_ptr() as *const f32, rows * cols)
        };

        run_abab_u64(
            "qwen4_mtp_eh_proj_4hc_batched",
            8 * scale,
            |_| {
                let out_addr = out_b.as_mut_ptr() as usize;
                for s in 0..hc {
                    tmp_in[..dim].copy_from_slice(&cur);
                    tmp_in[dim..2 * dim].copy_from_slice(&hx[s * dim..(s + 1) * dim]);
                    par2.run_parallel(&|wid, total| {
                        let chunk = ((rows.div_ceil(total) + 3) & !3).max(4);
                        let rs = (wid * chunk).min(rows);
                        let re = (rs + chunk).min(rows);
                        if rs < re {
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(s * rows + rs),
                                    re - rs,
                                )
                            };
                            cranos_llm::quant::matvec_row_range(
                                mtp.eh_proj.ty,
                                mtp.eh_proj.data,
                                cols,
                                rs,
                                re,
                                &tmp_in,
                                &empty_q,
                                dst,
                                caps,
                            );
                        }
                    });
                }
                (out_b[0].to_bits() as u64) ^ ((out_b[hc * dim - 1].to_bits() as u64) << 32)
            },
            |_| {
                let out_addr = out_o.as_mut_ptr() as usize;
                par2.run_parallel(&|wid, total| {
                    let chunk = ((rows.div_ceil(total) + 3) & !3).max(4);
                    let rs = (wid * chunk).min(rows);
                    let re = (rs + chunk).min(rows);
                    if rs >= re {
                        return;
                    }
                    let x0 = &buf_in[..cols];
                    let x1 = &buf_in[cols..2 * cols];
                    let x2 = &buf_in[2 * cols..3 * cols];
                    let x3 = &buf_in[3 * cols..4 * cols];
                    let (x0c, x0r) = x0.as_chunks::<4>();
                    let (x1c, x1r) = x1.as_chunks::<4>();
                    let (x2c, x2r) = x2.as_chunks::<4>();
                    let (x3c, x3r) = x3.as_chunks::<4>();
                    let mut r = rs;
                    while r + 2 <= re {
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
                                a00[j] += v0 * q0[j];
                                a01[j] += v0 * q1[j];
                                a02[j] += v0 * q2[j];
                                a03[j] += v0 * q3[j];
                                a10[j] += v1 * q0[j];
                                a11[j] += v1 * q1[j];
                                a12[j] += v1 * q2[j];
                                a13[j] += v1 * q3[j];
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
                            let p = out_addr as *mut f32;
                            *p.add(r) = s00;
                            *p.add(rows + r) = s01;
                            *p.add(2 * rows + r) = s02;
                            *p.add(3 * rows + r) = s03;
                            *p.add(r + 1) = s10;
                            *p.add(rows + r + 1) = s11;
                            *p.add(2 * rows + r + 1) = s12;
                            *p.add(3 * rows + r + 1) = s13;
                        }
                        r += 2;
                    }
                });
                (out_o[0].to_bits() as u64) ^ ((out_o[hc * dim - 1].to_bits() as u64) << 32)
            },
        );
    }

    // 5. Inkling2_loop forward_batch(b=6 spec verify vs 6x1 serial execution)
    {
        let raw_ink = build_inkling2_loop_gguf(0x4B32_BEEF, false);
        let gg_ink = GgufFile::parse(&raw_ink).unwrap();
        let ink = Inkling2Model::load(&gg_ink, "inkling2_loop".into(), "bench".into(), 64).unwrap();
        let mut st_b1 = Inkling2State::new(&ink.config);
        let mut st_b6 = Inkling2State::new(&ink.config);
        let toks = [1u32, 3, 5, 7, 9, 11];
        let vocab = ink.config.vocab_size_unpadded;

        // Pre-verify parity between 6x1 serial and batched forward
        for (i, &t) in toks.iter().enumerate() {
            ink.forward_batch(
                &[t],
                &mut st_b1,
                &SerialRunner,
                if i == 5 {
                    LogitsMode::Last
                } else {
                    LogitsMode::None
                },
                false,
            )
            .unwrap();
        }
        ink.forward_batch(&toks, &mut st_b6, &SerialRunner, LogitsMode::Last, false)
            .unwrap();
        let diff = st_b1
            .logits_for(0, vocab)
            .iter()
            .zip(st_b6.logits_for(5, vocab))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "bench #5 batch vs 6x1 logit diff={diff}");

        run_abab_u64(
            "inkling2_loop_spec6_batch_vs_6x1",
            4 * scale,
            |_| {
                st_b1.reset();
                for (i, &t) in toks.iter().enumerate() {
                    ink.forward_batch(
                        &[t],
                        &mut st_b1,
                        &SerialRunner,
                        if i == 5 {
                            LogitsMode::Last
                        } else {
                            LogitsMode::None
                        },
                        false,
                    )
                    .unwrap();
                }
                (st_b1.logits_for(0, vocab)[0] * 1024.0).round() as i64 as u64
            },
            |_| {
                st_b6.reset();
                ink.forward_batch(&toks, &mut st_b6, &SerialRunner, LogitsMode::Last, false)
                    .unwrap();
                (st_b6.logits_for(5, vocab)[0] * 1024.0).round() as i64 as u64
            },
        );
    }

    // 6. Tokenizer ignore_merges 68B fast path: heap String::with_capacity vs 128B stack LUT
    {
        let tok_bytes = build_synth_tokenizer_gguf("qwen4", 256);
        let gg = GgufFile::parse(&tok_bytes).unwrap();
        let tok = Tokenizer::from_gguf(&gg).unwrap();
        let long_im = " verylongwordpayloadforignoremergesstackverificationpaddingpaddingpad";
        assert_eq!(tok.encode(long_im).len(), 1);
        let mut out_a = Vec::with_capacity(8);
        let mut out_b = Vec::with_capacity(8);
        let b2c = gpt2_byte_to_char();

        run_abab_u64(
            "tok_ignore_merges_70b_stack_vs_heap",
            60 * scale,
            |_| {
                out_a.clear();
                // Pre-optimization behavior for 70B (> 64B stack threshold): build mapped String on heap
                let mut mapped = String::with_capacity(long_im.len() * 2);
                for &b in long_im.as_bytes() {
                    mapped.push(b2c[b as usize]);
                }
                if !mapped.is_empty() {
                    tok.encode_into(long_im, &mut out_a);
                }
                black_box(&mapped);
                out_a
                    .iter()
                    .fold(out_a.len() as u64, |acc, &v| fnv_rot(acc, v as u64))
            },
            |_| {
                out_b.clear();
                tok.encode_into(long_im, &mut out_b);
                out_b
                    .iter()
                    .fold(out_b.len() as u64, |acc, &v| fnv_rot(acc, v as u64))
            },
        );
    }
}
