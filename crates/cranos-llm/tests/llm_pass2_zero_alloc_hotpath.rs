use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_llm::gguf::{GgmlType, GgufFile, GgufValue};
use cranos_llm::inkling2::{Inkling2Model, Inkling2State, LogitsMode, LoopCdMode};
use cranos_llm::math::{
    exp_sub_sum_in_place, f32_exp, f32_sqrt, scale_in_place, silu, silu_in_place,
    softmax_with_sink_in_place,
};
use cranos_llm::model::{CANCELLED_ERR, Model, ParallelRunner, Sampler, SerialRunner};
use cranos_llm::quant::{QuantInput, SimdCaps, axpy_f16_vec_group4, dot_f16_vec_group4};
use cranos_llm::qwen4exp::{Qwen4ExpModel, Qwen4ExpState};
use cranos_llm::tokenizer::{EncodeScratch, Tokenizer, Utf8StreamDecoder};

// ---------------------------------------------------------------------------
// Thread-local CountingAlloc (zero global atomics, parallel-test-safe)
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACK.try_with(|t| {
            if t.get() {
                let _ = REALLOCS.try_with(|r| r.set(r.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    REALLOCS.with(|r| r.set(0));
    BYTES.with(|b| b.set(0));
    TRACK.with(|t| t.set(true));
    let res = f();
    TRACK.with(|t| t.set(false));
    let a = ALLOCS.with(Cell::get);
    let r = REALLOCS.with(Cell::get);
    let b = BYTES.with(Cell::get);
    (res, a, r, b)
}

fn verify_allocator_canary() {
    let (_, allocs, _, bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        drop(black_box(bx));
    });
    assert!(
        allocs >= 1 && bytes >= 64,
        "global allocator canary failed: allocs={allocs}, bytes={bytes}"
    );
}

// ---------------------------------------------------------------------------
// Runners & deterministic helpers
// ---------------------------------------------------------------------------

struct ThreadRunner(usize);

impl ParallelRunner for ThreadRunner {
    fn worker_count(&self) -> usize {
        self.0
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        let n = self.0.max(1);
        if n == 1 {
            work(0, 1);
            return;
        }
        std::thread::scope(|s| {
            for wid in 0..n {
                s.spawn(move || work(wid, n));
            }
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

#[derive(Clone, Copy)]
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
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

// ---------------------------------------------------------------------------
// Minimal GGUF v3 binary builder
// ---------------------------------------------------------------------------

struct GgufBuilder {
    kvs: Vec<Vec<u8>>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, key: &str, val: &str) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut b, val);
        self.kvs.push(b);
    }

    fn kv_u32(&mut self, key: &str, val: u32) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
        self.kvs.push(b);
    }

    fn kv_f32(&mut self, key: &str, val: f32) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&val.to_le_bytes());
        self.kvs.push(b);
    }

    fn kv_bool(&mut self, key: &str, val: bool) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&7u32.to_le_bytes());
        b.push(u8::from(val));
        self.kvs.push(b);
    }

    fn kv_str_arr(&mut self, key: &str, vals: &[String]) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_str(&mut b, s);
        }
        self.kvs.push(b);
    }

    fn kv_i32_arr(&mut self, key: &str, vals: &[i32]) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&5u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push(b);
    }

    fn kv_u32_arr(&mut self, key: &str, vals: &[u32]) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push(b);
    }

    fn kv_u64_arr(&mut self, key: &str, vals: &[u64]) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&10u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push(b);
    }

    fn kv_bool_arr(&mut self, key: &str, vals: &[bool]) {
        let mut b = Vec::new();
        Self::push_str(&mut b, key);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&7u32.to_le_bytes());
        b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            b.push(u8::from(v));
        }
        self.kvs.push(b);
    }

    fn tensor_f32(&mut self, name: &str, dims: &[usize], vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((
            String::from(name),
            dims.iter().map(|&d| d as u64).collect(),
            GgmlType::F32,
            bytes,
        ));
    }

    fn tensor_q8_0(&mut self, name: &str, dims: &[usize], vals: &[f32]) {
        let cols = dims[0];
        let rows: usize = dims[1..].iter().product::<usize>().max(1);
        assert_eq!(cols % 32, 0);
        assert_eq!(vals.len(), cols * rows);
        let row_bytes = GgmlType::Q8_0.row_bytes(cols);
        let mut bytes = vec![0u8; rows * row_bytes];
        let mut scales_f32 = vec![0.0f32; cols / 32];
        let mut scales_f16 = vec![0u16; cols / 32];
        for r in 0..rows {
            cranos_llm::quant::quantize_f32_row_to_raw_q8_0(
                &vals[r * cols..(r + 1) * cols],
                &mut bytes[r * row_bytes..(r + 1) * row_bytes],
                &mut scales_f32,
                &mut scales_f16,
                SimdCaps::default(),
            );
        }
        self.tensors.push((
            String::from(name),
            dims.iter().map(|&d| d as u64).collect(),
            GgmlType::Q8_0,
            bytes,
        ));
    }

    fn finish(self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for kv in &self.kvs {
            out.extend_from_slice(kv);
        }
        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            rel_off = (rel_off + 31) & !31;
            offsets.push(rel_off);
            rel_off += data.len();
        }
        for ((name, dims, ty, _), &off) in self.tensors.iter().zip(&offsets) {
            Self::push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&(off as u64).to_le_bytes());
        }
        let data_base = (out.len() + 31) & !31;
        out.resize(data_base, 0);
        for ((_, _, _, data), &off) in self.tensors.iter().zip(&offsets) {
            let abs = data_base + off;
            if out.len() < abs {
                out.resize(abs, 0);
            }
            out.extend_from_slice(data);
        }
        out
    }
}

fn build_gpt2_byte_to_char() -> [char; 256] {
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
        b2c[b] = char::from_u32(cp).unwrap();
    }
    b2c
}

fn build_large_tokenizer_gguf(
    n_extra_vocab: usize,
    n_merges: usize,
    pre: &str,
) -> (Vec<u8>, Vec<String>, Vec<String>) {
    let b2c = build_gpt2_byte_to_char();
    let mut tokens: Vec<String> = Vec::with_capacity(256 + n_extra_vocab + 16);
    let mut types: Vec<i32> = Vec::with_capacity(256 + n_extra_vocab + 16);

    for ch in b2c {
        let mut s = String::new();
        s.push(ch);
        tokens.push(s);
        types.push(1);
    }

    let mut merges: Vec<String> = Vec::with_capacity(n_merges + 32);
    let core_pairs = [
        ("t", "h"),
        ("th", "e"),
        ("i", "n"),
        ("e", "r"),
        ("a", "n"),
        ("r", "e"),
        ("o", "n"),
        ("Ġ", "t"),
        ("Ġt", "h"),
        ("Ġth", "e"),
        ("Ġ", "a"),
        ("Ġ", "i"),
        ("Ġ", "o"),
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        ("w", "o"),
        ("r", "l"),
        ("wo", "rl"),
        ("worl", "d"),
        ("f", "n"),
        ("Ġ", "f"),
        ("Ġf", "n"),
        ("Ċ", "Ċ"),
    ];
    for (a, b) in core_pairs {
        let merged = format!("{a}{b}");
        tokens.push(merged);
        types.push(1);
        merges.push(format!("{a} {b}"));
    }

    // Add a >64B multi-byte token to exercise the chunked stack flush path.
    let mut long_tok = String::new();
    for _ in 0..24 {
        long_tok.push_str("Ġabc");
    }
    tokens.push(long_tok);
    types.push(1);

    // Add multi-byte UTF-8 and raw-byte-split tokens (emoji + CJK + Cyrillic).
    let utf8_samples = ["🚀", "世界", "Привет", "café"];
    for s in utf8_samples {
        let mapped: String = s.bytes().map(|b| b2c[b as usize]).collect();
        tokens.push(mapped);
        types.push(1);
    }

    // Synthetic extra vocab & O(N) valid merges so count > 512 triggers streaming GGUF path.
    let n_pfx = 100usize;
    let n_sfx = n_merges.div_ceil(n_pfx).max(1);
    for p in 0..n_pfx {
        tokens.push(format!("Ġp{p}"));
        types.push(1);
    }
    for s in 0..n_sfx {
        tokens.push(format!("s{s}"));
        types.push(1);
    }
    let mut added_merges = 0usize;
    while added_merges < n_merges {
        let p = added_merges % n_pfx;
        let s = added_merges / n_pfx;
        tokens.push(format!("Ġp{p}s{s}"));
        types.push(1);
        merges.push(format!("Ġp{p} s{s}"));
        added_merges += 1;
    }
    let remaining_extra = n_extra_vocab.saturating_sub(n_pfx + n_sfx + added_merges);
    for i in 0..remaining_extra {
        let c0 = (b'a' + (i % 26) as u8) as char;
        let c1 = (b'a' + ((i / 26) % 26) as u8) as char;
        let c2 = (b'0' + ((i / 676) % 10) as u8) as char;
        let tok = format!("Ġ{c0}{c1}{c2}_{i}");
        tokens.push(tok);
        types.push(1);
    }

    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    for sp in specials {
        tokens.push(String::from(sp));
        types.push(3);
    }

    let mut b = GgufBuilder::new();
    b.kv_str("general.architecture", "qwen3");
    b.kv_str("tokenizer.ggml.pre", pre);
    b.kv_str_arr("tokenizer.ggml.tokens", &tokens);
    b.kv_str_arr("tokenizer.ggml.merges", &merges);
    b.kv_i32_arr("tokenizer.ggml.token_type", &types);
    b.kv_u32("tokenizer.ggml.eos_token_id", (tokens.len() - 6) as u32);
    b.kv_bool("tokenizer.ggml.add_bos_token", false);
    (b.finish(), tokens, merges)
}

fn fill_vec(rng: &mut XorShift64, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| rng.next_f32(scale)).collect()
}

fn build_qwen4exp_gguf(seed: u64, n_vocab: usize, use_q8: bool) -> Vec<u8> {
    let mut rng = XorShift64(seed);
    let embed = 32usize;
    let hc = 2usize;
    let hc_dim = hc * embed;
    let hc_lr = 16usize;
    let n_layers = 2usize; // layer 0 = DeltaNet + PLE, layer 1 = QSA with sparse indexer
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 16usize;
    let rope_dim = 8usize;
    let idx_nh = 2usize;
    let idx_hd = 16usize;
    let idx_kpool = 2usize;
    let idx_top_k = 8usize;
    let ssm_d_conv = 4usize;
    let ssm_d_state = 8usize;
    let ssm_nk = 2usize;
    let ssm_nv = 4usize;
    let ssm_d_inner = ssm_nv * ssm_d_state;
    let ssm_conv_dim = 2 * ssm_nk * ssm_d_state + ssm_nv * ssm_d_state;
    let n_exp = 6usize;
    let n_exp_used = 2usize;
    let ff_exp = 32usize;
    let ff_shexp = 32usize;
    let ple_ng = 3usize;
    let ple_hpg = 2usize;
    let ple_nh = (ple_ng - 1) * ple_hpg;
    let ple_hd = embed / ple_nh;
    let ple_ck = 4usize;
    let ple_vocab = 16usize;

    let mut b = GgufBuilder::new();
    let b2c = build_gpt2_byte_to_char();
    let mut toks = Vec::with_capacity(n_vocab);
    let mut ttypes = Vec::with_capacity(n_vocab);
    for &ch in b2c.iter().take(n_vocab) {
        let mut s = String::new();
        s.push(ch);
        toks.push(s);
        ttypes.push(1);
    }
    for i in 256..n_vocab {
        toks.push(format!("Ġtok{i}"));
        ttypes.push(1);
    }
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_str("general.name", "qwen4exp-pass2");
    b.kv_str("tokenizer.ggml.pre", "qwen4");
    b.kv_str_arr("tokenizer.ggml.tokens", &toks);
    b.kv_i32_arr("tokenizer.ggml.token_type", &ttypes);
    b.kv_u32("tokenizer.ggml.eos_token_id", 0);

    b.kv_u32("qwen4exp.block_count", (n_layers + 1) as u32);
    b.kv_u32("qwen4exp.nextn_predict_layers", 1);
    b.kv_u32("qwen4exp.embedding_length", embed as u32);
    b.kv_u32("qwen4exp.hyper_connection.count", hc as u32);
    b.kv_u32("qwen4exp.hyper_connection.low_rank", hc_lr as u32);
    b.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_u32("qwen4exp.rope.dimension_count", rope_dim as u32);
    b.kv_f32("qwen4exp.rope.freq_base", 10_000.0);
    b.kv_u32("qwen4exp.attention.head_count", n_heads as u32);
    b.kv_u32("qwen4exp.attention.head_count_kv", n_kv_heads as u32);
    b.kv_u32("qwen4exp.attention.key_length", head_dim as u32);
    b.kv_u32("qwen4exp.context_length", 128);
    b.kv_u32("qwen4exp.attention.indexer.head_count", idx_nh as u32);
    b.kv_u32("qwen4exp.attention.indexer.key_length", idx_hd as u32);
    b.kv_u32("qwen4exp.attention.indexer.top_k", idx_top_k as u32);
    b.kv_u32_arr(
        "qwen4exp.attention.compress_ratios",
        &[0, idx_kpool as u32, idx_kpool as u32],
    );
    b.kv_u32("qwen4exp.ssm.conv_kernel", ssm_d_conv as u32);
    b.kv_u32("qwen4exp.ssm.state_size", ssm_d_state as u32);
    b.kv_u32("qwen4exp.ssm.group_count", ssm_nk as u32);
    b.kv_u32("qwen4exp.ssm.time_step_rank", ssm_nv as u32);
    b.kv_u32("qwen4exp.ssm.inner_size", ssm_d_inner as u32);
    b.kv_u32("qwen4exp.expert_count", n_exp as u32);
    b.kv_u32("qwen4exp.expert_used_count", n_exp_used as u32);
    b.kv_u32("qwen4exp.expert_feed_forward_length", ff_exp as u32);
    b.kv_u32(
        "qwen4exp.expert_shared_feed_forward_length",
        ff_shexp as u32,
    );
    b.kv_bool_arr("qwen4exp.attention.recurrent_layers", &[true, false]);
    b.kv_u32_arr("qwen4exp.ple.layers", &[0]);
    b.kv_u32("qwen4exp.ple.ngram_size", ple_ng as u32);
    b.kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpg as u32);
    b.kv_u32("qwen4exp.embedding_length_per_layer_input", ple_hd as u32);
    b.kv_u32("qwen4exp.ple.conv_kernel", ple_ck as u32);
    b.kv_u32("qwen4exp.ple.eos_token_id", 0);
    b.kv_u64_arr("qwen4exp.ple.layer_multipliers", &[131, 257, 521]);
    b.kv_u64_arr("qwen4exp.ple.head_offsets", &[0, 4, 8, 12]);
    b.kv_u64_arr("qwen4exp.ple.head_vocab_sizes", &[4, 4, 4, 4]);

    let add_mat =
        |b: &mut GgufBuilder, rng: &mut XorShift64, name: &str, cols: usize, rows: usize| {
            let v = fill_vec(rng, cols * rows, 0.15);
            if use_q8 && cols.is_multiple_of(32) {
                b.tensor_q8_0(name, &[cols, rows], &v);
            } else {
                b.tensor_f32(name, &[cols, rows], &v);
            }
        };

    let add_hc = |b: &mut GgufBuilder, rng: &mut XorShift64, prefix: &str, with_inj: bool| {
        b.tensor_f32(
            &format!("{prefix}_norm.weight"),
            &[hc_dim],
            &vec![1.0; hc_dim],
        );
        if with_inj {
            add_mat(
                b,
                rng,
                &format!("{prefix}_down_inject.weight"),
                hc_dim,
                hc_lr + hc,
            );
        } else {
            add_mat(b, rng, &format!("{prefix}_down.weight"), hc_dim, hc_lr);
        }
        add_mat(b, rng, &format!("{prefix}_up.weight"), hc_lr, hc_dim);
    };

    add_mat(&mut b, &mut rng, "token_embd.weight", embed, n_vocab);
    add_mat(&mut b, &mut rng, "output.weight", embed, n_vocab);
    add_hc(&mut b, &mut rng, "output_hc", false);
    b.tensor_f32(
        "per_layer_token_embd.weight",
        &[ple_hd, ple_vocab],
        &fill_vec(&mut rng, ple_hd * ple_vocab, 0.1),
    );
    b.tensor_f32("per_layer_token_embd.scale", &[1], &[1.0]);

    for il in 0..=n_layers {
        let is_recr = il == 0;
        let has_ple = il == 0;
        add_hc(&mut b, &mut rng, &format!("blk.{il}.hc_attn"), true);
        add_hc(&mut b, &mut rng, &format!("blk.{il}.hc_ffn"), true);
        if has_ple {
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.ple_key.weight"),
                embed,
                hc_dim,
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.ple_value.weight"),
                embed,
                embed,
            );
            b.tensor_f32(
                &format!("blk.{il}.ple_norm_key.weight"),
                &[hc_dim],
                &vec![1.0; hc_dim],
            );
            b.tensor_f32(
                &format!("blk.{il}.ple_norm_query.weight"),
                &[hc_dim],
                &vec![1.0; hc_dim],
            );
            b.tensor_f32(
                &format!("blk.{il}.ple_norm_conv.weight"),
                &[hc_dim],
                &vec![1.0; hc_dim],
            );
            b.tensor_f32(
                &format!("blk.{il}.ple_conv1d.weight"),
                &[ple_ck, hc_dim],
                &fill_vec(&mut rng, ple_ck * hc_dim, 0.1),
            );
        }
        if is_recr {
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.attn_qkv_gate.weight"),
                embed,
                ssm_conv_dim + ssm_d_inner,
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.ssm_beta_alpha.weight"),
                embed,
                ssm_nv * 2,
            );
            b.tensor_f32(
                &format!("blk.{il}.ssm_conv1d.weight"),
                &[ssm_d_conv, ssm_conv_dim],
                &fill_vec(&mut rng, ssm_d_conv * ssm_conv_dim, 0.1),
            );
            b.tensor_f32(
                &format!("blk.{il}.ssm_dt.bias"),
                &[ssm_nv],
                &fill_vec(&mut rng, ssm_nv, 0.2),
            );
            b.tensor_f32(&format!("blk.{il}.ssm_a"), &[ssm_nv], &vec![-0.5; ssm_nv]);
            b.tensor_f32(
                &format!("blk.{il}.ssm_norm.weight"),
                &[ssm_d_state],
                &vec![1.0; ssm_d_state],
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.ssm_out.weight"),
                ssm_d_inner,
                embed,
            );
        } else {
            let q_dim = n_heads * head_dim;
            let kv_dim = n_kv_heads * head_dim;
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.attn_q.weight"),
                embed,
                q_dim * 2,
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.attn_k.weight"),
                embed,
                kv_dim,
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.attn_v.weight"),
                embed,
                kv_dim,
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.attn_output.weight"),
                q_dim,
                embed,
            );
            b.tensor_f32(
                &format!("blk.{il}.attn_q_norm.weight"),
                &[head_dim],
                &vec![1.0; head_dim],
            );
            b.tensor_f32(
                &format!("blk.{il}.attn_k_norm.weight"),
                &[head_dim],
                &vec![1.0; head_dim],
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.indexer.q_proj.weight"),
                embed,
                idx_nh * idx_hd,
            );
            add_mat(
                &mut b,
                &mut rng,
                &format!("blk.{il}.indexer.k_proj.weight"),
                embed,
                idx_hd,
            );
            b.tensor_f32(
                &format!("blk.{il}.indexer.q_norm.weight"),
                &[idx_hd],
                &vec![1.0; idx_hd],
            );
            b.tensor_f32(
                &format!("blk.{il}.indexer.k_norm.weight"),
                &[idx_hd],
                &vec![1.0; idx_hd],
            );
        }
        add_mat(
            &mut b,
            &mut rng,
            &format!("blk.{il}.ffn_gate_inp.weight"),
            embed,
            n_exp,
        );
        let gu_vals = fill_vec(&mut rng, embed * ff_exp * n_exp, 0.12);
        let up_vals = fill_vec(&mut rng, embed * ff_exp * n_exp, 0.12);
        let dn_vals = fill_vec(&mut rng, ff_exp * embed * n_exp, 0.12);
        if use_q8 {
            b.tensor_q8_0(
                &format!("blk.{il}.ffn_gate_exps.weight"),
                &[embed, ff_exp, n_exp],
                &gu_vals,
            );
            b.tensor_q8_0(
                &format!("blk.{il}.ffn_up_exps.weight"),
                &[embed, ff_exp, n_exp],
                &up_vals,
            );
            b.tensor_q8_0(
                &format!("blk.{il}.ffn_down_exps.weight"),
                &[ff_exp, embed, n_exp],
                &dn_vals,
            );
        } else {
            b.tensor_f32(
                &format!("blk.{il}.ffn_gate_exps.weight"),
                &[embed, ff_exp, n_exp],
                &gu_vals,
            );
            b.tensor_f32(
                &format!("blk.{il}.ffn_up_exps.weight"),
                &[embed, ff_exp, n_exp],
                &up_vals,
            );
            b.tensor_f32(
                &format!("blk.{il}.ffn_down_exps.weight"),
                &[ff_exp, embed, n_exp],
                &dn_vals,
            );
        }
        b.tensor_f32(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[embed],
            &fill_vec(&mut rng, embed, 0.1),
        );
        add_mat(
            &mut b,
            &mut rng,
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            embed,
            ff_shexp,
        );
        add_mat(
            &mut b,
            &mut rng,
            &format!("blk.{il}.ffn_up_shexp.weight"),
            embed,
            ff_shexp,
        );
        add_mat(
            &mut b,
            &mut rng,
            &format!("blk.{il}.ffn_down_shexp.weight"),
            ff_shexp,
            embed,
        );
    }

    // MTP weights on blk.{n_layers}
    add_mat(
        &mut b,
        &mut rng,
        &format!("blk.{n_layers}.nextn.eh_proj.weight"),
        2 * embed,
        embed,
    );
    b.tensor_f32(
        &format!("blk.{n_layers}.nextn.enorm.weight"),
        &[embed],
        &vec![1.0; embed],
    );
    b.tensor_f32(
        &format!("blk.{n_layers}.nextn.hnorm.weight"),
        &[hc_dim],
        &vec![1.0; hc_dim],
    );
    add_hc(
        &mut b,
        &mut rng,
        &format!("blk.{n_layers}.nextn.hc_head"),
        false,
    );

    b.finish()
}

fn build_inkling2_gguf(seed: u64, n_vocab: usize, is_loop: bool) -> Vec<u8> {
    let mut rng = XorShift64(seed);
    let arch = if is_loop { "inkling2_loop" } else { "inkling2" };
    let n_phys = 4usize;
    let embed = 32usize;
    let head_dim = 16usize;
    let n_head = 4usize;
    let n_kv = 2usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv * head_dim;
    let n_rel = 8usize;
    let n_conv = 4usize;
    let n_swa = 32usize;
    let n_extent = 96usize;
    let n_exp = 6usize;
    let k_used = 2usize;
    let n_ff = 32usize;
    let gate_rank = 16usize;
    let is_swa = [true, false, true, false];

    let mut b = GgufBuilder::new();
    let b2c = build_gpt2_byte_to_char();
    let mut toks = Vec::with_capacity(n_vocab);
    let mut ttypes = Vec::with_capacity(n_vocab);
    for &ch in b2c.iter().take(n_vocab) {
        let mut s = String::new();
        s.push(ch);
        toks.push(s);
        ttypes.push(1);
    }
    for i in 256..n_vocab {
        toks.push(format!("Ġtok{i}"));
        ttypes.push(1);
    }
    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "inkling2-pass2");
    b.kv_str("tokenizer.ggml.pre", "inkling2");
    b.kv_str_arr("tokenizer.ggml.tokens", &toks);
    b.kv_i32_arr("tokenizer.ggml.token_type", &ttypes);
    b.kv_u32("tokenizer.ggml.eos_token_id", 0);

    b.kv_u32(&format!("{arch}.block_count"), n_phys as u32);
    b.kv_u32(&format!("{arch}.embedding_length"), embed as u32);
    b.kv_u32(&format!("{arch}.expert_count"), n_exp as u32);
    b.kv_u32(&format!("{arch}.attention.key_length"), head_dim as u32);
    b.kv_u32_arr(&format!("{arch}.attention.head_count"), &[n_head as u32; 4]);
    b.kv_u32_arr(
        &format!("{arch}.attention.head_count_kv"),
        &[n_kv as u32; 4],
    );
    b.kv_u32_arr(
        &format!("{arch}.expert_feed_forward_length"),
        &[n_ff as u32; 4],
    );
    b.kv_u32_arr(&format!("{arch}.expert_used_count"), &[k_used as u32; 4]);
    b.kv_bool_arr(&format!("{arch}.attention.sliding_window_pattern"), &is_swa);
    b.kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.kv_f32(&format!("{arch}.attention.qk_clip"), 4.0);
    b.kv_u32(&format!("{arch}.attn_res.block_size"), 2);
    b.kv_u32(&format!("{arch}.shortconv.l_cache"), n_conv as u32);
    b.kv_u32(&format!("{arch}.attention.relative_length"), n_rel as u32);
    b.kv_u32(
        &format!("{arch}.attention.relative_extent"),
        n_extent as u32,
    );
    b.kv_f32(&format!("{arch}.attention.relative_clip"), 4.0);
    b.kv_u32(&format!("{arch}.attention.log_scale_floor"), 16);
    b.kv_f32(&format!("{arch}.attention.log_scale_alpha"), 0.2);
    b.kv_u32(&format!("{arch}.attention.sliding_window"), n_swa as u32);
    b.kv_f32(&format!("{arch}.activation.situ_beta"), 2.0);
    b.kv_f32(&format!("{arch}.activation.situ_linear_beta"), 4.0);
    b.kv_f32(&format!("{arch}.expert_weights_scale"), 1.0);
    b.kv_f32(&format!("{arch}.final_logit_softcapping"), 30.0);
    b.kv_u32(&format!("{arch}.vocab_size"), n_vocab as u32);
    b.kv_u32(&format!("{arch}.vocab_size_unpadded"), n_vocab as u32);
    b.kv_u32(&format!("{arch}.context_length"), 128);
    if is_loop {
        b.kv_u32(&format!("{arch}.loop.start"), 1);
        b.kv_u32(&format!("{arch}.loop.end"), 3);
        b.kv_u32(&format!("{arch}.loop.count"), 3);
        b.kv_u32(&format!("{arch}.loop.gate_rank"), gate_rank as u32);
    }

    b.tensor_f32(
        "token_embd.weight",
        &[embed, n_vocab],
        &fill_vec(&mut rng, embed * n_vocab, 0.15),
    );
    b.tensor_f32("token_embd_norm.weight", &[embed], &vec![1.0; embed]);
    b.tensor_f32(
        "output_res_query.weight",
        &[embed],
        &fill_vec(&mut rng, embed, 0.15),
    );
    b.tensor_f32("output_norm.weight", &[embed], &vec![1.0; embed]);
    b.tensor_f32(
        "output.weight",
        &[embed, n_vocab],
        &fill_vec(&mut rng, embed * n_vocab, 0.15),
    );

    for (i, &swa) in is_swa.iter().enumerate() {
        b.tensor_q8_0(
            &format!("blk.{i}.attn_q.weight"),
            &[embed, q_dim],
            &fill_vec(&mut rng, embed * q_dim, 0.12),
        );
        b.tensor_q8_0(
            &format!("blk.{i}.attn_k.weight"),
            &[embed, kv_dim],
            &fill_vec(&mut rng, embed * kv_dim, 0.12),
        );
        b.tensor_q8_0(
            &format!("blk.{i}.attn_v.weight"),
            &[embed, kv_dim],
            &fill_vec(&mut rng, embed * kv_dim, 0.12),
        );
        b.tensor_q8_0(
            &format!("blk.{i}.attn_output.weight"),
            &[q_dim, embed],
            &fill_vec(&mut rng, q_dim * embed, 0.12),
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_gate.weight"),
            &[embed, q_dim],
            &fill_vec(&mut rng, embed * q_dim, 0.12),
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_rel.weight"),
            &[embed, n_head * n_rel],
            &fill_vec(&mut rng, embed * n_head * n_rel, 0.12),
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_sink_proj.weight"),
            &[embed, n_head],
            &fill_vec(&mut rng, embed * n_head, 0.3),
        );
        if swa {
            b.tensor_f32(
                &format!("blk.{i}.attn_norm.weight"),
                &[embed],
                &vec![1.0; embed],
            );
        } else {
            b.tensor_f32(
                &format!("blk.{i}.attn_q_inp_norm.weight"),
                &[embed],
                &vec![1.0; embed],
            );
            b.tensor_f32(
                &format!("blk.{i}.attn_k_inp_norm.weight"),
                &[embed],
                &vec![1.0; embed],
            );
            b.tensor_f32(
                &format!("blk.{i}.attn_v_inp_norm.weight"),
                &[embed],
                &vec![1.0; embed],
            );
            b.tensor_f32(
                &format!("blk.{i}.attn_k_conv_proj.weight"),
                &[embed, n_kv * n_conv],
                &fill_vec(&mut rng, embed * n_kv * n_conv, 0.1),
            );
            b.tensor_f32(
                &format!("blk.{i}.attn_v_conv_proj.weight"),
                &[embed, n_kv * n_conv],
                &fill_vec(&mut rng, embed * n_kv * n_conv, 0.1),
            );
        }
        b.tensor_f32(
            &format!("blk.{i}.attn_q_clip.weight"),
            &[q_dim],
            &vec![1.0; q_dim],
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_rel_clip.weight"),
            &[n_head * n_rel],
            &vec![1.0; n_head * n_rel],
        );
        let ext = if swa { n_swa } else { n_extent };
        b.tensor_f32(
            &format!("blk.{i}.attn_rel_bias.weight"),
            &[n_rel, ext],
            &fill_vec(&mut rng, n_rel * ext, 0.1),
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_k_conv.weight"),
            &[n_conv, kv_dim],
            &fill_vec(&mut rng, n_conv * kv_dim, 0.1),
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_v_conv.weight"),
            &[n_conv, kv_dim],
            &fill_vec(&mut rng, n_conv * kv_dim, 0.1),
        );
        b.tensor_f32(
            &format!("blk.{i}.attn_post_conv.weight"),
            &[n_conv, embed],
            &fill_vec(&mut rng, n_conv * embed, 0.1),
        );
        b.tensor_f32(
            &format!("blk.{i}.ffn_post_conv.weight"),
            &[n_conv, embed],
            &fill_vec(&mut rng, n_conv * embed, 0.1),
        );
        if i > 0 {
            let q_rows = if swa { 1 } else { 3 };
            b.tensor_f32(
                &format!("blk.{i}.attn_res_query.weight"),
                &[embed, q_rows],
                &fill_vec(&mut rng, embed * q_rows, 0.15),
            );
        }
        b.tensor_f32(
            &format!("blk.{i}.ffn_res_query.weight"),
            &[embed],
            &fill_vec(&mut rng, embed, 0.15),
        );
        b.tensor_f32(
            &format!("blk.{i}.ffn_norm.weight"),
            &[embed],
            &vec![1.0; embed],
        );
        b.tensor_f32(
            &format!("blk.{i}.ffn_gate_inp.weight"),
            &[embed, n_exp],
            &fill_vec(&mut rng, embed * n_exp, 0.15),
        );
        b.tensor_f32(
            &format!("blk.{i}.exp_probs_b.bias"),
            &[n_exp],
            &fill_vec(&mut rng, n_exp, 0.05),
        );
        b.tensor_q8_0(
            &format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[embed, 2 * n_ff, n_exp],
            &fill_vec(&mut rng, embed * 2 * n_ff * n_exp, 0.1),
        );
        b.tensor_q8_0(
            &format!("blk.{i}.ffn_down_exps.weight"),
            &[n_ff, embed, n_exp],
            &fill_vec(&mut rng, n_ff * embed * n_exp, 0.1),
        );
    }

    if is_loop {
        for il in 1..3 {
            b.tensor_f32(
                &format!("blk.{il}.loop_msg_query.weight"),
                &[embed, 4],
                &fill_vec(&mut rng, embed * 4, 0.15),
            );
            for cname in ["q", "k", "v", "ffn"] {
                b.tensor_f32(
                    &format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                    &[2 * embed, gate_rank],
                    &fill_vec(&mut rng, 2 * embed * gate_rank, 0.1),
                );
                b.tensor_f32(
                    &format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                    &[gate_rank, embed],
                    &fill_vec(&mut rng, gate_rank * embed, 0.1),
                );
                b.tensor_f32(
                    &format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                    &[gate_rank, embed],
                    &fill_vec(&mut rng, gate_rank * embed, 0.1),
                );
            }
        }
    }

    b.finish()
}

// ---------------------------------------------------------------------------
// Reference baselines for exact parity & paired ABAB benchmarking
// ---------------------------------------------------------------------------

fn ref_argmax_logits_4wide(logits: &[f32]) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut b0 = f32::NEG_INFINITY;
    let mut b1 = f32::NEG_INFINITY;
    let mut b2 = f32::NEG_INFINITY;
    let mut b3 = f32::NEG_INFINITY;
    let mut i0 = 0usize;
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let mut i3 = 0usize;
    let (chunks, rem) = logits.as_chunks::<4>();
    let mut base = 0usize;
    for c in chunks {
        if c[0] > b0 {
            b0 = c[0];
            i0 = base;
        }
        if c[1] > b1 {
            b1 = c[1];
            i1 = base + 1;
        }
        if c[2] > b2 {
            b2 = c[2];
            i2 = base + 2;
        }
        if c[3] > b3 {
            b3 = c[3];
            i3 = base + 3;
        }
        base += 4;
    }
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (v, idx) in [(b0, i0), (b1, i1), (b2, i2), (b3, i3)] {
        if v > best_val || (v == best_val && v > f32::NEG_INFINITY && idx < best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    for (lane, &v) in rem.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = base + lane;
        }
    }
    best_idx as u32
}

fn ref_decode_tokens_via_scratch(
    tok: &Tokenizer,
    ids: &[u32],
    byte_scratch: &mut Vec<u8>,
    dec: &mut Utf8StreamDecoder,
    out: &mut String,
) {
    byte_scratch.clear();
    for &id in ids {
        tok.decode_token_bytes_into(id, byte_scratch);
    }
    dec.push_bytes_into(byte_scratch, out);
    byte_scratch.clear();
}

// ---------------------------------------------------------------------------
// Test 1: Streaming GGUF tokenizer load, decode_token_into & tiered BPE parity
// ---------------------------------------------------------------------------

#[test]
fn parity_streaming_gguf_tokenizer_decode_and_bpe_micro() {
    for pre in ["qwen3", "qwen4", "inkling2"] {
        let (raw, tokens, _merges) = build_large_tokenizer_gguf(900, 600, pre);
        let gg_full = GgufFile::parse(&raw).expect("full GGUF parse");
        let gg_slim = GgufFile::parse_without_tokenizer(&raw).expect("slim GGUF parse");
        assert!(matches!(
            gg_slim.kv.get("tokenizer.ggml.tokens"),
            Some(GgufValue::SkippedArray)
        ));
        assert!(matches!(
            gg_slim.kv.get("tokenizer.ggml.merges"),
            Some(GgufValue::SkippedArray)
        ));
        assert!(matches!(
            gg_slim.kv.get("tokenizer.ggml.token_type"),
            Some(GgufValue::SkippedArray)
        ));

        let tok_full = Tokenizer::from_gguf(&gg_full).expect("tokenizer full");
        let tok_slim = Tokenizer::from_gguf(&gg_slim).expect("tokenizer streaming");
        assert_eq!(tok_full.vocab_size(), tok_slim.vocab_size());
        assert_eq!(tok_full.vocab_size(), tokens.len());

        let samples = [
            "",
            "a",
            "th",
            "in",
            "the",
            "hello world",
            "fn main() { let x = 42; }\n\n",
            "<|im_start|>user\nHello 🚀 世界 Привет café!<|im_end|>\n",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "the_in_er_an_re_on_hello_world_the_in_er_an_re_on_hello_world_the_in_er_an_re_on_hello_world_the_in_er_an_re_on_hello_world",
        ];
        let mut scratch_a = EncodeScratch::new();
        let mut scratch_b = EncodeScratch::new();
        let mut ids_a = Vec::new();
        let mut ids_b = Vec::new();
        let mut byte_scratch = Vec::with_capacity(512);
        for text in samples {
            ids_a.clear();
            ids_b.clear();
            tok_full.encode_with_scratch(text, &mut ids_a, &mut scratch_a);
            tok_slim.encode_with_scratch(text, &mut ids_b, &mut scratch_b);
            assert_eq!(ids_a, ids_b, "encode mismatch pre={pre} text={text:?}");
            assert_eq!(tok_full.encode(text), ids_b);

            let mut out_ref = String::new();
            let mut out_direct = String::new();
            let mut out_batch = String::new();
            let mut d_ref = Utf8StreamDecoder::default();
            let mut d_dir = Utf8StreamDecoder::default();
            let mut d_bat = Utf8StreamDecoder::default();

            ref_decode_tokens_via_scratch(
                &tok_full,
                &ids_b,
                &mut byte_scratch,
                &mut d_ref,
                &mut out_ref,
            );
            for &id in &ids_b {
                tok_slim.decode_token_into(id, &mut d_dir, &mut out_direct);
            }
            let mut zero_cap_scratch = Vec::new();
            tok_slim.decode_tokens_into(&ids_b, &mut zero_cap_scratch, &mut d_bat, &mut out_batch);
            assert_eq!(out_direct, out_ref, "decode_token_into mismatch pre={pre}");
            assert_eq!(out_batch, out_ref, "decode_tokens_into mismatch pre={pre}");
            assert_eq!(
                zero_cap_scratch.capacity(),
                0,
                "byte_scratch should not allocate"
            );
        }

        // Exercise >64B token, split multi-byte UTF-8, invalid UTF-8 followed by ASCII, special & OOB IDs.
        let long_id = tokens.iter().position(|t| t.len() > 64).unwrap() as u32;
        let special_id = (tokens.len() - 7) as u32;
        let tricky_ids: Vec<u32> = vec![
            0xE2,
            0x9C,
            0xA8, // valid 3-byte UTF-8 ✨ split across 3 single-byte tokens
            0xF0,
            0x9F,
            0x9A,
            0x80, // valid 4-byte UTF-8 🚀 split across 4 tokens
            0xE0,
            0xA0,
            b'A' as u32, // invalid 2-byte prefix followed by ASCII!
            0xF0,
            0x90,
            0x80,
            b' ' as u32, // invalid 3-byte prefix followed by space
            long_id,
            special_id,
            u32::MAX,
            b'\n' as u32,
        ];
        let mut ref_s = String::new();
        let mut new_s = String::new();
        let mut d1 = Utf8StreamDecoder::default();
        let mut d2 = Utf8StreamDecoder::default();
        ref_decode_tokens_via_scratch(
            &tok_slim,
            &tricky_ids,
            &mut byte_scratch,
            &mut d1,
            &mut ref_s,
        );
        for &id in &tricky_ids {
            tok_slim.decode_token_into(id, &mut d2, &mut new_s);
        }
        assert_eq!(new_s, ref_s, "tricky UTF-8 / >64B token decode mismatch");
    }

    // Duplicate KV overwrite check: later non-StrArray key must clear any stale raw_tokens span.
    let mut dup = GgufBuilder::new();
    let big_toks: Vec<String> = (0..600).map(|i| format!("t{i}")).collect();
    dup.kv_str_arr("tokenizer.ggml.tokens", &big_toks);
    dup.kv_u32("tokenizer.ggml.tokens", 42);
    let dup_raw = dup.finish();
    let gg_dup = GgufFile::parse_without_tokenizer(&dup_raw).expect("parse dup");
    assert!(Tokenizer::from_gguf(&gg_dup).is_err());
}

// ---------------------------------------------------------------------------
// Test 2: 16-wide argmax, silu_in_place, Qwen4Exp & Inkling2 Flash-GQA parity
// ---------------------------------------------------------------------------

#[test]
fn parity_argmax_16wide_silu_and_inference_engines() {
    let sampler = Sampler::greedy();
    let mut rng = XorShift64(0x1234_5678_9ABC_DEF0);

    // 1. argmax_logits across all lengths 0..=64 + large sizes + NaN/Inf/tie corners.
    for len in (0..=64).chain([127, 128, 129, 1024, 4097]) {
        let vals = fill_vec(&mut rng, len, 10.0);
        assert_eq!(sampler.sample_greedy(&vals), ref_argmax_logits_4wide(&vals));
    }
    let edge_cases: [&[f32]; 8] = [
        &[],
        &[f32::NAN; 20],
        &[f32::NEG_INFINITY; 20],
        &[f32::NAN, f32::NEG_INFINITY, 1.5, 1.5, 1.0, f32::NAN],
        &[
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            0.0,
            0.0,
        ],
        &[-0.0, 0.0, -0.0, 0.0],
        &[1.0, f32::INFINITY, f32::INFINITY, 2.0],
        &[f32::NEG_INFINITY, -1e38, -1e38, f32::NEG_INFINITY],
    ];
    for case in edge_cases {
        assert_eq!(sampler.sample_greedy(case), ref_argmax_logits_4wide(case));
    }

    // 2. silu_in_place across all lengths 0..=65 and special IEEE values.
    let caps = SimdCaps::detect();
    for len in 0..=65 {
        let orig = fill_vec(&mut rng, len, 12.0);
        let mut got = orig.clone();
        silu_in_place(&mut got, caps);
        for (i, (&x, &g)) in orig.iter().zip(&got).enumerate() {
            let want = silu(x);
            let err = (g - want).abs();
            assert!(
                err < 1e-5,
                "silu mismatch len={len} i={i} x={x} got={g} want={want}"
            );
        }
    }
    let mut special = [
        -200.0f32,
        -88.0,
        -20.0,
        -1.0,
        -0.0,
        0.0,
        1.0,
        20.0,
        88.0,
        200.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    let special_orig = special;
    silu_in_place(&mut special, caps);
    for (x, g) in special_orig.into_iter().zip(special) {
        let w = silu(x);
        if w.is_nan() {
            assert!(g.is_nan(), "expected NaN for x={x}, got {g}");
        } else if w.is_infinite() {
            assert_eq!(g, w, "expected {w} for x={x}, got {g}");
        } else {
            assert!((g - w).abs() < 1e-4, "x={x} got={g} want={w}");
        }
    }

    // 3. Direct offline vs online Flash-GQA-with-sink check across 160 positions (> 2 tiles!).
    let seq_len = 160usize;
    let hd = 32usize;
    let mut q_heads = vec![0.0f32; 4 * hd];
    for v in &mut q_heads {
        *v = rng.next_f32(0.5);
    }
    let mut k_f16 = vec![0u16; seq_len * hd];
    let mut v_f16 = vec![0u16; seq_len * hd];
    let k_f32 = fill_vec(&mut rng, seq_len * hd, 0.5);
    let v_f32 = fill_vec(&mut rng, seq_len * hd, 0.5);
    cranos_llm::quant::f32_to_f16_slice(&k_f32, &mut k_f16, caps);
    cranos_llm::quant::f32_to_f16_slice(&v_f32, &mut v_f16, caps);
    let scale = 1.0 / f32_sqrt(hd as f32);
    for sinks in [
        [0.5f32, -2.0, 4.0, f32::NEG_INFINITY],
        [-100.0, 0.0, 1.25, -0.5],
    ] {
        let q_refs: [&[f32]; 4] = [
            &q_heads[0..hd],
            &q_heads[hd..2 * hd],
            &q_heads[2 * hd..3 * hd],
            &q_heads[3 * hd..4 * hd],
        ];
        // Offline reference
        let mut ref_out = vec![0.0f32; 4 * hd];
        let mut sc = vec![0.0f32; 4 * seq_len];
        for t in 0..seq_len {
            let mut dots = [0.0f32; 4];
            dot_f16_vec_group4(&k_f16[t * hd..(t + 1) * hd], &q_refs, &mut dots, caps);
            for g in 0..4 {
                sc[g * seq_len + t] = dots[g] * scale;
            }
        }
        for g in 0..4 {
            softmax_with_sink_in_place(
                &mut sc[g * seq_len..(g + 1) * seq_len],
                Some(sinks[g]),
                caps,
            );
        }
        let (r0, rest) = ref_out.split_at_mut(hd);
        let (r1, rest) = rest.split_at_mut(hd);
        let (r2, r3) = rest.split_at_mut(hd);
        let mut r_grp = [r0, r1, r2, r3];
        for t in 0..seq_len {
            let w = [
                sc[t],
                sc[seq_len + t],
                sc[2 * seq_len + t],
                sc[3 * seq_len + t],
            ];
            axpy_f16_vec_group4(&mut r_grp, &v_f16[t * hd..(t + 1) * hd], &w, caps);
        }

        // Online 64-position Flash-GQA with sink
        let mut flash_out = vec![0.0f32; 4 * hd];
        let (f0, rest) = flash_out.split_at_mut(hd);
        let (f1, rest) = rest.split_at_mut(hd);
        let (f2, f3) = rest.split_at_mut(hd);
        let mut f_grp = [f0, f1, f2, f3];
        let mut m = [f32::NEG_INFINITY; 4];
        let mut l = [0.0f32; 4];
        for g in 0..4 {
            if sinks[g] > f32::NEG_INFINITY {
                m[g] = sinks[g];
                l[g] = 1.0;
            }
        }
        let mut tile = [[0.0f32; 64]; 4];
        let mut t0 = 0usize;
        while t0 < seq_len {
            let step = (seq_len - t0).min(64);
            let mut tmax = [f32::NEG_INFINITY; 4];
            for i in 0..step {
                let t = t0 + i;
                let mut dots = [0.0f32; 4];
                dot_f16_vec_group4(&k_f16[t * hd..(t + 1) * hd], &q_refs, &mut dots, caps);
                for ((row, tm), &dot) in tile.iter_mut().zip(&mut tmax).zip(&dots) {
                    let s = dot * scale;
                    row[i] = s;
                    if s > *tm {
                        *tm = s;
                    }
                }
            }
            for g in 0..4 {
                let m_new = tmax[g].max(m[g]);
                if m_new > m[g] && l[g] > 0.0 {
                    let alpha = f32_exp(m[g] - m_new);
                    l[g] *= alpha;
                    scale_in_place(f_grp[g], alpha, caps);
                }
                l[g] += exp_sub_sum_in_place(&mut tile[g][..step], m_new, caps);
                m[g] = m_new;
            }
            for i in 0..step {
                let w = [tile[0][i], tile[1][i], tile[2][i], tile[3][i]];
                let t = t0 + i;
                axpy_f16_vec_group4(&mut f_grp, &v_f16[t * hd..(t + 1) * hd], &w, caps);
            }
            t0 += step;
        }
        for g in 0..4 {
            scale_in_place(f_grp[g], if l[g] > 0.0 { 1.0 / l[g] } else { 0.0 }, caps);
        }
        let diff = max_abs_diff(&ref_out, &flash_out);
        assert!(diff < 1e-5, "online Flash-GQA-with-sink diff={diff}");
    }

    // 4. Qwen4Exp full pipeline (> 64 tokens so Flash-GQA crosses tiles & sparse indexer activates!)
    //    loaded via Model::load (which now uses zero-copy streaming GGUF parse!).
    let q4_bytes = build_qwen4exp_gguf(0x51A4_0001, 600, true);
    let q4_model = Model::load(&q4_bytes, 128).expect("Model::load qwen4exp streaming");
    let mut q4_ser = q4_model.new_state();
    let mut q4_par = q4_model.new_state();
    let par = ThreadRunner(2);
    for step in 0..70u32 {
        let tok = (step * 7 + 3) % 600;
        let compute = step == 69 || step == 15;
        q4_model
            .forward_token(tok, &mut q4_ser, &SerialRunner, compute)
            .expect("q4 ser");
        q4_model
            .forward_token(tok, &mut q4_par, &par, compute)
            .expect("q4 par");
        if compute {
            let d = max_abs_diff(&q4_ser.logits, &q4_par.logits);
            assert!(d < 1e-4, "qwen4exp step={step} ser vs par diff={d}");
        }
    }

    // 5. Inkling2-Loop full pipeline (> 64 tokens, LoopCD modes + rollback parity) via Model::load!
    let ink_bytes = build_inkling2_gguf(0x14C1_0002, 600, true);
    let ink_model = Model::load(&ink_bytes, 128).expect("Model::load inkling2 streaming");
    let prompt: Vec<u32> = (0..72u32).map(|i| (i * 11 + 5) % 600).collect();
    for mode in [
        LoopCdMode::Off,
        LoopCdMode::hidden_default(),
        LoopCdMode::logits_fixed_default(),
        LoopCdMode::logits_adaptive_default(),
    ] {
        let mut st_single = ink_model.new_state();
        let mut st_batch = ink_model.new_state();
        st_single.set_loopcd_mode(mode);
        st_batch.set_loopcd_mode(mode);
        for (idx, &tok) in prompt.iter().enumerate() {
            ink_model
                .forward_token(tok, &mut st_single, &SerialRunner, idx + 1 == prompt.len())
                .expect("ink single");
        }
        for (ci, chunk) in prompt.chunks(16).enumerate() {
            let last = (ci + 1) * 16 >= prompt.len();
            ink_model
                .forward_batch(
                    chunk,
                    &mut st_batch,
                    &par,
                    if last {
                        LogitsMode::Last
                    } else {
                        LogitsMode::None
                    },
                    false,
                )
                .expect("ink batch");
        }
        let d = max_abs_diff(&st_single.logits, &st_batch.logits);
        assert!(
            d < 1e-4,
            "inkling2 {mode:?} 72-tok single vs batch diff={d}"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 3: 650+ adversarial edge probes (fail-closed, zero panics)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_probes_650_plus_fail_closed() {
    let mut probes = 0usize;

    // 3a. 260+ truncated / corrupted GGUF probes on parse_without_tokenizer + Tokenizer::from_gguf.
    let (valid_tok_gguf, _, _) = build_large_tokenizer_gguf(700, 400, "qwen4");
    for cut in (0..valid_tok_gguf.len().min(220))
        .chain((0..50).map(|i| valid_tok_gguf.len().saturating_sub(i + 1)))
    {
        if let Ok(gg) = GgufFile::parse_without_tokenizer(&valid_tok_gguf[..cut]) {
            let _ = Tokenizer::from_gguf(&gg);
        }
        probes += 1;
    }

    // Wrong elem_ty for skipped tokenizer.ggml.tokens (e.g. U32 array > 512 items) must fail closed.
    let mut bad_tok = GgufBuilder::new();
    let u32_600: Vec<u32> = (0..600).collect();
    bad_tok.kv_u32_arr("tokenizer.ggml.tokens", &u32_600);
    let bad_tok_raw = bad_tok.finish();
    let gg_bad = GgufFile::parse_without_tokenizer(&bad_tok_raw).expect("parse bad tok type");
    assert!(Tokenizer::from_gguf(&gg_bad).is_err());
    probes += 1;

    // Forged huge string array count in GGUF must reject without OOM.
    let mut forged = Vec::new();
    forged.extend_from_slice(b"GGUF");
    forged.extend_from_slice(&3u32.to_le_bytes());
    forged.extend_from_slice(&0u64.to_le_bytes());
    forged.extend_from_slice(&1u64.to_le_bytes());
    GgufBuilder::push_str(&mut forged, "tokenizer.ggml.tokens");
    forged.extend_from_slice(&9u32.to_le_bytes());
    forged.extend_from_slice(&8u32.to_le_bytes());
    forged.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
    assert!(GgufFile::parse_without_tokenizer(&forged).is_err());
    probes += 1;

    // 3b. 260+ adversarial UTF-8 & tokenizer decode/encode probes.
    let gg = GgufFile::parse_without_tokenizer(&valid_tok_gguf).expect("valid gg");
    let tok = Tokenizer::from_gguf(&gg).expect("valid tok");
    let mut dec = Utf8StreamDecoder::default();
    let mut out = String::new();
    let mut ids = Vec::new();
    let mut scratch = EncodeScratch::new();
    for b in 0..=255u32 {
        out.clear();
        tok.decode_token_into(b, &mut dec, &mut out);
        tok.decode_token_into(b.wrapping_add(100_000), &mut dec, &mut out);
        probes += 1;
    }
    dec.clear();
    for pat in [
        "",
        " ",
        "\n",
        "\r\n",
        "<|",
        "<|im_start|><|im_end|><|endoftext|>",
        "\u{0000}\u{007F}\u{0080}\u{07FF}\u{0800}\u{FFFF}\u{10000}\u{10FFFF}",
        "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
    ] {
        ids.clear();
        tok.encode_with_scratch(pat, &mut ids, &mut scratch);
        out.clear();
        for &id in &ids {
            tok.decode_token_into(id, &mut dec, &mut out);
        }
        dec.clear();
        probes += 1;
    }

    // 3c. 150+ sampler, silu, Qwen4Exp, and Inkling2 boundary probes.
    let mut sampler = Sampler::chat(0xBEEF);
    let caps = SimdCaps::detect();
    let mut rng = XorShift64(0xCAFE_BABE);
    for len in 0..=140 {
        let mut v = fill_vec(&mut rng, len, 100.0);
        if len > 0 {
            v[len / 2] = f32::NAN;
        }
        let g = sampler.sample_greedy(&v);
        let r = sampler.sample_readonly(&v, &[0, 1, 2, u32::MAX]);
        if len > 0 {
            assert!((g as usize) < len);
            assert!((r as usize) < len);
        }
        silu_in_place(&mut v, caps);
        probes += 1;
    }

    let q4_bytes = build_qwen4exp_gguf(0xAD01, 600, false);
    let gg_q4 = GgufFile::parse_without_tokenizer(&q4_bytes).expect("q4 gg");
    let q4 = Qwen4ExpModel::load(&gg_q4, "qwen4exp".into(), "adv".into(), 16).expect("q4 load");
    let mut q4_st = Qwen4ExpState::new(&q4.config);
    assert_eq!(
        q4.forward_token(0, &mut q4_st, &CancelRunner, false, &mut []),
        Err(CANCELLED_ERR)
    );
    assert!(
        q4.forward_token(0, &mut q4_st, &SerialRunner, true, &mut [0.0; 2])
            .is_err()
    );
    q4_st.pos = q4.config.max_seq_len;
    assert!(
        q4.forward_token(0, &mut q4_st, &SerialRunner, false, &mut [])
            .is_err()
    );
    probes += 3;

    let ink_bytes = build_inkling2_gguf(0xAD02, 600, true);
    let gg_ink = GgufFile::parse_without_tokenizer(&ink_bytes).expect("ink gg");
    let ink = Inkling2Model::load(&gg_ink, "inkling2_loop".into(), "adv".into(), 16).expect("ink");
    let mut ink_st = Inkling2State::new(&ink.config);
    assert_eq!(
        ink.forward_batch(&[0], &mut ink_st, &CancelRunner, LogitsMode::None, false),
        Err(CANCELLED_ERR)
    );
    assert!(
        ink.forward_batch(
            &[0; 33],
            &mut ink_st,
            &SerialRunner,
            LogitsMode::None,
            false
        )
        .is_err()
    );
    assert!(
        ink.forward_batch(&[0; 7], &mut ink_st, &SerialRunner, LogitsMode::None, true)
            .is_err()
    );
    probes += 3;

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

// ---------------------------------------------------------------------------
// Test 4: Hardened canary + (0, 0, 0) steady-state proof + load/state alloc drop
// ---------------------------------------------------------------------------

#[test]
fn zero_alloc_canary_and_state_alloc_reduction_proof() {
    verify_allocator_canary();

    // 4a. Streaming GGUF load vs full GGUF load: strict drop in allocs & bytes!
    let (raw, tokens, _) = build_large_tokenizer_gguf(2_000, 1_500, "qwen4");
    let (_, old_a, _, old_b) = measure_allocs(|| {
        let gg = GgufFile::parse(&raw).expect("full");
        black_box(Tokenizer::from_gguf(&gg).expect("tok full"))
    });
    let (tok, new_a, _, new_b) = measure_allocs(|| {
        let gg = GgufFile::parse_without_tokenizer(&raw).expect("slim");
        Tokenizer::from_gguf(&gg).expect("tok slim")
    });
    assert!(
        new_a < old_a && new_b < old_b,
        "streaming GGUF load must cut allocs/bytes: old=({old_a},{old_b}B) new=({new_a},{new_b}B)"
    );

    // 4b. Steady-state (0, 0, 0) across 12,000+ tokenizer encode/decode/argmax/silu ops.
    let mut scratch = EncodeScratch::new();
    let mut ids = Vec::with_capacity(512);
    let mut dec = Utf8StreamDecoder::default();
    let mut text_out = String::with_capacity(1024);
    let mut zero_cap_scratch = Vec::new();
    let long_id = tokens.iter().position(|t| t.len() > 64).unwrap() as u32;
    let prompt_mix = "fn run() { let a = 1; let b = 2; hello world the in er 🚀 世界 aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa }";

    // Warm up reusable caller buffers once.
    tok.encode_with_scratch(prompt_mix, &mut ids, &mut scratch);
    ids.push(long_id);
    tok.decode_tokens_into(&ids, &mut zero_cap_scratch, &mut dec, &mut text_out);
    dec.clear();

    let sampler = Sampler::greedy();
    let caps = SimdCaps::detect();
    let mut rng = XorShift64(0x9988_7766);
    let logits = fill_vec(&mut rng, 1024, 5.0);
    let mut act = fill_vec(&mut rng, 256, 3.0);

    let (_, a, r, b) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..3_000 {
            ids.clear();
            tok.encode_with_scratch(prompt_mix, &mut ids, &mut scratch);
            text_out.clear();
            tok.decode_tokens_into(&ids, &mut zero_cap_scratch, &mut dec, &mut text_out);
            acc = acc.wrapping_add(text_out.len() as u64);
            acc = acc.wrapping_add(sampler.sample_greedy(&logits) as u64);
            silu_in_place(&mut act, caps);
            acc = acc.wrapping_add(act[0].to_bits() as u64);
        }
        black_box(acc)
    });
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "steady-state tokenizer/sampler/silu must be (0,0,0), got ({a},{r},{b})"
    );
    assert_eq!(zero_cap_scratch.capacity(), 0);

    // 4c. State allocation count & steady-state (0, 0, 0) for Qwen4Exp + Inkling2-Loop!
    let q4_bytes = build_qwen4exp_gguf(0x2E40_0001, 600, true);
    let q4_model = Model::load(&q4_bytes, 64).expect("q4 model");
    let (mut q4_model_st, q4_model_init_a, _, q4_model_init_b) =
        measure_allocs(|| q4_model.new_state());
    assert!(
        q4_model_init_a <= 24,
        "Model::new_state for Q8_0 Qwen4Exp should skip Q8_K buffers (<= 24 allocs, down from 58), got {q4_model_init_a}"
    );
    println!(
        "[STATE] Model::new_state (Qwen4Exp Q8_0) allocs={q4_model_init_a} bytes={q4_model_init_b}"
    );
    let (_, q4_m_a, q4_m_r, q4_m_b) = measure_allocs(|| {
        for step in 0..8u32 {
            q4_model
                .forward_token(step, &mut q4_model_st, &SerialRunner, step == 7)
                .expect("q4 model step");
        }
    });
    assert_eq!(
        (q4_m_a, q4_m_r, q4_m_b),
        (0, 0, 0),
        "Model::new_state Qwen4Exp forward must be 0 allocs"
    );

    let gg_q4 = GgufFile::parse_without_tokenizer(&q4_bytes).expect("q4 gg");
    let q4 = Qwen4ExpModel::load(&gg_q4, "qwen4exp".into(), "z".into(), 64).expect("q4");
    let (mut q4_st, q4_init_a, _, q4_init_b) = measure_allocs(|| Qwen4ExpState::new(&q4.config));
    assert!(
        q4_init_a <= 32,
        "Qwen4ExpState consolidated arena should use <= 32 allocs (down from 58), got {q4_init_a}"
    );
    println!("[STATE] Qwen4ExpState::new allocs={q4_init_a} bytes={q4_init_b}");
    let mut q4_logits = vec![0.0f32; q4.config.vocab_size];
    let (_, q4_a, q4_r, q4_b) = measure_allocs(|| {
        for step in 0..16u32 {
            q4.forward_token(step, &mut q4_st, &SerialRunner, step == 15, &mut q4_logits)
                .expect("q4 step");
        }
    });
    assert_eq!(
        (q4_a, q4_r, q4_b),
        (0, 0, 0),
        "Qwen4Exp forward must be 0 allocs"
    );

    let ink_bytes = build_inkling2_gguf(0x2E40_0002, 600, true);
    let ink_model = Model::load(&ink_bytes, 64).expect("ink model");
    let (mut ink_model_st, ink_model_init_a, _, ink_model_init_b) =
        measure_allocs(|| ink_model.new_state());
    assert!(
        ink_model_init_a <= 200,
        "Model::new_state for Q8_0 Inkling2 should skip Q8_K buffers (<= 200 allocs), got {ink_model_init_a}"
    );
    println!(
        "[STATE] Model::new_state (Inkling2-Loop Q8_0) allocs={ink_model_init_a} bytes={ink_model_init_b}"
    );
    let (_, ink_m_a, ink_m_r, ink_m_b) = measure_allocs(|| {
        ink_model
            .forward_batch(
                &[1, 2, 3, 4],
                &mut ink_model_st,
                &SerialRunner,
                LogitsMode::Last,
                true,
            )
            .expect("ink model batch");
        ink_model
            .forward_token(5, &mut ink_model_st, &SerialRunner, true)
            .expect("ink model tok");
    });
    assert_eq!(
        (ink_m_a, ink_m_r, ink_m_b),
        (0, 0, 0),
        "Model::new_state Inkling2 forward must be 0 allocs"
    );

    let gg_ink = GgufFile::parse_without_tokenizer(&ink_bytes).expect("ink gg");
    let ink = Inkling2Model::load(&gg_ink, "inkling2_loop".into(), "z".into(), 64).expect("ink");
    let (mut ink_st, ink_init_a, _, ink_init_b) =
        measure_allocs(|| Inkling2State::new(&ink.config));
    ink_st.loopcd_mode = LoopCdMode::logits_adaptive_default();
    assert!(
        ink_init_a <= 360,
        "Inkling2State consolidated arena allocs check: got {ink_init_a}"
    );
    println!("[STATE] Inkling2State::new allocs={ink_init_a} bytes={ink_init_b}");
    let (_, ink_a, ink_r, ink_b) = measure_allocs(|| {
        ink.forward_batch(
            &[1, 2, 3, 4],
            &mut ink_st,
            &SerialRunner,
            LogitsMode::Last,
            true,
        )
        .expect("ink batch");
        ink.forward_batch(&[5], &mut ink_st, &SerialRunner, LogitsMode::Last, false)
            .expect("ink tok");
    });
    assert_eq!(
        (ink_a, ink_r, ink_b),
        (0, 0, 0),
        "Inkling2 forward must be 0 allocs"
    );
}

// ---------------------------------------------------------------------------
// Test 5: Paired --release ABAB microbenchmarks with bit-exact checksums
// ---------------------------------------------------------------------------

fn run_abab(
    name: &str,
    mut base_fn: impl FnMut() -> u64,
    mut opt_fn: impl FnMut() -> u64,
) -> (f64, f64, f64) {
    let ck_b0 = black_box(base_fn());
    let ck_o0 = black_box(opt_fn());
    assert_ne!(ck_b0, 0, "{name}: checksum must be non-zero");
    assert_eq!(
        ck_b0, ck_o0,
        "{name}: baseline vs optimized checksum mismatch"
    );

    let mut base_us = [0.0f64; 4];
    let mut opt_us = [0.0f64; 4];
    for i in 0..4 {
        let t0 = Instant::now();
        let cb = black_box(base_fn());
        let tb = t0.elapsed().as_secs_f64() * 1e6;
        let t1 = Instant::now();
        let co = black_box(opt_fn());
        let to = t1.elapsed().as_secs_f64() * 1e6;
        assert_eq!(cb, co, "{name}: iter {i} checksum mismatch");
        base_us[i] = tb;
        opt_us[i] = to;
    }
    base_us.sort_by(f64::total_cmp);
    opt_us.sort_by(f64::total_cmp);
    let med_b = 0.5 * (base_us[1] + base_us[2]);
    let med_o = 0.5 * (opt_us[1] + opt_us[2]);
    let speedup = med_b / med_o.max(1e-9);
    println!(
        "[ABAB] {name:<36} base={med_b:9.1} us  opt={med_o:9.1} us  speedup={speedup:5.2}x  ck={ck_o0:#018x}"
    );
    (med_b, med_o, speedup)
}

#[test]
fn paired_abab_pass2_benchmarks() {
    let release_mode = !cfg!(debug_assertions);
    let scale = if release_mode { 1usize } else { 10 };

    // Bench 1: Streaming GGUF + Tokenizer Load (16,384 extra vocab + 10,000 merges in release)
    let (gg_raw, _, _) = build_large_tokenizer_gguf(
        if release_mode { 16_384 } else { 800 },
        if release_mode { 10_000 } else { 400 },
        "qwen4",
    );
    let (_, b_a, _, b_b) = measure_allocs(|| {
        let g = GgufFile::parse(&gg_raw).unwrap();
        black_box(Tokenizer::from_gguf(&g).unwrap().vocab_size())
    });
    let (_, o_a, _, o_b) = measure_allocs(|| {
        let g = GgufFile::parse_without_tokenizer(&gg_raw).unwrap();
        black_box(Tokenizer::from_gguf(&g).unwrap().vocab_size())
    });
    assert!(o_a < b_a && o_b < b_b);
    let load_iters = if release_mode { 12 } else { 2 };
    run_abab(
        "gguf_stream_tokenizer_load",
        || {
            let mut h = 0u64;
            for _ in 0..load_iters {
                let g = GgufFile::parse(black_box(&gg_raw)).unwrap();
                let t = Tokenizer::from_gguf(&g).unwrap();
                h = h.wrapping_add(t.vocab_size() as u64);
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..load_iters {
                let g = GgufFile::parse_without_tokenizer(black_box(&gg_raw)).unwrap();
                let t = Tokenizer::from_gguf(&g).unwrap();
                h = h.wrapping_add(t.vocab_size() as u64);
            }
            h
        },
    );
    println!(
        "[ALLOC] gguf_stream_tokenizer_load         old=({b_a} allocs, {b_b} B) -> new=({o_a} allocs, {o_b} B)"
    );

    // Bench 2: Streaming single-token decode (zero-alloc `decode_token_into` vs old allocating
    // `decode_token_bytes` + `push_bytes_into`) AND scratch-free batch decode check.
    let gg = GgufFile::parse_without_tokenizer(&gg_raw).unwrap();
    let tok = Tokenizer::from_gguf(&gg).unwrap();
    let sample_text =
        "fn compute_fast(a: usize, b: usize) -> usize { let sum = a + b; sum * 3 }\n".repeat(16);
    let token_ids = tok.encode(&sample_text);
    let mut b_scratch = Vec::with_capacity(2048);
    let mut b_dec = Utf8StreamDecoder::default();
    let mut b_out = String::with_capacity(2048);
    let mut o_dec = Utf8StreamDecoder::default();
    let mut o_out = String::with_capacity(2048);
    let stream_iters = 4_000 / scale;
    let (_, old_dec_a, _, old_dec_b) = measure_allocs(|| {
        b_out.clear();
        b_dec.clear();
        for &id in &token_ids {
            let bytes = tok.decode_token_bytes(id);
            b_dec.push_bytes_into(&bytes, &mut b_out);
        }
        black_box(b_out.len())
    });
    let (_, new_dec_a, _, new_dec_b) = measure_allocs(|| {
        o_out.clear();
        o_dec.clear();
        for &id in &token_ids {
            tok.decode_token_into(id, &mut o_dec, &mut o_out);
        }
        black_box(o_out.len())
    });
    assert_eq!(new_dec_a, 0);
    assert!(old_dec_a > 0);
    run_abab(
        "tokenizer_stream_decode_zero_alloc",
        || {
            let mut h = 0u64;
            for _ in 0..stream_iters {
                b_out.clear();
                b_dec.clear();
                for &id in &token_ids {
                    let bytes = tok.decode_token_bytes(id);
                    b_dec.push_bytes_into(&bytes, &mut b_out);
                }
                h = h.wrapping_add(fnv1a_bytes(b_out.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..stream_iters {
                o_out.clear();
                o_dec.clear();
                for &id in &token_ids {
                    tok.decode_token_into(id, &mut o_dec, &mut o_out);
                }
                h = h.wrapping_add(fnv1a_bytes(o_out.as_bytes()));
            }
            h
        },
    );
    println!(
        "[ALLOC] tokenizer_stream_decode_zero_alloc old=({old_dec_a} allocs, {old_dec_b} B) -> new=({new_dec_a} allocs, {new_dec_b} B)"
    );

    let dec_iters = 6_000 / scale;
    run_abab(
        "tokenizer_decode_direct_vs_scratch",
        || {
            let mut h = 0u64;
            for _ in 0..dec_iters {
                b_out.clear();
                b_dec.clear();
                ref_decode_tokens_via_scratch(
                    &tok,
                    &token_ids,
                    &mut b_scratch,
                    &mut b_dec,
                    &mut b_out,
                );
                h = h.wrapping_add(fnv1a_bytes(b_out.as_bytes()));
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..dec_iters {
                o_out.clear();
                o_dec.clear();
                for &id in &token_ids {
                    tok.decode_token_into(id, &mut o_dec, &mut o_out);
                }
                h = h.wrapping_add(fnv1a_bytes(o_out.as_bytes()));
            }
            h
        },
    );

    // Bench 3: 16-wide chunk-max argmax_logits over 65,536 vocab logits
    let mut rng = XorShift64(0xA160_0001);
    let mut logits_65k = fill_vec(&mut rng, 65_536, 8.0);
    logits_65k[51_913] = 19.75;
    let sampler = Sampler::greedy();
    let arg_iters = 4_000 / scale;
    run_abab(
        "argmax_logits_65536_16wide",
        || {
            let mut h = 0u64;
            for _ in 0..arg_iters {
                h = h.wrapping_add(ref_argmax_logits_4wide(black_box(&logits_65k)) as u64);
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..arg_iters {
                h = h.wrapping_add(sampler.sample_greedy(black_box(&logits_65k)) as u64);
            }
            h
        },
    );

    // Bench 4: Vectorized flat-loop silu_in_place vs scalar silu (256-dim HC bottleneck x 80 calls/tok)
    let silu_base_in = fill_vec(&mut rng, 256, 4.0);
    let mut silu_a = silu_base_in.clone();
    let mut silu_b = silu_base_in.clone();
    let caps = SimdCaps::detect();
    let silu_iters = 30_000 / scale;
    run_abab(
        "silu_in_place_256_vectorized",
        || {
            let mut h = 0u64;
            for _ in 0..silu_iters {
                silu_a.copy_from_slice(&silu_base_in);
                for v in &mut silu_a {
                    *v = silu(*v);
                }
                h = h.wrapping_add((silu_a[17] * 1e4) as i64 as u64);
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..silu_iters {
                silu_b.copy_from_slice(&silu_base_in);
                silu_in_place(&mut silu_b, caps);
                h = h.wrapping_add((silu_b[17] * 1e4) as i64 as u64);
            }
            h
        },
    );

    // Bench 5: Qwen4-35B DeltaNet single vs double `cur` quantization (30 recurrent layers x 2048 dim)
    let cur_2048 = fill_vec(&mut rng, 2048, 2.0);
    let mut qi_a = QuantInput::with_max_dim(2048);
    let mut qi_b = QuantInput::with_max_dim(2048);
    let dn_q_iters = if release_mode { 1_000 } else { 20 };
    run_abab(
        "qwen4_deltanet_single_quant_30l",
        || {
            let mut h = 0u64;
            for _ in 0..dn_q_iters {
                for _ in 0..30 {
                    qi_a.prepare_q8_k_fast(black_box(&cur_2048), caps);
                    qi_a.prepare_q8_k_fast(black_box(&cur_2048), caps);
                    h = h.wrapping_add(qi_a.q8_k[0].d.to_bits() as u64);
                }
            }
            h
        },
        || {
            let mut h = 0u64;
            for _ in 0..dn_q_iters {
                for _ in 0..30 {
                    qi_b.prepare_q8_k_fast(black_box(&cur_2048), caps);
                    h = h.wrapping_add(qi_b.q8_k[0].d.to_bits() as u64);
                }
            }
            h
        },
    );
    assert_eq!(qi_a.q8_k.len(), qi_b.q8_k.len());
    for (a, b) in qi_a.q8_k.iter().zip(&qi_b.q8_k) {
        assert_eq!(a.d.to_bits(), b.d.to_bits());
        assert_eq!(a.qs, b.qs);
    }
}
