use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_llm::gguf::{GgmlType, GgufFile};
use cranos_llm::math::{
    add_in_place, apply_loop_control_gate, apply_rope_in_place, axpy_f32_slice,
    exp_sub_sum_in_place, f16_to_f32, f32_exp, f32_sqrt, f32_tanh, f32_to_f16, rms_norm_in_place,
    rms_norm_slice, rms_norm_unit_in_place, rms_norm_unit_into, sigmoid, sigmoid_mul_in_place,
    silu, silu_mul_in_place, situ, situ_into, softmax_in_place, softmax_with_sink_in_place,
    sum_sq_slice, tanh_softcap_in_place,
};
use cranos_llm::model::gqa_attention_f16_grouped;
use cranos_llm::quant::{axpy_f16_vec, axpy_f16_vec_group4, dot_f16_vec, dot_f16_vec_group4};
use cranos_llm::{
    LogitsMode, LoopCdMode, Model, ParallelRunner, Sampler, SerialRunner, SimdCaps, Tokenizer,
    Utf8StreamDecoder,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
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

fn count_thread_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let res = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = THREAD_ALLOC_COUNT.with(|c| c.get());
    (count, res)
}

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
        ((self.next_u32() & 0xFFFF) as f32 / 32768.0) - 1.0
    }
}

struct SpinPoolShared {
    epoch: AtomicU64,
    done: AtomicU32,
    shutdown: AtomicBool,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    workers: usize,
}

struct SpinPoolRunner {
    shared: Arc<SpinPoolShared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl SpinPoolRunner {
    fn new(workers: usize) -> Self {
        let shared = Arc::new(SpinPoolShared {
            epoch: AtomicU64::new(0),
            done: AtomicU32::new(0),
            shutdown: AtomicBool::new(false),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
            workers: workers.max(1),
        });
        let mut handles = Vec::new();
        for wid in 1..workers {
            let s = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut last_epoch = 0u64;
                loop {
                    let cur = s.epoch.load(Ordering::Acquire);
                    if cur == last_epoch {
                        if s.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        std::hint::spin_loop();
                        continue;
                    }
                    last_epoch = cur;
                    let f: fn(usize, usize, usize) =
                        unsafe { core::mem::transmute(s.fn_ptr.load(Ordering::Relaxed)) };
                    let ctx = s.ctx_ptr.load(Ordering::Relaxed);
                    f(wid, s.workers, ctx);
                    s.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, handles }
    }
}

impl Drop for SpinPoolRunner {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl ParallelRunner for SpinPoolRunner {
    fn worker_count(&self) -> usize {
        self.shared.workers
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        if self.shared.workers <= 1 {
            work(0, 1);
            return;
        }
        fn trampoline(wid: usize, total: usize, ctx: usize) {
            let w: &&(dyn Fn(usize, usize) + Sync) =
                unsafe { &*(ctx as *const &(dyn Fn(usize, usize) + Sync)) };
            w(wid, total);
        }
        let boxed_ref = &work;
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared
            .fn_ptr
            .store(trampoline as *const () as usize, Ordering::Relaxed);
        self.shared
            .ctx_ptr
            .store(boxed_ref as *const _ as usize, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        work(0, self.shared.workers);
        let expected = (self.shared.workers - 1) as u32;
        while self.shared.done.load(Ordering::Acquire) < expected {
            std::hint::spin_loop();
        }
    }
}

enum GgufKvVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    U32Array(Vec<u32>),
    BoolArray(Vec<bool>),
}

struct GgufTensorDef {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

struct GgufBuilder {
    kvs: Vec<(String, GgufKvVal)>,
    tensors: Vec<GgufTensorDef>,
}

impl GgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    fn kv_u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.to_string(), GgufKvVal::U32(v)));
    }

    fn kv_f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.to_string(), GgufKvVal::F32(v)));
    }

    fn kv_bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.to_string(), GgufKvVal::Bool(v)));
    }

    fn kv_str(&mut self, k: &str, v: &str) {
        self.kvs
            .push((k.to_string(), GgufKvVal::Str(v.to_string())));
    }

    fn kv_str_array(&mut self, k: &str, v: Vec<String>) {
        self.kvs.push((k.to_string(), GgufKvVal::StrArray(v)));
    }

    fn kv_i32_array(&mut self, k: &str, v: Vec<i32>) {
        self.kvs.push((k.to_string(), GgufKvVal::I32Array(v)));
    }

    fn kv_u32_array(&mut self, k: &str, v: Vec<u32>) {
        self.kvs.push((k.to_string(), GgufKvVal::U32Array(v)));
    }

    fn kv_bool_array(&mut self, k: &str, v: Vec<bool>) {
        self.kvs.push((k.to_string(), GgufKvVal::BoolArray(v)));
    }

    fn add_tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType, data: Vec<u8>) {
        self.tensors.push(GgufTensorDef {
            name: name.to_string(),
            dims: dims.iter().map(|&d| d as u64).collect(),
            ty,
            data,
        });
    }

    fn build(self) -> Vec<u8> {
        let mut out = Vec::new();
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            write_str(&mut out, k);
            match v {
                GgufKvVal::U32(x) => {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufKvVal::F32(x) => {
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&x.to_bits().to_le_bytes());
                }
                GgufKvVal::Bool(x) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*x));
                }
                GgufKvVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut out, s);
                }
                GgufKvVal::StrArray(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        write_str(&mut out, s);
                    }
                }
                GgufKvVal::I32Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::U32Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::BoolArray(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        out.push(u8::from(x));
                    }
                }
            }
        }

        let align = 32usize;
        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            rel_off = (rel_off + align - 1) & !(align - 1);
            offsets.push(rel_off);
            rel_off += t.data.len();
        }

        for (t, off) in self.tensors.iter().zip(offsets.iter()) {
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ty as u32).to_le_bytes());
            out.extend_from_slice(&(*off as u64).to_le_bytes());
        }

        let pad = (align - (out.len() % align)) % align;
        out.resize(out.len() + pad, 0);
        let data_start = out.len();
        for (t, off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_start + *off;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&t.data);
        }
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
        b2c[b] = char::from_u32(cp).unwrap();
    }
    b2c
}

fn map_bytes_gpt2(s: &str, b2c: &[char; 256]) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        out.push(b2c[b as usize]);
    }
    out
}

type SyntheticBpeVocab = (Vec<String>, Vec<String>, Vec<i32>, Vec<(String, u32)>);

fn build_synthetic_bpe_vocab(target_vocab: usize) -> SyntheticBpeVocab {
    let b2c = gpt2_byte_to_char();
    let mut tokens = Vec::with_capacity(target_vocab);
    let mut token_types = Vec::with_capacity(target_vocab);
    let mut merges = Vec::new();
    let mut seen = HashSet::new();

    for ch in b2c {
        let s = ch.to_string();
        seen.insert(s.clone());
        tokens.push(s);
        token_types.push(1i32);
    }

    let seed_pieces = [
        "th",
        "he",
        "in",
        "er",
        "an",
        "re",
        "on",
        "at",
        "en",
        "nd",
        "ti",
        "es",
        "or",
        "te",
        "of",
        "ed",
        "is",
        "it",
        "al",
        "ar",
        "st",
        "to",
        "nt",
        "ng",
        "se",
        "ha",
        "as",
        "ou",
        "io",
        "le",
        "ve",
        "co",
        "me",
        "de",
        "hi",
        "ri",
        "ro",
        "ic",
        "ne",
        "ea",
        "ra",
        "ce",
        "li",
        "ch",
        "ll",
        "be",
        "ma",
        "si",
        "om",
        "ur",
        "aa",
        "aaaa",
        "the",
        "and",
        "ing",
        "ion",
        "tio",
        "for",
        "ent",
        "ere",
        "her",
        "ate",
        "ver",
        "ter",
        "tha",
        "ati",
        "hat",
        "ers",
        "his",
        "res",
        "ill",
        "are",
        "con",
        "ted",
        "com",
        "est",
        "pro",
        "int",
        "sta",
        "function",
        "return",
        "const",
        "struct",
        "impl",
        "match",
        "pub",
        "fn",
        "let",
        "mut",
        "self",
        "crate",
        "kernel",
        "memory",
        "buffer",
        "cache",
        "token",
        "vector",
        "attention",
        "softmax",
        "quantize",
        "stream",
        "decode",
        "encode",
        "prompt",
        "system",
        "assistant",
        "user",
        "tool",
        "json",
        "value",
        "string",
        "array",
        "object",
        "0x",
        "00",
        "ff",
        "55",
        "dead",
        "beef",
        "cafe",
        "babe",
        "1234",
        "5678",
        "90",
        "==",
        "!=",
        "->",
        "=>",
        "::",
        "//",
        "/*",
        "*/",
        "  ",
        "    ",
        "        ",
        " the",
        " and",
        " for",
        " with",
        " that",
        " this",
        " from",
        " into",
        " return",
        " struct",
        " function",
    ];

    let add_merge_chain = |raw: &str,
                           seen: &mut HashSet<String>,
                           merges: &mut Vec<String>,
                           tokens: &mut Vec<String>,
                           token_types: &mut Vec<i32>| {
        let mapped = map_bytes_gpt2(raw, &b2c);
        let chars: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        if chars.len() < 2 {
            return;
        }
        let mut cur = chars[0].clone();
        for next in &chars[1..] {
            let combined = format!("{cur}{next}");
            if seen.insert(combined.clone()) {
                merges.push(format!("{cur} {next}"));
                tokens.push(combined.clone());
                token_types.push(1);
            }
            cur = combined;
        }
    };

    for p in seed_pieces {
        add_merge_chain(p, &mut seen, &mut merges, &mut tokens, &mut token_types);
    }

    let mut rng = Lcg(0xB9E0_2026);
    let alphabet: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_-./";
    while tokens.len() + 64 < target_vocab {
        let a_idx = (rng.next_u32() as usize) % tokens.len().min(600);
        let b_idx = (rng.next_u32() as usize) % tokens.len().min(600);
        let a = tokens[a_idx].clone();
        let b = tokens[b_idx].clone();
        if a.chars().count() + b.chars().count() <= 12 {
            let combined = format!("{a}{b}");
            if seen.insert(combined.clone()) {
                merges.push(format!("{a} {b}"));
                tokens.push(combined);
                token_types.push(1);
            }
        } else {
            let c0 = alphabet[(rng.next_u32() as usize) % alphabet.len()] as char;
            let c1 = alphabet[(rng.next_u32() as usize) % alphabet.len()] as char;
            let s = format!("{c0}{c1}");
            add_merge_chain(&s, &mut seen, &mut merges, &mut tokens, &mut token_types);
        }
    }

    let specials = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "<tool_call_v2>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "[SPECIAL_ALT]",
    ];
    let mut special_pairs = Vec::new();
    for sp in specials {
        if seen.insert(sp.to_string()) {
            let id = tokens.len() as u32;
            tokens.push(sp.to_string());
            token_types.push(3);
            special_pairs.push((sp.to_string(), id));
        }
    }
    for i in 0..48usize {
        let sp = format!("<|reserved_special_token_{i:02}|>");
        if seen.insert(sp.clone()) {
            let id = tokens.len() as u32;
            tokens.push(sp.clone());
            token_types.push(3);
            special_pairs.push((sp, id));
        }
    }
    (tokens, merges, token_types, special_pairs)
}

fn build_synthetic_bpe_gguf(pre: &str, target_vocab: usize) -> Vec<u8> {
    let (tokens, merges, token_types, _) = build_synthetic_bpe_vocab(target_vocab);
    let eos_id = tokens.iter().position(|t| t == "<|im_end|>").unwrap_or(0) as u32;
    let mut b = GgufBuilder::new();
    b.kv_str("tokenizer.ggml.pre", pre);
    b.kv_str_array("tokenizer.ggml.tokens", tokens);
    b.kv_str_array("tokenizer.ggml.merges", merges);
    b.kv_i32_array("tokenizer.ggml.token_type", token_types);
    b.kv_u32("tokenizer.ggml.eos_token_id", eos_id);
    b.kv_bool("tokenizer.ggml.add_bos_token", false);
    b.build()
}

fn ref_bpe_merge_chunk(
    text: &str,
    vocab: &[String],
    tok_map: &BTreeMap<String, u32>,
    merge_map: &BTreeMap<(u32, u32), u32>,
    b2c: &[char; 256],
    ignore_merges: bool,
    out: &mut Vec<u32>,
) {
    if text.is_empty() {
        return;
    }
    if ignore_merges {
        let mut mapped = String::with_capacity(text.len() * 2);
        for b in text.bytes() {
            mapped.push(b2c[b as usize]);
        }
        if let Some(&id) = tok_map.get(&mapped) {
            out.push(id);
            return;
        }
    }
    let mut ids = Vec::with_capacity(text.len());
    let mut tmp = [0u8; 4];
    for b in text.bytes() {
        let s = b2c[b as usize].encode_utf8(&mut tmp);
        if let Some(&id) = tok_map.get(s) {
            ids.push(id);
        }
    }
    loop {
        if ids.len() < 2 {
            break;
        }
        let mut best_rank = u32::MAX;
        let mut best_idx = usize::MAX;
        for i in 0..(ids.len() - 1) {
            if let Some(&rank) = merge_map.get(&(ids[i], ids[i + 1]))
                && rank < best_rank
            {
                best_rank = rank;
                best_idx = i;
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        let mut merged = String::new();
        merged.push_str(&vocab[ids[best_idx] as usize]);
        merged.push_str(&vocab[ids[best_idx + 1] as usize]);
        if let Some(&new_id) = tok_map.get(&merged) {
            ids[best_idx] = new_id;
            ids.remove(best_idx + 1);
        } else {
            break;
        }
    }
    out.extend_from_slice(&ids);
}

fn fill_f32_bytes(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&(rng.next_f32() * scale).to_le_bytes());
    }
    out
}

fn fill_norm_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        let v = 0.8 + (rng.next_f32() * 0.2);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn fill_quant_bytes(ty: GgmlType, cols: usize, rows: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let row_bytes = ty.row_bytes(cols);
    let mut buf = vec![0u8; rows * row_bytes];
    match ty {
        GgmlType::Q8_0 => {
            let nb = cols / 32;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * row_bytes + b * 34;
                    let d = f32_to_f16(0.015 + ((rng.next_u32() & 0xFF) as f32) * 0.0001);
                    buf[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    for i in 0..32 {
                        let q = ((rng.next_u32() % 251) as i32 - 125) as i8;
                        buf[off + 2 + i] = q as u8;
                    }
                }
            }
        }
        GgmlType::Q4K => {
            let nb = cols / 256;
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * row_bytes + b * 144;
                    let blk = &mut buf[off..off + 144];
                    for byte in blk.iter_mut() {
                        *byte = (rng.next_u32() & 0xFF) as u8;
                    }
                    let d = f32_to_f16(0.012);
                    let dmin = f32_to_f16(0.006);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                }
            }
        }
        GgmlType::F32 => {
            return fill_f32_bytes(rows * cols, seed, 0.05);
        }
        _ => unreachable!(),
    }
    buf
}

#[allow(clippy::too_many_arguments)]
fn build_synthetic_dense_gguf(
    ty: GgmlType,
    n_layers: usize,
    embed: usize,
    ffn: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    max_seq: usize,
    neox: bool,
) -> Vec<u8> {
    let b2c = gpt2_byte_to_char();
    let mut tokens: Vec<String> = (0..vocab)
        .map(|i| {
            if i < 256 {
                b2c[i].to_string()
            } else {
                format!("tok_{i}")
            }
        })
        .collect();
    if vocab > 260 {
        tokens[256] = "<|im_start|>".to_string();
        tokens[257] = "<|im_end|>".to_string();
    }

    let mut b = GgufBuilder::new();
    let arch = if neox { "qwen3" } else { "llama" };
    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "synthetic-dense-gqa");
    b.kv_u32(&format!("{arch}.block_count"), n_layers as u32);
    b.kv_u32(&format!("{arch}.embedding_length"), embed as u32);
    b.kv_u32(&format!("{arch}.feed_forward_length"), ffn as u32);
    b.kv_u32(&format!("{arch}.attention.head_count"), n_heads as u32);
    b.kv_u32(
        &format!("{arch}.attention.head_count_kv"),
        n_kv_heads as u32,
    );
    b.kv_u32(&format!("{arch}.attention.key_length"), head_dim as u32);
    b.kv_u32(&format!("{arch}.context_length"), max_seq as u32);
    b.kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.kv_f32(&format!("{arch}.rope.freq_base"), 1_000_000.0);
    b.kv_str_array("tokenizer.ggml.tokens", tokens);
    b.kv_u32("tokenizer.ggml.eos_token_id", 257.min(vocab - 1) as u32);

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    b.add_tensor(
        "token_embd.weight",
        &[embed, vocab],
        ty,
        fill_quant_bytes(ty, embed, vocab, 0x1001),
    );
    b.add_tensor(
        "output_norm.weight",
        &[embed],
        GgmlType::F32,
        fill_norm_bytes(embed, 0x1002),
    );
    b.add_tensor(
        "output.weight",
        &[embed, vocab],
        ty,
        fill_quant_bytes(ty, embed, vocab, 0x1003),
    );
    for l in 0..n_layers {
        let s = 0x2000 + (l as u64) * 64;
        b.add_tensor(
            &format!("blk.{l}.attn_norm.weight"),
            &[embed],
            GgmlType::F32,
            fill_norm_bytes(embed, s + 1),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_q.weight"),
            &[embed, q_dim],
            ty,
            fill_quant_bytes(ty, embed, q_dim, s + 2),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_k.weight"),
            &[embed, kv_dim],
            ty,
            fill_quant_bytes(ty, embed, kv_dim, s + 3),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_v.weight"),
            &[embed, kv_dim],
            ty,
            fill_quant_bytes(ty, embed, kv_dim, s + 4),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_output.weight"),
            &[q_dim, embed],
            ty,
            fill_quant_bytes(ty, q_dim, embed, s + 5),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_q_norm.weight"),
            &[head_dim],
            GgmlType::F32,
            fill_norm_bytes(head_dim, s + 6),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_k_norm.weight"),
            &[head_dim],
            GgmlType::F32,
            fill_norm_bytes(head_dim, s + 7),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_norm.weight"),
            &[embed],
            GgmlType::F32,
            fill_norm_bytes(embed, s + 8),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_gate.weight"),
            &[embed, ffn],
            ty,
            fill_quant_bytes(ty, embed, ffn, s + 9),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_up.weight"),
            &[embed, ffn],
            ty,
            fill_quant_bytes(ty, embed, ffn, s + 10),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_down.weight"),
            &[ffn, embed],
            ty,
            fill_quant_bytes(ty, ffn, embed, s + 11),
        );
    }
    b.build()
}

fn build_synthetic_inkling2_loop_gguf(max_seq: usize) -> Vec<u8> {
    let n_phys = 4usize;
    let core_start = 1usize;
    let core_end = 3usize;
    let n_passes = 3usize;
    let gate_rank = 32usize;
    let embed = 256usize;
    let head_dim = 64usize;
    let n_head = 16usize;
    let n_kv_head = 4usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv_head * head_dim;
    let n_expert = 8usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 256usize;
    let n_rel = 8usize;
    let n_rel_ext = 16usize;
    let n_swa = 64usize;
    let n_conv = 4usize;
    let vocab = 512usize;
    let is_swa = vec![true, true, false, true];
    let ty = GgmlType::Q8_0;

    let b2c = gpt2_byte_to_char();
    let tokens: Vec<String> = (0..vocab)
        .map(|i| {
            if i < 256 {
                b2c[i].to_string()
            } else {
                format!("ink_{i}")
            }
        })
        .collect();

    let mut b = GgufBuilder::new();
    let arch = "inkling2_loop";
    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "synthetic-inkling2-loop");
    b.kv_u32(&format!("{arch}.block_count"), n_phys as u32);
    b.kv_u32(&format!("{arch}.embedding_length"), embed as u32);
    b.kv_u32(&format!("{arch}.expert_count"), n_expert as u32);
    b.kv_u32(&format!("{arch}.attention.key_length"), head_dim as u32);
    b.kv_u32_array(
        &format!("{arch}.attention.head_count"),
        vec![n_head as u32; n_phys],
    );
    b.kv_u32_array(
        &format!("{arch}.attention.head_count_kv"),
        vec![n_kv_head as u32; n_phys],
    );
    b.kv_u32_array(
        &format!("{arch}.expert_feed_forward_length"),
        vec![n_ff_exp as u32; n_phys],
    );
    b.kv_u32_array(
        &format!("{arch}.expert_used_count"),
        vec![n_expert_used as u32; n_phys],
    );
    b.kv_bool_array(
        &format!("{arch}.attention.sliding_window_pattern"),
        is_swa.clone(),
    );
    b.kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.kv_f32(&format!("{arch}.attention.qk_clip"), 8.0);
    b.kv_u32(&format!("{arch}.attn_res.block_size"), 2);
    b.kv_u32(&format!("{arch}.shortconv.l_cache"), n_conv as u32);
    b.kv_u32(&format!("{arch}.attention.relative_length"), n_rel as u32);
    b.kv_u32(
        &format!("{arch}.attention.relative_extent"),
        n_rel_ext as u32,
    );
    b.kv_f32(&format!("{arch}.attention.relative_clip"), 8.0);
    b.kv_u32(&format!("{arch}.attention.log_scale_floor"), 64);
    b.kv_f32(&format!("{arch}.attention.log_scale_alpha"), 0.1);
    b.kv_u32(&format!("{arch}.attention.sliding_window"), n_swa as u32);
    b.kv_f32(&format!("{arch}.activation.situ_beta"), 2.0);
    b.kv_f32(&format!("{arch}.activation.situ_linear_beta"), 4.0);
    b.kv_f32(&format!("{arch}.expert_weights_scale"), 1.0);
    b.kv_f32(&format!("{arch}.final_logit_softcapping"), 30.0);
    b.kv_u32(&format!("{arch}.vocab_size"), vocab as u32);
    b.kv_u32(&format!("{arch}.vocab_size_unpadded"), vocab as u32);
    b.kv_u32(&format!("{arch}.context_length"), max_seq as u32);
    b.kv_u32(&format!("{arch}.loop.start"), core_start as u32);
    b.kv_u32(&format!("{arch}.loop.end"), core_end as u32);
    b.kv_u32(&format!("{arch}.loop.count"), n_passes as u32);
    b.kv_u32(&format!("{arch}.loop.gate_rank"), gate_rank as u32);
    b.kv_str_array("tokenizer.ggml.tokens", tokens);
    b.kv_u32("tokenizer.ggml.eos_token_id", 256);

    b.add_tensor(
        "token_embd.weight",
        &[embed, vocab],
        ty,
        fill_quant_bytes(ty, embed, vocab, 0x3001),
    );
    b.add_tensor(
        "token_embd_norm.weight",
        &[embed],
        GgmlType::F32,
        fill_norm_bytes(embed, 0x3002),
    );
    b.add_tensor(
        "output_res_query.weight",
        &[embed],
        GgmlType::F32,
        fill_f32_bytes(embed, 0x3003, 0.1),
    );
    b.add_tensor(
        "output_norm.weight",
        &[embed],
        GgmlType::F32,
        fill_norm_bytes(embed, 0x3004),
    );
    b.add_tensor(
        "output.weight",
        &[embed, vocab],
        ty,
        fill_quant_bytes(ty, embed, vocab, 0x3005),
    );

    for (i, &swa) in is_swa.iter().enumerate() {
        let s = 0x4000 + (i as u64) * 128;
        let extent = if swa { n_swa } else { n_rel_ext };
        b.add_tensor(
            &format!("blk.{i}.attn_q.weight"),
            &[embed, q_dim],
            ty,
            fill_quant_bytes(ty, embed, q_dim, s + 1),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_k.weight"),
            &[embed, kv_dim],
            ty,
            fill_quant_bytes(ty, embed, kv_dim, s + 2),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_v.weight"),
            &[embed, kv_dim],
            ty,
            fill_quant_bytes(ty, embed, kv_dim, s + 3),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_output.weight"),
            &[q_dim, embed],
            ty,
            fill_quant_bytes(ty, q_dim, embed, s + 4),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_gate.weight"),
            &[embed, q_dim],
            ty,
            fill_quant_bytes(ty, embed, q_dim, s + 5),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_rel.weight"),
            &[embed, n_head * n_rel],
            ty,
            fill_quant_bytes(ty, embed, n_head * n_rel, s + 6),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_sink_proj.weight"),
            &[embed, n_head],
            GgmlType::F32,
            fill_f32_bytes(embed * n_head, s + 7, 0.05),
        );
        if swa {
            b.add_tensor(
                &format!("blk.{i}.attn_norm.weight"),
                &[embed],
                GgmlType::F32,
                fill_norm_bytes(embed, s + 8),
            );
        } else {
            b.add_tensor(
                &format!("blk.{i}.attn_q_inp_norm.weight"),
                &[embed],
                GgmlType::F32,
                fill_norm_bytes(embed, s + 8),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_k_inp_norm.weight"),
                &[embed],
                GgmlType::F32,
                fill_norm_bytes(embed, s + 9),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_v_inp_norm.weight"),
                &[embed],
                GgmlType::F32,
                fill_norm_bytes(embed, s + 10),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_k_conv_proj.weight"),
                &[embed, n_kv_head * n_conv],
                GgmlType::F32,
                fill_f32_bytes(embed * n_kv_head * n_conv, s + 11, 0.05),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_v_conv_proj.weight"),
                &[embed, n_kv_head * n_conv],
                GgmlType::F32,
                fill_f32_bytes(embed * n_kv_head * n_conv, s + 12, 0.05),
            );
        }
        b.add_tensor(
            &format!("blk.{i}.attn_q_clip.weight"),
            &[q_dim],
            GgmlType::F32,
            fill_norm_bytes(q_dim, s + 13),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_rel_clip.weight"),
            &[n_head * n_rel],
            GgmlType::F32,
            fill_norm_bytes(n_head * n_rel, s + 14),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_rel_bias.weight"),
            &[n_rel, extent],
            GgmlType::F32,
            fill_f32_bytes(n_rel * extent, s + 15, 0.05),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_k_conv.weight"),
            &[n_conv, kv_dim],
            GgmlType::F32,
            fill_f32_bytes(n_conv * kv_dim, s + 16, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_v_conv.weight"),
            &[n_conv, kv_dim],
            GgmlType::F32,
            fill_f32_bytes(n_conv * kv_dim, s + 17, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_post_conv.weight"),
            &[n_conv, embed],
            GgmlType::F32,
            fill_f32_bytes(n_conv * embed, s + 18, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_post_conv.weight"),
            &[n_conv, embed],
            GgmlType::F32,
            fill_f32_bytes(n_conv * embed, s + 19, 0.1),
        );
        if i > 0 {
            let nq = if swa { 1 } else { 3 };
            b.add_tensor(
                &format!("blk.{i}.attn_res_query.weight"),
                &[embed, nq],
                GgmlType::F32,
                fill_f32_bytes(embed * nq, s + 20, 0.1),
            );
        }
        b.add_tensor(
            &format!("blk.{i}.ffn_res_query.weight"),
            &[embed],
            GgmlType::F32,
            fill_f32_bytes(embed, s + 21, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_norm.weight"),
            &[embed],
            GgmlType::F32,
            fill_norm_bytes(embed, s + 22),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_gate_inp.weight"),
            &[embed, n_expert],
            GgmlType::F32,
            fill_f32_bytes(embed * n_expert, s + 23, 0.05),
        );
        b.add_tensor(
            &format!("blk.{i}.exp_probs_b.bias"),
            &[n_expert],
            GgmlType::F32,
            fill_f32_bytes(n_expert, s + 24, 0.02),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[embed, 2 * n_ff_exp, n_expert],
            ty,
            fill_quant_bytes(ty, embed, 2 * n_ff_exp * n_expert, s + 25),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_down_exps.weight"),
            &[n_ff_exp, embed, n_expert],
            ty,
            fill_quant_bytes(ty, n_ff_exp, embed * n_expert, s + 26),
        );
    }

    let ctrls = ["q", "k", "v", "ffn"];
    for il in core_start..core_end {
        let s = 0x7000 + (il as u64) * 64;
        b.add_tensor(
            &format!("blk.{il}.loop_msg_query.weight"),
            &[embed, 4],
            GgmlType::F32,
            fill_f32_bytes(embed * 4, s + 1, 0.1),
        );
        for (c, &cname) in ctrls.iter().enumerate() {
            let cs = s + 10 + (c as u64) * 8;
            b.add_tensor(
                &format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                &[2 * embed, gate_rank],
                GgmlType::F32,
                fill_f32_bytes(2 * embed * gate_rank, cs + 1, 0.03),
            );
            b.add_tensor(
                &format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                &[gate_rank, embed],
                GgmlType::F32,
                fill_f32_bytes(gate_rank * embed, cs + 2, 0.03),
            );
            b.add_tensor(
                &format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                &[gate_rank, embed],
                GgmlType::F32,
                fill_f32_bytes(gate_rank * embed, cs + 3, 0.03),
            );
        }
    }

    b.build()
}

fn make_long_prompt(target_bytes: usize) -> String {
    let sample = concat!(
        "<|im_start|>system\nYou are CranOS, a bare-metal Rust AI OS. ",
        "Use JSON tool calls cleanly.<|im_end|>\n",
        "<|im_start|>user\n",
        "pub fn eval_attention_cache_line_aligned(scores: &mut [f32], head_dim: usize) -> f32 {\n",
        "    // Long identifier & hex hash: sha256_deadbeefcafebabe0123456789abcdef_00ffaa55\n",
        "    let url = \"https://example.org/api/v2/models/qwen4/layers/47/experts/1234567890\";\n",
        "    // Multi-byte UTF-8: Привет мир! 日本語テスト 🚀🔥⚡\n",
        "    scores.iter().copied().fold(0.0, f32::max)\n",
        "}\n",
        "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/model.rs\"}}</tool_call>\n",
        "<|im_end|>\n<|im_start|>assistant\n<think>Analyzing memory bandwidth and KV cache reuse.</think>\n"
    );
    let mut out = String::with_capacity(target_bytes + sample.len());
    while out.len() < target_bytes {
        out.push_str(sample);
    }
    out
}

fn fnv1a_u32_slice(xs: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in xs {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct GqaRefInput<'a> {
    q: &'a [f32],
    k_layer: &'a [u16],
    v_layer: &'a [u16],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    attn_scale: f32,
    caps: SimdCaps,
}

fn naive_gqa_reference(input: &GqaRefInput<'_>, out: &mut [f32]) {
    let GqaRefInput {
        q,
        k_layer,
        v_layer,
        seq_len,
        n_heads,
        n_kv_heads,
        head_dim,
        attn_scale,
        caps,
    } = *input;
    let kv_group = (n_heads / n_kv_heads).max(1);
    let kv_dim = n_kv_heads * head_dim;
    let mut scores = vec![0.0f32; seq_len];
    for h in 0..n_heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let kv_h_off = (h / kv_group) * head_dim;
        let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
        out_h.fill(0.0);
        if seq_len == 0 {
            continue;
        }
        let mut max_s = f32::NEG_INFINITY;
        for (t, sc) in scores.iter_mut().enumerate().take(seq_len) {
            let kh = &k_layer[t * kv_dim + kv_h_off..t * kv_dim + kv_h_off + head_dim];
            let s = dot_f16_vec(kh, qh, caps) * attn_scale;
            *sc = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f32;
        for sc in &mut scores[..seq_len] {
            let e = if max_s == f32::NEG_INFINITY && !sc.is_nan() {
                0.0
            } else {
                f32_exp(*sc - max_s)
            };
            *sc = e;
            sum_exp += e;
        }
        let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        for (t, &sc) in scores.iter().enumerate().take(seq_len) {
            let w = sc * inv;
            let vh = &v_layer[t * kv_dim + kv_h_off..t * kv_dim + kv_h_off + head_dim];
            axpy_f16_vec(out_h, vh, w, caps);
        }
    }
}

fn ref_f16_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFFu32 << 23) | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[test]
fn math_vectorized_kernels_parity_and_edge_cases() {
    // Exhaustive bit-exact verification across all 65,536 IEEE 754 binary16 patterns.
    for bits in 0u16..=u16::MAX {
        assert_eq!(
            f16_to_f32(bits).to_bits(),
            ref_f16_to_f32_exact(bits).to_bits(),
            "f16_to_f32 bit mismatch at {bits:#06x}"
        );
    }

    let mut rng = Lcg(0xAA11_BB22);
    let caps_list = [SimdCaps::default(), SimdCaps::detect()];
    for &len in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 259] {
        let x: Vec<f32> = (0..len).map(|_| rng.next_f32() * 6.0).collect();
        let w: Vec<f32> = (0..len).map(|_| 0.5 + rng.next_f32() * 0.4).collect();
        let u: Vec<f32> = (0..len).map(|_| rng.next_f32() * 4.0).collect();
        let f_vec: Vec<f32> = (0..len).map(|_| rng.next_f32() * 3.0).collect();

        // Scalar references
        let mut ss_ref = 0.0f32;
        for &v in &x {
            ss_ref += v * v;
        }
        let rms_scale = if len > 0 {
            1.0 / f32_sqrt(ss_ref / (len as f32) + 1e-6)
        } else {
            0.0
        };
        let rms_ref: Vec<f32> = (0..len).map(|i| x[i] * rms_scale * w[i]).collect();
        let rms_unit_ref: Vec<f32> = (0..len).map(|i| x[i] * rms_scale).collect();
        let silu_ref: Vec<f32> = (0..len).map(|i| silu(x[i]) * u[i]).collect();
        let sig_ref: Vec<f32> = (0..len).map(|i| u[i] * sigmoid(x[i])).collect();
        let situ_pos_ref: Vec<f32> = (0..len).map(|i| situ(x[i], u[i], 2.0, 4.0)).collect();
        let situ_lin_ref: Vec<f32> = (0..len).map(|i| situ(x[i], u[i], 2.0, 0.0)).collect();
        let softcap_ref: Vec<f32> = (0..len).map(|i| 30.0 * f32_tanh(x[i] / 30.0)).collect();
        let add_ref: Vec<f32> = (0..len).map(|i| x[i] + u[i]).collect();
        let axpy_ref: Vec<f32> = (0..len).map(|i| x[i] + 0.37 * u[i]).collect();
        let ctrl_ref: Vec<f32> = (0..len)
            .map(|i| (x[i] - f32_tanh(f_vec[i]) * x[i]) + f32_tanh(w[i]) * u[i])
            .collect();

        let mut sm_ref = x.clone();
        if !sm_ref.is_empty() {
            let mx = sm_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in &mut sm_ref {
                let e = f32_exp(*v - mx);
                *v = e;
                sum += e;
            }
            for v in &mut sm_ref {
                *v /= sum;
            }
        }
        let mut sm_sink_ref = x.clone();
        if !sm_sink_ref.is_empty() {
            let sink = 1.25f32;
            let mx = sm_sink_ref.iter().copied().fold(sink, f32::max);
            let mut sum = f32_exp(sink - mx);
            for v in &mut sm_sink_ref {
                let e = f32_exp(*v - mx);
                *v = e;
                sum += e;
            }
            for v in &mut sm_sink_ref {
                *v /= sum;
            }
        }

        for &caps in &caps_list {
            let ss = sum_sq_slice(&x, caps);
            assert!((ss - ss_ref).abs() <= 1e-3 * ss_ref.abs().max(1.0));

            let mut out = vec![0.0f32; len];
            rms_norm_slice(&x, &w, 1e-6, &mut out, caps);
            for i in 0..len {
                assert!((out[i] - rms_ref[i]).abs() < 1e-4, "rms_norm len={len}");
            }

            let mut x_ip = x.clone();
            rms_norm_in_place(&mut x_ip, &w, 1e-6, caps);
            for i in 0..len {
                assert!((x_ip[i] - rms_ref[i]).abs() < 1e-4);
            }

            rms_norm_unit_into(&x, 1e-6, &mut out, caps);
            for i in 0..len {
                assert!((out[i] - rms_unit_ref[i]).abs() < 1e-4);
            }

            let mut xu_ip = x.clone();
            rms_norm_unit_in_place(&mut xu_ip, 1e-6, caps);
            for i in 0..len {
                assert!((xu_ip[i] - rms_unit_ref[i]).abs() < 1e-4);
            }

            let mut sm = x.clone();
            softmax_in_place(&mut sm, caps);
            for i in 0..len {
                assert!((sm[i] - sm_ref[i]).abs() < 1e-5, "softmax len={len}");
            }

            let mut sms = x.clone();
            softmax_with_sink_in_place(&mut sms, Some(1.25), caps);
            for i in 0..len {
                assert!((sms[i] - sm_sink_ref[i]).abs() < 1e-5);
            }

            let mut sg = x.clone();
            silu_mul_in_place(&mut sg, &u, caps);
            for i in 0..len {
                assert!((sg[i] - silu_ref[i]).abs() < 1e-4, "silu_mul len={len}");
            }

            let mut sig_dst = u.clone();
            sigmoid_mul_in_place(&mut sig_dst, &x, caps);
            for i in 0..len {
                assert!((sig_dst[i] - sig_ref[i]).abs() < 1e-5);
            }

            situ_into(&x, &u, &mut out, 2.0, 4.0, caps);
            for i in 0..len {
                assert!((out[i] - situ_pos_ref[i]).abs() < 1e-4, "situ len={len}");
            }
            situ_into(&x, &u, &mut out, 2.0, 0.0, caps);
            for i in 0..len {
                assert!((out[i] - situ_lin_ref[i]).abs() < 1e-4);
            }

            let mut sc_buf = x.clone();
            tanh_softcap_in_place(&mut sc_buf, 30.0, caps);
            for i in 0..len {
                assert!((sc_buf[i] - softcap_ref[i]).abs() < 1e-4);
            }

            let mut add_buf = x.clone();
            add_in_place(&mut add_buf, &u, caps);
            for i in 0..len {
                assert!((add_buf[i] - add_ref[i]).abs() < 1e-5);
            }

            let mut axpy_buf = x.clone();
            axpy_f32_slice(&mut axpy_buf, &u, 0.37, caps);
            for i in 0..len {
                assert!((axpy_buf[i] - axpy_ref[i]).abs() < 1e-5);
            }

            let mut ctrl_buf = x.clone();
            apply_loop_control_gate(&mut ctrl_buf, &u, &w, &f_vec, caps);
            for i in 0..len {
                assert!((ctrl_buf[i] - ctrl_ref[i]).abs() < 1e-4);
            }

            // RoPE parity (both NeoX and Llama interleaved) for even lengths
            if len >= 2 && (len % 2) == 0 {
                let half = len / 2;
                let cos: Vec<f32> = (0..half).map(|i| (i as f32 * 0.13).cos()).collect();
                let sin: Vec<f32> = (0..half).map(|i| (i as f32 * 0.13).sin()).collect();
                for neox in [true, false] {
                    let mut got = x.clone();
                    apply_rope_in_place(&mut got, &cos, &sin, neox, caps);
                    let mut expected = x.clone();
                    if neox {
                        for i in 0..half {
                            let a = expected[i];
                            let b = expected[i + half];
                            expected[i] = a * cos[i] - b * sin[i];
                            expected[i + half] = a * sin[i] + b * cos[i];
                        }
                    } else {
                        for i in 0..half {
                            let a = expected[2 * i];
                            let b = expected[2 * i + 1];
                            expected[2 * i] = a * cos[i] - b * sin[i];
                            expected[2 * i + 1] = a * sin[i] + b * cos[i];
                        }
                    }
                    for i in 0..len {
                        assert!((got[i] - expected[i]).abs() < 1e-5, "rope neox={neox}");
                    }
                }
            }
        }
    }

    // Extreme / NaN / Inf / denormal edge cases
    let specials = [
        0.0f32,
        -0.0,
        1e-40,
        -1e-40,
        -88.0,
        -500.0,
        88.0,
        500.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    for &caps in &caps_list {
        let mut buf = specials.to_vec();
        let _ = exp_sub_sum_in_place(&mut buf, 0.0, caps);
        assert_eq!(buf[4], 0.0);
        assert_eq!(buf[5], 0.0);
        assert_eq!(buf[8], 0.0);
        assert!(buf[7].is_infinite() && buf[7] > 0.0);
        assert!(buf[9].is_infinite() && buf[9] > 0.0);
        assert!(buf[10].is_nan());

        let mut tb = specials.to_vec();
        tanh_softcap_in_place(&mut tb, 1.0, caps);
        assert_eq!(tb[0], 0.0);
        assert!((tb[5] + 1.0).abs() < 1e-6);
        assert!((tb[7] - 1.0).abs() < 1e-6);
        assert!((tb[8] + 1.0).abs() < 1e-6);
        assert!((tb[9] - 1.0).abs() < 1e-6);
        assert!(tb[10].is_nan());
    }
}

#[test]
fn f16_group4_and_gqa_attention_parity_across_workers_and_edge_dims() {
    let mut rng = Lcg(0x60A4_1234);
    let caps_list = [SimdCaps::default(), SimdCaps::detect()];

    // 1. Direct dot_f16_vec_group4 and axpy_f16_vec_group4 parity across odd/unaligned dims
    for &hd in &[1usize, 7, 15, 16, 17, 33, 64, 96, 128] {
        let k_f16: Vec<u16> = (0..hd).map(|_| f32_to_f16(rng.next_f32() * 2.0)).collect();
        let qs: Vec<Vec<f32>> = (0..4)
            .map(|_| (0..hd).map(|_| rng.next_f32() * 2.0).collect())
            .collect();
        let scales = [0.25f32, -0.5, 0.0, 0.75];
        for g_cnt in 1..=4 {
            let q_refs: Vec<&[f32]> = qs[..g_cnt].iter().map(Vec::as_slice).collect();
            for &caps in &caps_list {
                let mut got_dots = [0.0f32; 4];
                dot_f16_vec_group4(&k_f16, &q_refs, &mut got_dots, caps);
                for g in 0..g_cnt {
                    let expected = dot_f16_vec(&k_f16, q_refs[g], SimdCaps::default());
                    assert!(
                        (got_dots[g] - expected).abs() < 1e-3,
                        "dot_f16_group4 hd={hd} g_cnt={g_cnt} g={g}"
                    );
                }

                let mut got_dsts: Vec<Vec<f32>> = (0..g_cnt)
                    .map(|g| vec![(g as f32 + 1.0) * 0.1; hd])
                    .collect();
                let mut ref_dsts = got_dsts.clone();
                {
                    let mut slices: Vec<&mut [f32]> =
                        got_dsts.iter_mut().map(Vec::as_mut_slice).collect();
                    axpy_f16_vec_group4(&mut slices, &k_f16, &scales, caps);
                }
                for g in 0..g_cnt {
                    axpy_f16_vec(&mut ref_dsts[g], &k_f16, scales[g], SimdCaps::default());
                    for d in 0..hd {
                        assert!(
                            (got_dsts[g][d] - ref_dsts[g][d]).abs() < 1e-4,
                            "axpy_f16_group4 hd={hd} g_cnt={g_cnt} g={g}"
                        );
                    }
                }
            }
        }
    }

    // 2. Full GQA parity across head shapes, odd head_dims, KV lengths, and 1/2/4/8 workers
    let configs = [
        (4usize, 1usize, 33usize, 65usize),
        (8, 2, 48, 128),
        (16, 4, 128, 513),
        (6, 3, 64, 1),
        (5, 5, 17, 64),
    ];
    for &(n_heads, n_kv_heads, head_dim, seq_len) in &configs {
        let kv_dim = n_kv_heads * head_dim;
        let q: Vec<f32> = (0..n_heads * head_dim)
            .map(|_| rng.next_f32() * 1.5)
            .collect();
        let k: Vec<u16> = (0..seq_len * kv_dim)
            .map(|_| f32_to_f16(rng.next_f32() * 1.2))
            .collect();
        let v: Vec<u16> = (0..seq_len * kv_dim)
            .map(|_| f32_to_f16(rng.next_f32() * 1.2))
            .collect();
        let scale = 1.0 / f32_sqrt(head_dim as f32);

        let mut expected = vec![0.0f32; n_heads * head_dim];
        naive_gqa_reference(
            &GqaRefInput {
                q: &q,
                k_layer: &k,
                v_layer: &v,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                attn_scale: scale,
                caps: SimdCaps::default(),
            },
            &mut expected,
        );

        for workers in [1usize, 2, 4, 8] {
            let runner = SpinPoolRunner::new(workers);
            for &caps in &caps_list {
                let mut got = vec![0.0f32; n_heads * head_dim];
                gqa_attention_f16_grouped(
                    &q, &k, &v, seq_len, n_heads, n_kv_heads, head_dim, scale, &mut got, caps,
                    &runner,
                );
                let max_err = expected
                    .iter()
                    .zip(got.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "GQA mismatch heads={n_heads}/{n_kv_heads} hd={head_dim} seq={seq_len} w={workers}: err={max_err}"
                );
            }
        }
    }

    // 3. Edge cases: seq_len = 0, NaN propagation, zero K/V
    let serial = SerialRunner;
    let mut out_empty = vec![1.0f32; 32];
    gqa_attention_f16_grouped(
        &[0.5; 32],
        &[],
        &[],
        0,
        2,
        1,
        16,
        0.25,
        &mut out_empty,
        SimdCaps::detect(),
        &serial,
    );
    assert!(out_empty.iter().all(|&v| v == 0.0));

    let mut q_nan = vec![0.5f32; 32];
    q_nan[0] = f32::NAN;
    let k_ok = vec![f32_to_f16(0.5); 4 * 16];
    let v_ok = vec![f32_to_f16(0.25); 4 * 16];
    let mut out_nan = vec![0.0f32; 32];
    gqa_attention_f16_grouped(
        &q_nan,
        &k_ok,
        &v_ok,
        4,
        2,
        1,
        16,
        0.25,
        &mut out_nan,
        SimdCaps::detect(),
        &serial,
    );
    assert!(out_nan[0].is_nan(), "head 0 must propagate NaN");
    assert!(
        out_nan[16..32].iter().all(|v| v.is_finite()),
        "sibling head 1 must stay finite"
    );
}

#[test]
fn bpe_tokenizer_bit_exact_parity_and_utf8_roundtrip() {
    let b2c = gpt2_byte_to_char();
    let (tokens, merges, token_types, _) = build_synthetic_bpe_vocab(2048);

    // Build textbook reference lookup tables for exact BPE verification.
    let mut tok_map = BTreeMap::new();
    for (i, t) in tokens.iter().enumerate() {
        tok_map.insert(t.clone(), i as u32);
    }
    let mut merge_map = BTreeMap::new();
    for (rank, line) in merges.iter().enumerate() {
        if let Some((a, b)) = line.split_once(' ')
            && let (Some(&ia), Some(&ib)) = (tok_map.get(a), tok_map.get(b))
        {
            merge_map.insert((ia, ib), rank as u32);
        }
    }

    for pre in ["qwen4", "gpt-4o"] {
        let mut b = GgufBuilder::new();
        b.kv_str("tokenizer.ggml.pre", pre);
        b.kv_str_array("tokenizer.ggml.tokens", tokens.clone());
        b.kv_str_array("tokenizer.ggml.merges", merges.clone());
        b.kv_i32_array("tokenizer.ggml.token_type", token_types.clone());
        b.kv_u32(
            "tokenizer.ggml.eos_token_id",
            *tok_map.get("<|im_end|>").unwrap(),
        );
        b.kv_bool("tokenizer.ggml.add_bos_token", false);
        let gguf_bytes = b.build();
        let gguf = GgufFile::parse(&gguf_bytes).expect("parse gguf");
        let tok = Tokenizer::from_gguf(&gguf).expect("load tok");

        // 1. Verify exact BPE merge parity on single unspaced chunks spanning both short (<32)
        //    and heap (>=32) paths, including repeated-pair tie-breaking ("aaaa...").
        let ignore_merges = pre == "qwen4";
        let single_chunks = [
            "function",
            "attention",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "deadbeefcafebabedeadbeefcafebabedeadbeefcafebabedeadbeefcafebabe",
            "theandforwiththatthisfromintoreturnstructfunctionvectorcachebuffer",
            "Приветмир日本語テスト",
        ];
        for chunk in single_chunks {
            let mut ref_ids = Vec::new();
            ref_bpe_merge_chunk(
                chunk,
                &tokens,
                &tok_map,
                &merge_map,
                &b2c,
                ignore_merges,
                &mut ref_ids,
            );
            let got_ids = tok.encode(chunk);
            assert_eq!(
                got_ids, ref_ids,
                "BPE bit-exact mismatch on pre={pre} chunk={chunk}"
            );
        }

        // 2. Special tokens: start, middle, end, back-to-back, prefix overlap, multi-first-byte
        let sp_text = concat!(
            "<|im_start|><|im_end|><tool_call_v2><tool_call><not_special>[SPECIAL_ALT]",
            "hello 's 't 're 've 'm 'll 'd 123456789 ",
            "Привет мир! 日本語テスト 🚀🔥⚡ ",
            "</tool_call><|endoftext|>"
        );
        let ids = tok.encode(sp_text);
        let mut ids_into = Vec::new();
        tok.encode_into(sp_text, &mut ids_into);
        assert_eq!(ids, ids_into);
        assert_eq!(ids[0], *tok_map.get("<|im_start|>").unwrap());
        assert_eq!(ids[1], *tok_map.get("<|im_end|>").unwrap());
        assert_eq!(ids[2], *tok_map.get("<tool_call_v2>").unwrap());
        assert_eq!(ids[3], *tok_map.get("<tool_call>").unwrap());
        assert_eq!(*ids.last().unwrap(), *tok_map.get("<|endoftext|>").unwrap());
        assert!(ids.contains(tok_map.get("[SPECIAL_ALT]").unwrap()));

        // 3. Exact UTF-8 decode round-trip on mixed ASCII + Cyrillic + CJK + emoji + long code
        let plain = concat!(
            "pub fn test_utf8_and_code() { let x = 123456; }\n",
            "Привет мир! 日本語テスト 🚀🔥⚡ café naïve résumé\n",
            "long_identifier_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa_deadbeefcafebabe0123456789"
        );
        let plain_ids = tok.encode(plain);
        let mut dec = Utf8StreamDecoder::default();
        let mut decoded = String::new();
        let mut scratch_bytes = Vec::new();
        for &id in &plain_ids {
            let b1 = tok.decode_token_bytes(id);
            scratch_bytes.clear();
            tok.decode_token_bytes_into(id, &mut scratch_bytes);
            assert_eq!(b1, scratch_bytes);
            decoded.push_str(&dec.push_bytes(&b1));
        }
        assert_eq!(
            decoded, plain,
            "UTF-8 roundtrip mismatch on pre={pre}: got={decoded:?}"
        );
    }
}

#[test]
fn dense_and_inkling2_multiworker_parity_and_zero_alloc_proof() {
    // 1. Dense Q8_0 and Q4K parity across NeoX/Llama, 1/2/4 workers, serial vs forward_batch
    for (ty, neox) in [(GgmlType::Q8_0, true), (GgmlType::Q4K, false)] {
        let bytes = build_synthetic_dense_gguf(ty, 2, 256, 512, 8, 2, 32, 320, 128, neox);
        let model = Model::load(&bytes, 128).expect("load dense");
        let prompt = [5u32, 42, 77, 13, 99, 108, 17, 64];

        let serial = SerialRunner;
        let mut st_ref = model.new_state();
        for (i, &tok) in prompt.iter().enumerate() {
            model
                .forward_token(tok, &mut st_ref, &serial, i + 1 == prompt.len())
                .expect("serial forward");
        }
        let ref_top = Sampler::greedy().sample_greedy(&st_ref.logits);

        for workers in [1usize, 2, 4] {
            let pool = SpinPoolRunner::new(workers);
            let mut st_batch = model.new_state();
            model
                .forward_batch(&prompt, &mut st_batch, &pool, LogitsMode::Last, false)
                .expect("batch forward");
            let max_diff = st_ref
                .logits
                .iter()
                .zip(st_batch.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-3,
                "dense {ty:?} neox={neox} w={workers} drift={max_diff}"
            );
            assert_eq!(
                Sampler::greedy().sample_greedy(&st_batch.logits),
                ref_top,
                "dense {ty:?} neox={neox} w={workers} top-1 mismatch"
            );
        }
    }

    // 2. Inkling-2 Looped parity across workers, batched spec-verify, rollback, and LoopCD modes
    let ink_bytes = build_synthetic_inkling2_loop_gguf(128);
    let ink = Model::load(&ink_bytes, 128).expect("load inkling2");
    let serial = SerialRunner;
    let pool4 = SpinPoolRunner::new(4);
    let seq = [10u32, 20, 30, 40, 50, 60];

    for mode in [
        LoopCdMode::Off,
        LoopCdMode::hidden_default(),
        LoopCdMode::logits_fixed_default(),
        LoopCdMode::logits_adaptive_default(),
    ] {
        let mut s1 = ink.new_state();
        s1.set_loopcd_mode(mode);
        for (i, &tok) in seq.iter().enumerate() {
            ink.forward_token(tok, &mut s1, &serial, i + 1 == seq.len())
                .expect("ink serial");
        }
        let mut s4 = ink.new_state();
        s4.set_loopcd_mode(mode);
        ink.forward_batch(&seq, &mut s4, &pool4, LogitsMode::All, true)
            .expect("ink batch4");
        let max_diff = s1
            .logits
            .iter()
            .zip(s4.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-3, "inkling2 {mode:?} drift={max_diff}");
        assert_eq!(
            Sampler::greedy().sample_greedy(&s1.logits),
            Sampler::greedy().sample_greedy(&s4.logits),
            "inkling2 {mode:?} top-1 mismatch"
        );
    }

    // Exact conv+KV rollback verification
    let mut s_roll = ink.new_state();
    ink.forward_batch(&seq, &mut s_roll, &serial, LogitsMode::All, true)
        .expect("ink spec batch");
    s_roll.rollback_to_batch_step(2, 3);
    ink.forward_token(99, &mut s_roll, &serial, true)
        .expect("post rollback token");

    let mut s_fresh = ink.new_state();
    for &tok in &[10u32, 20, 30] {
        ink.forward_token(tok, &mut s_fresh, &serial, false)
            .expect("fresh prefix");
    }
    ink.forward_token(99, &mut s_fresh, &serial, true)
        .expect("fresh next");
    let roll_diff = s_roll
        .logits
        .iter()
        .zip(s_fresh.logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(roll_diff < 1e-4, "inkling2 rollback drift={roll_diff}");
    drop(pool4);

    // 3. Canary-verified 0-allocation hot-path proof
    let (canary_allocs, _) = count_thread_allocs(|| {
        let v: Vec<u8> = Vec::with_capacity(64);
        std::hint::black_box(v);
    });
    assert!(canary_allocs >= 1, "counting allocator canary failed");

    let dense_bytes =
        build_synthetic_dense_gguf(GgmlType::Q4K, 2, 256, 512, 8, 2, 32, 320, 128, true);
    let dense = Model::load(&dense_bytes, 128).expect("load dense q4k");
    let mut dst = dense.new_state();
    dense
        .forward_token(1, &mut dst, &serial, true)
        .expect("warmup");
    let (dense_allocs, r1) =
        count_thread_allocs(|| dense.forward_token(2, &mut dst, &serial, true));
    r1.expect("steady dense decode");
    assert_eq!(dense_allocs, 0, "dense decode must perform 0 heap allocs");

    let mut ist = ink.new_state();
    ink.forward_token(1, &mut ist, &serial, true)
        .expect("ink warmup");
    let (ink_allocs, r2) = count_thread_allocs(|| ink.forward_token(2, &mut ist, &serial, true));
    r2.expect("steady ink decode");
    assert_eq!(ink_allocs, 0, "inkling2 decode must perform 0 heap allocs");

    // Zero-alloc proof on standalone GQA + math kernels
    let q = vec![0.25f32; 16 * 128];
    let k = vec![f32_to_f16(0.1); 512 * 4 * 128];
    let v = vec![f32_to_f16(0.2); 512 * 4 * 128];
    let mut gqa_out = vec![0.0f32; 16 * 128];
    let mut norm_out = vec![0.0f32; 2048];
    let norm_x = vec![0.3f32; 2048];
    let norm_w = vec![1.0f32; 2048];
    let mut gate = vec![0.5f32; 2048];
    let up = vec![0.25f32; 2048];
    let mut sm = vec![0.1f32; 512];
    let mut head = vec![0.5f32; 128];
    let cos = vec![0.8f32; 64];
    let sin = vec![0.6f32; 64];
    let caps = SimdCaps::detect();
    let (kernel_allocs, ()) = count_thread_allocs(|| {
        gqa_attention_f16_grouped(
            &q,
            &k,
            &v,
            512,
            16,
            4,
            128,
            0.088,
            &mut gqa_out,
            caps,
            &serial,
        );
        rms_norm_slice(&norm_x, &norm_w, 1e-6, &mut norm_out, caps);
        apply_rope_in_place(&mut head, &cos, &sin, true, caps);
        silu_mul_in_place(&mut gate, &up, caps);
        softmax_in_place(&mut sm, caps);
    });
    assert_eq!(
        kernel_allocs, 0,
        "GQA + math hot paths must perform 0 heap allocs"
    );
}

#[test]
#[ignore = "paired release benchmark harness"]
fn bench_llm_attn_tok_hotpath() {
    let caps = SimdCaps::detect();
    let serial = SerialRunner;

    // 1. BPE Tokenizer (4 KiB and 32 KiB prompts, 4096-token vocab, 64+ specials)
    for pre in ["qwen4", "gpt-4o"] {
        let gguf_bytes = build_synthetic_bpe_gguf(pre, 4096);
        let gguf = GgufFile::parse(&gguf_bytes).expect("parse gguf");
        let t_load = Instant::now();
        let tok = Tokenizer::from_gguf(&gguf).expect("load tok");
        let load_us = t_load.elapsed().as_secs_f64() * 1e6;

        for (label, bytes_target, iters) in [("4KiB", 4096usize, 40usize), ("32KiB", 32768, 10)] {
            let prompt = make_long_prompt(bytes_target);
            let ids = tok.encode(&prompt);
            let hash = fnv1a_u32_slice(&ids);
            let t0 = Instant::now();
            let mut acc_len = 0usize;
            for _ in 0..iters {
                let enc = tok.encode(&prompt);
                acc_len += enc.len();
            }
            let enc_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let mut dec_buf = Vec::with_capacity(64);
            let t1 = Instant::now();
            let mut dec_bytes = 0usize;
            for _ in 0..iters {
                for &id in &ids {
                    dec_buf.clear();
                    tok.decode_token_bytes_into(id, &mut dec_buf);
                    dec_bytes += dec_buf.len();
                }
            }
            let dec_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            println!(
                "BENCH tok pre={pre} size={label} load_us={load_us:.1} enc_us={enc_us:.1} dec_us={dec_us:.1} n_tok={} hash={hash:#018x} check={}",
                ids.len(),
                acc_len + dec_bytes
            );
        }
    }

    // 2. Paired GQA KV-cache Attention (naive 3-pass vs KV-grouped Flash-GQA, realistic non-zero F16 KV)
    let mut rng = Lcg(0x60A4_BEEF);
    let (n_heads, n_kv_heads, head_dim) = (16usize, 4usize, 128usize);
    let kv_dim = n_kv_heads * head_dim;
    let q_vec: Vec<f32> = (0..n_heads * head_dim).map(|_| rng.next_f32()).collect();
    let k_max: Vec<u16> = (0..4096 * kv_dim)
        .map(|_| f32_to_f16(rng.next_f32() * 0.5))
        .collect();
    let v_max: Vec<u16> = (0..4096 * kv_dim)
        .map(|_| f32_to_f16(rng.next_f32() * 0.5))
        .collect();
    let mut out_ref = vec![0.0f32; n_heads * head_dim];
    let mut out_opt = vec![0.0f32; n_heads * head_dim];
    let attn_scale = 1.0 / f32_sqrt(head_dim as f32);

    for &seq_len in &[512usize, 2048, 4096] {
        let k_s = &k_max[..seq_len * kv_dim];
        let v_s = &v_max[..seq_len * kv_dim];
        let iters = if seq_len >= 4096 { 4 } else { 8 };
        naive_gqa_reference(
            &GqaRefInput {
                q: &q_vec,
                k_layer: k_s,
                v_layer: v_s,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                attn_scale,
                caps,
            },
            &mut out_ref,
        );
        gqa_attention_f16_grouped(
            &q_vec,
            k_s,
            v_s,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            attn_scale,
            &mut out_opt,
            caps,
            &serial,
        );
        let t0 = Instant::now();
        for _ in 0..iters {
            naive_gqa_reference(
                &GqaRefInput {
                    q: &q_vec,
                    k_layer: k_s,
                    v_layer: v_s,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    attn_scale,
                    caps,
                },
                &mut out_ref,
            );
            std::hint::black_box(&out_ref);
        }
        let naive_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            gqa_attention_f16_grouped(
                &q_vec,
                k_s,
                v_s,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                attn_scale,
                &mut out_opt,
                caps,
                &serial,
            );
            std::hint::black_box(&out_opt);
        }
        let opt_1w_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        println!(
            "BENCH gqa_attn_1w seq={seq_len} naive_us={naive_us:.1} opt_us={opt_1w_us:.1} speedup={:.2}x",
            naive_us / opt_1w_us
        );
    }

    // 3. Paired Math Primitives (scalar ref vs vectorized math.rs)
    let dim = 2048usize;
    let ffn = 8192usize;
    let seq = 2048usize;
    let x: Vec<f32> = (0..dim).map(|_| rng.next_f32()).collect();
    let w: Vec<f32> = (0..dim).map(|_| 0.8 + rng.next_f32() * 0.2).collect();
    let mut out = vec![0.0f32; dim];
    let gate_orig: Vec<f32> = (0..ffn).map(|_| rng.next_f32() * 3.0).collect();
    let up: Vec<f32> = (0..ffn).map(|_| rng.next_f32()).collect();
    let mut gate = gate_orig.clone();
    let scores_orig: Vec<f32> = (0..seq).map(|_| rng.next_f32() * 4.0).collect();
    let mut scores = scores_orig.clone();
    let head_orig: Vec<f32> = (0..128).map(|_| rng.next_f32()).collect();
    let cos: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).cos()).collect();
    let sin: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
    let mut head = head_orig.clone();

    let iters = 400usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut ss = 0.0f32;
        for &v in &x {
            ss += v * v;
        }
        let sc = 1.0 / f32_sqrt(ss / (dim as f32) + 1e-6);
        for i in 0..dim {
            out[i] = x[i] * sc * w[i];
        }
        std::hint::black_box(&out);
    }
    let rms_ref_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    let t0b = Instant::now();
    for _ in 0..iters {
        rms_norm_slice(&x, &w, 1e-6, &mut out, caps);
        std::hint::black_box(&out);
    }
    let rms_opt_us = t0b.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let t1 = Instant::now();
    for _ in 0..iters {
        gate.copy_from_slice(&gate_orig);
        for i in 0..ffn {
            gate[i] = silu(gate[i]) * up[i];
        }
        std::hint::black_box(&gate);
    }
    let silu_ref_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    let t1b = Instant::now();
    for _ in 0..iters {
        gate.copy_from_slice(&gate_orig);
        silu_mul_in_place(&mut gate, &up, caps);
        std::hint::black_box(&gate);
    }
    let silu_opt_us = t1b.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let t2 = Instant::now();
    for _ in 0..iters {
        scores.copy_from_slice(&scores_orig);
        let mut mx = f32::NEG_INFINITY;
        for &s in &scores {
            if s > mx {
                mx = s;
            }
        }
        let mut sum = 0.0f32;
        for s in scores.iter_mut() {
            let e = f32_exp(*s - mx);
            *s = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for s in scores.iter_mut() {
            *s *= inv;
        }
        std::hint::black_box(&scores);
    }
    let sm_ref_us = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    let t2b = Instant::now();
    for _ in 0..iters {
        scores.copy_from_slice(&scores_orig);
        softmax_in_place(&mut scores, caps);
        std::hint::black_box(&scores);
    }
    let sm_opt_us = t2b.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let t3 = Instant::now();
    for _ in 0..iters {
        for _ in 0..32 {
            head.copy_from_slice(&head_orig);
            for i in 0..64 {
                let a = head[i];
                let b = head[i + 64];
                head[i] = a * cos[i] - b * sin[i];
                head[i + 64] = a * sin[i] + b * cos[i];
            }
            std::hint::black_box(&head);
        }
    }
    let rope_ref_us = t3.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    let t3b = Instant::now();
    for _ in 0..iters {
        for _ in 0..32 {
            head.copy_from_slice(&head_orig);
            apply_rope_in_place(&mut head, &cos, &sin, true, caps);
            std::hint::black_box(&head);
        }
    }
    let rope_opt_us = t3b.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    println!(
        "BENCH math_rms_2048 ref_us={rms_ref_us:.2} opt_us={rms_opt_us:.2} speedup={:.2}x",
        rms_ref_us / rms_opt_us
    );
    println!(
        "BENCH math_silu_mul_8192 ref_us={silu_ref_us:.2} opt_us={silu_opt_us:.2} speedup={:.2}x",
        silu_ref_us / silu_opt_us
    );
    println!(
        "BENCH math_softmax_2048 ref_us={sm_ref_us:.2} opt_us={sm_opt_us:.2} speedup={:.2}x",
        sm_ref_us / sm_opt_us
    );
    println!(
        "BENCH math_rope_32x128 ref_us={rope_ref_us:.2} opt_us={rope_opt_us:.2} speedup={:.2}x",
        rope_ref_us / rope_opt_us
    );

    // 4. End-to-end Dense Q4K 8-token prefill & Inkling-2 Looped step (1w clean, zero spin noise)
    let dense_bytes =
        build_synthetic_dense_gguf(GgmlType::Q4K, 1, 512, 1024, 16, 4, 128, 320, 4096, true);
    let dense = Model::load(&dense_bytes, 4096).expect("load dense gqa");
    let mut state = dense.new_state();
    let batch8 = [11u32, 22, 33, 44, 55, 66, 77, 88];
    state.set_pos(256);
    dense
        .forward_batch(&batch8, &mut state, &serial, LogitsMode::Last, false)
        .expect("warmup batch8");
    let t_b8 = Instant::now();
    for _ in 0..8 {
        state.set_pos(256);
        dense
            .forward_batch(&batch8, &mut state, &serial, LogitsMode::Last, false)
            .expect("batch8");
    }
    let batch8_1w_us = t_b8.elapsed().as_secs_f64() * 1e6 / 8.0;
    let t_s8 = Instant::now();
    for _ in 0..8 {
        state.set_pos(256);
        for (i, &tok) in batch8.iter().enumerate() {
            dense
                .forward_token(tok, &mut state, &serial, i + 1 == batch8.len())
                .expect("serial8");
        }
    }
    let serial8_1w_us = t_s8.elapsed().as_secs_f64() * 1e6 / 8.0;
    println!(
        "BENCH dense_q4k_prefill8_1w serial_us={serial8_1w_us:.1} batch_us={batch8_1w_us:.1} speedup={:.2}x",
        serial8_1w_us / batch8_1w_us
    );

    let ink_bytes = build_synthetic_inkling2_loop_gguf(512);
    let ink = Model::load(&ink_bytes, 512).expect("load ink");
    let mut ist = ink.new_state();
    ist.set_pos(255);
    ink.forward_token(7, &mut ist, &serial, true)
        .expect("ink warmup");
    let t_ib1 = Instant::now();
    for i in 0..8usize {
        ist.set_pos(255);
        ink.forward_token(((i * 7 + 3) % 256) as u32, &mut ist, &serial, true)
            .expect("ink decode");
    }
    let ink_b1_1w_us = t_ib1.elapsed().as_secs_f64() * 1e6 / 8.0;
    let spec6 = [15u32, 25, 35, 45, 55, 65];
    ist.set_pos(256);
    ink.forward_batch(&spec6, &mut ist, &serial, LogitsMode::All, true)
        .expect("ink spec warmup");
    let t_ib6 = Instant::now();
    for _ in 0..6 {
        ist.set_pos(256);
        ink.forward_batch(&spec6, &mut ist, &serial, LogitsMode::All, true)
            .expect("ink spec");
    }
    let ink_b6_1w_us = t_ib6.elapsed().as_secs_f64() * 1e6 / 6.0;
    println!(
        "BENCH inkling2_loop_1w b1_seq256_us={ink_b1_1w_us:.1} b6_seq256_us={ink_b6_1w_us:.1} b6_per_tok={:.1}",
        ink_b6_1w_us / 6.0
    );

    // 5. Multi-threaded 4-worker GQA attention (isolated pool, dropped cleanly at scope end)
    {
        let pool4 = SpinPoolRunner::new(4);
        for &seq_len in &[512usize, 2048, 4096] {
            let k_s = &k_max[..seq_len * kv_dim];
            let v_s = &v_max[..seq_len * kv_dim];
            let iters = if seq_len >= 4096 { 4 } else { 8 };
            gqa_attention_f16_grouped(
                &q_vec,
                k_s,
                v_s,
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                attn_scale,
                &mut out_opt,
                caps,
                &pool4,
            );
            let t0 = Instant::now();
            for _ in 0..iters {
                gqa_attention_f16_grouped(
                    &q_vec,
                    k_s,
                    v_s,
                    seq_len,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    attn_scale,
                    &mut out_opt,
                    caps,
                    &pool4,
                );
                std::hint::black_box(&out_opt);
            }
            let us_4w = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            println!("BENCH gqa_attn_4w seq={seq_len} opt_us={us_4w:.1}");
        }
    }
}
