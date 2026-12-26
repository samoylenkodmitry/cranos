use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_llm::dflash2::{DFlash2DraftQuery, DFlash2Model};
use cranos_llm::gguf::{GgmlType, GgufFile, GgufValue};
use cranos_llm::inkling2::LogitsMode;
use cranos_llm::math::{f32_exp, f64_pow, f64_sin_cos};
use cranos_llm::model::{Model, Sampler, SerialRunner};
use cranos_llm::moe_dispatch::{
    EXP_DESC_BYTES, MOE_MAX_BATCH, MOE_MAX_EXPERTS, MOE_TOP_K, MoeDispatchScratch,
};
use cranos_llm::routecrack::{
    RC2_DRAFTLESS_ARBITER, RC2_MAX_DRAFT, Rc2StepFeatures, RouteCrackEngine, predict_accept_prob,
    select_top_k_indices,
};
use cranos_llm::tokenizer::{
    ChatMessage, ChatRole, ChatToolCall, EncodeScratch, Tokenizer, Utf8StreamDecoder,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
            }
        });
        out
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    // Pre-touch thread-local cells so lazy TLS init never runs inside the tracked region.
    TRACKING.with(|t| t.set(false));
    THREAD_ALLOCS.with(|c| c.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let count = THREAD_ALLOCS.with(|c| c.get());
    (count, out)
}

fn assert_canary_active() {
    let (n, v) = measure_allocs(|| {
        let mut buf = Vec::<u8>::with_capacity(64);
        buf.push(0x5A);
        black_box(buf)
    });
    assert!(
        n >= 1 && v.len() == 1,
        "CountingAlloc canary failed to observe allocation (count={n})"
    );
}

fn validate_json_syntax(input: &str) -> Result<(), String> {
    struct Parser<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.b.len()
                && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t')
            {
                self.pos += 1;
            }
        }
        fn parse_value(&mut self) -> Result<(), String> {
            self.skip_ws();
            if self.pos >= self.b.len() {
                return Err(String::from("unexpected EOF"));
            }
            match self.b[self.pos] {
                b'{' => self.parse_object(),
                b'[' => self.parse_array(),
                b'"' => self.parse_string(),
                b't' => self.expect_lit(b"true"),
                b'f' => self.expect_lit(b"false"),
                b'n' => self.expect_lit(b"null"),
                b'-' | b'0'..=b'9' => self.parse_number(),
                c => Err(format!("unexpected byte 0x{c:02x} at {}", self.pos)),
            }
        }
        fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
            if self.b[self.pos..].starts_with(lit) {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(format!("expected literal at {}", self.pos))
            }
        }
        fn parse_string(&mut self) -> Result<(), String> {
            if self.b.get(self.pos) != Some(&b'"') {
                return Err(String::from("expected '\"'"));
            }
            self.pos += 1;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                self.pos += 1;
                if c == b'"' {
                    return Ok(());
                }
                if c == b'\\' {
                    if self.pos >= self.b.len() {
                        return Err(String::from("unterminated escape"));
                    }
                    self.pos += 1;
                }
            }
            Err(String::from("unterminated string"))
        }
        fn parse_number(&mut self) -> Result<(), String> {
            if self.b.get(self.pos) == Some(&b'-') {
                self.pos += 1;
            }
            let start = self.pos;
            while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == start {
                return Err(format!("missing digits at {}", self.pos));
            }
            if self.b.get(self.pos) == Some(&b'.') {
                self.pos += 1;
                let frac = self.pos;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                if self.pos == frac {
                    return Err(format!("missing fractional digits at {}", self.pos));
                }
            }
            Ok(())
        }
        fn parse_object(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b'}') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.skip_ws();
                self.parse_string()?;
                self.skip_ws();
                if self.b.get(self.pos) != Some(&b':') {
                    return Err(format!("expected ':' at {}", self.pos));
                }
                self.pos += 1;
                self.parse_value()?;
                self.skip_ws();
                match self.b.get(self.pos) {
                    Some(&b',') => self.pos += 1,
                    Some(&b'}') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
                }
            }
        }
        fn parse_array(&mut self) -> Result<(), String> {
            self.pos += 1;
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b']') {
                self.pos += 1;
                return Ok(());
            }
            loop {
                self.parse_value()?;
                self.skip_ws();
                match self.b.get(self.pos) {
                    Some(&b',') => self.pos += 1,
                    Some(&b']') => {
                        self.pos += 1;
                        return Ok(());
                    }
                    _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
                }
            }
        }
    }
    let mut p = Parser {
        b: input.as_bytes(),
        pos: 0,
    };
    p.parse_value()?;
    p.skip_ws();
    if p.pos != p.b.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(())
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        let v = (self.next_u32() & 0x00FF_FFFF) as f32 / ((1u32 << 24) as f32);
        v * 2.0 - 1.0
    }
}

struct GgufBuilder {
    version: u32,
    kvs: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
}

impl GgufBuilder {
    fn new(version: u32) -> Self {
        Self {
            version,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }
    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    fn kv_u32(&mut self, k: &str, v: u32) {
        self.kvs
            .push((String::from(k), 4, v.to_le_bytes().to_vec()));
    }
    fn kv_f32(&mut self, k: &str, v: f32) {
        self.kvs
            .push((String::from(k), 6, v.to_le_bytes().to_vec()));
    }
    fn kv_bool(&mut self, k: &str, v: bool) {
        self.kvs.push((String::from(k), 7, vec![u8::from(v)]));
    }
    fn kv_str(&mut self, k: &str, v: &str) {
        let mut buf = Vec::with_capacity(8 + v.len());
        Self::push_str(&mut buf, v);
        self.kvs.push((String::from(k), 8, buf));
    }
    fn kv_str_array(&mut self, k: &str, vals: &[String]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_str(&mut buf, s);
        }
        self.kvs.push((String::from(k), 9, buf));
    }
    fn kv_i32_array(&mut self, k: &str, vals: &[i32]) {
        let mut buf = Vec::with_capacity(12 + vals.len() * 4);
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push((String::from(k), 9, buf));
    }
    fn kv_u64_array(&mut self, k: &str, vals: &[u64]) {
        let mut buf = Vec::with_capacity(12 + vals.len() * 8);
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.kvs.push((String::from(k), 9, buf));
    }
    fn add_tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType, data: Vec<u8>) {
        self.tensors
            .push((String::from(name), dims.to_vec(), ty, data));
    }
    fn build(&self) -> Vec<u8> {
        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, ty, val) in &self.kvs {
            Self::push_str(&mut out, k);
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(val);
        }
        let mut rel = 0usize;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (name, dims, ty, data) in &self.tensors {
            Self::push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&(rel as u64).to_le_bytes());
            offsets.push(rel);
            let padded = (data.len() + align - 1) & !(align - 1);
            rel += padded;
        }
        let data_base = (out.len() + align - 1) & !(align - 1);
        out.resize(data_base, 0);
        for (idx, (_, _, _, data)) in self.tensors.iter().enumerate() {
            let start = data_base + offsets[idx];
            if out.len() < start {
                out.resize(start, 0);
            }
            out.extend_from_slice(data);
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
        b2c[b] = char::from_u32(cp).unwrap_or('?');
    }
    b2c
}

fn build_synthetic_tokenizer_gguf(pre: &str, extra_vocab: usize) -> Vec<u8> {
    let b2c = gpt2_byte_to_char();
    let mut tokens: Vec<String> = Vec::with_capacity(300 + extra_vocab);
    let mut types: Vec<i32> = Vec::with_capacity(300 + extra_vocab);
    let mut merges: Vec<String> = Vec::new();
    for ch in b2c {
        let mut s = String::new();
        s.push(ch);
        tokens.push(s);
        types.push(1);
    }

    let mut add_merge = |a: &str, b: &str| {
        let merged = format!("{a}{b}");
        if !tokens.iter().any(|t| t == &merged) {
            tokens.push(merged);
            types.push(1);
        }
        merges.push(format!("{a} {b}"));
    };

    // Multi-level cascading merges exercising short (<32B) and long (>=32B) BPE chunks.
    add_merge("a", "b");
    add_merge("c", "d");
    add_merge("ab", "cd");
    add_merge("e", "f");
    add_merge("abcd", "ef");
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
    add_merge("r", "e");
    add_merge("re", "s");
    add_merge("res", "u");
    add_merge("resu", "l");
    add_merge("resul", "t");
    add_merge("a", "a");
    add_merge("aa", "aa");
    add_merge("aaaa", "aaaa");
    add_merge("i", "n");
    add_merge("in", "g");
    add_merge("\u{0120}", "w");
    add_merge("\u{0120}w", "o");
    add_merge("\u{0120}wo", "r");
    add_merge("\u{0120}wor", "l");
    add_merge("\u{0120}worl", "d");

    for sp in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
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

    for i in 0..extra_vocab {
        tokens.push(format!("vt_{i:05}"));
        types.push(1);
    }

    let mut b = GgufBuilder::new(3);
    b.kv_str("tokenizer.ggml.pre", pre);
    b.kv_str_array("tokenizer.ggml.tokens", &tokens);
    b.kv_str_array("tokenizer.ggml.merges", &merges);
    b.kv_i32_array("tokenizer.ggml.token_type", &types);
    b.kv_bool("tokenizer.ggml.add_bos_token", false);
    b.kv_u32("tokenizer.ggml.eos_token_id", (tokens.len() - 1) as u32);
    b.build()
}

fn fill_f32_bytes(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&(rng.next_f32() * scale).to_le_bytes());
    }
    out
}

fn fill_q8_0_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let blocks_per_row = cols / 32;
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(rows * blocks_per_row * 34);
    let d_f16: u16 = 0x2C00; // 0.0625
    for _ in 0..(rows * blocks_per_row) {
        out.extend_from_slice(&d_f16.to_le_bytes());
        for _ in 0..32 {
            let q = ((rng.next_u32() % 17) as i8) - 8;
            out.push(q as u8);
        }
    }
    out
}

fn build_dense_model_gguf(version: u32, max_seq: usize) -> Vec<u8> {
    let arch = "qwen3";
    let n_layers = 2usize;
    let embed = 32usize;
    let ffn = 64usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 8usize;
    let vocab = 320usize;

    let b2c = gpt2_byte_to_char();
    let mut tokens: Vec<String> = Vec::with_capacity(vocab);
    for ch in b2c {
        let mut s = String::new();
        s.push(ch);
        tokens.push(s);
    }
    while tokens.len() < vocab {
        tokens.push(format!("tok_{}", tokens.len()));
    }

    let mut b = GgufBuilder::new(version);
    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "SynthDenseQwen3");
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
    b.kv_str_array("tokenizer.ggml.tokens", &tokens);
    b.kv_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

    b.add_tensor(
        "token_embd.weight",
        &[embed, vocab],
        GgmlType::F32,
        fill_f32_bytes(embed * vocab, 11, 0.2),
    );
    b.add_tensor(
        "output_norm.weight",
        &[embed],
        GgmlType::F32,
        fill_f32_bytes(embed, 12, 1.0),
    );
    b.add_tensor(
        "output.weight",
        &[embed, vocab],
        GgmlType::F32,
        fill_f32_bytes(embed * vocab, 13, 0.15),
    );

    for l in 0..n_layers {
        let s = (l as u64 + 1) * 100;
        b.add_tensor(
            &format!("blk.{l}.attn_norm.weight"),
            &[embed],
            GgmlType::F32,
            fill_f32_bytes(embed, s + 1, 1.0),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_q.weight"),
            &[embed, n_heads * head_dim],
            GgmlType::F32,
            fill_f32_bytes(embed * n_heads * head_dim, s + 2, 0.15),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_k.weight"),
            &[embed, n_kv_heads * head_dim],
            GgmlType::F32,
            fill_f32_bytes(embed * n_kv_heads * head_dim, s + 3, 0.15),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_v.weight"),
            &[embed, n_kv_heads * head_dim],
            GgmlType::F32,
            fill_f32_bytes(embed * n_kv_heads * head_dim, s + 4, 0.15),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_output.weight"),
            &[n_heads * head_dim, embed],
            GgmlType::F32,
            fill_f32_bytes(n_heads * head_dim * embed, s + 5, 0.15),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_norm.weight"),
            &[embed],
            GgmlType::F32,
            fill_f32_bytes(embed, s + 6, 1.0),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_gate.weight"),
            &[embed, ffn],
            GgmlType::F32,
            fill_f32_bytes(embed * ffn, s + 7, 0.15),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_up.weight"),
            &[embed, ffn],
            GgmlType::F32,
            fill_f32_bytes(embed * ffn, s + 8, 0.15),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_down.weight"),
            &[ffn, embed],
            GgmlType::F32,
            fill_f32_bytes(ffn * embed, s + 9, 0.15),
        );
    }
    b.build()
}

fn build_dflash2_gguf(
    rank: usize,
    top_k: usize,
    vocab: usize,
    mat_ty: GgmlType,
    extra_tok_array: usize,
) -> Vec<u8> {
    let n_layers = 2usize;
    let dim = 32usize;
    let ff = 64usize;
    let mut b = GgufBuilder::new(3);
    b.kv_str("general.architecture", "dflash");
    b.kv_u32("dflash.block_count", n_layers as u32);
    b.kv_u32("dflash.embedding_length", dim as u32);
    b.kv_u32("dflash.feed_forward_length", ff as u32);
    b.kv_u32("dflash.attention.head_count", 4);
    b.kv_u32("dflash.attention.head_count_kv", 2);
    b.kv_u32("dflash.attention.key_length", 8);
    b.kv_u32("dflash.rope.dimension_count", 8);
    b.kv_u32("dflash.block_size", 8);
    b.kv_u32("dflash.selector_rank", rank as u32);
    b.kv_u32("dflash.selector_top_k", top_k as u32);
    b.kv_bool("dflash.attention.causal", true);
    b.kv_u64_array("dflash.target_layers", &[4, 8, 12, 16, 20]);

    if extra_tok_array > 0 {
        let toks: Vec<String> = (0..extra_tok_array)
            .map(|i| format!("tok_{i:05}"))
            .collect();
        b.kv_str_array("tokenizer.ggml.tokens", &toks);
        let merges: Vec<String> = (0..extra_tok_array)
            .map(|i| format!("tok_{i:05} tok_{i:05}"))
            .collect();
        b.kv_str_array("tokenizer.ggml.merges", &merges);
    }

    let make_mat = |rows: usize, cols: usize, seed: u64| match mat_ty {
        GgmlType::Q8_0 => fill_q8_0_bytes(rows, cols, seed),
        _ => fill_f32_bytes(rows * cols, seed, 0.25),
    };

    b.add_tensor(
        "selector_hidden.weight",
        &[dim, rank],
        mat_ty,
        make_mat(rank, dim, 501),
    );
    b.add_tensor(
        "selector_predecessor.weight",
        &[rank, vocab],
        mat_ty,
        make_mat(vocab, rank, 502),
    );
    b.add_tensor(
        "selector_successor.weight",
        &[rank, vocab],
        mat_ty,
        make_mat(vocab, rank, 503),
    );
    b.add_tensor("fc.weight", &[dim, dim], mat_ty, make_mat(dim, dim, 504));
    b.add_tensor(
        "enc.output_norm.weight",
        &[dim],
        GgmlType::F32,
        fill_f32_bytes(dim, 505, 1.0),
    );
    b.add_tensor(
        "output_norm.weight",
        &[dim],
        GgmlType::F32,
        fill_f32_bytes(dim, 506, 1.0),
    );

    for il in 0..n_layers {
        let s = 700 + (il as u64) * 30;
        b.add_tensor(
            &format!("blk.{il}.attn_norm.weight"),
            &[dim],
            GgmlType::F32,
            fill_f32_bytes(dim, s + 1, 1.0),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_conv_base"),
            &[dim * 4],
            GgmlType::F32,
            fill_f32_bytes(dim * 4, s + 2, 0.2),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_conv_proj.weight"),
            &[dim, dim],
            mat_ty,
            make_mat(dim, dim, s + 3),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_q.weight"),
            &[dim, dim],
            mat_ty,
            make_mat(dim, dim, s + 4),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_k.weight"),
            &[dim, dim],
            mat_ty,
            make_mat(dim, dim, s + 5),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_v.weight"),
            &[dim, dim],
            mat_ty,
            make_mat(dim, dim, s + 6),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_output.weight"),
            &[dim, dim],
            mat_ty,
            make_mat(dim, dim, s + 7),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_q_norm.weight"),
            &[8],
            GgmlType::F32,
            fill_f32_bytes(8, s + 8, 1.0),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_k_norm.weight"),
            &[8],
            GgmlType::F32,
            fill_f32_bytes(8, s + 9, 1.0),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_norm.weight"),
            &[dim],
            GgmlType::F32,
            fill_f32_bytes(dim, s + 10, 1.0),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_conv_base"),
            &[dim * 4],
            GgmlType::F32,
            fill_f32_bytes(dim * 4, s + 11, 0.2),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_conv_proj.weight"),
            &[dim, dim],
            mat_ty,
            make_mat(dim, dim, s + 12),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_gate.weight"),
            &[dim, ff],
            mat_ty,
            make_mat(ff, dim, s + 13),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_up.weight"),
            &[dim, ff],
            mat_ty,
            make_mat(ff, dim, s + 14),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_down.weight"),
            &[ff, dim],
            mat_ty,
            make_mat(dim, ff, s + 15),
        );
    }
    b.build()
}

fn ref_argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn ref_sampler_sample(
    logits: &mut [f32],
    recent_tokens: &[u32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,
    rng_state: &mut u64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if repeat_penalty > 1.0 {
        let start = recent_tokens.len().saturating_sub(64);
        let window = &recent_tokens[start..];
        let mut seen = [u32::MAX; 64];
        let mut n_seen = 0usize;
        for &tok in window {
            if seen[..n_seen].contains(&tok) {
                continue;
            }
            if n_seen < seen.len() {
                seen[n_seen] = tok;
                n_seen += 1;
            }
            let idx = tok as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= repeat_penalty;
                } else {
                    logits[idx] *= repeat_penalty;
                }
            }
        }
    }
    if !temperature.is_finite() || temperature <= 0.01 || top_k <= 1 {
        return ref_argmax(logits);
    }
    let k = top_k.min(64).min(logits.len());
    let mut top: [(usize, f32); 64] = [(0, f32::NEG_INFINITY); 64];
    for (i, &v) in logits.iter().take(k).enumerate() {
        if v > f32::NEG_INFINITY {
            top[i] = (i, v);
        }
    }
    for (i, &v) in logits.iter().enumerate().skip(k) {
        let mut min_j = 0usize;
        let mut min_v = top[0].1;
        for (j, item) in top.iter().enumerate().take(k).skip(1) {
            if item.1 < min_v {
                min_v = item.1;
                min_j = j;
            }
        }
        if v > min_v {
            top[min_j] = (i, v);
        }
    }
    let cand = &mut top[..k];
    cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_v = cand[0].1;
    if !max_v.is_finite() {
        return cand[0].0 as u32;
    }
    let inv_t = 1.0 / temperature;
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
    let mut cum = 0.0f32;
    let mut cut = k;
    for (i, p) in probs.iter_mut().take(k).enumerate() {
        *p /= sum;
        cum += *p;
        if cum >= top_p {
            cut = i + 1;
            break;
        }
    }
    let mut x = *rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng_state = x;
    let r = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * cum;
    let mut acc = 0.0f32;
    for i in 0..cut {
        acc += probs[i];
        if r <= acc {
            return cand[i].0 as u32;
        }
    }
    cand[0].0 as u32
}

fn ref_select_top_k(scores: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut pairs: Vec<(usize, f32)> = scores
        .iter()
        .enumerate()
        .filter(|&(_, v)| !v.is_nan())
        .map(|(i, &v)| (i, v))
        .collect();
    pairs.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    pairs.truncate(k.min(scores.len()));
    (
        pairs.iter().map(|p| p.0).collect(),
        pairs.iter().map(|p| p.1).collect(),
    )
}

#[allow(clippy::type_complexity)]
fn ref_moe_plan(
    b_tok: usize,
    top_idx: &[u32],
    top_w: &[f32],
    spec_budget: usize,
    has_gpu_cache: bool,
    merged_gu: bool,
    mut lookup_hit: impl FnMut(usize, u16) -> Option<(u64, u64, u64)>,
) -> (
    usize,
    usize,
    Vec<u8>,
    Vec<usize>,
    Vec<u32>,
    Vec<[f32; MOE_MAX_BATCH]>,
) {
    let b = b_tok.min(MOE_MAX_BATCH);
    let mut eid_to_u = [-1i8; MOE_MAX_EXPERTS];
    let mut u_eid = Vec::new();
    let mut u_mask = Vec::new();
    let mut u_w: Vec<[f32; MOE_MAX_BATCH]> = Vec::new();
    let mut u_wsum = Vec::new();
    for t in 0..b {
        for s in 0..MOE_TOP_K {
            let eid = (top_idx[t * MOE_TOP_K + s] as usize).min(MOE_MAX_EXPERTS - 1);
            let w = top_w[t * MOE_TOP_K + s];
            let u = if eid_to_u[eid] >= 0 {
                eid_to_u[eid] as usize
            } else {
                let nu = u_eid.len();
                eid_to_u[eid] = nu as i8;
                u_eid.push(eid);
                u_mask.push(0u32);
                u_w.push([0.0; MOE_MAX_BATCH]);
                u_wsum.push(0.0f32);
                nu
            };
            u_mask[u] |= 1u32 << t;
            u_w[u][t] = w;
            u_wsum[u] += w;
        }
    }
    let n_uniq = u_eid.len();
    let mut u_hit = Vec::with_capacity(n_uniq);
    for u in 0..n_uniq {
        u_hit.push(lookup_hit(u_eid[u], u_mask[u].count_ones() as u16));
    }
    let mut keep = vec![true; n_uniq];
    if b > 1 && spec_budget > 0 && n_uniq > spec_budget {
        let mut pinned = 0usize;
        let mut cand = Vec::new();
        for u in 0..n_uniq {
            if (u_mask[u] & 1) != 0 {
                pinned += 1;
            } else {
                cand.push(u);
                keep[u] = false;
            }
        }
        let extra = spec_budget.saturating_sub(pinned);
        for a_i in 0..extra.min(cand.len()) {
            let mut best = a_i;
            for b_i in (a_i + 1)..cand.len() {
                let ub = cand[b_i];
                let ubest = cand[best];
                if u_wsum[ub] > u_wsum[ubest]
                    || (u_wsum[ub] == u_wsum[ubest]
                        && u_hit[ub].is_some()
                        && u_hit[ubest].is_none())
                {
                    best = b_i;
                }
            }
            cand.swap(a_i, best);
            keep[cand[a_i]] = true;
        }
        for t in 1..b {
            let mut sw = 0.0f32;
            for u in 0..n_uniq {
                if keep[u] && ((u_mask[u] >> t) & 1) != 0 {
                    sw += u_w[u][t];
                }
            }
            if sw > 0.0 && (sw - 1.0).abs() > 1e-5 {
                let inv = 1.0 / sw;
                for u in 0..n_uniq {
                    if keep[u] && ((u_mask[u] >> t) & 1) != 0 {
                        u_w[u][t] *= inv;
                    }
                }
            }
        }
    }
    let mut desc = vec![0u8; EXP_DESC_BYTES];
    let mut uva_tmp = Vec::new();
    let mut msk_tmp = Vec::new();
    let mut hit_cnt = 0usize;
    let mut miss_eids = Vec::new();
    let mut miss_masks = Vec::new();
    let mut miss_w = Vec::new();
    for u in 0..n_uniq {
        if !keep[u] {
            continue;
        }
        if let Some((gva, uva, dva)) = u_hit[u] {
            desc[hit_cnt * 8..hit_cnt * 8 + 8].copy_from_slice(&gva.to_le_bytes());
            if merged_gu {
                uva_tmp.push(uva);
                msk_tmp.push(u_mask[u]);
            } else {
                desc[512 + hit_cnt * 8..512 + hit_cnt * 8 + 8].copy_from_slice(&uva.to_le_bytes());
            }
            desc[1024 + hit_cnt * 8..1024 + hit_cnt * 8 + 8].copy_from_slice(&dva.to_le_bytes());
            desc[1536 + hit_cnt * 4..1536 + hit_cnt * 4 + 4]
                .copy_from_slice(&u_mask[u].to_le_bytes());
            for (t, &w) in u_w[u].iter().enumerate() {
                let p = 2048 + hit_cnt * MOE_MAX_BATCH * 4 + t * 4;
                desc[p..p + 4].copy_from_slice(&w.to_bits().to_le_bytes());
            }
            hit_cnt += 1;
        } else {
            miss_eids.push(u_eid[u]);
            miss_masks.push(u_mask[u]);
            miss_w.push(u_w[u]);
        }
    }
    if has_gpu_cache && hit_cnt > 0 && merged_gu {
        for k in 0..hit_cnt {
            desc[(hit_cnt + k) * 8..(hit_cnt + k) * 8 + 8]
                .copy_from_slice(&uva_tmp[k].to_le_bytes());
            desc[1536 + (hit_cnt + k) * 4..1536 + (hit_cnt + k) * 4 + 4]
                .copy_from_slice(&msk_tmp[k].to_le_bytes());
        }
    }
    (
        hit_cnt,
        miss_eids.len(),
        desc,
        miss_eids,
        miss_masks,
        miss_w,
    )
}

#[test]
fn parity_tokenizer_gguf_and_model_across_all_edge_cases() {
    // 1. Tokenizer flat-arena load, cached short-BPE merges, Qwen4/ChatML templates, UTF-8 streaming.
    let tok_gguf_bytes = build_synthetic_tokenizer_gguf("qwen4", 4_096);
    let gguf = GgufFile::parse(&tok_gguf_bytes).expect("parse tokenizer GGUF");
    let (load_allocs, tok) = measure_allocs(|| Tokenizer::from_gguf(&gguf).expect("load tok"));
    assert_eq!(
        tok.vocab_size(),
        gguf.get_str_slice("tokenizer.ggml.tokens").unwrap().len()
    );
    // Flat contiguous arena avoids 4,000+ per-token String allocations (should be ~10 allocations total).
    assert!(
        load_allocs < 64,
        "expected flat-arena Tokenizer::from_gguf < 64 allocs for 4K+ vocab, got {load_allocs}"
    );

    let samples = [
        "abcdef the world compute result aaaaaaaaaaaaaaaa",
        "don't you're we've I'm they'll he'd\r\n\n  compute_result_abcdef!",
        "<|im_start|>user\nHello Привет 世界 🚀\n<|im_end|>",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", // >= 32B heap path
        "a b c\n\r\n1234567890!@#$%^&*()_+-=[]{}|;:',.<>/?",
    ];
    let mut scratch = EncodeScratch::new();
    let mut ids_fast = Vec::new();
    let mut byte_scratch = Vec::with_capacity(256);
    let mut dec = Utf8StreamDecoder::default();
    let mut decoded = String::with_capacity(256);
    let mut slice_buf = [0u8; 64];

    for text in samples {
        ids_fast.clear();
        tok.encode_with_scratch(text, &mut ids_fast, &mut scratch);
        let ids_plain = tok.encode(text);
        assert_eq!(ids_fast, ids_plain, "scratch vs plain encode mismatch");

        decoded.clear();
        dec.clear();
        tok.decode_tokens_into(&ids_fast, &mut byte_scratch, &mut dec, &mut decoded);
        if !text.contains("<|im_") {
            assert_eq!(decoded, text, "BPE round-trip mismatch for {text:?}");
        }

        // Verify decode_token_bytes_to_slice matches decode_token_bytes_into bit-for-bit.
        for &id in &ids_fast {
            let expected = tok.decode_token_bytes(id);
            let n = tok.decode_token_bytes_to_slice(id, &mut slice_buf);
            assert_eq!(&slice_buf[..n], expected.as_slice());
            if !expected.is_empty() {
                let trunc = tok.decode_token_bytes_to_slice(id, &mut slice_buf[..1]);
                assert_eq!(trunc, 1);
                assert_eq!(slice_buf[0], expected[0]);
            }
        }
    }

    // Verify cold Utf8StreamDecoder performs ZERO heap allocations even on byte-by-byte 4-byte emoji + invalid bytes!
    let utf8_mixed: &[u8] = b"Hi \xF0\x9F\x9A\x80 \xD0\x9F\xD1\x80 \xE4\xB8\x96 \xFF\xFE ok!";
    let mut out_stream = String::with_capacity(128);
    let (stream_allocs, ()) = measure_allocs(|| {
        let mut cold_dec = Utf8StreamDecoder::default();
        for b in utf8_mixed.chunks(1) {
            cold_dec.push_bytes_into(b, &mut out_stream);
        }
    });
    assert_eq!(
        stream_allocs, 0,
        "cold Utf8StreamDecoder must allocate 0 bytes"
    );
    assert_eq!(out_stream, "Hi 🚀 Пр 世 \u{FFFD}\u{FFFD} ok!");

    // OpenAI message template round-trip parity.
    let msgs = vec![
        ChatMessage {
            role: ChatRole::System,
            content: String::from("Be concise."),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::User,
            content: String::from("Compute result"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning: Some(String::from("Call tool")),
            tool_calls: vec![ChatToolCall {
                id: String::from("call_1"),
                name: String::from("add"),
                params: vec![(String::from("x"), String::from("2"))],
                raw_arguments: String::from("{\"x\":2}"),
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: String::from("4"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(String::from("call_1")),
        },
    ];
    let mut oa_ids = Vec::new();
    tok.encode_openai_messages_into(&msgs, None, true, Some("high"), &mut oa_ids, &mut scratch);
    assert_eq!(
        oa_ids,
        tok.encode_openai_messages(&msgs, None, true, Some("high"))
    );

    // 2. GGUF v2 + v3 parsing, parse_without_tokenizer, stack layer/arch lookups, summary JSON.
    let mut json = String::with_capacity(256);
    for ver in [2u32, 3u32] {
        let model_bytes = build_dense_model_gguf(ver, 128);
        let full = GgufFile::parse(&model_bytes).expect("full GGUF parse");
        let slim = GgufFile::parse_without_tokenizer(&model_bytes).expect("slim GGUF parse");
        assert_eq!(full.version, ver);
        assert_eq!(slim.version, ver);
        assert_eq!(full.tensors.len(), slim.tensors.len());
        assert_eq!(full.data_base, slim.data_base);
        assert!(full.kv.contains_key("qwen3.block_count"));
        assert_eq!(full.get_arch_u64("qwen3", "block_count"), Some(2));
        assert_eq!(
            full.get_arch_f32("qwen3", "rope.freq_base"),
            Some(1_000_000.0)
        );
        for l in 0..2 {
            for suf in [
                "attn_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                let (i1, b1) = full.tensor_bytes(&format!("blk.{l}.{suf}")).unwrap();
                let (i2, b2) = slim.tensor_bytes_layer(l, suf).unwrap();
                assert_eq!(i1.data_offset, i2.data_offset);
                assert_eq!(b1, b2);
            }
        }
        full.write_summary_json_into(&mut json);
        validate_json_syntax(&json).expect("valid GGUF summary JSON");
    }

    // 3. Model::load RoPE recurrence accuracy + dense forward parity + Sampler exact parity.
    let dense_bytes = build_dense_model_gguf(3, 256);
    let model = Model::load(&dense_bytes, 256).expect("load synthetic dense model");
    let runner = SerialRunner;
    let mut st_tok = model.new_state();
    let mut st_batch = model.new_state();
    let prompt = [1u32, 5, 12, 33, 64, 99];
    for (i, &t) in prompt.iter().enumerate() {
        model
            .forward_token(t, &mut st_tok, &runner, i + 1 == prompt.len())
            .expect("forward_token");
    }
    model
        .forward_batch(&prompt, &mut st_batch, &runner, LogitsMode::Last, false)
        .expect("forward_batch");
    assert_eq!(st_tok.pos(), prompt.len());
    assert_eq!(st_batch.pos(), prompt.len());
    for (a, b) in st_tok.logits.iter().zip(&st_batch.logits) {
        assert!(
            (a - b).abs() < 1e-5,
            "forward_token vs batch diff: {a} vs {b}"
        );
    }

    // Verify RoPE recurrence precision against direct f64_sin_cos across 512 positions x 64 freqs.
    let head_dim = 128usize;
    let half = head_dim / 2;
    let base = 1_000_000.0f64;
    let mut inv_freq = [0.0f64; 64];
    let mut step_c = [1.0f64; 64];
    let mut step_s = [0.0f64; 64];
    let mut cur_c = [1.0f64; 64];
    let mut cur_s = [0.0f64; 64];
    for i in 0..half {
        inv_freq[i] = 1.0 / f64_pow(base, (2 * i) as f64 / (head_dim as f64));
        let (ss, sc) = f64_sin_cos(inv_freq[i]);
        step_s[i] = ss;
        step_c[i] = sc;
    }
    let mut max_err = 0.0f32;
    for pos in 0..512usize {
        if (pos & 63) == 0 {
            for i in 0..half {
                let (s, c) = f64_sin_cos((pos as f64) * inv_freq[i]);
                cur_s[i] = s;
                cur_c[i] = c;
            }
        } else {
            for i in 0..half {
                let nc = cur_c[i] * step_c[i] - cur_s[i] * step_s[i];
                let ns = cur_s[i] * step_c[i] + cur_c[i] * step_s[i];
                cur_c[i] = nc;
                cur_s[i] = ns;
            }
        }
        for i in 0..half {
            let (ref_s, ref_c) = f64_sin_cos((pos as f64) * inv_freq[i]);
            max_err = max_err
                .max((cur_c[i] as f32 - ref_c as f32).abs())
                .max((cur_s[i] as f32 - ref_s as f32).abs());
        }
    }
    assert!(
        max_err <= 1e-6,
        "RoPE f64 recurrence drift exceeded 1e-6: {max_err}"
    );

    // Sampler exact bit-for-bit parity (greedy, top-k, top-p, repeat_penalty, sample_readonly, ties, NaN).
    let mut rng = Rng::new(42);
    let mut logits_base = vec![0.0f32; 4_097];
    for (i, v) in logits_base.iter_mut().enumerate() {
        *v = rng.next_f32() * 8.0;
        if i % 997 == 0 {
            *v = f32::NAN;
        }
    }
    // Inject exact tie at max across lanes to verify leftmost index tie-breaking.
    logits_base[1001] = 12.5;
    logits_base[2003] = 12.5;
    logits_base[4096] = 12.5;
    let greedy = Sampler::greedy();
    assert_eq!(greedy.sample_greedy(&logits_base), 1001);
    assert_eq!(greedy.sample_greedy(&logits_base), ref_argmax(&logits_base));

    let recent = [1001u32, 2003, 1001, 5, 99_999, 5, 42, 1001];
    for &(temp, top_k, top_p, rep) in &[
        (0.0f32, 1usize, 1.0f32, 1.0f32),
        (0.0, 1, 1.0, 1.25),
        (0.7, 40, 0.92, 1.0),
        (0.85, 64, 0.95, 1.20),
        (0.4, 8, 0.50, 1.15),
    ] {
        let seed = 0x1234_5678_9ABC_DEF0u64;
        let mut s_mut = Sampler::chat(seed);
        s_mut.temperature = temp;
        s_mut.top_k = top_k;
        s_mut.top_p = top_p;
        s_mut.repeat_penalty = rep;
        let mut s_ro = Sampler::chat(seed);
        s_ro.temperature = temp;
        s_ro.top_k = top_k;
        s_ro.top_p = top_p;
        s_ro.repeat_penalty = rep;
        let mut ref_rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut l1 = logits_base.clone();
        let mut l2 = logits_base.clone();
        let t_mut = s_mut.sample(&mut l1, &recent);
        let t_ro = s_ro.sample_readonly(&logits_base, &recent);
        let t_ref = ref_sampler_sample(&mut l2, &recent, temp, top_k, top_p, rep, &mut ref_rng);
        assert_eq!(
            t_mut, t_ref,
            "sample mismatch for temp={temp} k={top_k} rep={rep}"
        );
        assert_eq!(
            t_ro, t_ref,
            "sample_readonly mismatch for temp={temp} k={top_k} rep={rep}"
        );
    }
}

#[test]
fn parity_moe_dispatch_routecrack_and_dflash2() {
    let mut json = String::with_capacity(256);

    // 1. moe_dispatch.rs exact parity across b_tok=1..=8, spec_budget=0/8/16, merged_gu=false/true.
    let mut rng = Rng::new(777);
    let mut scratch = MoeDispatchScratch::new();
    for b_tok in [1usize, 2, 4, 8] {
        for &spec_budget in &[0usize, 10, 18] {
            for &merged_gu in &[false, true] {
                for &has_gpu_cache in &[false, true] {
                    let mut top_idx = vec![0u32; b_tok * MOE_TOP_K];
                    let mut top_w = vec![0.0f32; b_tok * MOE_TOP_K];
                    for t in 0..b_tok {
                        let mut sum = 0.0f32;
                        for s in 0..MOE_TOP_K {
                            let eid = if s == 7 && t == 0 {
                                // Exercise duplicate eid deduplication cleanly too.
                                top_idx[0]
                            } else {
                                rng.next_u32() % (MOE_MAX_EXPERTS as u32)
                            };
                            top_idx[t * MOE_TOP_K + s] = eid;
                            let w = (rng.next_f32().abs() + 0.05) * 0.25;
                            top_w[t * MOE_TOP_K + s] = w;
                            sum += w;
                        }
                        for s in 0..MOE_TOP_K {
                            top_w[t * MOE_TOP_K + s] /= sum;
                        }
                    }

                    let lookup = |eid: usize, _w: u16| -> Option<(u64, u64, u64)> {
                        if eid.is_multiple_of(3) {
                            Some((
                                0x1000_0000 + (eid as u64) * 64,
                                0x2000_0000 + (eid as u64) * 64,
                                0x3000_0000 + (eid as u64) * 64,
                            ))
                        } else {
                            None
                        }
                    };

                    let plan = scratch.plan_layer(
                        b_tok,
                        &top_idx,
                        &top_w,
                        spec_budget,
                        has_gpu_cache,
                        merged_gu,
                        lookup,
                    );
                    let (r_hit, r_miss, r_desc, r_me, r_mm, r_mw) = ref_moe_plan(
                        b_tok,
                        &top_idx,
                        &top_w,
                        spec_budget,
                        has_gpu_cache,
                        merged_gu,
                        lookup,
                    );
                    assert_eq!(plan.hit_cnt, r_hit);
                    assert_eq!(plan.miss_cnt, r_miss);
                    assert_eq!(scratch.miss_eids(plan.miss_cnt), r_me.as_slice());
                    if b_tok > 1 {
                        assert_eq!(scratch.miss_masks(plan.miss_cnt), r_mm.as_slice());
                        for (a, b) in scratch.miss_weights(plan.miss_cnt).iter().zip(&r_mw) {
                            for (xa, xb) in a.iter().zip(b) {
                                assert_eq!(xa.to_bits(), xb.to_bits());
                            }
                        }
                    } else {
                        for (i, &w) in scratch.miss_weights_b1(plan.miss_cnt).iter().enumerate() {
                            assert_eq!(w.to_bits(), r_mw[i][0].to_bits());
                        }
                    }
                    if has_gpu_cache && plan.hit_cnt > 0 {
                        for &(off, len) in &plan.write_ranges[..plan.write_range_cnt] {
                            assert_eq!(
                                &scratch.exp_desc()[off..off + len],
                                &r_desc[off..off + len],
                                "exp_desc mismatch b={b_tok} budget={spec_budget} merged={merged_gu}"
                            );
                        }
                    }
                    plan.write_json_into(&mut json);
                    validate_json_syntax(&json).expect("valid MoeDispatchPlan JSON");
                }
            }
        }
    }

    // 2. routecrack.rs: select_top_k_indices 8-wide parity + bulk observe_tokens parity + stats JSON.
    for len in [0usize, 1, 7, 8, 9, 15, 16, 128, 256, 512] {
        let mut scores = vec![0.0f32; len];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = if i % 29 == 0 {
                f32::NAN
            } else if i % 37 == 0 {
                0.75
            } else {
                rng.next_f32() * 10.0
            };
        }
        for k in [0usize, 1, 4, 8, 16] {
            let mut idx = vec![0usize; k];
            let mut val = vec![0.0f32; k];
            let got = select_top_k_indices(&scores, k, &mut idx, &mut val);
            let (ref_i, ref_v) = ref_select_top_k(&scores, k);
            assert_eq!(got, ref_i.len());
            assert_eq!(&idx[..got], ref_i.as_slice());
            for j in 0..got {
                assert_eq!(val[j].to_bits(), ref_v[j].to_bits());
            }
        }
    }

    let prompt_seq: Vec<u32> = (0..256u32).map(|i| (i % 13) + 100).collect();
    let mut rc_bulk = RouteCrackEngine::new(false);
    let mut rc_one = RouteCrackEngine::new(false);
    rc_bulk.observe_tokens(&prompt_seq);
    for &t in &prompt_seq {
        rc_one.observe_tokens(&[t]);
    }
    assert_eq!(rc_bulk.propose_draft_array(), rc_one.propose_draft_array());
    let (draft_arr, draft_len) = rc_bulk.propose_draft_array();
    let mut slice_out = [0u32; RC2_MAX_DRAFT];
    let copied = rc_bulk.propose_draft_into_slice(&mut slice_out);
    assert_eq!(copied, draft_len);
    assert_eq!(&slice_out[..copied], &draft_arr[..draft_len]);
    rc_bulk.record_step(&draft_arr[..draft_len], draft_len, &[104, 105]);
    rc_bulk.stats.write_json_into(&mut json);
    validate_json_syntax(&json).expect("valid RouteCrackStats JSON");

    // 3. dflash2.rs: rank <= 256 (Q8_0) AND rank > 256 (F32), parse_without_tokenizer, summary JSON.
    for &(rank, ty) in &[(128usize, GgmlType::Q8_0), (320usize, GgmlType::F32)] {
        let top_k = 16usize;
        let vocab = 64usize;
        let df_bytes = build_dflash2_gguf(rank, top_k, vocab, ty, 2_048);
        let gg_full = GgufFile::parse(&df_bytes).expect("full dflash2 gguf");
        let gg_slim = GgufFile::parse_without_tokenizer(&df_bytes).expect("slim dflash2 gguf");
        assert!(matches!(
            gg_slim.kv.get("tokenizer.ggml.tokens"),
            Some(GgufValue::SkippedArray)
        ));
        let df_full = DFlash2Model::from_gguf(&gg_full).expect("dflash2 full");
        let df_slim = DFlash2Model::from_gguf(&gg_slim).expect("dflash2 slim");

        let n_draft = 6usize;
        let cand_ids: Vec<u32> = (0..(n_draft * top_k))
            .map(|i| ((i * 7 + 3) % vocab) as u32)
            .collect();
        let cand_unary: Vec<f32> = (0..(n_draft * top_k))
            .map(|i| ((i % top_k) as f32) * 0.15 - 1.0)
            .collect();
        let gates: Vec<f32> = (0..(n_draft * rank))
            .map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.05)
            .collect();

        let query = DFlash2DraftQuery {
            anchor_token: 5,
            n_draft,
            cand_ids: &cand_ids,
            cand_unary: &cand_unary,
            gates: &gates,
            p_min: 0.02,
        };
        let mut out_a = [0u32; 8];
        let mut out_b = [0u32; 8];
        let mut out_vec = Vec::new();
        let na = df_full.select_greedy_draft_into(&query, &mut out_a);
        let nb = df_slim.select_greedy_draft_into(&query, &mut out_b);
        df_full.select_greedy_draft(
            query.anchor_token,
            query.n_draft,
            query.cand_ids,
            query.cand_unary,
            query.gates,
            query.p_min,
            &mut out_vec,
        );
        assert_eq!(na, nb);
        assert_eq!(&out_a[..na], &out_b[..nb]);
        assert_eq!(&out_a[..na], out_vec.as_slice());

        df_slim.config.write_summary_json_into(&mut json);
        validate_json_syntax(&json).expect("valid DFlash2Config JSON");
    }
}

#[test]
fn adversarial_probes_650_plus_fail_closed_zero_panics() {
    let mut probes = 0usize;

    // 1. Corrupt/truncated/overflow GGUF probes on parse + parse_without_tokenizer + Model::load (250+ probes).
    let valid_dense = build_dense_model_gguf(3, 64);
    for len in (0..valid_dense.len().min(200)).step_by(2) {
        let _ = GgufFile::parse(&valid_dense[..len]);
        let _ = GgufFile::parse_without_tokenizer(&valid_dense[..len]);
        probes += 2;
    }
    let mut bad_ggufs: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"GGUF".to_vec(),
        b"BAD!\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00".to_vec(),
    ];
    for ver in [0u32, 1, 4, 99, u32::MAX] {
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&ver.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        bad_ggufs.push(v);
    }
    // Forged invalid dense model dimensions (divide-by-zero / OOM guards in Model::load).
    for (n_layers, embed, ffn, nh, nkv, hd) in [
        (0u32, 32u32, 64u32, 4u32, 2u32, 8u32),
        (999_999, 32, 64, 4, 2, 8),
        (1, 0, 64, 4, 2, 8),
        (1, 32, 0, 4, 2, 8),
        (1, 32, 64, 0, 2, 8),
        (1, 32, 64, 4, 0, 8),
        (1, 32, 64, 5, 2, 8),
        (1, 32, 64, 4, 2, 0),
        (1, 32, 64, 4, 2, 7),
    ] {
        let mut b = GgufBuilder::new(3);
        b.kv_str("general.architecture", "qwen3");
        b.kv_u32("qwen3.block_count", n_layers);
        b.kv_u32("qwen3.embedding_length", embed);
        b.kv_u32("qwen3.feed_forward_length", ffn);
        b.kv_u32("qwen3.attention.head_count", nh);
        b.kv_u32("qwen3.attention.head_count_kv", nkv);
        b.kv_u32("qwen3.attention.key_length", hd);
        b.kv_str_array("tokenizer.ggml.tokens", &[String::from("a")]);
        bad_ggufs.push(b.build());
    }
    for buf in &bad_ggufs {
        assert!(Model::load(buf, 64).is_err());
        probes += 1;
    }

    // 2. Tokenizer & Utf8StreamDecoder adversarial UTF-8 & out-of-range ID probes (120+ probes).
    let tok_bytes = build_synthetic_tokenizer_gguf("qwen4", 64);
    let gg_tok = GgufFile::parse(&tok_bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gg_tok).unwrap();
    let mut dec = Utf8StreamDecoder::default();
    let mut out_s = String::new();
    let mut slice = [0u8; 8];
    for b in 0u8..120 {
        let bad = [0x80 | b, 0xFF, 0xC0, 0xF5, b];
        out_s.clear();
        dec.clear();
        dec.push_bytes_into(&bad, &mut out_s);
        assert!(out_s.is_char_boundary(out_s.len()));
        let _ = tok.decode_token_bytes_to_slice(u32::MAX - b as u32, &mut slice);
        let _ = tok.decode_token_bytes_to_slice(b as u32, &mut []);
        probes += 1;
    }

    // 3. Sampler NaN/Inf/empty/out-of-range recent probes (100+ probes).
    let mut sampler = Sampler::chat(99);
    sampler.repeat_penalty = 1.3;
    for i in 0..100usize {
        let mut l = match i % 5 {
            0 => Vec::new(),
            1 => vec![f32::NAN; 17],
            2 => vec![f32::NEG_INFINITY; 19],
            3 => vec![f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 0.0, -0.0],
            _ => vec![(i as f32) * 0.1, f32::NAN, -1e38, 1e38, 0.5, 0.5, 0.5],
        };
        sampler.temperature = match i % 4 {
            0 => f32::NAN,
            1 => -1.0,
            2 => f32::INFINITY,
            _ => 0.7,
        };
        let recent = [0u32, u32::MAX, 10_000, i as u32];
        let _ = sampler.sample_greedy(&l);
        let _ = sampler.sample_readonly(&l, &recent);
        let _ = sampler.sample(&mut l, &recent);
        probes += 1;
    }

    // 4. MoE dispatch + RouteCrack + DFlash2 adversarial probes (240 probes).
    let mut moe = MoeDispatchScratch::new();
    for i in 0..80usize {
        let idx = [u32::MAX, 0, 999_999, 255, 256, 1, 1, 1];
        let w = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
            0.0,
            1.0,
            0.5,
            0.25,
        ];
        let b_tok = if i % 3 == 0 {
            0
        } else if i % 3 == 1 {
            1
        } else {
            99
        };
        let plan = moe.plan_layer(b_tok, &idx, &w, i % 5, i % 2 == 0, i % 4 == 0, |_, _| None);
        assert!(plan.hit_cnt + plan.miss_cnt <= 64);
        probes += 1;
    }

    let mut oi = [0usize; 8];
    let mut ov = [0.0f32; 8];
    for i in 0..80usize {
        let sc = [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            -0.0,
            0.0,
            f32::NAN,
            1.0,
            -1.0,
            2.0,
        ];
        let n = select_top_k_indices(&sc[..(i % sc.len())], i % 10, &mut oi, &mut ov);
        assert!(n <= 8);
        let f = Rc2StepFeatures {
            mtp_p1: if i % 2 == 0 { f32::NAN } else { f32::INFINITY },
            mtp_margin: f32::NEG_INFINITY,
            suffix_match_len: 1e30,
            ..Rc2StepFeatures::default()
        };
        let p = predict_accept_prob(&f, &RC2_DRAFTLESS_ARBITER);
        assert!(p.is_finite() && (0.0..=1.0).contains(&p));
        probes += 1;
    }

    let df_bytes = build_dflash2_gguf(64, 8, 32, GgmlType::F32, 0);
    let df_gg = GgufFile::parse(&df_bytes).unwrap();
    let df = DFlash2Model::from_gguf(&df_gg).unwrap();
    let mut df_out = [0u32; 8];
    for i in 0..80usize {
        let cids = [u32::MAX; 16];
        let cuni = [if i % 2 == 0 {
            f32::NAN
        } else {
            f32::NEG_INFINITY
        }; 16];
        let gates = [f32::NAN; 128];
        let q = DFlash2DraftQuery {
            anchor_token: if i % 3 == 0 { u32::MAX } else { 0 },
            n_draft: if i % 4 == 0 { 0 } else { 2 },
            cand_ids: &cids[..(i % 17)],
            cand_unary: &cuni,
            gates: &gates,
            p_min: if i % 2 == 0 { 0.1 } else { 0.0 },
        };
        let written = df.select_greedy_draft_into(&q, &mut df_out);
        assert!(written <= 8);
        probes += 1;
    }

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_canary_12000_steady_state_ops_parallel_safe() {
    assert_canary_active();

    let tok_bytes = build_synthetic_tokenizer_gguf("qwen4", 256);
    let gg_tok = GgufFile::parse(&tok_bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gg_tok).unwrap();

    let dense_bytes = build_dense_model_gguf(3, 64);
    let gg_dense = GgufFile::parse_without_tokenizer(&dense_bytes).unwrap();

    let df_bytes = build_dflash2_gguf(128, 16, 64, GgmlType::Q8_0, 0);
    let gg_df = GgufFile::parse_without_tokenizer(&df_bytes).unwrap();
    let df = DFlash2Model::from_gguf(&gg_df).unwrap();

    let mut enc_scratch = EncodeScratch::new();
    let mut out_ids = Vec::with_capacity(256);
    let mut byte_scratch = Vec::with_capacity(256);
    let mut out_text = String::with_capacity(256);
    let mut json = String::with_capacity(256);
    let mut dec = Utf8StreamDecoder::default();
    let mut slice_buf = [0u8; 64];

    // Warm up scratch capacity once.
    tok.encode_with_scratch(
        "abcdef the world compute result",
        &mut out_ids,
        &mut enc_scratch,
    );
    tok.decode_tokens_into(&out_ids, &mut byte_scratch, &mut dec, &mut out_text);

    // Group 1: 4,000 tokenizer + UTF-8 stream + GGUF zero-alloc stack lookups & JSON.
    let (allocs_g1, ()) = measure_allocs(|| {
        for i in 0u64..4_000 {
            match i % 4 {
                0 => {
                    out_ids.clear();
                    tok.encode_with_scratch(
                        "abcdef the world compute result",
                        &mut out_ids,
                        &mut enc_scratch,
                    );
                    black_box(out_ids.len());
                }
                1 => {
                    out_text.clear();
                    dec.clear();
                    let n = tok.decode_token_bytes_to_slice(out_ids[0], &mut slice_buf);
                    dec.push_bytes_into(&slice_buf[..n], &mut out_text);
                    dec.push_bytes_into(&[0xF0, 0x9F], &mut out_text);
                    dec.push_bytes_into(&[0x9A, 0x80], &mut out_text);
                    black_box(out_text.as_str());
                }
                2 => {
                    let hit = gg_dense.tensor_bytes_layer((i as usize) & 1, "attn_q.weight");
                    let bc = gg_dense.get_arch_u64("qwen3", "block_count");
                    black_box((hit.is_some(), bc));
                }
                _ => {
                    gg_dense.write_summary_json_into(&mut json);
                    black_box(json.as_str());
                }
            }
        }
    });

    // Group 2: 4,000 Sampler (greedy + top-k/top-p + readonly) + MoE dispatch ops.
    let mut logits = vec![0.0f32; 512];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = ((i * 37) % 101) as f32 * 0.08 - 4.0;
    }
    let recent = [1u32, 3, 7, 15, 31, 63, 7, 3];
    let mut sampler = Sampler::chat(12345);
    sampler.repeat_penalty = 1.15;
    let mut moe = MoeDispatchScratch::new();
    let top_idx = [0u32, 3, 5, 9, 12, 18, 21, 30, 1, 3, 6, 9, 15, 18, 24, 33];
    let top_w = [0.125f32; 16];

    let (allocs_g2, ()) = measure_allocs(|| {
        for i in 0u64..4_000 {
            match i % 4 {
                0 => {
                    black_box(sampler.sample_greedy(&logits));
                }
                1 => {
                    black_box(sampler.sample_readonly(&logits, &recent));
                }
                2 => {
                    let p = moe.plan_layer(2, &top_idx, &top_w, 0, true, true, |eid, _| {
                        (eid % 3 == 0).then_some((0x1000, 0x2000, 0x3000))
                    });
                    p.write_json_into(&mut json);
                    black_box((p.hit_cnt, json.as_str()));
                }
                _ => {
                    let p =
                        moe.plan_layer(1, &top_idx[..8], &top_w[..8], 0, true, false, |eid, _| {
                            (eid % 2 == 0).then_some((0x1000, 0x2000, 0x3000))
                        });
                    black_box(p.miss_cnt);
                }
            }
        }
    });

    // Group 3: 4,000 RouteCrack top-k/propose + DFlash2 selector ops.
    let mut scores = [0.0f32; 256];
    for (i, s) in scores.iter_mut().enumerate() {
        *s = ((i * 53) % 251) as f32 * 0.05;
    }
    let mut top_i = [0usize; 8];
    let mut top_v = [0.0f32; 8];
    let mut rc = RouteCrackEngine::new(false);
    rc.observe_tokens(&[10, 20, 30, 40, 50, 10, 20, 30, 40, 50]);
    let mut rc_buf = [0u32; RC2_MAX_DRAFT];

    let cand_ids: Vec<u32> = (0..(4 * 16)).map(|i| (i % 64) as u32).collect();
    let cand_unary = vec![0.1f32; 4 * 16];
    let gates = vec![0.25f32; 4 * 128];
    let df_query = DFlash2DraftQuery {
        anchor_token: 3,
        n_draft: 4,
        cand_ids: &cand_ids,
        cand_unary: &cand_unary,
        gates: &gates,
        p_min: 0.01,
    };
    let mut df_out = [0u32; 8];

    let (allocs_g3, ()) = measure_allocs(|| {
        for i in 0u64..4_000 {
            match i % 4 {
                0 => {
                    let n = select_top_k_indices(&scores, 8, &mut top_i, &mut top_v);
                    black_box((n, top_i[0]));
                }
                1 => {
                    let n = rc.propose_draft_into_slice(&mut rc_buf);
                    rc.stats.write_json_into(&mut json);
                    black_box((n, json.as_str()));
                }
                2 => {
                    let n = df.select_greedy_draft_into(&df_query, &mut df_out);
                    black_box((n, df_out[0]));
                }
                _ => {
                    df.config.write_summary_json_into(&mut json);
                    black_box(json.as_str());
                }
            }
        }
    });

    assert_eq!(
        (allocs_g1, allocs_g2, allocs_g3),
        (0, 0, 0),
        "steady-state hot paths must perform 0 heap allocations across 12,000 ops"
    );
}

#[test]
fn paired_abab_benchmarks() {
    let scale = if cfg!(debug_assertions) {
        1usize
    } else {
        20usize
    };

    fn run_abab<A: FnMut(), B: FnMut()>(name: &str, iters: usize, mut leg: A, mut fast: B) {
        for _ in 0..8 {
            leg();
            fast();
        }
        let mut t_a = 0.0f64;
        let mut t_b = 0.0f64;
        let mut a_allocs = 0usize;
        let mut b_allocs = 0usize;
        for round in 0..4 {
            let (al, _) = measure_allocs(|| {
                let s = Instant::now();
                for _ in 0..iters {
                    leg();
                }
                t_a += s.elapsed().as_secs_f64() * 1e6;
            });
            let (bl, _) = measure_allocs(|| {
                let s = Instant::now();
                for _ in 0..iters {
                    fast();
                }
                t_b += s.elapsed().as_secs_f64() * 1e6;
            });
            if round == 0 {
                a_allocs = al;
                b_allocs = bl;
            }
        }
        let avg_a = t_a / 4.0;
        let avg_b = t_b / 4.0;
        let speedup = avg_a / avg_b.max(1e-6);
        println!(
            "ABAB {name:<38} iters={iters:<6} legacy={avg_a:8.2} us  fast={avg_b:8.2} us  speedup={speedup:5.2}x  allocs/op: {} -> {}",
            a_allocs / iters.max(1),
            b_allocs / iters.max(1)
        );
    }

    // 1. Tokenizer short-word BPE encode + UTF-8 streaming decode (legacy allocs vs zero-alloc scratch + inline decoder).
    let tok_gguf_bytes = build_synthetic_tokenizer_gguf("qwen4", 2_048);
    let gg_tok = GgufFile::parse(&tok_gguf_bytes).unwrap();
    let tok = Tokenizer::from_gguf(&gg_tok).unwrap();
    let sample_text =
        "abcdef the world compute result aaaaaaaaaaaaaaaa don't compute_result_abcdef!";
    let utf8_chunks: [&[u8]; 4] = [b"Hello \xF0", b"\x9F\x9A", b"\x80 \xE4\xB8", b"\x96!"];
    let mut enc_scratch = EncodeScratch::new();
    let mut enc_ids = Vec::with_capacity(128);
    let mut stream_out = String::with_capacity(64);
    let mut tok_slice = [0u8; 64];
    tok.encode_with_scratch(sample_text, &mut enc_ids, &mut enc_scratch);
    run_abab(
        "tok_bpe_encode_and_inline_utf8_stream",
        100 * scale,
        || {
            let ids = tok.encode(sample_text);
            let mut dec = Utf8StreamDecoder::default();
            let mut joined = String::new();
            for c in utf8_chunks {
                joined.push_str(&dec.push_bytes(c));
            }
            let b0 = tok.decode_token_bytes(ids[0]);
            black_box((ids.len(), joined.len(), b0.len()));
        },
        || {
            enc_ids.clear();
            tok.encode_with_scratch(sample_text, &mut enc_ids, &mut enc_scratch);
            stream_out.clear();
            let mut dec = Utf8StreamDecoder::default();
            for c in utf8_chunks {
                dec.push_bytes_into(c, &mut stream_out);
            }
            let n0 = tok.decode_token_bytes_to_slice(enc_ids[0], &mut tok_slice);
            black_box((enc_ids.len(), stream_out.len(), n0));
        },
    );

    // 2. GGUF parse_without_tokenizer + stack layer lookup vs full parse + format!.
    let df_big = build_dflash2_gguf(128, 16, 64, GgmlType::Q8_0, 4_096);
    run_abab(
        "gguf_no_tok_parse_and_layer_lookup",
        2 * scale,
        || {
            let g = GgufFile::parse(&df_big).unwrap();
            let mut sum = 0usize;
            for il in 0..2 {
                let k = format!("blk.{il}.attn_q.weight");
                if let Some((_, d)) = g.tensor_bytes(&k) {
                    sum += d.len();
                }
            }
            black_box(sum);
        },
        || {
            let g = GgufFile::parse_without_tokenizer(&df_big).unwrap();
            let mut sum = 0usize;
            for il in 0..2 {
                if let Some((_, d)) = g.tensor_bytes_layer(il, "attn_q.weight") {
                    sum += d.len();
                }
            }
            black_box(sum);
        },
    );

    // 3. Sampler 65K-vocab Top-K (8-wide chunk-max prefilter) + 4-way unrolled greedy argmax.
    let mut rng = Rng::new(31415);
    let vocab_logits: Vec<f32> = (0..65_536).map(|_| rng.next_f32() * 10.0).collect();
    let mut sampler = Sampler::chat(77);
    let mut ref_rng = 77 ^ 0x9E37_79B9_7F4A_7C15;
    let mut scratch_logits = vocab_logits.clone();
    run_abab(
        "sampler_topk_65k_and_greedy_argmax",
        4 * scale,
        || {
            let g = ref_argmax(&vocab_logits);
            let s = ref_sampler_sample(&mut scratch_logits, &[], 0.5, 40, 0.92, 1.0, &mut ref_rng);
            black_box((g, s));
        },
        || {
            let g = sampler.sample_greedy(&vocab_logits);
            let s = sampler.sample_readonly(&vocab_logits, &[]);
            black_box((g, s));
        },
    );

    // 4. MoE dispatch B=8 lossless + 256-expert top-8 router select.
    let scores_256: Vec<f32> = (0..256).map(|_| rng.next_f32() * 12.0).collect();
    let top_idx_b8: Vec<u32> = (0..(8 * MOE_TOP_K))
        .map(|i| ((i * 19 + 7) % 256) as u32)
        .collect();
    let top_w_b8 = vec![0.125f32; 8 * MOE_TOP_K];
    let mut moe = MoeDispatchScratch::new();
    let mut oi = [0usize; 8];
    let mut ov = [0.0f32; 8];
    run_abab(
        "moe_b8_dispatch_and_256e_topk",
        100 * scale,
        || {
            let (ri, rv) = ref_select_top_k(&scores_256, 8);
            let (h, m, _, _, _, _) =
                ref_moe_plan(8, &top_idx_b8, &top_w_b8, 0, true, true, |eid, _| {
                    (eid % 2 == 0).then_some((0x1000, 0x2000, 0x3000))
                });
            black_box((ri[0], rv[0], h, m));
        },
        || {
            let n = select_top_k_indices(&scores_256, 8, &mut oi, &mut ov);
            let plan = moe.plan_layer(8, &top_idx_b8, &top_w_b8, 0, true, true, |eid, _| {
                (eid % 2 == 0).then_some((0x1000, 0x2000, 0x3000))
            });
            black_box((n, oi[0], plan.hit_cnt, plan.miss_cnt));
        },
    );

    // 5. RouteCrack bulk observe_tokens + DFlash2 rank=128 selector walk + JSON status.
    let prompt_512: Vec<u32> = (0..512u32).map(|i| (i % 19) + 50).collect();
    let mut rc_a = RouteCrackEngine::new(false);
    let mut rc_b = RouteCrackEngine::new(false);
    let df_gg = GgufFile::parse_without_tokenizer(&df_big).unwrap();
    let df = DFlash2Model::from_gguf(&df_gg).unwrap();
    let cids: Vec<u32> = (0..(6 * 16)).map(|i| (i % 64) as u32).collect();
    let cuni = vec![0.2f32; 6 * 16];
    let gates = vec![0.3f32; 6 * 128];
    let df_q = DFlash2DraftQuery {
        anchor_token: 4,
        n_draft: 6,
        cand_ids: &cids,
        cand_unary: &cuni,
        gates: &gates,
        p_min: 0.01,
    };
    let mut df_out = [0u32; 8];
    let mut json = String::with_capacity(256);
    run_abab(
        "routecrack_observe_and_dflash2_walk",
        15 * scale,
        || {
            rc_a.clear();
            for &t in &prompt_512 {
                rc_a.observe_tokens(&[t]);
            }
            let mut v = Vec::new();
            df.select_greedy_draft(4, 6, &cids, &cuni, &gates, 0.01, &mut v);
            let s = format!(
                "{{\"spec_rounds\":{},\"direct_rounds\":{},\"total_drafted\":{},\"total_accepted\":{},\"accept_pct\":{}}}",
                rc_a.stats.spec_rounds,
                rc_a.stats.direct_rounds,
                rc_a.stats.total_drafted,
                rc_a.stats.total_accepted,
                rc_a.stats.accept_pct()
            );
            black_box((v.len(), s));
        },
        || {
            rc_b.clear();
            rc_b.observe_tokens(&prompt_512);
            let n = df.select_greedy_draft_into(&df_q, &mut df_out);
            rc_b.stats.write_json_into(&mut json);
            black_box((n, json.as_str()));
        },
    );
}
