use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use cranos_llm::dflash2::{DFlash2DraftQuery, DFlash2Model};
use cranos_llm::gguf::{GgmlType, GgufFile};
use cranos_llm::math::f32_to_f16;
use cranos_llm::routecrack::{
    RC2_DRAFTLESS_ARBITER, RC2_HEAVY_MOE_DRAFTLESS_ARBITER, RC2_MAX_DRAFT, Rc2StepFeatures,
    RouteCrackEngine, predict_accept_prob, select_top_k_indices,
};
use cranos_llm::tokenizer::EncodeScratch;
use cranos_llm::{ChatMessage, ChatRole, ChatToolCall, Tokenizer, Utf8StreamDecoder};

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

fn assert_alloc_canary_active() {
    let (n, boxed) = count_thread_allocs(|| Box::new([0x5Au8; 64]));
    std::hint::black_box(&boxed);
    assert!(n >= 1, "counting allocator canary must count allocations");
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

enum GgufKvVal {
    U32(u32),
    I32(i32),
    U64(u64),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    U32Array(Vec<u32>),
    I64Array(Vec<i64>),
    U64Array(Vec<u64>),
    F32Array(Vec<f32>),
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

    fn kv_i32(&mut self, k: &str, v: i32) {
        self.kvs.push((k.to_string(), GgufKvVal::I32(v)));
    }

    fn kv_u64(&mut self, k: &str, v: u64) {
        self.kvs.push((k.to_string(), GgufKvVal::U64(v)));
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

    fn kv_i64_array(&mut self, k: &str, v: Vec<i64>) {
        self.kvs.push((k.to_string(), GgufKvVal::I64Array(v)));
    }

    fn kv_u64_array(&mut self, k: &str, v: Vec<u64>) {
        self.kvs.push((k.to_string(), GgufKvVal::U64Array(v)));
    }

    fn kv_f32_array(&mut self, k: &str, v: Vec<f32>) {
        self.kvs.push((k.to_string(), GgufKvVal::F32Array(v)));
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
                GgufKvVal::I32(x) => {
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                GgufKvVal::U64(x) => {
                    out.extend_from_slice(&10u32.to_le_bytes());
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
                    for &x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::U32Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::I64Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&11u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::U64Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::F32Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for &x in arr {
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

        let mut offset = 0usize;
        for t in &self.tensors {
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(t.ty as u32).to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            let padded = (t.data.len() + 31) & !31;
            offset += padded;
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        for t in &self.tensors {
            out.extend_from_slice(&t.data);
            while !out.len().is_multiple_of(32) {
                out.push(0);
            }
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
    for b in 0..256usize {
        let cp = if is_direct[b] {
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

fn build_synthetic_bpe_vocab(
    target_vocab: usize,
) -> (Vec<String>, Vec<String>, Vec<i32>, BTreeMap<String, u32>) {
    let b2c = gpt2_byte_to_char();
    let mut tokens = Vec::with_capacity(target_vocab.max(512));
    let mut token_types = Vec::with_capacity(target_vocab.max(512));
    let mut tok_map = BTreeMap::new();
    fn push_tok(
        tokens: &mut Vec<String>,
        token_types: &mut Vec<i32>,
        tok_map: &mut BTreeMap<String, u32>,
        s: String,
        ty: i32,
    ) {
        if !tok_map.contains_key(&s) {
            let id = tokens.len() as u32;
            tok_map.insert(s.clone(), id);
            tokens.push(s);
            token_types.push(ty);
        }
    }

    for &ch in &b2c {
        push_tok(
            &mut tokens,
            &mut token_types,
            &mut tok_map,
            ch.to_string(),
            1,
        );
    }

    let mut merges = Vec::new();
    let mut add_merge = |a: &str, b: &str| {
        let merged = format!("{a}{b}");
        if tok_map.contains_key(a) && tok_map.contains_key(b) {
            push_tok(&mut tokens, &mut token_types, &mut tok_map, merged, 1);
            merges.push(format!("{a} {b}"));
        }
    };

    for word in [
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "return",
        "struct",
        "function",
        "attention",
        "vector",
        "cache",
        "buffer",
        "deadbeef",
        "cafebabe",
        "tool",
        "hello",
        "world",
        "alpha",
        "beta",
        "compute",
    ] {
        let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        let mut cur = chars[0].clone();
        for ch in &chars[1..] {
            add_merge(&cur, ch);
            cur.push_str(ch);
        }
        let sp = format!("{}{}", b2c[b' ' as usize], chars[0]);
        add_merge(&b2c[b' ' as usize].to_string(), &chars[0]);
        let mut sp_cur = sp;
        for ch in &chars[1..] {
            add_merge(&sp_cur, ch);
            sp_cur.push_str(ch);
        }
    }

    add_merge("a", "a");
    add_merge("aa", "aa");
    add_merge("aaaa", "aaaa");
    add_merge("aaaaaaaa", "aaaaaaaa");
    add_merge("b", "b");

    // Longer ignore_merges test piece (>64B and <=64B with space prefix).
    let long_piece = format!(
        "{}{}",
        b2c[b' ' as usize], "very_long_word_payload_for_ignore_merges_heap_path_verification_12345"
    );
    push_tok(&mut tokens, &mut token_types, &mut tok_map, long_piece, 1);

    let specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<function",
        "</function>",
        "<param",
        "</param>",
        "<|begin_of_text|>",
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ];
    for sp in specials {
        push_tok(
            &mut tokens,
            &mut token_types,
            &mut tok_map,
            sp.to_string(),
            3,
        );
    }

    let mut idx = 0usize;
    while tokens.len() < target_vocab {
        push_tok(
            &mut tokens,
            &mut token_types,
            &mut tok_map,
            format!("synth_{idx:05}"),
            1,
        );
        idx += 1;
    }

    (tokens, merges, token_types, tok_map)
}

fn build_tokenizer_for_pre(pre: &str, add_bos: bool, target_vocab: usize) -> Tokenizer {
    let (tokens, merges, token_types, tok_map) = build_synthetic_bpe_vocab(target_vocab);
    let mut b = GgufBuilder::new();
    b.kv_str("tokenizer.ggml.pre", pre);
    b.kv_str_array("tokenizer.ggml.tokens", tokens);
    b.kv_str_array("tokenizer.ggml.merges", merges);
    b.kv_i32_array("tokenizer.ggml.token_type", token_types);
    b.kv_u32(
        "tokenizer.ggml.bos_token_id",
        *tok_map.get("<|begin_of_text|>").unwrap(),
    );
    b.kv_u32(
        "tokenizer.ggml.eos_token_id",
        *tok_map.get("<|im_end|>").unwrap(),
    );
    b.kv_bool("tokenizer.ggml.add_bos_token", add_bos);
    let bytes = b.build();
    let gguf = GgufFile::parse(&bytes).expect("parse synthetic tokenizer gguf");
    Tokenizer::from_gguf(&gguf).expect("load tokenizer")
}

fn ref_push_utf8_bytes(pending: &mut Vec<u8>, bytes: &[u8]) -> String {
    pending.extend_from_slice(bytes);
    let mut out = String::new();
    loop {
        match core::str::from_utf8(pending) {
            Ok(valid) => {
                out.push_str(valid);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    if let Ok(s) = core::str::from_utf8(&pending[..valid_len]) {
                        out.push_str(s);
                    }
                    pending.drain(..valid_len);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
    out
}

fn fill_f32(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&rng.next_f32().to_le_bytes());
    }
    out
}

fn fill_mat_rows(rows: usize, cols: usize, ty: GgmlType, seed: u64) -> Vec<u8> {
    let rb = ty.row_bytes(cols);
    let mut rng = Lcg(seed);
    match ty {
        GgmlType::Q8_0 => {
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                for b in 0..(cols / 32) {
                    let off = r * rb + b * 34;
                    out[off..off + 2].copy_from_slice(&f32_to_f16(0.025).to_le_bytes());
                    for j in 0..32 {
                        out[off + 2 + j] = ((rng.next_u32() & 0x1F) as i8 - 16) as u8;
                    }
                }
            }
            out
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for _ in 0..(rows * cols) {
                out.extend_from_slice(&f32_to_f16(rng.next_f32() * 0.5).to_le_bytes());
            }
            out
        }
        GgmlType::F32 => fill_f32(rows * cols, seed),
        _ => unreachable!(),
    }
}

fn build_synthetic_dflash2_gguf(
    vocab: usize,
    rank: usize,
    top_k: usize,
    sel_ty: GgmlType,
    scalar_target_layers: bool,
) -> Vec<u8> {
    let n_layers = 5usize;
    let dim = 64usize;
    let ff = 128usize;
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
    if scalar_target_layers {
        b.kv_u32("dflash.target_layers", 12);
    } else {
        b.kv_u64_array("dflash.target_layers", vec![20, 24, 28, 32, 36]);
    }

    b.add_tensor(
        "selector_hidden.weight",
        &[dim, rank],
        GgmlType::Q8_0,
        fill_mat_rows(rank, dim, GgmlType::Q8_0, 11),
    );
    b.add_tensor(
        "selector_predecessor.weight",
        &[rank, vocab],
        sel_ty,
        fill_mat_rows(vocab, rank, sel_ty, 22),
    );
    b.add_tensor(
        "selector_successor.weight",
        &[rank, vocab],
        sel_ty,
        fill_mat_rows(vocab, rank, sel_ty, 33),
    );
    b.add_tensor(
        "fc.weight",
        &[dim, dim],
        GgmlType::Q8_0,
        fill_mat_rows(dim, dim, GgmlType::Q8_0, 44),
    );
    b.add_tensor(
        "enc.output_norm.weight",
        &[dim],
        GgmlType::F32,
        fill_f32(dim, 55),
    );
    b.add_tensor(
        "output_norm.weight",
        &[dim],
        GgmlType::F32,
        fill_f32(dim, 66),
    );

    for il in 0..n_layers {
        b.add_tensor(
            &format!("blk.{il}.attn_norm.weight"),
            &[dim],
            GgmlType::F32,
            fill_f32(dim, 100 + il as u64),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_conv_base"),
            &[dim, 4],
            GgmlType::F32,
            fill_f32(dim * 4, 200 + il as u64),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_conv_proj.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_mat_rows(dim, dim, GgmlType::Q8_0, 300 + il as u64),
        );
        for (idx, nm) in ["attn_q", "attn_k", "attn_v", "attn_output"]
            .iter()
            .enumerate()
        {
            b.add_tensor(
                &format!("blk.{il}.{nm}.weight"),
                &[dim, dim],
                GgmlType::Q8_0,
                fill_mat_rows(dim, dim, GgmlType::Q8_0, 400 + idx as u64 + il as u64 * 8),
            );
        }
        b.add_tensor(
            &format!("blk.{il}.attn_q_norm.weight"),
            &[16],
            GgmlType::F32,
            fill_f32(16, 500 + il as u64),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_k_norm.weight"),
            &[16],
            GgmlType::F32,
            fill_f32(16, 600 + il as u64),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_norm.weight"),
            &[dim],
            GgmlType::F32,
            fill_f32(dim, 700 + il as u64),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_conv_base"),
            &[dim, 4],
            GgmlType::F32,
            fill_f32(dim * 4, 800 + il as u64),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_conv_proj.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_mat_rows(dim, dim, GgmlType::Q8_0, 900 + il as u64),
        );
        for (idx, nm) in ["ffn_gate", "ffn_up", "ffn_down"].iter().enumerate() {
            b.add_tensor(
                &format!("blk.{il}.{nm}.weight"),
                &[dim, dim],
                GgmlType::Q8_0,
                fill_mat_rows(dim, dim, GgmlType::Q8_0, 1000 + idx as u64 + il as u64 * 8),
            );
        }
    }
    b.build()
}

fn build_synthetic_prompt(approx_bytes: usize) -> String {
    let mut s = String::with_capacity(approx_bytes + 256);
    while s.len() < approx_bytes {
        s.push_str("<|im_start|>user\n");
        s.push_str("fn compute_attention_buffer(cache: &mut Buffer, id: u32) -> i32 { ");
        s.push_str("return deadbeef cafebabe aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa + 123456; ");
        s.push_str("Привет мир! 日本語 🚀 ");
        s.push_str("very_long_word_payload_for_ignore_merges_heap_path_verification_12345 ");
        s.push_str("}<|im_end|>\n");
    }
    s
}

#[test]
fn tokenizer_bit_exact_parity_all_templates_and_utf8_edge_cases() {
    assert_alloc_canary_active();

    let tools_json = r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}},{"name":"list_dir","parameters":{"type":"object"}}]"#;
    let msgs = vec![
        ChatMessage {
            role: ChatRole::System,
            content: String::from("You are concise."),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::User,
            content: String::from("Check the function attention buffer"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning: Some(String::from("  inspect tools  ")),
            tool_calls: vec![
                ChatToolCall {
                    id: String::from("call_a"),
                    name: String::from("read_file"),
                    params: vec![(String::from("path"), String::from("/etc/hosts"))],
                    raw_arguments: String::from("{\"path\":\"/etc/hosts\"}"),
                },
                ChatToolCall {
                    id: String::from("call_b"),
                    name: String::from("list_dir"),
                    params: vec![(String::from("path"), String::from("/"))],
                    raw_arguments: String::new(),
                },
            ],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: String::from("second_reply"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(String::from("call_b")),
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: String::from("first_reply"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(String::from("call_a")),
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: String::from("orphan_reply"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(String::from("missing_call")),
        },
    ];
    let turns = [
        (true, "hello world 're 've 123456"),
        (false, "done <think></think>"),
    ];

    for (pre, add_bos) in [
        ("qwen4", false),
        ("inkling2", true),
        ("minicpm5", false),
        ("gpt-4o", true),
        ("llama-fallback", true),
    ] {
        let tok = build_tokenizer_for_pre(pre, add_bos, 512);
        let mut scratch = EncodeScratch::new();
        let mut out_ids = Vec::with_capacity(2048);

        // 1. encode vs encode_into vs encode_with_scratch on empty, 1B, short, long, ignore_merges, specials
        let corpus = [
            "",
            "a",
            " ",
            "!",
            "~",
            "function attention deadbeef cafebabe 987654321",
            "very_long_word_payload_for_ignore_merges_heap_path_verification_12345",
            " aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbb ",
            "<|im_start|><tool_call>Привет мир! 日本語テスト 🚀🔥⚡</tool_call><|im_end|>",
        ];
        for text in corpus {
            let want = tok.encode(text);
            let mut got_into = Vec::new();
            tok.encode_into(text, &mut got_into);
            out_ids.clear();
            tok.encode_with_scratch(text, &mut out_ids, &mut scratch);
            assert_eq!(
                got_into, want,
                "encode_into mismatch pre={pre} text={text:?}"
            );
            assert_eq!(
                out_ids, want,
                "encode_with_scratch mismatch pre={pre} text={text:?}"
            );
        }

        // 2. Chat turns, tools, OpenAI messages, and KV deltas parity
        for think in [false, true] {
            for tj in [None, Some(tools_json)] {
                let want_chat = tok.encode_chat_turns_with_tools("Be exact.", tj, &turns, think);
                tok.encode_chat_turns_with_tools_into(
                    "Be exact.",
                    tj,
                    &turns,
                    think,
                    &mut out_ids,
                    &mut scratch,
                );
                assert_eq!(out_ids, want_chat, "chat_turns pre={pre} think={think}");

                if tj.is_none() {
                    let want_no_tools = tok.encode_chat_turns("Be exact.", &turns, think);
                    tok.encode_chat_turns_into(
                        "Be exact.",
                        &turns,
                        think,
                        &mut out_ids,
                        &mut scratch,
                    );
                    assert_eq!(out_ids, want_no_tools);
                }

                for effort in [None, Some("xhigh"), Some("off")] {
                    let want_oai = tok.encode_openai_messages(&msgs, tj, think, effort);
                    tok.encode_openai_messages_into(
                        &msgs,
                        tj,
                        think,
                        effort,
                        &mut out_ids,
                        &mut scratch,
                    );
                    assert_eq!(out_ids, want_oai, "openai pre={pre} effort={effort:?}");
                }
            }

            for last in [
                None,
                tok.im_end_id,
                tok.inkling2_end_message_id,
                tok.inkling2_end_sampling_id,
            ] {
                for has_tools in [false, true] {
                    let want_u = tok.encode_next_user_turn_delta(
                        last,
                        "Next user prompt 🚀",
                        think,
                        has_tools,
                    );
                    tok.encode_next_user_turn_delta_into(
                        last,
                        "Next user prompt 🚀",
                        think,
                        has_tools,
                        &mut out_ids,
                        &mut scratch,
                    );
                    assert_eq!(out_ids, want_u, "user delta pre={pre}");
                }
                let want_t =
                    tok.encode_tool_result_delta(last, "read_file", "{\"ok\":true}", think);
                tok.encode_tool_result_delta_into(
                    last,
                    "read_file",
                    "{\"ok\":true}",
                    think,
                    &mut out_ids,
                    &mut scratch,
                );
                assert_eq!(out_ids, want_t, "tool delta pre={pre}");
            }
        }

        // 3. decode_tokens_into vs token-by-token decode + Utf8StreamDecoder parity
        let text = "Hello function attention Привет мир! 日本語テスト 🚀🔥⚡ ";
        let ids = tok.encode(text);
        let mut ref_dec = Utf8StreamDecoder::default();
        let mut ref_str = String::new();
        for &id in &ids {
            let b = tok.decode_token_bytes(id);
            ref_str.push_str(&ref_dec.push_bytes(&b));
        }
        let mut opt_dec = Utf8StreamDecoder::default();
        let mut opt_str = String::new();
        let mut byte_scratch = Vec::with_capacity(64);
        tok.decode_tokens_into(&ids, &mut byte_scratch, &mut opt_dec, &mut opt_str);
        assert_eq!(opt_str, ref_str, "decode_tokens_into mismatch pre={pre}");
        assert_eq!(
            opt_str, text,
            "decode_tokens_into UTF-8 roundtrip pre={pre}"
        );
    }

    // 4. Exhaustive split/invalid UTF-8 streaming parity against reference implementation
    let weird_chunks: &[&[u8]] = &[
        b"",
        b"ascii ",
        &[0xF0],
        &[0x9F],
        &[0x9A, 0x80], // completes rocket emoji across 3 chunks
        &[0xF0, 0x9F], // interrupted 4-byte sequence
        &[b'A', 0x80, 0xFF, 0xC3],
        &[0xA9],       // valid é after errors
        &[0xE2, 0x82], // interrupted 3-byte €
        &[0x80, b'z'],
        &[0xF4, 0x90, 0x80, 0x80], // out-of-range UTF-8 codepoint
        &[0xC0, 0xAF],             // overlong '/'
        b" end",
    ];
    let mut ref_pending = Vec::new();
    let mut ref_out = String::new();
    let mut got_dec = Utf8StreamDecoder::default();
    let mut got_out = String::new();
    let mut got_out_alloc = String::new();
    let mut got_dec_alloc = Utf8StreamDecoder::default();
    for chunk in weird_chunks {
        let r = ref_push_utf8_bytes(&mut ref_pending, chunk);
        ref_out.push_str(&r);
        got_dec.push_bytes_into(chunk, &mut got_out);
        got_out_alloc.push_str(&got_dec_alloc.push_bytes(chunk));
        assert_eq!(got_out, ref_out, "UTF-8 stream mismatch at chunk {chunk:?}");
        assert_eq!(got_out_alloc, ref_out);
    }
    got_dec.clear();
    let mut after_clear = String::new();
    got_dec.push_bytes_into(b"clean", &mut after_clear);
    assert_eq!(after_clear, "clean");
}

#[test]
fn gguf_dflash2_routecrack_parity_and_adversarial_probes() {
    assert_alloc_canary_active();

    // 1. GGUF new slice & *_into parity across all array/scalar types
    let mut gb = GgufBuilder::new();
    gb.kv_u32("scalar_u32", 42);
    gb.kv_i32("scalar_neg_i32", -7);
    gb.kv_u64("scalar_big_u64", (u32::MAX as u64) + 9);
    gb.kv_f32("scalar_f32", 3.5);
    gb.kv_u32_array("arr_u32", vec![10, 20, 30, 40]);
    gb.kv_i32_array("arr_i32", vec![-1, 0, 5]);
    gb.kv_u64_array("arr_u64", vec![100, 200, 300]);
    gb.kv_i64_array("arr_i64", vec![-5, 17]);
    gb.kv_f32_array("arr_f32", vec![1.25, -0.5]);
    gb.kv_bool_array("arr_bool", vec![true, false, true]);
    gb.kv_str_array("arr_str", vec!["a".into(), "bb".into()]);
    gb.add_tensor("w", &[4], GgmlType::F32, vec![1u8; 16]);
    let gbytes = gb.build();
    let gf = GgufFile::parse(&gbytes).expect("parse parity gguf");

    assert_eq!(gf.get_u32("scalar_u32"), Some(42));
    assert_eq!(gf.get_u32("scalar_neg_i32"), None);
    assert_eq!(gf.get_u32("scalar_big_u64"), None);
    assert_eq!(gf.get_f32("scalar_f32"), Some(3.5));
    assert_eq!(gf.get_u32_slice("arr_u32"), Some(&[10u32, 20, 30, 40][..]));
    assert_eq!(gf.get_i32_slice("arr_i32"), Some(&[-1i32, 0, 5][..]));
    assert_eq!(gf.get_u64_slice("arr_u64"), Some(&[100u64, 200, 300][..]));
    assert_eq!(gf.get_i64_slice("arr_i64"), Some(&[-5i64, 17][..]));
    assert_eq!(gf.get_f32_slice("arr_f32"), Some(&[1.25f32, -0.5][..]));
    assert_eq!(
        gf.get_bool_slice("arr_bool"),
        Some(&[true, false, true][..])
    );
    assert_eq!(gf.get_str_slice("arr_str"), Some(&["a", "bb"][..]));

    let mut u32_buf = Vec::with_capacity(16);
    let mut u64_buf = Vec::with_capacity(16);
    let mut bool_buf = Vec::with_capacity(16);
    for key in [
        "scalar_u32",
        "scalar_neg_i32",
        "arr_u32",
        "arr_i32",
        "arr_u64",
        "arr_i64",
        "arr_bool",
        "missing",
    ] {
        assert_eq!(
            gf.read_u32_or_array_into(key, 5, &mut u32_buf)
                .then(|| u32_buf.clone()),
            gf.get_u32_or_array(key, 5)
        );
        assert_eq!(
            gf.read_u64_array_into(key, &mut u64_buf)
                .then(|| u64_buf.clone()),
            gf.get_u64_array(key)
        );
        assert_eq!(
            gf.read_bool_array_into(key, &mut bool_buf)
                .then(|| bool_buf.clone()),
            gf.get_bool_array(key)
        );
    }

    // 2. Adversarial GGUF / DFlash2 / UTF-8 / token-ID probes (0 panics)
    assert!(gf.tensor_bytes("w").is_some());
    assert!(gf.tensor_bytes("missing").is_none());

    // Forged block_count = u64::MAX must fail cleanly without capacity overflow panic
    let mut forged_df = GgufBuilder::new();
    forged_df.kv_str("general.architecture", "dflash");
    forged_df.kv_u64("dflash.block_count", u64::MAX);
    forged_df.kv_u64_array("dflash.target_layers", vec![0, 1]);
    let forged_bytes = forged_df.build();
    let forged_gguf = GgufFile::parse(&forged_bytes).expect("gguf parses");
    assert!(DFlash2Model::from_gguf(&forged_gguf).is_err());

    // Truncated header & payload bytes, forged counts, bad alignment, and overflow offsets
    for cut in [0usize, 3, 7, 12, 20, gf.data_base + 15] {
        assert!(GgufFile::parse(&gbytes[..cut]).is_err());
    }
    for (bad_tensors, bad_kv) in [(u64::MAX, 0u64), (0, u64::MAX), (u64::MAX / 2, 1)] {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&bad_tensors.to_le_bytes());
        raw.extend_from_slice(&bad_kv.to_le_bytes());
        assert!(GgufFile::parse(&raw).is_err());
    }
    for bad_align in [0u32, 3] {
        let mut ab = GgufBuilder::new();
        ab.kv_u32("general.alignment", bad_align);
        assert!(GgufFile::parse(&ab.build()).is_err());
    }
    {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());
        raw.extend_from_slice(&1u64.to_le_bytes());
        let k = b"tokenizer.ggml.tokens";
        raw.extend_from_slice(&(k.len() as u64).to_le_bytes());
        raw.extend_from_slice(k);
        raw.extend_from_slice(&9u32.to_le_bytes());
        raw.extend_from_slice(&8u32.to_le_bytes());
        raw.extend_from_slice(&(u64::MAX / 4).to_le_bytes());
        assert!(GgufFile::parse(&raw).is_err());
    }
    // Exhaustive single-byte and invalid pair UTF-8 streaming + empty/huge/OOB token IDs
    let mut adv_dec = Utf8StreamDecoder::default();
    let mut adv_str = String::new();
    for b in 0..=255u8 {
        adv_dec.push_bytes_into(&[b], &mut adv_str);
    }
    adv_dec.push_bytes_into(
        &[0xC0, 0xAF, 0xED, 0xA0, 0x80, 0xF5, 0x80, 0x80, 0x80],
        &mut adv_str,
    );
    let adv_tok = build_tokenizer_for_pre("qwen4", false, 512);
    let mut huge_ids = vec![u32::MAX; 4_096];
    huge_ids.extend_from_slice(&adv_tok.encode("ok"));
    let mut adv_scratch = Vec::with_capacity(64);
    adv_tok.decode_tokens_into(&[], &mut adv_scratch, &mut adv_dec, &mut adv_str);
    adv_tok.decode_tokens_into(&huge_ids, &mut adv_scratch, &mut adv_dec, &mut adv_str);
    assert!(adv_str.ends_with("ok"));

    // 3. DFlash2 scalar vs array target_layers + select_greedy_draft vs select_greedy_draft_into parity
    for scalar in [false, true] {
        let df_bytes = build_synthetic_dflash2_gguf(256, 64, 8, GgmlType::Q8_0, scalar);
        let df_gguf = GgufFile::parse(&df_bytes).unwrap();
        let df = DFlash2Model::from_gguf(&df_gguf).unwrap();
        let expected_layers: Vec<usize> = if scalar {
            vec![12; 5]
        } else {
            vec![20, 24, 28, 32, 36]
        };
        assert_eq!(df.config.target_layers, expected_layers);

        let mut rng = Lcg(0xDF12_3456);
        let n_draft = 6usize;
        let top_k = 8usize;
        let rank = 64usize;
        let cands: Vec<u32> = (0..(n_draft * top_k))
            .map(|_| rng.next_u32() % 256)
            .collect();
        let uni: Vec<f32> = (0..(n_draft * top_k)).map(|_| rng.next_f32()).collect();
        let gates: Vec<f32> = (0..(n_draft * rank)).map(|_| rng.next_f32()).collect();

        let mut want = Vec::new();
        let mut got_slice = [0u32; 8];
        for p_min in [0.0f32, 0.25] {
            df.select_greedy_draft(9, n_draft, &cands, &uni, &gates, p_min, &mut want);
            let query = DFlash2DraftQuery {
                anchor_token: 9,
                n_draft,
                cand_ids: &cands,
                cand_unary: &uni,
                gates: &gates,
                p_min,
            };
            let n = df.select_greedy_draft_into(&query, &mut got_slice);
            assert_eq!(&got_slice[..n], want.as_slice());

            // Short slice truncation safety
            let mut short_out = [0u32; 2];
            let n_short = df.select_greedy_draft_into(&query, &mut short_out);
            assert_eq!(n_short, want.len().min(2));
            assert_eq!(&short_out[..n_short], &want[..n_short]);

            // Adversarial huge n_draft with tiny slice -> no panic
            let overflow_query = DFlash2DraftQuery {
                n_draft: usize::MAX,
                ..query
            };
            assert_eq!(df.select_greedy_draft_into(&overflow_query, &mut []), 0);
        }
    }

    // 4. RouteCrack propose_draft_array & propose_draft_into_slice bit-exact parity + NaN/-0 arbiter math
    for heavy in [false, true] {
        let mut eng = RouteCrackEngine::new(heavy);
        let mut empty_vec = vec![99];
        eng.propose_draft(&mut empty_vec);
        assert!(empty_vec.is_empty());
        assert_eq!(eng.propose_draft_array().1, 0);

        let seed: Vec<u32> = (0..300).map(|i| 10 + (i % 23) as u32).collect();
        eng.observe_tokens(&seed);
        let mut draft_vec = Vec::with_capacity(RC2_MAX_DRAFT);
        let mut draft_slice = [0u32; 3];
        for step in 0..400u32 {
            eng.propose_draft(&mut draft_vec);
            let (arr, arr_len) = eng.propose_draft_array();
            assert_eq!(&arr[..arr_len], draft_vec.as_slice());
            let sl_len = eng.propose_draft_into_slice(&mut draft_slice);
            assert_eq!(sl_len, arr_len.min(draft_slice.len()));
            assert_eq!(&draft_slice[..sl_len], &arr[..sl_len]);

            let acc = if (step % 3) == 0 {
                draft_vec.len()
            } else {
                draft_vec.len().saturating_sub(1)
            };
            let committed = [10 + ((step + 5) % 23), 10 + ((step + 6) % 23)];
            eng.record_step(&draft_vec, acc, &committed[..1 + ((step as usize) & 1)]);
        }
        assert!(eng.stats.total_drafted > 0);
    }

    // Math NaN & signed-zero sanity on predict_accept_prob and select_top_k_indices
    let f_neg_zero = Rc2StepFeatures {
        mtp_p1: -0.0,
        mtp_margin: -0.0,
        ..Rc2StepFeatures::default()
    };
    let f_pos_zero = Rc2StepFeatures::default();
    for w in [&RC2_DRAFTLESS_ARBITER, &RC2_HEAVY_MOE_DRAFTLESS_ARBITER] {
        assert_eq!(
            predict_accept_prob(&f_neg_zero, w).to_bits(),
            predict_accept_prob(&f_pos_zero, w).to_bits()
        );
    }
    let mut ti = [0usize; 2];
    let mut tv = [0.0f32; 2];
    assert_eq!(
        select_top_k_indices(&[f32::NAN, -0.0, 0.0], 2, &mut ti, &mut tv),
        2
    );
    assert_eq!(ti, [1, 2]);
}

#[test]
fn steady_state_zero_alloc_10k_proof() {
    assert_alloc_canary_active();

    let tok_q4 = build_tokenizer_for_pre("qwen4", false, 512);
    let tok_bpe = build_tokenizer_for_pre("gpt-4o", false, 512);
    let mut scratch = EncodeScratch::new();
    let mut ids = Vec::with_capacity(2048);

    let short_only = "function attention deadbeef cafebabe hello world 123456 ";
    let mixed_long = "<|im_start|>user\nfn aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa(cache: &mut Buffer) { Привет мир 🚀 }<|im_end|>";
    let msgs = vec![
        ChatMessage {
            role: ChatRole::System,
            content: String::from("System prompt"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::User,
            content: String::from("function attention"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning: Some(String::from("think")),
            tool_calls: vec![ChatToolCall {
                id: String::from("c1"),
                name: String::from("read_file"),
                params: vec![(String::from("path"), String::from("/tmp/x"))],
                raw_arguments: String::from("{\"path\":\"/tmp/x\"}"),
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: String::from("ok"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(String::from("c1")),
        },
    ];
    let tools = r#"[{"name":"read_file","parameters":{}}]"#;

    // Warm up reusable scratch buffers once.
    tok_q4.encode_with_scratch(mixed_long, &mut ids, &mut scratch);
    tok_q4.encode_openai_messages_into(&msgs, Some(tools), true, None, &mut ids, &mut scratch);
    tok_bpe.encode_with_scratch(mixed_long, &mut ids, &mut scratch);

    let decoded_sample_ids = tok_q4.encode("function attention Привет мир! 日本語 🚀🔥 ");
    let mut dec = Utf8StreamDecoder::default();
    let mut byte_buf = Vec::with_capacity(64);
    let mut str_out = String::with_capacity(512);
    // Prime Utf8StreamDecoder pending capacity with one split 4-byte UTF-8 char.
    dec.push_bytes_into(&[0xF0, 0x9F], &mut str_out);
    dec.push_bytes_into(&[0x9A, 0x80], &mut str_out);
    str_out.clear();

    // Verify zero heap allocations across 10,000 encode / chat / delta / decode cycles.
    let (tok_allocs, ()) = count_thread_allocs(|| {
        for i in 0..2_500usize {
            ids.clear();
            tok_q4.encode_into(short_only, &mut ids);
            ids.clear();
            tok_q4.encode_with_scratch(mixed_long, &mut ids, &mut scratch);
            ids.clear();
            tok_bpe.encode_with_scratch(mixed_long, &mut ids, &mut scratch);
            tok_q4.encode_openai_messages_into(
                &msgs,
                Some(tools),
                (i & 1) == 0,
                None,
                &mut ids,
                &mut scratch,
            );
            tok_q4.encode_next_user_turn_delta_into(
                tok_q4.im_end_id,
                "follow up",
                false,
                true,
                &mut ids,
                &mut scratch,
            );
            tok_q4.encode_tool_result_delta_into(
                tok_q4.im_end_id,
                "read_file",
                "done",
                false,
                &mut ids,
                &mut scratch,
            );

            str_out.clear();
            tok_q4.decode_tokens_into(&decoded_sample_ids, &mut byte_buf, &mut dec, &mut str_out);
            dec.push_bytes_into(&[0xF0, 0x9F], &mut str_out);
            dec.push_bytes_into(&[0x9A, 0x80, b' ', b'o', b'k'], &mut str_out);
        }
    });
    assert_eq!(
        tok_allocs, 0,
        "10,000+ tokenizer encode/chat/delta/decode ops must perform 0 heap allocs"
    );

    // GGUF zero-alloc slice + buffer-reusing readers across 10,000 lookups
    let mut gb = GgufBuilder::new();
    gb.kv_u64_array("dflash.target_layers", vec![20, 24, 28, 32, 36]);
    gb.kv_i32_array("arr_i32", vec![1, 2, 3, 4]);
    gb.kv_bool_array("arr_bool", vec![true, false, true]);
    gb.add_tensor("w", &[64], GgmlType::F32, fill_f32(64, 7));
    let gbytes = gb.build();
    let gguf = GgufFile::parse(&gbytes).unwrap();
    let mut u64_out = Vec::with_capacity(16);
    let mut u32_out = Vec::with_capacity(16);
    let mut bool_out = Vec::with_capacity(16);
    let (gguf_allocs, gguf_sum) = count_thread_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            if let Some((_, bytes)) = gguf.tensor_bytes("w") {
                acc += bytes.len();
            }
            if let Some(s) = gguf.get_u64_slice("dflash.target_layers") {
                acc += s.len();
            }
            if gguf.read_u64_array_into("dflash.target_layers", &mut u64_out) {
                acc += u64_out.len();
            }
            if gguf.read_u32_or_array_into("arr_i32", 4, &mut u32_out) {
                acc += u32_out.len();
            }
            if gguf.read_bool_array_into("arr_bool", &mut bool_out) {
                acc += bool_out.len();
            }
        }
        acc
    });
    assert_eq!(
        gguf_allocs, 0,
        "10,000 GGUF steady-state lookups must perform 0 heap allocs"
    );
    assert!(gguf_sum > 0);

    // DFlash2 select_greedy_draft_into + RouteCrack propose_draft_array/record_step 10k 0-alloc
    let df_bytes = build_synthetic_dflash2_gguf(256, 64, 8, GgmlType::Q8_0, false);
    let df_gguf = GgufFile::parse(&df_bytes).unwrap();
    let df = DFlash2Model::from_gguf(&df_gguf).unwrap();
    let mut rng = Lcg(0xBEEF_4455);
    let cands: Vec<u32> = (0..(5 * 8)).map(|_| rng.next_u32() % 256).collect();
    let uni: Vec<f32> = (0..(5 * 8)).map(|_| rng.next_f32()).collect();
    let gates: Vec<f32> = (0..(5 * 64)).map(|_| rng.next_f32()).collect();
    let df_q = DFlash2DraftQuery {
        anchor_token: 3,
        n_draft: 5,
        cand_ids: &cands,
        cand_unary: &uni,
        gates: &gates,
        p_min: 0.25,
    };
    let mut df_out = [0u32; 5];

    let mut rc = RouteCrackEngine::new(false);
    let seed: Vec<u32> = (0..256).map(|i| 1 + (i % 19) as u32).collect();
    rc.observe_tokens(&seed);

    let (spec_allocs, spec_sum) = count_thread_allocs(|| {
        let mut s = 0usize;
        for step in 0..10_000u32 {
            s += df.select_greedy_draft_into(&df_q, &mut df_out);
            let (draft, dlen) = rc.propose_draft_array();
            let acc = dlen.saturating_sub(usize::from((step & 1) == 1));
            rc.record_step(&draft[..dlen], acc, &[1 + ((step + 3) % 19)]);
            if step % 2_000 == 1_999 {
                rc.clear();
                rc.observe_tokens(&seed);
            }
            s += dlen;
        }
        s
    });
    assert_eq!(
        spec_allocs, 0,
        "10,000 DFlash2 + RouteCrack steady-state steps must perform 0 heap allocs"
    );
    assert!(spec_sum > 0);
}

#[test]
fn bench_llm_core_hotpath_abab() {
    let tok = build_tokenizer_for_pre("qwen4", false, 4096);
    let tok_bpe = build_tokenizer_for_pre("gpt-4o", false, 4096);
    let prompt_4k = build_synthetic_prompt(4096);
    let mut scratch = EncodeScratch::new();
    let mut out_ids = Vec::with_capacity(4096);
    tok.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch);
    tok_bpe.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch);

    let iters = 80usize;
    for _ in 0..8 {
        let v = tok.encode(&prompt_4k);
        out_ids.clear();
        tok.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch);
        std::hint::black_box(&v);
    }

    let (alloc_base, _) = count_thread_allocs(|| tok.encode(&prompt_4k));
    out_ids.clear();
    let (alloc_opt, ()) =
        count_thread_allocs(|| tok.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch));

    let mut enc_base_us = [0.0f64; 2];
    let mut enc_opt_us = [0.0f64; 2];
    let mut chk_base = 0usize;
    let mut chk_opt = 0usize;
    for pair in 0..2 {
        let t0 = Instant::now();
        for _ in 0..iters {
            let v = tok.encode(&prompt_4k);
            chk_base += v.len();
            std::hint::black_box(&v);
        }
        enc_base_us[pair] = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            out_ids.clear();
            tok.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch);
            chk_opt += out_ids.len();
            std::hint::black_box(&out_ids);
        }
        enc_opt_us[pair] = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    }
    assert_eq!(chk_base, chk_opt);
    let b_enc = (enc_base_us[0] + enc_base_us[1]) * 0.5;
    let o_enc = (enc_opt_us[0] + enc_opt_us[1]) * 0.5;
    println!(
        "ABAB tok_encode_4k base_us={b_enc:.2} ({:.2},{:.2}) base_allocs={alloc_base} opt_us={o_enc:.2} ({:.2},{:.2}) opt_allocs={alloc_opt} speedup={:.2}x",
        enc_base_us[0],
        enc_base_us[1],
        enc_opt_us[0],
        enc_opt_us[1],
        b_enc / o_enc
    );

    let (bpe_alloc_base, _) = count_thread_allocs(|| tok_bpe.encode(&prompt_4k));
    out_ids.clear();
    let (bpe_alloc_opt, ()) =
        count_thread_allocs(|| tok_bpe.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch));
    let mut bpe_base_us = [0.0f64; 2];
    let mut bpe_opt_us = [0.0f64; 2];
    for pair in 0..2 {
        let t0 = Instant::now();
        for _ in 0..iters {
            let v = tok_bpe.encode(&prompt_4k);
            std::hint::black_box(&v);
        }
        bpe_base_us[pair] = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            out_ids.clear();
            tok_bpe.encode_with_scratch(&prompt_4k, &mut out_ids, &mut scratch);
            std::hint::black_box(&out_ids);
        }
        bpe_opt_us[pair] = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    }
    let b_bpe = (bpe_base_us[0] + bpe_base_us[1]) * 0.5;
    let o_bpe = (bpe_opt_us[0] + bpe_opt_us[1]) * 0.5;
    println!(
        "ABAB tok_encode_bpe_4k base_us={b_bpe:.2} base_allocs={bpe_alloc_base} opt_us={o_bpe:.2} opt_allocs={bpe_alloc_opt} speedup={:.2}x",
        b_bpe / o_bpe
    );

    // Paired ABAB: streamed decode (alloc per token vs decode_tokens_into + push_bytes_into)
    let tok_ids = tok.encode(&prompt_4k);
    let mut dec_a = Utf8StreamDecoder::default();
    let mut dec_b = Utf8StreamDecoder::default();
    let mut byte_buf = Vec::with_capacity(64);
    let mut out_str = String::with_capacity(prompt_4k.len() + 64);
    tok.decode_tokens_into(&tok_ids, &mut byte_buf, &mut dec_b, &mut out_str);

    let (dec_alloc_base, _) = count_thread_allocs(|| {
        let mut s = String::new();
        for &id in &tok_ids {
            let b = tok.decode_token_bytes(id);
            s.push_str(&dec_a.push_bytes(&b));
        }
        s
    });
    let (dec_alloc_opt, ()) = count_thread_allocs(|| {
        out_str.clear();
        tok.decode_tokens_into(&tok_ids, &mut byte_buf, &mut dec_b, &mut out_str);
    });
    let mut dec_base_us = [0.0f64; 2];
    let mut dec_opt_us = [0.0f64; 2];
    for pair in 0..2 {
        let t0 = Instant::now();
        for _ in 0..iters {
            let mut s = String::new();
            for &id in &tok_ids {
                let b = tok.decode_token_bytes(id);
                s.push_str(&dec_a.push_bytes(&b));
            }
            std::hint::black_box(&s);
        }
        dec_base_us[pair] = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            out_str.clear();
            tok.decode_tokens_into(&tok_ids, &mut byte_buf, &mut dec_b, &mut out_str);
            std::hint::black_box(&out_str);
        }
        dec_opt_us[pair] = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    }
    let b_dec = (dec_base_us[0] + dec_base_us[1]) * 0.5;
    let o_dec = (dec_opt_us[0] + dec_opt_us[1]) * 0.5;
    println!(
        "ABAB tok_decode_4k base_us={b_dec:.2} base_allocs={dec_alloc_base} opt_us={o_dec:.2} opt_allocs={dec_alloc_opt} speedup={:.2}x",
        b_dec / o_dec
    );

    // Paired ABAB: OpenAI messages with tools (allocating vs scratch-reusing zero-alloc)
    let msgs = vec![
        ChatMessage {
            role: ChatRole::System,
            content: String::from("System prompt"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::User,
            content: String::from("Check attention buffer and return cache status"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Assistant,
            content: String::new(),
            reasoning: Some(String::from("inspect")),
            tool_calls: vec![ChatToolCall {
                id: String::from("c1"),
                name: String::from("read_file"),
                params: vec![(String::from("path"), String::from("/etc/hosts"))],
                raw_arguments: String::from("{\"path\":\"/etc/hosts\"}"),
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: String::from("ok"),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(String::from("c1")),
        },
    ];
    let tools = r#"[{"name":"read_file","parameters":{"type":"object"}}]"#;
    tok.encode_openai_messages_into(&msgs, Some(tools), true, None, &mut out_ids, &mut scratch);
    let (oai_alloc_base, _) =
        count_thread_allocs(|| tok.encode_openai_messages(&msgs, Some(tools), true, None));
    let (oai_alloc_opt, ()) = count_thread_allocs(|| {
        tok.encode_openai_messages_into(&msgs, Some(tools), true, None, &mut out_ids, &mut scratch)
    });
    assert_eq!(oai_alloc_opt, 0);
    let mut oai_base_us = [0.0f64; 2];
    let mut oai_opt_us = [0.0f64; 2];
    for pair in 0..2 {
        let t0 = Instant::now();
        for _ in 0..400 {
            let v = tok.encode_openai_messages(&msgs, Some(tools), true, None);
            std::hint::black_box(&v);
        }
        oai_base_us[pair] = t0.elapsed().as_secs_f64() * 1e6 / 400.0;

        let t1 = Instant::now();
        for _ in 0..400 {
            tok.encode_openai_messages_into(
                &msgs,
                Some(tools),
                true,
                None,
                &mut out_ids,
                &mut scratch,
            );
            std::hint::black_box(&out_ids);
        }
        oai_opt_us[pair] = t1.elapsed().as_secs_f64() * 1e6 / 400.0;
    }
    let b_oai = (oai_base_us[0] + oai_base_us[1]) * 0.5;
    let o_oai = (oai_opt_us[0] + oai_opt_us[1]) * 0.5;
    println!(
        "ABAB openai_chat_tools base_us={b_oai:.2} base_allocs={oai_alloc_base} opt_us={o_oai:.2} opt_allocs={oai_alloc_opt} speedup={:.2}x",
        b_oai / o_oai
    );

    // Paired ABAB: GGUF array getters (owned Vec vs borrowed slice + *_into)
    let mut gb = GgufBuilder::new();
    gb.kv_u64_array("layers", (0..64u64).collect());
    gb.kv_u32_array("ratios", (0..64u32).collect());
    gb.kv_bool_array("flags", vec![true; 64]);
    let gbytes = gb.build();
    let gf = GgufFile::parse(&gbytes).unwrap();
    let mut r_u64 = Vec::with_capacity(64);
    let mut r_u32 = Vec::with_capacity(64);
    let (gguf_alloc_base, _) = count_thread_allocs(|| {
        (
            gf.get_u64_array("layers").unwrap().len(),
            gf.get_u32_or_array("ratios", 64).unwrap().len(),
            gf.get_bool_array("flags").unwrap().len(),
        )
    });
    let (gguf_alloc_opt, _) = count_thread_allocs(|| {
        gf.read_u64_array_into("layers", &mut r_u64);
        gf.read_u32_or_array_into("ratios", 64, &mut r_u32);
        (
            gf.get_u64_slice("layers").unwrap().len(),
            r_u32.len(),
            gf.get_bool_slice("flags").unwrap().len(),
        )
    });
    let mut gg_base_us = [0.0f64; 2];
    let mut gg_opt_us = [0.0f64; 2];
    for pair in 0..2 {
        let t0 = Instant::now();
        for _ in 0..2_000 {
            let a = gf.get_u64_array("layers").unwrap();
            let b = gf.get_u32_or_array("ratios", 64).unwrap();
            let c = gf.get_bool_array("flags").unwrap();
            std::hint::black_box((a.len(), b.len(), c.len()));
        }
        gg_base_us[pair] = t0.elapsed().as_secs_f64() * 1e6 / 2_000.0;

        let t1 = Instant::now();
        for _ in 0..2_000 {
            let a = gf.get_u64_slice("layers").unwrap();
            gf.read_u32_or_array_into("ratios", 64, &mut r_u32);
            let c = gf.get_bool_slice("flags").unwrap();
            std::hint::black_box((a.len(), r_u32.len(), c.len()));
        }
        gg_opt_us[pair] = t1.elapsed().as_secs_f64() * 1e6 / 2_000.0;
    }
    let b_gg = (gg_base_us[0] + gg_base_us[1]) * 0.5;
    let o_gg = (gg_opt_us[0] + gg_opt_us[1]) * 0.5;
    println!(
        "ABAB gguf_meta_read base_us={b_gg:.3} base_allocs={gguf_alloc_base} opt_us={o_gg:.3} opt_allocs={gguf_alloc_opt} speedup={:.2}x",
        b_gg / o_gg
    );

    // Paired ABAB: RouteCrack propose_draft (fresh Vec vs propose_draft_array)
    let mut rc = RouteCrackEngine::new(false);
    let rc_seed: Vec<u32> = (0..512).map(|i| 10 + (i % 29) as u32).collect();
    rc.observe_tokens(&rc_seed);
    let (rc_alloc_base, _) = count_thread_allocs(|| {
        let mut d = Vec::new();
        rc.propose_draft(&mut d);
        d
    });
    let (rc_alloc_opt, _) = count_thread_allocs(|| rc.propose_draft_array());
    let mut rc_base_us = [0.0f64; 2];
    let mut rc_opt_us = [0.0f64; 2];
    for pair in 0..2 {
        let t0 = Instant::now();
        for _ in 0..2_000 {
            let mut d = Vec::new();
            rc.propose_draft(&mut d);
            std::hint::black_box(&d);
        }
        rc_base_us[pair] = t0.elapsed().as_secs_f64() * 1e6 / 2_000.0;

        let t1 = Instant::now();
        for _ in 0..2_000 {
            let d = rc.propose_draft_array();
            std::hint::black_box(&d);
        }
        rc_opt_us[pair] = t1.elapsed().as_secs_f64() * 1e6 / 2_000.0;
    }
    let b_rc = (rc_base_us[0] + rc_base_us[1]) * 0.5;
    let o_rc = (rc_opt_us[0] + rc_opt_us[1]) * 0.5;
    println!(
        "ABAB routecrack_draft base_us={b_rc:.3} base_allocs={rc_alloc_base} opt_us={o_rc:.3} opt_allocs={rc_alloc_opt} speedup={:.2}x",
        b_rc / o_rc
    );

    // Paired ABAB: DFlash2 load + select_greedy_draft_into
    let df_bytes = build_synthetic_dflash2_gguf(256, 64, 8, GgmlType::Q8_0, false);
    let df_gguf = GgufFile::parse(&df_bytes).unwrap();
    let (df_load_allocs, df) = count_thread_allocs(|| DFlash2Model::from_gguf(&df_gguf).unwrap());
    let t_df = Instant::now();
    for _ in 0..200 {
        let m = DFlash2Model::from_gguf(&df_gguf).unwrap();
        std::hint::black_box(m.config.vocab_size);
    }
    let df_load_us = t_df.elapsed().as_secs_f64() * 1e6 / 200.0;
    let mut rng = Lcg(0xDD11_2233);
    let cands: Vec<u32> = (0..(5 * 8)).map(|_| rng.next_u32() % 256).collect();
    let uni: Vec<f32> = (0..(5 * 8)).map(|_| rng.next_f32()).collect();
    let gates: Vec<f32> = (0..(5 * 64)).map(|_| rng.next_f32()).collect();
    let q = DFlash2DraftQuery {
        anchor_token: 3,
        n_draft: 5,
        cand_ids: &cands,
        cand_unary: &uni,
        gates: &gates,
        p_min: 0.25,
    };
    let mut df_slice = [0u32; 5];
    let (df_sel_allocs, _) = count_thread_allocs(|| df.select_greedy_draft_into(&q, &mut df_slice));
    let t_sel = Instant::now();
    for _ in 0..2_000 {
        let n = df.select_greedy_draft_into(&q, &mut df_slice);
        std::hint::black_box(n);
    }
    let df_sel_us = t_sel.elapsed().as_secs_f64() * 1e6 / 2_000.0;
    println!(
        "ABAB dflash2 load_us={df_load_us:.2} load_allocs={df_load_allocs} sel_us={df_sel_us:.3} sel_allocs={df_sel_allocs}"
    );
}
