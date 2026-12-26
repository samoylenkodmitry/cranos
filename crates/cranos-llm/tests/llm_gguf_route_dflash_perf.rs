use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use cranos_llm::dflash2::DFlash2Model;
use cranos_llm::gguf::{GgmlType, GgufFile, GgufValue};
use cranos_llm::math::{f32_exp, f32_to_f16};
use cranos_llm::quant::{SimdCaps, dequantize_row, dot_row_f32};
use cranos_llm::routecrack::{
    RC2_DRAFTLESS_ARBITER, RC2_HEAVY_MOE_DRAFTLESS_ARBITER, Rc2L1ArbiterWeights, Rc2StepFeatures,
    RouteCrackEngine, predict_accept_prob, select_top_k_indices,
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

fn assert_alloc_canary_active() {
    let (n, boxed) = count_thread_allocs(|| Box::new([0xA5u8; 64]));
    std::hint::black_box(&boxed);
    assert!(
        n >= 1,
        "counting allocator canary failed to observe heap allocation"
    );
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
    F32(f32),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    U32Array(Vec<u32>),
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
                GgufKvVal::U64Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufKvVal::F32Array(arr) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        out.extend_from_slice(&x.to_bits().to_le_bytes());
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

fn build_large_gguf(n_tensors: usize, vocab_size: usize) -> (Vec<u8>, Vec<String>) {
    let mut b = GgufBuilder::new();
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_str("general.name", "synthetic-large-gguf");
    b.kv_u32("general.alignment", 32);
    b.kv_u32("qwen4exp.block_count", 48);
    b.kv_u32("qwen4exp.embedding_length", 2048);
    b.kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_bool("tokenizer.ggml.add_bos_token", false);
    b.kv_u64_array("qwen4exp.layer_ids", vec![0, 4, 8, 12]);
    b.kv_bool_array("qwen4exp.layer_flags", vec![true, false, true, true]);

    let tokens: Vec<String> = (0..vocab_size).map(|i| format!("tok_{i:05}")).collect();
    let merges: Vec<String> = (0..vocab_size.saturating_sub(1))
        .map(|i| format!("tok_{i:05} tok_{:05}", i + 1))
        .collect();
    let token_types = vec![1i32; vocab_size];
    let scores = vec![0.0f32; vocab_size];
    b.kv_str_array("tokenizer.ggml.tokens", tokens);
    b.kv_str_array("tokenizer.ggml.merges", merges);
    b.kv_i32_array("tokenizer.ggml.token_type", token_types);
    b.kv_f32_array("tokenizer.ggml.scores", scores);

    let mut names = Vec::with_capacity(n_tensors);
    let suffixes = [
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "ffn_norm.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
    ];
    for idx in 0..n_tensors {
        let layer = idx / suffixes.len();
        let suf = suffixes[idx % suffixes.len()];
        let name = format!("blk.{layer}.{suf}");
        let mut raw = vec![0u8; 32];
        raw[0..4].copy_from_slice(&(idx as u32).to_le_bytes());
        b.add_tensor(&name, &[8], GgmlType::F32, raw);
        names.push(name);
    }
    (b.build(), names)
}

fn fill_q8_0_rows(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let rb = GgmlType::Q8_0.row_bytes(cols);
    let nb = cols / 32;
    let mut out = vec![0u8; rows * rb];
    for r in 0..rows {
        for b in 0..nb {
            let off = r * rb + b * 34;
            let d = f32_to_f16(0.015 + ((rng.next_u32() & 0x7F) as f32) * 0.0002);
            out[off..off + 2].copy_from_slice(&d.to_le_bytes());
            for i in 0..32 {
                let q = ((rng.next_u32() % 251) as i32 - 125) as i8;
                out[off + 2 + i] = q as u8;
            }
        }
    }
    out
}

fn build_synthetic_dflash2_gguf(
    vocab_size: usize,
    rank: usize,
    top_k: usize,
    sel_ty: GgmlType,
) -> Vec<u8> {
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
    b.kv_f32("dflash.rope.freq_base", 10_000_000.0);
    b.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    b.kv_u32("dflash.block_size", 8);
    b.kv_u32("dflash.conv_kernel_size", 2);
    b.kv_u32("dflash.conv_group_size", 16);
    b.kv_u32("dflash.selector_rank", rank as u32);
    b.kv_u32("dflash.selector_top_k", top_k as u32);
    b.kv_u32("dflash.attention.sliding_window", 2048);
    b.kv_bool("dflash.attention.causal", true);
    b.kv_u32("tokenizer.ggml.mask_token_id", 248077);
    b.kv_u32_array("dflash.target_layers", vec![4, 8]);

    let make_sel_data = |seed: u64| -> Vec<u8> {
        match sel_ty {
            GgmlType::Q8_0 => fill_q8_0_rows(vocab_size, rank, seed),
            GgmlType::F16 => {
                let mut rng = Lcg(seed);
                let mut out = Vec::with_capacity(vocab_size * rank * 2);
                for _ in 0..(vocab_size * rank) {
                    out.extend_from_slice(&f32_to_f16(rng.next_f32() * 0.4).to_le_bytes());
                }
                out
            }
            GgmlType::F32 => {
                let mut rng = Lcg(seed);
                let mut out = Vec::with_capacity(vocab_size * rank * 4);
                for _ in 0..(vocab_size * rank) {
                    out.extend_from_slice(&(rng.next_f32() * 0.4).to_le_bytes());
                }
                out
            }
            _ => unreachable!(),
        }
    };

    b.add_tensor(
        "selector_hidden.weight",
        &[dim, rank],
        GgmlType::Q8_0,
        fill_q8_0_rows(rank, dim, 0xDF01),
    );
    b.add_tensor(
        "selector_predecessor.weight",
        &[rank, vocab_size],
        sel_ty,
        make_sel_data(0xDF02),
    );
    b.add_tensor(
        "selector_successor.weight",
        &[rank, vocab_size],
        sel_ty,
        make_sel_data(0xDF03),
    );
    b.add_tensor(
        "fc.weight",
        &[dim, dim],
        GgmlType::Q8_0,
        fill_q8_0_rows(dim, dim, 0xDF04),
    );
    b.add_tensor(
        "enc.output_norm.weight",
        &[dim],
        GgmlType::F32,
        vec![0u8; dim * 4],
    );
    b.add_tensor(
        "output_norm.weight",
        &[dim],
        GgmlType::F32,
        vec![0u8; dim * 4],
    );
    for il in 0..n_layers {
        let s = 0xDF10 + (il as u64) * 32;
        b.add_tensor(
            &format!("blk.{il}.attn_norm.weight"),
            &[dim],
            GgmlType::F32,
            vec![0u8; dim * 4],
        );
        b.add_tensor(
            &format!("blk.{il}.attn_conv_base"),
            &[4 * dim],
            GgmlType::F32,
            vec![0u8; 4 * dim * 4],
        );
        b.add_tensor(
            &format!("blk.{il}.attn_conv_proj.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, dim, s + 1),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_q.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, dim, s + 2),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_k.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, dim, s + 3),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_v.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, dim, s + 4),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_output.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, dim, s + 5),
        );
        b.add_tensor(
            &format!("blk.{il}.attn_q_norm.weight"),
            &[16],
            GgmlType::F32,
            vec![0u8; 16 * 4],
        );
        b.add_tensor(
            &format!("blk.{il}.attn_k_norm.weight"),
            &[16],
            GgmlType::F32,
            vec![0u8; 16 * 4],
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_norm.weight"),
            &[dim],
            GgmlType::F32,
            vec![0u8; dim * 4],
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_conv_base"),
            &[4 * dim],
            GgmlType::F32,
            vec![0u8; 4 * dim * 4],
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_conv_proj.weight"),
            &[dim, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, dim, s + 6),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_gate.weight"),
            &[dim, ff],
            GgmlType::Q8_0,
            fill_q8_0_rows(ff, dim, s + 7),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_up.weight"),
            &[dim, ff],
            GgmlType::Q8_0,
            fill_q8_0_rows(ff, dim, s + 8),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_down.weight"),
            &[ff, dim],
            GgmlType::Q8_0,
            fill_q8_0_rows(dim, ff, s + 9),
        );
    }
    b.build()
}

fn ref_predict_accept_prob(f: &Rc2StepFeatures, w: &Rc2L1ArbiterWeights) -> f32 {
    let san = |v: f32| if v.is_finite() { v } else { 0.0 };
    let x = [
        san(f.mtp_p1),
        san(f.mtp_margin),
        san(f.suffix_match_len),
        san(f.suffix_hit_count),
        san(f.zone_is_hot),
        san(f.sf_tt_wins),
        san(f.sf_tt_history),
        san(f.depth_d),
        san(f.recent_accept_ema),
        san(f.is_structural_tok),
    ];
    let mut h = w.b1;
    for j in 0..10 {
        for i in 0..16 {
            h[i] += x[j] * w.w1_col[j][i];
        }
    }
    let mut z = w.b2;
    for i in 0..16 {
        let act = if h[i].is_nan() || h[i] <= 0.0 {
            0.0
        } else if h[i] >= 1.0 {
            1.0
        } else {
            h[i]
        };
        z += act * w.w2[i];
    }
    if z.is_nan() || z <= -12.0 {
        return 0.000006;
    }
    if z >= 12.0 {
        return 0.999994;
    }
    1.0 / (1.0 + (-z).exp())
}

fn ref_select_top_k_naive(
    scores: &[f32],
    k: usize,
    out_idx: &mut [usize],
    out_val: &mut [f32],
) -> usize {
    let cap = k.min(scores.len()).min(out_idx.len()).min(out_val.len());
    let mut chosen = vec![false; scores.len()];
    let mut picked = 0usize;
    for slot in 0..cap {
        let mut best_i: Option<usize> = None;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in scores.iter().enumerate() {
            if chosen[i] || v.is_nan() {
                continue;
            }
            if best_i.is_none() || v > best_v {
                best_v = v;
                best_i = Some(i);
            }
        }
        let Some(bi) = best_i else {
            break;
        };
        chosen[bi] = true;
        out_idx[slot] = bi;
        out_val[slot] = best_v;
        picked += 1;
    }
    picked
}

struct DFlash2Query<'a> {
    anchor_token: u32,
    n_draft: usize,
    cand_ids: &'a [u32],
    cand_unary: &'a [f32],
    gates: &'a [f32],
    p_min: f32,
}

fn ref_dflash2_select_greedy_draft(
    df: &DFlash2Model<'_>,
    q: &DFlash2Query<'_>,
    out_tokens: &mut Vec<u32>,
) {
    out_tokens.clear();
    let rank = df.config.selector_rank;
    let top_k = df.config.selector_top_k;
    let prev_rb = df.selector_prev.ty.row_bytes(rank);
    let next_rb = df.selector_next.ty.row_bytes(rank);
    let mut prev_buf = [0.0f32; 512];
    let mut cond_buf = [0.0f32; 512];
    let mut next_buf = [0.0f32; 512];
    let mut scores = [0.0f32; 32];

    let mut prev_tok = q.anchor_token as usize;
    for p in 0..q.n_draft {
        if prev_tok >= df.config.vocab_size {
            break;
        }
        let pr = &df.selector_prev.data[prev_tok * prev_rb..(prev_tok + 1) * prev_rb];
        dequantize_row(df.selector_prev.ty, pr, &mut prev_buf[..rank]);
        let g = &q.gates[p * rank..(p + 1) * rank];
        for r in 0..rank {
            cond_buf[r] = prev_buf[r] * g[r];
        }
        let c_ids = &q.cand_ids[p * top_k..(p + 1) * top_k];
        let c_uni = &q.cand_unary[p * top_k..(p + 1) * top_k];
        let mut best_k = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for k in 0..top_k {
            let cid = c_ids[k] as usize;
            let mut dot = 0.0f32;
            if cid < df.config.vocab_size {
                let nr = &df.selector_next.data[cid * next_rb..(cid + 1) * next_rb];
                dequantize_row(df.selector_next.ty, nr, &mut next_buf[..rank]);
                for r in 0..rank {
                    dot += cond_buf[r] * next_buf[r];
                }
            }
            let s = c_uni[k] + dot;
            scores[k] = s;
            if s > best_s {
                best_s = s;
                best_k = k;
            }
        }
        if q.p_min > 0.0 {
            let mut sum_e = 0.0f32;
            for &sc in &scores[..top_k] {
                sum_e += f32_exp(sc - best_s);
            }
            if 1.0 / sum_e < q.p_min {
                break;
            }
        }
        let picked = c_ids[best_k];
        out_tokens.push(picked);
        prev_tok = picked as usize;
    }
}

#[test]
fn gguf_parse_roundtrip_and_malformed_fuzz() {
    let (bytes, names) = build_large_gguf(2_000, 32_768);
    let gguf = GgufFile::parse(&bytes).expect("valid large GGUF must parse");
    assert_eq!(gguf.version, 3);
    assert_eq!(gguf.get_str("general.architecture"), Some("qwen4exp"));
    assert_eq!(gguf.get_str("general.name"), Some("synthetic-large-gguf"));
    assert_eq!(gguf.get_u64("qwen4exp.block_count"), Some(48));
    assert_eq!(gguf.get_u64("qwen4exp.embedding_length"), Some(2048));
    assert_eq!(
        gguf.get_f32("qwen4exp.attention.layer_norm_rms_epsilon"),
        Some(1e-6)
    );
    assert_eq!(gguf.get_bool("tokenizer.ggml.add_bos_token"), Some(false));
    assert_eq!(
        gguf.get_u64_array("qwen4exp.layer_ids").as_deref(),
        Some(&[0, 4, 8, 12][..])
    );
    assert_eq!(
        gguf.get_bool_array("qwen4exp.layer_flags").as_deref(),
        Some(&[true, false, true, true][..])
    );
    match gguf.kv.get("tokenizer.ggml.tokens") {
        Some(GgufValue::StrArray(v)) => {
            assert_eq!(v.len(), 32_768);
            assert_eq!(v[0], "tok_00000");
            assert_eq!(v[32_767], "tok_32767");
        }
        other => panic!("unexpected tokens kv: {other:?}"),
    }
    match gguf.kv.get("tokenizer.ggml.merges") {
        Some(GgufValue::StrArray(v)) => {
            assert_eq!(v.len(), 32_767);
            assert_eq!(v[0], "tok_00000 tok_00001");
        }
        other => panic!("unexpected merges kv: {other:?}"),
    }
    match gguf.kv.get("tokenizer.ggml.scores") {
        Some(GgufValue::SkippedArray) => {}
        other => panic!("unused large scores array should be skipped, got {other:?}"),
    }

    assert_eq!(gguf.tensors.len(), 2_000);
    assert!(!gguf.tensors.is_empty());
    assert_eq!(gguf.tensors.iter().count(), 2_000);
    assert!(gguf.tensor_bytes("nonexistent.tensor").is_none());
    for (idx, name) in names.iter().enumerate() {
        let (info, data) = gguf.tensor_bytes(name).expect("tensor present");
        assert_eq!(info.dims[0], 8);
        assert_eq!(info.ty, GgmlType::F32);
        assert_eq!(data.len(), 32);
        let tag = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        assert_eq!(tag, idx as u32);
    }

    // Verify duplicate KV and tensor key last-wins semantics.
    let mut dup = GgufBuilder::new();
    dup.kv_u32("dup.key", 11);
    dup.kv_u32("dup.key", 22);
    dup.add_tensor("t.dup", &[4], GgmlType::F32, vec![1u8; 16]);
    dup.add_tensor("t.dup", &[4], GgmlType::F32, vec![2u8; 16]);
    let dup_bytes = dup.build();
    let dup_gguf = GgufFile::parse(&dup_bytes).expect("duplicate key GGUF parses");
    assert_eq!(dup_gguf.get_u64("dup.key"), Some(22));
    assert_eq!(dup_gguf.tensor_bytes("t.dup").unwrap().1, &[2u8; 16]);

    // Malformed / adversarial GGUF probes: every probe MUST fail closed with Err, zero panics/OOM.
    let mut bad_cases: Vec<Vec<u8>> = vec![
        vec![],
        b"GGU".to_vec(),
        b"GGUX\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
            .to_vec(),
    ];
    for bad_ver in [0u32, 1, 4, u32::MAX] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&bad_ver.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        bad_cases.push(buf);
    }
    // Forged huge kv_count (DoS / OOM probe)
    for forged_kv in [1_000_000u64, u64::MAX / 2, u64::MAX] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&forged_kv.to_le_bytes());
        bad_cases.push(buf);
    }
    // Forged huge tensor_count (DoS / OOM probe)
    for forged_t in [1_000_000u64, u64::MAX / 2, u64::MAX] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&forged_t.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        bad_cases.push(buf);
    }
    // Invalid general.alignment = 0 and non-power-of-two (3, 48)
    for bad_align in [0u32, 3, 48] {
        let mut b = GgufBuilder::new();
        b.kv_u32("general.alignment", bad_align);
        bad_cases.push(b.build());
    }
    // Forged huge StrArray count on tiny buffer
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        let key = b"tokenizer.ggml.tokens";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&8u32.to_le_bytes()); // str
        buf.extend_from_slice(&(u64::MAX / 4).to_le_bytes());
        bad_cases.push(buf);
    }
    // Unknown KV type & unknown nested array element type
    for bad_ty in [99u32, u32::MAX] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.push(b'x');
        buf.extend_from_slice(&bad_ty.to_le_bytes());
        bad_cases.push(buf);
    }
    // Tensor with n_dims = 0, n_dims = 5, unknown GGML type, dim overflow, and past-EOF offset
    for (n_dims, dims, ty, rel_off) in [
        (0u32, vec![], 0u32, 0u64),
        (5u32, vec![1, 1, 1, 1, 1], 0u32, 0u64),
        (1u32, vec![8], 999u32, 0u64),
        (3u32, vec![1024, u64::MAX / 4, 8], 0u32, 0u64),
        (1u32, vec![64], 0u32, 1024u64),
    ] {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(b"t000");
        buf.extend_from_slice(&n_dims.to_le_bytes());
        for d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ty.to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
        buf.resize(buf.len() + 64, 0);
        bad_cases.push(buf);
    }
    // Truncations of a valid GGUF at every boundary prefix
    let mut small = GgufBuilder::new();
    small.kv_str("general.architecture", "test");
    small.add_tensor("w", &[4], GgmlType::F32, vec![0u8; 16]);
    let small_valid = small.build();
    for cut in 0..small_valid.len() {
        bad_cases.push(small_valid[..cut].to_vec());
    }

    for (idx, case) in bad_cases.iter().enumerate() {
        assert!(
            GgufFile::parse(case).is_err(),
            "malformed GGUF case {idx} (len={}) unexpectedly succeeded",
            case.len()
        );
    }
}

#[test]
fn routecrack_arbiter_topk_and_zero_alloc_parity() {
    assert_alloc_canary_active();

    // 1. Arbiter parity against exact f32 exp reference (including NaN/Inf/extreme inputs)
    let mut rng = Lcg(0xAA11_BB22);
    let mut max_diff = 0.0f32;
    let special_vals = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        100.0,
        -100.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    for &sv in &special_vals {
        let f = Rc2StepFeatures {
            mtp_p1: sv,
            mtp_margin: sv,
            suffix_match_len: sv,
            suffix_hit_count: sv,
            zone_is_hot: sv,
            sf_tt_wins: sv,
            sf_tt_history: sv,
            depth_d: sv,
            recent_accept_ema: sv,
            is_structural_tok: sv,
        };
        for w in [&RC2_DRAFTLESS_ARBITER, &RC2_HEAVY_MOE_DRAFTLESS_ARBITER] {
            let got = predict_accept_prob(&f, w);
            let want = ref_predict_accept_prob(&f, w);
            assert!(got.is_finite(), "arbiter output must always be finite");
            let d = (got - want).abs();
            assert!(
                d < 5e-5,
                "arbiter special-value diff {d} (got={got}, want={want})"
            );
        }
    }
    for i in 0..256 {
        let f = Rc2StepFeatures {
            mtp_p1: (rng.next_f32() + 1.0) * 0.5,
            mtp_margin: (rng.next_f32() + 1.0) * 0.5,
            suffix_match_len: ((i % 10) as f32) / 10.0,
            suffix_hit_count: ((i % 4) as f32) / 4.0,
            zone_is_hot: if (i & 1) == 0 { 1.0 } else { 0.0 },
            sf_tt_wins: ((i % 5) as f32) / 4.0,
            sf_tt_history: rng.next_f32(),
            depth_d: ((i % 5) as f32) / 4.0,
            recent_accept_ema: 0.72,
            is_structural_tok: if (i % 3) == 0 { 1.0 } else { 0.0 },
        };
        for w in [&RC2_DRAFTLESS_ARBITER, &RC2_HEAVY_MOE_DRAFTLESS_ARBITER] {
            let got = predict_accept_prob(&f, w);
            let want = ref_predict_accept_prob(&f, w);
            max_diff = max_diff.max((got - want).abs());
        }
    }
    assert!(
        max_diff < 5e-5,
        "arbiter polynomial sigmoid parity exceeded tolerance: max_diff={max_diff}"
    );

    // 2. Top-k selector exact parity across randomized, tied, NaN, -Inf, and boundary inputs
    for &n in &[0usize, 1, 4, 8, 16, 64, 128, 256, 512] {
        for &k in &[0usize, 1, 2, 4, 8, 16] {
            let scores: Vec<f32> = (0..n).map(|_| rng.next_f32() * 10.0).collect();
            let mut got_i = vec![usize::MAX; k.max(1)];
            let mut got_v = vec![0.0f32; k.max(1)];
            let mut ref_i = vec![usize::MAX; k.max(1)];
            let mut ref_v = vec![0.0f32; k.max(1)];
            let gp = select_top_k_indices(&scores, k, &mut got_i, &mut got_v);
            let rp = ref_select_top_k_naive(&scores, k, &mut ref_i, &mut ref_v);
            assert_eq!(gp, rp);
            assert_eq!(&got_i[..gp], &ref_i[..rp]);
            assert_eq!(&got_v[..gp], &ref_v[..rp]);
        }
    }
    // Equal-score tie-breaking (lower index must win)
    let ties = [1.5f32; 32];
    let mut ti = [0usize; 8];
    let mut tv = [0.0f32; 8];
    assert_eq!(select_top_k_indices(&ties, 8, &mut ti, &mut tv), 8);
    assert_eq!(ti, [0, 1, 2, 3, 4, 5, 6, 7]);
    // Mixed NaN + finite + boundary ties
    let mixed = [
        f32::NAN,
        2.0,
        f32::NEG_INFINITY,
        2.0,
        f32::NAN,
        3.0,
        2.0,
        1.0,
    ];
    let mut mi = [0usize; 4];
    let mut mv = [0.0f32; 4];
    assert_eq!(select_top_k_indices(&mixed, 4, &mut mi, &mut mv), 4);
    assert_eq!(mi, [5, 1, 3, 6]);
    assert_eq!(mv, [3.0, 2.0, 2.0, 2.0]);
    // All NaN -> 0 picked; all -Inf -> lowest indices
    let all_nan = [f32::NAN; 16];
    assert_eq!(select_top_k_indices(&all_nan, 4, &mut mi, &mut mv), 0);
    let all_ninf = [f32::NEG_INFINITY; 16];
    assert_eq!(select_top_k_indices(&all_ninf, 4, &mut mi, &mut mv), 4);
    assert_eq!(mi, [0, 1, 2, 3]);

    // 3. Steady-state 0-allocation proofs (RouteCrack engine with rejections + arbiter + top-k)
    let mut eng = RouteCrackEngine::new(false);
    let seed_toks: Vec<u32> = (0..512).map(|i| (i % 37) as u32 + 10).collect();
    eng.observe_tokens(&seed_toks);
    let mut draft = Vec::with_capacity(8);
    let (rc_allocs, ()) = count_thread_allocs(|| {
        for step in 0..200u32 {
            eng.propose_draft(&mut draft);
            let acc = if (step & 1) == 0 {
                draft.len()
            } else {
                draft.len().saturating_sub(1)
            };
            eng.record_step(&draft, acc, &[10 + (step % 37)]);
        }
    });
    assert_eq!(
        rc_allocs, 0,
        "RouteCrack steady-state loop must perform 0 heap allocations"
    );
    assert!(eng.stats.spec_rounds > 0 && eng.stats.total_drafted > 0);

    let sample_scores: Vec<f32> = (0..256).map(|_| rng.next_f32() * 5.0).collect();
    let mut top_i = [0usize; 8];
    let mut top_v = [0.0f32; 8];
    let (tk_allocs, _) = count_thread_allocs(|| {
        let mut s = 0usize;
        for _ in 0..1_000 {
            s += select_top_k_indices(&sample_scores, 8, &mut top_i, &mut top_v);
        }
        s
    });
    assert_eq!(
        tk_allocs, 0,
        "select_top_k_indices must perform 0 heap allocations"
    );

    eng.clear();
    assert_eq!(eng.stats.spec_rounds, 0);
    assert_eq!(eng.stats.total_drafted, 0);
    eng.propose_draft(&mut draft);
    assert!(draft.is_empty());
}

#[test]
fn dflash2_selector_parity_bounds_and_zero_alloc() {
    assert_alloc_canary_active();

    let caps = SimdCaps::detect();
    let mut rng = Lcg(0xDFAA_1234);

    // 1. Direct dot_row_f32 parity across Q8_0, F16, Bf16, F32 (aligned + unaligned), and Q4_0
    let len = 256usize;
    let x: Vec<f32> = (0..len).map(|_| rng.next_f32()).collect();
    let mut deq = vec![0.0f32; len];
    let mut check_ty = |ty: GgmlType, raw: &[u8]| {
        dequantize_row(ty, raw, &mut deq);
        let ref_dot: f32 = deq.iter().zip(&x).map(|(&a, &b)| a * b).sum();
        let got_dot = dot_row_f32(ty, raw, &x, caps);
        let diff = (got_dot - ref_dot).abs();
        assert!(
            diff <= 2e-4,
            "dot_row_f32 parity failed for {ty:?}: got={got_dot}, ref={ref_dot}, diff={diff}"
        );
        // Unaligned offset (+1 byte) must also match with zero UB
        let mut unaligned = Vec::with_capacity(raw.len() + 1);
        unaligned.push(0xAA);
        unaligned.extend_from_slice(raw);
        let got_u = dot_row_f32(ty, &unaligned[1..], &x, caps);
        assert!(
            (got_u - ref_dot).abs() <= 2e-4,
            "unaligned dot_row_f32 parity failed for {ty:?}: got={got_u}, ref={ref_dot}"
        );
    };

    check_ty(GgmlType::Q8_0, &fill_q8_0_rows(1, len, 0x1001));
    let f16_raw: Vec<u8> = (0..len)
        .flat_map(|_| f32_to_f16(rng.next_f32() * 0.5).to_le_bytes())
        .collect();
    check_ty(GgmlType::F16, &f16_raw);
    let bf16_raw: Vec<u8> = (0..len)
        .flat_map(|_| ((rng.next_f32().to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    check_ty(GgmlType::Bf16, &bf16_raw);
    let f32_raw: Vec<u8> = (0..len)
        .flat_map(|_| rng.next_f32().to_le_bytes())
        .collect();
    check_ty(GgmlType::F32, &f32_raw);
    // Exercise stack-fallback dequantize path (Q4_0) as well
    let mut q4_0_raw = vec![0u8; GgmlType::Q4_0.row_bytes(len)];
    for b in 0..(len / 32) {
        let off = b * 18;
        q4_0_raw[off..off + 2].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
        for j in 0..16 {
            q4_0_raw[off + 2 + j] = (rng.next_u32() & 0xFF) as u8;
        }
    }
    check_ty(GgmlType::Q4_0, &q4_0_raw);
    // Short slice fail-closed returns 0.0 without panicking
    assert_eq!(dot_row_f32(GgmlType::Q8_0, &[0u8; 4], &x, caps), 0.0);

    // 2. DFlash2 select_greedy_draft exact parity across Q8_0, F16, and F32 with p_min = 0 and p_min > 0
    let vocab = 1024usize;
    let rank = 256usize;
    let top_k = 16usize;
    let n_draft = 7usize;
    let cand_ids: Vec<u32> = (0..(n_draft * top_k))
        .map(|_| rng.next_u32() % (vocab as u32))
        .collect();
    let cand_unary: Vec<f32> = (0..(n_draft * top_k))
        .map(|_| rng.next_f32() * 2.0)
        .collect();
    let gates: Vec<f32> = (0..(n_draft * rank)).map(|_| rng.next_f32()).collect();

    for sel_ty in [GgmlType::Q8_0, GgmlType::F16, GgmlType::F32] {
        let bytes = build_synthetic_dflash2_gguf(vocab, rank, top_k, sel_ty);
        let gguf = GgufFile::parse(&bytes).unwrap();
        let df = DFlash2Model::from_gguf(&gguf).unwrap();
        let mut got = Vec::with_capacity(n_draft);
        let mut want = Vec::with_capacity(n_draft);
        for p_min in [0.0f32, 0.25f32] {
            df.select_greedy_draft(42, n_draft, &cand_ids, &cand_unary, &gates, p_min, &mut got);
            let q = DFlash2Query {
                anchor_token: 42,
                n_draft,
                cand_ids: &cand_ids,
                cand_unary: &cand_unary,
                gates: &gates,
                p_min,
            };
            ref_dflash2_select_greedy_draft(&df, &q, &mut want);
            assert_eq!(
                got, want,
                "DFlash2 greedy draft mismatch for {sel_ty:?}, p_min={p_min}"
            );
        }

        // Steady-state 0-allocation proof on select_greedy_draft
        let (allocs, ()) = count_thread_allocs(|| {
            for _ in 0..100 {
                df.select_greedy_draft(42, n_draft, &cand_ids, &cand_unary, &gates, 0.25, &mut got);
            }
        });
        assert_eq!(
            allocs, 0,
            "DFlash2 select_greedy_draft must perform 0 heap allocations ({sel_ty:?})"
        );

        // Bounds guards: short slices, n_draft=0, out-of-vocab anchor, out-of-vocab candidates
        df.select_greedy_draft(42, 0, &cand_ids, &cand_unary, &gates, 0.0, &mut got);
        assert!(got.is_empty());
        df.select_greedy_draft(
            42,
            n_draft,
            &cand_ids[..4],
            &cand_unary,
            &gates,
            0.0,
            &mut got,
        );
        assert!(got.is_empty());
        df.select_greedy_draft(
            u32::MAX,
            n_draft,
            &cand_ids,
            &cand_unary,
            &gates,
            0.0,
            &mut got,
        );
        assert!(got.is_empty());
        let bad_cands = vec![u32::MAX; n_draft * top_k];
        df.select_greedy_draft(42, n_draft, &bad_cands, &cand_unary, &gates, 0.0, &mut got);
        assert_eq!(got.len(), 1);
    }

    // 3. Misaligned F32 norm buffer must return Err cleanly (no alignment UB!)
    let valid_bytes = build_synthetic_dflash2_gguf(64, 64, 8, GgmlType::Q8_0);
    let mut shifted = Vec::with_capacity(valid_bytes.len() + 1);
    shifted.push(0x00);
    shifted.extend_from_slice(&valid_bytes);
    let shifted_gguf = GgufFile::parse(&shifted[1..]).expect("GGUF parses at +1 byte offset");
    assert!(
        DFlash2Model::from_gguf(&shifted_gguf).is_err(),
        "misaligned F32 tensor in DFlash2Model::from_gguf must fail closed"
    );
}

#[test]
#[ignore = "paired release benchmark harness"]
fn bench_gguf_routecrack_dflash2_hotpath() {
    // 1. GGUF 2,000 tensors + 32,768 vocab parse & paired lookup (BTreeMap<String> vs GgufMap<&str>)
    let (gguf_bytes, names) = build_large_gguf(2_000, 32_768);
    let (parse_allocs, gguf_once) = count_thread_allocs(|| GgufFile::parse(&gguf_bytes).unwrap());
    let btree_ref: BTreeMap<String, usize> = gguf_once
        .tensors
        .iter()
        .map(|(k, v)| (k.to_string(), v.data_offset))
        .collect();
    let mut sum_bytes = 0usize;
    for name in &names {
        sum_bytes += gguf_once.tensor_bytes(name).unwrap().1.len();
    }
    let t0 = Instant::now();
    for _ in 0..8 {
        let g = GgufFile::parse(&gguf_bytes).unwrap();
        std::hint::black_box(g.data_base);
    }
    let parse_us = t0.elapsed().as_secs_f64() * 1e6 / 8.0;

    let mut btree_us_sum = 0.0f64;
    let mut map_us_sum = 0.0f64;
    let mut chk_opt = 0usize;
    let mut chk_ref = 0usize;
    for _ in 0..3 {
        let ta = Instant::now();
        for _ in 0..40 {
            for name in &names {
                chk_ref += *btree_ref.get(name.as_str()).unwrap();
            }
        }
        btree_us_sum += ta.elapsed().as_secs_f64() * 1e6 / 40.0;

        let tb = Instant::now();
        for _ in 0..40 {
            for name in &names {
                chk_opt += gguf_once.tensor_bytes(name).unwrap().0.data_offset;
            }
        }
        map_us_sum += tb.elapsed().as_secs_f64() * 1e6 / 40.0;
    }
    assert_eq!(chk_opt, chk_ref);
    let btree_lookup_us = btree_us_sum / 3.0;
    let map_lookup_us = map_us_sum / 3.0;
    println!(
        "BENCH gguf_2000t_32kv parse_us={parse_us:.1} parse_allocs={parse_allocs} lookup_btree_us={btree_lookup_us:.1} lookup_map_us={map_lookup_us:.1} speedup={:.2}x chk={}",
        btree_lookup_us / map_lookup_us,
        sum_bytes + chk_opt
    );

    // 2. RouteCrack top-8 of 256 paired ABAB (naive O(K*E) vs single-pass select_top_k_indices)
    let mut rng = Lcg(0xAC20_5511);
    let score_vecs: Vec<[f32; 256]> = (0..128)
        .map(|_| core::array::from_fn(|_| rng.next_f32() * 10.0))
        .collect();
    let mut naive_topk_us = 0.0f64;
    let mut opt_topk_us = 0.0f64;
    let mut tk_ref_chk = 0usize;
    let mut tk_opt_chk = 0usize;
    let mut ti = [0usize; 8];
    let mut tv = [0.0f32; 8];
    for _ in 0..3 {
        let ta = Instant::now();
        for _ in 0..200 {
            for s in &score_vecs {
                let mut chosen = [false; 256];
                for slot in &mut ti {
                    let mut best_e = 0usize;
                    let mut best_s = f32::NEG_INFINITY;
                    for e in 0..256 {
                        if !chosen[e] && s[e] > best_s {
                            best_s = s[e];
                            best_e = e;
                        }
                    }
                    chosen[best_e] = true;
                    *slot = best_e;
                }
                tk_ref_chk += ti[0] + ti[7];
            }
        }
        naive_topk_us += ta.elapsed().as_secs_f64() * 1e6 / 200.0;

        let tb = Instant::now();
        for _ in 0..200 {
            for s in &score_vecs {
                select_top_k_indices(s, 8, &mut ti, &mut tv);
                tk_opt_chk += ti[0] + ti[7];
            }
        }
        opt_topk_us += tb.elapsed().as_secs_f64() * 1e6 / 200.0;
    }
    assert_eq!(tk_opt_chk, tk_ref_chk);
    println!(
        "BENCH topk_8of256_x128 naive_us={naive_topk_us:.2} opt_us={opt_topk_us:.2} speedup={:.2}x chk={tk_opt_chk}",
        naive_topk_us / opt_topk_us
    );

    // 3. RouteCrack arbiter + steady-state propose/record_step
    let feats: Vec<Rc2StepFeatures> = (0..1024)
        .map(|i| Rc2StepFeatures {
            mtp_p1: 0.3 + (rng.next_f32() + 1.0) * 0.3,
            mtp_margin: (rng.next_f32() + 1.0) * 0.4,
            suffix_match_len: ((i % 10) as f32) / 10.0,
            suffix_hit_count: ((i % 4) as f32) / 4.0,
            zone_is_hot: if (i & 1) == 0 { 1.0 } else { 0.0 },
            sf_tt_wins: ((i % 5) as f32) / 4.0,
            sf_tt_history: rng.next_f32(),
            depth_d: ((i % 5) as f32) / 4.0,
            recent_accept_ema: 0.72,
            is_structural_tok: if (i % 3) == 0 { 1.0 } else { 0.0 },
        })
        .collect();
    let t2 = Instant::now();
    let mut p_sum = 0.0f64;
    for _ in 0..100 {
        for f in &feats {
            p_sum += predict_accept_prob(f, &RC2_DRAFTLESS_ARBITER) as f64;
            p_sum += predict_accept_prob(f, &RC2_HEAVY_MOE_DRAFTLESS_ARBITER) as f64;
        }
    }
    let arb_us = t2.elapsed().as_secs_f64() * 1e6 / 100.0;

    let mut eng = RouteCrackEngine::new(false);
    let seed_toks: Vec<u32> = (0..512).map(|i| (i % 37) as u32 + 10).collect();
    eng.observe_tokens(&seed_toks);
    let mut draft = Vec::with_capacity(8);
    let (rc_step_allocs, ()) = count_thread_allocs(|| {
        for step in 0..200u32 {
            eng.propose_draft(&mut draft);
            let acc = if (step & 1) == 0 {
                draft.len()
            } else {
                draft.len().saturating_sub(1)
            };
            let committed = [10 + (step % 37)];
            eng.record_step(&draft, acc, &committed);
        }
    });
    let t3 = Instant::now();
    for step in 0..2000u32 {
        eng.propose_draft(&mut draft);
        let acc = draft.len().saturating_sub(usize::from((step & 1) == 1));
        let committed = [10 + (step % 37)];
        eng.record_step(&draft, acc, &committed);
    }
    let rc_2000_us = t3.elapsed().as_secs_f64() * 1e6;
    println!(
        "BENCH routecrack arb_2048_us={arb_us:.2} p_sum={p_sum:.6} step_200_allocs={rc_step_allocs} steps_2000_us={rc_2000_us:.1}"
    );

    // 4. DFlash2 select_greedy_draft paired ABAB (ref dequantize+next_buf vs fused dot_row_f32)
    let df_bytes = build_synthetic_dflash2_gguf(4096, 256, 16, GgmlType::Q8_0);
    let df_gguf = GgufFile::parse(&df_bytes).unwrap();
    let df = DFlash2Model::from_gguf(&df_gguf).unwrap();
    let n_draft = 7usize;
    let top_k = 16usize;
    let rank = 256usize;
    let cand_ids: Vec<u32> = (0..(n_draft * top_k))
        .map(|_| rng.next_u32() % 4096)
        .collect();
    let cand_unary: Vec<f32> = (0..(n_draft * top_k))
        .map(|_| rng.next_f32() * 2.0)
        .collect();
    let gates: Vec<f32> = (0..(n_draft * rank)).map(|_| rng.next_f32()).collect();
    let mut out_ref = Vec::with_capacity(n_draft);
    let mut out_opt = Vec::with_capacity(n_draft);

    let (df_allocs, ()) = count_thread_allocs(|| {
        df.select_greedy_draft(
            123,
            n_draft,
            &cand_ids,
            &cand_unary,
            &gates,
            0.0,
            &mut out_opt,
        );
    });
    let q_bench = DFlash2Query {
        anchor_token: 123,
        n_draft,
        cand_ids: &cand_ids,
        cand_unary: &cand_unary,
        gates: &gates,
        p_min: 0.0,
    };
    ref_dflash2_select_greedy_draft(&df, &q_bench, &mut out_ref);
    assert_eq!(out_opt, out_ref);

    let iters = 400usize;
    let mut ref_us_sum = 0.0f64;
    let mut opt_us_sum = 0.0f64;
    let mut ref_chk = 0u64;
    let mut opt_chk = 0u64;
    for _ in 0..3 {
        let ta = Instant::now();
        for _ in 0..iters {
            ref_dflash2_select_greedy_draft(&df, &q_bench, &mut out_ref);
            ref_chk += out_ref.iter().map(|&x| x as u64).sum::<u64>();
        }
        ref_us_sum += ta.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let tb = Instant::now();
        for _ in 0..iters {
            df.select_greedy_draft(
                123,
                n_draft,
                &cand_ids,
                &cand_unary,
                &gates,
                0.0,
                &mut out_opt,
            );
            opt_chk += out_opt.iter().map(|&x| x as u64).sum::<u64>();
        }
        opt_us_sum += tb.elapsed().as_secs_f64() * 1e6 / (iters as f64);
    }
    assert_eq!(opt_chk, ref_chk);
    let ref_us = ref_us_sum / 3.0;
    let opt_us = opt_us_sum / 3.0;
    println!(
        "BENCH dflash2_q8_r256_k16_d7 ref_us={ref_us:.2} opt_us={opt_us:.2} speedup={:.2}x allocs={df_allocs} picked={out_opt:?} chk={opt_chk}",
        ref_us / opt_us
    );
}
