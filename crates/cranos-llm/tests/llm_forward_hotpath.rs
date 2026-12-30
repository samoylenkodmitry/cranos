use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_llm::math::{f32_exp, f32_to_f16};
use cranos_llm::{
    CANCELLED_ERR, GgmlType, LogitsMode, LoopCdMode, Model, ParallelRunner, Qwen4GroupedMoeScratch,
    Qwen4MoeScratch, Sampler, SerialRunner,
};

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

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_ALLOCS.with(|flag| {
            if flag.get() {
                THREAD_ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    (
        out,
        THREAD_ALLOC_COUNT.with(|c| c.get()),
        THREAD_ALLOC_BYTES.with(|b| b.get()),
    )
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

    fn kv_str(&mut self, key: &str, val: &str) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut self.meta, val);
        self.meta_count += 1;
    }

    fn kv_u32(&mut self, key: &str, val: u32) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&4u32.to_le_bytes());
        self.meta.extend_from_slice(&val.to_le_bytes());
        self.meta_count += 1;
    }

    fn kv_f32(&mut self, key: &str, val: f32) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&6u32.to_le_bytes());
        self.meta.extend_from_slice(&val.to_le_bytes());
        self.meta_count += 1;
    }

    fn kv_u32_array(&mut self, key: &str, vals: &[u32]) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&4u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.meta.extend_from_slice(&v.to_le_bytes());
        }
        self.meta_count += 1;
    }

    fn kv_u64_array(&mut self, key: &str, vals: &[u64]) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&10u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.meta.extend_from_slice(&v.to_le_bytes());
        }
        self.meta_count += 1;
    }

    fn kv_bool_array(&mut self, key: &str, vals: &[bool]) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&7u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.meta.push(u8::from(v));
        }
        self.meta_count += 1;
    }

    fn kv_str_array(&mut self, key: &str, vals: &[String]) {
        Self::push_str(&mut self.meta, key);
        self.meta.extend_from_slice(&9u32.to_le_bytes());
        self.meta.extend_from_slice(&8u32.to_le_bytes());
        self.meta
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::push_str(&mut self.meta, s);
        }
        self.meta_count += 1;
    }

    fn add_tensor(&mut self, name: &str, dims: &[usize], ty: GgmlType, bytes: &[u8]) {
        while !self.data.len().is_multiple_of(32) {
            self.data.push(0);
        }
        Self::push_str(&mut self.info, name);
        self.info
            .extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            self.info.extend_from_slice(&(d as u64).to_le_bytes());
        }
        self.info.extend_from_slice(&(ty as u32).to_le_bytes());
        self.info
            .extend_from_slice(&(self.data.len() as u64).to_le_bytes());
        self.data.extend_from_slice(bytes);
        self.tensor_count += 1;
    }

    fn build(&self) -> Vec<u8> {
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
        let v = 0.8 + rng.next_f32() * 0.2;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn fill_quant_bytes(ty: GgmlType, cols: usize, rows: usize, seed: u64) -> Vec<u8> {
    if ty == GgmlType::F32 {
        return fill_f32_bytes(rows * cols, seed, 0.05);
    }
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
                        buf[off + 2 + i] = (((rng.next_u32() % 251) as i32) - 125) as i8 as u8;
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
        _ => unreachable!(),
    }
    buf
}

fn build_vocab(n: usize) -> Vec<String> {
    let mut tokens: Vec<String> = (0..n).map(|i| format!("t{i}")).collect();
    if n > 2 {
        tokens[0] = "<|im_start|>".to_string();
        tokens[1] = "<|im_end|>".to_string();
    }
    tokens
}

fn build_dense_gguf(arch: &str, ty: GgmlType, max_seq: usize) -> Vec<u8> {
    let n_layers = 2usize;
    let embed = 256usize;
    let ffn = 256usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let vocab = 128usize;

    let mut b = GgufBuilder::new();
    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "hotpath-dense");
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
    b.kv_str_array("tokenizer.ggml.tokens", &build_vocab(vocab));
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    b.add_tensor(
        "token_embd.weight",
        &[embed, vocab],
        ty,
        &fill_quant_bytes(ty, embed, vocab, 0x101),
    );
    b.add_tensor(
        "output_norm.weight",
        &[embed],
        GgmlType::F32,
        &fill_norm_bytes(embed, 0x102),
    );
    b.add_tensor(
        "output.weight",
        &[embed, vocab],
        ty,
        &fill_quant_bytes(ty, embed, vocab, 0x103),
    );

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    for l in 0..n_layers {
        let s = 0x2000 + (l as u64) * 32;
        b.add_tensor(
            &format!("blk.{l}.attn_norm.weight"),
            &[embed],
            GgmlType::F32,
            &fill_norm_bytes(embed, s + 1),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_q.weight"),
            &[embed, q_dim],
            ty,
            &fill_quant_bytes(ty, embed, q_dim, s + 2),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_k.weight"),
            &[embed, kv_dim],
            ty,
            &fill_quant_bytes(ty, embed, kv_dim, s + 3),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_v.weight"),
            &[embed, kv_dim],
            ty,
            &fill_quant_bytes(ty, embed, kv_dim, s + 4),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_output.weight"),
            &[q_dim, embed],
            ty,
            &fill_quant_bytes(ty, q_dim, embed, s + 5),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_q_norm.weight"),
            &[head_dim],
            GgmlType::F32,
            &fill_norm_bytes(head_dim, s + 6),
        );
        b.add_tensor(
            &format!("blk.{l}.attn_k_norm.weight"),
            &[head_dim],
            GgmlType::F32,
            &fill_norm_bytes(head_dim, s + 7),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_norm.weight"),
            &[embed],
            GgmlType::F32,
            &fill_norm_bytes(embed, s + 8),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_gate.weight"),
            &[embed, ffn],
            ty,
            &fill_quant_bytes(ty, embed, ffn, s + 9),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_up.weight"),
            &[embed, ffn],
            ty,
            &fill_quant_bytes(ty, embed, ffn, s + 10),
        );
        b.add_tensor(
            &format!("blk.{l}.ffn_down.weight"),
            &[ffn, embed],
            ty,
            &fill_quant_bytes(ty, ffn, embed, s + 11),
        );
    }
    b.build()
}

fn build_inkling2_gguf(looped: bool, max_seq: usize) -> Vec<u8> {
    let n_phys = if looped { 4 } else { 2 };
    let core_start = 1usize;
    let core_end = 3usize;
    let n_passes = if looped { 3 } else { 1 };
    let gate_rank = 16usize;
    let embed = 64usize;
    let head_dim = 16usize;
    let n_head = 4usize;
    let n_kv_head = 2usize;
    let q_dim = n_head * head_dim;
    let kv_dim = n_kv_head * head_dim;
    let n_expert = 8usize;
    let n_expert_used = 2usize;
    let n_ff_exp = 64usize;
    let n_rel = 4usize;
    let n_rel_ext = 8usize;
    let n_swa = 32usize;
    let n_conv = 4usize;
    let vocab = 64usize;
    let is_swa: Vec<bool> = if looped {
        vec![true, true, false, true]
    } else {
        vec![true, false]
    };

    let arch = if looped { "inkling2_loop" } else { "inkling2" };
    let mut b = GgufBuilder::new();
    b.kv_str("general.architecture", arch);
    b.kv_str("general.name", "hotpath-inkling2");
    b.kv_u32(&format!("{arch}.block_count"), n_phys as u32);
    b.kv_u32(&format!("{arch}.embedding_length"), embed as u32);
    b.kv_u32(&format!("{arch}.expert_count"), n_expert as u32);
    b.kv_u32(&format!("{arch}.attention.key_length"), head_dim as u32);
    b.kv_u32_array(
        &format!("{arch}.attention.head_count"),
        &vec![n_head as u32; n_phys],
    );
    b.kv_u32_array(
        &format!("{arch}.attention.head_count_kv"),
        &vec![n_kv_head as u32; n_phys],
    );
    b.kv_u32_array(
        &format!("{arch}.expert_feed_forward_length"),
        &vec![n_ff_exp as u32; n_phys],
    );
    b.kv_u32_array(
        &format!("{arch}.expert_used_count"),
        &vec![n_expert_used as u32; n_phys],
    );
    b.kv_bool_array(&format!("{arch}.attention.sliding_window_pattern"), &is_swa);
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
    b.kv_u32(&format!("{arch}.attention.log_scale_floor"), 16);
    b.kv_f32(&format!("{arch}.attention.log_scale_alpha"), 0.1);
    b.kv_u32(&format!("{arch}.attention.sliding_window"), n_swa as u32);
    b.kv_f32(&format!("{arch}.activation.situ_beta"), 2.0);
    b.kv_f32(&format!("{arch}.activation.situ_linear_beta"), 4.0);
    b.kv_f32(&format!("{arch}.expert_weights_scale"), 1.0);
    b.kv_f32(&format!("{arch}.final_logit_softcapping"), 30.0);
    b.kv_u32(&format!("{arch}.vocab_size"), vocab as u32);
    b.kv_u32(&format!("{arch}.vocab_size_unpadded"), vocab as u32);
    b.kv_u32(&format!("{arch}.context_length"), max_seq as u32);
    if looped {
        b.kv_u32(&format!("{arch}.loop.start"), core_start as u32);
        b.kv_u32(&format!("{arch}.loop.end"), core_end as u32);
        b.kv_u32(&format!("{arch}.loop.count"), n_passes as u32);
        b.kv_u32(&format!("{arch}.loop.gate_rank"), gate_rank as u32);
    }
    b.kv_str_array("tokenizer.ggml.tokens", &build_vocab(vocab));
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    let ty = GgmlType::Q8_0;
    b.add_tensor(
        "token_embd.weight",
        &[embed, vocab],
        ty,
        &fill_quant_bytes(ty, embed, vocab, 0x3001),
    );
    b.add_tensor(
        "token_embd_norm.weight",
        &[embed],
        GgmlType::F32,
        &fill_norm_bytes(embed, 0x3002),
    );
    b.add_tensor(
        "output_res_query.weight",
        &[embed],
        GgmlType::F32,
        &fill_f32_bytes(embed, 0x3003, 0.1),
    );
    b.add_tensor(
        "output_norm.weight",
        &[embed],
        GgmlType::F32,
        &fill_norm_bytes(embed, 0x3004),
    );
    b.add_tensor(
        "output.weight",
        &[embed, vocab],
        ty,
        &fill_quant_bytes(ty, embed, vocab, 0x3005),
    );

    for (i, &swa) in is_swa.iter().enumerate() {
        let s = 0x4000 + (i as u64) * 64;
        let extent = if swa { n_swa } else { n_rel_ext };
        b.add_tensor(
            &format!("blk.{i}.attn_q.weight"),
            &[embed, q_dim],
            ty,
            &fill_quant_bytes(ty, embed, q_dim, s + 1),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_k.weight"),
            &[embed, kv_dim],
            ty,
            &fill_quant_bytes(ty, embed, kv_dim, s + 2),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_v.weight"),
            &[embed, kv_dim],
            ty,
            &fill_quant_bytes(ty, embed, kv_dim, s + 3),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_output.weight"),
            &[q_dim, embed],
            ty,
            &fill_quant_bytes(ty, q_dim, embed, s + 4),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_gate.weight"),
            &[embed, q_dim],
            ty,
            &fill_quant_bytes(ty, embed, q_dim, s + 5),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_rel.weight"),
            &[embed, n_head * n_rel],
            ty,
            &fill_quant_bytes(ty, embed, n_head * n_rel, s + 6),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_sink_proj.weight"),
            &[embed, n_head],
            GgmlType::F32,
            &fill_f32_bytes(embed * n_head, s + 7, 0.05),
        );
        if swa {
            b.add_tensor(
                &format!("blk.{i}.attn_norm.weight"),
                &[embed],
                GgmlType::F32,
                &fill_norm_bytes(embed, s + 8),
            );
        } else {
            b.add_tensor(
                &format!("blk.{i}.attn_q_inp_norm.weight"),
                &[embed],
                GgmlType::F32,
                &fill_norm_bytes(embed, s + 8),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_k_inp_norm.weight"),
                &[embed],
                GgmlType::F32,
                &fill_norm_bytes(embed, s + 9),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_v_inp_norm.weight"),
                &[embed],
                GgmlType::F32,
                &fill_norm_bytes(embed, s + 10),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_k_conv_proj.weight"),
                &[embed, n_kv_head * n_conv],
                GgmlType::F32,
                &fill_f32_bytes(embed * n_kv_head * n_conv, s + 11, 0.05),
            );
            b.add_tensor(
                &format!("blk.{i}.attn_v_conv_proj.weight"),
                &[embed, n_kv_head * n_conv],
                GgmlType::F32,
                &fill_f32_bytes(embed * n_kv_head * n_conv, s + 12, 0.05),
            );
        }
        b.add_tensor(
            &format!("blk.{i}.attn_q_clip.weight"),
            &[q_dim],
            GgmlType::F32,
            &fill_norm_bytes(q_dim, s + 13),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_rel_clip.weight"),
            &[n_head * n_rel],
            GgmlType::F32,
            &fill_norm_bytes(n_head * n_rel, s + 14),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_rel_bias.weight"),
            &[n_rel, extent],
            GgmlType::F32,
            &fill_f32_bytes(n_rel * extent, s + 15, 0.05),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_k_conv.weight"),
            &[n_conv, kv_dim],
            GgmlType::F32,
            &fill_f32_bytes(n_conv * kv_dim, s + 16, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_v_conv.weight"),
            &[n_conv, kv_dim],
            GgmlType::F32,
            &fill_f32_bytes(n_conv * kv_dim, s + 17, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.attn_post_conv.weight"),
            &[n_conv, embed],
            GgmlType::F32,
            &fill_f32_bytes(n_conv * embed, s + 18, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_post_conv.weight"),
            &[n_conv, embed],
            GgmlType::F32,
            &fill_f32_bytes(n_conv * embed, s + 19, 0.1),
        );
        if i > 0 {
            let nq = if swa { 1 } else { 3 };
            b.add_tensor(
                &format!("blk.{i}.attn_res_query.weight"),
                &[embed, nq],
                GgmlType::F32,
                &fill_f32_bytes(embed * nq, s + 20, 0.1),
            );
        }
        b.add_tensor(
            &format!("blk.{i}.ffn_res_query.weight"),
            &[embed],
            GgmlType::F32,
            &fill_f32_bytes(embed, s + 21, 0.1),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_norm.weight"),
            &[embed],
            GgmlType::F32,
            &fill_norm_bytes(embed, s + 22),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_gate_inp.weight"),
            &[embed, n_expert],
            GgmlType::F32,
            &fill_f32_bytes(embed * n_expert, s + 23, 0.05),
        );
        b.add_tensor(
            &format!("blk.{i}.exp_probs_b.bias"),
            &[n_expert],
            GgmlType::F32,
            &fill_f32_bytes(n_expert, s + 24, 0.02),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_gate_up_exps.weight"),
            &[embed, 2 * n_ff_exp, n_expert],
            ty,
            &fill_quant_bytes(ty, embed, 2 * n_ff_exp * n_expert, s + 25),
        );
        b.add_tensor(
            &format!("blk.{i}.ffn_down_exps.weight"),
            &[n_ff_exp, embed, n_expert],
            ty,
            &fill_quant_bytes(ty, n_ff_exp, embed * n_expert, s + 26),
        );
    }

    if looped {
        let ctrls = ["q", "k", "v", "ffn"];
        for il in core_start..core_end {
            let s = 0x7000 + (il as u64) * 64;
            b.add_tensor(
                &format!("blk.{il}.loop_msg_query.weight"),
                &[embed, 4],
                GgmlType::F32,
                &fill_f32_bytes(embed * 4, s + 1, 0.1),
            );
            for (c, &cname) in ctrls.iter().enumerate() {
                let cs = s + 10 + (c as u64) * 8;
                b.add_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_down.weight"),
                    &[2 * embed, gate_rank],
                    GgmlType::F32,
                    &fill_f32_bytes(2 * embed * gate_rank, cs + 1, 0.03),
                );
                b.add_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_gain.weight"),
                    &[gate_rank, embed],
                    GgmlType::F32,
                    &fill_f32_bytes(gate_rank * embed, cs + 2, 0.03),
                );
                b.add_tensor(
                    &format!("blk.{il}.loop_{cname}_ctrl_forget.weight"),
                    &[gate_rank, embed],
                    GgmlType::F32,
                    &fill_f32_bytes(gate_rank * embed, cs + 3, 0.03),
                );
            }
        }
    }

    b.build()
}

fn build_qwen4_gguf(with_ple: bool, max_seq: usize) -> Vec<u8> {
    let vocab_len = 32usize;
    let embed = 32usize;
    let ff_exp = 32usize;
    let ff_shexp = 32usize;
    let hc_count = 2usize;
    let hc_low_rank = 8usize;
    let hc_dim = hc_count * embed;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 16usize;
    let n_experts = 8usize;
    let n_experts_used = 2usize;
    let n_layers = 2usize; // layer 0 = DeltaNet (+ optional PLE), layer 1 = QSA
    let ssm_d_conv = 4usize;
    let ssm_d_state = 8usize;
    let ssm_n_k_heads = 2usize;
    let ssm_n_v_heads = 4usize;
    let ssm_d_inner = ssm_n_v_heads * ssm_d_state;
    let ssm_conv_dim = 2 * ssm_n_k_heads * ssm_d_state + ssm_d_inner;

    let mut b = GgufBuilder::new();
    b.kv_str("general.architecture", "qwen4exp");
    b.kv_str("general.name", "hotpath-qwen4");
    b.kv_str_array("tokenizer.ggml.tokens", &build_vocab(vocab_len));
    b.kv_u32("tokenizer.ggml.eos_token_id", 1);

    b.kv_u32("qwen4exp.block_count", n_layers as u32);
    b.kv_u32("qwen4exp.embedding_length", embed as u32);
    b.kv_u32("qwen4exp.hyper_connection.count", hc_count as u32);
    b.kv_u32("qwen4exp.hyper_connection.low_rank", hc_low_rank as u32);
    b.kv_u32("qwen4exp.attention.head_count", n_heads as u32);
    b.kv_u32("qwen4exp.attention.head_count_kv", n_kv_heads as u32);
    b.kv_u32("qwen4exp.attention.key_length", head_dim as u32);
    b.kv_u32("qwen4exp.rope.dimension_count", 8);
    b.kv_u32("qwen4exp.context_length", max_seq as u32);
    b.kv_u32("qwen4exp.ssm.conv_kernel", ssm_d_conv as u32);
    b.kv_u32("qwen4exp.ssm.state_size", ssm_d_state as u32);
    b.kv_u32("qwen4exp.ssm.group_count", ssm_n_k_heads as u32);
    b.kv_u32("qwen4exp.ssm.time_step_rank", ssm_n_v_heads as u32);
    b.kv_u32("qwen4exp.ssm.inner_size", ssm_d_inner as u32);
    b.kv_u32("qwen4exp.expert_count", n_experts as u32);
    b.kv_u32("qwen4exp.expert_used_count", n_experts_used as u32);
    b.kv_u32("qwen4exp.expert_feed_forward_length", ff_exp as u32);
    b.kv_u32(
        "qwen4exp.expert_shared_feed_forward_length",
        ff_shexp as u32,
    );
    b.kv_bool_array("qwen4exp.attention.recurrent_layers", &[true, false]);

    let ty = GgmlType::Q8_0;
    b.add_tensor(
        "token_embd.weight",
        &[embed, vocab_len],
        ty,
        &fill_quant_bytes(ty, embed, vocab_len, 0x8001),
    );
    b.add_tensor(
        "output.weight",
        &[embed, vocab_len],
        ty,
        &fill_quant_bytes(ty, embed, vocab_len, 0x8002),
    );
    b.add_tensor(
        "output_hc_norm.weight",
        &[hc_dim],
        GgmlType::F32,
        &fill_norm_bytes(hc_dim, 0x8003),
    );
    b.add_tensor(
        "output_hc_down.weight",
        &[hc_dim, hc_low_rank],
        GgmlType::F32,
        &fill_f32_bytes(hc_dim * hc_low_rank, 0x8004, 0.05),
    );
    b.add_tensor(
        "output_hc_up.weight",
        &[hc_low_rank, hc_dim],
        GgmlType::F32,
        &fill_f32_bytes(hc_low_rank * hc_dim, 0x8005, 0.05),
    );

    if with_ple {
        let ple_ng = 3usize;
        let ple_hpg = 2usize;
        let ple_nh = (ple_ng - 1) * ple_hpg;
        let ple_hd = embed / ple_nh;
        let ple_vocab = 64usize;
        b.kv_u32_array("qwen4exp.ple.layers", &[0]);
        b.kv_u32("qwen4exp.ple.ngram_size", ple_ng as u32);
        b.kv_u32("qwen4exp.ple.heads_per_ngram", ple_hpg as u32);
        b.kv_u32("qwen4exp.embedding_length_per_layer_input", ple_hd as u32);
        b.kv_u32("qwen4exp.ple.conv_kernel", 4);
        b.kv_u32("qwen4exp.ple.eos_token_id", 1);
        b.kv_u64_array("qwen4exp.ple.layer_multipliers", &[131, 257, 521]);
        b.kv_u64_array("qwen4exp.ple.head_offsets", &[0, 16, 32, 48]);
        b.kv_u64_array("qwen4exp.ple.head_vocab_sizes", &[16, 16, 16, 16]);

        b.add_tensor(
            "per_layer_token_embd.weight",
            &[ple_hd, ple_vocab],
            GgmlType::F32,
            &fill_f32_bytes(ple_hd * ple_vocab, 0x8009, 0.05),
        );
    }

    for il in 0..n_layers {
        let s = 0x9000 + (il as u64) * 64;
        for prefix in [format!("blk.{il}.hc_attn"), format!("blk.{il}.hc_ffn")] {
            b.add_tensor(
                &format!("{prefix}_norm.weight"),
                &[hc_dim],
                GgmlType::F32,
                &fill_norm_bytes(hc_dim, s + 1),
            );
            b.add_tensor(
                &format!("{prefix}_down_inject.weight"),
                &[hc_dim, hc_low_rank + hc_count],
                GgmlType::F32,
                &fill_f32_bytes(hc_dim * (hc_low_rank + hc_count), s + 2, 0.04),
            );
            b.add_tensor(
                &format!("{prefix}_up.weight"),
                &[hc_low_rank, hc_dim],
                GgmlType::F32,
                &fill_f32_bytes(hc_low_rank * hc_dim, s + 3, 0.04),
            );
        }

        if with_ple && il == 0 {
            b.add_tensor(
                "blk.0.ple_key.weight",
                &[embed, hc_dim],
                GgmlType::F32,
                &fill_f32_bytes(embed * hc_dim, s + 4, 0.05),
            );
            b.add_tensor(
                "blk.0.ple_value.weight",
                &[embed, embed],
                GgmlType::F32,
                &fill_f32_bytes(embed * embed, s + 5, 0.05),
            );
            b.add_tensor(
                "blk.0.ple_norm_key.weight",
                &[hc_dim],
                GgmlType::F32,
                &fill_norm_bytes(hc_dim, s + 6),
            );
            b.add_tensor(
                "blk.0.ple_norm_query.weight",
                &[hc_dim],
                GgmlType::F32,
                &fill_norm_bytes(hc_dim, s + 7),
            );
            b.add_tensor(
                "blk.0.ple_norm_conv.weight",
                &[hc_dim],
                GgmlType::F32,
                &fill_norm_bytes(hc_dim, s + 8),
            );
            b.add_tensor(
                "blk.0.ple_conv1d.weight",
                &[4, hc_dim],
                GgmlType::F32,
                &fill_f32_bytes(4 * hc_dim, s + 9, 0.05),
            );
        }

        if il == 0 {
            b.add_tensor(
                "blk.0.attn_qkv_gate.weight",
                &[embed, ssm_conv_dim + ssm_d_inner],
                GgmlType::F32,
                &fill_f32_bytes(embed * (ssm_conv_dim + ssm_d_inner), s + 10, 0.04),
            );
            b.add_tensor(
                "blk.0.ssm_beta_alpha.weight",
                &[embed, ssm_n_v_heads * 2],
                GgmlType::F32,
                &fill_f32_bytes(embed * ssm_n_v_heads * 2, s + 11, 0.04),
            );
            b.add_tensor(
                "blk.0.ssm_conv1d.weight",
                &[ssm_d_conv, ssm_conv_dim],
                GgmlType::F32,
                &fill_f32_bytes(ssm_d_conv * ssm_conv_dim, s + 12, 0.04),
            );
            b.add_tensor(
                "blk.0.ssm_dt.bias",
                &[ssm_n_v_heads],
                GgmlType::F32,
                &fill_f32_bytes(ssm_n_v_heads, s + 13, 0.04),
            );
            b.add_tensor(
                "blk.0.ssm_a",
                &[ssm_n_v_heads],
                GgmlType::F32,
                &fill_f32_bytes(ssm_n_v_heads, s + 14, 0.04),
            );
            b.add_tensor(
                "blk.0.ssm_norm.weight",
                &[ssm_d_state],
                GgmlType::F32,
                &fill_norm_bytes(ssm_d_state, s + 15),
            );
            b.add_tensor(
                "blk.0.ssm_out.weight",
                &[ssm_d_inner, embed],
                GgmlType::F32,
                &fill_f32_bytes(ssm_d_inner * embed, s + 16, 0.04),
            );
        } else {
            b.add_tensor(
                "blk.1.attn_q.weight",
                &[embed, n_heads * head_dim * 2],
                ty,
                &fill_quant_bytes(ty, embed, n_heads * head_dim * 2, s + 17),
            );
            b.add_tensor(
                "blk.1.attn_k.weight",
                &[embed, n_kv_heads * head_dim],
                ty,
                &fill_quant_bytes(ty, embed, n_kv_heads * head_dim, s + 18),
            );
            b.add_tensor(
                "blk.1.attn_v.weight",
                &[embed, n_kv_heads * head_dim],
                ty,
                &fill_quant_bytes(ty, embed, n_kv_heads * head_dim, s + 19),
            );
            b.add_tensor(
                "blk.1.attn_output.weight",
                &[n_heads * head_dim, embed],
                ty,
                &fill_quant_bytes(ty, n_heads * head_dim, embed, s + 20),
            );
            b.add_tensor(
                "blk.1.attn_q_norm.weight",
                &[head_dim],
                GgmlType::F32,
                &fill_norm_bytes(head_dim, s + 21),
            );
            b.add_tensor(
                "blk.1.attn_k_norm.weight",
                &[head_dim],
                GgmlType::F32,
                &fill_norm_bytes(head_dim, s + 22),
            );
        }

        b.add_tensor(
            &format!("blk.{il}.ffn_gate_inp.weight"),
            &[embed, n_experts],
            GgmlType::F32,
            &fill_f32_bytes(embed * n_experts, s + 23, 0.05),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_gate_exps.weight"),
            &[embed, ff_exp, n_experts],
            ty,
            &fill_quant_bytes(ty, embed, ff_exp * n_experts, s + 24),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_up_exps.weight"),
            &[embed, ff_exp, n_experts],
            ty,
            &fill_quant_bytes(ty, embed, ff_exp * n_experts, s + 25),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_down_exps.weight"),
            &[ff_exp, embed, n_experts],
            ty,
            &fill_quant_bytes(ty, ff_exp, embed * n_experts, s + 26),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_gate_shexp.weight"),
            &[embed, ff_shexp],
            ty,
            &fill_quant_bytes(ty, embed, ff_shexp, s + 27),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_up_shexp.weight"),
            &[embed, ff_shexp],
            ty,
            &fill_quant_bytes(ty, embed, ff_shexp, s + 28),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_down_shexp.weight"),
            &[ff_shexp, embed],
            ty,
            &fill_quant_bytes(ty, ff_shexp, embed, s + 29),
        );
        b.add_tensor(
            &format!("blk.{il}.ffn_gate_inp_shexp.weight"),
            &[embed],
            GgmlType::F32,
            &fill_f32_bytes(embed, s + 30, 0.05),
        );
    }

    b.build()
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
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let k = top_k.min(64).min(logits.len());
    let mut top: [(usize, f32); 64] = [(0, f32::NEG_INFINITY); 64];
    let mut min_top = f32::NEG_INFINITY;
    let mut min_pos = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > min_top {
            top[min_pos] = (i, v);
            min_top = top[0].1;
            min_pos = 0;
            for (j, item) in top.iter().enumerate().take(k).skip(1) {
                if item.1 < min_top {
                    min_top = item.1;
                    min_pos = j;
                }
            }
        }
    }
    let cand = &mut top[..k];
    cand.sort_by(|a, b| b.1.total_cmp(&a.1));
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
    let mut norm = 0.0f32;
    for &p in &probs[..cut] {
        norm += p;
    }
    let mut x = *rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng_state = x;
    let r = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * norm;
    let mut acc = 0.0f32;
    for i in 0..cut {
        acc += probs[i];
        if r <= acc {
            return cand[i].0 as u32;
        }
    }
    cand[0].0 as u32
}

struct CancellingRunner {
    cancel_after: usize,
    polls: AtomicUsize,
    cancelled: AtomicBool,
}

impl CancellingRunner {
    fn new(cancel_after: usize) -> Self {
        Self {
            cancel_after,
            polls: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
        }
    }
}

impl ParallelRunner for CancellingRunner {
    fn worker_count(&self) -> usize {
        1
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        work(0, 1);
    }

    fn poll_progress(&self) {
        if self.polls.fetch_add(1, Ordering::Relaxed) + 1 >= self.cancel_after {
            self.cancelled.store(true, Ordering::Release);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

#[test]
fn parity_reset_and_cancel_across_dense_inkling2_and_qwen4() {
    // 1. Dense Q8_0 (NeoX + Llama) serial vs batched + exact reset parity + cancel
    for arch in ["qwen3", "llama"] {
        let bytes = build_dense_gguf(arch, GgmlType::Q8_0, 32);
        let model = Model::load(&bytes, 32).expect("load dense");
        let prompt = [3u32, 7, 11, 15, 22, 31];
        let mut s_serial = model.new_state();
        for (i, &t) in prompt.iter().enumerate() {
            model
                .forward_token(t, &mut s_serial, &SerialRunner, i + 1 == prompt.len())
                .expect("dense serial");
        }
        let mut s_batch = model.new_state();
        s_batch.ensure_batch_scratch(&model);
        model
            .forward_batch(
                &prompt,
                &mut s_batch,
                &SerialRunner,
                LogitsMode::Last,
                false,
            )
            .expect("dense batch");
        assert_eq!(
            Sampler::greedy().sample_greedy(&s_serial.logits),
            Sampler::greedy().sample_greedy(&s_batch.logits)
        );
        let max_diff = s_serial
            .logits
            .iter()
            .zip(s_batch.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 2e-3, "dense {arch} max_diff={max_diff}");

        // Bit-exact repeatability after reset().
        let first_bits: Vec<u32> = s_serial.logits.iter().map(|v| v.to_bits()).collect();
        s_serial.reset();
        for (i, &t) in prompt.iter().enumerate() {
            model
                .forward_token(t, &mut s_serial, &SerialRunner, i + 1 == prompt.len())
                .expect("dense post-reset");
        }
        let second_bits: Vec<u32> = s_serial.logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(first_bits, second_bits, "dense {arch} reset not bit-exact");

        let cancel = CancellingRunner::new(1);
        s_serial.reset();
        let err = model
            .forward_token(5, &mut s_serial, &cancel, true)
            .expect_err("must cancel");
        assert_eq!(err, CANCELLED_ERR);
    }

    // 2. Inkling-2 non-looped + Inkling-2-Loop across LoopCD modes, multi-layer MoE reset, & cancel
    for looped in [false, true] {
        let bytes = build_inkling2_gguf(looped, 48);
        let model = Model::load(&bytes, 48).expect("load inkling2");
        let seq = [2u32, 9, 17, 25, 33, 41];
        let modes: &[LoopCdMode] = if looped {
            &[
                LoopCdMode::Off,
                LoopCdMode::hidden_default(),
                LoopCdMode::logits_fixed_default(),
                LoopCdMode::logits_adaptive_default(),
            ]
        } else {
            &[LoopCdMode::Off]
        };
        for &mode in modes {
            let mut s_tok = model.new_state();
            s_tok.set_loopcd_mode(mode);
            for (i, &t) in seq.iter().enumerate() {
                model
                    .forward_token(t, &mut s_tok, &SerialRunner, i + 1 == seq.len())
                    .expect("ink token");
            }
            let first_bits: Vec<u32> = s_tok.logits.iter().map(|v| v.to_bits()).collect();

            let mut s_batch = model.new_state();
            s_batch.set_loopcd_mode(mode);
            model
                .forward_batch(&seq, &mut s_batch, &SerialRunner, LogitsMode::Last, false)
                .expect("ink batch");
            let max_diff = s_tok
                .logits
                .iter()
                .zip(s_batch.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-3,
                "inkling2 looped={looped} {mode:?} drift={max_diff}"
            );

            s_tok.reset();
            for (i, &t) in seq.iter().enumerate() {
                model
                    .forward_token(t, &mut s_tok, &SerialRunner, i + 1 == seq.len())
                    .expect("ink reset token");
            }
            let second_bits: Vec<u32> = s_tok.logits.iter().map(|v| v.to_bits()).collect();
            assert_eq!(first_bits, second_bits, "inkling2 reset not bit-exact");
        }
        let mut s_cancel = model.new_state();
        let cancel = CancellingRunner::new(1);
        let err = model
            .forward_token(4, &mut s_cancel, &cancel, true)
            .expect_err("ink cancel");
        assert_eq!(err, CANCELLED_ERR);
    }

    // 3. Qwen4Exp (both PLE=false and PLE=true crossing token 64!) + exact reset parity + MoE + cancel
    for with_ple in [false, true] {
        let bytes = build_qwen4_gguf(with_ple, 128);
        let model = Model::load(&bytes, 128).expect("load qwen4");
        let mut st = model.new_state();
        for pos in 0..80u32 {
            model
                .forward_token(pos % 32, &mut st, &SerialRunner, pos == 79)
                .expect("qwen4 pre-79");
        }
        let first_bits: Vec<u32> = st.logits.iter().map(|v| v.to_bits()).collect();
        st.reset();
        for pos in 0..80u32 {
            model
                .forward_token(pos % 32, &mut st, &SerialRunner, pos == 79)
                .expect("qwen4 post-reset");
        }
        let second_bits: Vec<u32> = st.logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            first_bits, second_bits,
            "qwen4 with_ple={with_ple} reset not bit-exact"
        );

        st.reset();
        let cancel = CancellingRunner::new(1);
        let err = model
            .forward_token(3, &mut st, &cancel, true)
            .expect_err("qwen4 cancel");
        assert_eq!(err, CANCELLED_ERR);

        let q4 = model.qwen4exp().expect("q4 backend");
        let embed = q4.config.embed_dim;
        let ff = q4.config.ff_exp;
        let cur = vec![0.25f32; embed];
        let mut moe_s = Qwen4MoeScratch::new(embed, ff, 2);
        let mut grp_s = Qwen4GroupedMoeScratch::new(embed, ff, 1);
        let mut single_out = vec![0.0f32; embed];
        let mut grouped_out = vec![0.0f32; embed];
        q4.eval_routed_experts(
            1,
            &cur,
            &[2, 5],
            &[0.6, 0.4],
            &mut single_out,
            &SerialRunner,
            &mut moe_s,
        );
        q4.eval_routed_experts_grouped(
            1,
            &cur,
            1,
            &[2, 5],
            &[1, 1],
            &[
                [0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            &mut grouped_out,
            &SerialRunner,
            &mut grp_s,
        );
        let moe_diff = single_out
            .iter()
            .zip(grouped_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(moe_diff < 1e-5, "qwen4 moe parity drift={moe_diff}");
    }

    // 4. Sampler bit-exact token parity vs scalar reference
    let mut rng = Lcg(0x5A17_BEEF);
    let mut ref_rng = 0x1234_5678_9ABC_DEF0u64 ^ 0x9E37_79B9_7F4A_7C15;
    let mut sampler = Sampler::chat(0x1234_5678_9ABC_DEF0);
    sampler.repeat_penalty = 1.15;
    let recent = [1u32, 7, 13, 7, 99, 512, 2048];
    for step in 0..80 {
        let mut logits_a: Vec<f32> = (0..256)
            .map(|i| {
                if step % 2 == 0 {
                    (i as f32) * 0.03 + rng.next_f32() * 0.1
                } else {
                    rng.next_f32() * 4.0
                }
            })
            .collect();
        let mut logits_b = logits_a.clone();
        let got = sampler.sample(&mut logits_a, &recent);
        let expected =
            ref_sampler_sample(&mut logits_b, &recent, 0.5, 40, 0.92, 1.15, &mut ref_rng);
        assert_eq!(got, expected, "sampler mismatch at step={step}");
        assert_eq!(
            logits_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            logits_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn steady_state_zero_allocations_across_forward_and_sampler() {
    let (canary, n_alloc, _) = measure_allocs(|| {
        let v: Vec<u8> = Vec::with_capacity(128);
        std::hint::black_box(v)
    });
    assert!(n_alloc >= 1 && canary.capacity() >= 128);

    // 1. Dense decode & batched forward after warmup
    let dense_bytes = build_dense_gguf("qwen3", GgmlType::Q8_0, 64);
    let dense = Model::load(&dense_bytes, 64).expect("load dense");
    let mut d_state = dense.new_state();
    d_state.ensure_batch_scratch(&dense);
    dense
        .forward_token(1, &mut d_state, &SerialRunner, true)
        .expect("warmup");
    let (res, a_tok, b_tok) = measure_allocs(|| {
        for i in 0..8u32 {
            dense.forward_token(2 + i, &mut d_state, &SerialRunner, true)?;
        }
        Ok::<_, &'static str>(())
    });
    res.expect("dense decode");
    assert_eq!(a_tok, 0, "dense decode allocated {b_tok} bytes");

    let (res_b, a_batch, b_batch) = measure_allocs(|| {
        dense.forward_batch(
            &[3, 4, 5, 6, 7, 8, 9, 10],
            &mut d_state,
            &SerialRunner,
            LogitsMode::Last,
            false,
        )
    });
    res_b.expect("dense batch");
    assert_eq!(a_batch, 0, "dense batch allocated {b_batch} bytes");

    // 2. Inkling-2 (non-looped + looped across modes) decode + batched + rollback + reset
    for looped in [false, true] {
        let bytes = build_inkling2_gguf(looped, 64);
        let ink = Model::load(&bytes, 64).expect("load ink");
        let mut ist = ink.new_state();
        if looped {
            ist.set_loopcd_mode(LoopCdMode::logits_adaptive_default());
        }
        ink.forward_token(1, &mut ist, &SerialRunner, true)
            .expect("warmup");
        let (res, allocs, abytes) = measure_allocs(|| {
            ink.forward_token(2, &mut ist, &SerialRunner, true)?;
            ink.forward_batch(
                &[3, 4, 5, 6],
                &mut ist,
                &SerialRunner,
                LogitsMode::All,
                true,
            )?;
            ist.rollback_to_batch_step(1, 4);
            ink.forward_token(7, &mut ist, &SerialRunner, true)?;
            ist.reset();
            ink.forward_batch(
                &[8, 9, 10],
                &mut ist,
                &SerialRunner,
                LogitsMode::Last,
                false,
            )?;
            Ok::<_, &'static str>(())
        });
        res.expect("ink steady");
        assert_eq!(
            allocs, 0,
            "inkling2 looped={looped} allocated {abytes} bytes"
        );
    }

    // 3. Qwen4Exp BOTH without PLE and WITH PLE across > 64 tokens (proves token_history fix!)
    for with_ple in [false, true] {
        let bytes = build_qwen4_gguf(with_ple, 128);
        let qwen = Model::load(&bytes, 128).expect("load qwen4");
        let mut qst = qwen.new_state();
        qwen.forward_token(0, &mut qst, &SerialRunner, true)
            .expect("qwen warmup");
        let (res, allocs, abytes) = measure_allocs(|| {
            for pos in 1..96u32 {
                qwen.forward_token(pos % 32, &mut qst, &SerialRunner, pos % 8 == 0)?;
            }
            qst.reset();
            for pos in 0..32u32 {
                qwen.forward_token(pos % 32, &mut qst, &SerialRunner, true)?;
            }
            Ok::<_, &'static str>(())
        });
        res.expect("qwen4 96 tokens");
        assert_eq!(
            allocs, 0,
            "qwen4 with_ple={with_ple} allocated {abytes} bytes"
        );
    }

    // 4. Sampler steady state
    let mut sampler = Sampler::chat(42);
    sampler.repeat_penalty = 1.1;
    let mut logits = vec![0.1f32; 4096];
    for (i, v) in logits.iter_mut().enumerate() {
        *v = ((i * 37) % 100) as f32 * 0.05;
    }
    let recent = [1u32, 5, 9, 13, 5, 22, 100, 300];
    let (tok, s_allocs, s_bytes) = measure_allocs(|| {
        let mut last = 0;
        for _ in 0..100 {
            last = sampler.sample(&mut logits, &recent);
        }
        last
    });
    assert!(tok < 4096);
    assert_eq!(s_allocs, 0, "sampler allocated {s_bytes} bytes");
}

#[test]
fn corner_cases_empty_limits_sampler_edges_and_reset_no_panic() {
    let dense_bytes = build_dense_gguf("qwen3", GgmlType::Q8_0, 8);
    let dense = Model::load(&dense_bytes, 8).expect("dense");
    let mut d_st = dense.new_state();
    // Empty batch is a clean no-op with 0 allocations.
    dense
        .forward_batch(&[], &mut d_st, &SerialRunner, LogitsMode::Last, false)
        .expect("empty dense batch");
    assert_eq!(d_st.pos(), 0);
    for t in 0..8u32 {
        dense
            .forward_token(t, &mut d_st, &SerialRunner, false)
            .expect("fill dense ctx");
    }
    assert!(
        dense
            .forward_token(1, &mut d_st, &SerialRunner, true)
            .is_err()
    );
    assert!(
        dense
            .forward_batch(&[1, 2], &mut d_st, &SerialRunner, LogitsMode::Last, false)
            .is_err()
    );
    d_st.reset();
    assert_eq!(d_st.pos(), 0);
    dense
        .forward_token(1, &mut d_st, &SerialRunner, true)
        .expect("dense post-reset");

    let ink_bytes = build_inkling2_gguf(true, 8);
    let ink = Model::load(&ink_bytes, 8).expect("ink");
    let mut i_st = ink.new_state();
    ink.forward_batch(&[], &mut i_st, &SerialRunner, LogitsMode::Last, false)
        .expect("empty ink batch");
    ink.forward_batch(&[1; 8], &mut i_st, &SerialRunner, LogitsMode::Last, false)
        .expect("fill ink ctx");
    assert!(
        ink.forward_token(1, &mut i_st, &SerialRunner, true)
            .is_err()
    );
    assert!(
        ink.forward_batch(&[1; 33], &mut i_st, &SerialRunner, LogitsMode::Last, false)
            .is_err()
    );

    let qwen_bytes = build_qwen4_gguf(true, 6);
    let qwen = Model::load(&qwen_bytes, 6).expect("qwen");
    let mut q_st = qwen.new_state();
    for pos in 0..6u32 {
        qwen.forward_token(pos, &mut q_st, &SerialRunner, pos == 5)
            .expect("fill qwen ctx");
    }
    assert!(
        qwen.forward_token(1, &mut q_st, &SerialRunner, true)
            .is_err()
    );

    // Sampler corner cases: zero panics across empty, NaN, -inf, top_k=0/1/200, top_p=0/1.5
    let mut s = Sampler::chat(7);
    s.repeat_penalty = 1.2;
    assert_eq!(s.sample(&mut [], &[1, 2]), 0);
    assert_eq!(s.sample(&mut [3.5], &[]), 0);

    for &(temp, top_k, top_p) in &[
        (0.0f32, 0usize, 1.0f32),
        (-1.0, 40, 0.9),
        (f32::NAN, 40, 0.9),
        (0.8, 1, 0.0),
        (0.8, 200, 0.0),
        (0.8, 200, 1.5),
    ] {
        s.temperature = temp;
        s.top_k = top_k;
        s.top_p = top_p;
        let mut all_ninf = [f32::NEG_INFINITY; 128];
        assert!(s.sample(&mut all_ninf, &[0, 3]) < 128);
        let mut all_nan = [f32::NAN; 128];
        assert!(s.sample(&mut all_nan, &[0, 3]) < 128);
        let mut mixed = [f32::NAN, -1.0, 2.5, f32::NEG_INFINITY, 1.2];
        assert!(s.sample(&mut mixed, &[0, 2]) < 5);
    }
}

#[test]
fn paired_abab_release_sampler_and_forward_bench() {
    let mut sampler = Sampler::chat(0xBEEF);
    let mut rng_ref = 0xBEEFu64 ^ 0x9E37_79B9_7F4A_7C15;
    let vocab = if cfg!(debug_assertions) { 4096 } else { 32768 };
    let iters = if cfg!(debug_assertions) { 8 } else { 64 };
    let base_logits: Vec<f32> = (0..vocab).map(|i| (i as f32) * 0.001).collect();
    let mut buf_a = base_logits.clone();
    let mut buf_b = base_logits;

    let mut base_ms = [0.0f64; 4];
    let mut opt_ms = [0.0f64; 4];
    let mut sink = 0u32;
    sampler.top_k = 64;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^=
                    ref_sampler_sample(&mut buf_a, &[1, 2, 3], 0.5, 64, 0.92, 1.0, &mut rng_ref);
            }
            base_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for _ in 0..iters {
                sink ^= sampler.sample(&mut buf_b, &[1, 2, 3]);
            }
            opt_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                sink ^= sampler.sample(&mut buf_b, &[1, 2, 3]);
            }
            opt_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^=
                    ref_sampler_sample(&mut buf_a, &[1, 2, 3], 0.5, 64, 0.92, 1.0, &mut rng_ref);
            }
            base_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    std::hint::black_box(sink);
    base_ms.sort_by(f64::total_cmp);
    opt_ms.sort_by(f64::total_cmp);
    let b_med = (base_ms[1] + base_ms[2]) * 0.5;
    let o_med = (opt_ms[1] + opt_ms[2]) * 0.5;
    println!(
        "BENCH sampler_top64_asc vocab={vocab} iters={iters}: base={b_med:.3} ms -> opt={o_med:.3} ms ({:.2}x)",
        b_med / o_med
    );
}

#[test]
fn dense_state_without_kv_attaches_on_demand_with_identical_logits() {
    let bytes = build_dense_gguf("llama", GgmlType::Q8_0, 32);
    let model = Model::load(&bytes, 32).expect("load dense");
    let elements = model.dense_kv_elements().expect("dense kv elements");
    assert!(elements > 0);

    let mut eager = model.new_state();
    assert!(eager.has_dense_kv());

    let mut lazy = model.new_state_without_dense_kv();
    assert!(!lazy.has_dense_kv());

    let wrong = lazy.attach_dense_kv(&model, |_| {
        Ok(Box::leak(vec![0u16; elements - 1].into_boxed_slice()))
    });
    assert!(wrong.is_err());
    assert!(!lazy.has_dense_kv());

    lazy.attach_dense_kv(&model, |n| {
        assert_eq!(n, elements);
        Ok(Box::leak(vec![0u16; n].into_boxed_slice()))
    })
    .expect("attach dense kv");
    assert!(lazy.has_dense_kv());

    let runner = SerialRunner;
    for &tok in &[1u32, 7, 3] {
        model
            .forward_token(tok, &mut eager, &runner, true)
            .expect("eager forward");
        model
            .forward_token(tok, &mut lazy, &runner, true)
            .expect("lazy forward");
        assert_eq!(eager.logits, lazy.logits);
    }
}
