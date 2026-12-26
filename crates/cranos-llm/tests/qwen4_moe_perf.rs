use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_llm::quant::{QuantInput, matmul_batch_row_range_ptr, matvec_row_range};
use cranos_llm::{
    GgmlType, Model, ParallelRunner, Qwen4GroupedMoeScratch, Qwen4MoeScratch, SerialRunner,
    SimdCaps,
};

struct CountingAlloc;

static TRACK_ALLOCS: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_HOT_PATH: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn record_if_hot_path() {
    if TRACK_ALLOCS.load(Ordering::Acquire) && IN_HOT_PATH.try_with(Cell::get).unwrap_or(false) {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_if_hot_path();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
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

struct FixedWorkers {
    workers: usize,
    threaded: bool,
}

impl ParallelRunner for FixedWorkers {
    fn worker_count(&self) -> usize {
        self.workers
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        let total = self.workers.max(1);
        if !self.threaded || total == 1 {
            for wid in 0..total {
                work(wid, total);
            }
            return;
        }
        std::thread::scope(|s| {
            for wid in 1..total {
                s.spawn(move || work(wid, total));
            }
            work(0, total);
        });
    }
}

fn fill_quant_rows(ty: GgmlType, total_rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let blk_elems = match ty {
        GgmlType::Q8_0 | GgmlType::Iq4Nl | GgmlType::Mxfp4 => 32,
        _ => 256,
    };
    let blk_bytes = ty.row_bytes(blk_elems);
    let n_blk = total_rows * (cols / blk_elems);
    let mut buf = vec![0u8; n_blk * blk_bytes];
    for b in 0..n_blk {
        let dst = &mut buf[b * blk_bytes..(b + 1) * blk_bytes];
        for byte in dst.iter_mut() {
            *byte = (rng.next_u32() & 0xFF) as u8;
        }
        let d_bits: u16 = 0x2400 | ((rng.next_u32() & 0x03FF) as u16);
        let dmin_bits: u16 = 0x2000 | ((rng.next_u32() & 0x03FF) as u16);
        match ty {
            GgmlType::Q8_0 | GgmlType::Iq4Nl => {
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
            }
            GgmlType::Mxfp4 => {
                dst[0] = 0x78;
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
                dst[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
            }
            GgmlType::Q2K => {
                dst[80..82].copy_from_slice(&d_bits.to_le_bytes());
                dst[82..84].copy_from_slice(&dmin_bits.to_le_bytes());
            }
            GgmlType::Q6K => {
                dst[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    buf
}

fn build_qwen4_gguf_dims(
    embed: usize,
    ff_exp: usize,
    n_experts: usize,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    seed: u64,
) -> Vec<u8> {
    let vocab_len = 16usize;
    let hc_count = 4usize;
    let hc_low_rank = 32usize;
    let hc_dim = hc_count * embed;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 64usize;
    let n_experts_used = 8usize;

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let mut meta = Vec::new();
    let mut meta_count = 0u64;

    for (k, v) in [
        ("general.architecture", "qwen4exp"),
        ("general.name", "Qwen4MoePerfProbe"),
    ] {
        push_str(&mut meta, k);
        meta.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut meta, v);
        meta_count += 1;
    }

    push_str(&mut meta, "tokenizer.ggml.tokens");
    meta.extend_from_slice(&9u32.to_le_bytes());
    meta.extend_from_slice(&8u32.to_le_bytes());
    meta.extend_from_slice(&(vocab_len as u64).to_le_bytes());
    for i in 0..vocab_len {
        push_str(&mut meta, &format!("t{i}"));
    }
    meta_count += 1;

    for (key, val) in [
        ("qwen4exp.block_count", 1u32),
        ("qwen4exp.embedding_length", embed as u32),
        ("qwen4exp.hyper_connection.count", hc_count as u32),
        ("qwen4exp.hyper_connection.low_rank", hc_low_rank as u32),
        ("qwen4exp.attention.head_count", n_heads as u32),
        ("qwen4exp.attention.head_count_kv", n_kv_heads as u32),
        ("qwen4exp.attention.key_length", head_dim as u32),
        ("qwen4exp.rope.dimension_count", 16u32),
        ("qwen4exp.expert_count", n_experts as u32),
        ("qwen4exp.expert_used_count", n_experts_used as u32),
        ("qwen4exp.expert_feed_forward_length", ff_exp as u32),
        ("qwen4exp.expert_shared_feed_forward_length", ff_exp as u32),
        ("qwen4exp.full_attention_interval", 1u32),
    ] {
        push_str(&mut meta, key);
        meta.extend_from_slice(&4u32.to_le_bytes());
        meta.extend_from_slice(&val.to_le_bytes());
        meta_count += 1;
    }

    let mut info = Vec::new();
    let mut data = Vec::new();
    let mut tensor_count = 0u64;

    let mut add_raw = |name: &str, dims: &[u64], ty: GgmlType, bytes: &[u8]| {
        while data.len() % 32 != 0 {
            data.push(0);
        }
        push_str(&mut info, name);
        info.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            info.extend_from_slice(&d.to_le_bytes());
        }
        info.extend_from_slice(&(ty as u32).to_le_bytes());
        info.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(bytes);
        tensor_count += 1;
    };

    let mut add_zeros = |name: &str, dims: &[u64]| {
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        let bytes = vec![0u8; elems * 4];
        add_raw(name, dims, GgmlType::F32, &bytes);
    };

    add_zeros("token_embd.weight", &[embed as u64, vocab_len as u64]);
    add_zeros("output_hc_norm.weight", &[embed as u64]);
    add_zeros(
        "output_hc_down.weight",
        &[hc_dim as u64, hc_low_rank as u64],
    );
    add_zeros("output_hc_up.weight", &[hc_low_rank as u64, hc_dim as u64]);

    for prefix in ["blk.0.hc_attn", "blk.0.hc_ffn"] {
        add_zeros(&format!("{prefix}_norm.weight"), &[embed as u64]);
        add_zeros(
            &format!("{prefix}_down_inject.weight"),
            &[hc_dim as u64, (hc_low_rank + hc_count) as u64],
        );
        add_zeros(
            &format!("{prefix}_up.weight"),
            &[hc_low_rank as u64, hc_dim as u64],
        );
    }
    add_zeros(
        "blk.0.attn_q.weight",
        &[embed as u64, (n_heads * head_dim * 2) as u64],
    );
    add_zeros(
        "blk.0.attn_k.weight",
        &[embed as u64, (n_kv_heads * head_dim) as u64],
    );
    add_zeros(
        "blk.0.attn_v.weight",
        &[embed as u64, (n_kv_heads * head_dim) as u64],
    );
    add_zeros(
        "blk.0.attn_output.weight",
        &[(n_heads * head_dim) as u64, embed as u64],
    );
    add_zeros("blk.0.attn_q_norm.weight", &[head_dim as u64]);
    add_zeros("blk.0.attn_k_norm.weight", &[head_dim as u64]);
    add_zeros(
        "blk.0.ffn_gate_inp.weight",
        &[embed as u64, n_experts as u64],
    );

    let gate_bytes = fill_quant_rows(gate_ty, n_experts * ff_exp, embed, seed);
    let up_bytes = fill_quant_rows(up_ty, n_experts * ff_exp, embed, seed ^ 0xA5A5_5A5A);
    let down_bytes = fill_quant_rows(down_ty, n_experts * embed, ff_exp, seed ^ 0x5A5A_A5A5);

    add_raw(
        "blk.0.ffn_gate_exps.weight",
        &[embed as u64, ff_exp as u64, n_experts as u64],
        gate_ty,
        &gate_bytes,
    );
    add_raw(
        "blk.0.ffn_up_exps.weight",
        &[embed as u64, ff_exp as u64, n_experts as u64],
        up_ty,
        &up_bytes,
    );
    add_raw(
        "blk.0.ffn_down_exps.weight",
        &[ff_exp as u64, embed as u64, n_experts as u64],
        down_ty,
        &down_bytes,
    );

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&meta_count.to_le_bytes());
    out.extend_from_slice(&meta);
    out.extend_from_slice(&info);
    while out.len() % 32 != 0 {
        out.push(0);
    }
    out.extend_from_slice(&data);
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}

#[test]
fn batched_kquant_matmul_matches_single_row_and_scalar() {
    let cols = 512usize;
    let rows = 20usize;
    let row_start = 1usize;
    let row_end = 19usize; // 18 rows: tests full tiles + unaligned start/end tails.
    let mut rng = Lcg(0xB47C_4ED1);
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|_| (0..cols).map(|_| rng.next_f32() * 1.5).collect())
        .collect();
    let mut x_qs: Vec<QuantInput> = Vec::with_capacity(8);
    for x in &xs {
        let mut qi = QuantInput::with_max_dim(cols);
        qi.prepare_q8_0(x);
        qi.prepare_q8_k(x);
        x_qs.push(qi);
    }
    let scalar_caps = SimdCaps::default();
    let simd_caps = SimdCaps::detect();

    for (idx, ty) in [
        GgmlType::Q4K,
        GgmlType::Q6K,
        GgmlType::Q5K,
        GgmlType::Q2K,
        GgmlType::Q8_0,
    ]
    .into_iter()
    .enumerate()
    {
        let weights = fill_quant_rows(ty, rows, cols, 0x3300 + idx as u64);
        for batch in [1usize, 2, 3, 4, 5, 7, 8] {
            let x_f32_refs: Vec<&[f32]> = xs[..batch].iter().map(Vec::as_slice).collect();
            let x_q_refs: Vec<&QuantInput> = x_qs[..batch].iter().collect();

            let mut ref_out = vec![0.0f32; batch * rows];
            for t in 0..batch {
                matvec_row_range(
                    ty,
                    &weights,
                    cols,
                    row_start,
                    row_end,
                    x_f32_refs[t],
                    x_q_refs[t],
                    &mut ref_out[t * rows + row_start..t * rows + row_end],
                    scalar_caps,
                );
            }

            let mut batch_out = vec![0.0f32; batch * rows];
            unsafe {
                matmul_batch_row_range_ptr(
                    ty,
                    &weights,
                    cols,
                    row_start,
                    row_end,
                    &x_f32_refs,
                    &x_q_refs,
                    batch_out.as_mut_ptr(),
                    rows,
                    simd_caps,
                );
            }

            let diff = max_abs_diff(&ref_out, &batch_out);
            assert!(
                diff < 1e-3,
                "{ty:?} batch={batch} mismatch vs scalar: max_diff={diff}"
            );
        }
    }
}

#[test]
fn qwen4_realistic_2048x512_worker_invariance_and_zero_alloc_hot_path() {
    let embed = 2048usize;
    let ff = 512usize;
    let n_experts = 16usize;
    let gguf = build_qwen4_gguf_dims(
        embed,
        ff,
        n_experts,
        GgmlType::Q4K,
        GgmlType::Q4K,
        GgmlType::Q6K,
        0x4150_2048,
    );
    let model = Model::load(&gguf, 64).expect("load 2048x512 qwen4");
    let q4 = model.qwen4exp().expect("qwen4exp");

    let mut rng = Lcg(0x7099_1234);
    let batch_x: Vec<f32> = (0..8 * embed).map(|_| rng.next_f32() * 1.25).collect();
    let eids = [0usize, 2, 4, 5, 8, 10, 13, 15];
    let wts = [0.20f32, 0.17, 0.14, 0.12, 0.11, 0.10, 0.09, 0.07];

    // 1. Single-token decode across non-divisor worker counts (1, 2, 3, 6, 8, 11, 15).
    for k in [4usize, 6, 8] {
        let mut ref_out = vec![0.0f32; embed];
        let mut ref_scratch = Qwen4MoeScratch::new(embed, ff, 8);
        q4.eval_routed_experts(
            0,
            &batch_x[..embed],
            &eids[..k],
            &wts[..k],
            &mut ref_out,
            &SerialRunner,
            &mut ref_scratch,
        );
        for workers in [1usize, 2, 3, 6, 8, 11, 15] {
            let runner = FixedWorkers {
                workers,
                threaded: false,
            };
            let mut out = vec![0.0f32; embed];
            let mut scratch = Qwen4MoeScratch::new(embed, ff, 8);
            q4.eval_routed_experts(
                0,
                &batch_x[..embed],
                &eids[..k],
                &wts[..k],
                &mut out,
                &runner,
                &mut scratch,
            );
            let diff = max_abs_diff(&ref_out, &out);
            assert!(
                diff < 1e-5,
                "decode 2048x512 k={k} workers={workers} mismatch: max_diff={diff}"
            );
        }
    }

    // 2. Grouped B=8 prefill/verify across worker counts (1, 2, 6, 10, 11, 13, 15).
    let miss_eids: Vec<usize> = (0..12).collect();
    let mut miss_masks = [0u32; 12];
    let mut miss_weights = [[0.0f32; 8]; 12];
    for (ei, m) in miss_masks.iter_mut().enumerate() {
        let mut mask = 0u32;
        for t in 0..8usize {
            if (ei + t) % 2 == 0 || (ei % 3 == 0 && t < 5) {
                mask |= 1u32 << t;
                miss_weights[ei][t] = 0.06 + 0.015 * ((ei + t) as f32);
            }
        }
        *m = mask;
    }
    let mut ref_grouped = vec![0.0f32; 8 * embed];
    let mut ref_gs = Qwen4GroupedMoeScratch::new(embed, ff, 8);
    q4.eval_routed_experts_grouped(
        0,
        &batch_x,
        8,
        &miss_eids,
        &miss_masks,
        &miss_weights,
        &mut ref_grouped,
        &SerialRunner,
        &mut ref_gs,
    );
    for workers in [2usize, 6, 10, 11, 13, 15] {
        let runner = FixedWorkers {
            workers,
            threaded: false,
        };
        let mut out = vec![0.0f32; 8 * embed];
        let mut gs = Qwen4GroupedMoeScratch::new(embed, ff, 8);
        q4.eval_routed_experts_grouped(
            0,
            &batch_x,
            8,
            &miss_eids,
            &miss_masks,
            &miss_weights,
            &mut out,
            &runner,
            &mut gs,
        );
        let diff = max_abs_diff(&ref_grouped, &out);
        assert!(
            diff < 1e-4,
            "grouped B=8 2048x512 workers={workers} mismatch: max_diff={diff}"
        );
    }

    // 3. Canary-verified zero-allocation proof on both eval_routed_experts & eval_routed_experts_grouped.
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT_PATH.with(|c| c.set(true));
    TRACK_ALLOCS.store(true, Ordering::Release);
    let canary = black_box(Box::new(1234u64));
    drop(canary);
    TRACK_ALLOCS.store(false, Ordering::Release);
    IN_HOT_PATH.with(|c| c.set(false));
    assert!(ALLOC_COUNT.load(Ordering::Acquire) >= 1);

    let mut single_scratch = Qwen4MoeScratch::new(embed, ff, 8);
    let mut single_out = vec![0.0f32; embed];
    let mut grouped_scratch = Qwen4GroupedMoeScratch::new(embed, ff, 8);
    let mut grouped_out = vec![0.0f32; 8 * embed];
    let runner_11 = FixedWorkers {
        workers: 11,
        threaded: false,
    };

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT_PATH.with(|c| c.set(true));
    TRACK_ALLOCS.store(true, Ordering::Release);

    q4.eval_routed_experts(
        0,
        &batch_x[..embed],
        &eids[..6],
        &wts[..6],
        &mut single_out,
        &runner_11,
        &mut single_scratch,
    );
    grouped_out.fill(0.0);
    q4.eval_routed_experts_grouped(
        0,
        &batch_x,
        8,
        &miss_eids,
        &miss_masks,
        &miss_weights,
        &mut grouped_out,
        &runner_11,
        &mut grouped_scratch,
    );

    TRACK_ALLOCS.store(false, Ordering::Release);
    IN_HOT_PATH.with(|c| c.set(false));
    assert_eq!(
        ALLOC_COUNT.load(Ordering::Acquire),
        0,
        "MoE routed expert hot paths must perform 0 heap allocations with preallocated scratch"
    );
}

#[test]
#[ignore = "paired release benchmark harness"]
fn bench_qwen4_moe_hotpath() {
    let embed = 2048usize;
    let ff = 512usize;
    let n_experts = 16usize;
    let gguf = build_qwen4_gguf_dims(
        embed,
        ff,
        n_experts,
        GgmlType::Q4K,
        GgmlType::Q4K,
        GgmlType::Q6K,
        0xBEEF_4150,
    );
    let model = Model::load(&gguf, 64).expect("load bench model");
    let q4 = model.qwen4exp().expect("qwen4exp");

    let mut rng = Lcg(0x1337_C0DE);
    let batch_x: Vec<f32> = (0..8 * embed).map(|_| rng.next_f32() * 1.25).collect();
    let eids = [0usize, 2, 4, 5, 8, 10, 13, 15];
    let wts = [0.20f32, 0.17, 0.14, 0.12, 0.11, 0.10, 0.09, 0.07];
    let miss_eids: Vec<usize> = (0..16).collect();
    let mut miss_masks = [0u32; 16];
    let mut miss_weights = [[0.0f32; 8]; 16];
    for (ei, m) in miss_masks.iter_mut().enumerate() {
        // ~4-5 active tokens per missed expert (matches 8-token Qwen4 prefill miss fanout).
        let mut mask = 0u32;
        for t in 0..8usize {
            if (ei + t) % 2 == 0 || (ei + 3 * t) % 5 == 0 {
                mask |= 1u32 << t;
                miss_weights[ei][t] = 0.07 + 0.01 * ((ei + t) as f32);
            }
        }
        *m = mask;
    }

    for workers in [1usize, 4, 6, 8] {
        let runner = FixedWorkers {
            workers,
            threaded: workers > 1,
        };
        let mut single_scratch = Qwen4MoeScratch::new(embed, ff, 8);
        let mut single_out = vec![0.0f32; embed];
        let mut grouped_scratch = Qwen4GroupedMoeScratch::new(embed, ff, 8);
        let mut grouped_out = vec![0.0f32; 8 * embed];

        // Warmup
        for _ in 0..2 {
            q4.eval_routed_experts(
                0,
                &batch_x[..embed],
                &eids[..4],
                &wts[..4],
                &mut single_out,
                &runner,
                &mut single_scratch,
            );
            grouped_out.fill(0.0);
            q4.eval_routed_experts_grouped(
                0,
                &batch_x,
                8,
                &miss_eids,
                &miss_masks,
                &miss_weights,
                &mut grouped_out,
                &runner,
                &mut grouped_scratch,
            );
        }

        let iters_d = 24usize;
        let t0 = Instant::now();
        for _ in 0..iters_d {
            q4.eval_routed_experts(
                0,
                &batch_x[..embed],
                &eids[..8],
                &wts[..8],
                &mut single_out,
                &runner,
                &mut single_scratch,
            );
            black_box(&single_out);
        }
        let d8_us = t0.elapsed().as_micros() as f64 / iters_d as f64;

        let t1 = Instant::now();
        for _ in 0..iters_d {
            q4.eval_routed_experts(
                0,
                &batch_x[..embed],
                &eids[..4],
                &wts[..4],
                &mut single_out,
                &runner,
                &mut single_scratch,
            );
            black_box(&single_out);
        }
        let d4_us = t1.elapsed().as_micros() as f64 / iters_d as f64;

        let iters_g = 12usize;
        let t2 = Instant::now();
        for _ in 0..iters_g {
            grouped_out.fill(0.0);
            q4.eval_routed_experts_grouped(
                0,
                &batch_x,
                8,
                &miss_eids,
                &miss_masks,
                &miss_weights,
                &mut grouped_out,
                &runner,
                &mut grouped_scratch,
            );
            black_box(&grouped_out);
        }
        let g8_us = t2.elapsed().as_micros() as f64 / iters_g as f64;
        eprintln!(
            "[BENCH] workers={workers:2} | decode_k4={d4_us:7.1} us | decode_k8={d8_us:7.1} us | grouped_b8_16e={g8_us:8.1} us ({:6.1} us/tok)",
            g8_us / 8.0
        );
    }
}
