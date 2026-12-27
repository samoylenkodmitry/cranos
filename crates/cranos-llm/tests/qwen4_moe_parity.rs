use cranos_llm::{
    GgmlType, Model, ParallelRunner, Qwen4GroupedMoeScratch, Qwen4MoeScratch, SerialRunner,
};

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

// Models `smp::parallel_run` when dedicated AP slots are held by GPU-service, Venus, or UEFI VMs:
// `worker_count()` advertises the physical core count (e.g. 8), while `run_parallel` dispatches
// across a smaller live worker count `actual < advertised`.
struct ShortWorkerRunner {
    advertised: usize,
    actual: usize,
}

impl ParallelRunner for ShortWorkerRunner {
    fn worker_count(&self) -> usize {
        self.advertised
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        let total = self.actual.max(1);
        for wid in 0..total {
            work(wid, total);
        }
    }
}

fn fill_quant_rows(ty: GgmlType, total_rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Lcg(seed);
    match ty {
        GgmlType::Q8_0 => {
            let n_blk = total_rows * (cols / 32);
            let mut buf = vec![0u8; n_blk * 34];
            for b in 0..n_blk {
                let dst = &mut buf[b * 34..(b + 1) * 34];
                let d_bits: u16 = 0x2400 | ((rng.next_u32() & 0x03FF) as u16);
                dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
                for byte in &mut dst[2..34] {
                    *byte = (rng.next_u32() & 0xFF) as u8;
                }
            }
            buf
        }
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q2K | GgmlType::Q6K => {
            let blk_bytes = ty.row_bytes(256);
            let n_blk = total_rows * (cols / 256);
            let mut buf = vec![0u8; n_blk * blk_bytes];
            for b in 0..n_blk {
                let dst = &mut buf[b * blk_bytes..(b + 1) * blk_bytes];
                for byte in dst.iter_mut() {
                    *byte = (rng.next_u32() & 0xFF) as u8;
                }
                let d_bits: u16 = 0x2400 | ((rng.next_u32() & 0x03FF) as u16);
                let dmin_bits: u16 = 0x2000 | ((rng.next_u32() & 0x03FF) as u16);
                match ty {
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
        _ => unreachable!("unsupported test quant type: {ty:?}"),
    }
}

fn build_synthetic_qwen4_gguf(
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    seed: u64,
) -> Vec<u8> {
    let vocab_len = 16usize;
    let embed = 256usize;
    let ff_exp = 256usize;
    let hc_count = 4usize;
    let hc_low_rank = 32usize;
    let hc_dim = hc_count * embed;
    let n_heads = 2usize;
    let n_kv_heads = 1usize;
    let head_dim = 64usize;
    let n_experts = 16usize;
    let n_experts_used = 8usize;

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let mut meta = Vec::new();
    let mut meta_count = 0u64;

    push_str(&mut meta, "general.architecture");
    meta.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut meta, "qwen4exp");
    meta_count += 1;

    push_str(&mut meta, "general.name");
    meta.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut meta, "Qwen4MoeParityProbe");
    meta_count += 1;

    push_str(&mut meta, "tokenizer.ggml.tokens");
    meta.extend_from_slice(&9u32.to_le_bytes());
    meta.extend_from_slice(&8u32.to_le_bytes());
    meta.extend_from_slice(&(vocab_len as u64).to_le_bytes());
    for i in 0..vocab_len {
        let tok = format!("tok{i}");
        push_str(&mut meta, &tok);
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

    let mut add_raw_tensor = |name: &str, dims: &[u64], ty: GgmlType, bytes: &[u8]| {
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

    let mut add_f32_zeros = |name: &str, dims: &[u64]| {
        let elems: usize = dims.iter().map(|&d| d as usize).product();
        let bytes = vec![0u8; elems * 4];
        add_raw_tensor(name, dims, GgmlType::F32, &bytes);
    };

    // Embeddings and output HC weights.
    add_f32_zeros("token_embd.weight", &[embed as u64, vocab_len as u64]);
    add_f32_zeros("output_hc_norm.weight", &[embed as u64]);
    add_f32_zeros(
        "output_hc_down.weight",
        &[hc_dim as u64, hc_low_rank as u64],
    );
    add_f32_zeros("output_hc_up.weight", &[hc_low_rank as u64, hc_dim as u64]);

    // Layer 0 (QSA + MoE).
    for prefix in ["blk.0.hc_attn", "blk.0.hc_ffn"] {
        add_f32_zeros(&format!("{prefix}_norm.weight"), &[embed as u64]);
        add_f32_zeros(
            &format!("{prefix}_down_inject.weight"),
            &[hc_dim as u64, (hc_low_rank + hc_count) as u64],
        );
        add_f32_zeros(
            &format!("{prefix}_up.weight"),
            &[hc_low_rank as u64, hc_dim as u64],
        );
    }
    add_f32_zeros(
        "blk.0.attn_q.weight",
        &[embed as u64, (n_heads * head_dim * 2) as u64],
    );
    add_f32_zeros(
        "blk.0.attn_k.weight",
        &[embed as u64, (n_kv_heads * head_dim) as u64],
    );
    add_f32_zeros(
        "blk.0.attn_v.weight",
        &[embed as u64, (n_kv_heads * head_dim) as u64],
    );
    add_f32_zeros(
        "blk.0.attn_output.weight",
        &[(n_heads * head_dim) as u64, embed as u64],
    );
    add_f32_zeros("blk.0.attn_q_norm.weight", &[head_dim as u64]);
    add_f32_zeros("blk.0.attn_k_norm.weight", &[head_dim as u64]);
    add_f32_zeros(
        "blk.0.ffn_gate_inp.weight",
        &[embed as u64, n_experts as u64],
    );

    let gate_bytes = fill_quant_rows(gate_ty, n_experts * ff_exp, embed, seed);
    let up_bytes = fill_quant_rows(up_ty, n_experts * ff_exp, embed, seed ^ 0xA5A5_5A5A);
    let down_bytes = fill_quant_rows(down_ty, n_experts * embed, ff_exp, seed ^ 0x5A5A_A5A5);

    add_raw_tensor(
        "blk.0.ffn_gate_exps.weight",
        &[embed as u64, ff_exp as u64, n_experts as u64],
        gate_ty,
        &gate_bytes,
    );
    add_raw_tensor(
        "blk.0.ffn_up_exps.weight",
        &[embed as u64, ff_exp as u64, n_experts as u64],
        up_ty,
        &up_bytes,
    );
    add_raw_tensor(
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
    let mut max_d = 0.0f32;
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert!(x.is_finite(), "reference output[{idx}] is non-finite: {x}");
        assert!(y.is_finite(), "candidate output[{idx}] is non-finite: {y}");
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
    }
    max_d
}

// Real multi-threaded runner whose live worker count varies on every `run_parallel` call
// (modeling dynamic dedicated AP reservations by GPU-service / Venus / UEFI VMs).
struct VaryingThreadPoolRunner {
    advertised: usize,
    schedule: &'static [usize],
    call_idx: std::sync::atomic::AtomicUsize,
}

impl ParallelRunner for VaryingThreadPoolRunner {
    fn worker_count(&self) -> usize {
        self.advertised
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        let i = self
            .call_idx
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let total = self.schedule[i % self.schedule.len()].max(1);
        std::thread::scope(|s| {
            for wid in 1..total {
                s.spawn(move || work(wid, total));
            }
            work(0, total);
        });
    }
}

#[test]
fn eval_routed_experts_partial_miss_matches_serial_under_short_worker_pool() {
    for (label, gate_ty, up_ty, down_ty, seed) in [
        (
            "Q4K/Q4K/Q4K",
            GgmlType::Q4K,
            GgmlType::Q4K,
            GgmlType::Q4K,
            0x101u64,
        ),
        (
            "Q4K/Q6K/Q6K",
            GgmlType::Q4K,
            GgmlType::Q6K,
            GgmlType::Q6K,
            0x202u64,
        ),
        (
            "Q6K/Q8_0/Q8_0",
            GgmlType::Q6K,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            0x303u64,
        ),
        (
            "Q2K/Q2K/Q2K",
            GgmlType::Q2K,
            GgmlType::Q2K,
            GgmlType::Q2K,
            0x404u64,
        ),
    ] {
        let gguf = build_synthetic_qwen4_gguf(gate_ty, up_ty, down_ty, seed);
        let model = Model::load(&gguf, 64).expect("load synthetic qwen4exp");
        let q4 = model.qwen4exp().expect("qwen4exp backend");
        let embed = q4.config.embed_dim;
        let ff = q4.config.ff_exp;

        let mut rng = Lcg(seed ^ 0xDEAD_BEEF);
        let poison_cur: Vec<f32> = (0..embed).map(|_| rng.next_f32() * 12.0).collect();
        let test_cur: Vec<f32> = (0..embed).map(|_| rng.next_f32() * 1.5).collect();

        // Exercise partial-miss counts k = 4..=7 where hybrid GPU takes the `k < workers` branch
        // with `advertised = 8` while `actual` live workers are fewer due to reserved VM AP cores.
        for k in [4usize, 5, 6, 7] {
            let poison_eids: Vec<usize> = (0..k).map(|i| (i + 7) % 16).collect();
            let test_eids: Vec<usize> = (0..k).map(|i| (i * 2 + 1) % 16).collect();
            let weights: Vec<f32> = (0..k).map(|i| 0.1 + 0.05 * (i as f32)).collect();

            let mut ref_scratch = Qwen4MoeScratch::new(embed, ff, 8);
            let mut ref_out = vec![0.0f32; embed];
            q4.eval_routed_experts(
                0,
                &poison_cur,
                &poison_eids,
                &weights,
                &mut ref_out,
                &SerialRunner,
                &mut ref_scratch,
            );
            q4.eval_routed_experts(
                0,
                &test_cur,
                &test_eids,
                &weights,
                &mut ref_out,
                &SerialRunner,
                &mut ref_scratch,
            );

            for actual in [1usize, 2, 3, 5] {
                let runner = ShortWorkerRunner {
                    advertised: 8,
                    actual,
                };
                let mut scratch = Qwen4MoeScratch::new(embed, ff, 8);
                let mut out = vec![0.0f32; embed];
                // First call populates every slot_qs[0..k] with distinct poison values.
                q4.eval_routed_experts(
                    0,
                    &poison_cur,
                    &poison_eids,
                    &weights,
                    &mut out,
                    &runner,
                    &mut scratch,
                );
                // Second call reuses the same scratchpad (like consecutive layers in a forward pass).
                q4.eval_routed_experts(
                    0,
                    &test_cur,
                    &test_eids,
                    &weights,
                    &mut out,
                    &runner,
                    &mut scratch,
                );
                let diff = max_abs_diff(&ref_out, &out);
                assert!(
                    diff < 1e-5,
                    "{label} eval_routed_experts mismatch for k={k} actual={actual}: max_diff={diff}"
                );
            }
        }
    }
}

#[test]
fn eval_routed_experts_grouped_matches_single_token_under_short_worker_pool() {
    for (label, gate_ty, up_ty, down_ty, seed) in [
        (
            "Q4K/Q4K/Q4K",
            GgmlType::Q4K,
            GgmlType::Q4K,
            GgmlType::Q4K,
            0x505u64,
        ),
        (
            "Q4K/Q6K/Q6K",
            GgmlType::Q4K,
            GgmlType::Q6K,
            GgmlType::Q6K,
            0x606u64,
        ),
        (
            "Q6K/Q8_0/Q8_0",
            GgmlType::Q6K,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            0x707u64,
        ),
        (
            "Q2K/Q2K/Q2K",
            GgmlType::Q2K,
            GgmlType::Q2K,
            GgmlType::Q2K,
            0x808u64,
        ),
    ] {
        let gguf = build_synthetic_qwen4_gguf(gate_ty, up_ty, down_ty, seed);
        let model = Model::load(&gguf, 64).expect("load synthetic qwen4exp");
        let q4 = model.qwen4exp().expect("qwen4exp backend");
        let embed = q4.config.embed_dim;
        let ff = q4.config.ff_exp;

        let mut rng = Lcg(seed ^ 0xCAFE_BABE);
        for b_tok in [2usize, 4, 8] {
            let poison_batch: Vec<f32> = (0..b_tok * embed).map(|_| rng.next_f32() * 9.0).collect();
            let test_batch: Vec<f32> = (0..b_tok * embed).map(|_| rng.next_f32() * 1.25).collect();

            // Build a union of 6 missed experts spanning different subsets of tokens `0..b_tok`.
            let miss_eids = [0usize, 3, 5, 8, 11, 14];
            let mut miss_masks = [0u32; 6];
            let mut miss_weights = [[0.0f32; 8]; 6];
            for (ei, m) in miss_masks.iter_mut().enumerate() {
                let mut mask = 0u32;
                for (t, weight_slot) in miss_weights[ei].iter_mut().enumerate().take(b_tok) {
                    if (ei + t) % 2 == 0 || t == b_tok - 1 {
                        mask |= 1u32 << t;
                        *weight_slot = 0.08 + 0.03 * ((ei + t) as f32);
                    }
                }
                *m = mask;
            }

            // Reference: evaluate each token independently via single-token `SerialRunner`.
            let mut ref_out = vec![0.0f32; b_tok * embed];
            let mut single_scratch = Qwen4MoeScratch::new(embed, ff, 8);
            for t in 0..b_tok {
                let mut t_eids = Vec::new();
                let mut t_w = Vec::new();
                for ei in 0..miss_eids.len() {
                    if ((miss_masks[ei] >> t) & 1) != 0 {
                        t_eids.push(miss_eids[ei]);
                        t_w.push(miss_weights[ei][t]);
                    }
                }
                q4.eval_routed_experts(
                    0,
                    &test_batch[t * embed..(t + 1) * embed],
                    &t_eids,
                    &t_w,
                    &mut ref_out[t * embed..(t + 1) * embed],
                    &SerialRunner,
                    &mut single_scratch,
                );
            }

            // Test grouped evaluation under short worker pools (`actual` in 1..=7 < advertised 8).
            for actual in [1usize, 2, 3, 5, 7, 8] {
                let runner = ShortWorkerRunner {
                    advertised: 8,
                    actual,
                };
                let mut gscratch = Qwen4GroupedMoeScratch::new(embed, ff, 8);
                let mut out = vec![0.0f32; b_tok * embed];
                // Poison scratchpad from a prior layer first.
                q4.eval_routed_experts_grouped(
                    0,
                    &poison_batch,
                    b_tok,
                    &miss_eids,
                    &miss_masks,
                    &miss_weights,
                    &mut out,
                    &runner,
                    &mut gscratch,
                );
                out.fill(0.0);
                q4.eval_routed_experts_grouped(
                    0,
                    &test_batch,
                    b_tok,
                    &miss_eids,
                    &miss_masks,
                    &miss_weights,
                    &mut out,
                    &runner,
                    &mut gscratch,
                );
                let diff = max_abs_diff(&ref_out, &out);
                assert!(
                    diff < 1e-4,
                    "{label} eval_routed_experts_grouped mismatch for b_tok={b_tok} actual={actual}: max_diff={diff}"
                );
            }
        }
    }
}

#[test]
fn multithreaded_varying_worker_dispatch_preserves_exact_moe_parity() {
    let gguf = build_synthetic_qwen4_gguf(GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q6K, 0x909);
    let model = Model::load(&gguf, 64).expect("load synthetic qwen4exp");
    let q4 = model.qwen4exp().expect("qwen4exp backend");
    let embed = q4.config.embed_dim;
    let ff = q4.config.ff_exp;

    let mut rng = Lcg(0xFACE_FEED);
    let poison_batch: Vec<f32> = (0..8 * embed).map(|_| rng.next_f32() * 10.0).collect();
    let test_batch: Vec<f32> = (0..8 * embed).map(|_| rng.next_f32() * 1.5).collect();

    let runner = VaryingThreadPoolRunner {
        advertised: 8,
        schedule: &[8, 3, 6, 1, 4, 2, 7],
        call_idx: std::sync::atomic::AtomicUsize::new(0),
    };

    // 1. Single-token partial misses (k = 5, 7) across varying real threads.
    let eids = [1usize, 4, 6, 9, 12, 14, 15];
    let weights = [0.22f32, 0.19, 0.16, 0.14, 0.11, 0.10, 0.08];
    let mut ref_s = Qwen4MoeScratch::new(embed, ff, 8);
    let mut mt_s = Qwen4MoeScratch::new(embed, ff, 8);
    let mut ref_out = vec![0.0f32; embed];
    let mut mt_out = vec![0.0f32; embed];
    for k in [5usize, 7] {
        q4.eval_routed_experts(
            0,
            &poison_batch[..embed],
            &eids[..k],
            &weights[..k],
            &mut ref_out,
            &SerialRunner,
            &mut ref_s,
        );
        q4.eval_routed_experts(
            0,
            &test_batch[..embed],
            &eids[..k],
            &weights[..k],
            &mut ref_out,
            &SerialRunner,
            &mut ref_s,
        );
        q4.eval_routed_experts(
            0,
            &poison_batch[..embed],
            &eids[..k],
            &weights[..k],
            &mut mt_out,
            &runner,
            &mut mt_s,
        );
        q4.eval_routed_experts(
            0,
            &test_batch[..embed],
            &eids[..k],
            &weights[..k],
            &mut mt_out,
            &runner,
            &mut mt_s,
        );
        let diff = max_abs_diff(&ref_out, &mt_out);
        assert!(
            diff < 1e-5,
            "multithreaded single-token mismatch k={k}: max_diff={diff}"
        );
    }

    // 2. Grouped B=8 speculative verify batch across varying real threads.
    let miss_eids = [0usize, 2, 5, 7, 10, 13];
    let miss_masks = [
        0b1010_1011u32,
        0b0101_0111,
        0b1100_1101,
        0b0011_1011,
        0b1111_0001,
        0b1001_1110,
    ];
    let mut miss_weights = [[0.0f32; 8]; 6];
    for (ei, row) in miss_weights.iter_mut().enumerate() {
        for (t, w) in row.iter_mut().enumerate() {
            if ((miss_masks[ei] >> t) & 1) != 0 {
                *w = 0.07 + 0.02 * ((ei + t) as f32);
            }
        }
    }
    let mut ref_g = vec![0.0f32; 8 * embed];
    let mut mt_g = vec![0.0f32; 8 * embed];
    let mut ref_gs = Qwen4GroupedMoeScratch::new(embed, ff, 8);
    let mut mt_gs = Qwen4GroupedMoeScratch::new(embed, ff, 8);
    q4.eval_routed_experts_grouped(
        0,
        &poison_batch,
        8,
        &miss_eids,
        &miss_masks,
        &miss_weights,
        &mut ref_g,
        &SerialRunner,
        &mut ref_gs,
    );
    ref_g.fill(0.0);
    q4.eval_routed_experts_grouped(
        0,
        &test_batch,
        8,
        &miss_eids,
        &miss_masks,
        &miss_weights,
        &mut ref_g,
        &SerialRunner,
        &mut ref_gs,
    );
    q4.eval_routed_experts_grouped(
        0,
        &poison_batch,
        8,
        &miss_eids,
        &miss_masks,
        &miss_weights,
        &mut mt_g,
        &runner,
        &mut mt_gs,
    );
    mt_g.fill(0.0);
    q4.eval_routed_experts_grouped(
        0,
        &test_batch,
        8,
        &miss_eids,
        &miss_masks,
        &miss_weights,
        &mut mt_g,
        &runner,
        &mut mt_gs,
    );
    let diff = max_abs_diff(&ref_g, &mt_g);
    assert!(
        diff < 1e-4,
        "multithreaded grouped B=8 mismatch: max_diff={diff}"
    );
}
