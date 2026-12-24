use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use cranos_llm::{CANCELLED_ERR, LogitsMode, Model, ParallelRunner};

fn build_synthetic_qwen3_gguf(layers: u32, width: u32) -> Vec<u8> {
    let vocab_len = 128usize;
    let mut vocab = vec![
        "<|im_end|>".to_string(),
        "<|im_start|>".to_string(),
        "READY".to_string(),
    ];
    while vocab.len() < vocab_len {
        vocab.push(format!("tok{}", vocab.len()));
    }

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    let mut meta = Vec::new();
    let mut meta_count = 0u64;
    push_str(&mut meta, "general.architecture");
    meta.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut meta, "qwen3");
    meta_count += 1;

    push_str(&mut meta, "general.name");
    meta.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut meta, "CancelProbe");
    meta_count += 1;

    push_str(&mut meta, "tokenizer.ggml.tokens");
    meta.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    meta.extend_from_slice(&8u32.to_le_bytes()); // STRING
    meta.extend_from_slice(&(vocab.len() as u64).to_le_bytes());
    for tok in &vocab {
        push_str(&mut meta, tok);
    }
    meta_count += 1;

    for (key, val) in [
        ("qwen3.block_count", layers),
        ("qwen3.embedding_length", width),
        ("qwen3.feed_forward_length", width),
        ("qwen3.attention.head_count", 1),
    ] {
        push_str(&mut meta, key);
        meta.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        meta.extend_from_slice(&val.to_le_bytes());
        meta_count += 1;
    }

    let mut info = Vec::new();
    let mut data = Vec::new();
    let mut tensor_count = 0u64;

    let mut add_tensor = |name: &str, dims: &[u64], vals: &[f32]| {
        push_str(&mut info, name);
        info.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            info.extend_from_slice(&d.to_le_bytes());
        }
        info.extend_from_slice(&0u32.to_le_bytes()); // F32
        info.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        tensor_count += 1;
    };

    let w = width as usize;
    let emb = vec![1.0f32; w * vocab_len];
    let mut out_w = vec![0.0f32; w * vocab_len];
    for x in &mut out_w[2 * w..3 * w] {
        *x = 1.0;
    }
    let ones = vec![1.0f32; w];
    let zeros = vec![0.0f32; w * w];

    add_tensor("token_embd.weight", &[width as u64, vocab_len as u64], &emb);
    add_tensor("output.weight", &[width as u64, vocab_len as u64], &out_w);
    add_tensor("output_norm.weight", &[width as u64], &ones);

    for l in 0..layers {
        add_tensor(&format!("blk.{l}.attn_norm.weight"), &[width as u64], &ones);
        add_tensor(&format!("blk.{l}.ffn_norm.weight"), &[width as u64], &ones);
        for suffix in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            add_tensor(
                &format!("blk.{l}.{suffix}.weight"),
                &[width as u64, width as u64],
                &zeros,
            );
        }
    }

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

struct CancellingRunner {
    polls: AtomicUsize,
    cancel_after_polls: usize,
    cancelled: AtomicBool,
}

impl CancellingRunner {
    fn new(cancel_after_polls: usize) -> Self {
        Self {
            polls: AtomicUsize::new(0),
            cancel_after_polls,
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
        let prev = self.polls.fetch_add(1, Ordering::Relaxed);
        if prev + 1 >= self.cancel_after_polls {
            self.cancelled.store(true, Ordering::Release);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

#[test]
fn forward_token_and_batch_abort_mid_layer_without_advancing_kv_pos() {
    let bytes = build_synthetic_qwen3_gguf(6, 32);
    let model = Model::load(&bytes, 64).expect("synthetic GGUF should load");
    let mut state = model.new_state();

    // Baseline uncancelled token advances pos 0 -> 1.
    let ok_runner = CancellingRunner::new(usize::MAX);
    model
        .forward_token(1, &mut state, &ok_runner, true)
        .expect("baseline token");
    assert_eq!(state.pos(), 1);
    assert_eq!(ok_runner.polls.load(Ordering::Relaxed), 6);

    // Cancelling at layer 2 aborts immediately without running layers 3..5 or advancing pos.
    let cancel_tok = CancellingRunner::new(2);
    let err = model
        .forward_token(1, &mut state, &cancel_tok, true)
        .unwrap_err();
    assert_eq!(err, CANCELLED_ERR);
    assert_eq!(state.pos(), 1);
    assert_eq!(cancel_tok.polls.load(Ordering::Relaxed), 2);

    // Cancelling mid-batch leaves pos untouched so a follow-up step stays consistent.
    let cancel_batch = CancellingRunner::new(2);
    let err = model
        .forward_batch(&[1, 1, 1], &mut state, &cancel_batch, LogitsMode::Last, false)
        .unwrap_err();
    assert_eq!(err, CANCELLED_ERR);
    assert_eq!(state.pos(), 1);

    // Subsequent normal token continues cleanly from pos 1 -> 2.
    let after = CancellingRunner::new(usize::MAX);
    model
        .forward_token(1, &mut state, &after, true)
        .expect("follow-up token after cancel");
    assert_eq!(state.pos(), 2);
}
