extern crate alloc;

#[path = "cancel_inference/dense_token.rs"]
mod dense_token;

#[path = "cancel_inference/failed_upload.rs"]
mod upload_cleanup;
use upload_cleanup::{mem, nvgpu_exec};

#[path = "../../cranos-kernel/src/llm_session/compute.rs"]
mod compute;
use compute::Compute;

#[path = "../../cranos-kernel/src/llm_session/prompt.rs"]
mod prompt;

use prompt::Prompt;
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
    // Uniform attention over distinct values makes the logits depend on
    // the contents of the cache, even when its position looks correct.
    let mut emb = vec![1.0f32; w * vocab_len];
    for token in 0..vocab_len {
        emb[token * w + token % w] = 4.0;
    }
    let mut identity = vec![0.0; w * w];
    for i in 0..w {
        identity[i * w + i] = 1.0;
    }
    let mut out_w = vec![0.0f32; w * vocab_len];
    out_w[2 * w + 3] = 1.0;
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
                if matches!(suffix, "attn_v" | "attn_output") {
                    &identity
                } else {
                    &zeros
                },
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
        .forward_batch(
            &[1, 1, 1],
            &mut state,
            &cancel_batch,
            LogitsMode::Last,
            false,
        )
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

#[test]
fn a_device_change_preserves_the_pending_sample_and_restores_attention() {
    let bytes = build_synthetic_qwen3_gguf(2, 32);
    let model = Model::load(&bytes, 64).unwrap();
    let runner = CancellingRunner::new(usize::MAX);
    let history = [3, 4, 3, 5];
    let next = 7;
    let mut reference = model.new_state();
    model
        .forward_batch(&history, &mut reference, &runner, LogitsMode::None, false)
        .unwrap();
    model
        .forward_token(next, &mut reference, &runner, true)
        .unwrap();

    // A GPU step updates the CPU position without writing CPU keys or values.
    let mut state = model.new_state();
    state.set_pos(history.len());
    model
        .forward_token(next, &mut state, &runner, true)
        .unwrap();
    assert_ne!(
        state.logits, reference.logits,
        "the stale cache must change the answer"
    );

    state.set_pos(history.len());
    let mut committed = history.to_vec();
    let mut prompt = Prompt::new(vec![3, 4]);
    prompt.cursor = 2;
    prompt.rebuild(&mut state, &mut committed, Some(next));
    assert_eq!(state.pos(), 0);
    assert_eq!(prompt.tokens, history);
    assert!(committed.is_empty());

    // A second handoff can arrive before the new device has finished prefill.
    model
        .forward_batch(
            &prompt.tokens[..2],
            &mut state,
            &runner,
            LogitsMode::None,
            false,
        )
        .unwrap();
    prompt.cursor = 2;
    committed.extend_from_slice(&prompt.tokens[..2]);
    prompt.rebuild(&mut state, &mut committed, None);
    assert_eq!(prompt.tokens, history);
    assert_eq!(prompt.cursor, 0);
    assert_eq!(state.pos(), 0);
    model
        .forward_batch(&prompt.tokens, &mut state, &runner, LogitsMode::None, false)
        .unwrap();
    let resumed = prompt.finish().unwrap();
    assert_eq!(resumed, next);
    assert_eq!(prompt.finish(), None);
    model
        .forward_token(resumed, &mut state, &runner, true)
        .unwrap();
    assert_eq!(state.pos(), reference.pos());
    assert_eq!(state.logits, reference.logits);
}

#[test]
fn desktop_prefill_yields_after_each_token_and_only_samples_the_last() {
    let bytes = build_synthetic_qwen3_gguf(2, 32);
    let model = Model::load(&bytes, 64).unwrap();
    let runner = CancellingRunner::new(usize::MAX);
    let mut prompt = Prompt::new(vec![3, 4, 3, 5, 7, 4, 3, 9, 6]);
    let mut reference = model.new_state();
    let mut state = model.new_state();
    for (i, &tok) in prompt.tokens.iter().enumerate() {
        model
            .forward_token(tok, &mut reference, &runner, i + 1 == prompt.tokens.len())
            .unwrap();
    }
    for i in 0..9 {
        let (slice, mode) = prompt.desktop_slice();
        assert_eq!(slice, &prompt.tokens[i..=i]);
        assert_eq!(mode, if i == 8 { LogitsMode::Last } else { LogitsMode::None });
        assert_eq!(prompt.desktop_slice(), (slice, mode));
        model
            .forward_token(slice[0], &mut state, &runner, mode == LogitsMode::Last)
            .unwrap();
        prompt.cursor += slice.len();
    }
    assert!(prompt.desktop_slice().0.is_empty());
    assert_eq!(state.pos(), reference.pos());
    assert_eq!(state.logits, reference.logits);
}

#[test]
fn a_partial_tool_prompt_replays_only_its_unread_suffix_after_the_prefix() {
    let bytes = build_synthetic_qwen3_gguf(2, 32);
    let model = Model::load(&bytes, 64).unwrap();
    let mut state = model.new_state();
    let mut committed = vec![2, 3, 4];
    state.set_pos(committed.len());
    let mut prompt = Prompt::new(vec![4, 5, 6]);
    prompt.cursor = 1;
    prompt.rebuild(&mut state, &mut committed, None);
    assert_eq!(prompt.tokens, [2, 3, 4, 5, 6]);
    assert_eq!(prompt.desktop_slice(), (&[2][..], LogitsMode::None));
    assert_eq!(prompt.cursor, 0);
    assert_eq!(state.pos(), 0);
    assert!(committed.is_empty());
    assert_eq!(prompt.finish(), None);
}

#[test]
fn cancellation_drops_partial_replay_and_the_saved_sample() {
    let bytes = build_synthetic_qwen3_gguf(2, 32);
    let model = Model::load(&bytes, 64).unwrap();
    let mut state = model.new_state();
    let mut committed = vec![3, 4, 5];
    let mut prompt = Prompt::default();
    prompt.cancel(&mut committed);
    assert_eq!(committed, [3, 4, 5]);
    prompt.rebuild(&mut state, &mut committed, Some(9));
    let (slice, _) = prompt.desktop_slice();
    committed.extend_from_slice(slice);
    prompt.cursor += slice.len();
    prompt.cancel(&mut committed);
    assert!(committed.is_empty());
    assert!(prompt.tokens.is_empty());
    assert!(prompt.desktop_slice().0.is_empty());
    assert_eq!(prompt.finish(), None);
}

#[test]
fn losing_and_rejoining_compute_rebuilds_once_per_transition() {
    let mut device = Compute::Gpu;
    assert!(!device.reconcile(true, || unreachable!(), || unreachable!()));
    assert!(device.reconcile(false, || false, || unreachable!()));
    assert_eq!(device.cpu_reason(), Some("gpu_unloaded"));
    assert!(!device.reconcile(false, || false, || unreachable!()));
    assert!(device.reconcile(false, || true, || Compute::Gpu));
    assert_eq!(device.cpu_reason(), None);
    // An unload and reload can both occur between two steps.
    assert!(device.reconcile(false, || true, || Compute::Gpu));
    assert!(device.reconcile(false, || true, || Compute::UploadFailed));
    assert_eq!(device.cpu_reason(), Some("gpu_upload_failed"));
}

#[test]
fn cpu_policy_and_failed_uploads_preserve_the_live_cpu_cache() {
    let mut device = Compute::Unavailable;
    assert!(!device.reconcile(false, || true, || Compute::Unsupported));
    for mut selected in [device, Compute::CpuOnly, Compute::UploadFailed] {
        assert!(!selected.reconcile(false, || unreachable!(), || unreachable!()));
    }
    let mut waiting = Compute::Unavailable;
    assert!(waiting.reconcile(false, || true, || Compute::Gpu));
}

#[test]
fn normal_pause_keeps_device_without_replay_while_lost_worker_preserves_sample_and_cancels_cleanly() {
    let bytes = build_synthetic_qwen3_gguf(2, 32);
    let model = Model::load(&bytes, 64).unwrap();
    let runner = CancellingRunner::new(usize::MAX);

    // 1. Normal pause leaves the shared GPU active -> zero rebuild / replay.
    let mut device = Compute::Gpu;
    assert!(!device.reconcile(true, || unreachable!(), || unreachable!()));
    assert_eq!(device, Compute::Gpu);

    // 2. Lost compute worker while an already-sampled token awaits decode:
    // reconcile detects loss, transitions to Released, and Prompt::rebuild preserves the sample
    // across replay onto CPU so logits match an uninterrupted run identically.
    let history = [2u32, 3, 4, 5];
    let sampled = 7u32;
    let mut reference = model.new_state();
    model
        .forward_batch(&history, &mut reference, &runner, LogitsMode::None, false)
        .unwrap();
    model
        .forward_token(sampled, &mut reference, &runner, true)
        .unwrap();

    let mut state = model.new_state();
    state.set_pos(history.len());
    let mut committed = history.to_vec();
    let mut prompt = Prompt::default();
    assert!(device.reconcile(false, || false, || unreachable!()));
    assert_eq!(device, Compute::Released);
    prompt.rebuild(&mut state, &mut committed, Some(sampled));
    assert_eq!(prompt.tokens, history);
    assert_eq!(state.pos(), 0);
    model
        .forward_batch(&prompt.tokens, &mut state, &runner, LogitsMode::None, false)
        .unwrap();
    let resumed = prompt.finish().expect("already-sampled token preserved across worker loss");
    assert_eq!(resumed, sampled);
    model
        .forward_token(resumed, &mut state, &runner, true)
        .unwrap();
    assert_eq!(state.pos(), reference.pos());
    assert_eq!(state.logits, reference.logits);

    // 3. Cancelling prefill mid-replay after a lost compute worker drops both the partial prefix
    // and any saved sample so the next turn cannot reuse a half-rebuilt cache.
    let mut partial_committed = history.to_vec();
    let mut cancel_state = model.new_state();
    cancel_state.set_pos(history.len());
    let mut cancel_prompt = Prompt::default();
    cancel_prompt.rebuild(&mut cancel_state, &mut partial_committed, Some(sampled));
    partial_committed.extend_from_slice(&cancel_prompt.tokens[..2]);
    cancel_prompt.cursor = 2;
    cancel_prompt.cancel(&mut partial_committed);
    assert!(partial_committed.is_empty());
    assert!(cancel_prompt.tokens.is_empty());
    assert_eq!(cancel_prompt.finish(), None);
}
