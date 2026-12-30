use alloc::string::String;
use cranos_llm::{ParallelRunner, Qwen4ExpModel};

use crate::nvgpu_exec;

use super::super::super::config::{BatchLogitsMode, ForwardStep};
use super::super::super::kernels::MAX_BATCH;
use super::begin::begin_forward_batch;
use super::step::step_forward_batch;

/// Single-token convenience wrapper over `forward_batch`.
#[expect(dead_code)]
pub fn forward_token(
    model: &Qwen4ExpModel<'_>,
    token: u32,
    pos: usize,
    compute_logits: bool,
    out_logits: Option<&mut [f32]>,
    runner: &dyn ParallelRunner,
) -> Result<Option<u32>, String> {
    let mode = if !compute_logits {
        BatchLogitsMode::None
    } else if out_logits.is_some() {
        BatchLogitsMode::AllLogits
    } else {
        BatchLogitsMode::AllGreedy
    };
    let mut greedy = [0u32; MAX_BATCH];
    forward_batch(
        model,
        &[token],
        pos,
        mode,
        true,
        0,
        out_logits,
        &mut greedy,
        runner,
    )?;
    Ok(if compute_logits {
        Some(greedy[0])
    } else {
        None
    })
}

/// Executes a batch of tokens through the hybrid GPU+CPU Qwen4-35B-A3B engine.
///
/// - When `commit == true` (prefill or single-token decode): splits multi-token slices via
///   [`crate::vram_arbiter::plan_inference_chunk_for_model`] so active compositor frames stay
///   within the configured frame deadline while Core 0 services input, audio, thermal sensors,
///   and Venus frames between chunks.
/// - When `commit == false` (speculative verify): runs `1..=8` tokens in one read-only batch so
///   `commit_batch(k_acc)` sees exact speculative state coordinates.
#[expect(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn forward_batch(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
    out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    runner: &dyn ParallelRunner,
) -> Result<(), String> {
    if tokens.is_empty() {
        return Err(String::from("invalid GPU batch size 0"));
    }
    if commit && tokens.len() > 1 && matches!(mode, BatchLogitsMode::None | BatchLogitsMode::Last) {
        let _ = forward_committed_chunks(
            model,
            tokens,
            pos0,
            mode,
            inject_skip,
            out_logits,
            out_greedy,
            runner,
            false,
        )?;
        return Ok(());
    }
    forward_batch_single(
        model,
        tokens,
        pos0,
        mode,
        commit,
        inject_skip,
        out_logits,
        out_greedy,
        runner,
    )
}

/// Prefills an arbitrary token slice in frame-deadline-bounded chunks, yielding back to Core 0
/// at every chunk boundary for input, thermal sampling, and early cancellation or thermal pause.
/// Returns the exact count of tokens committed into the GPU KV and recurrent state.
#[expect(dead_code)]
#[allow(clippy::too_many_arguments)]
pub fn forward_prefill_chunked(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    compute_last_logits: bool,
    inject_skip: usize,
    out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    runner: &dyn ParallelRunner,
) -> Result<usize, String> {
    let final_mode = if compute_last_logits {
        BatchLogitsMode::Last
    } else {
        BatchLogitsMode::None
    };
    forward_committed_chunks(
        model,
        tokens,
        pos0,
        final_mode,
        inject_skip,
        out_logits,
        out_greedy,
        runner,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn forward_committed_chunks(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    final_mode: BatchLogitsMode,
    inject_skip: usize,
    mut out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    runner: &dyn ParallelRunner,
    allow_early_stop: bool,
) -> Result<usize, String> {
    let mut off = 0usize;
    while off < tokens.len() {
        let rem = tokens.len() - off;
        let plan = crate::vram_arbiter::plan_inference_chunk_for_model(rem.min(MAX_BATCH), true);
        let chunk_len = plan.chunk_tokens.clamp(1, rem.min(MAX_BATCH));
        let is_last = off + chunk_len >= tokens.len();
        let chunk_mode = if is_last {
            final_mode
        } else {
            BatchLogitsMode::None
        };
        let chunk_inject_skip = inject_skip.saturating_sub(off).min(chunk_len);
        let chunk_logits = if is_last { out_logits.take() } else { None };
        forward_batch_single(
            model,
            &tokens[off..off + chunk_len],
            pos0 + off,
            chunk_mode,
            true,
            chunk_inject_skip,
            chunk_logits,
            out_greedy,
            runner,
        )?;
        off += chunk_len;
        if !is_last || plan.yield_after_chunk {
            crate::vram_arbiter::cooperative_chunk_yield(nvgpu_exec::is_shared_compute_ready());
        }
        if allow_early_stop
            && !is_last
            && (crate::input::live_cancel_requested() || crate::power::is_gpu_cooling())
        {
            break;
        }
    }
    Ok(off)
}

#[allow(clippy::too_many_arguments)]
fn forward_batch_single(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
    mut out_logits: Option<&mut [f32]>,
    out_greedy: &mut [u32; MAX_BATCH],
    _runner: &dyn ParallelRunner,
) -> Result<(), String> {
    begin_forward_batch(model, tokens, pos0, mode, commit, inject_skip)?;
    loop {
        if let ForwardStep::Done(greedy) =
            step_forward_batch(model, out_logits.as_deref_mut(), u64::MAX)?
        {
            *out_greedy = greedy;
            return Ok(());
        }
    }
}
