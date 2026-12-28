use crate::cpu;
use crate::nvgpu_exec;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_llm::{ParallelRunner, Qwen4ExpModel};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    qwen4_qsa_sparse_params, write_qwen4_invalid_batch_err_into,
};
use cranos_runtime::vram_layout::ResumableBatchState;

use super::super::config::{BatchLogitsMode, CFG_MOE_SPEC_BUDGET, ForwardStep, eff_cpu_runner};
use super::super::kernels::MAX_BATCH;
use super::super::state::{
    ACTIVE_Q4, BatchSubStage, Qwen4BatchJob, abort_active_batch, request_reset_state,
    step_reset_state_inner,
};
use super::fence::StepBudget;
use super::{layers, prepare, tail};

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

/// Begins a resumable, frame-budgeted GPU forward batch (`1..=8` tokens).
///
/// Advances via [`step_forward_batch`] so Core 0 returns to the main desktop loop between layer
/// windows and hardware fences (keeping `/desktop/pause` within frame budget while Venus clients,
/// input, thermal checks, and cancellation stay responsive).
pub fn begin_forward_batch(
    model: &Qwen4ExpModel<'_>,
    tokens: &[u32],
    pos0: usize,
    mode: BatchLogitsMode,
    commit: bool,
    inject_skip: usize,
) -> Result<(), String> {
    let b_tok = tokens.len();
    if b_tok == 0 || b_tok > MAX_BATCH {
        let mut err = String::with_capacity(32);
        write_qwen4_invalid_batch_err_into(&mut err, b_tok);
        return Err(err);
    }
    let _ = abort_active_batch();
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if pos0 + b_tok > g.max_seq_len {
        return Err(String::from("GPU KV cache context limit reached"));
    }

    let t_emb = cpu::now_nanos();
    let dim = g.embed_dim;
    let has_ple = model.config.ple_layer.is_some();
    let mut tok_buf = [0u32; MAX_BATCH];
    tok_buf[..b_tok].copy_from_slice(tokens);
    g.token_history.truncate(pos0);
    for (t, &tok) in tokens.iter().enumerate() {
        model.lookup_token_embd(tok, &mut g.cur_host[t * dim..(t + 1) * dim]);
        if has_ple {
            model.lookup_ple_embd(
                &g.token_history,
                tok,
                &mut g.moe_host[t * dim..(t + 1) * dim],
            );
        }
        g.token_history.push(tok);
    }
    g.emb_sys.write_f32_slice(0, &g.cur_host[..b_tok * dim])?;
    g.emb_sys.flush(0, b_tok * dim * 4);
    if has_ple {
        g.ple_sys.write_f32_slice(0, &g.moe_host[..b_tok * dim])?;
        g.ple_sys.flush(0, b_tok * dim * 4);
    }
    g.cache.begin_step();

    let hpos_start = g.ple_hist_pos;
    let qsa = qwen4_qsa_sparse_params(b_tok, pos0, g.idx_kpool, g.idx_top_k);
    let n_pool_max = qsa.n_pool_max;
    let any_sparse = qsa.any_sparse;

    let emb_ns = cpu::now_nanos().saturating_sub(t_emb);
    g.prof.emb_ns += emb_ns;
    g.prof.tokens += b_tok as u64;
    g.prof.batches += 1;
    if any_sparse {
        g.prof.sparse_tokens += b_tok as u64;
    }

    let head = mode.head_mode();
    let spec_budget = if !commit && b_tok > 1 {
        CFG_MOE_SPEC_BUDGET.load(Ordering::Relaxed)
    } else {
        0
    };

    g.active_batch = Some(Qwen4BatchJob {
        tokens: tok_buf,
        b_tok,
        pos0,
        mode,
        commit,
        inject_skip,
        head,
        has_ple,
        hpos_start,
        any_sparse,
        n_pool_max,
        spec_budget,
        work_ns: emb_ns,
        progress: ResumableBatchState::new(g.n_layers, commit),
        sub: BatchSubStage::Idle,
        g_slot: 0,
        qmd_prof: false,
        gv: 0,
        gsys: None,
        msys: None,
        tail_first_add: 0,
        tail_first_skip: 0,
        tail_last_slot: 0,
        n_handoffs: g.n_layers,
        prev_had_cpu_miss: false,
        layer_added: [false; 48],
    });
    Ok(())
}

/// Advances the active resumable GPU forward batch for up to `budget_ns` nanoseconds, releasing
/// `nvgpu_exec::with_compute` cleanly on yield so Core 0 services desktop frames and Venus work.
pub fn step_forward_batch(
    model: &Qwen4ExpModel<'_>,
    mut out_logits: Option<&mut [f32]>,
    budget_ns: u64,
) -> Result<ForwardStep, String> {
    let cpu_runner = eff_cpu_runner();
    let runner: &dyn ParallelRunner = &cpu_runner;
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    let mut job = g
        .active_batch
        .take()
        .ok_or_else(|| String::from("no active GPU qwen4exp batch"))?;
    let tick_t0 = cpu::now_nanos();
    let budget = StepBudget { tick_t0, budget_ns };

    let step_res = nvgpu_exec::with_compute(|st| {
        if !g.poll_draining_fences(st, tick_t0, budget_ns)? {
            return Ok(ForwardStep::Pending);
        }
        if let Some(mut reset) = g.pending_reset.take() {
            match step_reset_state_inner(g, st, &mut reset, tick_t0, budget_ns) {
                Ok(true) => {}
                Ok(false) => {
                    g.pending_reset = Some(reset);
                    return Ok(ForwardStep::Pending);
                }
                Err(e) => {
                    if !nvgpu_exec::is_shared_compute_lost() {
                        g.pending_reset = Some(reset);
                    }
                    return Err(e);
                }
            }
        }

        if !prepare::step_prepare_graph(g, st, &mut job, budget)? {
            return Ok(ForwardStep::Pending);
        }
        if !layers::step_layers(g, st, model, runner, &mut job, budget)? {
            return Ok(ForwardStep::Pending);
        }
        tail::step_tail(g, st, model, runner, &mut job, &mut out_logits, budget)
    });

    job.work_ns = job
        .work_ns
        .saturating_add(cpu::now_nanos().saturating_sub(tick_t0));
    match step_res {
        Ok(ForwardStep::Pending) => {
            g.active_batch = Some(job);
            Ok(ForwardStep::Pending)
        }
        Ok(ForwardStep::Done(greedy)) => {
            crate::vram_arbiter::record_inference_chunk(job.b_tok, job.work_ns / 1_000);
            Ok(ForwardStep::Done(greedy))
        }
        Err(err) => {
            if let BatchSubStage::BuildingGraph(gb) =
                core::mem::replace(&mut job.sub, BatchSubStage::Idle)
            {
                let copy = g.cancel_graph_build(*gb);
                g.record_draining_fences(None, copy);
            } else {
                let (comp, copy) = job.sub.draining_fences();
                g.record_draining_fences(comp, copy);
            }
            if job.progress.abort().requires_gpu_state_reset
                && !nvgpu_exec::is_shared_compute_lost()
            {
                request_reset_state();
            } else {
                g.token_history.truncate(job.pos0);
                if !job.commit {
                    g.pending_btok = 0;
                }
            }
            Err(err)
        }
    }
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
