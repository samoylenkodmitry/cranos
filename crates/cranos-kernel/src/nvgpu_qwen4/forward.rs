use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{self, ComputeState};
use crate::{cpu, kprintln, nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};
use cranos_llm::{ParallelRunner, Qwen4ExpModel};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    qwen4_moe_launch_grid, qwen4_qsa_sparse_params, write_qwen4_invalid_batch_err_into,
    write_qwen4_invalid_commit_err_into,
};
use cranos_runtime::vram_layout::{ResumableBatchPhase, ResumableBatchState};

use super::config::{
    BatchLogitsMode, CFG_DFLASH_DRAFT_MAX, CFG_DFLASH_P_MIN_X100, CFG_MOE_SPEC_BUDGET,
    CFG_MTP_DRAFT_MAX, CFG_QMD_PROF, ForwardStep, eff_cpu_runner,
};
use super::kernels::{
    CBUF_GRID_X_OFF, MAX_BATCH, MTP_HEAD_SLOT, Q4Kernels, QMD_GRID_X_OFF, QMD_REL0_PAYLOAD_OFF,
    SLOT_STRIDE, push_mm_dense_qmd,
};
use super::state::{
    ACTIVE_Q4, ActAddrs, MixerGpu, Qwen4BatchJob, abort_active_batch, apply_shared_vram_budget,
    request_reset_state, step_reset_state_inner,
};
use super::vram::{ChainBuilder, set_slot_grid_x, wr32, wr64, wrf32};

#[inline]
pub(crate) fn record_patch(
    copies: &mut Vec<(u64, u64, usize)>,
    vram_base: u64,
    sys: &GpuSysBuf,
    off: usize,
    len: usize,
) {
    sys.flush(off, len);
    copies.push((vram_base + off as u64, sys.gpu_va() + off as u64, len));
}

#[allow(clippy::too_many_arguments)]
fn project_mtp_argmax(
    st: &mut ComputeState,
    a: &ActAddrs,
    q4k: &Q4Kernels,
    embed_dim: usize,
    vocab_size: usize,
    commit_vram_va: u64,
    commit_sys: &GpuSysBuf,
    commit_cap: usize,
    moe_out_sys: &GpuSysBuf,
    argmax_sys: &GpuSysBuf,
    cur: &[f32],
    head_built: &mut bool,
) -> Result<u32, String> {
    moe_out_sys.write_f32_slice(0, &cur[..embed_dim])?;
    moe_out_sys.flush(0, embed_dim * 4);
    let base_off = MTP_HEAD_SLOT * SLOT_STRIDE;
    let hv = commit_vram_va + base_off as u64;
    let hsys = commit_sys.slice(base_off, (commit_cap - MTP_HEAD_SLOT) * SLOT_STRIDE);
    let (sva, sem_t) = st.next_compute_sem();
    if !*head_built {
        let mut cb = ChainBuilder::new(hv, &hsys, commit_cap - MTP_HEAD_SLOT);
        let dim = embed_dim as u32;
        let nblk = dim / 32;
        let mut qp = [0u8; 36];
        wr64(&mut qp, 0, a.moe_out_sys_va);
        wr64(&mut qp, 8, a.act_qs);
        wr64(&mut qp, 16, a.act_ds);
        wr64(&mut qp, 24, if a.lm_head.is_q4 { a.act_dsum } else { 0 });
        wr32(&mut qp, 32, nblk);
        cb.push(
            &qk2::K_Q4_QUANT_Q8_0_ROWS,
            q4k.quant_q8_rows,
            nblk.div_ceil(4),
            128,
            &qp,
        );
        push_mm_dense_qmd(
            &mut cb,
            q4k.mm,
            a.lm_head,
            a.act_qs,
            a.act_ds,
            a.act_dsum,
            a.logits,
            vocab_size as u32,
            dim,
            1,
        );
        let mut amp = [0u8; 24];
        wr64(&mut amp, 0, a.logits);
        wr64(&mut amp, 8, a.argmax_sys_va);
        wr32(&mut amp, 16, vocab_size as u32);
        wr32(&mut amp, 20, 1);
        let last = cb.push(&qkb::K_Q4_ARGMAX_F32_B, q4k.argmax_b, 1, 256, &amp);
        cb.check()?;
        hsys.patch_qmd(last * SLOT_STRIDE, |q| {
            q.set_release0(sva, sem_t);
        })?;
        let bytes = cb.count * SLOT_STRIDE;
        hsys.flush(0, bytes);
        st.dma_copy_sync(hv, hsys.gpu_va(), bytes)?;
        *head_built = true;
    } else {
        let rel_off = 2 * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        hsys.write_u32(rel_off, sem_t)?;
        hsys.flush(rel_off, 4);
        st.dma_copy_sync(hv + rel_off as u64, hsys.gpu_va() + rel_off as u64, 4)?;
    }
    st.submit_qmd_chain_sync(hv, sem_t, 4000, "q4_mtp_head")?;
    argmax_sys.read_u32(0)
}

/// Runs the companion DFlash2 GPU block-diffusion drafter (or built-in `blk.40` MTP fallback)
/// to propose `0..=max_draft` tokens.
pub fn draft_tokens(
    model: &Qwen4ExpModel<'_>,
    anchor_tok: u32,
    pos0: usize,
    max_draft: usize,
    out_tokens: &mut Vec<u32>,
) -> Result<(), String> {
    out_tokens.clear();
    if max_draft == 0 {
        return Ok(());
    }
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if g.dflash_ready() {
        let df = g.dflash.as_mut().unwrap();
        let cfg_max = CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed);
        let n_draft = max_draft.min(cfg_max).min(df.max_draft);
        if n_draft == 0 {
            return Ok(());
        }
        let p_min = (CFG_DFLASH_P_MIN_X100.load(Ordering::Relaxed) as f32) * 0.01;
        return nvgpu_exec::with_compute(|st| {
            df.draft(st, model, anchor_tok, pos0, n_draft, p_min, out_tokens)
        });
    }
    if !g.mtp_ready() {
        return Ok(());
    }
    let n_draft = max_draft.min(CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed));
    if n_draft == 0 || pos0 + n_draft >= g.max_seq_len {
        return Ok(());
    }
    let runner = eff_cpu_runner();
    let mtp = g.mtp.as_mut().unwrap();
    mtp.flush_sync(model, &runner)?;
    if !mtp.has_prev || mtp.pos + 1 != pos0 {
        return Ok(());
    }
    let t0 = cpu::now_nanos();
    let a = &g.a;
    let q4k = &g.q4k;
    let dim = g.embed_dim;
    let vocab = g.vocab_size;
    let cv = g.commit_vram_va;
    let csys = &g.commit_sys;
    let ccap = g.commit_cap;
    let moe_sys = &g.moe_out_sys;
    let arg_sys = &g.argmax_sys;
    nvgpu_exec::with_compute(|st| {
        model
            .mtp_step_hidden(
                anchor_tok,
                &mtp.h_prev,
                mtp.pos,
                &mut mtp.state,
                &runner,
                Some(&mut mtp.cur),
            )
            .map_err(String::from)?;
        mtp.pos += 1;
        mtp.has_prev = false;
        let first_tok = project_mtp_argmax(
            st,
            a,
            q4k,
            dim,
            vocab,
            cv,
            csys,
            ccap,
            moe_sys,
            arg_sys,
            &mtp.cur,
            &mut mtp.head_built,
        )?;
        out_tokens.push(first_tok);
        if n_draft > 1 {
            mtp.saved_acc.copy_from_slice(mtp.state.idx_pool_acc());
            mtp.h_tmp.copy_from_slice(mtp.state.res_hc());
            let mut cur_tok = first_tok;
            for s in 1..n_draft {
                model
                    .mtp_step_hidden(
                        cur_tok,
                        &mtp.h_tmp,
                        mtp.pos + (s - 1),
                        &mut mtp.state,
                        &runner,
                        Some(&mut mtp.cur),
                    )
                    .map_err(String::from)?;
                cur_tok = project_mtp_argmax(
                    st,
                    a,
                    q4k,
                    dim,
                    vocab,
                    cv,
                    csys,
                    ccap,
                    moe_sys,
                    arg_sys,
                    &mtp.cur,
                    &mut mtp.head_built,
                )?;
                out_tokens.push(cur_tok);
                mtp.h_tmp.copy_from_slice(mtp.state.res_hc());
            }
            mtp.state.restore_idx_pool_acc(&mtp.saved_acc);
        }
        Ok(())
    })?;
    mtp.draft_calls += 1;
    mtp.draft_ns += cpu::now_nanos().saturating_sub(t0);
    Ok(())
}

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
///   [`crate::vram_arbiter::plan_inference_chunk`] so active compositor frames stay within the
///   configured frame deadline (`<= 8 ms` by default) while Core 0 services input, audio, thermal
///   sensors, and Venus frames between chunks.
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
        let plan = crate::vram_arbiter::plan_inference_chunk(rem.min(MAX_BATCH));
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
/// windows (keeping `/desktop/pause` within frame budget while Venus clients, input, thermal
/// checks, and cancellation stay responsive).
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
    let dim = g.embed_dim;
    let b_tok = job.b_tok;
    let pos0 = job.pos0;
    let pos0_u32 = pos0 as u32;
    let commit = job.commit;
    let bt_u = b_tok as u32;

    let step_res = nvgpu_exec::with_compute(|st| {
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
        if matches!(job.progress.phase(), ResumableBatchPhase::PrepareGraph) {
            let t_patch = cpu::now_nanos();
            if st.is_shared_card() {
                let vc = crate::gpu_bridge::active_venus_client_count();
                if vc != g.last_venus_clients {
                    apply_shared_vram_budget(g, st, vc);
                }
            }
            let qmd_prof = CFG_QMD_PROF.load(Ordering::Relaxed);
            let g_slot = g.select_graph(st, b_tok, commit, job.head, qmd_prof)?;
            if qmd_prof {
                g.ts_sys.zero(0, g.ts_cap * 16)?;
                g.ts_sys.flush(0, g.ts_cap * 16);
            }

            let (gv, gsys, msys, tail_first_add, tail_first_skip, tail_last_slot, n_handoffs) = {
                let cg = &mut g.graphs[g_slot];
                let gv = cg.vram_va;
                let gsys = cg.sys.clone();
                let pc = &mut g.patch_copies;
                pc.clear();

                if let Some(off) = cg.ple_hpos_off {
                    gsys.write_u32(off, job.hpos_start as u32)?;
                    record_patch(pc, gv, &gsys, off, 4);
                }

                let qsa = qwen4_qsa_sparse_params(b_tok, pos0, g.idx_kpool, g.idx_top_k);
                let use_sk = qsa.use_sk;
                let flip_sparse = job.any_sparse != cg.qsa_sparse_armed;
                let flip_sk = use_sk != cg.qsa_sk_armed;
                let sc_gx = qsa.sc_gx;
                for qp in &cg.qsa_patches {
                    let sel_va = if job.any_sparse { g.a.idx_sel } else { 0 };
                    let (sel_off, pos_off) = if use_sk && qp.sk_part_slot.is_some() {
                        (qp.sk_sel_off, qp.sk_pos_off)
                    } else {
                        (qp.attn_sel_off, qp.attn_pos_off)
                    };
                    gsys.write_u32(qp.idx_pos_off, pos0_u32)?;
                    gsys.write_u32(qp.norm_pos_off, pos0_u32)?;
                    gsys.write_u64(sel_off, sel_va)?;
                    gsys.write_u32(pos_off, pos0_u32)?;
                    record_patch(pc, gv, &gsys, qp.idx_pos_off, 4);
                    record_patch(pc, gv, &gsys, qp.norm_pos_off, 4);
                    record_patch(pc, gv, &gsys, sel_off, 8);
                    record_patch(pc, gv, &gsys, pos_off, 4);

                    if job.any_sparse {
                        let sc_base = qp.idx_sc_slot * SLOT_STRIDE;
                        set_slot_grid_x(&gsys, sc_base, sc_gx)?;
                        gsys.write_u32(qp.idx_sc_pos_off, pos0_u32)?;
                        gsys.write_u32(qp.idx_sc_pos_off + 4, job.n_pool_max as u32)?;
                        gsys.write_u32(qp.idx_top_pos_off, pos0_u32)?;
                        record_patch(pc, gv, &gsys, sc_base + QMD_GRID_X_OFF, 4);
                        record_patch(pc, gv, &gsys, sc_base + CBUF_GRID_X_OFF, 4);
                        record_patch(pc, gv, &gsys, qp.idx_sc_pos_off, 8);
                        record_patch(pc, gv, &gsys, qp.idx_top_pos_off, 4);
                    }
                    if flip_sparse || flip_sk {
                        let attn_entry = if use_sk {
                            qp.sk_part_slot.unwrap_or(qp.attn_slot)
                        } else {
                            qp.attn_slot
                        };
                        let nr_off = qp.norm_rope_slot * SLOT_STRIDE;
                        let nr_target = if job.any_sparse {
                            qp.idx_q_slot
                        } else {
                            attn_entry
                        };
                        let nr_va = gv + (nr_target * SLOT_STRIDE) as u64;
                        gsys.patch_qmd(nr_off, |q| q.set_dependent(nr_va))?;
                        record_patch(pc, gv, &gsys, nr_off, 256);
                        if flip_sk && qp.sk_part_slot.is_some() {
                            let top_off = qp.idx_top_slot * SLOT_STRIDE;
                            let att_va = gv + (attn_entry * SLOT_STRIDE) as u64;
                            gsys.patch_qmd(top_off, |q| q.set_dependent(att_va))?;
                            record_patch(pc, gv, &gsys, top_off, 256);
                        }
                    }
                }
                cg.qsa_sparse_armed = job.any_sparse;
                cg.qsa_sk_armed = use_sk;
                (
                    gv,
                    gsys,
                    cg.moe_sys.clone(),
                    cg.tail_first_add,
                    cg.tail_first_skip,
                    cg.tail_last_slot,
                    cg.handoffs.len(),
                )
            };

            if !g.patch_copies.is_empty() {
                st.dma_copy_batch_sync(&g.patch_copies)?;
            }
            g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch);

            job.g_slot = g_slot;
            job.qmd_prof = qmd_prof;
            job.gv = gv;
            job.gsys = Some(gsys);
            job.msys = Some(msys);
            job.tail_first_add = tail_first_add;
            job.tail_first_skip = tail_first_skip;
            job.tail_last_slot = tail_last_slot;
            job.n_handoffs = n_handoffs;
            job.progress = ResumableBatchState::new(n_handoffs, commit);
            job.progress.finish_prepare();
            if job
                .progress
                .should_yield_after_unit(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
            {
                return Ok(ForwardStep::Pending);
            }
        }

        let gv = job.gv;
        let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
        let msys = job.msys.as_ref().expect("q4 batch msys missing");
        let n_handoffs = job.n_handoffs;
        let layer_pump_interval_ns = crate::vram_arbiter::chunk_deadline_us().saturating_mul(1_000);
        let mut last_pump_ns = cpu::now_nanos();

        while let ResumableBatchPhase::Layers {
            next_layer,
            total_layers,
        } = job.progress.phase()
        {
            let max_win = if budget_ns == u64::MAX { 48 } else { 8 };
            let win = job.progress.next_layer_window(budget_ns, max_win);
            let lo = next_layer;
            let hi = (lo + win).min(total_layers);
            let win_t0 = cpu::now_nanos();

            // Allocate and patch semaphore targets ONLY for the `lo..hi` window we submit before
            // releasing `with_compute`, keeping compute semaphore order invariant across yields.
            let t_sem_patch = cpu::now_nanos();
            let mut pre_targets = [0u32; 48];
            let mut sh_targets = [0u32; 48];
            g.patch_copies.clear();
            for i in lo..hi {
                let h = &g.graphs[job.g_slot].handoffs[i];
                let (_, pt) = st.next_compute_sem();
                pre_targets[i - lo] = pt;
                let poff = h.pre_last * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                gsys.write_u32(poff, pt)?;
                record_patch(&mut g.patch_copies, gv, gsys, poff, 4);

                let (_, shtt) = st.next_compute_sem();
                sh_targets[i - lo] = shtt;
                if !h.has_gpu_cache {
                    let soff = h.shexp_last_nocache * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                    gsys.write_u32(soff, shtt)?;
                    record_patch(&mut g.patch_copies, gv, gsys, soff, 4);
                }
            }
            if !g.patch_copies.is_empty() {
                st.dma_copy_batch_sync(&g.patch_copies)?;
            }
            g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_sem_patch);

            for i in lo..hi {
                let h = &g.graphs[job.g_slot].handoffs[i];
                let h_layer_idx = h.layer_idx;
                let h_has_gpu_cache = h.has_gpu_cache;
                let h_merged_gu = h.merged_gu;
                let h_g_cta = h.g_cta;
                let h_u_cta = h.u_cta;
                let h_d_cta = h.d_cta;
                let h_pre_first_add = h.pre_first_add;
                let h_pre_first_skip = h.pre_first_skip;
                let h_shexp_first = h.shexp_first;
                job.layer_added[i] = job.prev_had_cpu_miss;
                let t0 = cpu::now_nanos();
                let entry_slot = if job.prev_had_cpu_miss {
                    h_pre_first_add
                } else {
                    h_pre_first_skip
                };
                if let Err(err) = st.submit_qmd_chain_sync(
                    gv + (entry_slot * SLOT_STRIDE) as u64,
                    pre_targets[i - lo],
                    4000,
                    "q4_pre_b",
                ) {
                    kprintln!(
                        "[nvgpu-qwen4] fault context: stage=q4_pre_b layer={i}/{n_handoffs} b_tok={b_tok} pos0={pos0} commit={commit} prev_miss={} entry={entry_slot} gv={gv:#x} gsys={:#x} msys={:#x} emb_sys={:#x} res_hc={:#x} state={:#x} rope={:#x} sem={:#x} init_prog={:#x} card=({})",
                        job.prev_had_cpu_miss,
                        gsys.gpu_va(),
                        msys.gpu_va(),
                        g.a.emb_sys_va,
                        g.a.res_hc,
                        g.state_slab_va,
                        g.a.rope_cos,
                        g.sem_va,
                        g.q4k.init_hc_b,
                        st.debug_va_summary(),
                    );
                    return Err(err);
                }
                let t1 = cpu::now_nanos();
                g.prof.gpu_pre_ns += t1.saturating_sub(t0);

                let mut top_idx_buf = [0u32; MAX_BATCH * 8];
                let mut top_w_buf = [0.0f32; MAX_BATCH * 8];
                let idx_bytes = unsafe {
                    core::slice::from_raw_parts_mut(
                        top_idx_buf.as_mut_ptr() as *mut u8,
                        b_tok * 8 * 4,
                    )
                };
                g.top_idx_sys.read_bytes(0, idx_bytes)?;
                g.top_w_sys.read_f32_slice(0, &mut top_w_buf[..b_tok * 8])?;

                let cache = &mut g.cache;
                let plan = g.moe_dispatch.plan_layer(
                    b_tok,
                    &top_idx_buf[..b_tok * 8],
                    &top_w_buf[..b_tok * 8],
                    job.spec_budget,
                    h_has_gpu_cache,
                    h_merged_gu,
                    |eid, weight| {
                        if h_has_gpu_cache {
                            cache.lookup(st, h_layer_idx, eid, weight)
                        } else {
                            cache.stats.misses += 1;
                            None
                        }
                    },
                );
                let hit_cnt = plan.hit_cnt;
                let miss_cnt = plan.miss_cnt;

                if h_has_gpu_cache {
                    let desc = g.moe_dispatch.exp_desc();
                    for &(off, len) in &plan.write_ranges[..plan.write_range_cnt] {
                        g.exp_desc_sys.write_bytes(off, &desc[off..off + len])?;
                    }
                    g.exp_desc_sys.flush(plan.flush_off, plan.flush_len);
                    let grid = qwen4_moe_launch_grid(
                        hit_cnt,
                        bt_u,
                        h_g_cta,
                        h_u_cta,
                        h_d_cta,
                        g.a.moe_gate,
                        h_merged_gu,
                    );
                    let moff = h_layer_idx * 4 * SLOT_STRIDE;
                    if h_merged_gu {
                        set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
                        let silu_off = moff + SLOT_STRIDE;
                        set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
                        msys.write_u64(silu_off + 256 + 0x160 + 8, grid.merged_up_va)?;
                        msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
                        let dn_off = moff + 2 * SLOT_STRIDE;
                        set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
                        msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, sh_targets[i - lo])?;
                        msys.flush(moff, 3 * SLOT_STRIDE);
                    } else {
                        set_slot_grid_x(msys, moff, grid.gate_grid_x)?;
                        set_slot_grid_x(msys, moff + SLOT_STRIDE, grid.up_grid_x)?;
                        let silu_off = moff + 2 * SLOT_STRIDE;
                        set_slot_grid_x(msys, silu_off, grid.silu_grid_x)?;
                        msys.write_u32(silu_off + 256 + 0x160 + 48, grid.launch_e)?;
                        let dn_off = moff + 3 * SLOT_STRIDE;
                        set_slot_grid_x(msys, dn_off, grid.down_grid_x)?;
                        msys.write_u32(dn_off + QMD_REL0_PAYLOAD_OFF, sh_targets[i - lo])?;
                        msys.flush(moff, 4 * SLOT_STRIDE);
                    }
                }

                // Launch GPU shared expert + exact `hit_cnt` cached routed experts ASYNC!
                st.submit_qmd_chain_async(gv + (h_shexp_first * SLOT_STRIDE) as u64)?;

                g.prof.total_layers += 1;
                let t2 = cpu::now_nanos();
                if miss_cnt > 0 {
                    if !g.logged_cpu_workers {
                        g.logged_cpu_workers = true;
                        let req = runner.worker_count();
                        let snap = crate::smp::parallel_worker_snapshot();
                        let pwr = crate::power::snapshot();
                        let actual = AtomicUsize::new(0);
                        runner.run_parallel(&|wid, total| {
                            if wid == 0 {
                                actual.store(total, Ordering::Relaxed);
                            }
                        });
                        kprintln!(
                            "[nvgpu-qwen4] cpu miss worker pool: requested={} unreserved={} actual={} phys={} reserved_mask={:#x} cpu_c={} cpu_mhz={} b_tok={} miss_cnt={}",
                            req,
                            snap.unreserved_cores,
                            actual.load(Ordering::Relaxed),
                            snap.phys_cores,
                            snap.reserved_mask,
                            pwr.temp_c.unwrap_or(0),
                            pwr.pstate_mhz,
                            b_tok,
                            miss_cnt,
                        );
                    }
                    let n_elem = b_tok * dim;
                    g.cur_sys.read_f32_slice(0, &mut g.cur_host[..n_elem])?;
                    let miss_eids = g.moe_dispatch.miss_eids(miss_cnt);
                    if b_tok == 1 {
                        model.eval_routed_experts(
                            h_layer_idx,
                            &g.cur_host[..dim],
                            miss_eids,
                            g.moe_dispatch.miss_weights_b1(miss_cnt),
                            &mut g.moe_host[..dim],
                            runner,
                            &mut g.moe_scratch,
                        );
                    } else {
                        g.moe_host[..n_elem].fill(0.0);
                        model.eval_routed_experts_grouped(
                            h_layer_idx,
                            &g.cur_host[..n_elem],
                            b_tok,
                            miss_eids,
                            g.moe_dispatch.miss_masks(miss_cnt),
                            g.moe_dispatch.miss_weights(miss_cnt),
                            &mut g.moe_host[..n_elem],
                            runner,
                            &mut g.grouped_scratch,
                        );
                    }
                    g.moe_out_sys.write_f32_slice(0, &g.moe_host[..n_elem])?;
                    g.moe_out_sys.flush(0, n_elem * 4);
                    g.cache
                        .maybe_promote_missed(st, h_layer_idx, miss_eids, b_tok);
                    job.prev_had_cpu_miss = true;
                } else {
                    g.prof.gpu_only_layers += 1;
                    job.prev_had_cpu_miss = false;
                }
                let t3 = cpu::now_nanos();
                g.prof.overlap_cpu_ns += t3.saturating_sub(t2);

                if let Err(err) = st.wait_compute_sem(sh_targets[i - lo], 4000, "q4_shexp_moe_b") {
                    kprintln!(
                        "[nvgpu-qwen4] fault context: stage=q4_shexp_moe_b layer={i}/{n_handoffs} b_tok={b_tok} pos0={pos0} commit={commit} hit_cnt={hit_cnt} miss_cnt={miss_cnt} gv={gv:#x} msys={:#x} exp_desc={:#x} sem={:#x} card=({})",
                        msys.gpu_va(),
                        g.a.slot_g_sys_va,
                        g.sem_va,
                        st.debug_va_summary(),
                    );
                    return Err(err);
                }
                let now_layer = cpu::now_nanos();
                g.prof.overlap_wait_ns += now_layer.saturating_sub(t3);
                if budget_ns == u64::MAX
                    && i + 1 < n_handoffs
                    && now_layer.saturating_sub(last_pump_ns) >= layer_pump_interval_ns
                {
                    last_pump_ns = now_layer;
                    crate::fb::pump_live_without_net();
                }
            }

            job.progress
                .record_layers_done(hi - lo, cpu::now_nanos().saturating_sub(win_t0));
            if job
                .progress
                .should_yield_after_unit(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
            {
                return Ok(ForwardStep::Pending);
            }
        }

        let t_tail_patch = cpu::now_nanos();
        let (_, tail_target) = st.next_compute_sem();
        let toff = job.tail_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
        gsys.write_u32(toff, tail_target)?;
        gsys.flush(toff, 4);
        st.dma_copy_sync(gv + toff as u64, gsys.gpu_va() + toff as u64, 4)?;
        g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_tail_patch);

        let t_tail = cpu::now_nanos();
        let tail_entry = if job.prev_had_cpu_miss {
            job.tail_first_add
        } else {
            job.tail_first_skip
        };
        if let Err(err) = st.submit_qmd_chain_sync(
            gv + (tail_entry * SLOT_STRIDE) as u64,
            tail_target,
            4000,
            "q4_tail_b",
        ) {
            kprintln!(
                "[nvgpu-qwen4] fault context: stage=q4_tail_b b_tok={b_tok} pos0={pos0} commit={commit} prev_miss={} entry={tail_entry} gv={gv:#x} logits={:#x} argmax={:#x} sem={:#x} card=({})",
                job.prev_had_cpu_miss,
                g.a.logits,
                g.a.argmax_sys_va,
                g.sem_va,
                st.debug_va_summary(),
            );
            return Err(err);
        }
        g.prof.tail_ns += cpu::now_nanos().saturating_sub(t_tail);
        if job.qmd_prof {
            g.record_qmd_prof(
                job.g_slot,
                &job.layer_added[..n_handoffs],
                job.prev_had_cpu_miss,
                b_tok,
            );
        }

        if commit {
            if job.has_ple {
                g.ple_hist_pos = (job.hpos_start + b_tok) % 9;
            }
            g.pending_btok = 0;
        } else {
            g.pending_pos0 = pos0;
            g.pending_hpos = job.hpos_start;
            g.pending_btok = b_tok;
        }

        if commit
            && job.inject_skip < b_tok
            && let Some(df) = g.dflash.as_mut()
        {
            let n_inj = b_tok - job.inject_skip;
            let tap_src = g.a.tap_va + (job.inject_skip * 5 * dim * 4) as u64;
            df.inject(st, tap_src, pos0 + job.inject_skip, n_inj)?;
        }
        if g.mtp_ready()
            && let Some(mtp) = g.mtp.as_mut()
        {
            let n_floats = b_tok * g.hc_dim;
            let bytes = unsafe {
                core::slice::from_raw_parts_mut(mtp.pending_h.as_mut_ptr() as *mut u8, n_floats * 4)
            };
            st.download_bytes_from_vram(g.a.res_hc, bytes)?;
            if commit {
                if pos0 == 0 {
                    mtp.reset();
                } else {
                    mtp.flush_sync(model, runner)?;
                }
                if mtp.pos + usize::from(mtp.has_prev) == pos0 {
                    mtp.observe_pending(model, &job.tokens[..b_tok], b_tok, runner)?;
                }
            } else {
                mtp.pending_toks[..b_tok].copy_from_slice(&job.tokens[..b_tok]);
                mtp.pending_btok = b_tok;
            }
        }

        let mut out_greedy = [0u32; MAX_BATCH];
        match job.mode {
            BatchLogitsMode::None => {}
            BatchLogitsMode::Last => {
                out_greedy[0] = g.argmax_sys.read_u32(0)?;
                if let Some(dst) = out_logits.take() {
                    let n = dst.len().min(g.vocab_size);
                    let bytes = unsafe {
                        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4)
                    };
                    st.download_bytes_from_vram(g.a.logits, bytes)?;
                }
            }
            BatchLogitsMode::AllGreedy => {
                for (t, slot) in out_greedy.iter_mut().enumerate().take(b_tok) {
                    *slot = g.argmax_sys.read_u32(t * 4)?;
                }
            }
            BatchLogitsMode::AllLogits => {
                for (t, slot) in out_greedy.iter_mut().enumerate().take(b_tok) {
                    *slot = g.argmax_sys.read_u32(t * 4)?;
                }
                if let Some(dst) = out_logits.take() {
                    let n = dst.len().min(b_tok * g.vocab_size);
                    let bytes = unsafe {
                        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4)
                    };
                    st.download_bytes_from_vram(g.a.logits, bytes)?;
                }
            }
        }
        job.progress.finish_tail();
        Ok(ForwardStep::Done(out_greedy))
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

/// Zero-copy selective state commit after a read-only speculative verification batch (`commit = false`).
/// Commits exactly `k_acc` (`1..=pending_btok`) tokens into PLE history, all 30 DeltaNet conv+SSM
/// states (`p_out == 0` fast commit mode), all 10 QSA indexer accumulators, and DFlash2's ring KV.
pub fn commit_batch(k_acc: usize) -> Result<(), String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if k_acc == 0 || k_acc > g.pending_btok {
        let mut err = String::with_capacity(48);
        write_qwen4_invalid_commit_err_into(&mut err, k_acc, g.pending_btok);
        return Err(err);
    }
    let t0 = cpu::now_nanos();
    let k_u = k_acc as u32;
    let dim = g.embed_dim as u32;
    let cdim = g.ssm_conv_dim as u32;
    let zdim = g.ssm_d_inner as u32;
    let pos0 = g.pending_pos0;
    let hpos = g.pending_hpos;
    let eps = g.rms_eps;
    let q4k = g.q4k;
    let a = &g.a;

    nvgpu_exec::with_compute(|st| {
        let (sva, sem_t) = st.next_compute_sem();
        if !g.commit_built {
            g.commit_ple_hpos_off = None;
            g.commit_ku_offs.clear();
            g.commit_qsa_offs.clear();
            let mut cb = ChainBuilder::new(g.commit_vram_va, &g.commit_sys, MTP_HEAD_SLOT);
            for lg in &g.lgpus {
                if lg.ple.is_some() {
                    let mut pp = [0u8; 92];
                    wr64(&mut pp, 0, 0); // p_res == 0 -> fast commit-only tmp_norm -> hist!
                    wr64(&mut pp, 56, a.ple_hist);
                    wr64(&mut pp, 64, a.ple_tmp_norm);
                    wr32(&mut pp, 72, hpos as u32);
                    wr32(&mut pp, 76, dim);
                    wr32(&mut pp, 80, k_u);
                    wr32(&mut pp, 84, k_u);
                    wrf32(&mut pp, 88, eps);
                    let sl = cb.push(&qkb::K_Q4_PLE_GATE_CONV_ADD_B, q4k.ple_conv_b, 4, 256, &pp);
                    g.commit_ple_hpos_off = Some(cb.param_off(sl, 72));
                    g.commit_ku_offs.push(cb.param_off(sl, 80));
                }
                match &lg.mixer {
                    MixerGpu::DeltaNet {
                        dt,
                        a: sa,
                        cstate,
                        sstate,
                        save_qkvz,
                        save_conv,
                        save_ba,
                        ..
                    } => {
                        let mut cp = [0u8; 60];
                        wr64(&mut cp, 0, *save_qkvz);
                        wr64(&mut cp, 8, *cstate);
                        wr64(&mut cp, 16, 0);
                        wr64(&mut cp, 24, 0); // out_conv == 0 -> fast commit-only!
                        wr64(&mut cp, 32, 0);
                        wr32(&mut cp, 40, cdim);
                        wr32(&mut cp, 44, zdim);
                        wr32(&mut cp, 48, k_u);
                        wr32(&mut cp, 52, k_u);
                        wrf32(&mut cp, 56, eps);
                        let sl_c = cb.push(
                            &qkb::K_Q4_GDN_CONV_SILU_B,
                            q4k.gdn_conv_b,
                            cdim.div_ceil(128),
                            128,
                            &cp,
                        );
                        g.commit_ku_offs.push(cb.param_off(sl_c, 48));

                        let mut gp = [0u8; 92];
                        wr64(&mut gp, 0, *save_conv);
                        wr64(&mut gp, 8, 0);
                        wr64(&mut gp, 16, *save_ba);
                        wr64(&mut gp, 24, *dt);
                        wr64(&mut gp, 32, *sa);
                        wr64(&mut gp, 40, 0);
                        wr64(&mut gp, 48, *sstate);
                        wr64(&mut gp, 56, 0); // p_out == 0 -> fast commit-only!
                        wr64(&mut gp, 64, 0);
                        wr64(&mut gp, 72, 0);
                        wr32(&mut gp, 80, k_u);
                        wr32(&mut gp, 84, k_u);
                        wrf32(&mut gp, 88, eps);
                        let sl_g = cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);
                        g.commit_ku_offs.push(cb.param_off(sl_g, 80));
                    }
                    MixerGpu::Qsa {
                        ik_norm,
                        idx_acc,
                        idx_pool,
                        save_k,
                        ..
                    } => {
                        let mut ip = [0u8; 64];
                        wr64(&mut ip, 0, *save_k);
                        wr64(&mut ip, 8, *idx_acc);
                        wr64(&mut ip, 16, *idx_pool);
                        wr64(&mut ip, 24, *ik_norm);
                        wr64(&mut ip, 32, a.rope_cos);
                        wr64(&mut ip, 40, a.rope_sin);
                        wr32(&mut ip, 48, pos0 as u32);
                        wr32(&mut ip, 52, k_u);
                        wr32(&mut ip, 56, k_u);
                        wrf32(&mut ip, 60, eps);
                        let sl_i = cb.push(
                            &qkb::K_Q4_IDX_POOL_UPDATE_B,
                            q4k.idx_pool_upd_b,
                            1,
                            128,
                            &ip,
                        );
                        g.commit_qsa_offs.push(cb.param_off(sl_i, 48));
                    }
                }
            }
            cb.check()?;
            let last = cb.end_segment();
            g.commit_last_slot = last;
            g.commit_sys.patch_qmd(last * SLOT_STRIDE, |q| {
                q.set_release0(sva, sem_t);
            })?;
            let cbytes = cb.count * SLOT_STRIDE;
            g.commit_sys.flush(0, cbytes);
            st.dma_copy_sync(g.commit_vram_va, g.commit_sys.gpu_va(), cbytes)?;
            g.commit_built = true;
        } else {
            let cv = g.commit_vram_va;
            let csys = &g.commit_sys;
            let pc = &mut g.patch_copies;
            pc.clear();
            if let Some(off) = g.commit_ple_hpos_off {
                csys.write_u32(off, hpos as u32)?;
                record_patch(pc, cv, csys, off, 4);
            }
            for &off in &g.commit_ku_offs {
                csys.write_u32(off, k_u)?;
                csys.write_u32(off + 4, k_u)?;
                record_patch(pc, cv, csys, off, 8);
            }
            let pos_u = pos0 as u32;
            for &off in &g.commit_qsa_offs {
                csys.write_u32(off, pos_u)?;
                csys.write_u32(off + 4, k_u)?;
                csys.write_u32(off + 8, k_u)?;
                record_patch(pc, cv, csys, off, 12);
            }
            let soff = g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
            csys.write_u32(soff, sem_t)?;
            record_patch(pc, cv, csys, soff, 4);
            st.dma_copy_batch_sync(pc)?;
        }
        st.submit_qmd_chain_sync(g.commit_vram_va, sem_t, 4000, "q4_commit")?;

        if g.commit_ple_hpos_off.is_some() {
            g.ple_hist_pos = (hpos + k_acc) % 9;
        }
        g.token_history.truncate(pos0 + k_acc);
        g.pending_btok = 0;
        g.prof.commit_ns += cpu::now_nanos().saturating_sub(t0);

        if let Some(df) = g.dflash.as_mut() {
            df.inject(st, g.a.tap_va, pos0, k_acc)?;
        }
        if let Some(mtp) = g.mtp.as_mut()
            && mtp.pending_btok > 0
        {
            let n = k_acc.min(mtp.pending_btok);
            mtp.sync_toks.extend_from_slice(&mtp.pending_toks[..n]);
            mtp.sync_h
                .extend_from_slice(&mtp.pending_h[..n * mtp.hc_dim]);
            mtp.pending_btok = 0;
        }
        Ok(())
    })
}
