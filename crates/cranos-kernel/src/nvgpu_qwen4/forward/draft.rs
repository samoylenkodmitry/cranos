use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::{self, ComputeState};
use crate::{cpu, nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_llm::Qwen4ExpModel;

use super::super::config::{
    CFG_DFLASH_DRAFT_MAX, CFG_DFLASH_P_MIN_X100, CFG_MTP_DRAFT_MAX, eff_cpu_runner,
};
use super::super::kernels::{
    MTP_HEAD_SLOT, Q4Kernels, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE, push_mm_dense_qmd,
};
use super::super::state::{ACTIVE_Q4, ActAddrs};
use super::super::vram::{ChainBuilder, wr32, wr64};

/// Result of advancing a resumable DFlash2/MTP speculative draft job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftStep {
    Pending,
    Done,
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

/// Begins a resumable DFlash2 GPU draft (or built-in `blk.40` MTP fallback) bounded by
/// `budget_ns`, returning [`DraftStep::Pending`] when hardware fences exceed the pass budget.
pub fn begin_draft_tokens(
    model: &Qwen4ExpModel<'_>,
    anchor_tok: u32,
    pos0: usize,
    max_draft: usize,
    out_tokens: &mut Vec<u32>,
    budget_ns: u64,
) -> Result<DraftStep, String> {
    out_tokens.clear();
    if max_draft == 0 {
        return Ok(DraftStep::Done);
    }
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if let Some(prev) = g.active_draft.take() {
        let (comp, copy) = prev.draining_fences();
        g.record_draining_fences(comp, copy);
    }
    let tick_t0 = cpu::now_nanos();
    if g.dflash_ready() {
        let cfg_max = CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed);
        let max_df = g.dflash.as_ref().map_or(0, |d| d.max_draft);
        let n_draft = max_draft.min(cfg_max).min(max_df);
        if n_draft == 0 {
            return Ok(DraftStep::Done);
        }
        let p_min = (CFG_DFLASH_P_MIN_X100.load(Ordering::Relaxed) as f32) * 0.01;
        return nvgpu_exec::with_compute(|st| {
            if !g.poll_draining_fences(st, tick_t0, budget_ns)? {
                return Ok(DraftStep::Done);
            }
            let df = g.dflash.as_mut().unwrap();
            let Some(mut job) = df.begin_draft(st, model, anchor_tok, pos0, n_draft, p_min)? else {
                return Ok(DraftStep::Done);
            };
            match df.step_draft(st, &mut job, tick_t0, budget_ns, out_tokens) {
                Ok(true) => Ok(DraftStep::Done),
                Ok(false) => {
                    g.active_draft = Some(job);
                    Ok(DraftStep::Pending)
                }
                Err(e) => {
                    if !nvgpu_exec::is_shared_compute_lost() {
                        let (comp, copy) = job.draining_fences();
                        g.record_draining_fences(comp, copy);
                    }
                    Err(e)
                }
            }
        });
    }
    if !g.mtp_ready() {
        return Ok(DraftStep::Done);
    }
    let n_draft = max_draft.min(CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed));
    if n_draft == 0 || pos0 + n_draft >= g.max_seq_len {
        return Ok(DraftStep::Done);
    }
    let runner = eff_cpu_runner();
    let mtp = g.mtp.as_mut().unwrap();
    mtp.flush_sync(model, &runner)?;
    if !mtp.has_prev || mtp.pos + 1 != pos0 {
        return Ok(DraftStep::Done);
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
    Ok(DraftStep::Done)
}

/// Advances an in-flight resumable DFlash2 draft job for up to `budget_ns` nanoseconds.
pub fn step_draft_tokens(out_tokens: &mut Vec<u32>, budget_ns: u64) -> Result<DraftStep, String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    let mut job = g
        .active_draft
        .take()
        .ok_or_else(|| String::from("no active GPU dflash2 draft"))?;
    let tick_t0 = cpu::now_nanos();
    let res = nvgpu_exec::with_compute(|st| {
        let df = g
            .dflash
            .as_mut()
            .ok_or_else(|| String::from("GPU dflash2 not loaded"))?;
        df.step_draft(st, &mut job, tick_t0, budget_ns, out_tokens)
    });
    match res {
        Ok(true) => Ok(DraftStep::Done),
        Ok(false) => {
            g.active_draft = Some(job);
            Ok(DraftStep::Pending)
        }
        Err(e) => {
            if !nvgpu_exec::is_shared_compute_lost() {
                let (comp, copy) = job.draining_fences();
                g.record_draining_fences(comp, copy);
            }
            Err(e)
        }
    }
}

/// Runs the companion DFlash2 GPU block-diffusion drafter (or built-in `blk.40` MTP fallback)
/// to propose `0..=max_draft` tokens.
#[expect(dead_code)]
pub fn draft_tokens(
    model: &Qwen4ExpModel<'_>,
    anchor_tok: u32,
    pos0: usize,
    max_draft: usize,
    out_tokens: &mut Vec<u32>,
) -> Result<(), String> {
    if begin_draft_tokens(model, anchor_tok, pos0, max_draft, out_tokens, u64::MAX)?
        == DraftStep::Done
    {
        return Ok(());
    }
    while step_draft_tokens(out_tokens, u64::MAX)? == DraftStep::Pending {}
    Ok(())
}
