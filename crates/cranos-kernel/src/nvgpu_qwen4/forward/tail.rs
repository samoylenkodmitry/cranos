use crate::nvgpu_exec::ComputeState;
use crate::{cpu, kprintln};
use alloc::string::String;
use cranos_llm::{ParallelRunner, Qwen4ExpModel};
use cranos_runtime::vram_layout::ResumableBatchPhase;

use super::super::config::{BatchLogitsMode, ForwardStep};
use super::super::kernels::{MAX_BATCH, QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use super::super::state::{BatchSubStage, NvGpuQwen4, Qwen4BatchJob};
use super::fence::{SemDmaPatch, StepBudget, poll_compute_coop, poll_sem_patch_dma};

fn log_tail_fault_context(
    g: &NvGpuQwen4,
    st: &ComputeState,
    job: &Qwen4BatchJob,
    tail_entry: usize,
) {
    kprintln!(
        "[nvgpu-qwen4] fault context: stage=q4_tail_b b_tok={} pos0={} commit={} prev_miss={} entry={tail_entry} gv={:#x} logits={:#x} argmax={:#x} sem={:#x} card=({})",
        job.b_tok,
        job.pos0,
        job.commit,
        job.prev_had_cpu_miss,
        job.gv,
        g.a.logits,
        g.a.argmax_sys_va,
        g.sem_va,
        st.debug_va_summary(),
    );
}

fn finish_tail_outputs(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    model: &Qwen4ExpModel<'_>,
    runner: &dyn ParallelRunner,
    job: &mut Qwen4BatchJob,
    out_logits: &mut Option<&mut [f32]>,
) -> Result<[u32; MAX_BATCH], String> {
    let b_tok = job.b_tok;
    let pos0 = job.pos0;
    let commit = job.commit;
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
                let bytes =
                    unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4) };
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
                let bytes =
                    unsafe { core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n * 4) };
                st.download_bytes_from_vram(g.a.logits, bytes)?;
            }
        }
    }
    job.progress.finish_tail();
    Ok(out_greedy)
}

pub(super) fn step_tail(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    model: &Qwen4ExpModel<'_>,
    runner: &dyn ParallelRunner,
    job: &mut Qwen4BatchJob,
    out_logits: &mut Option<&mut [f32]>,
    budget: StepBudget,
) -> Result<ForwardStep, String> {
    let gv = job.gv;
    let dim = g.embed_dim;
    let b_tok = job.b_tok;
    let pos0 = job.pos0;
    let commit = job.commit;
    let n_handoffs = job.n_handoffs;

    while matches!(job.progress.phase(), ResumableBatchPhase::Tail) {
        match core::mem::replace(&mut job.sub, BatchSubStage::Idle) {
            BatchSubStage::Idle => {
                let t_patch0 = cpu::now_nanos();
                let (_, tail_target) = st.peek_next_compute_sem();
                let toff = job.tail_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF;
                let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
                gsys.write_u32(toff, tail_target)?;
                gsys.flush(toff, 4);
                let copy_sem =
                    st.dma_copy_batch_async(&[(gv + toff as u64, gsys.gpu_va() + toff as u64, 4)])?;
                job.sub = BatchSubStage::WaitTailPatchDma {
                    target: tail_target,
                    copy_sem,
                    deadline: t_patch0.saturating_add(4_000_000_000),
                    t_patch0,
                };
            }
            BatchSubStage::WaitTailPatchDma {
                target,
                copy_sem,
                deadline,
                t_patch0,
            } => {
                let mut patch = SemDmaPatch {
                    vram_base: gv,
                    sem_off: job.tail_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF,
                    target,
                    copy_sem,
                    deadline,
                };
                let gsys = job.gsys.as_ref().expect("q4 batch gsys missing");
                if !poll_sem_patch_dma(st, gsys, &mut patch, budget, "q4_tail_patch_dma")? {
                    job.sub = BatchSubStage::WaitTailPatchDma {
                        target: patch.target,
                        copy_sem: patch.copy_sem,
                        deadline: patch.deadline,
                        t_patch0,
                    };
                    return Ok(ForwardStep::Pending);
                }
                g.prof.patch_dma_ns += cpu::now_nanos().saturating_sub(t_patch0);
                let t_tail0 = cpu::now_nanos();
                let tail_entry = if job.prev_had_cpu_miss {
                    job.tail_first_add
                } else {
                    job.tail_first_skip
                };
                if let Err(err) = st.submit_qmd_chain_checked(
                    gv + (tail_entry * SLOT_STRIDE) as u64,
                    patch.target,
                    "q4_tail_b",
                ) {
                    log_tail_fault_context(g, st, job, tail_entry);
                    return Err(err);
                }
                job.sub = BatchSubStage::WaitTailCompute {
                    target: patch.target,
                    deadline: t_tail0.saturating_add(4_000_000_000),
                    t_tail0,
                };
            }
            BatchSubStage::WaitTailCompute {
                target,
                deadline,
                t_tail0,
            } => match poll_compute_coop(st, target, deadline, budget, "q4_tail_b") {
                Ok(false) => {
                    job.sub = BatchSubStage::WaitTailCompute {
                        target,
                        deadline,
                        t_tail0,
                    };
                    return Ok(ForwardStep::Pending);
                }
                Err(err) => {
                    let tail_entry = if job.prev_had_cpu_miss {
                        job.tail_first_add
                    } else {
                        job.tail_first_skip
                    };
                    log_tail_fault_context(g, st, job, tail_entry);
                    return Err(err);
                }
                Ok(true) => {
                    g.prof.tail_ns += cpu::now_nanos().saturating_sub(t_tail0);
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
                        if let Some(inj) =
                            df.begin_inject(st, tap_src, pos0 + job.inject_skip, n_inj)?
                        {
                            job.sub = BatchSubStage::WaitDflashInject(inj);
                            continue;
                        }
                    }
                    let out_greedy = finish_tail_outputs(g, st, model, runner, job, out_logits)?;
                    return Ok(ForwardStep::Done(out_greedy));
                }
            },
            BatchSubStage::WaitDflashInject(mut inj) => {
                let df = g
                    .dflash
                    .as_mut()
                    .ok_or_else(|| String::from("GPU dflash2 missing during inject"))?;
                if !df.step_inject(st, &mut inj, budget.tick_t0, budget.budget_ns)? {
                    job.sub = BatchSubStage::WaitDflashInject(inj);
                    return Ok(ForwardStep::Pending);
                }
                let out_greedy = finish_tail_outputs(g, st, model, runner, job, out_logits)?;
                return Ok(ForwardStep::Done(out_greedy));
            }
            other => {
                job.sub = other;
                return Err(String::from("unexpected q4 Tail substage"));
            }
        }
    }

    Err(String::from("q4 batch ended without tail completion"))
}
