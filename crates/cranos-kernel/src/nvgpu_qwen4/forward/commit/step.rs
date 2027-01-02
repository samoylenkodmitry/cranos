use crate::cpu;
use crate::nvgpu_exec::{self, ComputeState};
use alloc::string::String;

use super::super::super::kernels::{QMD_REL0_PAYLOAD_OFF, SLOT_STRIDE};
use super::super::super::state::{CommitSubStage, NvGpuQwen4, Qwen4CommitJob};
use super::super::fence::{SemDmaPatch, StepBudget, poll_compute_coop, poll_sem_patch_dma};

/// Result of advancing a resumable selective speculative state commit job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitStep {
    Pending,
    Done,
}

pub(super) fn step_commit_inner(
    g: &mut NvGpuQwen4,
    st: &mut ComputeState,
    job: &mut Qwen4CommitJob,
    budget: StepBudget,
) -> Result<bool, String> {
    loop {
        match core::mem::replace(&mut job.stage, CommitSubStage::Done) {
            CommitSubStage::WaitCommitDma {
                copy_sem,
                deadline,
                target,
                k_acc,
                pos0,
                hpos,
                t0,
            } => {
                let mut patch = SemDmaPatch {
                    vram_base: g.commit_vram_va,
                    sem_off: g.commit_last_slot * SLOT_STRIDE + QMD_REL0_PAYLOAD_OFF,
                    target,
                    copy_sem,
                    deadline,
                };
                if !poll_sem_patch_dma(st, &g.commit_sys, &mut patch, budget, "q4_commit_dma")? {
                    job.stage = CommitSubStage::WaitCommitDma {
                        copy_sem: patch.copy_sem,
                        deadline: patch.deadline,
                        target: patch.target,
                        k_acc,
                        pos0,
                        hpos,
                        t0,
                    };
                    return Ok(false);
                }
                g.state_dirty = true;
                st.submit_qmd_chain_checked(g.commit_vram_va, patch.target, "q4_commit")?;
                job.stage = CommitSubStage::WaitCommitCompute {
                    target: patch.target,
                    deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                    k_acc,
                    pos0,
                    hpos,
                    t0,
                };
            }
            CommitSubStage::WaitCommitCompute {
                target,
                deadline,
                k_acc,
                pos0,
                hpos,
                t0,
            } => {
                if !poll_compute_coop(st, target, deadline, budget, "q4_commit")? {
                    job.stage = CommitSubStage::WaitCommitCompute {
                        target,
                        deadline,
                        k_acc,
                        pos0,
                        hpos,
                        t0,
                    };
                    return Ok(false);
                }
                if g.commit_ple_hpos_off.is_some() {
                    g.ple_hist_pos = (hpos + k_acc) % 9;
                }
                g.token_history.truncate(pos0 + k_acc);
                g.pending_btok = 0;
                g.prof.commit_ns += cpu::now_nanos().saturating_sub(t0);

                if let Some(mtp) = g.mtp.as_mut()
                    && mtp.pending_btok > 0
                {
                    let n = k_acc.min(mtp.pending_btok);
                    mtp.sync_toks.extend_from_slice(&mtp.pending_toks[..n]);
                    mtp.sync_h
                        .extend_from_slice(&mtp.pending_h[..n * mtp.hc_dim]);
                    mtp.pending_btok = 0;
                }
                if let Some(df) = g.dflash.as_mut()
                    && let Some(inj) = df.begin_inject(st, g.a.tap_va, pos0, k_acc)?
                {
                    job.stage = CommitSubStage::WaitDflashInject { inj, k_acc };
                    continue;
                }
                job.stage = CommitSubStage::Done;
                return Ok(true);
            }
            CommitSubStage::WaitDflashInject { mut inj, k_acc } => {
                let df = g
                    .dflash
                    .as_mut()
                    .ok_or_else(|| String::from("GPU dflash2 missing during commit inject"))?;
                if !df.step_inject(st, &mut inj, budget.tick_t0, budget.budget_ns)? {
                    job.stage = CommitSubStage::WaitDflashInject { inj, k_acc };
                    return Ok(false);
                }
                job.stage = CommitSubStage::Done;
                return Ok(true);
            }
            CommitSubStage::Done => return Ok(true),
        }
    }
}

pub(super) fn finish_commit_step(
    g: &mut NvGpuQwen4,
    job: Qwen4CommitJob,
    res: Result<bool, String>,
) -> Result<CommitStep, String> {
    match res {
        Ok(true) => Ok(CommitStep::Done),
        Ok(false) => {
            g.active_commit = Some(job);
            Ok(CommitStep::Pending)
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
