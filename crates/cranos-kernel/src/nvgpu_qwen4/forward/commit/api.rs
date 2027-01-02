use crate::cpu;
use crate::nvgpu_exec;
use alloc::string::String;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_qwen4_invalid_commit_err_into;

use super::super::super::state::{ACTIVE_Q4, CommitSubStage, Qwen4CommitJob};
use super::super::fence::StepBudget;
use super::chain::{CommitParams, build_or_patch_commit_chain};
use super::step::{CommitStep, finish_commit_step, step_commit_inner};

/// Begins a resumable zero-copy selective state commit after speculative verification, bounded by
/// `budget_ns` so Core 0 yields cleanly when commit DMA/compute or DFlash2 inject waits on the GPU.
pub fn begin_commit_batch(k_acc: usize, budget_ns: u64) -> Result<CommitStep, String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    if k_acc == 0 || k_acc > g.pending_btok {
        let mut err = String::with_capacity(48);
        write_qwen4_invalid_commit_err_into(&mut err, k_acc, g.pending_btok);
        return Err(err);
    }
    if let Some(prev) = g.active_commit.take() {
        let (comp, copy) = prev.draining_fences();
        g.record_draining_fences(comp, copy);
    }
    let tick_t0 = cpu::now_nanos();
    let budget = StepBudget { tick_t0, budget_ns };
    let k_u = k_acc as u32;
    let pos0 = g.pending_pos0;
    let hpos = g.pending_hpos;

    nvgpu_exec::with_compute(|st| {
        let (sva, sem_t) = st.peek_next_compute_sem();
        let copy_sem = build_or_patch_commit_chain(
            g,
            st,
            CommitParams {
                k_u,
                pos0,
                hpos,
                sva,
                sem_t,
            },
        )?;

        let mut job = Qwen4CommitJob {
            stage: CommitSubStage::WaitCommitDma {
                copy_sem,
                deadline: cpu::now_nanos().saturating_add(4_000_000_000),
                target: sem_t,
                k_acc,
                pos0,
                hpos,
                t0: tick_t0,
            },
        };
        let res = step_commit_inner(g, st, &mut job, budget);
        finish_commit_step(g, job, res)
    })
}

/// Advances an in-flight resumable selective state commit job for up to `budget_ns` nanoseconds.
pub fn step_commit_batch(budget_ns: u64) -> Result<CommitStep, String> {
    let g = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }
        .ok_or_else(|| String::from("GPU qwen4exp not loaded"))?;
    let mut job = g
        .active_commit
        .take()
        .ok_or_else(|| String::from("no active GPU qwen4exp commit"))?;
    let budget = StepBudget {
        tick_t0: cpu::now_nanos(),
        budget_ns,
    };
    let res = nvgpu_exec::with_compute(|st| step_commit_inner(g, st, &mut job, budget));
    finish_commit_step(g, job, res)
}

/// Zero-copy selective state commit after a read-only speculative verification batch (`commit = false`).
/// Commits exactly `k_acc` (`1..=pending_btok`) tokens into PLE history, all 30 DeltaNet conv+SSM
/// states (`p_out == 0` fast commit mode), all 10 QSA indexer accumulators, and DFlash2's ring KV.
#[expect(dead_code)]
pub fn commit_batch(k_acc: usize) -> Result<(), String> {
    if begin_commit_batch(k_acc, u64::MAX)? == CommitStep::Done {
        return Ok(());
    }
    while step_commit_batch(u64::MAX)? == CommitStep::Pending {}
    Ok(())
}
