use crate::smp;
use cranos_llm::{LogitsMode, ParallelRunner};
use cranos_runtime::llm_worker::TeamBarrier;

use super::types::{CpuJobOp, HelperArg, TeamPayload};

struct TeamRunner<'a> {
    barrier: &'a TeamBarrier,
    workers: usize,
}

impl ParallelRunner for TeamRunner<'_> {
    fn worker_count(&self) -> usize {
        self.workers
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        self.barrier
            .run_parallel(self.workers, &|wid, total| work(wid, total));
    }

    fn poll_progress(&self) {
        // Core 0 runs the live desktop, input, audio, network, and UI loop while this AP team works.
    }

    fn is_cancelled(&self) -> bool {
        self.barrier.is_cancelled()
    }
}

pub(super) extern "C" fn llm_leader_entry(ctx: *mut ()) {
    let payload = unsafe { &*(ctx as *const TeamPayload) };
    let model = unsafe { &*payload.model };
    let runner = TeamRunner {
        barrier: &payload.mailbox.barrier,
        workers: payload.workers,
    };
    let mut last_seq = 0u64;
    while let Some(seq) = payload.mailbox.leader_wait(&mut last_seq) {
        // SAFETY: `leader_wait` established Acquire synchronization with Core 0's `submit_job`;
        // Core 0 does not touch `slot` until `complete_job` or full AP exit after shutdown.
        let slot = unsafe { &mut *payload.slot.get() };
        let res = match (slot.state.as_mut(), slot.op.take()) {
            (Some(state), Some(CpuJobOp::PrefillBatch { tokens, mode })) => {
                model.forward_batch(&tokens, state, &runner, mode, false)
            }
            (
                Some(state),
                Some(CpuJobOp::ForwardToken {
                    token,
                    compute_logits,
                }),
            ) => model.forward_token(token, state, &runner, compute_logits),
            (Some(state), Some(CpuJobOp::VerifyBatch { tokens })) => {
                model.forward_batch(&tokens, state, &runner, LogitsMode::All, true)
            }
            _ => Err("missing llm inference state or op"),
        };
        slot.result = Some(res);
        payload.mailbox.complete_job(seq);
        smp::wake_bsp();
    }
    payload.mailbox.barrier.finish();
    smp::wake_bsp();
}

pub(super) extern "C" fn llm_helper_entry(ctx: *mut ()) {
    let arg = unsafe { &*(ctx as *const HelperArg) };
    let barrier = unsafe { &*arg.barrier };
    barrier.helper_loop(arg.worker_id);
}
