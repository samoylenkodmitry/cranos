//! Bare-metal off-BSP CPU LLM worker team (`#415` point 92).
//!
//! Runs CPU `forward_batch` / `forward_token` on dedicated AP cores allocated via
//! [`crate::smp::alloc_dedicated_ap`] with a private [`TeamBarrier`], never touching
//! `smp::DISPATCH`/`smp::DONE` and never reclaiming cores from `vcpu_pool`.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_llm::{InferenceState, LogitsMode, Model, ParallelRunner};
use cranos_runtime::llm_worker::{CpuWorkerPlan, TeamBarrier, choose_cpu_worker_budget};

use crate::smp::{self, ApHandle};

/// CPU forward-pass operation dispatched to an off-BSP worker team.
pub enum CpuJobOp {
    PrefillBatch {
        tokens: Vec<u32>,
        mode: LogitsMode,
    },
    ForwardToken {
        token: u32,
        compute_logits: bool,
    },
    VerifyBatch {
        tokens: Vec<u32>,
    },
}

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

struct JobPayload {
    model: *const Model<'static>,
    state: Option<Box<InferenceState>>,
    op: CpuJobOp,
    barrier: TeamBarrier,
    workers: usize,
    result: Option<Result<(), &'static str>>,
    finished: AtomicBool,
}

// SAFETY: `model` points to `LlmSession`'s heap-pinned `Model<'static>` which outlives
// `LlmCpuJob` (enforced by `LlmSession::drop` joining any in-flight/cancelling job first);
// `state` is uniquely owned by `JobPayload` while the job runs.
unsafe impl Send for JobPayload {}
unsafe impl Sync for JobPayload {}

struct HelperArg {
    barrier: *const TeamBarrier,
    worker_id: usize,
}

unsafe impl Send for HelperArg {}
unsafe impl Sync for HelperArg {}

extern "C" fn llm_leader_entry(ctx: *mut ()) {
    let payload = unsafe { &mut *(ctx as *mut JobPayload) };
    let model = unsafe { &*payload.model };
    let runner = TeamRunner {
        barrier: &payload.barrier,
        workers: payload.workers,
    };
    let res = if let Some(state) = payload.state.as_mut() {
        match &payload.op {
            CpuJobOp::PrefillBatch { tokens, mode } => {
                model.forward_batch(tokens, state, &runner, *mode, false)
            }
            CpuJobOp::ForwardToken {
                token,
                compute_logits,
            } => model.forward_token(*token, state, &runner, *compute_logits),
            CpuJobOp::VerifyBatch { tokens } => {
                model.forward_batch(tokens, state, &runner, LogitsMode::All, true)
            }
        }
    } else {
        Err("missing llm inference state")
    };
    payload.result = Some(res);
    payload.barrier.finish();
    payload.finished.store(true, Ordering::Release);
    smp::wake_bsp();
}

extern "C" fn llm_helper_entry(ctx: *mut ()) {
    let arg = unsafe { &*(ctx as *const HelperArg) };
    let barrier = unsafe { &*arg.barrier };
    barrier.helper_loop(arg.worker_id);
}

/// Handle to one in-flight off-BSP CPU LLM step running on dedicated AP cores.
pub struct LlmCpuJob {
    payload: Box<JobPayload>,
    _helper_args: Box<[HelperArg]>,
    handles: Vec<ApHandle>,
}

impl LlmCpuJob {
    /// Plans and attempts to spawn a CPU LLM step on free dedicated APs without ever taking
    /// cores from the Linux vCPU pool.
    ///
    /// Returns `Err((state, op))` if zero free APs are available so the caller falls back cleanly
    /// to 1-token cooperative steps on Core 0.
    ///
    /// # Safety
    /// `model` must remain valid and immutable until this `LlmCpuJob` is collected or dropped.
    pub unsafe fn try_spawn(
        model: *const Model<'static>,
        state: Box<InferenceState>,
        op: CpuJobOp,
        desired_workers: usize,
        reserve_audio_ap: bool,
    ) -> Result<Self, (Box<InferenceState>, CpuJobOp)> {
        let free_aps = smp::available_dedicated_aps();
        let CpuWorkerPlan::DedicatedAps { workers } =
            choose_cpu_worker_budget(desired_workers, free_aps, reserve_audio_ap)
        else {
            return Err((state, op));
        };

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            if let Some(h) = smp::alloc_dedicated_ap() {
                handles.push(h);
            } else {
                break;
            }
        }
        if handles.is_empty() {
            return Err((state, op));
        }

        let team_size = handles.len();
        let mut payload = Box::new(JobPayload {
            model,
            state: Some(state),
            op,
            barrier: TeamBarrier::new(),
            workers: team_size,
            result: None,
            finished: AtomicBool::new(false),
        });
        let payload_ptr = (&mut *payload) as *mut JobPayload as *mut ();
        let barrier_ptr = (&payload.barrier) as *const TeamBarrier;

        let mut helper_args = Vec::with_capacity(team_size.saturating_sub(1));
        for wid in 1..team_size {
            helper_args.push(HelperArg {
                barrier: barrier_ptr,
                worker_id: wid,
            });
        }
        let mut helper_args = helper_args.into_boxed_slice();

        let mut tasks: Vec<(ApHandle, extern "C" fn(*mut ()), *mut ())> =
            Vec::with_capacity(team_size);
        tasks.push((handles[0], llm_leader_entry, payload_ptr));
        for (idx, &h) in handles[1..].iter().enumerate() {
            let arg_ptr = (&mut helper_args[idx]) as *mut HelperArg as *mut ();
            tasks.push((h, llm_helper_entry, arg_ptr));
        }

        // SAFETY: `payload` and `helper_args` stay heap-pinned inside `Self` until every AP in
        // `handles` has exited and been released by `release_dedicated_ap_handle`.
        unsafe { smp::start_dedicated_aps(&tasks) };

        Ok(Self {
            payload,
            _helper_args: helper_args,
            handles,
        })
    }

    /// Requests cancellation between transformer layers (non-blocking).
    pub fn request_cancel(&self) {
        self.payload.barrier.request_cancel();
    }

    /// Returns `true` when both the leader and every helper AP have exited cleanly.
    pub fn is_done(&self) -> bool {
        self.payload.finished.load(Ordering::Acquire)
            && self.handles.iter().all(|&h| smp::is_ap_done(h))
    }

    /// Non-blocking completion check: reclaims AP handles and returns `(state, result)` if done.
    pub fn try_collect(mut self) -> Result<(Box<InferenceState>, Result<(), &'static str>), Self> {
        if !self.is_done() {
            return Err(self);
        }
        self.release_handles();
        let state = self
            .payload
            .state
            .take()
            .expect("llm worker job state missing on collect");
        let res = self.payload.result.take().unwrap_or(Err("llm worker aborted"));
        Ok((state, res))
    }

    /// Cancels and synchronously joins the AP team (used on session drop / context clear).
    pub fn cancel_and_join(mut self) -> Box<InferenceState> {
        self.request_cancel();
        while !self.is_done() {
            core::hint::spin_loop();
        }
        self.release_handles();
        self.payload
            .state
            .take()
            .expect("llm worker job state missing on join")
    }

    fn release_handles(&mut self) {
        for h in self.handles.drain(..) {
            smp::release_dedicated_ap_handle(h);
        }
    }
}

impl Drop for LlmCpuJob {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            self.payload.barrier.request_cancel();
            while !self.is_done() {
                core::hint::spin_loop();
            }
            self.release_handles();
        }
    }
}
