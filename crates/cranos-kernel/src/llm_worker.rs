//! Bare-metal off-BSP CPU LLM worker team (`#415` point 92, Fault 3).
//!
//! Runs CPU `forward_batch` / `forward_token` on a turn-scoped team of dedicated AP cores
//! allocated via [`crate::smp::alloc_dedicated_ap`] with a private [`TeamMailbox`] /
//! [`TeamBarrier`], never touching `smp::DISPATCH`/`smp::DONE`.
//!
//! When pooled containers hold all physical APs, [`CpuApReclaim`] reclaims a fair-share subset
//! non-blockingly via [`crate::svm_smp::reclaim_pool_aps_for_dedicated`] (always leaving active
//! workers in `vcpu_pool`), drops `DedicatedApClaim` immediately after allocating handles, and
//! calls [`crate::svm_smp::ensure_pool_workers_for_demand`] as soon as the team releases its APs.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::UnsafeCell;

use cranos_llm::{InferenceState, LogitsMode, Model, ParallelRunner};
use cranos_runtime::llm_worker::{
    CpuPoolBudget, TeamBarrier, TeamMailbox, choose_cpu_worker_budget_with_pool,
};
use crate::read_later::Look;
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

struct JobSlot {
    state: Option<Box<InferenceState>>,
    op: Option<CpuJobOp>,
    result: Option<Result<(), &'static str>>,
}

struct TeamPayload {
    model: *const Model<'static>,
    workers: usize,
    mailbox: TeamMailbox,
    slot: UnsafeCell<JobSlot>,
}

// SAFETY: `model` points to `LlmSession`'s heap-pinned `Model<'static>` which outlives
// `LlmCpuTeam` (enforced by `LlmSession::drop` joining any live/shutting-down team first);
// `slot` is exclusively accessed by Core 0 when `mailbox` is idle and by the leader AP between
// `submit_job` and `complete_job`.
unsafe impl Send for TeamPayload {}
unsafe impl Sync for TeamPayload {}

struct HelperArg {
    barrier: *const TeamBarrier,
    worker_id: usize,
}

unsafe impl Send for HelperArg {}
unsafe impl Sync for HelperArg {}

extern "C" fn llm_leader_entry(ctx: *mut ()) {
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

extern "C" fn llm_helper_entry(ctx: *mut ()) {
    let arg = unsafe { &*(ctx as *const HelperArg) };
    let barrier = unsafe { &*arg.barrier };
    barrier.helper_loop(arg.worker_id);
}

/// Computes the current fair-share off-BSP AP budget for a CPU LLM turn.
pub fn plan_cpu_pool_budget(desired_workers: usize, reserve_audio_ap: bool) -> CpuPoolBudget {
    choose_cpu_worker_budget_with_pool(
        desired_workers,
        smp::available_dedicated_aps(),
        crate::svm_smp::shared_pool_capacity_aps(),
        reserve_audio_ap,
    )
}

/// Allocates up to `workers` dedicated APs synchronously from currently free APs.
pub fn alloc_free_aps(workers: usize) -> Vec<ApHandle> {
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        if let Some(h) = smp::alloc_dedicated_ap() {
            handles.push(h);
        } else {
            break;
        }
    }
    handles
}

/// Non-blocking reclamation of fair-share APs from `vcpu_pool` for an upcoming CPU LLM turn.
///
/// Drops `DedicatedApClaim` immediately after allocating handles so `dedicated_demand` is never
/// double-counted while the handles are owned by [`LlmCpuTeam`].
pub struct CpuApReclaim {
    task: Look<Vec<ApHandle>>,
}

impl CpuApReclaim {
    pub fn start(workers: usize, reclaim_needed: usize) -> Self {
        let mut task = Look::new();
        task.start(async move {
            let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(reclaim_needed).await;
            alloc_free_aps(workers)
        });
        Self { task }
    }

    pub fn poll(&mut self) -> Option<Vec<ApHandle>> {
        self.task.poll()
    }
}

/// Persistent turn-scoped team of off-BSP AP cores executing sequential CPU LLM steps.
pub struct LlmCpuTeam {
    payload: Box<TeamPayload>,
    _helper_args: Box<[HelperArg]>,
    handles: Vec<ApHandle>,
    inflight_seq: Option<u64>,
    shutting_down: bool,
}

impl LlmCpuTeam {
    /// Spawns a persistent leader + helper team across `handles` (returning `None` if empty).
    ///
    /// # Safety
    /// `model` must remain valid and immutable until this `LlmCpuTeam` finishes shutdown and
    /// releases all AP handles.
    pub unsafe fn spawn_with_handles(
        model: *const Model<'static>,
        handles: Vec<ApHandle>,
    ) -> Option<Self> {
        if handles.is_empty() {
            return None;
        }
        let team_size = handles.len();
        let payload = Box::new(TeamPayload {
            model,
            workers: team_size,
            mailbox: TeamMailbox::new(),
            slot: UnsafeCell::new(JobSlot {
                state: None,
                op: None,
                result: None,
            }),
        });
        let payload_ptr = (&*payload) as *const TeamPayload as *mut ();
        let barrier_ptr = (&payload.mailbox.barrier) as *const TeamBarrier;

        let mut helper_args = Vec::with_capacity(team_size.saturating_sub(1));
        for wid in 1..team_size {
            helper_args.push(HelperArg {
                barrier: barrier_ptr,
                worker_id: wid,
            });
        }
        let mut helper_args = helper_args.into_boxed_slice();

        const INLINE_TEAM_TASKS: usize = 32;
        if team_size <= INLINE_TEAM_TASKS {
            let mut stack_tasks: [(ApHandle, extern "C" fn(*mut ()), *mut ()); INLINE_TEAM_TASKS] =
                [(
                    handles[0],
                    llm_helper_entry as extern "C" fn(*mut ()),
                    core::ptr::null_mut(),
                ); INLINE_TEAM_TASKS];
            stack_tasks[0] = (handles[0], llm_leader_entry, payload_ptr);
            for (idx, &h) in handles[1..].iter().enumerate() {
                let arg_ptr = (&mut helper_args[idx]) as *mut HelperArg as *mut ();
                stack_tasks[1 + idx] = (h, llm_helper_entry, arg_ptr);
            }
            // SAFETY: `payload` and `helper_args` stay heap-pinned inside `Self` until every AP in
            // `handles` has exited and been released by `release_dedicated_ap_handle`.
            unsafe { smp::start_dedicated_aps(&stack_tasks[..team_size]) };
        } else {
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
        }

        Some(Self {
            payload,
            _helper_args: helper_args,
            handles,
            inflight_seq: None,
            shutting_down: false,
        })
    }

    /// Number of dedicated AP cores owned by this team.
    pub fn workers(&self) -> usize {
        self.handles.len()
    }

    /// Dispatches one CPU forward-pass op onto the idle team.
    pub fn dispatch(&mut self, state: Box<InferenceState>, op: CpuJobOp) {
        debug_assert!(self.inflight_seq.is_none() && !self.shutting_down);
        // SAFETY: Team is idle (`inflight_seq.is_none()`), so Core 0 exclusively owns `slot`.
        let slot = unsafe { &mut *self.payload.slot.get() };
        slot.state = Some(state);
        slot.op = Some(op);
        slot.result = None;
        let seq = self.payload.mailbox.submit_job();
        self.inflight_seq = Some(seq);
    }

    /// Non-blocking completion check for an in-flight step.
    pub fn try_collect(&mut self) -> Option<(Box<InferenceState>, Result<(), &'static str>)> {
        let seq = self.inflight_seq?;
        if !self.payload.mailbox.is_job_done(seq) {
            return None;
        }
        self.inflight_seq = None;
        // SAFETY: `is_job_done(seq)` Acquire-synchronized with leader's `complete_job(seq)`.
        let slot = unsafe { &mut *self.payload.slot.get() };
        let state = slot
            .state
            .take()
            .expect("llm worker team state missing on collect");
        let res = slot.result.take().unwrap_or(Err("llm worker aborted"));
        Some((state, res))
    }

    /// Requests cancellation (if busy) and graceful shutdown of all team APs without blocking.
    pub fn request_shutdown(&mut self) {
        self.shutting_down = true;
        self.payload.mailbox.request_shutdown();
    }

    /// Returns `true` once shutdown was requested and every AP handle has exited cleanly.
    pub fn is_exited(&self) -> bool {
        self.shutting_down && self.handles.iter().all(|&h| smp::is_ap_done(h))
    }

    /// Non-blockingly finalizes shutdown once every AP has exited, returning `InferenceState` if
    /// an op was in flight when shutdown was requested.
    pub fn try_finish_shutdown(mut self) -> Result<Option<Box<InferenceState>>, Self> {
        if !self.is_exited() {
            return Err(self);
        }
        self.release_handles_and_regrow();
        self.inflight_seq = None;
        // SAFETY: Every AP handle has exited and been released; Core 0 exclusively owns `slot`.
        let slot = unsafe { &mut *self.payload.slot.get() };
        let _ = slot.op.take();
        let _ = slot.result.take();
        Ok(slot.state.take())
    }

    /// Synchronously shuts down and joins the AP team, returning any in-flight `InferenceState`.
    pub fn shutdown_and_join(mut self) -> Option<Box<InferenceState>> {
        self.request_shutdown();
        while !self.is_exited() {
            core::hint::spin_loop();
        }
        self.release_handles_and_regrow();
        self.inflight_seq = None;
        // SAFETY: Every AP handle has exited and been released; Core 0 exclusively owns `slot`.
        let slot = unsafe { &mut *self.payload.slot.get() };
        let _ = slot.op.take();
        let _ = slot.result.take();
        slot.state.take()
    }

    fn release_handles_and_regrow(&mut self) {
        if !self.handles.is_empty() {
            for h in self.handles.drain(..) {
                smp::release_dedicated_ap_handle(h);
            }
            let _ = crate::svm_smp::ensure_pool_workers_for_demand();
        }
    }
}

impl Drop for LlmCpuTeam {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            self.request_shutdown();
            while !self.is_exited() {
                core::hint::spin_loop();
            }
            self.release_handles_and_regrow();
        }
    }
}
