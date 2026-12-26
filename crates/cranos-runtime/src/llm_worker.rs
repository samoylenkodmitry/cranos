//! Off-BSP CPU LLM worker team barrier and core-budget policy.
//!
//! Each in-flight CPU inference job owns its own [`TeamBarrier`] on reserved dedicated APs
//! (`worker_id = 0` leader AP, `1..workers` helper APs). Nothing here touches the kernel's
//! shared `smp::DISPATCH` / `smp::DONE` barrier, so Core 0 stays free for the desktop, audio,
//! networking, and cancellation while CPU prefill or decode runs.

use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Execution plan for one CPU LLM prefill or decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuWorkerPlan {
    /// Run off Core 0 on `workers` dedicated AP cores (`workers >= 1`).
    DedicatedAps { workers: usize },
    /// Zero spare APs are free (e.g. single-core host or all APs occupied by Linux pool /
    /// services). Never steal Linux pool cores; fall back to 1-token slices on Core 0 with
    /// per-layer cancel checks and a clear UI wait message.
    SharedWithDesktop { prefill_batch: usize },
}

/// Fair-share AP budget for an off-BSP CPU LLM worker team alongside the shared vCPU pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuPoolBudget {
    /// Off-BSP AP worker count for the CPU LLM team (`0` means Core 0 `SharedWithDesktop`).
    pub workers: usize,
    /// Total free APs that `reclaim_pool_aps_for_dedicated` must ensure before allocation
    /// (`0` when `free_aps` already satisfies the budget or `workers == 0`).
    pub reclaim_needed: usize,
}

#[inline]
const fn min_usize(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}

#[inline]
const fn max_usize(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}

#[inline]
const fn clamp_usize(val: usize, lo: usize, hi: usize) -> usize {
    min_usize(max_usize(val, lo), hi)
}

/// Chooses how many free dedicated APs a CPU LLM step may use without taking Linux pool cores.
///
/// When `reserve_audio_ap` is true and at least two APs are free, one AP is left unallocated
/// so the lowest AP (`SOUND_SLOT`, allocated last by top-down allocation) remains free for audio.
#[inline]
pub const fn choose_cpu_worker_budget(
    desired: usize,
    free_aps: usize,
    reserve_audio_ap: bool,
) -> CpuWorkerPlan {
    if free_aps == 0 {
        return CpuWorkerPlan::SharedWithDesktop { prefill_batch: 1 };
    }
    let usable = if reserve_audio_ap && free_aps >= 2 {
        free_aps - 1
    } else {
        free_aps
    };
    let workers = max_usize(min_usize(max_usize(desired, 1), usable), 1);
    CpuWorkerPlan::DedicatedAps { workers }
}

/// Chooses a fair-share off-BSP AP count for a CPU LLM turn when pooled containers may hold APs.
///
/// - When pooled containers are active (`pool_workers > 0`), always leaves at least
///   `(cap / 3).clamp(1, 4).min(pool_workers)` physical APs in `vcpu_pool` so containers keep
///   smooth preemptive scheduling while the LLM runs off Core 0 instead of dropping to 1 core.
/// - When `reserve_audio_ap` is true and at least 2 LLM-eligible APs remain, leaves 1 AP free
///   for audio (`SOUND_SLOT`).
/// - When no pooled containers exist and at least 6 APs are free, leaves 1 spare AP so newly
///   launched programs or `gpu-service` start immediately without waiting on a streaming turn.
#[inline]
pub const fn choose_cpu_worker_budget_with_pool(
    desired: usize,
    free_aps: usize,
    pool_capacity_aps: usize,
    reserve_audio_ap: bool,
) -> CpuPoolBudget {
    let cap = max_usize(pool_capacity_aps, free_aps);
    if cap == 0 {
        return CpuPoolBudget {
            workers: 0,
            reclaim_needed: 0,
        };
    }
    let pool_workers = cap.saturating_sub(free_aps);
    if pool_workers == 0 {
        let audio_keep = if reserve_audio_ap && free_aps >= 2 {
            1
        } else {
            0
        };
        let headroom = if !reserve_audio_ap && free_aps >= 6 {
            1
        } else {
            0
        };
        let usable = max_usize(free_aps.saturating_sub(audio_keep + headroom), 1);
        return CpuPoolBudget {
            workers: min_usize(max_usize(desired, 1), usable),
            reclaim_needed: 0,
        };
    }
    let pool_keep = min_usize(clamp_usize(cap / 3, 1, 4), pool_workers);
    let llm_cap = cap.saturating_sub(pool_keep);
    if llm_cap == 0 {
        return CpuPoolBudget {
            workers: 0,
            reclaim_needed: 0,
        };
    }
    let audio_keep = if reserve_audio_ap && llm_cap >= 2 {
        1
    } else {
        0
    };
    let usable = max_usize(llm_cap.saturating_sub(audio_keep), 1);
    let workers = min_usize(max_usize(desired, 1), usable);
    let total_free_needed = workers + audio_keep;
    let reclaim_needed = if free_aps >= total_free_needed {
        0
    } else {
        total_free_needed
    };
    CpuPoolBudget {
        workers,
        reclaim_needed,
    }
}

type WorkFn = fn(worker_id: usize, total_workers: usize, ctx: *const ());

#[repr(align(64))]
struct DoneCounter {
    count: AtomicU32,
}

/// Private spin-barrier dispatch shared only by one off-BSP LLM worker team.
#[repr(align(64))]
pub struct TeamBarrier {
    epoch: AtomicU64,
    active_workers: AtomicUsize,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicPtr<()>,
    shutdown: AtomicBool,
    cancelled: AtomicBool,
    done: DoneCounter,
}

impl TeamBarrier {
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            active_workers: AtomicUsize::new(1),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicPtr::new(core::ptr::null_mut()),
            shutdown: AtomicBool::new(false),
            cancelled: AtomicBool::new(false),
            done: DoneCounter {
                count: AtomicU32::new(0),
            },
        }
    }

    /// Signals cancellation from Core 0; the leader checks this between transformer layers.
    #[inline]
    pub fn request_cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns whether Core 0 has cancelled this job.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Runs `f(worker_id, workers)` across `workers` team members (`0` on the calling leader,
    /// `1..workers` on helpers running [`Self::helper_loop`]).
    ///
    /// Must only be called by the single leader thread/AP of this team, and `workers` must not
    /// exceed the number of started team members (`1 + started_helpers`).
    pub fn run_parallel<F: Fn(usize, usize) + Sync>(&self, workers: usize, f: &F) {
        let workers = workers.max(1);
        if workers == 1 {
            f(0, 1);
            return;
        }

        fn trampoline<F: Fn(usize, usize) + Sync>(worker_id: usize, total: usize, ctx: *const ()) {
            let func = unsafe { &*(ctx as *const F) };
            func(worker_id, total);
        }

        self.done.count.store(0, Ordering::Relaxed);
        self.active_workers.store(workers, Ordering::Relaxed);
        self.fn_ptr
            .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
        self.ctx_ptr
            .store(f as *const F as *mut (), Ordering::Relaxed);
        self.epoch.fetch_add(1, Ordering::Release);

        f(0, workers);

        let expected = (workers - 1) as u32;
        while self.done.count.load(Ordering::Acquire) < expected {
            core::hint::spin_loop();
        }
    }

    /// Helper loop run by team members `worker_id = 1..team_size` until [`Self::finish`].
    pub fn helper_loop(&self, worker_id: usize) {
        let mut last_epoch = 0u64;
        loop {
            let cur = loop {
                let e = self.epoch.load(Ordering::Acquire);
                if e != last_epoch {
                    break e;
                }
                core::hint::spin_loop();
            };
            last_epoch = cur;
            if self.shutdown.load(Ordering::Acquire) {
                break;
            }
            let total = self.active_workers.load(Ordering::Relaxed);
            if worker_id < total {
                let f_raw = self.fn_ptr.load(Ordering::Relaxed);
                if f_raw != 0 {
                    let f: WorkFn = unsafe { core::mem::transmute(f_raw) };
                    let ctx = self.ctx_ptr.load(Ordering::Relaxed) as *const ();
                    f(worker_id, total, ctx);
                }
                self.done.count.fetch_add(1, Ordering::Release);
            }
        }
    }

    /// Wakes all helpers and instructs them to exit [`Self::helper_loop`].
    #[inline]
    pub fn finish(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::Release);
    }
}

impl Default for TeamBarrier {
    fn default() -> Self {
        Self::new()
    }
}

#[repr(align(64))]
struct DoneSeq {
    seq: AtomicU64,
}

/// Lock-free single-producer/single-leader job handoff mailbox paired with [`TeamBarrier`].
///
/// Allows a turn-scoped off-BSP worker team to execute consecutive prefill/decode steps without
/// tearing down and re-waking AP cores on every token.
///
/// Ownership invariant:
/// - When `job_seq == done_seq` (idle), Core 0 exclusively owns the external job payload slot.
/// - After Core 0 calls [`Self::submit_job`], `job_seq != done_seq` and the leader AP exclusively
///   owns the job payload slot until it calls [`Self::complete_job`].
/// - [`Self::request_shutdown`] may be called in either state (idempotently): it cancels any
///   in-flight layers via `barrier`, sets `shutdown`, and wakes the leader so the team exits.
#[repr(align(64))]
pub struct TeamMailbox {
    pub barrier: TeamBarrier,
    job_seq: AtomicU64,
    shutdown: AtomicBool,
    done: DoneSeq,
}

/// Result of one non-blocking [`TeamMailbox::try_take_job`] poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MailboxPoll {
    /// No new job or shutdown has been published since `last_seq`.
    Idle,
    /// A new job with sequence number `seq` is ready for the leader AP.
    Job(u64),
    /// Shutdown has been requested; the leader AP should exit.
    Shutdown,
}

impl TeamMailbox {
    pub const fn new() -> Self {
        Self {
            barrier: TeamBarrier::new(),
            job_seq: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            done: DoneSeq {
                seq: AtomicU64::new(0),
            },
        }
    }

    /// Publishes one prepared job slot to the leader AP and returns its sequence token.
    #[inline]
    pub fn submit_job(&self) -> u64 {
        self.job_seq.fetch_add(1, Ordering::Release) + 1
    }

    /// Returns `true` once the leader AP has completed `seq` and released payload ownership.
    #[inline]
    pub fn is_job_done(&self, seq: u64) -> bool {
        self.done.seq.load(Ordering::Acquire) >= seq
    }

    /// Non-blocking poll of the job mailbox for the leader AP.
    #[inline]
    pub fn try_take_job(&self, last_seq: &mut u64) -> MailboxPoll {
        let cur = self.job_seq.load(Ordering::Acquire);
        if cur == *last_seq {
            return MailboxPoll::Idle;
        }
        *last_seq = cur;
        if self.shutdown.load(Ordering::Acquire) {
            MailboxPoll::Shutdown
        } else {
            MailboxPoll::Job(cur)
        }
    }

    /// Leader AP wait loop: returns `Some(seq)` when a new job is ready, or `None` on shutdown.
    pub fn leader_wait(&self, last_seq: &mut u64) -> Option<u64> {
        loop {
            match self.try_take_job(last_seq) {
                MailboxPoll::Job(seq) => return Some(seq),
                MailboxPoll::Shutdown => return None,
                MailboxPoll::Idle => core::hint::spin_loop(),
            }
        }
    }

    /// Marks `seq` complete on the leader AP and hands payload ownership back to Core 0.
    #[inline]
    pub fn complete_job(&self, seq: u64) {
        self.done.seq.store(seq, Ordering::Release);
    }

    /// Requests cancellation of any in-flight layers and instructs the leader and helpers to exit.
    /// Idempotent across repeated calls.
    #[inline]
    pub fn request_shutdown(&self) {
        self.barrier.request_cancel();
        if !self.shutdown.swap(true, Ordering::AcqRel) {
            self.job_seq.fetch_add(1, Ordering::Release);
        }
    }
}

impl Default for TeamMailbox {
    fn default() -> Self {
        Self::new()
    }
}
