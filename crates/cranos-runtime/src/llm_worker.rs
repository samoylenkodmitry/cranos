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

/// Chooses how many free dedicated APs a CPU LLM step may use without taking Linux pool cores.
///
/// When `reserve_audio_ap` is true and at least two APs are free, one AP is left unallocated
/// so the lowest AP (`SOUND_SLOT`, allocated last by top-down allocation) remains free for audio.
pub fn choose_cpu_worker_budget(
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
    let workers = desired.max(1).min(usable).max(1);
    CpuWorkerPlan::DedicatedAps { workers }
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
