use alloc::string::String;
use alloc::sync::Arc;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::start_record::{Part, StartRecord};
use cranos_runtime::vcpu_sched::YieldOutcome;

use super::super::api::{
    LONGEST_REST_NS, PERIPH_POLL_INTERVAL_NS, Role, SLICE_BUDGET_NS, Slice, UEFI_STORE_REQ,
};
use super::policy::{LOCK_WAIT_TICKS, LOCK_WAITS, LONGEST_LOCK_WAIT_TICKS};
use super::run::Run;
use super::vcpu::Processors;
use crate::cpu;
use crate::svm::HostXsaveCaps;
use crate::svm_smp::{self, PooledGuest, Turn};
use crate::sync::SpinMutex;

pub(in crate::svm_uefi) struct PooledRun<'a> {
    pub(super) run: SpinMutex<Run<'a>>,
    pub(super) all: Processors,
    pub(super) host_xsave: Option<HostXsaveCaps>,
    pub(super) vmcb_clean_supported: bool,
    pub(super) host_ucode_rev: u64,
    pub(super) tsc_hz: u64,
    pub(super) start: Arc<StartRecord>,
    pub(super) stop: AtomicBool,
    pub(in crate::svm_uefi) ended: AtomicBool,
}

// SAFETY: the pool runs one processor on one core at a time, and the lock covers the rest.
unsafe impl Sync for PooledRun<'_> {}

impl<'a> PooledRun<'a> {
    pub(in crate::svm_uefi) fn new(run: Run<'a>, all: Processors, start: Arc<StartRecord>) -> Self {
        for count in [&LOCK_WAITS, &LOCK_WAIT_TICKS, &LONGEST_LOCK_WAIT_TICKS] {
            count.store(0, Ordering::Relaxed);
        }
        Self {
            host_xsave: run.guest.host_xsave,
            vmcb_clean_supported: run.guest.vmcb_clean_supported,
            host_ucode_rev: run.guest.host_ucode_rev,
            tsc_hz: run.guest.tsc_hz,
            start,
            run: SpinMutex::new(run),
            all,
            stop: AtomicBool::new(false),
            ended: AtomicBool::new(false),
        }
    }

    pub(in crate::svm_uefi) fn count(&self) -> usize {
        self.all.count()
    }

    pub(in crate::svm_uefi) fn into_result(self) -> Result<String, String> {
        self.run
            .into_inner()
            .result
            .expect("the guest ends with a result")
    }

    pub(super) fn lock(&self) -> crate::sync::SpinMutexGuard<'_, Run<'a>> {
        if let Some(run) = self.run.try_lock() {
            return run;
        }
        let since = unsafe { _rdtsc() };
        let run = self.run.lock();
        let ticks = unsafe { _rdtsc() }.saturating_sub(since);
        LOCK_WAITS.fetch_add(1, Ordering::Relaxed);
        LOCK_WAIT_TICKS.fetch_add(ticks, Ordering::Relaxed);
        LONGEST_LOCK_WAIT_TICKS.fetch_max(ticks, Ordering::Relaxed);
        self.start.part(Part::Lock, || self.ns(ticks));
        run
    }

    pub(super) fn ns(&self, ticks: u64) -> u64 {
        ticks.saturating_mul(1000) / (self.tsc_hz / 1_000_000).max(1)
    }

    pub(super) fn ns_since(&self, began: u64) -> u64 {
        // SAFETY: the instruction only reads the clock of this processor.
        self.ns(unsafe { _rdtsc() }.saturating_sub(began))
    }

    pub(in crate::svm_uefi) fn step(&self, id: usize, core: &mut Turn) -> Slice {
        // SAFETY: see above.
        let began = unsafe { _rdtsc() };
        let cycles = self.start.cycles(cpu::cycles);
        self.start.wants(svm_smp::wanted_clock);
        let slice = self.work(id, core);
        self.start
            .ran(self.ns_since(began), cpu::cycles_since(cycles));
        if matches!(slice, Slice::Rest { .. }) {
            self.start.sleeps(id as u8, || false, cpu::now_nanos);
        }
        slice
    }

    pub(super) fn compute_fast_deadlines(
        &self,
        run: &Run<'_>,
        id: usize,
    ) -> (u64, Option<u64>, u32) {
        run.now.as_ref().map_or((0, None, 4u32), |boot| {
            let p_ref = unsafe { self.all.at(id) };
            let now_ns = cpu::now_nanos();
            let slice_rem_ns =
                SLICE_BUDGET_NS.saturating_sub(now_ns.saturating_sub(p_ref.slice_start_ns));
            let hpet_rem_ns = boot
                .exec
                .hpet
                .next_irq_ns()
                .map_or(u64::MAX, |due| due.saturating_sub(now_ns));
            let e1000_rem_ns = boot
                .exec
                .e1000
                .irq_due_ns()
                .map_or(u64::MAX, |due| due.saturating_sub(now_ns));
            let deadline_rem_ns = run
                .guest
                .deadline_ns
                .map_or(u64::MAX, |dl| dl.saturating_sub(now_ns));
            let need_periph_poll = id == 0 || (boot.halted & 1) != 0;
            let host_cap_ms = if need_periph_poll
                && (boot.exec.e1000.link_up()
                    || run.guest.window_sess.is_some()
                    || run.guest.cfg.role == Role::Preparation)
            {
                2
            } else {
                4
            };
            let hw_cap_ns = slice_rem_ns
                .min(hpet_rem_ns)
                .min(e1000_rem_ns)
                .min(deadline_rem_ns);
            let now_tsc = unsafe { _rdtsc() };
            let lapic_due = boot.apics[id]
                .lapic
                .next_timer_deadline()
                .unwrap_or(u64::MAX);
            let to_tsc = |ns: u64| {
                now_tsc.saturating_add(
                    (u128::from(ns) * u128::from(self.tsc_hz) / 1_000_000_000) as u64,
                )
            };
            let hw_dl = Some(to_tsc(hw_cap_ns).min(lapic_due));
            let fast_dl = if boot.wants_still
                || boot.periph_dirty
                || run.guest.cfg.role == Role::Preparation
                || boot.exec.eth_bridge.has_local_rx()
                || UEFI_STORE_REQ.load(Ordering::Acquire)
            {
                0
            } else {
                let periph_rem_ns = if need_periph_poll {
                    PERIPH_POLL_INTERVAL_NS
                        .saturating_sub(now_ns.saturating_sub(boot.last_periph_poll_ns))
                } else {
                    u64::MAX
                };
                let cap_ns = hw_cap_ns.min(periph_rem_ns);
                if cap_ns == 0 {
                    0
                } else {
                    to_tsc(cap_ns).min(lapic_due)
                }
            };
            (fast_dl, hw_dl, host_cap_ms)
        })
    }
}

impl PooledGuest for PooledRun<'_> {
    fn run(&self, id: usize, turn: &mut Turn) -> YieldOutcome {
        while !self.stop.load(Ordering::Acquire) {
            turn.sync_clock();
            match self.step(id, turn) {
                Slice::Preempted if turn.must_leave(u64::MAX) => {
                    // A preparation has a time limit. The time without a core does not count.
                    if id == 0 {
                        self.lock().guest.stood_ns = Some(cpu::now_nanos());
                    }
                    return YieldOutcome::Preempted;
                }
                Slice::Preempted => {}
                Slice::Rest { until_ns } => {
                    let rest_ns = until_ns
                        .saturating_sub(cpu::now_nanos())
                        .min(LONGEST_REST_NS);
                    let ticks =
                        (u128::from(rest_ns) * u128::from(cpu::tsc_hz()) / 1_000_000_000) as u64;
                    return YieldOutcome::Halted {
                        deadline_tsc: Some(unsafe { _rdtsc() }.saturating_add(ticks)),
                    };
                }
                Slice::Ended => {
                    self.ended.store(true, Ordering::Release);
                    crate::smp::wake_bsp();
                    break;
                }
            }
        }
        YieldOutcome::Exited
    }

    fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }
}
