use core::cell::UnsafeCell;
use core::sync::atomic::Ordering;

use cranos_runtime::start_record::Clock;
use cranos_runtime::vcpu_sched::{DEFAULT_SLICE_US, YieldOutcome};

use crate::svm_smp::{ApHostTimer, SmpShared, VcpuExecContext};

use super::state::{is_worker_draining_fast, needs_worker_now};

pub(crate) trait PooledGuest: Sync {
    fn run(&self, vcpu_id: usize, turn: &mut Turn) -> YieldOutcome;
    fn stop(&self);
}

pub(crate) struct Turn {
    pub(crate) worker: Option<usize>,
    pub(crate) apic_id: u32,
    pub(crate) hsave_pa: u64,
    pub(crate) host_vmcb_pa: u64,
    pub(crate) asid: u32,
    pub(crate) flush: bool,
    pub(crate) policy_epoch: u64,
    pub(crate) host_timer: ApHostTimer,
    pub(crate) host_ticks_per_ms: u32,
}

impl Turn {
    #[inline]
    pub(crate) fn sync_clock(&mut self) {
        crate::power::sync_current_core_policy(&mut self.policy_epoch);
    }

    #[inline]
    pub(crate) fn note_intr_exit(&mut self) {
        if let ApHostTimer::Oneshot {
            expired_possible, ..
        } = &mut self.host_timer
        {
            *expired_possible = true;
        }
    }

    #[inline]
    pub(crate) fn sync_oneshot_timer(
        &mut self,
        now_tsc: u64,
        deadline_tsc: Option<u64>,
        tsc_hz: u64,
        cap_ms: u32,
    ) {
        if self.worker.is_none() || self.host_ticks_per_ms == 0 {
            return;
        }
        let cap_ms = cap_ms.max(1);
        let same_running = |cur: ApHostTimer, want_dl: Option<u64>| {
            matches!(
                cur,
                ApHostTimer::Oneshot {
                    deadline_tsc: cur_dl,
                    horizon_ms: cur_h,
                    expired_possible: true,
                } if cur_dl == want_dl && cur_h == cap_ms
            ) && crate::smp::ap_oneshot_timer_running()
        };
        if let Some(deadline) = deadline_tsc
            && let Some(ticks) = cranos_runtime::vlapic::oneshot_host_lapic_ticks(
                deadline.saturating_sub(now_tsc),
                tsc_hz,
                self.host_ticks_per_ms,
                cap_ms,
            )
        {
            let desired = ApHostTimer::Oneshot {
                deadline_tsc: Some(deadline),
                horizon_ms: cap_ms,
                expired_possible: false,
            };
            if self.host_timer != desired {
                if !same_running(self.host_timer, Some(deadline)) {
                    crate::smp::arm_ap_oneshot_timer_ticks(ticks);
                }
                self.host_timer = desired;
            }
            return;
        }
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: None,
            horizon_ms: cap_ms,
            expired_possible: false,
        };
        if self.host_timer != desired {
            if !same_running(self.host_timer, None) {
                crate::smp::arm_ap_oneshot_timer_ticks(
                    self.host_ticks_per_ms.saturating_mul(cap_ms).max(1),
                );
            }
            self.host_timer = desired;
        }
    }

    pub(crate) fn must_leave(&self, ran_ns: u64) -> bool {
        self.worker.is_some_and(|worker| {
            is_worker_draining_fast(worker)
                || ran_ns >= DEFAULT_SLICE_US * 1000 && needs_worker_now()
        })
    }
}

pub(crate) fn wanted_clock() -> Clock {
    let power = crate::power::snapshot();
    Clock {
        mhz: power.pstate_mhz,
        boost: power.boost_enabled,
        celsius: power.temp_c.unwrap_or(0),
    }
}

#[derive(Clone, Copy)]
pub(super) enum PooledVm {
    Linux {
        shared: *const SmpShared<'static>,
        vcpus: *const [UnsafeCell<VcpuExecContext>],
    },
    Other(*const dyn PooledGuest),
}

impl PooledVm {
    pub(super) unsafe fn stop(self) {
        match self {
            Self::Linux { shared, .. } => unsafe { &*shared }.stop.store(true, Ordering::Release),
            Self::Other(guest) => unsafe { &*guest }.stop(),
        }
    }
}

pub(super) struct PooledVmEntry {
    pub(super) guest: PooledVm,
    pub(super) vcpu_count: usize,
}

unsafe impl Send for PooledVmEntry {}
unsafe impl Sync for PooledVmEntry {}
