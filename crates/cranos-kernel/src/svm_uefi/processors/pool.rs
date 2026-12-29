use alloc::string::String;
use alloc::sync::Arc;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::global_timer_owner::GlobalTimerOwner;
use cranos_runtime::start_record::{Part, StartRecord};
use cranos_runtime::vcpu_sched::YieldOutcome;

use super::super::api::{LONGEST_REST_NS, PERIPH_POLL_INTERVAL_NS, Role, Slice, UEFI_STORE_REQ};
use super::policy::LOCK_WAIT_COUNTERS;
use super::run::Run;
use super::vcpu::Processors;
use crate::cpu;
use crate::svm::HostXsaveCaps;
use crate::svm_smp::{self, PooledGuest, Turn};
use crate::sync::{CachePadded, SpinMutex};

pub(super) struct FastWindow {
    pub(super) fast_deadline_tsc: u64,
    pub(super) host_timer_deadline_tsc: Option<u64>,
    pub(super) host_timer_cap_ms: u32,
    pub(super) irr_unmask_prio: u8,
    pub(super) fast_eoi_safe: bool,
    pub(super) nvme_bar: u64,
    pub(super) xhci_bar: u64,
}

impl Default for FastWindow {
    fn default() -> Self {
        Self {
            fast_deadline_tsc: 0,
            host_timer_deadline_tsc: None,
            host_timer_cap_ms: 4,
            irr_unmask_prio: 16,
            fast_eoi_safe: false,
            nvme_bar: 0,
            xhci_bar: 0,
        }
    }
}

pub(in crate::svm_uefi) struct PooledRun<'a> {
    pub(super) run: CachePadded<SpinMutex<Run<'a>>>,
    pub(super) all: Processors,
    pub(super) host_xsave: Option<HostXsaveCaps>,
    pub(super) vmcb_clean_supported: bool,
    pub(super) flush_tlb_ctrl: u8,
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
        LOCK_WAIT_COUNTERS.reset();
        Self {
            host_xsave: run.guest.host_xsave,
            vmcb_clean_supported: run.guest.vmcb_clean_supported,
            flush_tlb_ctrl: run.guest.flush_tlb_ctrl,
            host_ucode_rev: run.guest.host_ucode_rev,
            tsc_hz: run.guest.tsc_hz,
            start,
            run: CachePadded::new(SpinMutex::new(run)),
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
        LOCK_WAIT_COUNTERS.record(ticks);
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

    pub(super) fn global_deadline_ns(run: &Run<'_>) -> Option<u64> {
        let boot = run.now.as_ref()?;
        [
            boot.exec.hpet.next_irq_ns(),
            boot.exec.e1000.irq_due_ns(),
            run.guest.deadline_ns,
            run.guest.agent_host.next_work_ns(),
        ]
        .into_iter()
        .flatten()
        .min()
    }

    pub(super) fn compute_fast_deadlines(&self, run: &mut Run<'_>, id: usize) -> FastWindow {
        let global_dl_ns = Self::global_deadline_ns(run);
        let guest_role = run.guest.cfg.role;
        let has_window_sess = run.guest.window_sess.is_some();
        let agent_has_pending = run.guest.agent_host.has_pending_work();
        run.now.as_mut().map_or_else(FastWindow::default, |boot| {
            let p_ref = unsafe { self.all.at(id) };
            let now_tsc = unsafe { _rdtsc() };
            let due_ns_to_tsc = |due_ns: u64| -> u64 {
                let off_ns = due_ns.saturating_sub(boot.boot_start_ns);
                boot.boot_start_tsc.saturating_add(
                    (u128::from(off_ns) * u128::from(self.tsc_hz) / 1_000_000_000) as u64,
                )
            };
            let need_periph_poll =
                GlobalTimerOwner::primary_running_vcpu(id, boot.halted, self.all.count()) == id;
            let host_timer_cap_ms = if need_periph_poll
                && (boot.exec.e1000.link_up() || has_window_sess || guest_role == Role::Preparation)
            {
                2
            } else {
                4
            };
            let claimed_global_tsc = boot
                .global_timer
                .claim_for_vmrun(id, global_dl_ns)
                .map(due_ns_to_tsc);
            let lapic_dl = boot.apics[id].lapic.next_timer_deadline();
            let slice_dl = p_ref.slice_deadline_tsc;
            let earliest_hw_tsc = [Some(slice_dl), lapic_dl, claimed_global_tsc]
                .into_iter()
                .flatten()
                .min()
                .unwrap_or(u64::MAX);
            let cap_tsc = (u128::from(host_timer_cap_ms) * u128::from(self.tsc_hz) / 1000) as u64;
            // Keep `host_timer_deadline_tsc` anchored to stable event timestamps (or `None` when
            // beyond `host_timer_cap_ms`) so `Turn::sync_oneshot_timer` skips redundant LAPIC writes.
            let host_timer_deadline_tsc =
                (earliest_hw_tsc < now_tsc.saturating_add(cap_tsc)).then_some(earliest_hw_tsc);
            let fast_deadline_tsc = if boot.wants_still
                || boot.periph_dirty
                || guest_role == Role::Preparation
                || boot.exec.eth_bridge.has_local_rx()
                || agent_has_pending
                || UEFI_STORE_REQ.load(Ordering::Acquire)
            {
                0
            } else {
                let periph_dl = if need_periph_poll {
                    due_ns_to_tsc(
                        boot.last_periph_poll_ns
                            .saturating_add(PERIPH_POLL_INTERVAL_NS),
                    )
                } else {
                    u64::MAX
                };
                let dl = earliest_hw_tsc.min(periph_dl);
                if dl <= now_tsc { 0 } else { dl }
            };
            let apic = &boot.apics[id];
            FastWindow {
                fast_deadline_tsc,
                host_timer_deadline_tsc,
                host_timer_cap_ms,
                irr_unmask_prio: apic.lapic.tpr_drop_unmask_prio(&apic.irr),
                fast_eoi_safe: !p_ref.lazy_eoi_active
                    && apic.irr == [0; 4]
                    && apic
                        .lapic
                        .highest_isr()
                        .is_some_and(|vec| !boot.exec.ioapic.needs_eoi(vec)),
                nvme_bar: boot.exec.pci.nvme_bar(),
                xhci_bar: boot.exec.pci.xhci_bar(),
            }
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
