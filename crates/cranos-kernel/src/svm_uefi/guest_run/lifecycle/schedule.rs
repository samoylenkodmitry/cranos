use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::start_reads::end_of_start;

use crate::cpu;
use crate::live_window;

use super::super::super::api::{
    Boot, FB_PRESENT_INTERVAL_NS, Guest, LOOK_AGAIN_NS, Role, SLICE_BUDGET_NS, UEFI_WAKES,
};
use super::super::super::processors::Processor;

impl Guest<'_> {
    pub(in crate::svm_uefi) fn go_on(&mut self, p: &mut Processor) {
        let now_ns = cpu::now_nanos();
        let now_tsc = unsafe { _rdtsc() };
        let slice_ticks =
            (u128::from(SLICE_BUDGET_NS) * u128::from(self.tsc_hz) / 1_000_000_000) as u64;
        (p.slice_start_ns, p.slice_deadline_tsc, p.slice_exits) =
            (now_ns, now_tsc.saturating_add(slice_ticks), 0);
        // An event is there shortly before its wake. The processor can come at this moment for its own work, so it reads
        // the wakes last.
        let has_event = p.id == 0 && self.has_event();
        let woken = UEFI_WAKES[p.id].load(Ordering::Acquire) != p.wakes;
        // Many wakes come for an interrupt that the processor found itself before. Such a rest ends early.
        p.overslept = p.long_rest.is_some_and(|ends_ns| now_ns >= ends_ns) && !woken && !has_event;
        if p.id != 0 {
            return;
        }
        self.unseen_events +=
            u64::from(core::mem::take(&mut self.rests_empty) && !woken && has_event);
        self.rests_until_ns = None;
        if let Some(since) = self.yielded_ns.take() {
            let gap_ns = now_ns.saturating_sub(since);
            self.yield_count = self.yield_count.saturating_add(1);
            self.yield_wait_ns = self.yield_wait_ns.saturating_add(gap_ns);
            self.max_yield_gap_ns = self.max_yield_gap_ns.max(gap_ns);
        }
        if let Some(since) = self.stood_ns.take() {
            self.preparation.stood_still(now_ns.saturating_sub(since));
        }
    }

    pub(in crate::svm_uefi) fn has_event(&self) -> bool {
        self.window_sess
            .as_ref()
            .is_some_and(|sess| live_window::has_events(sess.0))
            || self
                .net_lease
                .as_ref()
                .is_some_and(|lease| crate::net::guest::readable(lease.binding()))
    }

    pub(in crate::svm_uefi) fn next_work_ns(&self, b: &Boot, p: &Processor, now_ns: u64) -> u64 {
        self.timer_ns(b, p, now_ns)
            .unwrap_or(u64::MAX)
            .min(self.device_work_ns(b, now_ns))
    }

    pub(in crate::svm_uefi) fn timer_ns(
        &self,
        b: &Boot,
        p: &Processor,
        now_ns: u64,
    ) -> Option<u64> {
        b.apics[p.id].lapic.next_timer_deadline().map(|tsc| {
            let ticks = u128::from(tsc.saturating_sub(unsafe { _rdtsc() }));
            now_ns.saturating_add((ticks * 1_000_000_000 / u128::from(self.tsc_hz)) as u64)
        })
    }

    pub(in crate::svm_uefi) fn device_work_ns(&self, b: &Boot, now_ns: u64) -> u64 {
        let waits = b.exec.eth_bridge.has_local_rx()
            || self.agent_host.has_pending_work()
            || !self.rests_empty;
        let shows_screen = self.window_sess.is_some()
            && (b.exec.vbe.enable & 1) != 0
            && (self.cfg.role != Role::Programs || self.agent_host.shows_desktop());
        let network = match &self.net_lease {
            Some(lease) => crate::net::guest::next_look_ns(lease.binding(), now_ns),
            None => self.may_leave.then(|| self.net_recovery.next_retry_ns()),
        };
        let times = [
            b.exec.hpet.next_irq_ns(),
            b.exec.e1000.irq_due_ns(),
            network,
            self.agent_host.next_work_ns(),
            self.deadline_ns,
            waits.then(|| now_ns + LOOK_AGAIN_NS),
            (shows_screen && b.draws).then(|| b.last_fb_present_ns + FB_PRESENT_INTERVAL_NS),
            b.looks_at_start.then(|| {
                self.agent_host
                    .first_picture_ns()
                    .unwrap_or_else(|| end_of_start(b.boot_start_ns, None))
            }),
            (self.cfg.role == Role::Preparation).then(|| self.preparation.next_look_ns()),
        ];
        times.into_iter().flatten().min().unwrap_or(u64::MAX)
    }
}
