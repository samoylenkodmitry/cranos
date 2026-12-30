use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::global_timer_owner::GlobalTimerOwner;
use cranos_runtime::guest_apics::Start;
use cranos_runtime::start_reads::end_of_start;

use crate::cpu;
use crate::kprintln;
use crate::live_window;
use crate::svm_smp::Turn;
use crate::svm_uefi::api::{
    Boot, Guest, OTHERS_NEED_MEMORY, PERIPH_POLL_INTERVAL_NS, Role, Slice, UEFI_GIVES_MEMORY,
    UEFI_GRACEFUL_SHUTDOWN_REQ, UEFI_HOST_WAKES, UEFI_STOP_REQ, UEFI_WAKES,
};
use crate::svm_uefi::platform::record_fatal_cow_stop;
use crate::svm_uefi::processors::{Processor, Processors};

impl Guest<'_> {
    pub(in crate::svm_uefi) fn before(
        &mut self,
        b: &mut Boot,
        all: &Processors,
        p: &mut Processor,
        core: &mut Turn,
    ) -> Result<Option<Slice>, String> {
        let me = p.id;
        let cfg = self.cfg;
        let boot_start_ns = b.boot_start_ns;
        let base_int_ctl = self.base_int_ctl;
        match b.apics[me].start {
            Start::Runs => {}
            Start::At(page) => {
                // SAFETY: the processor is outside of the guest.
                unsafe { p.start_at(page, base_int_ctl) };
                b.apics[me].start = Start::Runs;
            }
            Start::Waits => {
                if b.wants_still {
                    b.apics.wake(0);
                }
                b.still |= 1 << me;
                b.halted |= 1 << me;
                return Ok(Some(Slice::Rest { until_ns: u64::MAX }));
            }
        }
        let exits = self.exits;
        p.wakes = UEFI_WAKES[me].load(Ordering::Acquire);
        let new_host_wakes = UEFI_HOST_WAKES.load(Ordering::Acquire);
        let host_wake_changed = new_host_wakes != b.host_wakes;
        if UEFI_STOP_REQ.load(Ordering::Acquire) {
            b.shutdown_reason = String::from("stopped by user");
            return Ok(Some(Slice::Ended));
        }
        if let Some(reject) = self.disk.fatal_cow_reject() {
            let (reason, diag) = record_fatal_cow_stop(self.overlay_id, reject, &self.disk);
            b.shutdown_reason = reason;
            self.last_error = diag;
            return Ok(Some(Slice::Ended));
        }
        // A program that starts needs this memory. It has no window yet, so the preparation would stand
        // still below and never see the request.
        if UEFI_GIVES_MEMORY.load(Ordering::Acquire) {
            return Err(String::from(OTHERS_NEED_MEMORY));
        }
        // A program of the person starts on the same processor, so the preparation stands still.
        if cfg.role == Role::Preparation
            && p.slice_exits == 0
            && crate::core_tls::is_bsp()
            && !crate::win_agent_host::is_waited_for()
            && self
                .give_way
                .waits(cpu::now_nanos(), live_window::is_starting())
        {
            self.stood_ns = Some(cpu::now_nanos());
            p.hlt.on_yield();
            return Ok(Some(Slice::Preempted));
        }
        if UEFI_GRACEFUL_SHUTDOWN_REQ.load(Ordering::Acquire)
            && UEFI_GRACEFUL_SHUTDOWN_REQ.swap(false, Ordering::AcqRel)
            && b.exec.acpi_pm.press_power_button()
            && let Some(deliv) = b.exec.ioapic.pulse_irq(9)
        {
            b.apics.from_ioapic(deliv);
        }
        let now_ns = cpu::now_nanos();
        if self.deadline_ns.is_some_and(|dl| now_ns >= dl) {
            b.shutdown_reason = String::from("timeout");
            return Ok(Some(Slice::Ended));
        }
        if !b.logged_mmio && self.agent_host.first_picture_ns().is_some() {
            b.logged_mmio = true;
            let c = b.mmio_counts;
            let lapic = c.lapic_timer + c.lapic_eoi + c.lapic_tpr + c.lapic_icr + c.lapic_other;
            let hpet = c.hpet_cnt + c.hpet_other;
            kprintln!(
                "[uefi-mmio] lapic={lapic} (timer={} eoi={} tpr={} icr={} other={}) hpet={hpet} (cnt={}) nvme={} e1000={} ioapic={} xhci={} ecam={} other={}",
                c.lapic_timer,
                c.lapic_eoi,
                c.lapic_tpr,
                c.lapic_icr,
                c.lapic_other,
                c.hpet_cnt,
                c.nvme,
                c.e1000,
                c.ioapic,
                c.xhci,
                c.ecam,
                c.other
            );
        }
        // `StartPages` runs synchronously before VMRUN #1, so learn the pages dirtied up to
        // `first_picture` instead of waiting +1 s for post-picture background churn. Headless
        // starts without a window still fall back to the 30 s `end_of_start(boot_start_ns, None)`.
        if b.looks_at_start
            && (self.agent_host.first_picture_ns().is_some()
                || now_ns >= end_of_start(boot_start_ns, None))
        {
            b.looks_at_start = false;
            if let Some(copy) = &b.copy {
                b.pending_learn = Some((alloc::sync::Arc::clone(copy), b.npt.changed_pages()));
            }
        }
        let need_periph_poll =
            GlobalTimerOwner::primary_running_vcpu(me, b.halted, b.apics.count()) == me;
        let poll_periph = host_wake_changed
            || b.periph_dirty
            || cfg.role == Role::Preparation
            || b.exec.eth_bridge.has_local_rx()
            || self.agent_host.has_pending_work()
            || self
                .agent_host
                .next_work_ns()
                .is_some_and(|due| now_ns >= due)
            || b.exec.e1000.irq_due_ns().is_some_and(|due| now_ns >= due)
            || (need_periph_poll
                && (p.slice_exits == 0
                    || p.hlt.is_halted()
                    || now_ns.saturating_sub(b.last_periph_poll_ns) >= PERIPH_POLL_INTERVAL_NS));
        if poll_periph {
            b.periph_dirty = false;
            b.host_wakes = new_host_wakes;
            b.last_periph_poll_ns = now_ns;
            // Advance the VM-private Windows multi-window agent (TCP framing, DesktopReady gating,
            // queued launches, and Wire ABI v2 window events).
            self.agent_host
                .poll(self.win_binding, &mut b.exec.eth_bridge, now_ns);
            if !self.has_memory && (self.agent_host.is_ready() || self.frames_presented > 0) {
                crate::guest_room::started(self.session_id);
                self.has_memory = true;
            }
            if let Some(slice) = self.poll_preparation(b, p, me, now_ns) {
                return Ok(Some(slice));
            }
            for rel_key in self.agent_host.take_desktop_key_releases() {
                b.exec.legacy.ps2.push_evdev_key(rel_key, false);
                if let Some(gsi) = b.exec.legacy.ps2.take_pending_irq()
                    && let Some(deliv) = b.exec.ioapic.pulse_irq(gsi)
                {
                    b.apics.from_ioapic(deliv);
                }
            }
            self.poll_window_and_present(b, now_ns);
            self.poll_network(b, p, now_ns);
        }

        if let Some(slice) = self.prepare_irq_and_halt(b, all, p, now_ns) {
            return Ok(Some(slice));
        }
        self.commit_vmcb_entry(b, all, p, core, exits);
        Ok(None)
    }
}
