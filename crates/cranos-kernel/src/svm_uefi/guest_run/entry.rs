use alloc::string::String;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::global_timer_owner::GlobalTimerOwner;
use cranos_runtime::guest_apics::{Apic, Start};
use cranos_runtime::start_reads::end_of_start;
use cranos_runtime::vlapic::VcpuEntryAction;

use crate::cpu;
use crate::kprintln;
use crate::live_window;
use crate::svm::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, SAVE_RFLAGS, VMCB_CLEAN, VMCB_CLEAN_INTERCEPTS,
    VMCB_CLEAN_NP, VMCB_CLEAN_TPR_IRQ, VMCB_EVENTINJ, VMCB_INT_CTL, VMCB_INT_SHADOW,
    VMCB_INTERCEPT_MISC1, VMCB_TLB_CONTROL, rd_u32, rd_u64, rdmsr, wr_u8, wr_u32, wr_u64, wrmsr,
};
use crate::svm_smp::Turn;

use super::super::api::*;
use super::super::platform::*;
use super::super::processors::*;
use super::lazy_eoi::{arm_lazy_eoi, sync_lazy_eoi};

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
        let (vmcb, boot_start_ns) = (p.vmcb, b.boot_start_ns);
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

        // Advance Virtual LAPIC + HPET timers, sync guest CR8 (V_TPR), and check pending interrupts.
        let now_tsc = unsafe { _rdtsc() };
        let cur_int_ctl = unsafe { rd_u32(vmcb, VMCB_INT_CTL) };
        let v_tpr = cur_int_ctl & 0xF;
        let _ = b.apics[me].lapic.write32(0x80, v_tpr << 4, now_tsc);
        if let Some(vec) = b.apics[me].lapic.poll_timer(now_tsc) {
            b.apics.raise(me, vec);
        }
        for gsi in b.exec.hpet.poll_irqs(now_ns).into_iter().flatten() {
            if let Some(deliv) = b.exec.ioapic.pulse_irq(gsi) {
                b.apics.from_ioapic(deliv);
            }
        }
        let rflags = unsafe { rd_u64(vmcb, SAVE_RFLAGS) };
        let shadow = unsafe { rd_u64(vmcb, VMCB_INT_SHADOW) };
        let mut eventinj_valid = (unsafe { rd_u64(vmcb, VMCB_EVENTINJ) } & (1 << 31)) != 0;
        if me != 0 && b.wants_still && shadow & 1 == 0 && !eventinj_valid {
            // The first processor stores the guest. When it cannot, this one goes on.
            b.still |= 1 << me;
            b.apics.wake(0);
            p.hlt.on_yield();
            return Ok(Some(Slice::Rest { until_ns: u64::MAX }));
        }
        sync_lazy_eoi(
            &mut b.npt,
            &b.guest_mem,
            b.vm_id,
            b.exec.hyperv.vp_assist_page_msr,
            &mut b.apics,
            p,
            false,
        );
        let Apic {
            lapic, irr, nmi, ..
        } = &mut b.apics[me];
        if *nmi && !eventinj_valid && shadow & 1 == 0 {
            *nmi = false;
            unsafe { wr_u64(vmcb, VMCB_EVENTINJ, INJECT_NMI) };
            eventinj_valid = true;
        }
        let entry = p
            .hlt
            .prepare_entry(lapic, irr, rflags, shadow, eventinj_valid);
        // A guest without an event on its way is between two instructions, so CranOS can store it now.
        let between = shadow & 1 == 0
            && !eventinj_valid
            && !matches!(
                entry,
                VcpuEntryAction::Run {
                    inject_vector: Some(_),
                    ..
                }
            );
        if me != 0 && between && entry == VcpuEntryAction::StayHalted {
            b.still |= 1 << me;
        }
        let wants_store = me == 0 && between && UEFI_STORE_REQ.load(Ordering::Acquire);
        let others_stand = b.still.count_ones() as usize + 1 == b.apics.count();
        if wants_store && !others_stand {
            // This processor goes on until the last one of the other ones wakes it.
            if !core::mem::replace(&mut b.wants_still, true) {
                b.apics.wake_all();
            }
        } else if wants_store && let Some(slice) = self.try_store_guest(b, all, p) {
            return Ok(Some(slice));
        }
        match entry {
            VcpuEntryAction::StayHalted if me != 0 => {
                p.hlt.on_yield();
                let mut until_ns = self.timer_ns(b, p, now_ns).unwrap_or(u64::MAX);
                // The first processor does not know the work of the devices since its last look.
                let work_ns = self.device_work_ns(b, now_ns);
                let cover_work = b.global_timer.needs_cover(work_ns);
                if cover_work
                    || self
                        .rests_until_ns
                        .is_some_and(|known_ns| work_ns < known_ns)
                {
                    until_ns = until_ns.min(work_ns);
                }
                if cover_work {
                    b.global_timer.note_halted(me, until_ns);
                }
                p.long_rest = Some(now_ns + LONGEST_REST_NS).filter(|&ends_ns| ends_ns < until_ns);
                p.overslept = false;
                return Ok(Some(Slice::Rest { until_ns }));
            }
            VcpuEntryAction::StayHalted => {
                self.report(b, p, now_ns, false);
                p.hlt.on_yield();
                let yield_t0 = cpu::now_nanos();
                self.yielded_ns = Some(yield_t0);
                self.rests_empty = !self.has_event();
                let until_ns = self.next_work_ns(b, p, yield_t0);
                b.global_timer.note_halted(me, until_ns);
                p.long_rest =
                    Some(yield_t0 + LONGEST_REST_NS).filter(|&ends_ns| ends_ns < until_ns);
                p.overslept = false;
                self.rests_until_ns = Some(until_ns);
                return Ok(Some(Slice::Rest { until_ns }));
            }
            VcpuEntryAction::Run {
                inject_vector,
                arm_vintr,
            } => {
                if core::mem::take(&mut p.overslept)
                    && let Some(vector) = inject_vector.or(arm_vintr.map(|(vector, _)| vector))
                {
                    self.unseen_events += 1;
                    if self.unseen_events <= MOST_UNSEEN_LINES {
                        kprintln!("[uefi] processor {me} slept over the interrupt {vector:#x}");
                    }
                }
                p.long_rest = None;
                let (want_misc1, want_int_ctl) = if let Some(vec) = inject_vector {
                    if p.lazy_eoi_active {
                        sync_lazy_eoi(
                            &mut b.npt,
                            &b.guest_mem,
                            b.vm_id,
                            b.exec.hyperv.vp_assist_page_msr,
                            &mut b.apics,
                            p,
                            true,
                        );
                    } else if b.apics[me].lapic.isr_count() == 1
                        && b.apics[me].irr == [0; 4]
                        && !b.exec.ioapic.needs_eoi(vec)
                    {
                        arm_lazy_eoi(
                            &mut b.npt,
                            &b.guest_mem,
                            b.vm_id,
                            b.exec.hyperv.vp_assist_page_msr,
                            p,
                        );
                    }
                    unsafe { wr_u64(vmcb, VMCB_EVENTINJ, (1u64 << 31) | u64::from(vec)) };
                    (BASE_MISC1_INTERCEPTS, base_int_ctl | v_tpr)
                } else {
                    if p.lazy_eoi_active && b.apics[me].irr != [0; 4] {
                        sync_lazy_eoi(
                            &mut b.npt,
                            &b.guest_mem,
                            b.vm_id,
                            b.exec.hyperv.vp_assist_page_msr,
                            &mut b.apics,
                            p,
                            true,
                        );
                    }
                    if let Some((vec, ignore_tpr)) = arm_vintr {
                        let ign = if ignore_tpr { 1 << 20 } else { 0 };
                        let arm =
                            base_int_ctl | (1 << 8) | (u32::from(vec >> 4) << 16) | ign | v_tpr;
                        (BASE_MISC1_INTERCEPTS | INTERCEPT_VINTR, arm)
                    } else {
                        (BASE_MISC1_INTERCEPTS, base_int_ctl | v_tpr)
                    }
                };
                unsafe {
                    if rd_u32(vmcb, VMCB_INTERCEPT_MISC1) != want_misc1 {
                        wr_u32(vmcb, VMCB_INTERCEPT_MISC1, want_misc1);
                        p.vmcb_clean &= !VMCB_CLEAN_INTERCEPTS;
                    }
                    if cur_int_ctl != want_int_ctl {
                        wr_u32(vmcb, VMCB_INT_CTL, want_int_ctl);
                        p.vmcb_clean &= !VMCB_CLEAN_TPR_IRQ;
                    }
                }
            }
        }

        // Run one VMRUN hardware step (cooperative BSP VMs MUST keep VMCB_CLEAN=0 and SVME=1).
        unsafe {
            if core.worker.is_none() {
                // Another guest of the desktop core can have used its own page before this step.
                let cur_efer = rdmsr(MSR_EFER);
                if (cur_efer & EFER_SVME) == 0 {
                    wrmsr(MSR_EFER, cur_efer | EFER_SVME);
                }
                wrmsr(MSR_VM_HSAVE_PA, core.hsave_pa);
            }
            // A piece of memory moved from the copy to this container. The old place must not stay in use.
            let mut need_tlb_flush = false;
            if b.npt.cow_fault_count() != p.flushed_moves {
                p.flushed_moves = b.npt.cow_fault_count();
                need_tlb_flush = true;
            }
            if exits == 0 {
                let total_us = cpu::now_nanos().saturating_sub(self.called_ns) / 1000;
                UEFI_STATUS.lock().start_us = total_us;
                if let Some(s) = b.start_prebuilt.take() {
                    kprintln!(
                        "[uefi-start] total={}us prep={}us copy={}us yield={}us({}) runs={} copy_mib={} known_pages={} flash={}us devices={}us",
                        total_us,
                        s.prep_us,
                        s.copy_us,
                        s.yield_us,
                        s.yields,
                        s.runs,
                        s.copy_bytes >> 20,
                        s.known_pages,
                        b.start_flash_us,
                        b.start_devices_us
                    );
                }
            }
            b.still &= !(1 << me);
            b.halted &= !(1 << me);
            // Another processor waits from here to the end of the run, so nothing between them takes the lock.
            if all.enters(p, core) {
                need_tlb_flush = true;
            }
            if need_tlb_flush {
                wr_u8(vmcb, VMCB_TLB_CONTROL, self.flush_tlb_ctrl);
                p.vmcb_clean &= !VMCB_CLEAN_NP;
            }
            wr_u32(
                vmcb,
                VMCB_CLEAN,
                if core.worker.is_some() && self.vmcb_clean_supported {
                    p.vmcb_clean
                } else {
                    0
                },
            );
        }
        Ok(None)
    }
}
