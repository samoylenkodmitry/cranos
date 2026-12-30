use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_apics::Apic;
use cranos_runtime::vlapic::VcpuEntryAction;

use crate::cpu;
use crate::kprintln;
use crate::svm::{
    SAVE_RFLAGS, VMCB_CLEAN_INTERCEPTS, VMCB_CLEAN_TPR_IRQ, VMCB_EVENTINJ, VMCB_INT_CTL,
    VMCB_INT_SHADOW, VMCB_INTERCEPT_MISC1, rd_u32, rd_u64, wr_u32, wr_u64,
};
use crate::svm_uefi::api::{
    BASE_MISC1_INTERCEPTS, Boot, Guest, INJECT_NMI, INTERCEPT_VINTR, LONGEST_REST_NS,
    MOST_UNSEEN_LINES, Slice, UEFI_STORE_REQ,
};
use crate::svm_uefi::processors::{Processor, Processors};

use super::super::lazy_eoi::{arm_lazy_eoi, sync_lazy_eoi};

impl Guest<'_> {
    pub(super) fn prepare_irq_and_halt(
        &mut self,
        b: &mut Boot,
        all: &Processors,
        p: &mut Processor,
        now_ns: u64,
    ) -> Option<Slice> {
        let me = p.id;
        let vmcb = p.vmcb;
        let base_int_ctl = self.base_int_ctl;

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
            return Some(Slice::Rest { until_ns: u64::MAX });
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
            return Some(slice);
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
                return Some(Slice::Rest { until_ns });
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
                return Some(Slice::Rest { until_ns });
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
        None
    }
}
