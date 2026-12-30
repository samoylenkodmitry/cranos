use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::start_record::{Part, Step, Stop};

use crate::cpu;
use crate::svm::{
    VMCB_CLEAN, VMCB_CLEAN_ALL, VMCB_CLEAN_NP, VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINTINFO,
    VMCB_TLB_CONTROL, VMEXIT_INTR, VMEXIT_MSR, VMEXIT_PAUSE, rd_u64, run_vmrun_with_state, wr_u8,
    wr_u32, wr_u64,
};
use crate::svm_smp::Turn;
use crate::svm_uefi::api::{
    SLICE_MAX_EXITS, UEFI_GIVES_MEMORY, UEFI_STOP_REQ, UEFI_STORE_REQ, UEFI_WAKES,
};

use super::super::pool::{FastWindow, PooledRun};
use super::super::vcpu::Processor;
use super::fast_exit::service_host_interrupt;

impl PooledRun<'_> {
    #[inline]
    pub(super) fn run_in_guest_burst(
        &self,
        id: usize,
        p: &mut Processor,
        core: &mut Turn,
        fast: &FastWindow,
    ) -> (u64, Option<(u64, u64)>, bool) {
        let mut fast_burst = 0u32;
        if core.worker.is_some() {
            core.sync_oneshot_timer(
                unsafe { _rdtsc() },
                fast.host_timer_deadline_tsc,
                self.tsc_hz,
                fast.host_timer_cap_ms,
            );
        }
        loop {
            let entered = unsafe {
                if fast_burst == 0 {
                    let event = || {
                        Some(rd_u64(p.vmcb, VMCB_EVENTINJ))
                            .filter(|event| event & (1 << 31) != 0)
                            .map(|event| event as u8)
                    };
                    self.start.mark(Step::Runs, cpu::now_nanos);
                    self.start.works(id as u8, event, cpu::now_nanos);
                }
                let entered = _rdtsc();
                run_vmrun_with_state(
                    p.vmcb,
                    core.host_vmcb_pa,
                    &mut p.regs,
                    &mut p.host_xs,
                    &mut p.guest_xs,
                    self.host_xsave,
                    p.xcr0,
                );
                wr_u8(p.vmcb, VMCB_TLB_CONTROL, 0);
                if core.worker.is_some() {
                    p.vmcb_clean = VMCB_CLEAN_ALL;
                }
                entered
            };
            // SAFETY: the memory of the processor stays until the end of the guest.
            let code = unsafe { rd_u64(p.vmcb, VMCB_EXITCODE) };
            let record_start = !self.start.is_over();
            let is_fast_kind = matches!(code, VMEXIT_MSR | VMEXIT_PAUSE | VMEXIT_INTR);
            let now_tsc = if record_start || (is_fast_kind && fast.fast_deadline_tsc != 0) {
                unsafe { _rdtsc() }
            } else {
                0
            };
            let mut intr_serviced = false;
            let mut need_tlb_flush = false;
            let mut dirty_clean_mask = 0u32;
            let mut left_in_guest = false;
            let fast_eligible = is_fast_kind
                && fast.fast_deadline_tsc != 0
                && fast_burst < 64
                && now_tsc < fast.fast_deadline_tsc
                && p.slice_exits.saturating_add(1) < SLICE_MAX_EXITS
                && !self.all.is_stopping()
                && !self.stop.load(Ordering::Relaxed)
                && !UEFI_STOP_REQ.load(Ordering::Relaxed)
                && !UEFI_GIVES_MEMORY.load(Ordering::Relaxed)
                && !UEFI_STORE_REQ.load(Ordering::Relaxed)
                && UEFI_WAKES[id].load(Ordering::Acquire) == p.wakes
                && unsafe { (rd_u64(p.vmcb, VMCB_EXITINTINFO) & (1 << 31)) == 0 };
            let handled_fast = if !fast_eligible {
                false
            } else if code == VMEXIT_INTR {
                let shootdown = !self.all.has_no_pending_change(p);
                if shootdown {
                    // Release the sibling vCPU's NPT shootdown barrier immediately so PTE
                    // publication overlaps with servicing the physical host IRQ / EOI.
                    self.all.left(id);
                    left_in_guest = true;
                }
                core.note_intr_exit();
                service_host_interrupt();
                intr_serviced = true;
                let after_irq_tsc = unsafe { _rdtsc() };
                let mut stay_fast = after_irq_tsc < fast.fast_deadline_tsc
                    && !self.stop.load(Ordering::Relaxed)
                    && !UEFI_STOP_REQ.load(Ordering::Relaxed)
                    && !UEFI_GIVES_MEMORY.load(Ordering::Relaxed)
                    && !UEFI_STORE_REQ.load(Ordering::Relaxed)
                    && UEFI_WAKES[id].load(Ordering::Acquire) == p.wakes;
                if stay_fast && (shootdown || !self.all.has_no_pending_change(p)) {
                    if !left_in_guest {
                        self.all.left(id);
                        left_in_guest = true;
                    }
                    match self.all.reenter_after_shootdown(p, core) {
                        Some(flushed) => {
                            left_in_guest = false;
                            need_tlb_flush = flushed;
                        }
                        None => stay_fast = false,
                    }
                }
                if stay_fast && core.worker.is_some() {
                    core.sync_oneshot_timer(
                        after_irq_tsc,
                        fast.host_timer_deadline_tsc,
                        self.tsc_hz,
                        fast.host_timer_cap_ms,
                    );
                }
                stay_fast
            } else if let Some(plan) =
                self.classify_fast_in_guest_exit(p, code, fast.irr_unmask_prio, fast.fast_eoi_safe)
            {
                let mut can_apply = true;
                if !self.all.has_no_pending_change(p) {
                    self.all.left(id);
                    left_in_guest = true;
                    match self.all.reenter_after_shootdown(p, core) {
                        Some(flushed) => {
                            left_in_guest = false;
                            need_tlb_flush = flushed;
                        }
                        None => can_apply = false,
                    }
                }
                if can_apply {
                    dirty_clean_mask = Self::apply_fast_in_guest_exit(p, plan);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if handled_fast {
                p.slice_exits = p.slice_exits.saturating_add(1);
                p.fast_exits = p.fast_exits.saturating_add(1);
                fast_burst += 1;
                if record_start {
                    let msr = p.regs.rcx as u32;
                    self.start
                        .part(Part::Inside, || self.ns(now_tsc.saturating_sub(entered)));
                    let done_tsc = unsafe { _rdtsc() };
                    self.start.answered(
                        Stop::of(code, 0, msr),
                        self.ns(done_tsc.saturating_sub(now_tsc)),
                    );
                }
                unsafe {
                    wr_u64(p.vmcb, VMCB_EVENTINJ, 0);
                    if need_tlb_flush {
                        wr_u8(p.vmcb, VMCB_TLB_CONTROL, self.flush_tlb_ctrl);
                        dirty_clean_mask |= VMCB_CLEAN_NP;
                    }
                    wr_u32(
                        p.vmcb,
                        VMCB_CLEAN,
                        if self.vmcb_clean_supported {
                            VMCB_CLEAN_ALL & !dirty_clean_mask
                        } else {
                            0
                        },
                    );
                }
                continue;
            }
            if !left_in_guest {
                self.all.left(id);
            }
            return (
                code,
                record_start.then_some((entered, now_tsc)),
                intr_serviced,
            );
        }
    }
}
