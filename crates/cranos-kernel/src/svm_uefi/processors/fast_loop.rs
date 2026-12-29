use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::start_record::{Part, Step, Stop};
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::win_platform::{HV_X64_MSR_EOI, HV_X64_MSR_TPR};

use super::super::api::{
    SLICE_MAX_EXITS, Slice, UEFI_GIVES_MEMORY, UEFI_STOP_REQ, UEFI_STORE_REQ, UEFI_WAKES,
};
use super::pool::{FastWindow, PooledRun};
use super::run::CameFrom;
use super::vcpu::Processor;
use crate::cpu;
use crate::svm::{
    SAVE_RAX, SAVE_RIP, VMCB_CLEAN, VMCB_CLEAN_ALL, VMCB_CLEAN_NP, VMCB_CLEAN_TPR_IRQ,
    VMCB_EVENTINJ, VMCB_EXITCODE, VMCB_EXITINFO1, VMCB_EXITINFO2, VMCB_EXITINTINFO, VMCB_INT_CTL,
    VMCB_NEXT_RIP, VMCB_TLB_CONTROL, VMEXIT_INTR, VMEXIT_MSR, VMEXIT_NMI, VMEXIT_PAUSE, rd_u32,
    rd_u64, run_vmrun_with_state, wr_u8, wr_u32, wr_u64,
};
use crate::svm_smp::{self, Turn};

enum FastExitPlan {
    Pause,
    MsrRead(u64),
    MsrWriteSpecCtrl(u64),
    MsrWriteNop,
    MsrWriteTscAux(u64),
    MsrWriteFastEoi,
    MsrWriteTpr {
        cur: u32,
        new_v_tpr: u32,
        old_v_tpr: u32,
    },
}

#[inline]
fn service_host_interrupt() {
    let host_if: u64;
    unsafe {
        core::arch::asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
        if (host_if & 0x200) == 0 {
            core::arch::asm!("sti; nop; nop; cli", options(nomem, nostack));
        } else {
            core::arch::asm!("nop; nop", options(nomem, nostack));
        }
    }
}

impl PooledRun<'_> {
    // Pure side-effect-free classification of processor-private MSRs, safe Hyper-V TPR/EOI
    // accesses, and `PAUSE` so unhandled exits bail out before paying an NPT shootdown re-entry.
    #[inline]
    fn classify_fast_in_guest_exit(
        &self,
        p: &Processor,
        code: u64,
        irr_unmask_prio: u8,
        fast_eoi_safe: bool,
    ) -> Option<FastExitPlan> {
        match code {
            VMEXIT_PAUSE => Some(FastExitPlan::Pause),
            VMEXIT_MSR => {
                let vmcb = p.vmcb;
                let is_write = (unsafe { rd_u64(vmcb, VMCB_EXITINFO1) } & 1) != 0;
                let msr = p.regs.rcx as u32;
                if is_write {
                    let val = (unsafe { rd_u64(vmcb, SAVE_RAX) } & 0xFFFF_FFFF)
                        | ((p.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        0x0048 => Some(FastExitPlan::MsrWriteSpecCtrl(val & 0x7)),
                        0x0049 => Some(FastExitPlan::MsrWriteNop),
                        0xC000_0103 => Some(FastExitPlan::MsrWriteTscAux(val & 0xFFFF_FFFF)),
                        HV_X64_MSR_EOI => (fast_eoi_safe && p.pending_fast_eois == 0)
                            .then_some(FastExitPlan::MsrWriteFastEoi),
                        HV_X64_MSR_TPR => {
                            let cur = unsafe { rd_u32(vmcb, VMCB_INT_CTL) };
                            let old_v_tpr = cur & 0xF;
                            let new_v_tpr = ((val as u32) >> 4) & 0xF;
                            (!(new_v_tpr < old_v_tpr && (new_v_tpr as u8) < irr_unmask_prio))
                                .then_some(FastExitPlan::MsrWriteTpr {
                                    cur,
                                    new_v_tpr,
                                    old_v_tpr,
                                })
                        }
                        _ => None,
                    }
                } else {
                    let val = match msr {
                        0x0048 => p.spec_ctrl,
                        0x0049 => 0,
                        0xC000_0103 => p.tsc_aux,
                        0x008B => self.host_ucode_rev,
                        0xC001_0114 => 0x0000_0010,
                        0x01A0 => 0x0000_0001,
                        HV_X64_MSR_EOI => 0,
                        HV_X64_MSR_TPR => {
                            u64::from((unsafe { rd_u32(vmcb, VMCB_INT_CTL) } & 0xF) << 4)
                        }
                        _ => return None,
                    };
                    Some(FastExitPlan::MsrRead(val))
                }
            }
            _ => None,
        }
    }

    // Applies a classified fast exit without leaving `in_guest` or taking `self.run`; returns the
    // VMCB clean bits that must be invalidated.
    #[inline]
    fn apply_fast_in_guest_exit(p: &mut Processor, plan: FastExitPlan) -> u32 {
        let vmcb = p.vmcb;
        let mut dirty_clean = 0u32;
        match plan {
            FastExitPlan::Pause => return 0,
            FastExitPlan::MsrRead(val) => {
                unsafe { wr_u64(vmcb, SAVE_RAX, val & 0xFFFF_FFFF) };
                p.regs.rdx = val >> 32;
            }
            FastExitPlan::MsrWriteSpecCtrl(val) => p.spec_ctrl = val,
            FastExitPlan::MsrWriteNop => {}
            FastExitPlan::MsrWriteTscAux(val) => p.tsc_aux = val,
            FastExitPlan::MsrWriteFastEoi => p.pending_fast_eois = 1,
            FastExitPlan::MsrWriteTpr {
                cur,
                new_v_tpr,
                old_v_tpr,
            } => {
                if new_v_tpr != old_v_tpr {
                    unsafe { wr_u32(vmcb, VMCB_INT_CTL, (cur & !0xFF) | new_v_tpr) };
                    dirty_clean = VMCB_CLEAN_TPR_IRQ;
                }
            }
        }
        unsafe {
            let rip = rd_u64(vmcb, SAVE_RIP);
            let next_rip = rd_u64(vmcb, VMCB_NEXT_RIP);
            let adv = if next_rip != 0 && next_rip != rip {
                next_rip
            } else {
                rip.wrapping_add(2)
            };
            wr_u64(vmcb, SAVE_RIP, adv);
        }
        dirty_clean
    }

    pub(super) fn work(&self, id: usize, core: &mut Turn) -> Slice {
        let mut came = CameFrom::Outside;
        let mut stopped: Option<(Stop, u64)> = None;
        let answered = |stopped: &mut Option<(Stop, u64)>| {
            if let Some((stop, left)) = stopped.take() {
                self.start.answered(stop, self.ns_since(left));
            }
        };
        loop {
            let mut run = self.lock();
            let slice = run.go_on(&self.all, id, core, came);
            came = CameFrom::Guest(run.starts);
            let wakes = run
                .now
                .as_mut()
                .map(|boot| boot.apics.take_wakes())
                .into_iter()
                .flatten();
            // The other processors look at this number under the lock.
            wakes.clone().for_each(|other| {
                UEFI_WAKES[other].fetch_add(1, Ordering::AcqRel);
            });
            // Record any NVMe reads served directly from RAM via `StartReads` without hitting BSP.
            run.guest.disk.drain_prefetched_reads(|bytes, ns| {
                self.start.mark(Step::Read, cpu::now_nanos);
                self.start.read(bytes, ns);
            });
            // Compute the earliest timer/peripheral/slice deadline before releasing `self.run`
            // so processor-private MSR exits (`0x48`/`0x49`/`0xC000_0103`), safe `HV_X64_MSR_TPR`
            // accesses, `PAUSE`, and physical `INTR` / NPT shootdown exits can loop lock-free,
            // and so dedicated AP cores arm stable oneshot LAPIC timers.
            let mut handoff_wake = None;
            let fast = if slice.is_none() && core.worker.is_some() {
                self.compute_fast_deadlines(&mut run, id)
            } else {
                if matches!(slice, Some(Slice::Preempted)) {
                    let global_dl = Self::global_deadline_ns(&run);
                    if let Some(boot) = run.now.as_ref() {
                        handoff_wake = boot.global_timer.handoff_on_preempt(
                            id,
                            global_dl,
                            boot.halted,
                            self.all.count(),
                        );
                    }
                }
                FastWindow::default()
            };
            // This processor is outside the guest, so nobody waits for it during the read or learn.
            let fetch = matches!(slice, Some(Slice::Preempted))
                .then(|| run.guest.disk.take_fetch())
                .flatten();
            let pending_learn = run.now.as_mut().and_then(|boot| boot.pending_learn.take());
            drop(run);
            for other in wakes {
                svm_smp::wake_processor(UEFI_SLOT, other);
            }
            if let Some(other) = handoff_wake {
                svm_smp::wake_processor(UEFI_SLOT, other);
            }
            if let Some((copy, changed)) = pending_learn {
                copy.learn(changed);
            }
            if let Some(mut fetch) = fetch {
                answered(&mut stopped);
                fetch.read();
                self.start.mark(Step::Read, cpu::now_nanos);
                self.start
                    .read(fetch.piece.bytes.len() as u64, fetch.took_ns);
                self.lock().guest.disk.bring(fetch);
                came = CameFrom::Disk;
                continue;
            }
            answered(&mut stopped);
            if let Some(slice) = slice {
                return slice;
            }
            // SAFETY: this core runs the processor, and `before` made it ready inside `in_guest`.
            let p = unsafe { self.all.at(id) };
            let mut fast_burst = 0u32;
            if core.worker.is_some() {
                core.sync_oneshot_timer(
                    unsafe { _rdtsc() },
                    fast.host_timer_deadline_tsc,
                    self.tsc_hz,
                    fast.host_timer_cap_ms,
                );
            }
            let (code, timing, intr_serviced) = loop {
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
                } else if let Some(plan) = self.classify_fast_in_guest_exit(
                    p,
                    code,
                    fast.irr_unmask_prio,
                    fast.fast_eoi_safe,
                ) {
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
                break (
                    code,
                    record_start.then_some((entered, now_tsc)),
                    intr_serviced,
                );
            };
            if matches!(code, VMEXIT_INTR | VMEXIT_NMI) && !intr_serviced {
                core.note_intr_exit();
                // Open the host interrupt window OUTSIDE `self.run` so physical LAPIC timer,
                // IPI, and device IRQ handlers run lock-free without stalling sibling vCPUs.
                service_host_interrupt();
            }
            if let Some((entered, left)) = timing {
                let address = unsafe { rd_u64(p.vmcb, VMCB_EXITINFO2) };
                self.start
                    .part(Part::Inside, || self.ns(left.saturating_sub(entered)));
                let disk_bar = (fast.nvme_bar != 0)
                    .then_some(fast.nvme_bar..fast.nvme_bar.saturating_add(VIRTUAL_NVME_BAR0_SIZE));
                let dev_bar = (fast.xhci_bar != 0)
                    .then_some(fast.xhci_bar..fast.xhci_bar.saturating_add(VIRTUAL_XHCI_BAR0_SIZE));
                stopped = Some((
                    Stop::of_with_bars(code, address, p.regs.rcx as u32, disk_bar, dev_bar),
                    left,
                ));
            }
        }
    }
}
