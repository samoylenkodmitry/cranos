use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::mem;

use super::super::hw::*;
use super::super::hypercalls::*;
use super::state::{StepOutcome, VmExecState, YieldReason};

impl VmExecState<'_> {
    pub(in crate::svm) unsafe fn run_one_exit(
        &mut self,
        dedicated_ap: bool,
        ap_stop: Option<&AtomicBool>,
    ) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        let sparse_vm_id = self.sparse_vm_id;
        if self.gpu_service_ctrl
            && (crate::gpu_bridge::is_service_stopping()
                || ap_stop.is_some_and(|s| s.load(Ordering::Acquire)))
        {
            return StepOutcome::Exit;
        }
        let now = unsafe { core::arch::x86_64::_rdtsc() };
        let elapsed = now.wrapping_sub(self.slice_start);
        if !self.budget.can_enter(elapsed) {
            self.exhausted = self.budget.exhausted(elapsed);
            return StepOutcome::Exit;
        }
        if dedicated_ap {
            if elapsed >= self.slice_cycles {
                if self.gpu_service_ctrl
                    && crate::gpu_bridge::is_service_ready()
                    && !crate::gpu_bridge::is_service_stopping()
                {
                    self.budget.renew_service(elapsed);
                } else {
                    self.budget.suspend(elapsed, false, false);
                }
                crate::power::sync_current_core_policy(&mut self.policy_epoch);
                self.slice_start = now;
            }
        } else if self.cooperative
            && (self.yield_reason != YieldReason::None || elapsed >= self.slice_cycles)
        {
            return StepOutcome::Yield;
        }

        if self.mmio_bus.has_gpu_ctrl() {
            let dyn_npt = &mut self.dynamic_npt;
            let mut ensure_ram = |gpa: u64, len: usize| {
                dyn_npt.as_mut().is_none_or(|npt| {
                    npt.ensure_ram_range_mapped_with(gpa, len, || {
                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                    })
                    .is_ok()
                })
            };
            let _ = unsafe {
                self.mmio_bus
                    .pump_gpu_ctrl_with_ram(&self.mem, &mut ensure_ram)
            };
        }
        let venus_progressed = if let Some(npt) = self.dynamic_npt.as_mut()
            && self.mmio_bus.venus_grant().is_some()
        {
            let vmcb_clean = &mut self.vmcb_clean;
            unsafe {
                self.mmio_bus.pump_venus_completions(
                    npt,
                    || {
                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                        *vmcb_clean &= !VMCB_CLEAN_NP;
                    },
                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                    &self.mem,
                )
            }
        } else {
            false
        };
        // Real 8259A PIC priority 0: an expired PIT deadline fires once per period
        // ahead of device IRQs and GPU MSIs; pending device IRQs stay latched for the next exit.
        let _ = unsafe { self.deliver_due_pit() };
        if self.mmio_bus.has_gpu_ctrl()
            && self.mmio_bus.gpu_ctrl_irq_pending()
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
        {
            let _ = unsafe { self.inject_pic_irq(3) };
        }
        if (venus_progressed || self.mmio_bus.render_irq_pending())
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
        {
            let _ = unsafe { self.inject_pic_irq(7) };
        }
        let _ = unsafe { self.inject_gpu_msi() };
        // The device pumps above may have supplied the wakeup. A masked
        // or shadowed IRQ must remain due until the guest can accept it.
        if self.pit.configured()
            && unsafe { rd_u64(v, VMCB_EVENTINJ) & (1 << 31) == 0 }
            && unsafe { rd_u64(v, VMCB_INT_SHADOW) & 1 == 0 }
            && self.halted
            && let Some(irq) =
                pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
        {
            let _ = unsafe { self.inject_pic_irq(irq) };
        }
        if self.halted {
            if unsafe { rd_u64(v, VMCB_EVENTINJ) & (1 << 31) == 0 } {
                if dedicated_ap {
                    if ap_stop.is_some_and(|s| s.load(Ordering::Acquire))
                        || crate::gpu_bridge::is_service_stopping()
                    {
                        return StepOutcome::Exit;
                    }
                    let check_wake = |ts: u64| -> bool {
                        ap_stop.is_some_and(|s| s.load(Ordering::Relaxed))
                            || crate::gpu_bridge::is_service_stopping()
                            || crate::gpu_bridge::has_service_tx()
                            || crate::idt::has_gpu_msi_pending()
                            || self.pit.due(ts)
                    };
                    let check_now = unsafe { core::arch::x86_64::_rdtsc() };
                    if check_wake(check_now) {
                        return StepOutcome::Continue;
                    }
                    let poll_budget = self.halt_poll.poll_cycles();
                    if poll_budget > 0 {
                        crate::gpu_bridge::set_service_polling(true);
                        let mut hit = false;
                        loop {
                            let poll_now = unsafe { core::arch::x86_64::_rdtsc() };
                            if check_wake(poll_now) {
                                hit = true;
                                break;
                            }
                            if poll_now.wrapping_sub(check_now) >= poll_budget {
                                break;
                            }
                            // Open an interrupt window during halt-poll so physical RTX MSIs
                            // (0x50..0x5F) latch into `has_gpu_msi_pending()` immediately.
                            unsafe { asm!("sti; pause; cli", options(nomem, nostack)) };
                        }
                        // Dekker SeqCst barrier paired with `notify_service_tx_ready`'s
                        // `SERVICE_POLLING.load(SeqCst)` and `SERVICE_TX_HINT.store(..., SeqCst)`.
                        crate::gpu_bridge::set_service_polling(false);
                        if hit || check_wake(unsafe { core::arch::x86_64::_rdtsc() }) {
                            self.halt_poll.record_hit();
                            self.record_service_exit(true, ServiceExitStat::HaltPollHit);
                            return StepOutcome::Continue;
                        }
                        self.halt_poll.record_miss();
                    }
                    self.flush_service_exits();
                    let block_start = unsafe { core::arch::x86_64::_rdtsc() };
                    // Race-free idle wait: STI interrupt shadow guarantees any IPI (0x42),
                    // physical GPU MSI (0x50..0x5F), or 1 kHz AP timer latched in IRR wakes HLT.
                    unsafe { asm!("sti; hlt; cli", options(nomem, nostack)) };
                    let block_cycles =
                        unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(block_start);
                    self.halt_poll.record_block(block_cycles);
                    return StepOutcome::Continue;
                }
                if !self.cooperative {
                    // This loop waits for the guest alone. Interrupts of a card arrive only in this window.
                    unsafe { asm!("sti; pause; cli", options(nomem, nostack)) };
                }
                self.yield_reason = YieldReason::Idle;
                return StepOutcome::Continue;
            }
            self.halted = false;
        }

        unsafe {
            // Only enable VMCB clean bits on a dedicated AP (1 pinned VMCB per physical CPU);
            // cooperative BSP VMs multiplex multiple VMCBs on one core and must keep clean=0.
            wr_u32(
                v,
                VMCB_CLEAN,
                if dedicated_ap && self.vmcb_clean_supported {
                    self.vmcb_clean
                } else {
                    0
                },
            );
            run_vmrun_with_state(
                v,
                self.pages.host_vmcb_pa,
                &mut self.regs,
                &mut self.host_fx,
                &mut self.guest_fx,
                self.host_xsave,
                self.guest_xcr0,
            );
            wr_u8(v, VMCB_TLB_CONTROL, 0);
            if dedicated_ap {
                self.vmcb_clean = VMCB_CLEAN_ALL;
            }
        }
        self.budget.exited();
        self.total_exits = self.total_exits.saturating_add(1);
        self.exit_code = unsafe { rd_u64(v, VMCB_EXITCODE) };
        self.exit_info1 = unsafe { rd_u64(v, VMCB_EXITINFO1) };
        self.exit_info2 = unsafe { rd_u64(v, VMCB_EXITINFO2) };
        let exit_int_info = unsafe { rd_u64(v, VMCB_EXITINTINFO) };
        if (exit_int_info & (1 << 31)) != 0 {
            // AMD APM §15.20: Re-inject interrupted event delivery (e.g. CoW VMEXIT_NPF on stack push).
            unsafe { wr_u64(v, VMCB_EVENTINJ, exit_int_info) };
        }

        match self.exit_code {
            VMEXIT_INTR | VMEXIT_NMI => self.handle_exit_intr(dedicated_ap),
            VMEXIT_IOIO => self.handle_exit_ioio(dedicated_ap),
            VMEXIT_CPUID => self.handle_exit_cpuid(dedicated_ap),
            VMEXIT_XSETBV => {
                unsafe {
                    handle_guest_xsetbv(v, &self.regs, self.host_xsave, &mut self.guest_xcr0);
                }
                StepOutcome::Continue
            }
            VMEXIT_MSR => self.handle_exit_msr(dedicated_ap),
            VMEXIT_PAUSE => self.handle_exit_pause(),
            VMEXIT_VMMCALL => self.handle_exit_vmmcall(),
            VMEXIT_NPF => self.handle_exit_npf(dedicated_ap),
            VMEXIT_HLT => self.handle_exit_hlt(dedicated_ap, ap_stop),
            _ => StepOutcome::Exit,
        }
    }

    pub(in crate::svm) unsafe fn run_dedicated_ap(&mut self, ap_stop: &AtomicBool) {
        unsafe {
            crate::svm_smp::clear_smp_service_stats_flag();
            SERVICE_EXIT_STATS.reset();
            crate::gpu_bridge::reset_service_ipi_skipped();
            let orig_efer = rdmsr(MSR_EFER);
            let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
            wrmsr(MSR_VM_HSAVE_PA, self.pages.hsave_pa);
            crate::power::sync_current_core_policy(&mut self.policy_epoch);
            self.slice_start = core::arch::x86_64::_rdtsc();
            while matches!(
                self.run_one_exit(true, Some(ap_stop)),
                StepOutcome::Continue
            ) {}
            self.flush_service_exits();
            wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
            wrmsr(MSR_EFER, orig_efer);
        }
    }
}

pub(in crate::svm) extern "C" fn ap_svm_entry(ctx: *mut ()) {
    unsafe {
        // Reload CR3 so this AP's TLB sees all UC MMIO/ECAM page-table mappings
        // installed on BSP before spawning the dedicated GPU-service VM.
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack, preserves_flags));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack, preserves_flags));
        let state = &mut *(ctx as *mut VmExecState<'static>);
        state.run_dedicated_ap(&AP_GPU_STOP);
    }
}
