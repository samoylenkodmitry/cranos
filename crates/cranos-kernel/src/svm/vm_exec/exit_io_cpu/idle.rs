use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::mem;

use super::super::super::hw::*;
use super::super::super::hypercalls::*;
use super::super::state::{StepOutcome, VmExecState, YieldReason};

impl VmExecState<'_> {
    pub(in super::super) fn handle_exit_intr(&mut self, dedicated_ap: bool) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        self.intr_exits = self.intr_exits.saturating_add(1);
        self.record_service_exit(dedicated_ap, ServiceExitStat::Intr);
        // Open a brief interrupt window on the host so physical LAPIC timer / IPI /
        // GPU MSI vectors are serviced and EOI'd instead of latching inside the guest.
        let host_if: u64;
        unsafe {
            asm!("pushfq; pop {}", out(reg) host_if, options(nomem));
            if (host_if & 0x200) == 0 {
                asm!("sti; nop; nop; cli", options(nomem, nostack));
            } else {
                asm!("nop; nop", options(nomem, nostack));
            }
        }
        // Deliver due PIT IRQ 0 first (8259A priority 0), then GPU MSI or device PIC IRQs.
        if !unsafe { self.deliver_due_pit() }
            && !unsafe { self.inject_gpu_msi() }
            && unsafe { (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0 }
            && let Some(irq) =
                pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq)
                    .or_else(|| (!self.pit.configured()).then_some(0))
        {
            let _ = unsafe { self.inject_pic_irq(irq) };
        }
        StepOutcome::Continue
    }

    pub(in super::super) fn handle_exit_pause(&mut self) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        self.pause_exits = self.pause_exits.saturating_add(1);
        let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
        let next_rip = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(v, SAVE_RIP) + 2 }
        };
        unsafe { wr_u64(v, SAVE_RIP, next_rip) };
        StepOutcome::Continue
    }

    pub(in super::super) fn handle_exit_hlt(
        &mut self,
        dedicated_ap: bool,
        ap_stop: Option<&AtomicBool>,
    ) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        let sparse_vm_id = self.sparse_vm_id;
        self.record_service_exit(dedicated_ap, ServiceExitStat::Hlt);
        let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
        let next_pc = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(v, SAVE_RIP) + 1 }
        };
        if self.gpu_service_ctrl
            && (crate::gpu_bridge::is_service_stopping()
                || ap_stop.is_some_and(|s| s.load(Ordering::Acquire)))
        {
            return StepOutcome::Exit;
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
        if unsafe {
            (rd_u64(v, SAVE_RFLAGS) & (1 << 9)) != 0 && (rd_u64(v, VMCB_EVENTINJ) & (1 << 31)) == 0
        } {
            // HLT retires any STI interrupt shadow before interrupt priority selection.
            unsafe { wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1) };
        }
        if unsafe { self.deliver_due_pit() || self.inject_gpu_msi() } {
            unsafe {
                wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                wr_u64(v, SAVE_RIP, next_pc);
            }
            self.intr_exits = self.intr_exits.saturating_add(1);
        } else {
            let dev_irq =
                pending_device_irq(&self.mmio_bus, self.pic_imr, &mut self.next_device_irq);
            if dev_irq.is_none() && self.pit.configured() {
                if unsafe { rd_u64(v, SAVE_RFLAGS) & (1 << 9) == 0 } {
                    return StepOutcome::Exit;
                }
                // HLT retires now. Re-enter only after an actual
                // device interrupt or the programmed PIT deadline.
                unsafe {
                    wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                self.halted = true;
                if !dedicated_ap {
                    self.yield_reason = YieldReason::Idle;
                }
                return StepOutcome::Continue;
            }
            let irq = dev_irq.unwrap_or(0);
            if !dedicated_ap
                && (self.gpu_service_ctrl || self.venus_grant.is_some())
                && self.cooperative
                && dev_irq.is_none()
            {
                self.yield_reason = YieldReason::Idle;
            }
            if unsafe { self.inject_pic_irq(irq) } {
                unsafe {
                    wr_u64(v, VMCB_INT_SHADOW, rd_u64(v, VMCB_INT_SHADOW) & !1);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                self.intr_exits = self.intr_exits.saturating_add(1);
            } else {
                return StepOutcome::Exit;
            }
        }
        StepOutcome::Continue
    }
}
