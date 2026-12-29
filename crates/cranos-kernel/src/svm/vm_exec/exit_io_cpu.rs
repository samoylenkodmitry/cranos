use core::arch::asm;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::mem;
use crate::ring0;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::SerialChunkBuf;
use cranos_runtime::svm_msrpm::{GUEST_MTRR_DEF_TYPE, MSR_MTRR_DEF_TYPE};

use super::super::hw::*;
use super::super::hypercalls::*;
use super::state::{StepOutcome, VmExecState, YieldReason};

impl VmExecState<'_> {
    pub(super) fn handle_exit_intr(&mut self, dedicated_ap: bool) -> StepOutcome {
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

    pub(super) fn handle_exit_ioio(&mut self, dedicated_ap: bool) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        self.io_exits = self.io_exits.saturating_add(1);
        self.record_service_exit(dedicated_ap, ServiceExitStat::Io);
        let is_in = (self.exit_info1 & 1) != 0;
        let is_str = (self.exit_info1 & (1 << 2)) != 0;
        let port = ((self.exit_info1 >> 16) & 0xFFFF) as u16;
        if is_str {
            if !is_in && port == 0x3F8 {
                let is_rep = (self.exit_info1 & (1 << 3)) != 0;
                let count = if is_rep { self.regs.rcx } else { 1 }.min(4096);
                let mut pushed = SerialChunkBuf::new();
                for _ in 0..count {
                    if let Some(b) = unsafe { self.mem.read_u8(self.regs.rsi) }
                        && let Some(tx) = self.uart.write_port_tx(port, b, &mut self.serial_out)
                        && self.gpu_service_ctrl
                    {
                        let _ = pushed.push(tx);
                        if pushed.is_full() {
                            crate::gpu_bridge::push_service_serial(pushed.as_slice());
                            pushed.clear();
                        }
                    }
                    self.regs.rsi = self.regs.rsi.wrapping_add(1);
                }
                if !pushed.is_empty() {
                    crate::gpu_bridge::push_service_serial(pushed.as_slice());
                }
                if is_rep {
                    self.regs.rcx = self.regs.rcx.saturating_sub(count);
                }
            }
        } else {
            let rax = unsafe { rd_u64(v, SAVE_RAX) };
            let access_width = if (self.exit_info1 & (1 << 6)) != 0 {
                cranos_runtime::pci_passthrough::AccessWidth::Dword
            } else if (self.exit_info1 & (1 << 5)) != 0 {
                cranos_runtime::pci_passthrough::AccessWidth::Word
            } else {
                cranos_runtime::pci_passthrough::AccessWidth::Byte
            };
            if is_in {
                let val = if let Some(pci_val) = self
                    .pci_rt
                    .as_ref()
                    .and_then(|pci| pci.io_read(port, access_width))
                {
                    pci_val as u64
                } else if self.timed && port == 0x40 {
                    self.pit.read(unsafe { core::arch::x86_64::_rdtsc() }) as u64
                } else if port == 0x21 {
                    self.pic_imr as u64
                } else if port == 0x20 {
                    0
                } else {
                    self.uart.read_port(port)
                };
                let mask = access_width.mask() as u64;
                unsafe { wr_u64(v, SAVE_RAX, (rax & !mask) | (val & mask)) };
            } else {
                let byte = (rax & 0xFF) as u8;
                if (port == 0x064 && byte == 0xFE) || (port == 0x0CF9 && (byte & 0x04) != 0) {
                    unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
                    return StepOutcome::Exit;
                }
                let pci_handled = if let (Some(pci), Some(npt)) =
                    (self.pci_rt.as_mut(), self.dynamic_npt.as_mut())
                {
                    let vmcb_clean = &mut self.vmcb_clean;
                    let prev_syncs = pci.npt_sync_count();
                    match pci.io_write(port, access_width, rax as u32, npt, || unsafe {
                        wr_u8(v, VMCB_TLB_CONTROL, 1);
                        *vmcb_clean &= !VMCB_CLEAN_NP;
                    }) {
                        Ok(handled) => {
                            if self.gpu_service_ctrl && pci.npt_sync_count() != prev_syncs {
                                crate::gpu_bridge::update_service_bar1(pci.primary_bar1_mapping());
                            } else if self.direct_gpu && pci.npt_sync_count() != prev_syncs {
                                crate::gpu_bridge::update_direct_gpu_bar1(
                                    pci.primary_bar1_mapping(),
                                    !dedicated_ap,
                                );
                            }
                            handled
                        }
                        Err(_) => return StepOutcome::Exit,
                    }
                } else {
                    false
                };
                if pci_handled {
                    // Handled by PCI Type-1 passthrough bus.
                } else if self.timed && port == 0x43 {
                    self.pit
                        .control(byte, unsafe { core::arch::x86_64::_rdtsc() });
                } else if self.timed && port == 0x40 {
                    self.pit
                        .write(byte, unsafe { core::arch::x86_64::_rdtsc() });
                } else if port == 0x20 && (byte & 0x10) != 0 {
                    self.pic_icw_step = 1;
                    self.pic_has_icw4 = (byte & 1) != 0;
                } else if port == 0x21 {
                    match self.pic_icw_step {
                        1 => {
                            self.pic_vec_base = byte & 0xF8;
                            self.pic_icw_step = 2;
                        }
                        2 => self.pic_icw_step = if self.pic_has_icw4 { 3 } else { 0 },
                        3 => self.pic_icw_step = 0,
                        _ => self.pic_imr = byte,
                    }
                } else if let Some(tx) = self.uart.write_port_tx(port, byte, &mut self.serial_out)
                    && self.gpu_service_ctrl
                {
                    crate::gpu_bridge::push_service_serial(&[tx]);
                }
            }
        }
        unsafe { wr_u64(v, SAVE_RIP, self.exit_info2) };
        StepOutcome::Continue
    }

    pub(super) fn handle_exit_cpuid(&mut self, dedicated_ap: bool) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        self.cpuid_exits = self.cpuid_exits.saturating_add(1);
        self.record_service_exit(dedicated_ap, ServiceExitStat::Cpuid);
        let leaf = unsafe { rd_u64(v, SAVE_RAX) } as u32;
        let sub = self.regs.rcx as u32;
        let (mut a, mut b, mut c, mut d) = match leaf {
            0x4000_0000 => (0x4000_0000, 0x6E61_7243, 0x694D_534F, 0x566F_7263),
            0xD => cranos_runtime::svm_xstate::cpuid_xsave_leaf(
                sub,
                self.guest_xcr0,
                self.host_xsave.map_or(0, |x| x.host_sub1_eax),
                self.host_xsave.is_some(),
            ),
            0x8000_001F => (0, 0, 0, 0), // Hide AMD SME/SEV encryption bits from micro-VM
            _ => ring0::cpuid_read(leaf, sub),
        };
        if leaf == 0 {
            a = a.min(if self.host_xsave.is_some() { 0xD } else { 0x9 });
        } else if leaf == 1 {
            let cr4 = unsafe { rd_u64(v, SAVE_CR4) };
            c = cranos_runtime::svm_xstate::filter_cpuid_leaf1_ecx(
                c,
                cr4,
                self.host_xsave.is_some(),
                false,
            );
        } else if leaf == 7 && sub == 0 {
            b = cranos_runtime::svm_xstate::filter_cpuid_leaf7_ebx(
                b,
                self.host_xsave.is_some(),
                false,
            );
            c &= !((1 << 1) | (1 << 6) | (1 << 11) | (1 << 12) | (1 << 14) | (1 << 16));
            d = cranos_runtime::svm_xstate::filter_cpuid_leaf7_edx(d);
        } else if leaf == 0x8000_0001 {
            c &= !(1 << 2); // Hide nested SVM
        } else if leaf == 0x8000_0008 {
            b = cranos_runtime::svm_xstate::filter_cpuid_ext8_ebx(b);
        }
        unsafe { wr_u64(v, SAVE_RAX, a as u64) };
        self.regs.rbx = b as u64;
        self.regs.rcx = c as u64;
        self.regs.rdx = d as u64;
        let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
        let next_rip = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(v, SAVE_RIP) + 2 }
        };
        unsafe { wr_u64(v, SAVE_RIP, next_rip) };
        StepOutcome::Continue
    }

    pub(super) fn handle_exit_msr(&mut self, dedicated_ap: bool) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        self.msr_exits = self.msr_exits.saturating_add(1);
        self.record_service_exit(dedicated_ap, ServiceExitStat::Msr);
        let msr = self.regs.rcx as u32;
        let is_write = (self.exit_info1 & 1) != 0;
        if is_write {
            let val = (unsafe { rd_u64(v, SAVE_RAX) } & 0xFFFF_FFFF) | (self.regs.rdx << 32);
            unsafe {
                match msr {
                    MSR_EFER => {
                        wr_u64(v, SAVE_EFER, val | EFER_SVME);
                        self.vmcb_clean &= !VMCB_CLEAN_CRX;
                    }
                    0x0000_001B => self.apic_base = val,
                    0x0000_0277 => {
                        wr_u64(v, SAVE_G_PAT, val);
                        self.vmcb_clean &= !VMCB_CLEAN_NP;
                    }
                    0xC000_0081 => wr_u64(v, SAVE_STAR, val),
                    0xC000_0082 => wr_u64(v, SAVE_LSTAR, val),
                    0xC000_0083 => wr_u64(v, SAVE_CSTAR, val),
                    0xC000_0084 => wr_u64(v, SAVE_SFMASK, val),
                    0xC000_0100 => wr_u64(v, SAVE_FS_BASE, val),
                    0xC000_0101 => wr_u64(v, SAVE_GS_BASE, val),
                    0xC000_0102 => wr_u64(v, SAVE_KERNEL_GS_BASE, val),
                    _ => {}
                }
            }
        } else {
            let val = unsafe {
                match msr {
                    MSR_EFER => rd_u64(v, SAVE_EFER) & !EFER_SVME,
                    0x0000_001B => self.apic_base,
                    0x0000_0277 => rd_u64(v, SAVE_G_PAT),
                    MSR_MTRR_DEF_TYPE => GUEST_MTRR_DEF_TYPE,
                    0xC000_0081 => rd_u64(v, SAVE_STAR),
                    0xC000_0082 => rd_u64(v, SAVE_LSTAR),
                    0xC000_0083 => rd_u64(v, SAVE_CSTAR),
                    0xC000_0084 => rd_u64(v, SAVE_SFMASK),
                    0xC000_0100 => rd_u64(v, SAVE_FS_BASE),
                    0xC000_0101 => rd_u64(v, SAVE_GS_BASE),
                    0xC000_0102 => rd_u64(v, SAVE_KERNEL_GS_BASE),
                    crate::pci_passthrough::MSR_FAM10H_MMIO_CONF_BASE if self.pci_rt.is_some() => {
                        crate::pci_passthrough::VIRTUAL_ECAM_MSR_VALUE
                    }
                    _ => 0,
                }
            };
            unsafe { wr_u64(v, SAVE_RAX, val & 0xFFFF_FFFF) };
            self.regs.rdx = val >> 32;
        }
        let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
        let next_rip = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(v, SAVE_RIP) + 2 }
        };
        unsafe { wr_u64(v, SAVE_RIP, next_rip) };
        StepOutcome::Continue
    }

    pub(super) fn handle_exit_pause(&mut self) -> StepOutcome {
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

    pub(super) fn handle_exit_hlt(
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
