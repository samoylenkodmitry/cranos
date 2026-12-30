use crate::ring0;
use cranos_runtime::svm_msrpm::{GUEST_MTRR_DEF_TYPE, MSR_MTRR_DEF_TYPE};

use super::super::super::hw::*;
use super::super::super::hypercalls::*;
use super::super::state::{StepOutcome, VmExecState};

impl VmExecState<'_> {
    pub(in super::super) fn handle_exit_cpuid(&mut self, dedicated_ap: bool) -> StepOutcome {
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

    pub(in super::super) fn handle_exit_msr(&mut self, dedicated_ap: bool) -> StepOutcome {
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
}
