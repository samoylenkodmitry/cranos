use alloc::format;
use alloc::string::String;

use cranos_runtime::vtx_ept::{
    CR4_VMXE, EFER_LMA, EFER_LME, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR, MSR_IA32_EFER,
    MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR,
    MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_SYSENTER_CS, MSR_IA32_SYSENTER_EIP,
    MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC, MsrAccessKind, MsrExitInfo, VmcsField,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;

use super::super::super::vmx_ops::{GuestSyscallMsrGuard, ShadowMsrMap, vmread, vmwrite};
use super::super::core_vcpu::ParallelSmpCoreVcpu;

impl ParallelSmpCoreVcpu {
    pub(super) fn handle_linux_smp_msr_exit(
        &mut self,
        apic_id: u8,
        msr_info: MsrExitInfo,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
    ) {
        match msr_info.kind {
            MsrAccessKind::Rdmsr => {
                let val = match msr_info.msr {
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0),
                    MSR_IA32_FS_BASE => unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                    MSR_IA32_GS_BASE => unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    MSR_IA32_SYSENTER_CS => {
                        unsafe { vmread(VmcsField::GuestSysenterCs) }.unwrap_or(0)
                    }
                    MSR_IA32_SYSENTER_ESP => {
                        unsafe { vmread(VmcsField::GuestSysenterEsp) }.unwrap_or(0)
                    }
                    MSR_IA32_SYSENTER_EIP => {
                        unsafe { vmread(VmcsField::GuestSysenterEip) }.unwrap_or(0)
                    }
                    MSR_IA32_STAR => syscall_msrs.guest_star,
                    MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                    MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                    MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                    MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                    MSR_IA32_APIC_BASE => {
                        VTX_LAPIC_MMIO_BASE | 0x800 | if apic_id == 0 { 0x100 } else { 0 }
                    }
                    MSR_IA32_MISC_ENABLE => shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0x1),
                    _ => shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0),
                };
                let (lo, hi) = MsrExitInfo::split_msr_value(val);
                self.regs.rax = lo;
                self.regs.rdx = hi;
            }
            MsrAccessKind::Wrmsr => {
                let val = msr_info.write_value.unwrap_or(0);
                match msr_info.msr {
                    MSR_IA32_EFER => {
                        // Preserve architectural LMA = (CR0.PG && EFER.LME) so 64-bit
                        // secondary CPU writes to EFER never violate VM-entry checks!
                        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let eff = if (cr0 & (1 << 31)) != 0 && (val & EFER_LME) != 0 {
                            val | EFER_LMA
                        } else {
                            val & !EFER_LMA
                        };
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                    }
                    MSR_IA32_PAT => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                    }
                    MSR_IA32_FS_BASE => {
                        let _ = unsafe { vmwrite(VmcsField::GuestFsBase, val) };
                    }
                    MSR_IA32_GS_BASE => {
                        let _ = unsafe { vmwrite(VmcsField::GuestGsBase, val) };
                    }
                    MSR_IA32_SYSENTER_CS => {
                        let _ = unsafe { vmwrite(VmcsField::GuestSysenterCs, val) };
                    }
                    MSR_IA32_SYSENTER_ESP => {
                        let _ = unsafe { vmwrite(VmcsField::GuestSysenterEsp, val) };
                    }
                    MSR_IA32_SYSENTER_EIP => {
                        let _ = unsafe { vmwrite(VmcsField::GuestSysenterEip, val) };
                    }
                    MSR_IA32_STAR => syscall_msrs.guest_star = val,
                    MSR_IA32_LSTAR => syscall_msrs.guest_lstar = val,
                    MSR_IA32_CSTAR => syscall_msrs.guest_cstar = val,
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask = val,
                    MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base = val,
                    MSR_IA32_APIC_BASE => {}
                    _ => {
                        shadow_msrs.insert(msr_info.msr, val);
                    }
                }
            }
        }
    }

    pub(super) fn handle_linux_smp_cr_access(
        &mut self,
        apic_id: u8,
        qual: u64,
        guest_rip: u64,
    ) -> Result<(), String> {
        let cr_num = (qual & 0xF) as u8;
        let access_type = ((qual >> 4) & 0x3) as u8;
        let gpr = ((qual >> 8) & 0xF) as u8;
        if cr_num == 4 && access_type == 0 {
            let raw_val = self.read_gpr_by_index(gpr);
            let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
            unsafe {
                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
            }
            Ok(())
        } else if cr_num == 4 && access_type == 1 {
            let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
            self.write_gpr_by_index(gpr, shadow);
            Ok(())
        } else {
            Err(format!(
                "vCPU {apic_id} unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
            ))
        }
    }
}
