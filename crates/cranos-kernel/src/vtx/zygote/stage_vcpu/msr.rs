use cranos_runtime::vtx_ept::{
    MSR_IA32_APIC_BASE, MSR_IA32_CSTAR, MSR_IA32_EFER, MSR_IA32_FMASK, MSR_IA32_FS_BASE,
    MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT,
    MSR_IA32_STAR, MSR_IA32_TSC, MsrAccessKind, MsrExitInfo, VmcsField,
};

use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{GuestSyscallMsrGuard, ShadowMsrMap, is_canonical_addr, vmread, vmwrite};

impl VtxVcpu {
    pub(in crate::vtx) fn handle_linux_msr_exit(
        &mut self,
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
                    MSR_IA32_STAR => syscall_msrs.guest_star,
                    MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                    MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                    MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                    MSR_IA32_APIC_BASE => *shadow_msrs
                        .get(&MSR_IA32_APIC_BASE)
                        .unwrap_or(&0x0000_0000_FEE0_0900),
                    MSR_IA32_MISC_ENABLE => *shadow_msrs
                        .get(&MSR_IA32_MISC_ENABLE)
                        .unwrap_or(&0x0000_0000_0000_0001),
                    MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                    other => shadow_msrs.get(&other).copied().unwrap_or(0),
                };
                let (lo, hi) = MsrExitInfo::split_msr_value(val);
                self.regs.rax = lo;
                self.regs.rdx = hi;
            }
            MsrAccessKind::Wrmsr => {
                let val = msr_info.write_value.unwrap_or(0);
                match msr_info.msr {
                    MSR_IA32_EFER => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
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
                    MSR_IA32_STAR => syscall_msrs.guest_star = val,
                    MSR_IA32_LSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_lstar = val;
                        }
                    }
                    MSR_IA32_CSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_cstar = val;
                        }
                    }
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask = val & 0xFFFF_FFFF,
                    MSR_IA32_KERNEL_GS_BASE => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_kernel_gs_base = val;
                        }
                    }
                    MSR_IA32_APIC_BASE | MSR_IA32_MISC_ENABLE => {
                        shadow_msrs.insert(msr_info.msr, val);
                    }
                    other => {
                        shadow_msrs.insert(other, val);
                    }
                }
            }
        }
    }
}
