use crate::ring0;
use alloc::string::String;
use cranos_runtime::vtx_ept::VmcsField;

use super::super::vmx_ops::{VtxGuestRegs, vmread, vmwrite, vtx_enter_guest};

use super::lifecycle::VtxVcpu;

#[repr(C)]
struct VtxXcr0Pair {
    host: u64,
    guest: u64,
}

// Preserves x87/MMX/SSE/XMM0..15/MXCSR across VM-entry and VM-exit when the host lacks
// XSAVE/AVX support.
#[inline(never)]
unsafe fn vtx_enter_guest_with_fx(
    regs: *mut VtxGuestRegs,
    launched: u64,
    host_fx: *mut crate::svm::XsaveState,
    guest_fx: *mut crate::svm::XsaveState,
) -> u64 {
    let status: u64;
    unsafe {
        core::arch::asm!(
            "fxsave64 [rdx]",
            "fxrstor64 [rcx]",
            "push rdx",
            "push rcx",
            "call {enter}",
            "pop rcx",
            "pop rdx",
            "fxsave64 [rcx]",
            "fxrstor64 [rdx]",
            enter = sym vtx_enter_guest,
            inout("rdi") regs => _,
            inout("rsi") launched => _,
            inout("rdx") host_fx => _,
            inout("rcx") guest_fx => _,
            lateout("rax") status,
            clobber_abi("sysv64"),
        );
    }
    status
}

// Preserves 832-byte x87/SSE/AVX XSAVE state (RFBM = 0x7) and switches hardware XCR0
// between host_xcr0 and guest_xcr0 across VM-entry/VM-exit so VT-x Linux guests can run
// x86-64-v3 (AVX/AVX2/FMA/F16C) binaries safely on Emerald Rapids and Granite Rapids.
#[inline(never)]
unsafe fn vtx_enter_guest_with_xsave(
    regs: *mut VtxGuestRegs,
    launched: u64,
    host_xs: *mut crate::svm::XsaveState,
    guest_xs: *mut crate::svm::XsaveState,
    host_xcr0: u64,
    guest_xcr0: u64,
) -> u64 {
    let xcr0 = VtxXcr0Pair {
        host: host_xcr0,
        guest: guest_xcr0,
    };
    let xcr0_ptr = &xcr0 as *const VtxXcr0Pair;
    let status: u64;
    unsafe {
        core::arch::asm!(
            "mov eax, 7",
            "xor edx, edx",
            "xsave64 [r8]",
            "mov eax, 7",
            "xor edx, edx",
            "xrstor64 [r9]",
            "mov rax, [r10 + 8]",
            "cmp rax, [r10 + 0]",
            "je 2f",
            "mov rdx, rax",
            "shr rdx, 32",
            "xor ecx, ecx",
            "xsetbv",
            "2:",
            "push r8",
            "push r9",
            "push r10",
            "sub rsp, 8",
            "call {enter}",
            "add rsp, 8",
            "pop r10",
            "pop r9",
            "pop r8",
            "mov r11, rax",
            "mov rax, [r10 + 0]",
            "cmp rax, [r10 + 8]",
            "je 3f",
            "mov rdx, rax",
            "shr rdx, 32",
            "xor ecx, ecx",
            "xsetbv",
            "3:",
            "mov eax, 7",
            "xor edx, edx",
            "xsave64 [r9]",
            "mov eax, 7",
            "xor edx, edx",
            "xrstor64 [r8]",
            "mov rax, r11",
            enter = sym vtx_enter_guest,
            inout("rdi") regs => _,
            inout("rsi") launched => _,
            inout("r8") host_xs => _,
            inout("r9") guest_xs => _,
            inout("r10") xcr0_ptr => _,
            lateout("rax") status,
            clobber_abi("sysv64"),
        );
    }
    status
}

pub(in crate::vtx) struct VtxGuestXstateRunner {
    host_xsave: Option<crate::svm::HostXsaveCaps>,
    host_xs: crate::svm::XsaveState,
    guest_xs: crate::svm::XsaveState,
    guest_xcr0: u64,
    pending_exception: bool,
}

impl VtxGuestXstateRunner {
    pub(in crate::vtx) fn new() -> Self {
        Self {
            host_xsave: crate::svm::probe_host_xsave_avx(),
            host_xs: crate::svm::XsaveState::reset_default(),
            guest_xs: crate::svm::XsaveState::reset_default(),
            guest_xcr0: 1,
            pending_exception: false,
        }
    }

    pub(in crate::vtx) fn cpuid_policy(&self) -> cranos_runtime::vtx_cpuid::VtxGuestXstate {
        match self.host_xsave {
            Some(caps) => {
                let guest_cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                cranos_runtime::vtx_cpuid::VtxGuestXstate::enabled(
                    guest_cr4,
                    self.guest_xcr0,
                    caps.host_sub1_eax,
                )
            }
            None => cranos_runtime::vtx_cpuid::VtxGuestXstate::disabled(),
        }
    }

    pub(in crate::vtx) fn prepare_entry_events(
        &mut self,
        vcpu: &mut VtxVcpu,
    ) -> Result<(), String> {
        if self.pending_exception {
            if vcpu.irq_injector.has_pending() {
                vcpu.set_window_exiting_bits(vcpu.irq_injector.desired_window_bits())?;
            }
            return Ok(());
        }
        vcpu.prepare_irq_injection().map(|_| ())
    }

    pub(in crate::vtx) fn enter_guest(&mut self, vcpu: &mut VtxVcpu) -> u64 {
        self.pending_exception = false;
        let regs = &mut vcpu.regs as *mut VtxGuestRegs;
        let launched = u64::from(vcpu.launched);
        let host_xs = &mut self.host_xs as *mut crate::svm::XsaveState;
        let guest_xs = &mut self.guest_xs as *mut crate::svm::XsaveState;
        match self.host_xsave {
            Some(caps) => unsafe {
                vtx_enter_guest_with_xsave(
                    regs,
                    launched,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    self.guest_xcr0,
                )
            },
            None => unsafe { vtx_enter_guest_with_fx(regs, launched, host_xs, guest_xs) },
        }
    }

    // Validates guest XSETBV and updates guest_xcr0; returns true when GuestRip should advance,
    // or injects #GP(0) and returns false when the guest request is invalid.
    pub(in crate::vtx) fn handle_xsetbv(&mut self, regs: &VtxGuestRegs) -> bool {
        let cpl = (unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0) & 3) as u8;
        let guest_cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
        let valid = self.host_xsave.and_then(|caps| {
            if cpl != 0 || (guest_cr4 & (1 << 18)) == 0 {
                return None;
            }
            cranos_runtime::svm_xstate::validate_guest_xsetbv(
                regs.rcx as u32,
                regs.rax as u32,
                regs.rdx as u32,
                caps.host_xcr0,
            )
        });
        if let Some(new_xcr0) = valid {
            self.guest_xcr0 = new_xcr0;
            true
        } else {
            // Inject #GP(0): Valid (bit 31) | DeliverErrorCode (bit 11) | HardwareException (3 << 8) | 13.
            let gp_info = (1u64 << 31) | (1u64 << 11) | (3u64 << 8) | 13;
            unsafe {
                let _ = vmwrite(VmcsField::VmEntryIntrInfo, gp_info);
                let _ = vmwrite(VmcsField::VmEntryExceptionErrorCode, 0);
            }
            self.pending_exception = true;
            false
        }
    }
}

pub(in crate::vtx) fn filter_linux_cpuid_xstate(
    leaf: u32,
    subleaf: u32,
    xstate: cranos_runtime::vtx_cpuid::VtxGuestXstate,
) -> (u64, u64, u64, u64) {
    let raw = match leaf {
        0x4000_0000 | 0x5 | 0xA..=0x3FFF_FFFF | 0x8000_0009..=0x8000_FFFF => (0, 0, 0, 0),
        _ => ring0::cpuid_read(leaf, subleaf),
    };
    let (eax, ebx, ecx, edx) =
        cranos_runtime::vtx_cpuid::filter_vtx_linux_cpuid_xstate(leaf, subleaf, raw, xstate);
    (
        u64::from(eax),
        u64::from(ebx),
        u64::from(ecx),
        u64::from(edx),
    )
}

pub(in crate::vtx) fn filter_linux_cpuid(leaf: u32, subleaf: u32) -> (u64, u64, u64, u64) {
    filter_linux_cpuid_xstate(
        leaf,
        subleaf,
        cranos_runtime::vtx_cpuid::VtxGuestXstate::disabled(),
    )
}
