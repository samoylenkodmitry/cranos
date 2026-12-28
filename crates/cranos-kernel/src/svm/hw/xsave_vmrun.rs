use core::arch::asm;

use crate::ring0;

use super::super::hypercalls::{
    SAVE_CPL, SAVE_CR4, SAVE_RAX, SAVE_RIP, V_INTR_MASKING, VMCB_EVENTINJ, VMCB_INT_CTL,
    VMCB_NEXT_RIP,
};
use super::types::GuestRegs;
use super::vmcb_io::{rd_u8, rd_u64, wr_u64};

#[repr(C, align(64))]
pub(crate) struct XsaveState([u8; 832]);

impl XsaveState {
    pub(crate) fn reset_default() -> Self {
        let mut s = Self([0u8; 832]);
        s.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
        s.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
        // XSTATE_BV = x87 | SSE so XRSTOR64 loads FCW/MXCSR and initializes YMM_Hi128 to zero.
        s.0[512..520].copy_from_slice(&0x3u64.to_le_bytes());
        s
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn load_bytes(&mut self, src: &[u8]) {
        let take = src.len().min(self.0.len());
        self.0[..take].copy_from_slice(&src[..take]);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct HostXsaveCaps {
    pub(crate) host_xcr0: u64,
    pub(crate) host_sub1_eax: u32,
}

#[repr(C)]
struct Xcr0Pair {
    host: u64,
    guest: u64,
}

pub(crate) fn probe_host_xsave_avx() -> Option<HostXsaveCaps> {
    let (_, _, c1, _) = ring0::cpuid_read(1, 0);
    let required = (1u32 << 26) | (1u32 << 27) | (1u32 << 28); // XSAVE | OSXSAVE | AVX
    if (c1 & required) != required {
        return None;
    }
    let (a0, _, _, _) = ring0::cpuid_read(0xD, 0);
    if (a0 & 0x7) != 0x7 {
        return None;
    }
    let (a2, b2, _, _) = ring0::cpuid_read(0xD, 2);
    if a2 != cranos_runtime::svm_xstate::YMM_HI_SIZE
        || b2 != cranos_runtime::svm_xstate::YMM_HI_OFFSET
    {
        return None;
    }
    let (lo, hi): (u32, u32);
    unsafe {
        asm!(
            "xgetbv",
            in("ecx") 0u32,
            out("eax") lo,
            out("edx") hi,
            options(nomem, nostack)
        );
    }
    let host_xcr0 = (lo as u64) | ((hi as u64) << 32);
    if (host_xcr0 & 0x7) != 0x7 {
        return None;
    }
    let (host_sub1_eax, _, _, _) = ring0::cpuid_read(0xD, 1);
    Some(HostXsaveCaps {
        host_xcr0,
        host_sub1_eax,
    })
}

pub(crate) unsafe fn handle_guest_xsetbv(
    vmcb_pa: u64,
    regs: &GuestRegs,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: &mut u64,
) {
    let cpl = unsafe { rd_u8(vmcb_pa, SAVE_CPL) };
    let cr4 = unsafe { rd_u64(vmcb_pa, SAVE_CR4) };
    let eax = unsafe { rd_u64(vmcb_pa, SAVE_RAX) } as u32;
    let valid = host_xsave.and_then(|caps| {
        if cpl != 0 || (cr4 & (1 << 18)) == 0 {
            return None;
        }
        cranos_runtime::svm_xstate::validate_guest_xsetbv(
            regs.rcx as u32,
            eax,
            regs.rdx as u32,
            caps.host_xcr0,
        )
    });
    if let Some(new_xcr0) = valid {
        *guest_xcr0 = new_xcr0;
        let nrip = unsafe { rd_u64(vmcb_pa, VMCB_NEXT_RIP) };
        let next = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(vmcb_pa, SAVE_RIP) }.wrapping_add(3)
        };
        unsafe { wr_u64(vmcb_pa, SAVE_RIP, next) };
    } else {
        // Inject #GP(0): Valid | ErrorCodeValid | Exception (3) | Vector 13.
        unsafe {
            wr_u64(
                vmcb_pa,
                VMCB_EVENTINJ,
                (1u64 << 31) | (1u64 << 11) | (3u64 << 8) | 13,
            )
        };
    }
}

#[inline(never)]
pub(crate) unsafe fn execute_vmrun_regs(
    vmcb_pa: u64,
    host_vmcb_pa: u64,
    regs: *mut GuestRegs,
    host_fx: *mut XsaveState,
    guest_fx: *mut XsaveState,
) {
    unsafe {
        asm!(
            "push rbx",
            "push rbp",
            "push r12",
            "push r13",
            "push r14",
            "push r15",
            "pushfq",
            "cli",
            "clgi",
            // With V_INTR_MASKING the saved host IF controls physical IRQs
            // during VMRUN. GIF stays clear throughout the host state swap.
            "test dword ptr [rax + {int_ctl}], {mask}",
            "jz 2f",
            "sti",
            "2:",
            "fxsave64 [r10]",
            "fxrstor64 [r11]",
            "mov r9, rax",
            "mov rax, r8",
            "vmsave rax",
            "mov rax, r9",
            "vmload rax",
            "push r10",
            "push r11",
            "push r8",
            "push rdi",
            "mov rbx, [rdi + 0]",
            "mov rcx, [rdi + 8]",
            "mov rdx, [rdi + 16]",
            "mov rsi, [rdi + 24]",
            "mov rbp, [rdi + 40]",
            "mov r8,  [rdi + 48]",
            "mov r9,  [rdi + 56]",
            "mov r10, [rdi + 64]",
            "mov r11, [rdi + 72]",
            "mov r12, [rdi + 80]",
            "mov r13, [rdi + 88]",
            "mov r14, [rdi + 96]",
            "mov r15, [rdi + 104]",
            "mov rdi, [rdi + 32]",
            "vmrun rax",
            "cli",
            "xchg rdi, [rsp]",
            "mov [rdi + 0],   rbx",
            "mov [rdi + 8],   rcx",
            "mov [rdi + 16],  rdx",
            "mov [rdi + 24],  rsi",
            "mov [rdi + 40],  rbp",
            "mov [rdi + 48],  r8",
            "mov [rdi + 56],  r9",
            "mov [rdi + 64],  r10",
            "mov [rdi + 72],  r11",
            "mov [rdi + 80],  r12",
            "mov [rdi + 88],  r13",
            "mov [rdi + 96],  r14",
            "mov [rdi + 104], r15",
            "pop rcx",
            "mov [rdi + 32],  rcx",
            "vmsave rax",
            "pop rax",
            "vmload rax",
            "pop r11",
            "fxsave64 [r11]",
            "pop r10",
            "fxrstor64 [r10]",
            "stgi",
            "popfq",
            "pop r15",
            "pop r14",
            "pop r13",
            "pop r12",
            "pop rbp",
            "pop rbx",
            int_ctl = const VMCB_INT_CTL,
            mask = const V_INTR_MASKING,
            inout("rax") vmcb_pa => _,
            inout("r8") host_vmcb_pa => _,
            inout("rdi") regs => _,
            inout("r10") host_fx => _,
            inout("r11") guest_fx => _,
            out("rcx") _,
            out("rdx") _,
            out("rsi") _,
            out("r9") _,
            options(preserves_flags)
        );
    }
}

macro_rules! define_vmrun_xsave_fn {
    ($name:ident, $save_insn:literal) => {
        #[inline(never)]
        pub(crate) unsafe fn $name(
            vmcb_pa: u64,
            host_vmcb_pa: u64,
            regs: *mut GuestRegs,
            host_xs: *mut XsaveState,
            guest_xs: *mut XsaveState,
            host_xcr0: u64,
            guest_xcr0: u64,
        ) {
            let xcr0 = Xcr0Pair {
                host: host_xcr0,
                guest: guest_xcr0,
            };
            let xcr0_ptr = &xcr0 as *const Xcr0Pair;
            unsafe {
                asm!(
                    "push rbx",
                    "push rbp",
                    "push r12",
                    "push r13",
                    "push r14",
                    "push r15",
                    "pushfq",
                    "cli",
                    "clgi",
                    "test dword ptr [rax + {int_ctl}], {mask}",
                    "jz 2f",
                    "sti",
                    "2:",
                    "mov r9, rax",
                    "mov eax, 7",
                    "xor edx, edx",
                    concat!($save_insn, " [r10]"),
                    "mov eax, 7",
                    "xor edx, edx",
                    "xrstor64 [r11]",
                    "mov rax, [rsi + 8]",
                    "cmp rax, [rsi + 0]",
                    "je 3f",
                    "mov rdx, rax",
                    "shr rdx, 32",
                    "xor ecx, ecx",
                    "xsetbv",
                    "3:",
                    "mov rax, r8",
                    "vmsave rax",
                    "mov rax, r9",
                    "vmload rax",
                    "push rsi",
                    "push r10",
                    "push r11",
                    "push r8",
                    "push rdi",
                    "mov rbx, [rdi + 0]",
                    "mov rcx, [rdi + 8]",
                    "mov rdx, [rdi + 16]",
                    "mov rsi, [rdi + 24]",
                    "mov rbp, [rdi + 40]",
                    "mov r8,  [rdi + 48]",
                    "mov r9,  [rdi + 56]",
                    "mov r10, [rdi + 64]",
                    "mov r11, [rdi + 72]",
                    "mov r12, [rdi + 80]",
                    "mov r13, [rdi + 88]",
                    "mov r14, [rdi + 96]",
                    "mov r15, [rdi + 104]",
                    "mov rdi, [rdi + 32]",
                    "vmrun rax",
                    "cli",
                    "xchg rdi, [rsp]",
                    "mov [rdi + 0],   rbx",
                    "mov [rdi + 8],   rcx",
                    "mov [rdi + 16],  rdx",
                    "mov [rdi + 24],  rsi",
                    "mov [rdi + 40],  rbp",
                    "mov [rdi + 48],  r8",
                    "mov [rdi + 56],  r9",
                    "mov [rdi + 64],  r10",
                    "mov [rdi + 72],  r11",
                    "mov [rdi + 80],  r12",
                    "mov [rdi + 88],  r13",
                    "mov [rdi + 96],  r14",
                    "mov [rdi + 104], r15",
                    "pop rcx",
                    "mov [rdi + 32],  rcx",
                    "vmsave rax",
                    "pop rax",
                    "vmload rax",
                    "pop r11",
                    "pop r10",
                    "pop rsi",
                    "mov rax, [rsi + 0]",
                    "cmp rax, [rsi + 8]",
                    "je 4f",
                    "mov rdx, rax",
                    "shr rdx, 32",
                    "xor ecx, ecx",
                    "xsetbv",
                    "4:",
                    "mov eax, 7",
                    "xor edx, edx",
                    concat!($save_insn, " [r11]"),
                    "mov eax, 7",
                    "xor edx, edx",
                    "xrstor64 [r10]",
                    "stgi",
                    "popfq",
                    "pop r15",
                    "pop r14",
                    "pop r13",
                    "pop r12",
                    "pop rbp",
                    "pop rbx",
                    int_ctl = const VMCB_INT_CTL,
                    mask = const V_INTR_MASKING,
                    inout("rax") vmcb_pa => _,
                    inout("r8") host_vmcb_pa => _,
                    inout("rdi") regs => _,
                    inout("r10") host_xs => _,
                    inout("r11") guest_xs => _,
                    inout("rsi") xcr0_ptr => _,
                    out("rcx") _,
                    out("rdx") _,
                    out("r9") _,
                    options(preserves_flags)
                );
            }
        }
    };
}

define_vmrun_xsave_fn!(execute_vmrun_regs_xsave, "xsave64");
define_vmrun_xsave_fn!(execute_vmrun_regs_xsaveopt, "xsaveopt64");

#[inline]
pub(crate) unsafe fn run_vmrun_with_state(
    vmcb_pa: u64,
    host_vmcb_pa: u64,
    regs: *mut GuestRegs,
    host_xs: *mut XsaveState,
    guest_xs: *mut XsaveState,
    host_xsave: Option<HostXsaveCaps>,
    guest_xcr0: u64,
) {
    let run = || unsafe {
        if let Some(caps) = host_xsave {
            if (caps.host_sub1_eax & 1) != 0 {
                execute_vmrun_regs_xsaveopt(
                    vmcb_pa,
                    host_vmcb_pa,
                    regs,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    guest_xcr0,
                );
            } else {
                execute_vmrun_regs_xsave(
                    vmcb_pa,
                    host_vmcb_pa,
                    regs,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    guest_xcr0,
                );
            }
        } else {
            execute_vmrun_regs(vmcb_pa, host_vmcb_pa, regs, host_xs, guest_xs);
        }
    };
    unsafe { crate::guest_clock::with_rate(vmcb_pa, run) }
}
