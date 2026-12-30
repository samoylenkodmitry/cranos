use core::arch::asm;

use crate::svm::hypercalls::{V_INTR_MASKING, VMCB_INT_CTL};

use super::super::types::GuestRegs;
use super::fxsave::execute_vmrun_regs;
use super::xstate::{HostXsaveCaps, XsaveState};

#[repr(C)]
struct Xcr0Pair {
    host: u64,
    guest: u64,
}

macro_rules! define_vmrun_xsave_fn {
    ($name:ident, $save_insn:literal) => {
        #[inline(never)]
        unsafe fn $name(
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
