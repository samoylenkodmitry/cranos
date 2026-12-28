use core::arch::naked_asm;

use cranos_x86::idt::ExceptionFrame;

use super::dispatch::exception_dispatch;
use super::fx::{KERNEL_FX, USE_XSAVE, restore_fx, save_fx};
use super::recovery::{
    __cranos_ring3_enter_user_fs_end, __cranos_ring3_enter_user_fs_start,
    __cranos_ring3_exit_user_fs_end, __cranos_ring3_exit_user_fs_start, MSR_FS_BASE,
};
use super::ring3::KERNEL_RING3_FS_BASE;

#[unsafe(naked)]
extern "C" fn common_exception_stub() {
    naked_asm!(
        "push rax",
        "push rbx",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push rbp",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov rbx, rsp",
        // Switch back to BSP kernel IA32_FS_BASE BEFORE entering Rust
        // (`exception_dispatch`) whenever either:
        //   1. The trap entered from Ring 3 (`(entry CS & 3) != 0`), or
        //   2. A Ring-0 fault (e.g. `#GP` on `iretq`) or NMI hit one of the two
        //      BSP-only transition windows where user `IA32_FS_BASE` is live
        //      between `wrmsr` and `iretq`.
        // Ordinary Ring-0 traps and all AP exceptions take the fast skip path
        // (`r13 = 0`) and leave the active core's kernel `IA32_FS_BASE` untouched.
        "xor r13d, r13d",
        "test qword ptr [rbx + {cs_off}], 3",
        "jnz 10f",
        "mov rax, [rbx + {rip_off}]",
        "lea rcx, [rip + {enter_fs_start}]",
        "cmp rax, rcx",
        "jb 9f",
        "lea rcx, [rip + {enter_fs_end}]",
        "cmp rax, rcx",
        "jb 10f",
        "9:",
        "lea rcx, [rip + {exit_fs_start}]",
        "cmp rax, rcx",
        "jb 11f",
        "lea rcx, [rip + {exit_fs_end}]",
        "cmp rax, rcx",
        "jae 11f",
        "10:",
        "mov ecx, {msr_fs_base}",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov r12, rax",
        "mov r13d, 1",
        "mov rax, [rip + {kern_fs}]",
        "mov rdx, rax",
        "shr rdx, 32",
        "mov ecx, {msr_fs_base}",
        "wrmsr",
        "11:",
        save_fx!(),
        "fxrstor64 [rip + {clean}]",
        "mov rsi, rsp",
        "mov rdi, rbx",
        "call {handler}",
        restore_fx!(),
        "mov rsp, rbx",
        // Restore user IA32_FS_BASE ONLY if `r13 != 0` AND we are returning either
        // to Ring 3 (`(exit CS & 3) != 0`) or back into a BSP user-FS transition
        // window (e.g. non-redirected NMI). If `exception_dispatch` redirected
        // `frame.rip = RING3_RESUME_RIP` (`__cranos_ring3_enter_user_fs_end`) and
        // `frame.cs = KERNEL_CS`, keep BSP kernel `IA32_FS_BASE`.
        "test r13, r13",
        "jz 12f",
        "test qword ptr [rbx + {cs_off}], 3",
        "jnz 14f",
        "mov rax, [rbx + {rip_off}]",
        "lea rcx, [rip + {enter_fs_start}]",
        "cmp rax, rcx",
        "jb 13f",
        "lea rcx, [rip + {enter_fs_end}]",
        "cmp rax, rcx",
        "jb 14f",
        "13:",
        "lea rcx, [rip + {exit_fs_start}]",
        "cmp rax, rcx",
        "jb 12f",
        "lea rcx, [rip + {exit_fs_end}]",
        "cmp rax, rcx",
        "jb 14f",
        "12:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rbp",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rbx",
        "pop rax",
        "add rsp, 16",
        "iretq",
        // Dedicated BSP-only user-FS return epilogue so APs and ordinary Ring-0
        // returns at `12:` never share an instruction range with user `FS_BASE`.
        "14:",
        "mov rax, r12",
        "mov rdx, rax",
        "shr rdx, 32",
        "mov ecx, {msr_fs_base}",
        "wrmsr",
        ".globl __cranos_ring3_exit_user_fs_start",
        ".hidden __cranos_ring3_exit_user_fs_start",
        "__cranos_ring3_exit_user_fs_start:",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rbp",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rbx",
        "pop rax",
        "add rsp, 16",
        "iretq",
        ".globl __cranos_ring3_exit_user_fs_end",
        ".hidden __cranos_ring3_exit_user_fs_end",
        "__cranos_ring3_exit_user_fs_end:",
        handler = sym exception_dispatch,
        clean = sym KERNEL_FX,
        xsave = sym USE_XSAVE,
        cs_off = const core::mem::offset_of!(ExceptionFrame, cs),
        rip_off = const core::mem::offset_of!(ExceptionFrame, rip),
        msr_fs_base = const MSR_FS_BASE,
        kern_fs = sym KERNEL_RING3_FS_BASE,
        enter_fs_start = sym __cranos_ring3_enter_user_fs_start,
        enter_fs_end = sym __cranos_ring3_enter_user_fs_end,
        exit_fs_start = sym __cranos_ring3_exit_user_fs_start,
        exit_fs_end = sym __cranos_ring3_exit_user_fs_end,
    );
}

macro_rules! exc_no_err {
    ($name:ident, $vec:literal) => {
        #[unsafe(naked)]
        pub(super) extern "C" fn $name() {
            naked_asm!(
                "push 0",
                "push {vec}",
                "jmp {common}",
                vec = const $vec,
                common = sym common_exception_stub,
            );
        }
    };
}

macro_rules! exc_with_err {
    ($name:ident, $vec:literal) => {
        #[unsafe(naked)]
        pub(super) extern "C" fn $name() {
            naked_asm!(
                "push {vec}",
                "jmp {common}",
                vec = const $vec,
                common = sym common_exception_stub,
            );
        }
    };
}

exc_no_err!(isr_de, 0);
exc_no_err!(isr_db, 1);
exc_no_err!(isr_nmi, 2);
exc_no_err!(isr_bp, 3);
exc_no_err!(isr_ud, 6);
exc_no_err!(isr_nm, 7);
exc_with_err!(isr_df, 8);
exc_with_err!(isr_ts, 10);
exc_with_err!(isr_np, 11);
exc_with_err!(isr_ss, 12);
exc_with_err!(isr_gp, 13);
exc_with_err!(isr_pf, 14);
exc_no_err!(isr_mf, 16);
exc_no_err!(isr_xm, 19);
exc_no_err!(isr_lapic_timer, 0x40);
exc_no_err!(isr_ring3_exit, 0x80);
exc_no_err!(isr_ring3_syscall, 0x81);

#[unsafe(naked)]
pub(super) extern "C" fn isr_spurious() {
    naked_asm!("iretq");
}

#[unsafe(naked)]
pub(super) extern "C" fn isr_lapic_eoi() {
    naked_asm!(
        "push rbp",
        "mov rbp, rsp",
        "push rax",
        "push rcx",
        "push rdx",
        "push rsi",
        "push rdi",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "cld",
        "and rsp, -16",
        "call {eoi}",
        "lea rsp, [rbp - 72]",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdi",
        "pop rsi",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "pop rbp",
        "iretq",
        eoi = sym crate::smp::lapic_eoi,
    );
}
