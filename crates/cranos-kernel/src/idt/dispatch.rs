use core::arch::asm;
use core::sync::atomic::Ordering;

use crate::gdt::{KERNEL_CS, KERNEL_DS};
use crate::kprintln;
use cranos_runtime::kernel_core_npt_fat32_hotpath::{
    ExceptionBannerInput, format_exception_banner_stack,
};
use cranos_x86::idt::{ExceptionFrame, FaultInfo, exception_name};

use super::fx::FxState;
use super::recovery::{
    __cranos_safe_rdmsr_fixup_ip, FAULT_RESUME_RBP, FAULT_RESUME_RIP, FAULT_RESUME_RSP, LAST_FAULT,
    is_safe_rdmsr_fixup, try_claim_ring0_recovery, try_claim_ring3_recovery,
};
use super::ring3::{
    ACTIVE_SLICE, PAUSED, RING3_DEADLINE_NS, RING3_FAULTED, RING3_OWNER_FS, RING3_RESUME_RBP,
    RING3_RESUME_RIP, RING3_RESUME_RSP, RING3_RET_RAX, RING3_SANDBOX_ACTIVE, SYSCALL_ENABLED,
    SYSCALL_PENDING, UserContext,
};

#[inline]
fn fault_info_from_frame(
    vector: u64,
    error_code: u64,
    cr2: u64,
    frame: &ExceptionFrame,
) -> FaultInfo {
    FaultInfo {
        vector,
        error_code,
        rip: frame.rip,
        cr2,
        rsp: frame.rsp,
        rax: frame.rax,
        rbx: frame.rbx,
        rcx: frame.rcx,
        rdx: frame.rdx,
        rsi: frame.rsi,
        rdi: frame.rdi,
    }
}

#[inline]
unsafe fn redirect_frame_to_ring3_resume(frame: &mut ExceptionFrame) {
    unsafe {
        frame.rip = RING3_RESUME_RIP;
        frame.cs = KERNEL_CS as u64;
        frame.ss = KERNEL_DS as u64;
        frame.rsp = RING3_RESUME_RSP;
        frame.rbp = RING3_RESUME_RBP;
        frame.rflags = 0x002;
    }
}

#[unsafe(no_mangle)]
pub(super) extern "C" fn exception_dispatch(frame: &mut ExceptionFrame, state: &FxState) -> u64 {
    let current_fs = crate::core_tls::current_fs_base();

    // Periodic LAPIC timer tick (vector 0x40): acknowledge EOI and preempt runaway Ring-3 code.
    if frame.vector == 0x40 {
        crate::smp::lapic_eoi();
        if current_fs != 0
            && RING3_OWNER_FS.load(Ordering::Acquire) == current_fs
            && (frame.cs & 3) == 3
            && RING3_SANDBOX_ACTIVE.load(Ordering::Acquire)
            && crate::cpu::now_nanos() >= RING3_DEADLINE_NS.load(Ordering::Acquire)
            && RING3_SANDBOX_ACTIVE.swap(false, Ordering::AcqRel)
        {
            unsafe {
                let target = ACTIVE_SLICE.load(Ordering::Acquire);
                if !target.is_null() {
                    let fs_base = (*target).fs_base;
                    target.write(UserContext {
                        regs: *frame,
                        fx: *state,
                        fs_base,
                    });
                    PAUSED.store(true, Ordering::Release);
                } else {
                    LAST_FAULT = fault_info_from_frame(0x40, 0, 0, frame);
                    RING3_FAULTED.store(true, Ordering::Release);
                }
                redirect_frame_to_ring3_resume(frame);
            }
            return 1;
        }
        return 0;
    }

    // Clean Ring-3 sandbox exit gate (INT 0x80, DPL=3): capture RAX and return to Ring 0.
    if frame.vector == 0x80 {
        if try_claim_ring3_recovery(frame.vector, frame.cs, frame.rip, current_fs, true) {
            RING3_RET_RAX.store(frame.rax, Ordering::Release);
            RING3_FAULTED.store(false, Ordering::Release);
            unsafe {
                redirect_frame_to_ring3_resume(frame);
            }
            return 1;
        }
        return 0;
    }

    // Headless Ring-3 worker syscall gate (INT 0x81, DPL=3): preserve complete UserContext.
    if frame.vector == 0x81 {
        if try_claim_ring3_recovery(frame.vector, frame.cs, frame.rip, current_fs, true) {
            unsafe {
                let target = ACTIVE_SLICE.load(Ordering::Acquire);
                if !target.is_null() && SYSCALL_ENABLED.load(Ordering::Acquire) {
                    let fs_base = (*target).fs_base;
                    target.write(UserContext {
                        regs: *frame,
                        fx: *state,
                        fs_base,
                    });
                    SYSCALL_PENDING.store(true, Ordering::Release);
                    RING3_FAULTED.store(false, Ordering::Release);
                } else {
                    LAST_FAULT = fault_info_from_frame(0x81, 0, 0, frame);
                    RING3_FAULTED.store(true, Ordering::Release);
                }
                redirect_frame_to_ring3_resume(frame);
            }
            return 1;
        }
        return 0;
    }

    let cr2: u64;
    unsafe { asm!("mov {}, cr2", out(reg) cr2, options(nomem, nostack)) };

    // Lock-free per-core MSR read `#GP` (vector 13) exception fixup (safe concurrently on all
    // APs and BSP without touching global recovery slots or LAST_FAULT).
    if is_safe_rdmsr_fixup(frame.vector, frame.cs, frame.rip) {
        frame.rip = core::ptr::addr_of!(__cranos_safe_rdmsr_fixup_ip) as u64;
        return 1;
    }

    // Recoverable Ring-3 hardware sandbox fault (#PF/#GP/#UD/#DE/#SS/#BP/#XM), including
    // `#GP` on `iretq` inside the BSP user-FS transition window: check owner + context first!
    if try_claim_ring3_recovery(frame.vector, frame.cs, frame.rip, current_fs, false) {
        unsafe {
            LAST_FAULT = fault_info_from_frame(frame.vector, frame.error_code, cr2, frame);
            RING3_FAULTED.store(true, Ordering::Release);
            redirect_frame_to_ring3_resume(frame);
        }
        return 1;
    }

    // Recoverable Ring-0 sandbox fault (distinct from Ring-3 / transition-window faults):
    // check owner + Ring-0 context before modifying `FAULT_RECOVERY_ACTIVE`.
    if try_claim_ring0_recovery(frame.vector, frame.cs, frame.rip, current_fs) {
        unsafe {
            LAST_FAULT = fault_info_from_frame(frame.vector, frame.error_code, cr2, frame);
            frame.rip = FAULT_RESUME_RIP;
            frame.rsp = FAULT_RESUME_RSP;
            frame.rbp = FAULT_RESUME_RBP;
            // Guarantee IF=0 and DF=0 on resume even if sandboxed code modified flags.
            frame.rflags = (frame.rflags & !((1 << 9) | (1 << 10))) | 0x002;
        }
        return 1;
    }

    let name = exception_name(frame.vector);
    kprintln!("\n=== CPU EXCEPTION: {} (vec={}) ===", name, frame.vector);
    kprintln!(
        "  RIP={:#018x} CS={:#x} RFLAGS={:#018x} ERR={:#x}",
        frame.rip,
        frame.cs,
        frame.rflags,
        frame.error_code
    );
    kprintln!(
        "  RSP={:#018x} RBP={:#018x} CR2={:#018x}",
        frame.rsp,
        frame.rbp,
        cr2
    );
    kprintln!(
        "  RAX={:#018x} RBX={:#018x} RCX={:#018x} RDX={:#018x}",
        frame.rax,
        frame.rbx,
        frame.rcx,
        frame.rdx
    );
    kprintln!(
        "  RSI={:#018x} RDI={:#018x} R8 ={:#018x} R9 ={:#018x}",
        frame.rsi,
        frame.rdi,
        frame.r8,
        frame.r9
    );
    crate::power::restore_auto_fans();
    let mut banner_buf = [0u8; 320];
    let msg = format_exception_banner_stack(
        &ExceptionBannerInput {
            name,
            vector: frame.vector,
            rip: frame.rip,
            error_code: frame.error_code,
            cr2,
            rsp: frame.rsp,
            rax: frame.rax,
            rbx: frame.rbx,
            rcx: frame.rcx,
            rdx: frame.rdx,
        },
        &mut banner_buf,
    );
    crate::fb::diag_panic_banner(msg);
    crate::crash_log::record(msg);
    kprintln!("Auto-rebooting in 12s...");
    crate::cpu::busy_wait_us(12_000_000);
    crate::cpu::reboot();
}
