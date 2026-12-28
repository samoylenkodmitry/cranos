use core::arch::naked_asm;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

use crate::gdt::{KERNEL_DS, USER_CS, USER_DS};
use cranos_x86::idt::{ExceptionFrame, FaultInfo};

use super::fx::{CLEAN, FxState, USE_XSAVE, restore_fx, save_fx};
use super::recovery::{LAST_FAULT, MSR_FS_BASE};

// Core-0 (BSP)-only Ring-3 hardware sandbox trampoline state.
// `KERNEL_RING3_FS_BASE` is strictly BSP-owned because AP cores never enter Ring 3.
#[unsafe(no_mangle)]
pub(super) static RING3_SANDBOX_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static RING3_OWNER_FS: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_DEADLINE_NS: AtomicU64 = AtomicU64::new(u64::MAX);
#[unsafe(no_mangle)]
pub(super) static mut RING3_RESUME_RIP: u64 = 0;
#[unsafe(no_mangle)]
pub(super) static mut RING3_RESUME_RSP: u64 = 0;
#[unsafe(no_mangle)]
pub(super) static mut RING3_RESUME_RBP: u64 = 0;
#[unsafe(no_mangle)]
pub(super) static mut KERNEL_RING3_FS_BASE: u64 = 0;
pub(super) static RING3_RET_RAX: AtomicU64 = AtomicU64::new(0);
pub(super) static RING3_FAULTED: AtomicBool = AtomicBool::new(false);

pub(super) static ACTIVE_SLICE: AtomicPtr<UserContext> = AtomicPtr::new(core::ptr::null_mut());
pub(super) static PAUSED: AtomicBool = AtomicBool::new(false);
pub(super) static SYSCALL_ENABLED: AtomicBool = AtomicBool::new(false);
pub(super) static SYSCALL_PENDING: AtomicBool = AtomicBool::new(false);

/// Outcome of one preemptible Ring-3 worker execution slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceStop {
    /// LAPIC preemption timer fired; resume via `step_worker`.
    Preempted,
    /// Ring-3 invoked `INT 0x81`; inspect `regs()`, set `rax`, and resume via `step_worker`.
    Syscall,
    /// Ring-3 exited cleanly through the `INT 0x80` exit gate with `rax`.
    Exited(u64),
}

#[repr(C)]
pub struct UserContext {
    pub(super) regs: ExceptionFrame,
    pub(super) fx: FxState,
    pub(super) fs_base: u64,
}

impl UserContext {
    pub fn new(entry: u64, stack: u64, args: [u64; 6]) -> Self {
        let [rdi, rsi, rdx, rcx, r8, r9] = args;
        Self {
            regs: ExceptionFrame {
                rip: entry,
                rsp: stack,
                cs: USER_CS as u64,
                ss: USER_DS as u64,
                rflags: 0x202,
                rdi,
                rsi,
                rdx,
                rcx,
                r8,
                r9,
                ..Default::default()
            },
            fx: CLEAN,
            fs_base: 0,
        }
    }

    pub fn instruction(&self) -> u64 {
        self.regs.rip
    }

    pub fn regs(&self) -> &ExceptionFrame {
        &self.regs
    }

    pub fn set_syscall_return(&mut self, value: i64) {
        self.regs.rax = value as u64;
    }

    pub fn set_fs_base(&mut self, va: u64) {
        self.fs_base = va;
    }

    /// The caller owns the runner, the stack and the active address space.
    /// A yield copies the live interrupt frame back into this object.
    pub unsafe fn slice(&mut self) -> Result<Option<u64>, FaultInfo> {
        match unsafe { enter(self, 1, true, false) }? {
            SliceStop::Preempted => Ok(None),
            SliceStop::Exited(v) => Ok(Some(v)),
            SliceStop::Syscall => unreachable!("syscalls disabled on GUI slices"),
        }
    }

    /// Runs one preemptible slice for a headless native worker with `INT 0x81` syscalls enabled.
    pub unsafe fn step_worker(&mut self, slice_ms: u64) -> Result<SliceStop, FaultInfo> {
        unsafe { enter(self, slice_ms.max(1), true, true) }
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn try_call_ring3(
    entry_rip: u64,
    user_rsp: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    scratch_va: u64,
    scratch_len: u64,
    timeout_ms: u64,
) -> Result<u64, FaultInfo> {
    let mut context = UserContext::new(
        entry_rip,
        user_rsp,
        [a0, a1, a2, a3, scratch_va, scratch_len],
    );
    // The bootstrap ABI reports a timer fault directly. It has no scheduler.
    match unsafe { enter(&mut context, timeout_ms, false, false) }? {
        SliceStop::Exited(v) => Ok(v),
        SliceStop::Preempted | SliceStop::Syscall => unreachable!("bootstrap cannot yield"),
    }
}

unsafe fn enter(
    ctx: &mut UserContext,
    timeout_ms: u64,
    slice: bool,
    allow_syscall: bool,
) -> Result<SliceStop, FaultInfo> {
    assert!(
        crate::core_tls::is_bsp(),
        "Ring-3 trampoline and KERNEL_RING3_FS_BASE are strictly BSP-only"
    );
    let deadline = if crate::smp::lapic_timer_ready() && timeout_ms > 0 {
        crate::cpu::now_nanos().saturating_add(timeout_ms.saturating_mul(1_000_000))
    } else {
        ctx.regs.rflags &= !0x200;
        u64::MAX
    };
    RING3_DEADLINE_NS.store(deadline, Ordering::Release);
    PAUSED.store(false, Ordering::Release);
    SYSCALL_PENDING.store(false, Ordering::Release);
    SYSCALL_ENABLED.store(slice && allow_syscall, Ordering::Release);
    let ptr = core::ptr::from_mut(ctx);
    if slice {
        ACTIVE_SLICE.store(ptr, Ordering::Release);
    }
    RING3_OWNER_FS.store(crate::core_tls::current_fs_base(), Ordering::Release);
    RING3_RET_RAX.store(0, Ordering::Release);
    RING3_FAULTED.store(false, Ordering::Release);
    unsafe {
        try_call_ring3_trampoline(ptr);
    }
    RING3_SANDBOX_ACTIVE.store(false, Ordering::Release);
    RING3_OWNER_FS.store(0, Ordering::Release);
    ACTIVE_SLICE.store(core::ptr::null_mut(), Ordering::Release);
    SYSCALL_ENABLED.store(false, Ordering::Release);
    RING3_DEADLINE_NS.store(u64::MAX, Ordering::Release);
    if SYSCALL_PENDING.load(Ordering::Acquire) {
        Ok(SliceStop::Syscall)
    } else if PAUSED.load(Ordering::Acquire) {
        Ok(SliceStop::Preempted)
    } else if RING3_FAULTED.load(Ordering::Acquire) {
        Err(unsafe { LAST_FAULT })
    } else {
        Ok(SliceStop::Exited(RING3_RET_RAX.load(Ordering::Acquire)))
    }
}

#[unsafe(naked)]
unsafe extern "sysv64" fn try_call_ring3_trampoline(ctx: *const UserContext) {
    naked_asm!(
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "mov rbp,rsp",
        "mov r11,rdi",
        // Save BSP kernel IA32_FS_BASE before touching user state so zero Rust
        // instructions ever run with user FS_BASE active.
        "mov ecx, {msr_fs_base}",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rip + {kern_fs}], rax",
        save_fx!(),
        "lea rax, [rip + 2f]",
        "mov [rip + {resume_rip}], rax",
        "mov [rip + {resume_rsp}], rsp",
        "mov [rip + {resume_rbp}], rbp",
        "cmp byte ptr [rip + {xsave}], 0",
        "je 3f",
        "mov eax,7",
        "xor edx,edx",
        "xrstor64 [r11 + {fx}]",
        "jmp 4f",
        "3:",
        "fxrstor64 [r11 + {fx}]",
        "4:",
        "mov ax, {user_ds}",
        "mov ds, ax",
        "mov es, ax",
        // Rebuild IRET on the host stack. Never use an application pointer
        // as the supervisor stack, even for the register pops.
        "push {user_ds}",
        "push qword ptr [r11 + {user_rsp}]",
        "push qword ptr [r11 + {user_flags}]",
        "push {user_cs}",
        "push qword ptr [r11 + {user_rip}]",
        "mov byte ptr [rip + {active}], 1",
        // Keep IF=0 across the short, non-faulting register-load window between
        // writing user `IA32_FS_BASE` and `iretq`, so no maskable IRQ can arrive
        // with kernel CS and user FS_BASE (only non-faulting GPR loads follow).
        "cli",
        // Always load `ctx.fs_base` into IA32_FS_BASE (even when 0) right before
        // loading user GPRs and executing `iretq`. Any fault (e.g. #GP on iretq)
        // or NMI in `[__cranos_ring3_enter_user_fs_start, __cranos_ring3_enter_user_fs_end)`
        // is detected by `common_exception_stub`, which restores BSP kernel FS_BASE
        // before entering Rust.
        "mov rax, [r11 + {fs_base_offset}]",
        "mov rdx, rax",
        "shr rdx, 32",
        "mov ecx, {msr_fs_base}",
        "wrmsr",
        ".globl __cranos_ring3_enter_user_fs_start",
        ".hidden __cranos_ring3_enter_user_fs_start",
        "__cranos_ring3_enter_user_fs_start:",
        "mov r15, [r11 + {r15_offset}]",
        "mov r14, [r11 + {r14_offset}]",
        "mov r13, [r11 + {r13_offset}]",
        "mov r12, [r11 + {r12_offset}]",
        "mov r10, [r11 + {r10_offset}]",
        "mov r9, [r11 + {r9_offset}]",
        "mov r8, [r11 + {r8_offset}]",
        "mov rbp, [r11 + {rbp_offset}]",
        "mov rdi, [r11 + {rdi_offset}]",
        "mov rsi, [r11 + {rsi_offset}]",
        "mov rdx, [r11 + {rdx_offset}]",
        "mov rcx, [r11 + {rcx_offset}]",
        "mov rbx, [r11 + {rbx_offset}]",
        "mov rax, [r11 + {rax_offset}]",
        "mov r11, [r11 + {r11_offset}]",
        "iretq",
        ".globl __cranos_ring3_enter_user_fs_end",
        ".hidden __cranos_ring3_enter_user_fs_end",
        "__cranos_ring3_enter_user_fs_end:",
        "2:",
        "mov rax, [rip + {kern_fs}]",
        "mov rdx, rax",
        "shr rdx, 32",
        "mov ecx, {msr_fs_base}",
        "wrmsr",
        restore_fx!(),
        "mov rsp, rbp",
        "mov ax, {kern_ds}",
        "mov ds, ax",
        "mov es, ax",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
        r15_offset = const core::mem::offset_of!(ExceptionFrame, r15),
        r14_offset = const core::mem::offset_of!(ExceptionFrame, r14),
        r13_offset = const core::mem::offset_of!(ExceptionFrame, r13),
        r12_offset = const core::mem::offset_of!(ExceptionFrame, r12),
        r10_offset = const core::mem::offset_of!(ExceptionFrame, r10),
        r9_offset = const core::mem::offset_of!(ExceptionFrame, r9),
        r8_offset = const core::mem::offset_of!(ExceptionFrame, r8),
        rbp_offset = const core::mem::offset_of!(ExceptionFrame, rbp),
        rdi_offset = const core::mem::offset_of!(ExceptionFrame, rdi),
        rsi_offset = const core::mem::offset_of!(ExceptionFrame, rsi),
        rdx_offset = const core::mem::offset_of!(ExceptionFrame, rdx),
        rcx_offset = const core::mem::offset_of!(ExceptionFrame, rcx),
        rbx_offset = const core::mem::offset_of!(ExceptionFrame, rbx),
        rax_offset = const core::mem::offset_of!(ExceptionFrame, rax),
        r11_offset = const core::mem::offset_of!(ExceptionFrame, r11),
        xsave = sym USE_XSAVE,
        fx = const core::mem::offset_of!(UserContext, fx),
        user_rsp = const core::mem::offset_of!(ExceptionFrame, rsp),
        user_flags = const core::mem::offset_of!(ExceptionFrame, rflags),
        user_rip = const core::mem::offset_of!(ExceptionFrame, rip),
        resume_rip = sym RING3_RESUME_RIP,
        resume_rsp = sym RING3_RESUME_RSP,
        resume_rbp = sym RING3_RESUME_RBP,
        active = sym RING3_SANDBOX_ACTIVE,
        user_ds = const USER_DS as u64,
        user_cs = const USER_CS as u64,
        kern_ds = const KERNEL_DS as u64,
        fs_base_offset = const core::mem::offset_of!(UserContext, fs_base),
        msr_fs_base = const MSR_FS_BASE,
        kern_fs = sym KERNEL_RING3_FS_BASE,
    );
}
