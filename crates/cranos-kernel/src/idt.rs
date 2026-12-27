use alloc::string::String;
use core::arch::{asm, naked_asm};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::gdt::{KERNEL_CS, KERNEL_DS, USER_CS, USER_DS};
use crate::kprintln;
use cranos_runtime::kernel_core_npt_fat32_hotpath::{
    ExceptionBannerInput, FaultShortInput, format_exception_banner_stack, format_fault_short,
};

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct IdtEntry {
    offset_lo: u16,
    selector: u16,
    ist: u8,
    type_attr: u8,
    offset_mid: u16,
    offset_hi: u32,
    zero: u32,
}

impl IdtEntry {
    const fn missing() -> Self {
        Self {
            offset_lo: 0,
            selector: 0,
            ist: 0,
            type_attr: 0,
            offset_mid: 0,
            offset_hi: 0,
            zero: 0,
        }
    }

    fn interrupt_gate(handler: u64, ist: u8) -> Self {
        Self {
            offset_lo: handler as u16,
            selector: KERNEL_CS,
            ist,
            type_attr: 0x8E, // Present, DPL=0, 64-bit Interrupt Gate
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }

    fn user_interrupt_gate(handler: u64, ist: u8) -> Self {
        Self {
            offset_lo: handler as u16,
            selector: KERNEL_CS,
            ist,
            type_attr: 0xEE, // Present, DPL=3, 64-bit Interrupt Gate (callable from Ring 3)
            offset_mid: (handler >> 16) as u16,
            offset_hi: (handler >> 32) as u32,
            zero: 0,
        }
    }
}

#[repr(C, packed)]
struct IdtPointer {
    limit: u16,
    base: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct ExceptionFrame {
    pub r15: u64,
    pub r14: u64,
    pub r13: u64,
    pub r12: u64,
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rbp: u64,
    pub rdi: u64,
    pub rsi: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rbx: u64,
    pub rax: u64,
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cs: u64,
    pub rflags: u64,
    pub rsp: u64,
    pub ss: u64,
}

/// Captured CPU exception state returned cleanly to Ring-0 sandbox callers instead of rebooting.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaultInfo {
    pub vector: u64,
    pub error_code: u64,
    pub rip: u64,
    pub cr2: u64,
    pub rsp: u64,
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
}

impl FaultInfo {
    pub fn vector_name(&self) -> &'static str {
        exception_name(self.vector)
    }

    pub fn format_short(&self) -> String {
        format_fault_short(&FaultShortInput {
            vector_name: self.vector_name(),
            vector: self.vector,
            error_code: self.error_code,
            rip: self.rip,
            cr2: self.cr2,
            rax: self.rax,
            rdi: self.rdi,
            rsi: self.rsi,
        })
    }
}

fn exception_name(vec: u64) -> &'static str {
    match vec {
        0 => "#DE Divide Error",
        1 => "#DB Debug",
        2 => "NMI",
        3 => "#BP Breakpoint",
        6 => "#UD Invalid Opcode",
        7 => "#NM Device Not Available",
        8 => "#DF Double Fault",
        10 => "#TS Invalid TSS",
        11 => "#NP Segment Not Present",
        12 => "#SS Stack-Segment Fault",
        13 => "#GP General Protection Fault",
        14 => "#PF Page Fault",
        16 => "#MF x87 FPU Error",
        19 => "#XM SIMD Floating-Point",
        0x40 => "#TIMEOUT Preemptive Time-Slice Limit",
        _ => "Exception",
    }
}

static mut IDT: [IdtEntry; 256] = [IdtEntry::missing(); 256];

// Core-0-only Ring-0 fault recovery trampoline state (accessed by naked asm via RIP-relative symbols).
#[unsafe(no_mangle)]
static FAULT_RECOVERY_ACTIVE: AtomicBool = AtomicBool::new(false);
static FAULT_RECOVERY_OWNER_FS: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
static mut FAULT_RESUME_RIP: u64 = 0;
#[unsafe(no_mangle)]
static mut FAULT_RESUME_RSP: u64 = 0;
#[unsafe(no_mangle)]
static mut FAULT_RESUME_RBP: u64 = 0;
static mut LAST_FAULT: FaultInfo = FaultInfo {
    vector: 0,
    error_code: 0,
    rip: 0,
    cr2: 0,
    rsp: 0,
    rax: 0,
    rbx: 0,
    rcx: 0,
    rdx: 0,
    rsi: 0,
    rdi: 0,
};

/// Executes a native Ring-0 function pointer under hardware exception trapping.
/// If the callee triggers `#DE`, `#UD`, `#GP`, `#PF`, `#SS`, `#NM`, `#BP`, `#MF`, or `#XM`,
/// the IDT captures full CPU register state and unwinds cleanly back here with `Err(FaultInfo)`
/// instead of halting or rebooting the machine.
pub unsafe fn try_call_u64(
    func: extern "sysv64" fn(u64, u64, u64, u64) -> u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> Result<u64, FaultInfo> {
    assert!(
        crate::core_tls::is_bsp(),
        "Ring-0 fault recovery trampoline is strictly BSP-only"
    );
    FAULT_RECOVERY_OWNER_FS.store(crate::core_tls::current_fs_base(), Ordering::Release);
    let mut out_val = 0u64;
    let faulted = unsafe {
        try_call_trampoline(
            func as usize as u64,
            a0,
            a1,
            a2,
            a3,
            &mut out_val as *mut u64,
        )
    };
    FAULT_RECOVERY_ACTIVE.store(false, Ordering::Release);
    FAULT_RECOVERY_OWNER_FS.store(0, Ordering::Release);
    if faulted == 0 {
        Ok(out_val)
    } else {
        Err(unsafe { *(&raw const LAST_FAULT) })
    }
}

#[unsafe(naked)]
unsafe extern "sysv64" fn try_call_trampoline(
    func: u64,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    out_val: *mut u64,
) -> u64 {
    naked_asm!(
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "push r9",
        "mov rbp, rsp",
        "lea rax, [rip + 2f]",
        "mov [rip + {resume_rip}], rax",
        "mov [rip + {resume_rsp}], rsp",
        "mov [rip + {resume_rbp}], rbp",
        "mov byte ptr [rip + {active}], 1",
        "mov rax, rdi",
        "mov rdi, rsi",
        "mov rsi, rdx",
        "mov rdx, rcx",
        "mov rcx, r8",
        "call rax",
        "mov byte ptr [rip + {active}], 0",
        "pop r9",
        "mov [r9], rax",
        "xor eax, eax",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
        "2:",
        "pop r9",
        "mov eax, 1",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
        resume_rip = sym FAULT_RESUME_RIP,
        resume_rsp = sym FAULT_RESUME_RSP,
        resume_rbp = sym FAULT_RESUME_RBP,
        active = sym FAULT_RECOVERY_ACTIVE,
    );
}

// Core-0 (BSP)-only Ring-3 hardware sandbox trampoline state.
// `KERNEL_RING3_FS_BASE` is strictly BSP-owned because AP cores never enter Ring 3.
#[unsafe(no_mangle)]
static RING3_SANDBOX_ACTIVE: AtomicBool = AtomicBool::new(false);
static RING3_OWNER_FS: AtomicU64 = AtomicU64::new(0);
static RING3_DEADLINE_NS: AtomicU64 = AtomicU64::new(u64::MAX);
#[unsafe(no_mangle)]
static mut RING3_RESUME_RIP: u64 = 0;
#[unsafe(no_mangle)]
static mut RING3_RESUME_RSP: u64 = 0;
#[unsafe(no_mangle)]
static mut RING3_RESUME_RBP: u64 = 0;
#[unsafe(no_mangle)]
static mut KERNEL_RING3_FS_BASE: u64 = 0;
static mut RING3_RET_RAX: u64 = 0;
static mut RING3_FAULTED: bool = false;

/// State owned by one pending call. The pointer is live only while the
/// desktop core has the invocation guard and is executing the trampoline.
static ACTIVE_SLICE: core::sync::atomic::AtomicPtr<UserContext> =
    core::sync::atomic::AtomicPtr::new(core::ptr::null_mut());
static PAUSED: AtomicBool = AtomicBool::new(false);
static SYSCALL_ENABLED: AtomicBool = AtomicBool::new(false);
static SYSCALL_PENDING: AtomicBool = AtomicBool::new(false);
static USE_XSAVE: AtomicBool = AtomicBool::new(false);

const MSR_FS_BASE: u32 = 0xC000_0100;

unsafe extern "C" {
    static __cranos_ring3_enter_user_fs_start: u8;
    static __cranos_ring3_enter_user_fs_end: u8;
    static __cranos_ring3_exit_user_fs_start: u8;
    static __cranos_ring3_exit_user_fs_end: u8;
    static __cranos_safe_rdmsr_fault_ip: u8;
    static __cranos_safe_rdmsr_fixup_ip: u8;
}

/// Lock-free, per-core recoverable `rdmsr` using a fixed-RIP exception fixup.
/// Safe concurrently on any AP or BSP without touching `FAULT_RECOVERY_ACTIVE`
/// or `RING3_SANDBOX_ACTIVE`.
#[unsafe(naked)]
extern "sysv64" fn safe_rdmsr_local_raw(msr: u32, out_val: *mut u64) -> u64 {
    naked_asm!(
        "mov ecx, edi",
        ".globl __cranos_safe_rdmsr_fault_ip",
        ".hidden __cranos_safe_rdmsr_fault_ip",
        "__cranos_safe_rdmsr_fault_ip:",
        "rdmsr",
        "shl rdx, 32",
        "or rax, rdx",
        "mov [rsi], rax",
        "mov eax, 1",
        "ret",
        ".globl __cranos_safe_rdmsr_fixup_ip",
        ".hidden __cranos_safe_rdmsr_fixup_ip",
        "__cranos_safe_rdmsr_fixup_ip:",
        "xor eax, eax",
        "ret",
    );
}

/// Reads an architectural MSR on the calling core, returning `None` if `rdmsr`
/// raises an exception (e.g. `#GP` on an unsupported MSR). Never touches the
/// BSP-owned `FAULT_RECOVERY_ACTIVE` or `RING3_SANDBOX_ACTIVE` slots.
pub fn safe_rdmsr_local(msr: u32) -> Option<u64> {
    let mut value = 0u64;
    let ok = safe_rdmsr_local_raw(msr, &mut value as *mut u64);
    if ok != 0 { Some(value) } else { None }
}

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

/// Call on the desktop core after enabling SIMD. The standard save area
/// covers the x87, SSE and AVX components enabled by this kernel.
pub fn init_simd() {
    let caps = core::arch::x86_64::__cpuid(1);
    if caps.ecx & (1 << 27) != 0 {
        let bits: u32;
        unsafe {
            asm!("xgetbv",in("ecx") 0u32,out("eax") bits,out("edx") _,options(nostack,nomem));
        }
        USE_XSAVE.store(bits & 7 == 7, Ordering::Release);
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FxState([u8; 832]);
const CLEAN: FxState = {
    let mut state = [0u8; 832];
    state[0] = 0x7f;
    state[1] = 0x03;
    state[24] = 0x80;
    state[25] = 0x1f;
    FxState(state)
};
static KERNEL_FX: FxState = CLEAN;

#[repr(C)]
pub struct UserContext {
    regs: ExceptionFrame,
    fx: FxState,
    fs_base: u64,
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
    unsafe {
        *(&raw mut RING3_RET_RAX) = 0;
        *(&raw mut RING3_FAULTED) = false;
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
    } else if unsafe { *(&raw const RING3_FAULTED) } {
        Err(unsafe { *(&raw const LAST_FAULT) })
    } else {
        Ok(SliceStop::Exited(unsafe { *(&raw const RING3_RET_RAX) }))
    }
}

// Preserve the interrupted SIMD state before the first Rust instruction.
// XSAVE requires a zeroed header. Clear the full allocation so FXSAVE on an
// older CPU cannot leave uninitialized bytes in the copied context.
macro_rules! save_fx {
    () => {
        "
    cld
    sub rsp, 832
    and rsp, -64
    mov rdi, rsp
    mov ecx, 104
    xor eax, eax
    rep stosq
    cmp byte ptr [rip + {xsave}], 0
    je 5f
    mov eax, 7
    xor edx, edx
    xsave64 [rsp]
    jmp 6f
5:
    fxsave64 [rsp]
6:
"
    };
}
macro_rules! restore_fx {
    () => {
        "
    cmp byte ptr [rip + {xsave}], 0
    je 7f
    mov eax, 7
    xor edx, edx
    xrstor64 [rsp]
    jmp 8f
7:
    fxrstor64 [rsp]
8:
"
    };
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

#[inline]
fn ring3_user_fs_windows() -> ((u64, u64), (u64, u64)) {
    let enter_start = core::ptr::addr_of!(__cranos_ring3_enter_user_fs_start) as u64;
    let enter_end = core::ptr::addr_of!(__cranos_ring3_enter_user_fs_end) as u64;
    let exit_start = core::ptr::addr_of!(__cranos_ring3_exit_user_fs_start) as u64;
    let exit_end = core::ptr::addr_of!(__cranos_ring3_exit_user_fs_end) as u64;
    ((enter_start, enter_end), (exit_start, exit_end))
}

#[inline]
fn in_ring3_user_fs_window(rip: u64) -> bool {
    let ((es, ee), (xs, xe)) = ring3_user_fs_windows();
    (rip >= es && rip < ee) || (rip >= xs && rip < xe)
}

/// Checks Ring-3 recovery ownership and execution context BEFORE touching `RING3_SANDBOX_ACTIVE`.
/// Non-owner CPUs and ordinary Ring-0 faults never modify the owner's recovery flag.
#[inline]
fn try_claim_ring3_recovery(
    vector: u64,
    cs: u64,
    rip: u64,
    current_fs: u64,
    require_cpl3_only: bool,
) -> bool {
    if vector == 8 || current_fs == 0 {
        return false;
    }
    if RING3_OWNER_FS.load(Ordering::Acquire) != current_fs {
        return false;
    }
    let valid_context = if require_cpl3_only {
        (cs & 3) == 3
    } else {
        (cs & 3) == 3 || in_ring3_user_fs_window(rip)
    };
    if !valid_context {
        return false;
    }
    RING3_SANDBOX_ACTIVE.swap(false, Ordering::AcqRel)
}

/// Checks Ring-0 `try_call_u64` recovery ownership and context BEFORE touching `FAULT_RECOVERY_ACTIVE`.
/// Keeps ordinary Ring-0 faults strictly distinct from Ring-3 / transition-window faults and
/// prevents non-owner CPUs from consuming BSP recovery state.
#[inline]
fn try_claim_ring0_recovery(vector: u64, cs: u64, rip: u64, current_fs: u64) -> bool {
    if vector == 8 || current_fs == 0 || (cs & 3) != 0 || in_ring3_user_fs_window(rip) {
        return false;
    }
    if FAULT_RECOVERY_OWNER_FS.load(Ordering::Acquire) != current_fs {
        return false;
    }
    FAULT_RECOVERY_ACTIVE.swap(false, Ordering::AcqRel)
}

/// Arms both recovery flags under BSP ownership for live cross-core ownership testing.
pub(crate) fn arm_recovery_ownership_probe() {
    assert!(crate::core_tls::is_bsp());
    let bsp_fs = crate::core_tls::current_fs_base();
    RING3_OWNER_FS.store(bsp_fs, Ordering::Release);
    RING3_SANDBOX_ACTIVE.store(true, Ordering::Release);
    FAULT_RECOVERY_OWNER_FS.store(bsp_fs, Ordering::Release);
    FAULT_RECOVERY_ACTIVE.store(true, Ordering::Release);
}

/// Matches ONLY Ring-0 `#GP` (vector 13) at `safe_rdmsr_local_raw`'s `rdmsr` instruction,
/// leaving unrelated exceptions such as NMI (vector 2) on their normal dispatch path.
#[inline]
fn is_safe_rdmsr_fixup(vector: u64, cs: u64, rip: u64) -> bool {
    vector == 13
        && (cs & 3) == 0
        && rip == core::ptr::addr_of!(__cranos_safe_rdmsr_fault_ip) as u64
}

/// Executes on a non-owner AP core while BSP owns both recovery slots; verifies every
/// claim attempt is rejected and both a valid and a `#GP`-rejected `safe_rdmsr_local`
/// complete cleanly without clearing BSP's recovery state or corrupting AP TLS.
pub(crate) fn probe_non_owner_recovery_on_current_core() -> (bool, bool) {
    let ap_fs = crate::core_tls::current_fs_base();
    let ((es, ee), (xs, xe)) = ring3_user_fs_windows();
    let ordinary_rip = exception_dispatch as *const () as usize as u64;
    let claims_rejected = ap_fs != 0
        && !crate::core_tls::is_bsp()
        && !try_claim_ring3_recovery(14, USER_CS as u64, 0x1000, ap_fs, false)
        && !try_claim_ring3_recovery(13, KERNEL_CS as u64, es, ap_fs, false)
        && !try_claim_ring3_recovery(13, KERNEL_CS as u64, ee.saturating_sub(1), ap_fs, false)
        && !try_claim_ring3_recovery(13, KERNEL_CS as u64, xs, ap_fs, false)
        && !try_claim_ring3_recovery(13, KERNEL_CS as u64, xe.saturating_sub(1), ap_fs, false)
        && !try_claim_ring3_recovery(0x80, USER_CS as u64, 0x1000, ap_fs, true)
        && !try_claim_ring0_recovery(6, KERNEL_CS as u64, ordinary_rip, ap_fs);
    // Exercise both valid MSR reads (IA32_EFER + IA32_FS_BASE) and an architecturally
    // write-only MSR read (IA32_X2APIC_EOI = 0x80B, guaranteed `#GP(0)` on x86-64 hardware,
    // KVM, and QEMU TCG) while BSP owns `FAULT_RECOVERY_ACTIVE` + `RING3_SANDBOX_ACTIVE`.
    let efer_ok = safe_rdmsr_local(0xC000_0080).is_some_and(|v| (v & 0x500) == 0x500);
    let fs_msr_ok = safe_rdmsr_local(MSR_FS_BASE) == Some(ap_fs);
    let invalid_rejected = safe_rdmsr_local(0x80B).is_none();
    let fs_preserved = crate::core_tls::current_fs_base() == ap_fs;
    let msr_ok = efer_ok && fs_msr_ok && invalid_rejected && fs_preserved;
    (claims_rejected, msr_ok)
}

/// Completes the live recovery-ownership test on BSP: confirms the non-owner AP left both
/// owner flags intact, checks Ring-0 vs transition-window separation and exact window bounds,
/// and cleans up both slots.
pub(crate) fn finish_recovery_ownership_probe() -> bool {
    assert!(crate::core_tls::is_bsp());
    let bsp_fs = crate::core_tls::current_fs_base();
    let ((es, ee), (xs, xe)) = ring3_user_fs_windows();
    let ordinary_rip = exception_dispatch as *const () as usize as u64;

    let windows_ok = es < ee
        && xs < xe
        && !in_ring3_user_fs_window(es.saturating_sub(1))
        && in_ring3_user_fs_window(es)
        && in_ring3_user_fs_window(ee.saturating_sub(1))
        && !in_ring3_user_fs_window(ee)
        && !in_ring3_user_fs_window(xs.saturating_sub(1))
        && in_ring3_user_fs_window(xs)
        && in_ring3_user_fs_window(xe.saturating_sub(1))
        && !in_ring3_user_fs_window(xe)
        && !in_ring3_user_fs_window(ordinary_rip);

    // 1. Both flags must still be armed after AP non-owner probes.
    let intact_after_ap = RING3_SANDBOX_ACTIVE.load(Ordering::Acquire)
        && FAULT_RECOVERY_ACTIVE.load(Ordering::Acquire);

    // 2. Ordinary Ring-0 fault on BSP must NOT consume RING3_SANDBOX_ACTIVE.
    let r0_no_steal_r3 = !try_claim_ring3_recovery(6, KERNEL_CS as u64, ordinary_rip, bsp_fs, false)
        && RING3_SANDBOX_ACTIVE.load(Ordering::Acquire);

    // 3. Transition-window faults on BSP must NOT consume FAULT_RECOVERY_ACTIVE.
    let win_no_steal_r0 = !try_claim_ring0_recovery(13, KERNEL_CS as u64, es, bsp_fs)
        && !try_claim_ring0_recovery(13, KERNEL_CS as u64, xs, bsp_fs)
        && !try_claim_ring0_recovery(14, USER_CS as u64, 0x1000, bsp_fs)
        && FAULT_RECOVERY_ACTIVE.load(Ordering::Acquire);

    // 4. Valid owner claims consume only their own slot.
    let owner_r3_claim = try_claim_ring3_recovery(13, KERNEL_CS as u64, xs, bsp_fs, false)
        && !RING3_SANDBOX_ACTIVE.load(Ordering::Acquire)
        && FAULT_RECOVERY_ACTIVE.load(Ordering::Acquire);
    let owner_r0_claim = try_claim_ring0_recovery(6, KERNEL_CS as u64, ordinary_rip, bsp_fs)
        && !FAULT_RECOVERY_ACTIVE.load(Ordering::Acquire);

    // 5. Verify local MSR fixup narrows to `#GP` (13) and leaves NMI (2) at the same RIP untouched.
    let msr_fault_ip = core::ptr::addr_of!(__cranos_safe_rdmsr_fault_ip) as u64;
    let msr_fixup_narrow = is_safe_rdmsr_fixup(13, KERNEL_CS as u64, msr_fault_ip)
        && !is_safe_rdmsr_fixup(2, KERNEL_CS as u64, msr_fault_ip)
        && !is_safe_rdmsr_fixup(13, USER_CS as u64, msr_fault_ip)
        && !is_safe_rdmsr_fixup(13, KERNEL_CS as u64, ordinary_rip);

    RING3_SANDBOX_ACTIVE.store(false, Ordering::Release);
    RING3_OWNER_FS.store(0, Ordering::Release);
    FAULT_RECOVERY_ACTIVE.store(false, Ordering::Release);
    FAULT_RECOVERY_OWNER_FS.store(0, Ordering::Release);

    windows_ok
        && intact_after_ap
        && r0_no_steal_r3
        && win_no_steal_r0
        && owner_r3_claim
        && owner_r0_claim
        && msr_fixup_narrow
}

#[unsafe(no_mangle)]
extern "C" fn exception_dispatch(frame: &mut ExceptionFrame, state: &FxState) -> u64 {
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
                    *(&raw mut LAST_FAULT) = FaultInfo {
                        vector: 0x40,
                        error_code: 0,
                        rip: frame.rip,
                        cr2: 0,
                        rsp: frame.rsp,
                        rax: frame.rax,
                        rbx: frame.rbx,
                        rcx: frame.rcx,
                        rdx: frame.rdx,
                        rsi: frame.rsi,
                        rdi: frame.rdi,
                    };
                    *(&raw mut RING3_FAULTED) = true;
                }
                frame.rip = *(&raw const RING3_RESUME_RIP);
                frame.cs = KERNEL_CS as u64;
                frame.ss = KERNEL_DS as u64;
                frame.rsp = *(&raw const RING3_RESUME_RSP);
                frame.rbp = *(&raw const RING3_RESUME_RBP);
                frame.rflags = 0x002;
            }
            return 1;
        }
        return 0;
    }

    // Clean Ring-3 sandbox exit gate (INT 0x80, DPL=3): capture RAX and return to Ring 0.
    if frame.vector == 0x80 {
        if try_claim_ring3_recovery(frame.vector, frame.cs, frame.rip, current_fs, true) {
            unsafe {
                *(&raw mut RING3_RET_RAX) = frame.rax;
                *(&raw mut RING3_FAULTED) = false;
                frame.rip = *(&raw const RING3_RESUME_RIP);
                frame.cs = KERNEL_CS as u64;
                frame.ss = KERNEL_DS as u64;
                frame.rsp = *(&raw const RING3_RESUME_RSP);
                frame.rbp = *(&raw const RING3_RESUME_RBP);
                frame.rflags = 0x002;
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
                    *(&raw mut RING3_FAULTED) = false;
                } else {
                    *(&raw mut LAST_FAULT) = FaultInfo {
                        vector: 0x81,
                        error_code: 0,
                        rip: frame.rip,
                        cr2: 0,
                        rsp: frame.rsp,
                        rax: frame.rax,
                        rbx: frame.rbx,
                        rcx: frame.rcx,
                        rdx: frame.rdx,
                        rsi: frame.rsi,
                        rdi: frame.rdi,
                    };
                    *(&raw mut RING3_FAULTED) = true;
                }
                frame.rip = *(&raw const RING3_RESUME_RIP);
                frame.cs = KERNEL_CS as u64;
                frame.ss = KERNEL_DS as u64;
                frame.rsp = *(&raw const RING3_RESUME_RSP);
                frame.rbp = *(&raw const RING3_RESUME_RBP);
                frame.rflags = 0x002;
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
            *(&raw mut LAST_FAULT) = FaultInfo {
                vector: frame.vector,
                error_code: frame.error_code,
                rip: frame.rip,
                cr2,
                rsp: frame.rsp,
                rax: frame.rax,
                rbx: frame.rbx,
                rcx: frame.rcx,
                rdx: frame.rdx,
                rsi: frame.rsi,
                rdi: frame.rdi,
            };
            *(&raw mut RING3_FAULTED) = true;
            frame.rip = *(&raw const RING3_RESUME_RIP);
            frame.cs = KERNEL_CS as u64;
            frame.ss = KERNEL_DS as u64;
            frame.rsp = *(&raw const RING3_RESUME_RSP);
            frame.rbp = *(&raw const RING3_RESUME_RBP);
            frame.rflags = 0x002;
        }
        return 1;
    }

    // Recoverable Ring-0 sandbox fault (distinct from Ring-3 / transition-window faults):
    // check owner + Ring-0 context before modifying `FAULT_RECOVERY_ACTIVE`.
    if try_claim_ring0_recovery(frame.vector, frame.cs, frame.rip, current_fs) {
        unsafe {
            *(&raw mut LAST_FAULT) = FaultInfo {
                vector: frame.vector,
                error_code: frame.error_code,
                rip: frame.rip,
                cr2,
                rsp: frame.rsp,
                rax: frame.rax,
                rbx: frame.rbx,
                rcx: frame.rcx,
                rdx: frame.rdx,
                rsi: frame.rsi,
                rdi: frame.rdi,
            };
            frame.rip = *(&raw const FAULT_RESUME_RIP);
            frame.rsp = *(&raw const FAULT_RESUME_RSP);
            frame.rbp = *(&raw const FAULT_RESUME_RBP);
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
        extern "C" fn $name() {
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
        extern "C" fn $name() {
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
extern "C" fn isr_spurious() {
    naked_asm!("iretq");
}

/// Safe LAPIC interrupt handler (timer tick vector 0x40 + stray external vectors):
/// preserves all caller-saved registers, acknowledges LAPIC EOI, and returns cleanly.
#[unsafe(naked)]
extern "C" fn isr_lapic_eoi() {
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

/// Dedicated EOI-only host IDT vector used for AP-core SVM preemption timer and wakeup IPIs.
pub const AP_SVM_WAKE_VECTOR: u8 = 0x42;
/// Dedicated host IDT vector for wired NIC (RTL8168 / Intel E1000e) RX MSI wakeups (`#415` p.139).
pub const NET_RX_IRQ_VECTOR: u8 = 0x43;

#[unsafe(no_mangle)]
static NET_RX_IRQ_PENDING: AtomicU32 = AtomicU32::new(0);
#[unsafe(no_mangle)]
static NET_RX_IRQ_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if a wired NIC RX MSI interrupt has fired since the last wake drain.
pub fn has_net_rx_irq_pending() -> bool {
    NET_RX_IRQ_PENDING.load(Ordering::Acquire) != 0
}

/// Atomically drains the wired NIC RX IRQ pending latch, returning `true` if an IRQ fired.
pub fn take_net_rx_irq_pending() -> bool {
    NET_RX_IRQ_PENDING.swap(0, Ordering::AcqRel) != 0
}

/// Returns the cumulative count of hardware wired NIC RX MSI interrupts delivered to Core 0.
pub fn net_rx_irq_total() -> u64 {
    NET_RX_IRQ_TOTAL.load(Ordering::Acquire)
}

#[unsafe(naked)]
extern "C" fn isr_net_rx_irq() {
    naked_asm!(
        "lock or dword ptr [rip + {pending}], 1",
        "lock inc qword ptr [rip + {total}]",
        "jmp {eoi_stub}",
        pending = sym NET_RX_IRQ_PENDING,
        total = sym NET_RX_IRQ_TOTAL,
        eoi_stub = sym isr_lapic_eoi,
    );
}

/// First host IDT vector reserved for passthrough GPU physical MSI/MSI-X delivery.
pub const GPU_MSI_VECTOR_BASE: u8 = 0x50;
/// Number of contiguous host IDT vectors (`0x50..=0x5F`) reserved for GPU passthrough interrupts.
pub const GPU_MSI_VECTOR_COUNT: usize = 16;

#[unsafe(no_mangle)]
static GPU_MSI_PENDING: AtomicU32 = AtomicU32::new(0);

/// Returns `true` if any physical GPU MSI/MSI-X slot is currently latched.
pub fn has_gpu_msi_pending() -> bool {
    GPU_MSI_PENDING.load(Ordering::Acquire) != 0
}

/// Atomically drains the latched bitmask of fired host GPU MSI/MSI-X slots (`0..16`).
pub fn take_gpu_msi_pending() -> u32 {
    GPU_MSI_PENDING.swap(0, Ordering::AcqRel)
}

/// Atomically clears and returns whether a single host GPU MSI/MSI-X `slot` (`0..16`) was latched.
pub fn take_gpu_msi_slot(slot: usize) -> bool {
    if slot >= GPU_MSI_VECTOR_COUNT {
        return false;
    }
    let mask = 1u32 << slot;
    (GPU_MSI_PENDING.fetch_and(!mask, Ordering::AcqRel) & mask) != 0
}

/// Clears any stale latched host GPU MSI/MSI-X interrupts before attach or after teardown.
pub fn clear_gpu_msi_pending() {
    GPU_MSI_PENDING.store(0, Ordering::Release);
}

macro_rules! gpu_msi_isr {
    ($name:ident, $slot:literal) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            naked_asm!(
                "lock or dword ptr [rip + {pending}], {bit}",
                "jmp {eoi_stub}",
                pending = sym GPU_MSI_PENDING,
                bit = const (1u32 << $slot),
                eoi_stub = sym isr_lapic_eoi,
            );
        }
    };
}

gpu_msi_isr!(isr_gpu_msi_0, 0);
gpu_msi_isr!(isr_gpu_msi_1, 1);
gpu_msi_isr!(isr_gpu_msi_2, 2);
gpu_msi_isr!(isr_gpu_msi_3, 3);
gpu_msi_isr!(isr_gpu_msi_4, 4);
gpu_msi_isr!(isr_gpu_msi_5, 5);
gpu_msi_isr!(isr_gpu_msi_6, 6);
gpu_msi_isr!(isr_gpu_msi_7, 7);
gpu_msi_isr!(isr_gpu_msi_8, 8);
gpu_msi_isr!(isr_gpu_msi_9, 9);
gpu_msi_isr!(isr_gpu_msi_10, 10);
gpu_msi_isr!(isr_gpu_msi_11, 11);
gpu_msi_isr!(isr_gpu_msi_12, 12);
gpu_msi_isr!(isr_gpu_msi_13, 13);
gpu_msi_isr!(isr_gpu_msi_14, 14);
gpu_msi_isr!(isr_gpu_msi_15, 15);

const GPU_MSI_HANDLERS: [extern "C" fn(); GPU_MSI_VECTOR_COUNT] = [
    isr_gpu_msi_0,
    isr_gpu_msi_1,
    isr_gpu_msi_2,
    isr_gpu_msi_3,
    isr_gpu_msi_4,
    isr_gpu_msi_5,
    isr_gpu_msi_6,
    isr_gpu_msi_7,
    isr_gpu_msi_8,
    isr_gpu_msi_9,
    isr_gpu_msi_10,
    isr_gpu_msi_11,
    isr_gpu_msi_12,
    isr_gpu_msi_13,
    isr_gpu_msi_14,
    isr_gpu_msi_15,
];

/// First host IDT vector reserved for isolated Ring-3 PCI driver physical MSI delivery.
pub const DRIVER_MSI_VECTOR_BASE: u8 = 0x60;
/// Number of contiguous host IDT vectors (`0x60..=0x6F`) reserved for isolated PCI drivers.
pub const DRIVER_MSI_VECTOR_COUNT: usize = 16;

macro_rules! driver_msi_slot {
    ($isr:ident, $counter:ident) => {
        #[unsafe(no_mangle)]
        static $counter: AtomicU32 = AtomicU32::new(0);

        #[unsafe(naked)]
        extern "C" fn $isr() {
            naked_asm!(
                "lock inc dword ptr [rip + {counter}]",
                "jmp {eoi_stub}",
                counter = sym $counter,
                eoi_stub = sym isr_lapic_eoi,
            );
        }
    };
}

driver_msi_slot!(isr_driver_msi_0, DRIVER_MSI_COUNT_0);
driver_msi_slot!(isr_driver_msi_1, DRIVER_MSI_COUNT_1);
driver_msi_slot!(isr_driver_msi_2, DRIVER_MSI_COUNT_2);
driver_msi_slot!(isr_driver_msi_3, DRIVER_MSI_COUNT_3);
driver_msi_slot!(isr_driver_msi_4, DRIVER_MSI_COUNT_4);
driver_msi_slot!(isr_driver_msi_5, DRIVER_MSI_COUNT_5);
driver_msi_slot!(isr_driver_msi_6, DRIVER_MSI_COUNT_6);
driver_msi_slot!(isr_driver_msi_7, DRIVER_MSI_COUNT_7);
driver_msi_slot!(isr_driver_msi_8, DRIVER_MSI_COUNT_8);
driver_msi_slot!(isr_driver_msi_9, DRIVER_MSI_COUNT_9);
driver_msi_slot!(isr_driver_msi_10, DRIVER_MSI_COUNT_10);
driver_msi_slot!(isr_driver_msi_11, DRIVER_MSI_COUNT_11);
driver_msi_slot!(isr_driver_msi_12, DRIVER_MSI_COUNT_12);
driver_msi_slot!(isr_driver_msi_13, DRIVER_MSI_COUNT_13);
driver_msi_slot!(isr_driver_msi_14, DRIVER_MSI_COUNT_14);
driver_msi_slot!(isr_driver_msi_15, DRIVER_MSI_COUNT_15);

static DRIVER_MSI_COUNTS: [&AtomicU32; DRIVER_MSI_VECTOR_COUNT] = [
    &DRIVER_MSI_COUNT_0,
    &DRIVER_MSI_COUNT_1,
    &DRIVER_MSI_COUNT_2,
    &DRIVER_MSI_COUNT_3,
    &DRIVER_MSI_COUNT_4,
    &DRIVER_MSI_COUNT_5,
    &DRIVER_MSI_COUNT_6,
    &DRIVER_MSI_COUNT_7,
    &DRIVER_MSI_COUNT_8,
    &DRIVER_MSI_COUNT_9,
    &DRIVER_MSI_COUNT_10,
    &DRIVER_MSI_COUNT_11,
    &DRIVER_MSI_COUNT_12,
    &DRIVER_MSI_COUNT_13,
    &DRIVER_MSI_COUNT_14,
    &DRIVER_MSI_COUNT_15,
];

const DRIVER_MSI_HANDLERS: [extern "C" fn(); DRIVER_MSI_VECTOR_COUNT] = [
    isr_driver_msi_0,
    isr_driver_msi_1,
    isr_driver_msi_2,
    isr_driver_msi_3,
    isr_driver_msi_4,
    isr_driver_msi_5,
    isr_driver_msi_6,
    isr_driver_msi_7,
    isr_driver_msi_8,
    isr_driver_msi_9,
    isr_driver_msi_10,
    isr_driver_msi_11,
    isr_driver_msi_12,
    isr_driver_msi_13,
    isr_driver_msi_14,
    isr_driver_msi_15,
];

/// Atomically drains and returns the number of hardware MSI interrupts delivered to driver `slot`.
pub fn take_driver_msi_count(slot: usize) -> u32 {
    DRIVER_MSI_COUNTS
        .get(slot)
        .map_or(0, |c| c.swap(0, Ordering::AcqRel))
}

/// Non-destructively peeks whether any hardware MSI interrupt is latched on driver `slot`.
pub fn peek_driver_msi_count(slot: usize) -> u32 {
    DRIVER_MSI_COUNTS
        .get(slot)
        .map_or(0, |c| c.load(Ordering::Acquire))
}

/// Clears any latched count for isolated driver MSI `slot` before enabling or after silencing MSI.
pub fn clear_driver_msi_slot(slot: usize) {
    if let Some(c) = DRIVER_MSI_COUNTS.get(slot) {
        c.store(0, Ordering::Release);
    }
}

pub fn init() {
    unsafe {
        // Mask all legacy 8259A PIC IRQs before ever enabling interrupts for HLT idle.
        crate::serial::outb(0x21, 0xFF);
        crate::serial::outb(0xA1, 0xFF);

        IDT[0] = IdtEntry::interrupt_gate(isr_de as *const () as u64, 0);
        IDT[1] = IdtEntry::interrupt_gate(isr_db as *const () as u64, 0);
        IDT[2] = IdtEntry::interrupt_gate(isr_nmi as *const () as u64, 0);
        IDT[3] = IdtEntry::interrupt_gate(isr_bp as *const () as u64, 0);
        IDT[6] = IdtEntry::interrupt_gate(isr_ud as *const () as u64, 0);
        IDT[7] = IdtEntry::interrupt_gate(isr_nm as *const () as u64, 0);
        IDT[8] = IdtEntry::interrupt_gate(isr_df as *const () as u64, 1); // IST1
        IDT[10] = IdtEntry::interrupt_gate(isr_ts as *const () as u64, 0);
        IDT[11] = IdtEntry::interrupt_gate(isr_np as *const () as u64, 0);
        IDT[12] = IdtEntry::interrupt_gate(isr_ss as *const () as u64, 0);
        IDT[13] = IdtEntry::interrupt_gate(isr_gp as *const () as u64, 0);
        IDT[14] = IdtEntry::interrupt_gate(isr_pf as *const () as u64, 0);
        IDT[16] = IdtEntry::interrupt_gate(isr_mf as *const () as u64, 0);
        IDT[19] = IdtEntry::interrupt_gate(isr_xm as *const () as u64, 0);

        let eoi_addr = isr_lapic_eoi as *const () as u64;
        for vec in 32..=254usize {
            IDT[vec] = IdtEntry::interrupt_gate(eoi_addr, 0);
        }
        // Preemptive 250 Hz LAPIC timer tick (DPL=0; used for idle HLT wakeup + Ring-3 timeouts)
        IDT[0x40] = IdtEntry::interrupt_gate(isr_lapic_timer as *const () as u64, 0);
        // Wired NIC RX MSI wakeup gate (0x43; wakes BSP immediately out of idle HLT / CC6)
        IDT[NET_RX_IRQ_VECTOR as usize] =
            IdtEntry::interrupt_gate(isr_net_rx_irq as *const () as u64, 0);
        // Passthrough GPU physical MSI/MSI-X delivery slots (0x50..=0x5F)
        for (slot, handler) in GPU_MSI_HANDLERS.iter().enumerate() {
            let vec = GPU_MSI_VECTOR_BASE as usize + slot;
            IDT[vec] = IdtEntry::interrupt_gate(*handler as *const () as u64, 0);
        }
        // Isolated Ring-3 PCI driver physical MSI delivery slots (0x60..=0x6F)
        for (slot, handler) in DRIVER_MSI_HANDLERS.iter().enumerate() {
            let vec = DRIVER_MSI_VECTOR_BASE as usize + slot;
            IDT[vec] = IdtEntry::interrupt_gate(*handler as *const () as u64, 0);
        }
        // Clean Ring-3 sandbox exit gate (DPL=3)
        IDT[0x80] = IdtEntry::user_interrupt_gate(isr_ring3_exit as *const () as u64, 0);
        // Headless Ring-3 worker syscall gate (DPL=3)
        IDT[0x81] = IdtEntry::user_interrupt_gate(isr_ring3_syscall as *const () as u64, 0);
        IDT[0xFF] = IdtEntry::interrupt_gate(isr_spurious as *const () as u64, 0);
        load();
    }
}

pub fn load() {
    unsafe {
        let idtr = IdtPointer {
            limit: (core::mem::size_of_val(&*(&raw const IDT)) - 1) as u16,
            base: &raw const IDT as u64,
        };
        asm!("lidt [{}]", in(reg) &idtr, options(readonly, nostack, preserves_flags));
    }
}
