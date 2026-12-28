use core::arch::naked_asm;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::gdt::{KERNEL_CS, USER_CS};
use cranos_x86::idt::FaultInfo;

use super::dispatch::exception_dispatch;
use super::ring3::{RING3_OWNER_FS, RING3_SANDBOX_ACTIVE};

pub(super) const MSR_FS_BASE: u32 = 0xC000_0100;

// Core-0-only Ring-0 fault recovery trampoline state (accessed by naked asm via RIP-relative symbols).
#[unsafe(no_mangle)]
static FAULT_RECOVERY_ACTIVE: AtomicBool = AtomicBool::new(false);
static FAULT_RECOVERY_OWNER_FS: AtomicU64 = AtomicU64::new(0);
#[unsafe(no_mangle)]
pub(super) static mut FAULT_RESUME_RIP: u64 = 0;
#[unsafe(no_mangle)]
pub(super) static mut FAULT_RESUME_RSP: u64 = 0;
#[unsafe(no_mangle)]
pub(super) static mut FAULT_RESUME_RBP: u64 = 0;
pub(super) static mut LAST_FAULT: FaultInfo = FaultInfo {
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

unsafe extern "C" {
    pub(super) static __cranos_ring3_enter_user_fs_start: u8;
    pub(super) static __cranos_ring3_enter_user_fs_end: u8;
    pub(super) static __cranos_ring3_exit_user_fs_start: u8;
    pub(super) static __cranos_ring3_exit_user_fs_end: u8;
    pub(super) static __cranos_safe_rdmsr_fault_ip: u8;
    pub(super) static __cranos_safe_rdmsr_fixup_ip: u8;
}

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
        Err(unsafe { LAST_FAULT })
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

#[inline]
pub(super) fn try_claim_ring3_recovery(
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

#[inline]
pub(super) fn try_claim_ring0_recovery(vector: u64, cs: u64, rip: u64, current_fs: u64) -> bool {
    if vector == 8 || current_fs == 0 || (cs & 3) != 0 || in_ring3_user_fs_window(rip) {
        return false;
    }
    if FAULT_RECOVERY_OWNER_FS.load(Ordering::Acquire) != current_fs {
        return false;
    }
    FAULT_RECOVERY_ACTIVE.swap(false, Ordering::AcqRel)
}

#[inline]
pub(super) fn is_safe_rdmsr_fixup(vector: u64, cs: u64, rip: u64) -> bool {
    vector == 13 && (cs & 3) == 0 && rip == core::ptr::addr_of!(__cranos_safe_rdmsr_fault_ip) as u64
}

pub(crate) fn arm_recovery_ownership_probe() {
    assert!(crate::core_tls::is_bsp());
    let bsp_fs = crate::core_tls::current_fs_base();
    RING3_OWNER_FS.store(bsp_fs, Ordering::Release);
    RING3_SANDBOX_ACTIVE.store(true, Ordering::Release);
    FAULT_RECOVERY_OWNER_FS.store(bsp_fs, Ordering::Release);
    FAULT_RECOVERY_ACTIVE.store(true, Ordering::Release);
}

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
    let r0_no_steal_r3 =
        !try_claim_ring3_recovery(6, KERNEL_CS as u64, ordinary_rip, bsp_fs, false)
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
