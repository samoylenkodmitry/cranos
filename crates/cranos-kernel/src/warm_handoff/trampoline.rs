use alloc::string::String;
use core::arch::global_asm;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::KERNEL_STACK_TOP;
use cranos_runtime::kernel_boot_s3_search_hotpath::write_warm_trampoline_size_error_into;
use cranos_runtime::warm_handoff::{CopyDirection, MAX_LOAD_SEGMENTS, PAGE_SIZE, WarmHandoffPlan};

use crate::mem;

pub(super) const TRAMPOLINE_ARGS_OFFSET: usize = 0x800;
const TRAMPOLINE_CODE_MAX: usize = TRAMPOLINE_ARGS_OFFSET;

global_asm!(
    r#"
.section .text.warm_trampoline,"ax",@progbits
.balign 16
.globl __cranos_warm_handoff_trampoline_start
.globl __cranos_warm_handoff_trampoline_end
__cranos_warm_handoff_trampoline_start:
    cli
    cld
    mov r12, rdi

    # 1. Execute overlap-safe CopyOps (Forward qword+byte or Backward byte-by-byte)
    mov r13, qword ptr [r12 + 72]
    lea r14, [r12 + 88]
1:
    test r13, r13
    jz 4f
    mov rsi, qword ptr [r14 + 0]
    mov rdi, qword ptr [r14 + 8]
    mov rcx, qword ptr [r14 + 16]
    mov rax, qword ptr [r14 + 24]
    test rcx, rcx
    jz 3f
    test rax, rax
    jnz 2f
    cld
    mov rdx, rcx
    shr rcx, 3
    rep movsq
    mov rcx, rdx
    and rcx, 7
    rep movsb
    jmp 3f
2:
    lea rsi, [rsi + rcx - 1]
    lea rdi, [rdi + rcx - 1]
    std
    rep movsb
    cld
3:
    add r14, 32
    dec r13
    jmp 1b

4:
    # 2. Execute ZeroOps (BSS zero-fill) strictly after all CopyOps finish
    mov r13, qword ptr [r12 + 80]
    lea r14, [r12 + 1112]
    xor eax, eax
    cld
5:
    test r13, r13
    jz 6f
    mov rdi, qword ptr [r14 + 0]
    mov rcx, qword ptr [r14 + 8]
    test rcx, rcx
    jz 7f
    mov rdx, rcx
    shr rcx, 3
    rep stosq
    mov rcx, rdx
    and rcx, 7
    rep stosb
7:
    add r14, 16
    dec r13
    jmp 5b

6:
    # 3. Switch CR3 to the new kernel's page tables (trampoline page is identity-mapped in both)
    mov rax, qword ptr [r12 + 0]
    mov cr3, rax

    # 4. Pivot to the new 1 MiB higher-half kernel stack (16n+8 aligned for SysV entry)
    mov rsp, qword ptr [r12 + 8]
    xor rbp, rbp

    # 5. Load exact cranos-boot SysV entry registers and jump directly to _start
    mov rdi, qword ptr [r12 + 24]
    mov rsi, qword ptr [r12 + 32]
    mov rdx, qword ptr [r12 + 40]
    mov rcx, qword ptr [r12 + 48]
    mov r8,  qword ptr [r12 + 56]
    mov r9,  qword ptr [r12 + 64]
    mov rax, qword ptr [r12 + 16]
    jmp rax
__cranos_warm_handoff_trampoline_end:
"#
);

unsafe extern "C" {
    static __cranos_warm_handoff_trampoline_start: u8;
    static __cranos_warm_handoff_trampoline_end: u8;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TrampolineCopyOp {
    pub(super) src: u64,
    pub(super) dst: u64,
    pub(super) len: u64,
    pub(super) backward: u64,
}

impl TrampolineCopyOp {
    pub(super) const ZERO: Self = Self {
        src: 0,
        dst: 0,
        len: 0,
        backward: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TrampolineZeroOp {
    pub(super) dst: u64,
    pub(super) len: u64,
}

impl TrampolineZeroOp {
    pub(super) const ZERO: Self = Self { dst: 0, len: 0 };
}

#[repr(C)]
pub(super) struct TrampolineArgs {
    pub(super) new_cr3: u64,
    pub(super) new_stack_top: u64,
    pub(super) entry_virt: u64,
    pub(super) boot_info_phys: u64,
    pub(super) timing_tag: u64,
    pub(super) loader_tsc: u64,
    pub(super) exit_tsc: u64,
    pub(super) pci_tag: u64,
    pub(super) pci_roots: u64,
    pub(super) copy_count: u64,
    pub(super) zero_count: u64,
    pub(super) copy_ops: [TrampolineCopyOp; MAX_LOAD_SEGMENTS],
    pub(super) zero_ops: [TrampolineZeroOp; MAX_LOAD_SEGMENTS],
}

const _: () = {
    assert!(core::mem::offset_of!(TrampolineArgs, new_cr3) == 0);
    assert!(core::mem::offset_of!(TrampolineArgs, new_stack_top) == 8);
    assert!(core::mem::offset_of!(TrampolineArgs, entry_virt) == 16);
    assert!(core::mem::offset_of!(TrampolineArgs, boot_info_phys) == 24);
    assert!(core::mem::offset_of!(TrampolineArgs, timing_tag) == 32);
    assert!(core::mem::offset_of!(TrampolineArgs, loader_tsc) == 40);
    assert!(core::mem::offset_of!(TrampolineArgs, exit_tsc) == 48);
    assert!(core::mem::offset_of!(TrampolineArgs, pci_tag) == 56);
    assert!(core::mem::offset_of!(TrampolineArgs, pci_roots) == 64);
    assert!(core::mem::offset_of!(TrampolineArgs, copy_count) == 72);
    assert!(core::mem::offset_of!(TrampolineArgs, zero_count) == 80);
    assert!(core::mem::offset_of!(TrampolineArgs, copy_ops) == 88);
    assert!(core::mem::offset_of!(TrampolineArgs, zero_ops) == 1112);
    assert!(core::mem::size_of::<TrampolineCopyOp>() == 32);
    assert!(core::mem::size_of::<TrampolineZeroOp>() == 16);
    assert!(core::mem::size_of::<TrampolineArgs>() <= 4096 - TRAMPOLINE_ARGS_OFFSET);
};

static REUSABLE_TRAMPOLINE: AtomicU64 = AtomicU64::new(0);

pub(super) fn alloc_or_reuse_trampoline_page() -> Result<u64, String> {
    let existing = REUSABLE_TRAMPOLINE.load(Ordering::Acquire);
    if existing != 0 {
        unsafe { core::ptr::write_bytes(existing as *mut u8, 0, PAGE_SIZE as usize) };
        return Ok(existing);
    }
    let page = mem::alloc_dma_zeroed(PAGE_SIZE as usize, PAGE_SIZE as usize)
        .ok_or_else(|| String::from("failed to allocate identity-mapped trampoline page"))?;
    if page + PAGE_SIZE > 0x1_0000_0000 {
        return Err(String::from(
            "warm-handoff trampoline page fell above 4 GiB",
        ));
    }
    REUSABLE_TRAMPOLINE.store(page, Ordering::Release);
    Ok(page)
}

pub(super) fn install_trampoline(
    trampoline_phys: u64,
    new_cr3: u64,
    boot_info_phys: u64,
    pci_tag: u64,
    pci_roots: u64,
    plan: &WarmHandoffPlan,
) -> Result<u64, (&'static str, String)> {
    let code_start = (&raw const __cranos_warm_handoff_trampoline_start) as usize;
    let code_end = (&raw const __cranos_warm_handoff_trampoline_end) as usize;
    let code_len = code_end.saturating_sub(code_start);
    if code_len == 0 || code_len > TRAMPOLINE_CODE_MAX {
        let mut msg = String::with_capacity(56);
        write_warm_trampoline_size_error_into(&mut msg, code_len);
        return Err(("500 Internal Server Error", msg));
    }

    let mut copy_ops = [TrampolineCopyOp::ZERO; MAX_LOAD_SEGMENTS];
    for (i, op) in plan.copy_ops.iter().enumerate() {
        copy_ops[i] = TrampolineCopyOp {
            src: op.src_phys,
            dst: op.dst_phys,
            len: op.len,
            backward: u64::from(op.direction == CopyDirection::Backward),
        };
    }
    let mut zero_ops = [TrampolineZeroOp::ZERO; MAX_LOAD_SEGMENTS];
    for (i, op) in plan.zero_ops.iter().enumerate() {
        zero_ops[i] = TrampolineZeroOp {
            dst: op.dst_phys,
            len: op.len,
        };
    }

    let args_phys = trampoline_phys + TRAMPOLINE_ARGS_OFFSET as u64;
    unsafe {
        core::ptr::copy_nonoverlapping(
            code_start as *const u8,
            trampoline_phys as *mut u8,
            code_len,
        );
        (args_phys as *mut TrampolineArgs).write(TrampolineArgs {
            new_cr3,
            new_stack_top: KERNEL_STACK_TOP - 8,
            entry_virt: plan.entry_virt,
            boot_info_phys,
            timing_tag: cranos_boot_info::timing::TIMING_V2,
            loader_tsc: 0,
            exit_tsc: 0,
            pci_tag,
            pci_roots,
            copy_count: plan.copy_ops.len() as u64,
            zero_count: plan.zero_ops.len() as u64,
            copy_ops,
            zero_ops,
        });
    }
    Ok(args_phys)
}
