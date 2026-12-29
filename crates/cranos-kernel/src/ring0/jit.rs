use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_audio_acpi_native_hotpath::write_ring0_fault_err_into;
use cranos_runtime::kernel_services_hotpath::{X86AsmScratch, assemble_x86_64_into};

use super::state::{JIT_ARENA_SIZE, is_write_unlocked, jit_arena_phys};
use crate::cpu;
use crate::idt;
use crate::kprintln;

pub(super) fn self_test_fault_trampoline() {
    let arena = jit_arena_phys();
    if arena == 0 {
        return;
    }
    // 1. Test native execution: `lea rax, [rdi + rsi]; ret` -> 19 + 23 = 42
    let add_code: [u8; 5] = [0x48, 0x8D, 0x04, 0x37, 0xC3];
    unsafe {
        core::ptr::copy_nonoverlapping(add_code.as_ptr(), arena as *mut u8, add_code.len());
    }
    let f_ok: extern "sysv64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute(arena as usize) };
    let res_ok = unsafe { idt::try_call_u64(f_ok, 19, 23, 0, 0) };

    // 2. Test hardware exception recovery: `ud2; ret` -> must trap #UD (vec 6) without reboot!
    let ud2_code: [u8; 3] = [0x0F, 0x0B, 0xC3];
    unsafe {
        core::ptr::copy_nonoverlapping(ud2_code.as_ptr(), (arena + 64) as *mut u8, ud2_code.len());
    }
    let f_fault: extern "sysv64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute((arena + 64) as usize) };
    let res_fault = unsafe { idt::try_call_u64(f_fault, 0, 0, 0, 0) };

    // 3. Verify assembler handles JSON byte arrays `[0x0f, 0x31]` and `;`-separated asm `"rdtsc; shl rdx, 32; or rax, rdx"`.
    let mut asm_buf = Vec::with_capacity(16);
    let mut asm_scratch = X86AsmScratch::new();
    let arr_ok = assemble_x86_64_into("[0x0f, 0x31]", &mut asm_buf, &mut asm_scratch).is_ok()
        && asm_buf.as_slice() == [0x0F, 0x31, 0xC3];
    let asm_ok = assemble_x86_64_into(
        "rdtsc; shl rdx, 32; or rax, rdx",
        &mut asm_buf,
        &mut asm_scratch,
    )
    .is_ok()
        && asm_buf.last().copied() == Some(0xC3)
        && asm_buf.starts_with(&[0x0F, 0x31]);

    match (res_ok, res_fault, arr_ok, asm_ok) {
        (Ok(42), Err(f), true, true) if f.vector == 6 => {
            kprintln!(
                "[ring0] Fault-trapping JIT trampoline verified (exec=42, caught #UD @ {:#x}, arr+asm ok)",
                f.rip
            );
        }
        other => {
            kprintln!(
                "[ring0] WARNING: fault trampoline self-test unexpected: {:?}",
                other
            );
        }
    }
}

pub fn assemble_x86_64(source: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(64);
    let mut scratch = X86AsmScratch::new();
    assemble_x86_64_into(source, &mut out, &mut scratch)?;
    Ok(out)
}

/// Assembles and executes native Ring-0 x86_64 code in `JIT_CODE_ARENA` under IDT fault trapping.
/// Returns `(rax_result, elapsed_ns, machine_code_bytes)`.
pub fn exec_x86(
    code: &str,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) -> Result<(u64, u64, usize), String> {
    if !is_write_unlocked() {
        return Err(String::from(
            "Ring-0 native execution is LOCKED (use exec_sandbox for hardware-isolated Ring-3 W^X execution without unlocking, or press F8 in CranOS UI to authorize Ring-0)",
        ));
    }
    let arena = jit_arena_phys();
    if arena == 0 {
        return Err(String::from("JIT_CODE_ARENA not allocated"));
    }
    let bytes = assemble_x86_64(code)?;
    if bytes.len() > JIT_ARENA_SIZE - 16 {
        return Err(String::from(
            "assembled code exceeds 256 KiB JIT_CODE_ARENA",
        ));
    }
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), arena as *mut u8, bytes.len());
    }
    let func: extern "sysv64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { core::mem::transmute(arena as usize) };
    let t0 = cpu::now_nanos();
    let res = unsafe { idt::try_call_u64(func, a0, a1, a2, a3) };
    let elapsed_ns = cpu::now_nanos().saturating_sub(t0);
    match res {
        Ok(rax) => Ok((rax, elapsed_ns, bytes.len())),
        Err(fault) => {
            let short = fault.format_short();
            let mut msg = String::with_capacity(26 + short.len());
            write_ring0_fault_err_into(&mut msg, &short);
            Err(msg)
        }
    }
}
