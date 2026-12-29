use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_bridge_winagent_net_hotpath::scan_nonzero_qwords_first_n;

use super::format::{build_patch_hint, decode_pf_error, format_bytes_hex};
use super::layout::{
    CODE_PHYS, DATA_PHYS, Invocation, MAX_TIMEOUT_MS, SANDBOX_CODE_ENTRY_VA, SANDBOX_CODE_SIZE,
    SANDBOX_DATA_SIZE, SANDBOX_DATA_VA, SANDBOX_EXIT_STUB_VA, SANDBOX_FAULTS, SANDBOX_RUNS,
    SANDBOX_STACK_SIZE, SANDBOX_STACK_TOP_VA, STACK_PHYS, SandboxError, SandboxFault, SandboxRun,
};
use crate::cpu;
use crate::idt;
use crate::ring0;

struct PreparedRing3 {
    entry_va: u64,
    code_phys: u64,
    data_phys: u64,
    stack_phys: u64,
    code_bytes: usize,
    args: [u64; 4],
    timeout_ms: u64,
}

fn run_prepared_ring3(req: PreparedRing3) -> Result<SandboxRun, SandboxError> {
    let PreparedRing3 {
        entry_va,
        code_phys,
        data_phys,
        stack_phys,
        code_bytes,
        args: [a0, a1, a2, a3],
        timeout_ms,
    } = req;
    let clamped_timeout = timeout_ms.clamp(10, MAX_TIMEOUT_MS);
    unsafe {
        // Place `SANDBOX_EXIT_STUB_VA` as the System V return address at top of user stack.
        let ret_slot = (stack_phys + SANDBOX_STACK_SIZE as u64 - 8) as *mut u64;
        ret_slot.write_volatile(SANDBOX_EXIT_STUB_VA);
    }
    SANDBOX_RUNS.fetch_add(1, Ordering::Relaxed);
    let user_rsp = SANDBOX_STACK_TOP_VA - 8;
    let t0 = cpu::now_nanos();
    let res = unsafe {
        idt::try_call_ring3(
            entry_va,
            user_rsp,
            a0,
            a1,
            a2,
            a3,
            SANDBOX_DATA_VA,
            SANDBOX_DATA_SIZE as u64,
            clamped_timeout,
        )
    };
    let elapsed_ns = cpu::now_nanos().saturating_sub(t0);

    match res {
        Ok(rax) => {
            let mut scratch_nonzero = Vec::new();
            let qwords = unsafe {
                core::slice::from_raw_parts(data_phys as *const u64, SANDBOX_DATA_SIZE / 8)
            };
            scan_nonzero_qwords_first_n(qwords, 8, &mut scratch_nonzero);
            Ok(SandboxRun {
                rax,
                elapsed_ns,
                code_bytes,
                code_va: entry_va,
                scratch_va: SANDBOX_DATA_VA,
                scratch_nonzero_qwords: scratch_nonzero,
            })
        }
        Err(fault) => {
            SANDBOX_FAULTS.fetch_add(1, Ordering::Relaxed);
            let code_end = SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64;
            let code_offset = if fault.rip >= entry_va && fault.rip < code_end {
                Some((fault.rip - entry_va) as usize)
            } else {
                None
            };
            let faulting_bytes_hex = if fault.rip >= SANDBOX_EXIT_STUB_VA && fault.rip < code_end {
                let off = (fault.rip - SANDBOX_EXIT_STUB_VA) as usize;
                let end = (off + 8).min(SANDBOX_CODE_SIZE);
                let slice = unsafe {
                    core::slice::from_raw_parts((code_phys as *const u8).add(off), end - off)
                };
                format_bytes_hex(slice)
            } else {
                String::new()
            };
            let pf_reason = if fault.vector == 14 {
                decode_pf_error(fault.error_code, fault.cr2)
            } else {
                String::new()
            };
            let patch_hint = build_patch_hint(&fault, &pf_reason);
            Err(SandboxError::Fault(Box::new(SandboxFault {
                fault,
                elapsed_ns,
                code_bytes,
                code_offset,
                faulting_bytes_hex,
                pf_reason,
                patch_hint,
            })))
        }
    }
}

/// Loads a validated static ELF64 plan (`elf_loader::parse_and_validate`) into hardware
/// `W^X` (`PML4[1]`) Ring-3 memory and executes from `plan.entry_va`.
pub fn exec_loaded_elf_ring3(
    elf: &[u8],
    plan: &crate::elf_loader::LoadedElfPlan,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    exec_with_exchange(elf, plan, [a0, a1, a2, a3], &mut [], timeout_ms)
}

pub(crate) fn exec_with_exchange(
    elf: &[u8],
    plan: &crate::elf_loader::LoadedElfPlan,
    mut args: [u64; 4],
    exchange: &mut [u8],
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    let _owner = Invocation::acquire()?;
    let code_phys = CODE_PHYS.load(Ordering::Acquire);
    let data_phys = DATA_PHYS.load(Ordering::Acquire);
    let stack_phys = STACK_PHYS.load(Ordering::Acquire);
    let offset = SANDBOX_DATA_SIZE
        .checked_sub(exchange.len())
        .ok_or(SandboxError::NotReady("exchange too large"))?;
    if !exchange.is_empty() {
        if plan
            .data_segs
            .iter()
            .any(|&(_, _, dest, size)| dest.saturating_add(size) > offset)
        {
            return Err(SandboxError::NotReady("exchange overlaps executable data"));
        }
        args[1] = SANDBOX_DATA_VA + offset as u64;
    }
    let scratch = (data_phys as *mut u8).wrapping_add(offset);
    unsafe {
        let code_dst = code_phys as *mut u8;
        let data_dst = data_phys as *mut u8;
        core::ptr::write_bytes(code_dst, 0xCC, SANDBOX_CODE_SIZE);
        let stub: [u8; 4] = [0xCD, 0x80, 0x0F, 0x0B];
        core::ptr::copy_nonoverlapping(stub.as_ptr(), code_dst, stub.len());
        core::ptr::write_bytes(data_dst, 0, SANDBOX_DATA_SIZE);
        core::ptr::write_bytes(stack_phys as *mut u8, 0, SANDBOX_STACK_SIZE);
        for &(file_off, file_sz, dst_off, mem_sz) in &plan.code_segs {
            if mem_sz > file_sz {
                core::ptr::write_bytes(code_dst.add(dst_off + file_sz), 0, mem_sz - file_sz);
            }
            if file_sz > 0 {
                core::ptr::copy_nonoverlapping(
                    elf.as_ptr().add(file_off),
                    code_dst.add(dst_off),
                    file_sz,
                );
            }
        }
        for &(file_off, file_sz, dst_off, _mem_sz) in &plan.data_segs {
            if file_sz > 0 {
                core::ptr::copy_nonoverlapping(
                    elf.as_ptr().add(file_off),
                    data_dst.add(dst_off),
                    file_sz,
                );
            }
        }
        if !exchange.is_empty() {
            core::ptr::copy_nonoverlapping(exchange.as_ptr(), scratch, exchange.len());
        }
    }
    let result = run_prepared_ring3(PreparedRing3 {
        entry_va: plan.entry_va,
        code_phys,
        data_phys,
        stack_phys,
        code_bytes: plan.total_code_bytes,
        args,
        timeout_ms,
    });
    if !exchange.is_empty() && result.is_ok() {
        // Only publish a successful reply. The owner clears all pages on exit.
        unsafe {
            core::ptr::copy_nonoverlapping(scratch, exchange.as_mut_ptr(), exchange.len());
        }
    }
    result
}

/// Assembles and executes x86_64 code in hardware-isolated Ring 3 (`CPL=3`) with `W^X` code,
/// `NX` stack/scratch, 4 unmapped guard pages, and preemptive LAPIC timeout.
/// Always usable even while the `F8` Ring-0 write lock stays LOCKED.
pub fn exec_x86_ring3(
    source: &str,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    timeout_ms: u64,
) -> Result<SandboxRun, SandboxError> {
    let _owner = Invocation::acquire()?;
    let code_phys = CODE_PHYS.load(Ordering::Acquire);
    let data_phys = DATA_PHYS.load(Ordering::Acquire);
    let stack_phys = STACK_PHYS.load(Ordering::Acquire);
    let bytes = ring0::assemble_x86_64(source).map_err(SandboxError::Assemble)?;
    if bytes.len() > SANDBOX_CODE_SIZE - 32 {
        return Err(SandboxError::Assemble(String::from(
            "assembled code exceeds 64 KiB Ring-3 code region",
        )));
    }
    unsafe {
        let code_dst = code_phys as *mut u8;
        core::ptr::write_bytes(code_dst, 0xCC, SANDBOX_CODE_SIZE);
        let stub: [u8; 4] = [0xCD, 0x80, 0x0F, 0x0B];
        core::ptr::copy_nonoverlapping(stub.as_ptr(), code_dst, stub.len());
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), code_dst.add(0x10), bytes.len());
        core::ptr::write_bytes(data_phys as *mut u8, 0, SANDBOX_DATA_SIZE);
        core::ptr::write_bytes(stack_phys as *mut u8, 0, SANDBOX_STACK_SIZE);
    }
    run_prepared_ring3(PreparedRing3 {
        entry_va: SANDBOX_CODE_ENTRY_VA,
        code_phys,
        data_phys,
        stack_phys,
        code_bytes: bytes.len(),
        args: [a0, a1, a2, a3],
        timeout_ms,
    })
}
