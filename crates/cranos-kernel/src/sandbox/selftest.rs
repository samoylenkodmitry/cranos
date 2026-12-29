use alloc::vec::Vec;

use super::exec::{exec_with_exchange, exec_x86_ring3};
use super::layout::{Invocation, SANDBOX_CODE_ENTRY_VA, SANDBOX_DATA_VA, SandboxError};
use crate::kprintln;
use crate::ring0;
use crate::smp;

pub(super) fn verify_isolation(nx_ok: bool, ok_exchange: bool) {
    // 5-point hardware verification on live silicon (QEMU/KVM + real bare-metal CPU):
    // 1. Valid Ring-3 computation + scratch write via r8 + clean ret -> INT 0x80
    let ok_exec = matches!(
        exec_x86_ring3(
            "mov rax, rdi; add rax, rsi; imul rax, rdx; mov [r8], rax; ret",
            5,
            2,
            6,
            0,
            50
        ),
        Ok(ref r) if r.rax == 42 && r.scratch_nonzero_qwords.first() == Some(&(0, 42))
    );
    // 2. W^X check: writing to Read+Exec code VA 0x80_0000_1010 must trigger hardware #PF (Protection+Write+User)
    let ok_wx = matches!(
        exec_x86_ring3("mov rax, 0x8000001010; mov [rax], rdi; ret", 0x90, 0, 0, 0, 50),
        Err(SandboxError::Fault(ref f))
            if f.fault.vector == 14 && (f.fault.error_code & 0x7) == 0x7 && f.fault.cr2 == SANDBOX_CODE_ENTRY_VA
    );
    // 3. NX check: jumping to writable scratch page r8 (0x80_0001_2000) must trigger hardware #PF (IFetch+User)
    let ok_nx = if nx_ok {
        matches!(
            exec_x86_ring3("mov rax, 0xc3; mov [r8], rax; push r8; ret", 0, 0, 0, 0, 50),
            Err(SandboxError::Fault(ref f))
                if f.fault.vector == 14 && (f.fault.error_code & 0x15) == 0x15 && f.fault.cr2 == SANDBOX_DATA_VA
        )
    } else {
        true
    };
    // 4. Kernel isolation & Ring-3 privilege: reading supervisor physical 0x1000 (#PF) + `cli` (#GP)
    let ok_kern = matches!(
        exec_x86_ring3("mov rax, 0x1000; mov rbx, [rax]; ret", 0, 0, 0, 0, 50),
        Err(SandboxError::Fault(ref f)) if f.fault.vector == 14 && f.fault.cr2 == 0x1000
    );
    let ok_priv = matches!(
        exec_x86_ring3("cli; ret", 0, 0, 0, 0, 50),
        Err(SandboxError::Fault(ref f)) if f.fault.vector == 13
    );
    // 5. Preemptive LAPIC timer timeout on runaway infinite loop
    let ok_preempt = if smp::lapic_timer_ready() {
        matches!(
            exec_x86_ring3("spin: pause; jmp spin", 0, 0, 0, 0, 20),
            Err(SandboxError::Fault(ref f)) if f.fault.vector == 0x40
        )
    } else {
        true
    };

    let all_ok = ok_exec && ok_wx && ok_nx && ok_kern && ok_priv && ok_preempt && ok_exchange;
    if all_ok {
        kprintln!(
            "[sandbox] Ring-3 W^X hardware isolation verified (exec=42 W^X=#PF NX={} kern=#PF priv=#GP preempt={})",
            if nx_ok { "#PF" } else { "n/a" },
            if smp::lapic_timer_ready() {
                "#TIMEOUT"
            } else {
                "off"
            }
        );
    } else {
        kprintln!(
            "[sandbox] Ring-3 self-test detail: exec={} wx={} nx={} kern={} priv={} preempt={} exchange={}",
            ok_exec,
            ok_wx,
            ok_nx,
            ok_kern,
            ok_priv,
            ok_preempt,
            ok_exchange
        );
    }
}

pub(super) fn check_exchange() -> bool {
    let Ok(owner) = Invocation::acquire() else {
        return false;
    };
    let mut bytes = 42_u64.to_le_bytes();
    let mut plan = crate::elf_loader::LoadedElfPlan {
        entry_va: SANDBOX_CODE_ENTRY_VA,
        code_segs: Vec::new(),
        data_segs: Vec::new(),
        total_code_bytes: 0,
    };
    let denied = matches!(
        exec_with_exchange(&[], &plan, [0; 4], &mut bytes, 50),
        Err(SandboxError::NotReady("Ring-3 runner busy"))
    ) && matches!(
        exec_x86_ring3("ret", 0, 0, 0, 0, 50),
        Err(SandboxError::NotReady("Ring-3 runner busy"))
    );
    drop(owner);
    if !denied {
        return false;
    }
    for (program, fails) in [
        ("mov [rsi], rdi; mov [r8], rdi; ud2", true),
        ("mov [rsi], rdi; ret", false),
    ] {
        let Ok(code) = ring0::assemble_x86_64(program) else {
            return false;
        };
        plan.code_segs.clear();
        plan.code_segs.push((0, code.len(), 16, code.len()));
        plan.total_code_bytes = code.len();
        let result = exec_with_exchange(&code, &plan, [73, 0, 0, 0], &mut bytes, 50);
        if fails {
            if !matches!(result, Err(SandboxError::Fault(ref f)) if f.fault.vector == 6)
                || u64::from_le_bytes(bytes) != 42
            {
                return false;
            }
        } else if result.is_err() || u64::from_le_bytes(bytes) != 73 {
            return false;
        }
        let Ok(owner) = Invocation::acquire() else {
            return false;
        };
        // Inspect the previous call before preparing any new memory.
        for (base, len) in owner.regions() {
            if unsafe { core::slice::from_raw_parts(base as *const u8, len) }
                .iter()
                .any(|&b| b != 0)
            {
                return false;
            }
        }
    }
    true
}
