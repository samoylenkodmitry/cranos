use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{
    DecodedVmExit, VmcsField, VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo,
};
use cranos_runtime::vtx_ovmf_platform::{EFI_SYSTEM_TABLE_SIGNATURE, VTX_OVMF_VMCALL_BOOTX64_OK};

use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::{vmread, vmwrite};
use super::super::devices::{RealOvmfOutcome, VtxOvmfDevices};
use super::control::{handle_cpuid, handle_cr_access, handle_rdmsr, handle_wrmsr};
use super::io_mmio::{EptExitInput, handle_ept_violation, handle_io_instruction};

pub(super) struct OvmfLoopState {
    pub(super) caps: VmxCapabilities,
    pub(super) tsc_hz: u64,
    pub(super) host_ucode_rev: u64,
    pub(super) exits: u32,
    pub(super) intr_exits: u32,
    pub(super) io_exits: u32,
    pub(super) mmio_exits: u32,
    pub(super) cpuid_exits: u32,
    pub(super) msr_exits: u32,
    pub(super) hlt_exits: u32,
    pub(super) last_io_port: u16,
    pub(super) last_mmio_gpa: u64,
    pub(super) virt_time_bias_ns: u64,
    pub(super) virt_tsc_bias: u64,
}

impl OvmfLoopState {
    pub(super) fn new(caps: VmxCapabilities, tsc_hz: u64, host_ucode_rev: u64) -> Self {
        Self {
            caps,
            tsc_hz,
            host_ucode_rev,
            exits: 0,
            intr_exits: 0,
            io_exits: 0,
            mmio_exits: 0,
            cpuid_exits: 0,
            msr_exits: 0,
            hlt_exits: 0,
            last_io_port: 0,
            last_mmio_gpa: 0,
            virt_time_bias_ns: 0,
            virt_tsc_bias: 0,
        }
    }
}

pub(super) struct VmExitInput {
    pub(super) decoded: DecodedVmExit,
    pub(super) qual: u64,
    pub(super) guest_rip: u64,
    pub(super) now_ns: u64,
    pub(super) now_tsc: u64,
}

pub(super) enum ExitStep {
    AdvanceRip,
    KeepRip,
    SetRip(u64),
    BootOk,
}

pub(super) fn deliver_pending_irqs(
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    now_ns: u64,
    now_tsc: u64,
) -> Result<(), String> {
    if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
        dev.set_irr(vec);
    }
    for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
        if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
            dev.set_irr(deliv.vector);
        }
    }

    // Deliver next eligible pending IRQ or arm Interrupt-Window exiting.
    let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
    if (entry_info & (1 << 31)) == 0 {
        if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            if (rflags & RFLAGS_IF_BIT) != 0
                && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
            {
                dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                dev.lapic.mark_in_service(vec);
                let enc = intr_info.encode();
                let _ = unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(enc)) };
                vcpu.set_window_exiting_bits(0)?;
            } else {
                vcpu.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
            }
        } else {
            vcpu.set_window_exiting_bits(0)?;
        }
    }
    Ok(())
}

fn handle_hlt(
    dev: &mut VtxOvmfDevices,
    state: &mut OvmfLoopState,
    guest_rip: u64,
) -> Result<(), String> {
    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
        let _ = unsafe {
            vmwrite(
                VmcsField::GuestInterruptibilityState,
                intr_state & !u64::from(INTR_BLOCK_STI),
            )
        };
    }
    // Fast-forward virtual timer clock cleanly when OVMF waits in HLT so
    // BDS timers & boot countdowns finish in milliseconds!
    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
    if (rflags & RFLAGS_IF_BIT) == 0 && dev.lapic.select_deliverable(&dev.irr).is_none() {
        return Err(format!(
            "OVMF halted with IF=0 at rip={guest_rip:#x} exits={}",
            state.exits
        ));
    }
    if dev.lapic.select_deliverable(&dev.irr).is_none() {
        let step_ns = 10_000_000u64; // 10 ms virtual tick
        state.virt_time_bias_ns = state.virt_time_bias_ns.saturating_add(step_ns);
        let step_tsc = ((u128::from(step_ns) * u128::from(state.tsc_hz)) / 1_000_000_000) as u64;
        state.virt_tsc_bias = state.virt_tsc_bias.wrapping_add(step_tsc);
    }
    Ok(())
}

pub(super) fn dispatch_vm_exit(
    vcpu: &mut VtxVcpu,
    dev: &mut VtxOvmfDevices,
    state: &mut OvmfLoopState,
    out: &mut RealOvmfOutcome,
    exit: VmExitInput,
) -> Result<ExitStep, String> {
    match exit.decoded.reason {
        VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
            vcpu.set_window_exiting_bits(0)?;
            Ok(ExitStep::KeepRip)
        }
        VmxExitReason::Invd
        | VmxExitReason::Pause
        | VmxExitReason::Mwait
        | VmxExitReason::Monitor => Ok(ExitStep::AdvanceRip),
        VmxExitReason::Cpuid => {
            state.cpuid_exits += 1;
            handle_cpuid(vcpu);
            Ok(ExitStep::AdvanceRip)
        }
        VmxExitReason::Rdmsr => {
            state.msr_exits += 1;
            handle_rdmsr(vcpu, dev, exit.now_tsc, state.host_ucode_rev);
            Ok(ExitStep::AdvanceRip)
        }
        VmxExitReason::Wrmsr => {
            state.msr_exits += 1;
            handle_wrmsr(vcpu, dev, exit.now_tsc);
            Ok(ExitStep::AdvanceRip)
        }
        VmxExitReason::CrAccess => {
            handle_cr_access(
                vcpu,
                dev,
                state.caps,
                exit.qual,
                exit.guest_rip,
                exit.now_tsc,
            )?;
            Ok(ExitStep::AdvanceRip)
        }
        VmxExitReason::IoInstruction => {
            state.io_exits += 1;
            let step = handle_io_instruction(vcpu, dev, exit.qual, exit.guest_rip, exit.now_ns)?;
            state.last_io_port = step.port;
            Ok(if step.advance_rip {
                ExitStep::AdvanceRip
            } else {
                ExitStep::KeepRip
            })
        }
        VmxExitReason::EptViolation => {
            state.mmio_exits += 1;
            let step = handle_ept_violation(
                vcpu,
                dev,
                EptExitInput {
                    qual: exit.qual,
                    guest_rip: exit.guest_rip,
                    exits: state.exits,
                    now_ns: exit.now_ns,
                    now_tsc: exit.now_tsc,
                },
            )?;
            state.last_mmio_gpa = step.gpa;
            Ok(ExitStep::SetRip(step.next_rip))
        }
        VmxExitReason::Hlt => {
            state.hlt_exits += 1;
            handle_hlt(dev, state, exit.guest_rip)?;
            Ok(ExitStep::AdvanceRip)
        }
        VmxExitReason::Vmcall => {
            if vcpu.regs.rax == VTX_OVMF_VMCALL_BOOTX64_OK {
                out.bootx64_executed = true;
                out.efi_revision = vcpu.regs.rdi as u32;
                out.efi_signature_ok = vcpu.regs.rsi == EFI_SYSTEM_TABLE_SIGNATURE;
                return Ok(ExitStep::BootOk);
            }
            vcpu.regs.rax = 0;
            Ok(ExitStep::AdvanceRip)
        }
        other => Err(format!(
            "OVMF unexpected VM-exit {other:?} (code={}) qual={:#x} rip={:#x} exits={}",
            exit.decoded.basic_code, exit.qual, exit.guest_rip, state.exits
        )),
    }
}

pub(super) fn apply_rip_update(
    step: ExitStep,
    guest_rip: u64,
    inst_len: u32,
) -> Result<bool, String> {
    match step {
        ExitStep::BootOk => Ok(true),
        ExitStep::KeepRip => Ok(false),
        ExitStep::SetRip(next_rip) => {
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("OVMF VMWRITE(GuestRip) failed: {err:?}"))?;
            Ok(false)
        }
        ExitStep::AdvanceRip => {
            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("OVMF invalid insn len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("OVMF VMWRITE(GuestRip) failed: {err:?}"))?;
            Ok(false)
        }
    }
}
