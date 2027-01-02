use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{VmcsField, VmxExitReason, advance_guest_rip};

use super::super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::super::vmx_ops::vmwrite;
use super::super::mmio::handle_ept_violation;
use super::super::msr_cr::{handle_cpuid, handle_cr_access, handle_rdmsr, handle_wrmsr};
use super::super::pio::handle_io_instruction;
use super::super::types::{BaseBootCtx, VmcallOutcome, VmcallState};
use super::super::vmcall::{handle_hlt, handle_vmcall};

pub(super) struct ExitContext {
    pub(super) reason: VmxExitReason,
    pub(super) basic_code: u16,
    pub(super) qual: u64,
    pub(super) inst_len: u32,
    pub(super) guest_rip: u64,
    pub(super) now_ns: u64,
    pub(super) now_tsc: u64,
    pub(super) host_ucode_rev: u64,
}

pub(super) struct LoopTimers {
    pub(super) virt_time_bias_ns: u64,
    pub(super) virt_tsc_bias: u64,
}

pub(super) enum ExitAction {
    Continue,
    Checkpoint,
    Error(String),
}

pub(super) fn dispatch_vm_exit(
    ctx: &BaseBootCtx<'_>,
    vcpu: &mut ParallelSmpCoreVcpu,
    dev: &mut VtxOvmfDevices,
    vmcall_state: &mut VmcallState,
    timers: &mut LoopTimers,
    exit: ExitContext,
) -> ExitAction {
    let mut advance_rip = true;
    let mut custom_next_rip: Option<u64> = None;

    match exit.reason {
        VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
            let _ = vcpu.set_window_bits(0);
            advance_rip = false;
        }
        VmxExitReason::Invd
        | VmxExitReason::Pause
        | VmxExitReason::Mwait
        | VmxExitReason::Monitor => {}
        VmxExitReason::Cpuid => handle_cpuid(vcpu, ctx.vcpu_count),
        VmxExitReason::Rdmsr => handle_rdmsr(vcpu, dev, exit.now_tsc, exit.host_ucode_rev),
        VmxExitReason::Wrmsr => handle_wrmsr(vcpu, dev, ctx.coord, exit.now_tsc),
        VmxExitReason::CrAccess => {
            if let Err(err) = handle_cr_access(vcpu, dev, &ctx.caps, exit.qual, exit.now_tsc) {
                return ExitAction::Error(err);
            }
        }
        VmxExitReason::IoInstruction => {
            match handle_io_instruction(ctx, vcpu, dev, exit.qual, exit.now_ns) {
                Ok(adv) => advance_rip = adv,
                Err(err) => return ExitAction::Error(err),
            }
        }
        VmxExitReason::EptViolation => {
            match handle_ept_violation(
                ctx,
                vcpu,
                dev,
                exit.qual,
                exit.guest_rip,
                (exit.now_ns, exit.now_tsc),
            ) {
                Ok(next_rip) => {
                    advance_rip = false;
                    custom_next_rip = Some(next_rip);
                }
                Err(err) => return ExitAction::Error(err),
            }
        }
        VmxExitReason::Hlt => {
            handle_hlt(
                dev,
                ctx.tsc_hz,
                &mut timers.virt_time_bias_ns,
                &mut timers.virt_tsc_bias,
            );
        }
        VmxExitReason::Vmcall => {
            match handle_vmcall(ctx, vcpu, dev, vmcall_state, exit.guest_rip, exit.inst_len) {
                VmcallOutcome::Continue => return ExitAction::Continue,
                VmcallOutcome::Checkpoint => return ExitAction::Checkpoint,
                VmcallOutcome::Error(err) => return ExitAction::Error(err),
            }
        }
        other => {
            return ExitAction::Error(format!(
                "Phase 18 BSP unexpected VM-exit {other:?} (code={}) rip={:#x}",
                exit.basic_code, exit.guest_rip
            ));
        }
    }

    if let Some(next_rip) = custom_next_rip {
        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
    } else if advance_rip {
        if let Some(next_rip) = advance_guest_rip(exit.guest_rip, exit.inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else {
            return ExitAction::Error(format!("Phase 18 BSP invalid insn len={}", exit.inst_len));
        }
    }
    ExitAction::Continue
}
