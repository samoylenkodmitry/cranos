use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    DecodedVmExit, EptViolationInfo, IoExitInfo, MsrExitInfo, VmcallArgs, VmcsField, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_virtio::VtxVirtioBlk;

use crate::vtx::vcpu::{VtxVcpu, filter_linux_cpuid};
use crate::vtx::vmx_ops::{
    GuestSyscallMsrGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, vmread, vmwrite,
};

use super::stage_loop::ZygoteStageTelemetry;

pub(super) enum ExitAction {
    AdvanceRip,
    Continue,
    Break,
}

pub(super) struct StageExitCtx<'a> {
    pub(super) bus: &'a mut VtxDeviceBus,
    pub(super) virtio_blk: &'a mut VtxVirtioBlk,
    pub(super) syscall_msrs: &'a mut GuestSyscallMsrGuard,
    pub(super) shadow_msrs: &'a mut ShadowMsrMap,
    pub(super) last_ns: &'a mut u64,
    pub(super) telemetry: &'a mut ZygoteStageTelemetry,
    pub(super) stop_vmcall: u64,
    pub(super) allow_cow: bool,
    pub(super) decoded: DecodedVmExit,
    pub(super) qual: u64,
    pub(super) inst_len: u32,
    pub(super) guest_rip: u64,
}

impl VtxVcpu {
    pub(super) fn handle_zygote_vm_exit(&mut self, ctx: StageExitCtx<'_>) -> ExitAction {
        let StageExitCtx {
            bus,
            virtio_blk,
            syscall_msrs,
            shadow_msrs,
            last_ns,
            telemetry: t,
            stop_vmcall,
            allow_cow,
            decoded,
            qual,
            inst_len,
            guest_rip,
        } = ctx;

        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => ExitAction::Continue,
            VmxExitReason::VmxPreemptionTimerExpired => {
                if self.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks) };
                }
                ExitAction::Continue
            }
            VmxExitReason::Cpuid => {
                let (eax, ebx, ecx, edx) =
                    filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                self.regs.rax = eax;
                self.regs.rbx = ebx;
                self.regs.rcx = ecx;
                self.regs.rdx = edx;
                ExitAction::AdvanceRip
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                    return ExitAction::Break;
                };
                self.dispatch_device_pio(bus, io);
                if bus.reset_requested() {
                    t.error = Some(String::from("unexpected guest reset before zygote VMCALL"));
                    return ExitAction::Break;
                }
                ExitAction::AdvanceRip
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    self.regs.rcx,
                    self.regs.rax,
                    self.regs.rdx,
                ) else {
                    t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                    return ExitAction::Break;
                };
                self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
                ExitAction::AdvanceRip
            }
            VmxExitReason::Vmcall => {
                let args = VmcallArgs::from_regs(
                    self.regs.rax,
                    self.regs.rdi,
                    self.regs.rsi,
                    self.regs.rdx,
                );
                let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                    t.error = Some(format!(
                        "invalid VMCALL insn_len={inst_len} at rip={guest_rip:#x}"
                    ));
                    return ExitAction::Break;
                };
                if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                    t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                    return ExitAction::Break;
                }
                if args.nr == stop_vmcall {
                    let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                    t.vmcall_cpl = (cs & 3) as u8;
                    t.vmcall_args = Some(args);
                    t.stopped_at_vmcall = true;
                    return ExitAction::Break;
                }
                self.regs.rax = 0;
                ExitAction::Continue
            }
            VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {
                ExitAction::AdvanceRip
            }
            VmxExitReason::Hlt => {
                match self.handle_interruptible_hlt(
                    bus,
                    last_ns,
                    guest_rip,
                    inst_len,
                    VTX_HLT_TIMER_WAIT_CAP_NS,
                ) {
                    Ok(false) => ExitAction::Continue,
                    Ok(true) => {
                        t.error = Some(String::from(
                            "guest halted permanently before zygote VMCALL",
                        ));
                        ExitAction::Break
                    }
                    Err(err) => {
                        t.error = Some(err);
                        ExitAction::Break
                    }
                }
            }
            VmxExitReason::EptViolation => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                let info = EptViolationInfo::from_qualification(qual);
                if allow_cow && info.is_write_protect() {
                    if let Err(err) = self.handle_ept_cow_fault(gpa) {
                        t.error = Some(err);
                        return ExitAction::Break;
                    }
                    t.cow_faults += 1;
                    return ExitAction::Continue;
                }
                match self.dispatch_virtio_mmio(virtio_blk, bus, gpa, guest_rip) {
                    Ok(true) => return ExitAction::Continue,
                    Ok(false) => {}
                    Err(err) => {
                        t.error = Some(err);
                        return ExitAction::Break;
                    }
                }
                match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                    Ok(true) => ExitAction::Continue,
                    Ok(false) => {
                        t.error = Some(format!(
                            "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                            info.read,
                            info.write,
                            info.execute,
                            info.is_not_present(),
                            info.is_write_protect()
                        ));
                        ExitAction::Break
                    }
                    Err(err) => {
                        t.error = Some(err);
                        ExitAction::Break
                    }
                }
            }
            VmxExitReason::EptMisconfiguration => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                ExitAction::Break
            }
            other => {
                t.error = Some(format!(
                    "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                    decoded.basic_code
                ));
                ExitAction::Break
            }
        }
    }
}
