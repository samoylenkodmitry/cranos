use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    DecodedVmExit, EptViolationInfo, IoExitInfo, MsrExitInfo, VmcsField, VmxExitReason,
};
use cranos_runtime::vtx_smp::VTX_LINUX_USERSPACE_BANNER;
use cranos_runtime::vtx_virtio::{VtxBlkStorage, VtxVirtioBlk};

use crate::vtx::vcpu::lifecycle::VtxVcpu;
use crate::vtx::vcpu::xstate::{VtxGuestXstateRunner, filter_linux_cpuid_xstate};
use crate::vtx::vmx_ops::{
    GuestSyscallMsrGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, vmread, vmwrite,
};

pub(super) struct LinuxExitState<'a, S: VtxBlkStorage> {
    pub(super) bus: &'a mut VtxDeviceBus,
    pub(super) virtio_blk: &'a mut VtxVirtioBlk<S>,
    pub(super) syscall_msrs: &'a mut GuestSyscallMsrGuard,
    pub(super) shadow_msrs: &'a mut ShadowMsrMap,
    pub(super) xstate: &'a mut VtxGuestXstateRunner,
    pub(super) last_ns: &'a mut u64,
    pub(super) cpuid_exits: &'a mut u32,
    pub(super) io_exits: &'a mut u32,
    pub(super) msr_exits: &'a mut u32,
    pub(super) halted: &'a mut bool,
    pub(super) error: &'a mut Option<String>,
}

pub(super) enum LinuxExitStep {
    AdvanceRip,
    Continue,
    Break,
}

impl VtxVcpu {
    pub(super) fn dispatch_linux_exit<S: VtxBlkStorage>(
        &mut self,
        decoded: DecodedVmExit,
        qual: u64,
        inst_len: u32,
        guest_rip: u64,
        state: &mut LinuxExitState<'_, S>,
    ) -> LinuxExitStep {
        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => LinuxExitStep::Continue,
            VmxExitReason::VmxPreemptionTimerExpired => {
                if self.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks) };
                }
                LinuxExitStep::Continue
            }
            VmxExitReason::Cpuid => {
                *state.cpuid_exits += 1;
                let (eax, ebx, ecx, edx) = filter_linux_cpuid_xstate(
                    self.regs.rax as u32,
                    self.regs.rcx as u32,
                    state.xstate.cpuid_policy(),
                );
                self.regs.rax = eax;
                self.regs.rbx = ebx;
                self.regs.rcx = ecx;
                self.regs.rdx = edx;
                LinuxExitStep::AdvanceRip
            }
            VmxExitReason::Xsetbv => {
                if !state.xstate.handle_xsetbv(&self.regs) {
                    return LinuxExitStep::Continue;
                }
                LinuxExitStep::AdvanceRip
            }
            VmxExitReason::IoInstruction => {
                *state.io_exits += 1;
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    *state.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                    return LinuxExitStep::Break;
                };
                self.dispatch_device_pio(state.bus, io);
                if state.bus.reset_requested() {
                    *state.halted = true;
                    return LinuxExitStep::Break;
                }
                LinuxExitStep::AdvanceRip
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                *state.msr_exits += 1;
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    self.regs.rcx,
                    self.regs.rax,
                    self.regs.rdx,
                ) else {
                    *state.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                    return LinuxExitStep::Break;
                };
                self.handle_linux_msr_exit(msr_info, state.syscall_msrs, state.shadow_msrs);
                LinuxExitStep::AdvanceRip
            }
            VmxExitReason::Vmcall => {
                self.regs.rax = 0;
                LinuxExitStep::AdvanceRip
            }
            VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {
                LinuxExitStep::AdvanceRip
            }
            VmxExitReason::Hlt => {
                match self.handle_interruptible_hlt(
                    state.bus,
                    state.last_ns,
                    guest_rip,
                    inst_len,
                    VTX_HLT_TIMER_WAIT_CAP_NS,
                ) {
                    Ok(true) => {
                        *state.halted = true;
                        LinuxExitStep::Break
                    }
                    Ok(false) => LinuxExitStep::Continue,
                    Err(_) => {
                        *state.halted = true;
                        LinuxExitStep::Break
                    }
                }
            }
            VmxExitReason::EptViolation => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                let info = EptViolationInfo::from_qualification(qual);
                match self.dispatch_virtio_mmio(state.virtio_blk, state.bus, gpa, guest_rip) {
                    Ok(true) => return LinuxExitStep::Continue,
                    Ok(false) => {}
                    Err(err) => {
                        *state.error = Some(err);
                        return LinuxExitStep::Break;
                    }
                }
                match self.dispatch_device_mmio(state.bus, gpa, guest_rip) {
                    Ok(true) => LinuxExitStep::Continue,
                    Ok(false) => {
                        *state.error = Some(format!(
                            "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                            info.read,
                            info.write,
                            info.execute,
                            info.is_not_present(),
                            info.is_write_protect()
                        ));
                        LinuxExitStep::Break
                    }
                    Err(err) => {
                        *state.error = Some(err);
                        LinuxExitStep::Break
                    }
                }
            }
            VmxExitReason::EptMisconfiguration => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                *state.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                LinuxExitStep::Break
            }
            VmxExitReason::TripleFault => {
                // `reboot=t` invokes a triple fault on `SYS_reboot(LINUX_REBOOT_CMD_RESTART)`.
                let serial = String::from_utf8_lossy(state.bus.serial_bytes());
                if serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end())
                    || serial.contains("Restarting system")
                {
                    *state.halted = true;
                } else {
                    *state.error = Some(format!(
                        "unexpected VM-exit TripleFault at rip={guest_rip:#x}"
                    ));
                }
                LinuxExitStep::Break
            }
            other => {
                *state.error = Some(format!(
                    "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                    decoded.basic_code
                ));
                LinuxExitStep::Break
            }
        }
    }
}
