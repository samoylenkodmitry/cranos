use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    IoExitInfo, MsrExitInfo, VmcsField, VmxExitReason, advance_guest_rip,
};

use crate::cpu;

use super::super::vcpu::{VtxGuestXstateRunner, VtxVcpu, filter_linux_cpuid_xstate};
use super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, vmread, vmwrite,
};
use super::mmio::{BlockDevices, handle_ept_violation};

const VTX_WS_MAX_WALL_NS: u64 = 60_000_000_000;
const HC_SHUTDOWN: u64 = 0xC4A0_0003;
const HC_CLOCK: u64 = 0xC4A0_0005;

pub(super) struct RunStats {
    pub(super) shutdown_code: Option<u64>,
    pub(super) exits: u32,
    pub(super) blk_reads: u32,
    pub(super) serial_out: Vec<u8>,
    pub(super) error: Option<String>,
}

pub(super) fn run_workspace_loop(
    vcpu: &mut VtxVcpu,
    blocks: &mut BlockDevices,
    max_exits: u32,
) -> RunStats {
    let irq_guard = IrqDisableGuard::acquire();
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let max_intr_exits = max_exits.saturating_mul(8).max(16_384);
    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let start_ns = cpu::now_nanos();
    let mut last_ns = start_ns;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut shutdown_code = None;
    let mut error: Option<String> = None;
    let mut last_exit_reason: Option<u16> = None;
    let mut shadow_msrs = ShadowMsrMap::new();
    let mut xstate = VtxGuestXstateRunner::new();

    while exits < max_exits {
        let now = cpu::now_nanos();
        if now.saturating_sub(start_ns) >= VTX_WS_MAX_WALL_NS {
            let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let ros = blocks.ro.stats();
            let rws = blocks.rw.stats();
            error = Some(format!(
                "VT-x Linux workspace exceeded wall timeout ({} ms) at exits={exits} last_exit={last_exit_reason:?} rip={rip:#x} ro=(ok={} err={} rd={} irq={}/{}) rw=(ok={} err={} rd={} wr={} irq={}/{})",
                VTX_WS_MAX_WALL_NS / 1_000_000,
                ros.requests_ok,
                ros.requests_ioerr,
                ros.sectors_read,
                ros.irqs_raised,
                ros.irqs_acked,
                rws.requests_ok,
                rws.requests_ioerr,
                rws.sectors_read,
                rws.sectors_written,
                rws.irqs_raised,
                rws.irqs_acked,
            ));
            break;
        }
        let elapsed = now.saturating_sub(last_ns);
        last_ns = now;
        bus.poll_interrupts(elapsed, &mut vcpu.irq_injector);
        if let Err(err) = xstate.prepare_entry_events(vcpu) {
            error = Some(err);
            break;
        }

        syscall_msrs.load_guest();
        let status = xstate.enter_guest(vcpu);
        syscall_msrs.save_guest_and_restore_host();
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            error = Some(format!(
                "VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
            break;
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
            Ok(v) => v as u32,
            Err(err) => {
                error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                break;
            }
        };
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);
        last_exit_reason = Some(decoded.basic_code);

        if decoded.vm_entry_failure {
            error = Some(format!(
                "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                decoded.reason, decoded.basic_code
            ));
            break;
        }

        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= max_intr_exits {
                error = Some(format!(
                    "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                ));
                break;
            }
            continue;
        }

        exits += 1;
        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
            VmxExitReason::VmxPreemptionTimerExpired => {
                if vcpu.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
                }
                continue;
            }
            VmxExitReason::Cpuid => {
                let (eax, ebx, ecx, edx) = filter_linux_cpuid_xstate(
                    vcpu.regs.rax as u32,
                    vcpu.regs.rcx as u32,
                    xstate.cpuid_policy(),
                );
                vcpu.regs.rax = eax;
                vcpu.regs.rbx = ebx;
                vcpu.regs.rcx = ecx;
                vcpu.regs.rdx = edx;
            }
            VmxExitReason::Xsetbv => {
                if !xstate.handle_xsetbv(&vcpu.regs) {
                    continue;
                }
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut bus, io);
                if bus.reset_requested() {
                    break;
                }
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    error = Some(format!("failed to decode MSR exit {decoded:?}"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::Vmcall => match vcpu.regs.rax {
                HC_SHUTDOWN => {
                    shutdown_code = Some(vcpu.regs.rbx);
                    break;
                }
                HC_CLOCK => {
                    vcpu.regs.rax = crate::local_time::guest_answer(vcpu.regs.rcx);
                }
                _ => {
                    vcpu.regs.rax = 0;
                }
            },
            VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut bus,
                    &mut last_ns,
                    guest_rip,
                    inst_len,
                    VTX_HLT_TIMER_WAIT_CAP_NS,
                ) {
                    Ok(true) => break,
                    Ok(false) => continue,
                    Err(_) => break,
                }
            }
            VmxExitReason::EptViolation => {
                if let Err(err) = handle_ept_violation(vcpu, blocks, &mut bus, qual, guest_rip) {
                    error = Some(err);
                    break;
                }
                continue;
            }
            VmxExitReason::EptMisconfiguration => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                break;
            }
            VmxExitReason::TripleFault => {
                error = Some(format!(
                    "unexpected VM-exit TripleFault at rip={guest_rip:#x}"
                ));
                break;
            }
            other => {
                error = Some(format!(
                    "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                    decoded.basic_code
                ));
                break;
            }
        }

        let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
            error = Some(format!(
                "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
            ));
            break;
        };
        if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
            error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
            break;
        }
    }

    RunStats {
        shutdown_code,
        exits,
        blk_reads: blocks.total_requests_ok(),
        serial_out: bus.serial_bytes().to_vec(),
        error,
    }
}
