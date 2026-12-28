use crate::cpu;
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptViolationInfo, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR, MSR_IA32_EFER,
    MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR,
    MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_TSC, MsrAccessKind, MsrExitInfo,
    VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_virtio::VtxVirtioBlk;

use super::super::ept::VmArenaGuard;
use super::super::vcpu::{VtxVcpu, filter_linux_cpuid};
use super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS,
    VTX_LINUX_MAX_WALL_NS, VtxGuestRegs, ZygoteStageConfig, is_canonical_addr, vmread, vmwrite,
    vtx_enter_guest,
};

#[derive(Default)]
pub(in crate::vtx) struct ZygoteStageTelemetry {
    pub(in crate::vtx) exits: u32,
    pub(in crate::vtx) intr_exits: u32,
    pub(in crate::vtx) cow_faults: u32,
    pub(in crate::vtx) stopped_at_vmcall: bool,
    pub(in crate::vtx) vmcall_cpl: u8,
    pub(in crate::vtx) vmcall_args: Option<VmcallArgs>,
    pub(in crate::vtx) vm_error: Option<u32>,
    pub(in crate::vtx) error: Option<String>,
}

impl VtxVcpu {
    pub(in crate::vtx) fn handle_linux_msr_exit(
        &mut self,
        msr_info: MsrExitInfo,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
    ) {
        match msr_info.kind {
            MsrAccessKind::Rdmsr => {
                let val = match msr_info.msr {
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0),
                    MSR_IA32_FS_BASE => unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                    MSR_IA32_GS_BASE => unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    MSR_IA32_STAR => syscall_msrs.guest_star,
                    MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                    MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                    MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                    MSR_IA32_APIC_BASE => *shadow_msrs
                        .get(&MSR_IA32_APIC_BASE)
                        .unwrap_or(&0x0000_0000_FEE0_0900),
                    MSR_IA32_MISC_ENABLE => *shadow_msrs
                        .get(&MSR_IA32_MISC_ENABLE)
                        .unwrap_or(&0x0000_0000_0000_0001),
                    MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                    other => shadow_msrs.get(&other).copied().unwrap_or(0),
                };
                let (lo, hi) = MsrExitInfo::split_msr_value(val);
                self.regs.rax = lo;
                self.regs.rdx = hi;
            }
            MsrAccessKind::Wrmsr => {
                let val = msr_info.write_value.unwrap_or(0);
                match msr_info.msr {
                    MSR_IA32_EFER => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                    }
                    MSR_IA32_PAT => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                    }
                    MSR_IA32_FS_BASE => {
                        let _ = unsafe { vmwrite(VmcsField::GuestFsBase, val) };
                    }
                    MSR_IA32_GS_BASE => {
                        let _ = unsafe { vmwrite(VmcsField::GuestGsBase, val) };
                    }
                    MSR_IA32_STAR => syscall_msrs.guest_star = val,
                    MSR_IA32_LSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_lstar = val;
                        }
                    }
                    MSR_IA32_CSTAR => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_cstar = val;
                        }
                    }
                    MSR_IA32_FMASK => syscall_msrs.guest_fmask = val & 0xFFFF_FFFF,
                    MSR_IA32_KERNEL_GS_BASE => {
                        if is_canonical_addr(val) {
                            syscall_msrs.guest_kernel_gs_base = val;
                        }
                    }
                    MSR_IA32_APIC_BASE | MSR_IA32_MISC_ENABLE => {
                        shadow_msrs.insert(msr_info.msr, val);
                    }
                    other => {
                        shadow_msrs.insert(other, val);
                    }
                }
            }
        }
    }

    pub(in crate::vtx) fn run_linux_zygote_stage(
        &mut self,
        bus: &mut VtxDeviceBus,
        virtio_blk: &mut VtxVirtioBlk,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        cfg: ZygoteStageConfig,
    ) -> ZygoteStageTelemetry {
        let ZygoteStageConfig {
            stop_vmcall,
            allow_cow,
            max_exits,
        } = cfg;
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = ZygoteStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x Linux zygote stage exceeded wall timeout ({} ms) exits={} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000,
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) =
                        filter_linux_cpuid(self.regs.rax as u32, self.regs.rcx as u32);
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        t.error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(bus, io);
                    if bus.reset_requested() {
                        t.error = Some(String::from("unexpected guest reset before zygote VMCALL"));
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        t.error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, syscall_msrs, shadow_msrs);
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
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                        break;
                    }
                    if args.nr == stop_vmcall {
                        let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                        t.vmcall_cpl = (cs & 3) as u8;
                        t.vmcall_args = Some(args);
                        t.stopped_at_vmcall = true;
                        break;
                    }
                    self.regs.rax = 0;
                    continue;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(false) => continue,
                        Ok(true) => {
                            t.error = Some(String::from(
                                "guest halted permanently before zygote VMCALL",
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if allow_cow && info.is_write_protect() {
                        if let Err(err) = self.handle_ept_cow_fault(gpa) {
                            t.error = Some(err);
                            break;
                        }
                        t.cow_faults += 1;
                        continue;
                    }
                    match self.dispatch_virtio_mmio(virtio_blk, bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            t.error = Some(format!(
                                "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                                info.read,
                                info.write,
                                info.execute,
                                info.is_not_present(),
                                info.is_write_protect()
                            ));
                            break;
                        }
                        Err(err) => {
                            t.error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    t.error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    t.error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}

pub(in crate::vtx) fn read_arena_u64(arena: &VmArenaGuard, gpa: u64) -> Option<u64> {
    let off = usize::try_from(gpa).ok()?;
    let end = off.checked_add(8)?;
    if end > arena.size_bytes {
        return None;
    }
    let ptr = (arena.phys_addr() + gpa) as *const u8;
    let mut buf = [0u8; 8];
    unsafe {
        core::ptr::copy_nonoverlapping(ptr, buf.as_mut_ptr(), 8);
    }
    Some(u64::from_le_bytes(buf))
}
