use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_ept::{
    MsrExitInfo, VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo,
};
use cranos_runtime::vtx_smp_huge::{VTX_SH_VMCALL_DONE, VtxSmpGuest};
use cranos_runtime::vtx_virtio_dual_os::VtxVirtioModernBus;

use super::super::super::vmx_ops::{
    IrqDisableGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};
use super::lifecycle::ParallelSmpCoreVcpu;
use crate::cpu;
use crate::sync::SpinMutex;

impl ParallelSmpCoreVcpu {
    pub(in crate::vtx) fn run_until_done(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        self.run_until_done_with_vmod(apic_id, smp, None, VTX_SH_VMCALL_DONE, abort)
    }

    pub(in crate::vtx) fn run_until_done_with_vmod(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        vmod_bus: Option<&SpinMutex<VtxVirtioModernBus>>,
        done_vmcall: u64,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        let irq_guard = IrqDisableGuard::acquire();
        let start_ns = cpu::now_nanos();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_vec: Option<u8> = None;

        while exits < 20_000 {
            if abort.load(Ordering::Acquire) {
                return Err(format!("vCPU {apic_id} aborted by sibling failure"));
            }
            if cpu::now_nanos().saturating_sub(start_ns) > 5_000_000_000 {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "vCPU {apic_id} timed out after {exits} exits at rip={rip:#x}"
                ));
            }

            if pending_vec.is_none() {
                pending_vec = smp.lock().pop_pending_irq(apic_id);
            }
            if let Some(vec) = pending_vec {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
                if (rflags & RFLAGS_IF_BIT) != 0 && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid IRQ vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }.map_err(
                        |err| format!("vCPU {apic_id} VMWRITE(IntrInfo) failed: {err:?}"),
                    )?;
                    self.set_window_bits(0)?;
                    pending_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else {
                self.set_window_bits(0)?;
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, vm_err={vm_err:?})"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if pending_vec.is_none() {
                    pending_vec = Some(aborted.vector);
                } else {
                    smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("vCPU {apic_id} VMREAD(VmExitReason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 100_000 {
                    return Err(format!("vCPU {apic_id} excessive ExternalInterrupt exits"));
                }
                continue;
            }

            exits += 1;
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
                VmxExitReason::Pause => {}
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
                    };
                    self.handle_smp_msr_exit(apic_id, msr_info);
                }
                VmxExitReason::EptViolation => {
                    self.handle_smp_ept_violation(apic_id, guest_rip, smp, vmod_bus)?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    self.handle_smp_hlt(
                        apic_id,
                        guest_rip,
                        inst_len,
                        smp,
                        abort,
                        &mut pending_vec,
                    )?;
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == done_vmcall {
                        return Ok((exits, args));
                    }
                }
                other => {
                    return Err(format!(
                        "vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid exit inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("vCPU {apic_id} exceeded 20,000 exits without DONE"))
    }
}
