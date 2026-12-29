use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_ept::{
    IoExitInfo, MsrExitInfo, VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{VmEntryIntrInfo, VtxIrqInjector};
use cranos_runtime::vtx_pci_smp_linux::VTX_PSB_VMCALL_SMP_DONE;
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_LINUX_MAX_WALL_NS, VtxGuestRegs,
    vmread, vmwrite, vtx_enter_guest,
};
use super::super::core_vcpu::ParallelSmpCoreVcpu;
use super::cpuid_pio::{
    SmpLinuxSharedDevices, SmpVcpuCtx, dispatch_pio_with_regs, filter_linux_cpuid_smp,
};
use crate::cpu;
use crate::sync::SpinMutex;

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::vtx::smp_vm) fn run_linux_smp_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<SmpLinuxSharedDevices>,
        smp_done: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VmcallArgs>, String), String> {
        let ctx = SmpVcpuCtx {
            apic_id,
            vcpu_count,
            sparse,
            smp,
            devs,
            smp_done,
            abort,
        };
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let mut shadow_msrs = ShadowMsrMap::new();
        let mut pic_injector = VtxIrqInjector::new();
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_lapic_vec: Option<u8> = None;

        while exits < 400_000 {
            if ctx.smp_done.load(Ordering::Acquire) {
                return Ok((exits, None, String::new()));
            }
            if ctx.abort.load(Ordering::Acquire) {
                return Err(format!("Linux SMP vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Linux SMP vCPU {apic_id} exceeded wall timeout after {exits} exits at rip={rip:#x}"
                ));
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;

            // Advance per-vCPU LAPIC timer (100 MHz scaled ticks) and BSP legacy PIC/PIT/COM1.
            {
                let mut g = ctx.smp.lock();
                if let Some(v) = g.vcpu_mut(apic_id) {
                    let _ = v.lapic.advance_timer(elapsed / 10);
                }
                if pending_lapic_vec.is_none() {
                    pending_lapic_vec = g.pop_pending_irq(apic_id);
                }
            }
            if apic_id == 0 {
                ctx.devs
                    .lock()
                    .bus
                    .poll_interrupts(elapsed, &mut pic_injector);
            }

            self.prepare_linux_smp_irq_injection(
                apic_id,
                &mut pending_lapic_vec,
                &mut pic_injector,
            )?;

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "Linux SMP vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, err={vm_err:?})"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if aborted.vector >= 0x30 {
                    if pending_lapic_vec.is_none() {
                        pending_lapic_vec = Some(aborted.vector);
                    } else {
                        ctx.smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                    }
                } else if apic_id == 0 {
                    pic_injector.requeue_aborted_injection(aborted);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("Linux SMP vCPU {apic_id} VMREAD(Reason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "Linux SMP vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 1_000_000 {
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
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) = filter_linux_cpuid_smp(
                        self.regs.rax as u32,
                        self.regs.rcx as u32,
                        apic_id,
                        ctx.vcpu_count,
                    );
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!("vCPU {apic_id} invalid IO qual={qual:#x}"));
                    };
                    let mut d = ctx.devs.lock();
                    dispatch_pio_with_regs(&mut self.regs, &mut d.bus, io);
                    if d.bus.reset_requested() {
                        return Err(format!("vCPU {apic_id} unexpected Linux guest reset"));
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
                    };
                    self.handle_linux_smp_msr_exit(
                        apic_id,
                        msr_info,
                        &mut syscall_msrs,
                        &mut shadow_msrs,
                    );
                }
                VmxExitReason::CrAccess => {
                    self.handle_linux_smp_cr_access(apic_id, qual, guest_rip)?;
                }
                VmxExitReason::EptViolation => {
                    self.handle_linux_smp_ept_violation(&ctx, guest_rip)?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    if self.handle_linux_smp_hlt(
                        &ctx,
                        guest_rip,
                        inst_len,
                        &mut pending_lapic_vec,
                        &mut pic_injector,
                    )? {
                        return Ok((exits, None, String::new()));
                    }
                    last_ns = cpu::now_nanos();
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_PSB_VMCALL_SMP_DONE {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let len = usize::try_from(args.arg2).unwrap_or(0).min(16);
                        let mut online_buf = [0u8; 16];
                        let n = if len > 0 {
                            ctx.sparse
                                .read_gva_slice(guest_cr3, args.arg0, &mut online_buf[..len])
                        } else {
                            0
                        };
                        let online_str = String::from_utf8_lossy(&online_buf[..n]).into_owned();
                        ctx.smp_done.store(true, Ordering::Release);
                        return Ok((exits, Some(args), online_str));
                    }
                    self.regs.rax = 0;
                }
                other => {
                    return Err(format!(
                        "Linux SMP vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("Linux SMP vCPU {apic_id} exceeded 400k exits"))
    }
}
