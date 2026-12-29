use crate::cpu;
use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::vtx_ept::{IoExitInfo, VmcsField, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_mmio::{VtxGuestSnapshot, VtxIrqInjector};
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::smp_vm::{
    ParallelSmpCoreVcpu, dispatch_pio_with_regs, filter_linux_cpuid_smp,
};
use super::super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_LINUX_MAX_WALL_NS, VtxGuestRegs,
    vmread, vmwrite, vtx_enter_guest,
};
use super::irq_hlt::{HltExitCtx, handle_hlt_exit, prepare_irq_entry, requeue_aborted_vectoring};
use super::mmio_exit::handle_ept_violation_exit;
use super::msr_exit::{handle_cr_access_exit, handle_msr_exit};
use super::state::{Phase20BootCheckpoint, Phase20SharedDevices};
use super::vmcall_exit::{VmcallExitCtx, handle_vmcall_exit};

// Phase 20: Real Linux 6.18 2-vCPU SMP Boot + VirtIO-Console & FS Grant Portal
//           + Persistent `CRNVTXL2` Cold-Reload + Concurrent Dual CoW Clones

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::vtx::zygote) fn run_linux_zygote_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<Phase20SharedDevices>,
        checkpoint_hit: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VtxGuestSnapshot>, Option<Phase20BootCheckpoint>), String> {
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
            if checkpoint_hit.load(Ordering::Acquire) {
                let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                return Ok((exits, Some(snap), None));
            }
            if abort.load(Ordering::Acquire) {
                return Err(format!("Phase 20 Linux vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Phase 20 Linux vCPU {apic_id} exceeded wall timeout after {exits} exits at rip={rip:#x}"
                ));
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;

            {
                let mut g = smp.lock();
                if let Some(v) = g.vcpu_mut(apic_id) {
                    let _ = v.lapic.advance_timer(elapsed / 10);
                }
                if pending_lapic_vec.is_none() {
                    pending_lapic_vec = g.pop_pending_irq(apic_id);
                }
            }
            if apic_id == 0 {
                devs.lock().bus.poll_interrupts(elapsed, &mut pic_injector);
            }

            prepare_irq_entry(self, apic_id, &mut pending_lapic_vec, &mut pic_injector)?;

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
                    "Phase 20 Linux vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, err={vm_err:?})"
                ));
            }
            self.launched = true;

            requeue_aborted_vectoring(apic_id, &mut pending_lapic_vec, smp, &mut pic_injector);

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("Phase 20 vCPU {apic_id} VMREAD(Reason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "Phase 20 vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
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
                        vcpu_count,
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
                    let mut d = devs.lock();
                    dispatch_pio_with_regs(&mut self.regs, &mut d.bus, io);
                    if d.bus.reset_requested() {
                        return Err(format!("vCPU {apic_id} unexpected Linux guest reset"));
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    handle_msr_exit(
                        self,
                        decoded.reason,
                        apic_id,
                        &mut syscall_msrs,
                        &mut shadow_msrs,
                    )?;
                }
                VmxExitReason::CrAccess => {
                    handle_cr_access_exit(self, apic_id, qual, guest_rip)?;
                }
                VmxExitReason::EptViolation => {
                    handle_ept_violation_exit(self, apic_id, guest_rip, sparse, smp, devs)?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    if let Some(snap) = handle_hlt_exit(
                        self,
                        HltExitCtx {
                            apic_id,
                            guest_rip,
                            inst_len,
                            sparse,
                            smp,
                            devs,
                            pending_lapic_vec: &mut pending_lapic_vec,
                            pic_injector: &mut pic_injector,
                            checkpoint_hit,
                            abort,
                            last_ns: &mut last_ns,
                        },
                    )? {
                        return Ok((exits, Some(snap), None));
                    }
                    continue;
                }
                VmxExitReason::Vmcall => {
                    if let Some(ckpt) = handle_vmcall_exit(
                        self,
                        VmcallExitCtx {
                            apic_id,
                            guest_rip,
                            inst_len,
                            sparse,
                            devs,
                            syscall_msrs: &syscall_msrs,
                            shadow_msrs: &mut shadow_msrs,
                            checkpoint_hit,
                        },
                    )? {
                        return Ok((exits, None, Some(ckpt)));
                    }
                }
                other => {
                    return Err(format!(
                        "Phase 20 Linux vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("Phase 20 Linux vCPU {apic_id} exceeded 400k exits"))
    }
}
