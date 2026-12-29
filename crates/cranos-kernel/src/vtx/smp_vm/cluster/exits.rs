use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{
    EptViolationInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT, MsrAccessKind, MsrExitInfo,
    VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, RFLAGS_IF_BIT, VmEntryIntrInfo, apply_mmio_load,
    decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_smp::{VTX_SMP_VMCALL_REPORT, VtxSmpCoordinator, VtxVcpuRunState};

use super::super::super::vmx_ops::{
    IrqDisableGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};
use super::state::{SmpProbeTelemetry, VtxSmpCluster};

impl VtxSmpCluster {
    pub(super) fn run_smp_probe_loop(&mut self, max_total_exits: u32) -> SmpProbeTelemetry {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_total_exits.saturating_mul(8).max(1024);
        let mut t = SmpProbeTelemetry::default();
        let mut total_exits = 0u32;
        let mut next_turn = 0usize;

        while total_exits < max_total_exits {
            if self.vcpus.iter().all(|v| v.permanently_halted) {
                break;
            }

            // Pick next runnable vCPU round-robin.
            let mut chosen: Option<usize> = None;
            for step in 0..2 {
                let idx = (next_turn + step) % 2;
                let apic_id = self.vcpus[idx].apic_id;
                let runnable = !self.vcpus[idx].permanently_halted
                    && self
                        .coordinator
                        .vcpu(apic_id)
                        .is_some_and(|s| s.state == VtxVcpuRunState::Running);
                if runnable {
                    chosen = Some(idx);
                    next_turn = (idx + 1) % 2;
                    break;
                }
            }
            let Some(idx) = chosen else {
                t.error = Some(String::from(
                    "SMP deadlock: no runnable vCPU before both BSP and AP halted",
                ));
                break;
            };

            // Initialize AP VMCS on first wake after SIPI(vector).
            if !self.vcpus[idx].vmcs_initialized {
                let Some(sipi_vec) = self
                    .coordinator
                    .vcpu(self.vcpus[idx].apic_id)
                    .and_then(|s| s.startup_vector)
                else {
                    t.error = Some(format!("vCPU {idx} runnable without SIPI vector"));
                    break;
                };
                let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&self.caps, sipi_vec)
                {
                    Ok(s) => s,
                    Err(err) => {
                        t.error = Some(format!("AP SIPI guest state failed: {err:?}"));
                        break;
                    }
                };
                if let Err(err) = self.program_vcpu_vmcs(idx, ap_state) {
                    t.error = Some(err);
                    break;
                }
                t.vmcs_switches += 1;
            } else {
                match self.select_vmcs(idx) {
                    Ok(true) => t.vmcs_switches += 1,
                    Ok(false) => {}
                    Err(err) => {
                        t.error = Some(err);
                        break;
                    }
                }
            }

            if let Err(err) = self.prepare_vcpu_irq(idx) {
                t.error = Some(err);
                break;
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.vcpus[idx].regs as *mut VtxGuestRegs,
                    u64::from(self.vcpus[idx].launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(format!(
                    "SMP vCPU {idx} VMLAUNCH/VMRESUME failed (status={status}, err={:?})",
                    t.vm_error
                ));
                break;
            }
            self.vcpus[idx].launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec)
                && let Some(slot) = self.coordinator.vcpu_mut(self.vcpus[idx].apic_id)
            {
                slot.injector.requeue_aborted_injection(aborted);
            }

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("SMP VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "SMP vCPU {idx} VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive SMP ExternalInterrupt exits ({})",
                        t.intr_exits
                    ));
                    break;
                }
                next_turn = idx;
                continue;
            }

            total_exits += 1;
            self.vcpus[idx].exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    next_turn = idx;
                    continue;
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.vcpus[idx].regs.rcx,
                        self.vcpus[idx].regs.rax,
                        self.vcpus[idx].regs.rdx,
                    ) else {
                        t.error = Some(format!("SMP vCPU {idx} MSR decode failed"));
                        break;
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_APIC_BASE => 0x0000_0000_FEE0_0900,
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.vcpus[idx].regs.rax = lo;
                            self.vcpus[idx].regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            if msr_info.msr == MSR_IA32_EFER {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                            } else if msr_info.msr == MSR_IA32_PAT {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                            }
                        }
                    }
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error = Some(format!("SMP vCPU {idx} invalid MSR inst_len={inst_len}"));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("SMP VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    if !self.vcpus[idx].bus.handles_mmio(gpa) {
                        t.error = Some(format!(
                            "SMP vCPU {idx} unexpected EPT violation at GPA {gpa:#x} (r={} w={} x={})",
                            info.read, info.write, info.execute
                        ));
                        break;
                    }
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
                    let access = match decode_mmio_insn(&insn_buf[..n]) {
                        Ok(a) => a,
                        Err(err) => {
                            t.error = Some(format!(
                                "SMP vCPU {idx} MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                            ));
                            break;
                        }
                    };
                    let width = access.width.bytes() as u8;
                    if access.is_write {
                        let reg_val = access
                            .reg
                            .map_or(0, |r| self.vcpus[idx].regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access);
                        let _ = self.vcpus[idx].bus.mmio_write(gpa, width, written);
                        if let Some(action) = self.vcpus[idx].bus.take_last_icr_action() {
                            let sender = self.vcpus[idx].apic_id;
                            if let Err(err) = self.coordinator.dispatch_vlapic_icr(sender, action) {
                                t.error = Some(format!(
                                    "SMP ICR dispatch failed from vCPU {sender}: {err:?}"
                                ));
                                break;
                            }
                        }
                    } else if let Some(val) = self.vcpus[idx].bus.mmio_read(gpa, width)
                        && let Some(reg) = access.reg
                    {
                        let old = self.vcpus[idx].regs.read_mmio_reg(reg);
                        self.vcpus[idx]
                            .regs
                            .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                    }
                    let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32)
                    else {
                        t.error = Some(format!(
                            "SMP vCPU {idx} invalid MMIO insn_len={}",
                            access.insn_len
                        ));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("SMP VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.vcpus[idx].regs.rax,
                        self.vcpus[idx].regs.rdi,
                        self.vcpus[idx].regs.rsi,
                        self.vcpus[idx].regs.rdx,
                    );
                    if args.nr == VTX_SMP_VMCALL_REPORT {
                        t.report_ipi_count = Some(args.arg0);
                        t.report_ap_reply = Some(args.arg1);
                        t.report_ap_echo = Some(args.arg2);
                    }
                    self.vcpus[idx].regs.rax = 0;
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        t.error =
                            Some(format!("SMP vCPU {idx} invalid VMCALL inst_len={inst_len}"));
                        break;
                    };
                    if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                        t.error = Some(format!("SMP VMWRITE(GuestRip) failed: {err:?}"));
                        break;
                    }
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2);
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        self.vcpus[idx].permanently_halted = true;
                        let _ = self.coordinator.mark_halted(self.vcpus[idx].apic_id);
                    } else {
                        // Interruptible HLT: end STI shadow and park this vCPU until an IPI wakes it.
                        let intr_state =
                            unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                        let cleared = intr_state & !u64::from(INTR_BLOCK_STI | INTR_BLOCK_MOV_SS);
                        if cleared != intr_state {
                            let _ =
                                unsafe { vmwrite(VmcsField::GuestInterruptibilityState, cleared) };
                        }
                        let has_pending = self
                            .coordinator
                            .vcpu(self.vcpus[idx].apic_id)
                            .is_some_and(|s| s.injector.has_pending());
                        if !has_pending {
                            let _ = self.coordinator.mark_halted(self.vcpus[idx].apic_id);
                        }
                    }
                }
                other => {
                    t.error = Some(format!(
                        "SMP vCPU {idx} unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }
        }
        t
    }
}
