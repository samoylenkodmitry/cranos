use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EptMemoryType, EptPageSize, EptPermissions,
    EptPlan, EptRangeRequest, EptViolationInfo, MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT,
    MsrAccessKind, MsrExitInfo, VmcallArgs, VmcsField, VmcsGuestState, VmcsPlanParams,
    VmcsRunConfig, VmxCapabilities, VmxExitReason, adjust_vmx_fixed_cr, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_smp::{
    VTX_SMP_AP_REPLY_VAL, VTX_SMP_AP_SIPI_VECTOR, VTX_SMP_BSP_MAILBOX_VAL, VTX_SMP_MAILBOX_GPA,
    VTX_SMP_RAM_BYTES, VTX_SMP_VMCALL_REPORT, VtxSmpCoordinator, VtxSmpSnapshot, VtxVcpuRunState,
    populate_vtx_smp_probe_ram, smp_probe_bsp_state,
};

use super::super::ept::{EptTable, GuestRam2M};
use super::super::vmx_ops::{
    DescriptorTableReg, InveptKind, InvvpidKind, IrqDisableGuard, VTX_PROBE_LOCK, VmxRegion,
    VtxGuestRegs, allocate_vpid, capture_host_state, invept, invvpid, load_gdtr, load_idtr, probe,
    read_cr0, read_cr4, read_gdtr, read_idtr, release_vpid_after_invvpid, vmclear, vmptrld, vmread,
    vmwrite, vmxoff, vmxon, vtx_enter_guest, write_cr0, write_cr4,
};

// ============================================================================
// Live 2-vCPU Shared-EPT Intel VT-x SMP Probe (`POST /vm/vtx_smp_probe`)
// ============================================================================

struct VtxSmpSlotHw {
    apic_id: u8,
    vmcs_region: VmxRegion,
    vpid: u16,
    regs: VtxGuestRegs,
    bus: VtxDeviceBus,
    base_proc_based: u32,
    cur_proc_based: u32,
    vmcs_initialized: bool,
    launched: bool,
    permanently_halted: bool,
    exits: u32,
}

struct VtxSmpCluster {
    caps: VmxCapabilities,
    vmxon_region: VmxRegion,
    ept: EptTable,
    vcpus: [VtxSmpSlotHw; 2],
    coordinator: VtxSmpCoordinator,
    active_idx: Option<usize>,
    vmx_active: bool,
    cr_modified: bool,
    saved_cr0: u64,
    saved_cr4: u64,
    saved_gdtr: DescriptorTableReg,
    saved_idtr: DescriptorTableReg,
    vmx_cr0: u64,
    vmx_cr4: u64,
}

#[derive(Default)]
struct SmpProbeTelemetry {
    intr_exits: u32,
    vmcs_switches: u32,
    report_ipi_count: Option<u64>,
    report_ap_reply: Option<u64>,
    report_ap_echo: Option<u64>,
    vm_error: Option<u32>,
    error: Option<String>,
}

impl VtxSmpCluster {
    fn new(
        caps: VmxCapabilities,
        ept: EptTable,
        bsp_state: VmcsGuestState,
    ) -> Result<Self, String> {
        let vmxon_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let bsp_vmcs = VmxRegion::new(caps.vmcs_revision_id)?;
        let ap_vmcs = VmxRegion::new(caps.vmcs_revision_id)?;
        let bsp_vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };
        let ap_vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };

        let saved_cr0 = read_cr0();
        let saved_cr4 = read_cr4();
        let saved_gdtr = read_gdtr();
        let saved_idtr = read_idtr();
        let vmx_cr0 = adjust_vmx_fixed_cr(saved_cr0, caps.cr0_fixed0, caps.cr0_fixed1);
        let vmx_cr4 = adjust_vmx_fixed_cr(saved_cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1);

        let mut coordinator = VtxSmpCoordinator::new(2)
            .map_err(|err| format!("SMP coordinator init failed: {err:?}"))?;
        let _ = coordinator.set_vpid(0, bsp_vpid);
        let _ = coordinator.set_vpid(1, ap_vpid);

        let tsc_hz = cpu::tsc_hz();
        let mut cluster = Self {
            caps,
            vmxon_region,
            ept,
            vcpus: [
                VtxSmpSlotHw {
                    apic_id: 0,
                    vmcs_region: bsp_vmcs,
                    vpid: bsp_vpid,
                    regs: VtxGuestRegs::default(),
                    bus: VtxDeviceBus::new_with_apic_id(0, tsc_hz),
                    base_proc_based: 0,
                    cur_proc_based: 0,
                    vmcs_initialized: false,
                    launched: false,
                    permanently_halted: false,
                    exits: 0,
                },
                VtxSmpSlotHw {
                    apic_id: 1,
                    vmcs_region: ap_vmcs,
                    vpid: ap_vpid,
                    regs: VtxGuestRegs::default(),
                    bus: VtxDeviceBus::new_with_apic_id(1, tsc_hz),
                    base_proc_based: 0,
                    cur_proc_based: 0,
                    vmcs_initialized: false,
                    launched: false,
                    permanently_halted: false,
                    exits: 0,
                },
            ],
            coordinator,
            active_idx: None,
            vmx_active: false,
            cr_modified: false,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
            vmx_cr0,
            vmx_cr4,
        };

        unsafe {
            write_cr0(vmx_cr0);
            write_cr4(vmx_cr4);
        }
        cluster.cr_modified = true;

        unsafe { vmxon(cluster.vmxon_region.phys_addr()) }
            .map_err(|err| format!("SMP VMXON failed: {err:?}"))?;
        cluster.vmx_active = true;

        cluster.program_vcpu_vmcs(0, bsp_state)?;

        if caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, cluster.ept.eptp()) }
                .map_err(|err| format!("SMP INVEPT(single) failed: {err:?}"))?;
        } else if caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("SMP INVEPT(all) failed: {err:?}"))?;
        }

        Ok(cluster)
    }

    fn program_vcpu_vmcs(&mut self, idx: usize, guest: VmcsGuestState) -> Result<(), String> {
        let host = capture_host_state(
            self.vmx_cr0,
            self.vmx_cr4,
            &self.saved_gdtr,
            &self.saved_idtr,
        )?;
        let requested_vpid = self.vcpus[idx].vpid;
        let run_cfg = VmcsRunConfig::build(
            &self.caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: self.ept.eptp(),
                requested_vpid,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: host.cr0,
                host_cr4: host.cr4,
                guest_cr0: guest.cr0,
                guest_cr4: guest.cr4,
            },
            host,
            guest,
        )
        .map_err(|err| format!("SMP vCPU {idx} VMCS validation failed: {err:?}"))?;

        let writes = run_cfg.field_writes();
        let vmcs_pa = self.vcpus[idx].vmcs_region.phys_addr();
        unsafe { vmclear(vmcs_pa) }
            .map_err(|err| format!("SMP vCPU {idx} VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(vmcs_pa) }
            .map_err(|err| format!("SMP vCPU {idx} VMPTRLD failed: {err:?}"))?;
        self.active_idx = Some(idx);

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("SMP vCPU {idx} VMWRITE({field:?}) failed: {err:?}"))?;
        }

        let eff_vpid = run_cfg.controls.vpid;
        if eff_vpid != 0 {
            if self.caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, eff_vpid, 0) }
                    .map_err(|err| format!("SMP vCPU {idx} INVVPID(single) failed: {err:?}"))?;
            } else if self.caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("SMP vCPU {idx} INVVPID(all) failed: {err:?}"))?;
            }
        }

        self.vcpus[idx].base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        self.vcpus[idx].cur_proc_based = run_cfg.controls.proc_based;
        self.vcpus[idx].vmcs_initialized = true;
        self.vcpus[idx].launched = false;
        Ok(())
    }

    fn select_vmcs(&mut self, idx: usize) -> Result<bool, String> {
        if self.active_idx == Some(idx) {
            return Ok(false);
        }
        let pa = self.vcpus[idx].vmcs_region.phys_addr();
        unsafe { vmptrld(pa) }.map_err(|err| format!("SMP VMPTRLD(vcpu={idx}) failed: {err:?}"))?;
        self.active_idx = Some(idx);
        Ok(true)
    }

    fn ept_translate_gpa(&self, gpa: u64) -> Option<u64> {
        let (entry, size) = self.ept.lookup_leaf(gpa)?;
        Some(match size {
            EptPageSize::Page2M => (entry & EPT_ADDR_MASK_2M) | (gpa & (PAGE_2M - 1)),
            EptPageSize::Page4K => (entry & EPT_ADDR_MASK_4K) | (gpa & (PAGE_4K - 1)),
        })
    }

    fn read_guest_gpa_u64(&self, gpa: u64) -> Option<u64> {
        if (gpa & (PAGE_4K - 1)) > (PAGE_4K - 8) {
            return None;
        }
        let hpa = self.ept_translate_gpa(gpa)?;
        Some(unsafe { (hpa as *const u64).read_unaligned() })
    }

    fn translate_guest_gva_to_gpa(&self, cr3: u64, gva: u64) -> Option<u64> {
        let pml4_pa = cr3 & EPT_ADDR_MASK_4K;
        let pml4e = self.read_guest_gpa_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & EPT_ADDR_MASK_4K;
        let pdpte = self.read_guest_gpa_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & (1 << 7)) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & EPT_ADDR_MASK_4K;
        let pde = self.read_guest_gpa_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & EPT_ADDR_MASK_2M) | (gva & (PAGE_2M - 1)));
        }
        let pt_pa = pde & EPT_ADDR_MASK_4K;
        let pte = self.read_guest_gpa_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & EPT_ADDR_MASK_4K) | (gva & (PAGE_4K - 1)))
    }

    fn read_guest_insn_bytes(&self, cr3: u64, guest_rip: u64, out: &mut [u8; 15]) -> usize {
        let mut count = 0usize;
        while count < out.len() {
            let gva = guest_rip.wrapping_add(count as u64);
            let Some(gpa) = self.translate_guest_gva_to_gpa(cr3, gva) else {
                break;
            };
            let Some(hpa) = self.ept_translate_gpa(gpa) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (out.len() - count).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, out.as_mut_ptr().add(count), take);
            }
            count += take;
        }
        count
    }

    fn prepare_vcpu_irq(&mut self, idx: usize) -> Result<bool, String> {
        let apic_id = self.vcpus[idx].apic_id;
        let Some(slot) = self.coordinator.vcpu_mut(apic_id) else {
            return Ok(false);
        };
        let set_win =
            |vcpu: &mut VtxSmpSlotHw, caps: &VmxCapabilities, bits: u32| -> Result<(), String> {
                let desired = vcpu.base_proc_based | (bits & caps.procbased.allowed_1);
                if desired != vcpu.cur_proc_based {
                    unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, desired as u64) }
                        .map_err(|err| format!("SMP VMWRITE(ProcBased) failed: {err:?}"))?;
                    vcpu.cur_proc_based = desired;
                }
                Ok(())
            };
        if !slot.injector.has_pending() {
            set_win(&mut self.vcpus[idx], &self.caps, 0)?;
            return Ok(false);
        }
        let state = GuestIrqWindowState {
            guest_rflags: unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2),
            interruptibility_state: unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                .unwrap_or(0) as u32,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match slot.injector.next_action(state) {
            IrqInjectAction::None => {
                set_win(&mut self.vcpus[idx], &self.caps, 0)?;
                Ok(false)
            }
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, info.encode() as u64) }
                    .map_err(|err| format!("SMP VMWRITE(VmEntryIntrInfo) failed: {err:?}"))?;
                self.vcpus[idx].bus.note_injected_vector(info.vector);
                if state.activity_state == 1 {
                    let _ = unsafe { vmwrite(VmcsField::GuestActivityState, 0) };
                }
                set_win(&mut self.vcpus[idx], &self.caps, more_pending_window_bits)?;
                Ok(true)
            }
            IrqInjectAction::RequestInterruptWindow => {
                set_win(
                    &mut self.vcpus[idx],
                    &self.caps,
                    PROC_INTERRUPT_WINDOW_EXITING,
                )?;
                Ok(false)
            }
            IrqInjectAction::RequestNmiWindow => {
                set_win(&mut self.vcpus[idx], &self.caps, PROC_NMI_WINDOW_EXITING)?;
                Ok(false)
            }
        }
    }

    fn run_smp_probe_loop(&mut self, max_total_exits: u32) -> SmpProbeTelemetry {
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

impl Drop for VtxSmpCluster {
    fn drop(&mut self) {
        for slot in &mut self.vcpus {
            if self.vmx_active && slot.vpid != 0 {
                if self.caps.invvpid_single_context {
                    let _ = unsafe { invvpid(InvvpidKind::SingleContext, slot.vpid, 0) };
                } else if self.caps.invvpid_all_context {
                    let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
                }
            }
            if slot.vpid != 0 {
                release_vpid_after_invvpid(slot.vpid);
                slot.vpid = 0;
            }
            if slot.vmcs_initialized {
                let _ = unsafe { vmclear(slot.vmcs_region.phys_addr()) };
                slot.vmcs_initialized = false;
            }
        }
        if self.vmx_active {
            let _ = unsafe { vmxoff() };
            self.vmx_active = false;
        }
        if self.cr_modified {
            unsafe {
                load_gdtr(&self.saved_gdtr);
                load_idtr(&self.saved_idtr);
                write_cr4(self.saved_cr4);
                write_cr0(self.saved_cr0);
            }
            self.cr_modified = false;
        }
    }
}

/// Runs the live 2-vCPU shared-EPT Intel VT-x SMP probe (`POST /vm/vtx_smp_probe`), proving
/// LAPIC `INIT`/`SIPI(0x08)` Unrestricted-Guest AP bring-up, 16-bit -> 64-bit trampoline,
/// shared-EPT mailbox exchange, bidirectional fixed-vector IPI `0x61` delivery + EOI, and
/// `CRNVTXM1` cluster snapshot CRC32 round-trip.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_smp_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_smp_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_smp_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return ("500 Internal Server Error", format_smp_probe_err(true, err));
        }
    };
    if let Err(err) = populate_vtx_smp_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_smp_probe_err(true, format!("populate SMP probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_SMP_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_smp_probe_err(true, format!("SMP EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return ("500 Internal Server Error", format_smp_probe_err(true, err));
        }
    };
    let bsp_state = match smp_probe_bsp_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_smp_probe_err(true, format!("SMP BSP guest state failed: {err:?}")),
            );
        }
    };

    let (
        t,
        bsp_vpid,
        ap_vpid,
        bsp_exits,
        ap_exits,
        bsp_halted,
        ap_halted,
        bsp_eois,
        ap_sipi_vec,
        ap_startup_gpa,
        captured_snap,
    ) = {
        let mut cluster = match VtxSmpCluster::new(caps, ept, bsp_state) {
            Ok(c) => c,
            Err(err) => {
                return ("500 Internal Server Error", format_smp_probe_err(true, err));
            }
        };
        let t = cluster.run_smp_probe_loop(256);
        let snap = cluster.coordinator.capture_snapshot();
        let ap_slot = cluster.coordinator.vcpu(1);
        (
            t,
            cluster.vcpus[0].vpid,
            cluster.vcpus[1].vpid,
            cluster.vcpus[0].exits,
            cluster.vcpus[1].exits,
            cluster.vcpus[0].permanently_halted,
            cluster.vcpus[1].permanently_halted,
            cluster.vcpus[0].bus.stats().lapic_eois,
            ap_slot.and_then(|s| s.startup_vector),
            ap_slot.and_then(|s| s.startup_gpa),
            snap,
        )
        // `cluster` drops here, cleanly executing `invvpid` + `vmclear` for both VMCSs -> `vmxoff`.
    };

    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_err) = match VtxSmpSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored = VtxSmpCoordinator::new(1).unwrap_or_else(|_| {
                VtxSmpCoordinator::new(1).expect("1-vCPU coordinator always valid")
            });
            match restored.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXM1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXM1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_mb_u64 = |off: usize| -> u64 {
        let base = (VTX_SMP_MAILBOX_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let bsp_mailbox = read_mb_u64(0x00);
    let ap_echo = read_mb_u64(0x08);
    let ap_reply = read_mb_u64(0x10);
    let bsp_ipi_count = read_mb_u64(0x18);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let mailbox_ok = bsp_mailbox == VTX_SMP_BSP_MAILBOX_VAL
        && ap_echo == VTX_SMP_BSP_MAILBOX_VAL
        && ap_reply == VTX_SMP_AP_REPLY_VAL
        && t.report_ap_echo == Some(VTX_SMP_BSP_MAILBOX_VAL)
        && t.report_ap_reply == Some(VTX_SMP_AP_REPLY_VAL);
    let smp_ok = bsp_ipi_count == 1
        && t.report_ipi_count == Some(1)
        && bsp_eois >= 1
        && ap_sipi_vec == Some(VTX_SMP_AP_SIPI_VECTOR)
        && ap_startup_gpa == Some(u64::from(VTX_SMP_AP_SIPI_VECTOR) << 12)
        && bsp_halted
        && ap_halted
        && (bsp_vpid == 0 || bsp_vpid != ap_vpid);
    let ok = t.error.is_none() && snap_err.is_none() && snap_crc_ok && mailbox_ok && smp_ok;

    let error: Option<String> = t.error.or(snap_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "SMP probe mismatch: mailbox_ok={mailbox_ok} smp_ok={smp_ok} crc={snap_crc_ok} bsp_halted={bsp_halted} ap_halted={ap_halted} ap_reply={ap_reply:#x} ipis={bsp_ipi_count} eois={bsp_eois}"
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "bsp_vpid": bsp_vpid,
        "ap_vpid": ap_vpid,
        "bsp_exits": bsp_exits,
        "ap_exits": ap_exits,
        "vmcs_switches": t.vmcs_switches,
        "intr_exits": t.intr_exits,
        "bsp_mailbox": bsp_mailbox,
        "ap_echo": ap_echo,
        "ap_reply": ap_reply,
        "bsp_ipi_count": bsp_ipi_count,
        "bsp_eois": bsp_eois,
        "ap_sipi_vector": ap_sipi_vec,
        "ap_startup_gpa": ap_startup_gpa,
        "bsp_halted": bsp_halted,
        "ap_halted": ap_halted,
        "smp_snapshot_bytes": encoded_snap.len(),
        "smp_snapshot_crc_ok": snap_crc_ok,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_smp_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "bsp_mailbox": 0,
        "ap_echo": 0,
        "ap_reply": 0,
        "bsp_ipi_count": 0,
        "bsp_eois": 0,
        "bsp_halted": false,
        "ap_halted": false,
        "smp_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}
