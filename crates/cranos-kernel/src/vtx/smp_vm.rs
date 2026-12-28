use crate::sync::SpinMutex;
use crate::{cpu, idt, mem};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, EFER_LMA, EFER_LME, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EptMemoryType, EptPageSize,
    EptPermissions, EptPlan, EptRangeRequest, EptSpan, EptViolationInfo, IoAccessSize, IoDirection,
    IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR, MSR_IA32_EFER, MSR_IA32_FMASK,
    MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR,
    MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_SYSENTER_CS, MSR_IA32_SYSENTER_EIP,
    MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC, MSR_IA32_VMX_MISC, MsrAccessKind, MsrExitInfo,
    PIN_VMX_PREEMPTION_TIMER, PROC_PAUSE_EXITING, VTX_LINUX_MAX_RAM_BYTES, VTX_LINUX_MIN_RAM_BYTES,
    VmcallArgs, VmcsField, VmcsGuestState, VmcsPlanParams, VmcsRunConfig, VmxCapabilities,
    VmxExitReason, VtxLinuxBootPlan, adjust_vmx_fixed_cr, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_pci_smp_linux::{
    IOAPIC_IDX_REDTBL_BASE, IOAPIC_REG_IOREGSEL, IOAPIC_REG_IOWIN, VTX_BALLOON_GSI,
    VTX_BALLOON_MMIO_GPA, VTX_BALLOON_QUEUE_DEFLATE, VTX_BALLOON_QUEUE_INFLATE,
    VTX_IOAPIC_MMIO_BASE, VTX_PCI_MSI_CAP_OFF, VTX_PCI_MSIX_CAP_OFF, VTX_PCIE_ECAM_BASE,
    VTX_PSB_BANNER, VTX_PSB_VMCALL_SMP_DONE, VtxPciEcam, VtxPciSmpBalloonSummary, VtxVirtioBalloon,
    VtxVirtioBalloonSnapshot, VtxVirtualIoapic, build_vtx_pci_smp_initramfs,
    verify_vtx_acpi_tables,
};
use cranos_runtime::vtx_smp::{
    VTX_SMP_AP_REPLY_VAL, VTX_SMP_AP_SIPI_VECTOR, VTX_SMP_BSP_MAILBOX_VAL, VTX_SMP_MAILBOX_GPA,
    VTX_SMP_RAM_BYTES, VTX_SMP_VMCALL_REPORT, VtxSmpCoordinator, VtxSmpSnapshot, VtxVcpuRunState,
    populate_vtx_smp_probe_ram, smp_probe_bsp_state,
};
use cranos_runtime::vtx_smp_huge::{
    VTX_LAPIC_MMIO_BASE, VTX_SH_EXPECTED_ATOMIC_TOTAL, VTX_SH_IPI_ROUNDS, VTX_SH_MAILBOX_GPA,
    VTX_SH_RAM_BYTES, VTX_SH_VMCALL_DONE, VtxEptHugepageStats, VtxSmpGuest, VtxSmpHugeProbeSummary,
    VtxVirtualLapic, populate_vtx_smp_huge_ram, smp_huge_bsp_guest_state,
};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};
use cranos_runtime::vtx_virtio_dual_os::VtxVirtioModernBus;
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_CLONE_B_ID, VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_VMCALL_DONE,
    VTX_ZYGOTE_VMCALL_READY, VtxZygoteCloneOutcome, VtxZygoteIsolationVerdict, VtxZygoteSnapshot,
    build_vtx_zygote_initramfs,
};

use super::ept::{
    EptTable, GuestRam2M, GuestRamBacking, SparseVmFramesGuard, VmArenaGuard,
    populate_linux_plan_into_sparse,
};
use super::vcpu::{VtxVcpu, filter_linux_cpuid};
use super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, DescriptorTableReg, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard,
    InveptKind, InvvpidKind, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS,
    VTX_LINUX_MAX_WALL_NS, VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, VmxRegion, VmxRootGuard,
    VtxGuestRegs, ZygoteStageConfig, allocate_vpid, capture_host_state, current_lapic_id,
    ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx, format_vtx_probe_err_fields,
    invept, invvpid, load_gdtr, load_idtr, merge_json_object, probe, read_cr0, read_cr4, read_gdtr,
    read_idtr, release_vpid_after_invvpid, vmclear, vmptrld, vmread, vmwrite, vmxoff, vmxon,
    vtx_enter_guest, write_cr0, write_cr4,
};
use super::zygote::read_arena_u64;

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
// ============================================================================
// Simultaneous Multi-Core AP SMP + 2 MiB EPT Hugepage Lazy CoW Proof (`POST /vm/vtx_smp_huge_probe`)
// ============================================================================

pub(super) struct ParallelSmpCoreVcpu {
    pub(super) caps: VmxCapabilities,
    pub(super) root: VmxRootGuard,
    pub(super) vmcs_region: VmxRegion,
    pub(super) shared_eptp: u64,
    pub(super) shared_ram_hpa: u64,
    pub(super) shared_ram_bytes: usize,
    pub(super) vpid: u16,
    pub(super) regs: VtxGuestRegs,
    pub(super) base_proc_based: u32,
    pub(super) cur_proc_based: u32,
    pub(super) preempt_ticks: u64,
    pub(super) vmcs_loaded: bool,
    pub(super) launched: bool,
}

impl ParallelSmpCoreVcpu {
    pub(super) fn enter_root(
        caps: VmxCapabilities,
        shared_eptp: u64,
        shared_ram_hpa: u64,
        shared_ram_bytes: usize,
    ) -> Result<Self, String> {
        let root = VmxRootGuard::enter(caps)?;
        let vmcs_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };
        Ok(Self {
            caps,
            root,
            vmcs_region,
            shared_eptp,
            shared_ram_hpa,
            shared_ram_bytes,
            vpid,
            regs: VtxGuestRegs::default(),
            base_proc_based: 0,
            cur_proc_based: 0,
            preempt_ticks: 0,
            vmcs_loaded: false,
            launched: false,
        })
    }

    pub(super) fn load_guest(&mut self, guest: VmcsGuestState) -> Result<(), String> {
        let host = capture_host_state(
            self.root.vmx_cr0,
            self.root.vmx_cr4,
            &self.root.saved_gdtr,
            &self.root.saved_idtr,
        )?;
        let run_cfg = VmcsRunConfig::build(
            &self.caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: self.shared_eptp,
                requested_vpid: self.vpid,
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
        .map_err(|err| format!("parallel SMP VMCS build failed: {err:?}"))?;

        let writes = run_cfg.field_writes();
        let eff_vpid = run_cfg.controls.vpid;
        if eff_vpid == 0 && self.vpid != 0 {
            release_vpid_after_invvpid(self.vpid);
            self.vpid = 0;
        }
        unsafe { vmclear(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("parallel SMP VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("parallel SMP VMPTRLD failed: {err:?}"))?;
        self.vmcs_loaded = true;
        self.launched = false;

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("parallel SMP VMWRITE({field:?}) failed: {err:?}"))?;
        }

        self.base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        self.cur_proc_based = run_cfg.controls.proc_based;

        // Enable a short ~50 us VMX preemption timer so cross-core IPIs inject promptly even if
        // this vCPU is running a tight `lock xadd` or `pause` loop on its physical core.
        if self.caps.pinbased.allows_one(PIN_VMX_PREEMPTION_TIMER) {
            let misc = idt::safe_rdmsr_local(MSR_IA32_VMX_MISC).unwrap_or(5);
            let rate = (misc & 0x1F) as u32;
            let tsc_per_50us = (cpu::tsc_hz() / 20_000).max(50_000);
            let ticks = (tsc_per_50us >> rate).clamp(512, 0x0FFF_FFFF);
            let pin = unsafe { vmread(VmcsField::PinBasedVmExecControls) }
                .map_err(|err| format!("parallel SMP VMREAD(PinBased) failed: {err:?}"))?;
            let new_pin = pin | u64::from(PIN_VMX_PREEMPTION_TIMER);
            unsafe {
                vmwrite(VmcsField::PinBasedVmExecControls, new_pin)
                    .map_err(|err| format!("parallel SMP VMWRITE(PinBased) failed: {err:?}"))?;
                vmwrite(VmcsField::VmxPreemptionTimerValue, ticks)
                    .map_err(|err| format!("parallel SMP VMWRITE(PreemptTimer) failed: {err:?}"))?;
            }
            self.preempt_ticks = ticks;
            if self.caps.procbased.allows_zero(PROC_PAUSE_EXITING) {
                self.base_proc_based &= !PROC_PAUSE_EXITING;
                self.set_window_bits(0)?;
            }
        }

        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.shared_eptp) }
                .map_err(|err| format!("parallel SMP INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("parallel SMP INVEPT(all) failed: {err:?}"))?;
        }
        if self.vpid != 0 {
            if self.caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) }
                    .map_err(|err| format!("parallel SMP INVVPID(single) failed: {err:?}"))?;
            } else if self.caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("parallel SMP INVVPID(all) failed: {err:?}"))?;
            }
        }
        Ok(())
    }

    pub(super) fn set_window_bits(&mut self, bits: u32) -> Result<(), String> {
        let allowed_bits = bits & self.caps.procbased.allowed_1;
        let desired = self.base_proc_based | allowed_bits;
        if desired != self.cur_proc_based {
            unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, u64::from(desired)) }
                .map_err(|err| format!("parallel SMP VMWRITE(ProcBased) failed: {err:?}"))?;
            self.cur_proc_based = desired;
        }
        Ok(())
    }

    pub(super) fn read_shared_ram_insn(&self, rip: u64, dst: &mut [u8; 15]) -> usize {
        if rip >= self.shared_ram_bytes as u64 {
            return 0;
        }
        let avail = (self.shared_ram_bytes - rip as usize).min(dst.len());
        unsafe {
            core::ptr::copy_nonoverlapping(
                (self.shared_ram_hpa + rip) as *const u8,
                dst.as_mut_ptr(),
                avail,
            );
        }
        avail
    }

    pub(super) fn run_until_done(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        self.run_until_done_with_vmod(apic_id, smp, None, VTX_SH_VMCALL_DONE, abort)
    }

    pub(super) fn run_until_done_with_vmod(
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
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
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
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = self.read_shared_ram_insn(guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                        )
                    })?;
                    if VtxVirtualLapic::contains_gpa(gpa) {
                        let off = gpa - VTX_LAPIC_MMIO_BASE;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let _ = smp.lock().mmio_write(apic_id, off, written);
                        } else {
                            let val = u64::from(smp.lock().mmio_read(apic_id, off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else if let Some(bus_lock) = vmod_bus {
                        let ram_hpa = self.shared_ram_hpa;
                        let ram_len = self.shared_ram_bytes;
                        let mut read_gpa = |g: u64, dst: &mut [u8]| -> bool {
                            let s = g as usize;
                            if s.checked_add(dst.len()).is_none_or(|e| e > ram_len) {
                                return false;
                            }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    (ram_hpa + g) as *const u8,
                                    dst.as_mut_ptr(),
                                    dst.len(),
                                );
                            }
                            true
                        };
                        let mut write_gpa = |g: u64, src: &[u8]| -> bool {
                            let s = g as usize;
                            if s.checked_add(src.len()).is_none_or(|e| e > ram_len) {
                                return false;
                            }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    (ram_hpa + g) as *mut u8,
                                    src.len(),
                                );
                            }
                            true
                        };
                        let mut bus = bus_lock.lock();
                        if !bus.contains_gpa(gpa) {
                            return Err(format!(
                                "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                            ));
                        }
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let delivs = bus.mmio_write(
                                gpa,
                                access.width.bytes(),
                                written,
                                true,
                                &mut read_gpa,
                                &mut write_gpa,
                            );
                            drop(bus);
                            for deliv in delivs.into_iter().flatten() {
                                if let Some(target) = smp.lock().vcpu_mut(deliv.dest_apic_id) {
                                    target.lapic.latch_vector(deliv.vector);
                                }
                            }
                        } else {
                            let val = u64::from(bus.mmio_read(gpa));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        return Err(format!(
                            "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before DONE VMCALL at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                        // HLT retires any preceding STI shadow so the wake vector injects cleanly.
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_vec.is_some() {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    loop {
                        if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_vec = Some(vec);
                            break;
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("vCPU {apic_id} aborted during HLT wait"));
                        }
                        if cpu::now_nanos().saturating_sub(wait_t0) > 3_000_000_000 {
                            return Err(format!(
                                "vCPU {apic_id} timed out waiting in HLT for cross-vCPU IPI"
                            ));
                        }
                        core::hint::spin_loop();
                    }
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

impl Drop for ParallelSmpCoreVcpu {
    fn drop(&mut self) {
        if self.vmcs_loaded {
            if self.vpid != 0 {
                if self.caps.invvpid_single_context {
                    let _ = unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) };
                } else if self.caps.invvpid_all_context {
                    let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
                }
            }
            let _ = unsafe { vmclear(self.vmcs_region.phys_addr()) };
            self.vmcs_loaded = false;
        }
        release_vpid_after_invvpid(self.vpid);
        self.vpid = 0;
    }
}

pub(super) struct ParallelSmpWorkerOutcome {
    pub(super) host_apic_id: u32,
    pub(super) vpid: u16,
    pub(super) exits: u32,
    pub(super) done_args: Option<VmcallArgs>,
    pub(super) error: Option<String>,
}

/// Runs the live Phase 14 Intel VT-x simultaneous multi-core AP SMP + 2 MiB EPT hugepage lazy CoW
/// proof (`POST /vm/vtx_smp_huge_probe`):
/// - **Part 1 (Simultaneous Dual-Core Shared-EPT SMP)**: maps 2 MiB shared guest RAM via ONE 2 MiB
///   EPT hugepage and executes vCPU 0 (BSP) and vCPU 1 (AP) simultaneously on two distinct physical
///   Intel cores (`vcpu0_host_apic != vcpu1_host_apic`) sharing the same `EPTP`:
///   - Real-mode `INIT -> SIPI(0x08) -> SIPI(0x08)` AP bring-up (proving real-mode trampoline +
///     duplicate-SIPI ignore once Running),
///   - Concurrent hardware `lock xadd` atomics across physical cores (`1000 + 1000 = 2000`),
///   - 4-round bidirectional Fixed IPI ping-pong (`0x60 <-> 0x61`) via `VtxVirtualLapic` +
///     `VM_ENTRY_INTR_INFO_FIELD` + EOI, plus `CRNVTXH1` snapshot CRC verification.
/// - **Part 2 (2 MiB EPT Hugepages + Lazy 2 MiB -> 4 KiB CoW Split on Real Linux 6.18.65)**:
///   - Cold-boots Linux 6.18.65 on `64` × 2 MiB EPT hugepages (`table_pages_4k == 3`, 512× fewer
///     leaves than 4 KiB-only), checkpoints Ring-3, forks Clone A and Clone B with read-only 2 MiB
///     EPT hugepages (`huge_2m_pages_before_cow == 64`), and verifies lazy 2 MiB -> 4 KiB splitting
///     (`lazy_splits > 0`, `cow_4k_pages > lazy_splits`, `untouched_huge_2m > 0`), strict clone
///     isolation, and **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_smp_huge_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_smp_huge_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_smp_huge_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_smp_huge_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_smp_huge_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for simultaneous SMP VT-x (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    // ========================================================================
    // Part 1: Simultaneous 2-vCPU Shared-EPT SMP on Two Distinct Physical Cores
    // ========================================================================
    let mut smp_arena = match VmArenaGuard::acquire(VTX_SH_RAM_BYTES) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_smp_huge_ram(smp_arena.as_mut_slice()) {
        drop(smp_arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("populate SMP RAM failed: {err:?}")),
        );
    }
    let smp_ram_hpa = smp_arena.phys_addr();
    let smp_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: smp_ram_hpa,
            size: VTX_SH_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("build shared SMP EPT plan: {err:?}")),
            );
        }
    };
    let smp_ept = match EptTable::from_plan(&caps, &smp_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let shared_eptp = smp_ept.eptp();
    let bsp_guest_state = match smp_huge_bsp_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            drop(smp_ept);
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("invalid SMP BSP VMCS state: {err:?}")),
            );
        }
    };
    let smp_guest = match VtxSmpGuest::new(2) {
        Ok(g) => SpinMutex::new(g),
        Err(err) => {
            drop(smp_ept);
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("VtxSmpGuest init failed: {err:?}")),
            );
        }
    };

    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let smp_outcomes: [SpinMutex<Option<ParallelSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *smp_outcomes[vcpu_idx].lock() = Some(ParallelSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu =
            match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, smp_ram_hpa, VTX_SH_RAM_BYTES)
            {
                Ok(v) => v,
                Err(err) => {
                    fail(format!("vCPU {vcpu_idx} VMXON failed: {err}"));
                    return;
                }
            };

        // Atomic rendezvous: BOTH physical Intel cores are inside VMX root sharing ONE EPT!
        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("vCPU {vcpu_idx} VMX rendezvous timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        } else {
            // Wait for vCPU 0 to deliver INIT + SIPI(0x08) via VtxVirtualLapic ICR!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 3_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("vCPU 1 timed out waiting for INIT+SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("AP SIPI guest state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_until_done(vcpu_idx as u8, &smp_guest, &abort_smp);
        drop(core_vcpu);
        match res {
            Ok((exits, args)) => {
                *smp_outcomes[vcpu_idx].lock() = Some(ParallelSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: Some(args),
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let smp_wall_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let shared_atomic_counter = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA).unwrap_or(0);
    let vcpu0_ipi_rx = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x10).unwrap_or(0);
    let vcpu1_ipi_rx = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x18).unwrap_or(0);
    let ap_realmode_magic =
        read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x30).unwrap_or(0) as u32;
    let smp_ept_stats = smp_ept.hugepage_stats(VTX_SH_RAM_BYTES as u64, 0);
    drop(smp_ept);
    drop(smp_arena);

    let (
        smp_snapshot_bytes,
        smp_snapshot_crc_ok,
        init_sipi_booted,
        sipi_ignored_count,
        eoi_0,
        eoi_1,
    ) = {
        let g = smp_guest.lock();
        let blob = g.encode_snapshot();
        let crc_ok = VtxSmpGuest::decode_snapshot(&blob).is_ok_and(|dec| dec == *g);
        let ap = g.vcpu(1);
        let bsp = g.vcpu(0);
        (
            blob.len(),
            crc_ok,
            ap.is_some_and(|v| v.init_count >= 1 && v.sipi_accepted_count == 1),
            ap.map_or(0, |v| v.sipi_ignored_count),
            bsp.map_or(0, |v| v.lapic.eoi_count()),
            ap.map_or(0, |v| v.lapic.eoi_count()),
        )
    };

    let Some(res0) = smp_outcomes[0].lock().take() else {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("SMP vCPU 0 produced no outcome")),
        );
    };
    let Some(res1) = smp_outcomes[1].lock().take() else {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("SMP vCPU 1 produced no outcome")),
        );
    };
    if let Some(err) = res0.error {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, err),
        );
    }
    if let Some(err) = res1.error {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, err),
        );
    }

    // ========================================================================
    // Part 2: 2 MiB EPT Hugepage Linux 6.18.65 + Lazy 2 MiB -> 4 KiB CoW Fork
    // ========================================================================
    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_smp_huge_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_smp_huge_probe_err(true, format!("invalid Linux boot plan: {err:?}")),
            );
        }
    };
    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_smp_huge_probe_err(true, format!("populate Linux RAM failed: {err:?}")),
        );
    }
    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let base_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("base 2M EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &base_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let base_huge_stats = base_ept.hugepage_stats(base_ram_bytes as u64, 0);

    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let mut base_bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    let mut base_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_zygote_stage(
        &mut base_bus,
        &mut base_blk,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        ZygoteStageConfig {
            stop_vmcall: VTX_ZYGOTE_VMCALL_READY,
            allow_cow: false,
            max_exits: 200_000,
        },
    );
    let boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("Linux hugepage base boot failed: {err}")),
        );
    }
    let Some(ready_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("Linux base missed READY VMCALL")),
        );
    };
    let buf_va = ready_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(buf_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, buf_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("translate VA {buf_va:#x} failed")),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_bus.capture_snapshot().encode(),
        pic_uart_ext: base_bus.pic_uart_extended_state(),
        virtio_blk_blob: base_blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.into_vec(),
        checkpoint_buf_va: buf_va,
        checkpoint_buf_gpa: buf_gpa,
        checkpoint_sentinel: VTX_ZYGOTE_SENTINEL,
        checkpoint_cpl: boot_stage.vmcall_cpl,
    };
    let decoded_parts = match zygote_snap.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("zygote validate failed: {err:?}")),
            );
        }
    };
    let base_sentinel_initial = read_arena_u64(&arena, buf_gpa).unwrap_or(0);

    // Helper closure running one 2 MiB EPT hugepage lazy-CoW Linux Ring-3 clone.
    let run_huge_cow_clone = |clone_id: u32| -> Result<
        (
            u64,
            VtxEptHugepageStats,
            VtxEptHugepageStats,
            VtxZygoteCloneOutcome,
        ),
        String,
    > {
        let t0 = cpu::now_nanos();
        let mut vcpu =
            VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, base_ram_hpa, base_ram_bytes)?;
        vcpu.enable_linux_preemption_timer()?;
        let stats_before = vcpu.ept.hugepage_stats(base_ram_bytes as u64, 0);
        vcpu.regs.rax = u64::from(clone_id);

        let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
        bus.restore_snapshot(&decoded_parts.device_bus)
            .map_err(|err| format!("clone bus restore: {err:?}"))?;
        bus.restore_pic_uart_extended_state(zygote_snap.pic_uart_ext);
        let mut blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        blk.restore_snapshot(&decoded_parts.virtio_blk)
            .map_err(|err| format!("clone blk restore: {err:?}"))?;
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        syscall_msrs.import_guest(zygote_snap.syscall_msrs);
        let mut shadow_msrs = ShadowMsrMap::from_slice(&zygote_snap.shadow_msrs);

        let stage = vcpu.run_linux_zygote_stage(
            &mut bus,
            &mut blk,
            &mut syscall_msrs,
            &mut shadow_msrs,
            ZygoteStageConfig {
                stop_vmcall: VTX_ZYGOTE_VMCALL_DONE,
                allow_cow: true,
                max_exits: 50_000,
            },
        );
        let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
        let stats_after = vcpu
            .ept
            .hugepage_stats(base_ram_bytes as u64, vcpu.cow_pages.len());
        let vpid = vcpu.vpid();
        drop(vcpu);
        if let Some(err) = stage.error {
            return Err(format!("clone {clone_id:#x} failed: {err}"));
        }
        let args = stage
            .vmcall_args
            .ok_or_else(|| format!("clone {clone_id:#x} missed DONE VMCALL"))?;
        let outcome = VtxZygoteCloneOutcome {
            clone_id,
            vpid,
            resume_us: elapsed_us,
            exits: stage.exits,
            cow_pages: stats_after.cow_4k_pages,
            reported_clone_id: args.arg0,
            reported_mutated: args.arg1,
            observed_before: args.arg2,
            done_cpl: stage.vmcall_cpl,
            serial_out: String::from_utf8_lossy(bus.serial_bytes()).into_owned(),
        };
        Ok((elapsed_us, stats_before, stats_after, outcome))
    };

    let (clone_a_us, a_before, a_after, out_a) = match run_huge_cow_clone(VTX_ZYGOTE_CLONE_A_ID) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_a = read_arena_u64(&arena, buf_gpa).unwrap_or(0);
    let (clone_b_us, _b_before, b_after, out_b) = match run_huge_cow_clone(VTX_ZYGOTE_CLONE_B_ID) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };

    let base_sentinel_after_b = read_arena_u64(&arena, buf_gpa).unwrap_or(0);
    let isolation = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        base_vpid,
        base_sentinel_after_a,
        base_sentinel_after_b,
        &out_a,
        &out_b,
    );
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxSmpHugeProbeSummary {
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        init_sipi_booted,
        sipi_ignored_count,
        ap_realmode_magic,
        shared_atomic_counter,
        ipi_0_to_1: vcpu1_ipi_rx,
        ipi_1_to_0: vcpu0_ipi_rx,
        smp_snapshot_crc_ok,
        huge_2m_pages_base: base_huge_stats.huge_2m_leaves,
        huge_2m_pages_before_cow: a_before.huge_2m_leaves,
        clone_a_lazy_splits_2m_to_4k: a_after.lazy_splits_2m_to_4k,
        clone_a_cow_4k_pages: a_after.cow_4k_pages,
        clone_a_huge_2m_preserved: a_after.huge_2m_leaves,
        clone_b_lazy_splits_2m_to_4k: b_after.lazy_splits_2m_to_4k,
        clone_b_cow_4k_pages: b_after.cow_4k_pages,
        clone_b_huge_2m_preserved: b_after.huge_2m_leaves,
        clones_isolated: base_sentinel_initial == VTX_ZYGOTE_SENTINEL && isolation.all_passed,
        arena_bytes_after,
    };

    let ok = summary.all_passed()
        && smp_ept_stats.huge_2m_leaves == 1
        && a_before.lazy_splits_2m_to_4k == 0
        && res0.done_args.is_some_and(|a| {
            a.arg0 == 0 && a.arg1 == VTX_SH_IPI_ROUNDS && a.arg2 == VTX_SH_EXPECTED_ATOMIC_TOTAL
        })
        && res1
            .done_args
            .is_some_and(|a| a.arg0 == 1 && a.arg1 == VTX_SH_IPI_ROUNDS);
    let error = if ok {
        None
    } else {
        Some(format!(
            "SMP+Hugepage probe assertion failed: summary={summary:?} smp_ept={smp_ept_stats:?} isolation={isolation:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "smp_wall_us": smp_wall_us,
        "smp_ept_huge_2m_leaves": smp_ept_stats.huge_2m_leaves,
        "vcpu0_host_apic": res0.host_apic_id,
        "vcpu1_host_apic": res1.host_apic_id,
        "vcpu0_vpid": res0.vpid,
        "vcpu1_vpid": res1.vpid,
        "vcpu0_exits": res0.exits,
        "vcpu1_exits": res1.exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "init_sipi_booted": init_sipi_booted,
        "sipi_ignored_count": sipi_ignored_count,
        "ap_realmode_magic": ap_realmode_magic,
        "shared_atomic_counter": shared_atomic_counter,
        "ipi_0_to_1": summary.ipi_0_to_1,
        "ipi_1_to_0": summary.ipi_1_to_0,
        "eoi_vcpu0": eoi_0,
        "eoi_vcpu1": eoi_1,
        "smp_snapshot_bytes": smp_snapshot_bytes,
        "smp_snapshot_crc_ok": smp_snapshot_crc_ok,
    });
    let extra = serde_json::json!({
        "linux_boot_us": boot_us,
        "huge_2m_pages_base": base_huge_stats.huge_2m_leaves,
        "ept_table_pages_base": base_huge_stats.table_pages_4k,
        "leaf_reduction_factor": base_huge_stats.leaf_reduction_factor(),
        "huge_2m_pages_before_cow": a_before.huge_2m_leaves,
        "clone_a_resume_us": clone_a_us,
        "clone_a_lazy_splits_2m_to_4k": a_after.lazy_splits_2m_to_4k,
        "clone_a_cow_4k_pages": a_after.cow_4k_pages,
        "clone_a_huge_2m_preserved": a_after.huge_2m_leaves,
        "clone_a_table_pages_4k": a_after.table_pages_4k,
        "clone_b_resume_us": clone_b_us,
        "clone_b_lazy_splits_2m_to_4k": b_after.lazy_splits_2m_to_4k,
        "clone_b_cow_4k_pages": b_after.cow_4k_pages,
        "clone_b_huge_2m_preserved": b_after.huge_2m_leaves,
        "clone_b_table_pages_4k": b_after.table_pages_4k,
        "clones_isolated": summary.clones_isolated,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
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

fn format_smp_huge_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "both_in_vmx_simultaneously",
            "init_sipi_booted",
            "smp_snapshot_crc_ok",
            "clones_isolated",
        ],
        &error,
    )
}

// ============================================================================
// Live 2-vCPU Linux 6.18.65 SMP + ACPI/IOAPIC/PCIe ECAM + VirtIO-Balloon Reclaim
// (`POST /vm/vtx_pci_smp_linux_probe`)
// ============================================================================

const VTX_PSB_LINUX_CHUNKS: usize = 64; // 128 MiB Linux E820 usable RAM
const VTX_PSB_BALLOON_CHUNKS: usize = 8; // 16 MiB (4,096 x 4 KiB) full-2 MiB reclaim region
const VTX_PSB_SCRATCH_CHUNKS: usize = 1; // 2 MiB scratch + 1 partial 4 KiB lazy-split page
const VTX_PSB_TOTAL_CHUNKS: usize =
    VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS + VTX_PSB_SCRATCH_CHUNKS; // 73 chunks = 146 MiB
pub(super) fn filter_linux_cpuid_smp(
    leaf: u32,
    subleaf: u32,
    apic_id: u8,
    vcpu_count: u8,
) -> (u64, u64, u64, u64) {
    let (mut eax, mut ebx, ecx, mut edx) = filter_linux_cpuid(leaf, subleaf);
    if leaf == 1 {
        ebx = (ebx & 0x0000_FFFF) | (u64::from(vcpu_count) << 16) | (u64::from(apic_id) << 24);
        edx |= (1 << 9) | (1 << 28); // APIC + HTT
    } else if leaf == 4 && (eax & 0x1F) != 0 {
        eax = (eax & 0x03FF_FFFF) | (u64::from(vcpu_count.saturating_sub(1)) << 26);
    } else if leaf == 0x8000_0008 {
        return (
            eax,
            ebx,
            (ecx & !0xFF) | u64::from(vcpu_count.saturating_sub(1)),
            edx,
        );
    }
    (eax, ebx, ecx, edx)
}

struct SmpLinuxSharedDevices {
    bus: VtxDeviceBus,
    blk: VtxVirtioBlk,
    balloon: VtxVirtioBalloon,
    ioapic: VtxVirtualIoapic,
    ecam: VtxPciEcam,
    balloon_mmio_accesses: u32,
}

pub(super) fn dispatch_pio_with_regs(
    regs: &mut VtxGuestRegs,
    bus: &mut VtxDeviceBus,
    io: IoExitInfo,
) {
    let width: u8 = match io.size {
        IoAccessSize::Byte1 => 1,
        IoAccessSize::Word2 => 2,
        IoAccessSize::Dword4 => 4,
    };
    match io.direction {
        IoDirection::Out => {
            if io.is_string {
                return;
            }
            let mask = match io.size {
                IoAccessSize::Byte1 => 0xFF,
                IoAccessSize::Word2 => 0xFFFF,
                IoAccessSize::Dword4 => 0xFFFF_FFFF,
            };
            bus.pio_out(io.port, width, (regs.rax & mask) as u32);
        }
        IoDirection::In => {
            if io.is_string {
                return;
            }
            let val = u64::from(bus.pio_in(io.port, width));
            match io.size {
                IoAccessSize::Byte1 => regs.rax = (regs.rax & !0xFF) | (val & 0xFF),
                IoAccessSize::Word2 => regs.rax = (regs.rax & !0xFFFF) | (val & 0xFFFF),
                IoAccessSize::Dword4 => regs.rax = val & 0xFFFF_FFFF,
            }
        }
    }
}

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    fn run_linux_smp_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<SmpLinuxSharedDevices>,
        smp_done: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VmcallArgs>, String), String> {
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
            if smp_done.load(Ordering::Acquire) {
                return Ok((exits, None, String::new()));
            }
            if abort.load(Ordering::Acquire) {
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

            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
            let if_enabled = (rflags & RFLAGS_IF_BIT) != 0;

            if let Some(vec) = pending_lapic_vec {
                if if_enabled && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(IntrInfo): {err:?}"))?;
                    self.set_window_bits(0)?;
                    pending_lapic_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else if apic_id == 0 {
                let win = GuestIrqWindowState {
                    guest_rflags: rflags,
                    interruptibility_state: intr_state,
                    activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0)
                        as u32,
                };
                match pic_injector.next_action(win) {
                    IrqInjectAction::None => self.set_window_bits(0)?,
                    IrqInjectAction::Inject {
                        info,
                        more_pending_window_bits,
                    } => {
                        unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info.encode())) }
                            .map_err(|err| format!("vCPU 0 VMWRITE(PIC IntrInfo): {err:?}"))?;
                        self.set_window_bits(more_pending_window_bits)?;
                    }
                    IrqInjectAction::RequestInterruptWindow => {
                        self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                    }
                    IrqInjectAction::RequestNmiWindow => {
                        self.set_window_bits(PROC_NMI_WINDOW_EXITING)?;
                    }
                }
            } else {
                self.set_window_bits(0)?;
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
                        smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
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
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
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
                                MSR_IA32_FS_BASE => {
                                    unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_GS_BASE => {
                                    unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    unsafe { vmread(VmcsField::GuestSysenterCs) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEsp) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEip) }.unwrap_or(0)
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                                MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                MSR_IA32_MISC_ENABLE => {
                                    shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0x1)
                                }
                                _ => shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0),
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            match msr_info.msr {
                                MSR_IA32_EFER => {
                                    // Preserve architectural LMA = (CR0.PG && EFER.LME) so 64-bit
                                    // secondary CPU writes to EFER never violate VM-entry checks!
                                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                                    let eff = if (cr0 & (1 << 31)) != 0 && (val & EFER_LME) != 0 {
                                        val | EFER_LMA
                                    } else {
                                        val & !EFER_LMA
                                    };
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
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
                                MSR_IA32_SYSENTER_CS => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterCs, val) };
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEsp, val) };
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEip, val) };
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star = val,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar = val,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar = val,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask = val,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base = val,
                                MSR_IA32_APIC_BASE => {}
                                _ => {
                                    shadow_msrs.insert(msr_info.msr, val);
                                }
                            }
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    if cr_num == 4 && access_type == 0 {
                        let raw_val = self.read_gpr_by_index(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    } else if cr_num == 4 && access_type == 1 {
                        let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
                        self.write_gpr_by_index(gpr, shadow);
                    } else {
                        return Err(format!(
                            "vCPU {apic_id} unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = sparse.read_gva_slice(guest_cr3, guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                        )
                    })?;
                    let width = access.width.bytes() as u8;

                    if VtxVirtualLapic::contains_gpa(gpa) {
                        let off = gpa - VTX_LAPIC_MMIO_BASE;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let _ = smp.lock().mmio_write(apic_id, off, written);
                        } else {
                            let val = u64::from(smp.lock().mmio_read(apic_id, off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        let mut d = devs.lock();
                        if d.blk.contains_gpa(gpa) {
                            let off = gpa - d.blk.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.blk.mmio_write(off, width, written);
                                let gsi = d.blk.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                                if eff.notify_queue.is_some() {
                                    let res = d.blk.process_queue(
                                        |g, dst| sparse.read_gpa(g, dst),
                                        |g, src| sparse.write_gpa(g, src),
                                    );
                                    let lvl = res.irq_level || d.blk.irq_asserted();
                                    d.bus.set_ioapic_irq(gsi, lvl);
                                }
                            } else {
                                let val = u64::from(d.blk.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.balloon.contains_gpa(gpa) {
                            d.balloon_mmio_accesses = d.balloon_mmio_accesses.saturating_add(1);
                            let off = gpa - d.balloon.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.balloon.mmio_write(off, width, written);
                                let gsi = d.balloon.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                            } else {
                                let val = u64::from(d.balloon.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if VtxVirtualIoapic::contains_gpa(gpa) {
                            let off = gpa - VTX_IOAPIC_MMIO_BASE;
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                d.ioapic.mmio_write(off, written);
                            } else {
                                let val = u64::from(d.ioapic.mmio_read(off));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.ecam.contains_gpa(gpa) {
                            let off = gpa - d.ecam.base_gpa();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                d.ecam.mmio_write(off, width, written);
                            } else {
                                let val = u64::from(d.ecam.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.bus.handles_mmio(gpa) {
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access);
                                d.bus.mmio_write(gpa, width, written);
                            } else {
                                let val = d.bus.mmio_read(gpa, width).unwrap_or(0);
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else {
                            // Gracefully ignore unmapped probe MMIO (e.g. legacy virtio slots) by returning 0!
                            if !access.is_write
                                && let Some(reg) = access.reg
                            {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                            }
                        }
                    }

                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        // Permanent HLT (e.g. panic or shutdown): break cleanly if done.
                        if smp_done.load(Ordering::Acquire) {
                            return Ok((exits, None, String::new()));
                        }
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before SMP_DONE at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_lapic_vec.is_some() || (apic_id == 0 && pic_injector.has_pending()) {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    let mut wait_last = wait_t0;
                    loop {
                        if smp_done.load(Ordering::Acquire) {
                            return Ok((exits, None, String::new()));
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("vCPU {apic_id} aborted during HLT"));
                        }
                        let t_now = cpu::now_nanos();
                        let dt = t_now.saturating_sub(wait_last);
                        if dt >= 2_000 {
                            wait_last = t_now;
                            {
                                let mut g = smp.lock();
                                if let Some(v) = g.vcpu_mut(apic_id) {
                                    let _ = v.lapic.advance_timer(dt / 10);
                                }
                                if let Some(vec) = g.pop_pending_irq(apic_id) {
                                    pending_lapic_vec = Some(vec);
                                    break;
                                }
                            }
                            if apic_id == 0 {
                                devs.lock().bus.poll_interrupts(dt, &mut pic_injector);
                                if pic_injector.has_pending() {
                                    break;
                                }
                            }
                        } else if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_lapic_vec = Some(vec);
                            break;
                        }
                        if t_now.saturating_sub(wait_t0) >= VTX_HLT_TIMER_WAIT_CAP_NS {
                            break;
                        }
                        core::hint::spin_loop();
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
                            sparse.read_gva_slice(guest_cr3, args.arg0, &mut online_buf[..len])
                        } else {
                            0
                        };
                        let online_str = String::from_utf8_lossy(&online_buf[..n]).into_owned();
                        smp_done.store(true, Ordering::Release);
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

    pub(super) fn read_gpr_by_index(&self, idx: u8) -> u64 {
        match idx {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    pub(super) fn write_gpr_by_index(&mut self, idx: u8, val: u64) {
        match idx {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }
}

struct LinuxSmpWorkerOutcome {
    host_apic_id: u32,
    vpid: u16,
    exits: u32,
    done_args: Option<VmcallArgs>,
    online_cpus: String,
    error: Option<String>,
}

/// Runs the live Phase 15 Intel VT-x end-to-end proof (`POST /vm/vtx_pci_smp_linux_probe`):
/// 1. Allocates `146 MiB` (`73` × 2 MiB sparse frames) backed by 2 MiB EPT hugepages, populates
///    Linux 6.18.65 + Intel MP 1.4 (`0x000F_0000`) + ACPI 2.0 (`0x000E_0000` RSDP/XSDT/FADT/MADT/MCFG)
///    and attaches `VtxVirtualLapic` (`0xFEE0_0000`), `VtxVirtualIoapic` (`0xFEC0_0000`),
///    `VtxPciEcam` (`0xB000_0000`), `VtxVirtioBlk` (`0xD000_1000`), and `VtxVirtioBalloon` (`0xD000_8000`).
/// 2. Boots REAL 2-vCPU Linux 6.18.65 SMP across two simultaneous physical Intel AP cores
///    (`vcpu0_host_apic != vcpu1_host_apic`) sharing ONE 2 MiB EPT root: verifies `/sys/devices/system/cpu/online == "0-1"`
///    and live Ring-3 `sched_setaffinity` + `getcpu()` migration `CPU 0 -> CPU 1 -> CPU 0` (`CRANOS_VTX_SMP_LINUX_2CPU_OK`).
/// 3. Verifies ACPI 2.0 tables in guest RAM, Virtual IOAPIC 24-pin routing & EOI, and Virtual PCIe ECAM
///    Host Bridge `00:00.0` + BAR sizing + MSI/MSI-X capabilities.
/// 4. Drives `VtxVirtioBalloon` split-virtqueue `inflateq` (`4,097` pages = 8 × 2 MiB full chunks +
///    1 partial 4 KiB lazy EPT split): unmaps GPAs in `EptTable`, returns 8 physical 2 MiB frames
///    directly to CranOS's `FramePool` (`arena_bytes_before_inflate - arena_bytes_after_inflate == 16 MiB`!),
///    verifies `CRNVTXB1` snapshot CRC32, deflates all `4,097` pages back into fresh zeroed frames,
///    verifies full writeback without corruption, and tears down cleanly to **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_pci_smp_linux_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_pci_smp_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_pci_smp_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_pci_smp_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_pci_smp_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for 2-vCPU Linux SMP (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    let initrd = build_vtx_pci_smp_initramfs();
    let tsc_khz = (cpu::tsc_hz() / 1_000).max(1_000_000);
    let cmdline_text = format!(
        "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 tsc_early_khz={tsc_khz} virtio_mmio.device=4K@0xd0001000:5 virtio_mmio.device=4K@0xd0008000:3"
    );
    let linux_ram_bytes = VTX_PSB_LINUX_CHUNKS * (PAGE_2M as usize); // 128 MiB
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        linux_ram_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_pci_smp_probe_err(true, format!("invalid 2-vCPU Linux boot plan: {err:?}")),
            );
        }
    };

    let sparse = match SparseVmFramesGuard::acquire(VTX_PSB_TOTAL_CHUNKS) {
        Ok(s) => s,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_pci_smp_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_linux_plan_into_sparse(
        &plan,
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
        &sparse,
        2,
    ) {
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, err),
        );
    }

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = match EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
    {
        Ok(p) => p,
        Err(err) => {
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("build sparse 2M EPT plan failed: {err:?}")),
            );
        }
    };
    let mut shared_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, err),
            );
        }
    };
    let shared_eptp = shared_ept.eptp();

    let bsp_guest_state = match VmcsGuestState::identity_long_mode_64(
        &caps,
        plan.pml4_gpa,
        plan.gdt_gpa,
        plan.tss_gpa,
        plan.entry_gpa,
        plan.initial_rsp,
    ) {
        Ok(s) => s,
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("invalid BSP Linux VMCS state: {err:?}")),
            );
        }
    };
    let smp_guest = match VtxSmpGuest::new(2) {
        Ok(g) => SpinMutex::new(g),
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("VtxSmpGuest init failed: {err:?}")),
            );
        }
    };
    let shared_devs = SpinMutex::new(SmpLinuxSharedDevices {
        bus: VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz()),
        blk: VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        ),
        balloon: VtxVirtioBalloon::new(
            VTX_BALLOON_MMIO_GPA,
            VTX_BALLOON_GSI,
            sparse.total_bytes(),
            linux_ram_bytes as u64,
        ),
        ioapic: VtxVirtualIoapic::new(0),
        ecam: VtxPciEcam::new_default(),
        balloon_mmio_accesses: 0,
    });

    // Stage 1: Boot REAL 2-vCPU Linux 6.18.65 SMP simultaneously on two physical Intel AP cores!
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let smp_done = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<LinuxSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                online_cpus: String::new(),
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(err) => {
                fail(format!("Linux SMP vCPU {vcpu_idx} VMXON failed: {err}"));
                return;
            }
        };

        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("Linux SMP vCPU {vcpu_idx} VMX barrier timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
            core_vcpu.regs.rsi = plan.boot_params_gpa;
        } else {
            // Wait for Linux CPU 0 to wake CPU 1 via real INIT + SIPI!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if smp_done.load(Ordering::Acquire) {
                    let vpid = core_vcpu.vpid;
                    drop(core_vcpu);
                    *outcomes[1].lock() = Some(LinuxSmpWorkerOutcome {
                        host_apic_id,
                        vpid,
                        exits: 0,
                        done_args: None,
                        online_cpus: String::new(),
                        error: Some(String::from("Linux finished without sending SIPI to CPU 1")),
                    });
                    return;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Linux SMP vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("Linux AP SIPI state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_linux_smp_vcpu(
            vcpu_idx as u8,
            2,
            &sparse,
            &smp_guest,
            &shared_devs,
            &smp_done,
            &abort_smp,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, args, online_cpus)) => {
                *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: args,
                    online_cpus,
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let linux_smp_boot_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let serial_log = {
        let d = shared_devs.lock();
        String::from_utf8_lossy(d.bus.serial_bytes()).into_owned()
    };
    let Some(res0) = outcomes[0].lock().take() else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("Linux SMP vCPU 0 produced no outcome")),
        );
    };
    let Some(res1) = outcomes[1].lock().take() else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("Linux SMP vCPU 1 produced no outcome")),
        );
    };
    if let Some(err) = res0.error {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(
                true,
                format!(
                    "vCPU 0 failed: {err}; serial_tail={:?}",
                    &serial_log[serial_log.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if let Some(err) = res1.error {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(
                true,
                format!(
                    "vCPU 1 failed: {err}; serial_tail={:?}",
                    &serial_log[serial_log.len().saturating_sub(400)..]
                ),
            ),
        );
    }

    let (done_args, online_cpus_text) = if let Some(a) = res0.done_args {
        (a, res0.online_cpus)
    } else if let Some(a) = res1.done_args {
        (a, res1.online_cpus)
    } else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("missing Linux SMP DONE VMCALL")),
        );
    };
    let observed_cpu0 = (done_args.arg1 & 0xFFFF) as u16;
    let observed_cpu1 = ((done_args.arg1 >> 16) & 0xFFFF) as u16;
    let observed_cpu_back = ((done_args.arg1 >> 32) & 0xFFFF) as u16;
    let smp_banner_seen = serial_log.contains(VTX_PSB_BANNER.trim_end());
    let linux_brought_up_2cpus = serial_log.contains("Brought up 1 node, 2 CPUs");

    // Stage 2: Verify ACPI 2.0 in guest RAM + Virtual IOAPIC + Virtual PCIe ECAM!
    let acpi_info = verify_vtx_acpi_tables(|gpa, dst| sparse.read_gpa(gpa, dst));
    let acpi_verified = acpi_info.is_some_and(|i| {
        i.vcpu_count == 2
            && i.lapic_addr == VTX_LAPIC_MMIO_BASE as u32
            && i.ioapic_addr == VTX_IOAPIC_MMIO_BASE as u32
            && i.ecam_base == VTX_PCIE_ECAM_BASE
            && i.fadt_hw_reduced
            && i.iso_count == 2
    });

    let (ioapic_verified, pcie_ecam_verified, balloon_mmio_probed, linux_balloon_driver_ok) = {
        let mut d = shared_devs.lock();
        let mut g = smp_guest.lock();
        // Verify Virtual IOAPIC routing + level-triggered EOI against live SMP guest.
        d.ioapic
            .mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 12 * 2);
        d.ioapic.mmio_write(IOAPIC_REG_IOWIN, (1 << 15) | 0x5C);
        d.ioapic
            .mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 12 * 2 + 1);
        d.ioapic.mmio_write(IOAPIC_REG_IOWIN, 1 << 24);
        let fired = d.ioapic.deliver_to_smp(12, true, &mut g);
        let blocked = !d.ioapic.deliver_to_smp(12, true, &mut g);
        let _ = d.ioapic.deliver_to_smp(12, false, &mut g);
        let _ = d.ioapic.eoi(0x5C);
        let ioapic_ok = fired && blocked;

        // Verify Virtual PCIe ECAM Host Bridge 00:00.0 + endpoint 00:01.0 BAR0 sizing + MSI/MSI-X!
        let hb_id = d.ecam.mmio_read(VtxPciEcam::ecam_offset(0, 0, 0, 0x00), 4);
        let bar0_off = VtxPciEcam::ecam_offset(0, 1, 0, 0x10);
        d.ecam.mmio_write(bar0_off, 4, 0xFFFF_FFFF);
        let bar0_mask = d.ecam.mmio_read(bar0_off, 4);
        d.ecam.mmio_write(bar0_off, 4, 0xC220_0000);
        let bar0_set = d.ecam.mmio_read(bar0_off, 4);
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 4) as u16),
            4,
            (VTX_LAPIC_MMIO_BASE as u32) | (1 << 12),
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 12) as u16),
            2,
            0x006A,
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 2) as u16),
            2,
            0x0081,
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSIX_CAP_OFF + 2) as u16),
            2,
            0x8003,
        );
        let msi_ok = d
            .ecam
            .find_func(0, 1, 0)
            .and_then(|f| f.msi_target())
            .is_some_and(|t| t.dest_apic_id == 1 && t.vector == 0x6A);
        let msix_ok = d
            .ecam
            .find_func(0, 1, 0)
            .and_then(|f| f.msix_state())
            .is_some_and(|s| s.enabled && s.table_entries == 4);
        let ecam_ok = hb_id == 0x29C0_8086
            && bar0_mask == 0xFFFF_0000
            && bar0_set == 0xC220_0000
            && msi_ok
            && msix_ok;

        (
            ioapic_ok,
            ecam_ok,
            d.balloon_mmio_accesses > 0,
            d.balloon.driver_ok(),
        )
    };

    // Stage 3: VirtIO-Balloon Dynamic EPT Reclaim (16 MiB = 4,096 pages + 1 lazy 2M->4K split)!
    let arena_bytes_before_inflate = mem::vm_arena_used_bytes();
    let scratch_base = ((VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS) as u64) * PAGE_2M; // 0x0900_0000
    let partial_gpa = scratch_base + 0x0010_0000; // 0x0910_0000 (inside chunk #72 -> lazy 2M->4K split!)
    let partial_pfn = (partial_gpa / PAGE_4K) as u32;
    let first_balloon_pfn = ((VTX_PSB_LINUX_CHUNKS as u64) * PAGE_2M / PAGE_4K) as u32; // 32768
    let total_balloon_pfns = (VTX_PSB_BALLOON_CHUNKS * 512) as u32 + 1; // 4,097 PFNs!

    let mut balloon = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        sparse.total_bytes(),
        linux_ram_bytes as u64,
    );
    balloon.mmio_write(0x70, 4, 0x04); // VIRTIO_STATUS_DRIVER_OK
    let setup_vq = |dev: &mut VtxVirtioBalloon, q: u32, desc: u64, avail: u64, used: u64| {
        dev.mmio_write(0x30, 4, q);
        dev.mmio_write(0x38, 4, 16);
        dev.mmio_write(0x80, 4, desc as u32);
        dev.mmio_write(0x84, 4, (desc >> 32) as u32);
        dev.mmio_write(0x90, 4, avail as u32);
        dev.mmio_write(0x94, 4, (avail >> 32) as u32);
        dev.mmio_write(0xA0, 4, used as u32);
        dev.mmio_write(0xA4, 4, (used >> 32) as u32);
        dev.mmio_write(0x44, 4, 1);
    };
    let desc_inf = scratch_base + 0x1000;
    let avail_inf = scratch_base + 0x2000;
    let used_inf = scratch_base + 0x3000;
    let desc_def = scratch_base + 0x4000;
    let avail_def = scratch_base + 0x5000;
    let used_def = scratch_base + 0x6000;
    let pfn_arr_gpa = scratch_base + 0x10000; // 4097 * 4 = 16,388 bytes cleanly inside scratch page!
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_INFLATE,
        desc_inf,
        avail_inf,
        used_inf,
    );
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_DEFLATE,
        desc_def,
        avail_def,
        used_def,
    );
    balloon.set_target_pages(total_balloon_pfns);

    // Populate guest PFN array (4,096 PFNs across chunks 64..72 + 1 partial PFN in chunk 72).
    for i in 0u32..(VTX_PSB_BALLOON_CHUNKS as u32 * 512) {
        let pfn = first_balloon_pfn + i;
        sparse.write_gpa(pfn_arr_gpa + u64::from(i) * 4, &pfn.to_le_bytes());
    }
    sparse.write_gpa(
        pfn_arr_gpa + u64::from(VTX_PSB_BALLOON_CHUNKS as u32 * 512) * 4,
        &partial_pfn.to_le_bytes(),
    );
    let write_vq_entry = |desc_base: u64, avail_base: u64| {
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
        d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
        sparse.write_gpa(desc_base, &d);
        sparse.write_gpa(avail_base + 2, &1u16.to_le_bytes());
        sparse.write_gpa(avail_base + 4, &0u16.to_le_bytes());
    };
    write_vq_entry(desc_inf, avail_inf);

    let sparse_cell = core::cell::RefCell::new(sparse);
    let splits_before = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let inf_t0 = cpu::now_nanos();
    let mut reclaimed_2m_chunks = 0u32;
    let mut ept_unmap_err: Option<String> = None;
    let inf_res = balloon.process_inflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_unmap_err.is_none()
                && let Err(err) = shared_ept.unmap_4k(gpa_4k)
            {
                ept_unmap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell.borrow_mut().free_chunk_2m(chunk_idx) {
                reclaimed_2m_chunks += 1;
            }
        },
    );
    let inflate_us = cpu::now_nanos().saturating_sub(inf_t0) / 1_000;
    let splits_after = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let lazy_unmap_splits = splits_after.saturating_sub(splits_before);
    let arena_bytes_after_inflate = mem::vm_arena_used_bytes();

    // Capture & verify CRNVTXB1 balloon snapshot while 16 MiB is actively reclaimed!
    let balloon_snap = balloon.capture_snapshot();
    let balloon_blob = balloon_snap.encode();
    let balloon_snapshot_crc_ok =
        VtxVirtioBalloonSnapshot::decode(&balloon_blob).is_ok_and(|dec| dec == balloon_snap);

    // Stage 4: Deflate all 4,097 pages -> re-allocate fresh zeroed 2 MiB frames + remap EPT + verify!
    {
        let s = sparse_cell.borrow();
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
        d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
        s.write_gpa(desc_def, &d);
        s.write_gpa(avail_def + 2, &1u16.to_le_bytes());
        s.write_gpa(avail_def + 4, &0u16.to_le_bytes());
    }
    let def_t0 = cpu::now_nanos();
    let mut ept_remap_err: Option<String> = None;
    let mut restored_2m_chunks = 0u32;
    let def_res = balloon.process_deflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_remap_err.is_some() {
                return;
            }
            let chunk = (gpa_4k / PAGE_2M) as usize;
            let off = gpa_4k & (PAGE_2M - 1);
            let hpa_opt = sparse_cell.borrow().frames.get(chunk).copied().flatten();
            if let Some(base_hpa) = hpa_opt
                && let Err(err) = shared_ept.map_span(EptSpan {
                    guest_gpa: gpa_4k,
                    host_hpa: base_hpa + off,
                    page_size: EptPageSize::Page4K,
                    page_count: 1,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                })
            {
                ept_remap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell
                .borrow_mut()
                .restore_chunk_2m(chunk_idx)
                .is_some()
            {
                restored_2m_chunks += 1;
            }
        },
    );
    let deflate_us = cpu::now_nanos().saturating_sub(def_t0) / 1_000;
    let arena_bytes_after_deflate = mem::vm_arena_used_bytes();
    let sparse = sparse_cell.into_inner();

    // Verify every restored chunk + split 4 KiB page is mapped RWX in EPT, zeroed, and writable!
    let mut deflate_writeback_ok = ept_unmap_err.is_none()
        && ept_remap_err.is_none()
        && inf_res.pages_changed == total_balloon_pfns
        && def_res.pages_changed == total_balloon_pfns
        && restored_2m_chunks == VTX_PSB_BALLOON_CHUNKS as u32;
    if deflate_writeback_ok {
        for c in 0..VTX_PSB_BALLOON_CHUNKS {
            let gpa = ((VTX_PSB_LINUX_CHUNKS + c) as u64) * PAGE_2M + 0x2000;
            let sentinel = 0xBA11_0000_0000_0000u64 | (c as u64);
            let mut before = [0u8; 8];
            let mut after = [0u8; 8];
            let mapped = shared_ept.lookup_leaf(gpa).is_some();
            let read_ok = sparse.read_gpa(gpa, &mut before);
            let write_ok = sparse.write_gpa(gpa, &sentinel.to_le_bytes());
            let back_ok = sparse.read_gpa(gpa, &mut after);
            if !mapped
                || !read_ok
                || !write_ok
                || !back_ok
                || u64::from_le_bytes(before) != 0
                || u64::from_le_bytes(after) != sentinel
            {
                deflate_writeback_ok = false;
                break;
            }
        }
        // Also verify the partial 4 KiB split page at `partial_gpa`!
        let mut p_after = [0u8; 8];
        let p_sentinel = 0x5171_4B00_C4A0_0015u64;
        if shared_ept.lookup_leaf(partial_gpa).is_none()
            || !sparse.write_gpa(partial_gpa, &p_sentinel.to_le_bytes())
            || !sparse.read_gpa(partial_gpa, &mut p_after)
            || u64::from_le_bytes(p_after) != p_sentinel
        {
            deflate_writeback_ok = false;
        }
    }

    drop(shared_ept);
    drop(sparse);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxPciSmpBalloonSummary {
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        online_cpus_text: online_cpus_text.clone(),
        observed_cpu0,
        observed_cpu1,
        observed_cpu_back,
        smp_banner_seen,
        acpi_verified,
        ioapic_verified,
        pcie_ecam_verified,
        balloon_mmio_probed,
        balloon_snapshot_crc_ok,
        reclaimed_pages: inf_res.pages_changed,
        reclaimed_2m_chunks,
        lazy_unmap_splits,
        arena_bytes_before_inflate,
        arena_bytes_after_inflate,
        arena_bytes_after_deflate,
        deflate_writeback_ok,
        arena_bytes_after,
    };

    let ok = summary.all_passed();
    let error = if ok {
        None
    } else {
        Some(format!(
            "Phase 15 probe assertion failed: summary={summary:?} unmap_err={ept_unmap_err:?} remap_err={ept_remap_err:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "linux_smp_boot_us": linux_smp_boot_us,
        "vcpu0_host_apic": res0.host_apic_id,
        "vcpu1_host_apic": res1.host_apic_id,
        "vcpu0_vpid": res0.vpid,
        "vcpu1_vpid": res1.vpid,
        "vcpu0_exits": res0.exits,
        "vcpu1_exits": res1.exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "online_cpus_text": online_cpus_text,
        "observed_cpu0": observed_cpu0,
        "observed_cpu1": observed_cpu1,
        "observed_cpu_back": observed_cpu_back,
        "smp_banner_seen": smp_banner_seen,
        "linux_brought_up_2cpus": linux_brought_up_2cpus,
        "acpi_verified": acpi_verified,
        "ioapic_verified": ioapic_verified,
        "pcie_ecam_verified": pcie_ecam_verified,
    });
    let extra = serde_json::json!({
        "balloon_mmio_probed": balloon_mmio_probed,
        "linux_balloon_driver_ok": linux_balloon_driver_ok,
        "balloon_snapshot_bytes": balloon_blob.len(),
        "balloon_snapshot_crc_ok": balloon_snapshot_crc_ok,
        "inflate_us": inflate_us,
        "deflate_us": deflate_us,
        "reclaimed_pages": inf_res.pages_changed,
        "reclaimed_2m_chunks": reclaimed_2m_chunks,
        "restored_2m_chunks": restored_2m_chunks,
        "lazy_unmap_splits": lazy_unmap_splits,
        "arena_bytes_before_inflate": arena_bytes_before_inflate,
        "arena_bytes_after_inflate": arena_bytes_after_inflate,
        "arena_reclaimed_bytes": arena_bytes_before_inflate.saturating_sub(arena_bytes_after_inflate),
        "arena_bytes_after_deflate": arena_bytes_after_deflate,
        "deflate_writeback_ok": deflate_writeback_ok,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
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

fn format_pci_smp_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "both_in_vmx_simultaneously",
            "acpi_verified",
            "ioapic_verified",
            "pcie_ecam_verified",
            "balloon_mmio_probed",
            "balloon_snapshot_crc_ok",
            "deflate_writeback_ok",
        ],
        &error,
    )
}
