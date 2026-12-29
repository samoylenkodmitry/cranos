use crate::cpu;
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, VmcsGuestState, VmcsPlanParams, VmcsRunConfig, VmxCapabilities, adjust_vmx_fixed_cr,
};
use cranos_runtime::vtx_mmio::{PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING};
use cranos_runtime::vtx_smp::VtxSmpCoordinator;

use super::super::super::ept::EptTable;
use super::super::super::vmx_ops::{
    DescriptorTableReg, InveptKind, InvvpidKind, VmxRegion, VtxGuestRegs, allocate_vpid,
    capture_host_state, invept, invvpid, load_gdtr, load_idtr, read_cr0, read_cr4, read_gdtr,
    read_idtr, release_vpid_after_invvpid, vmclear, vmptrld, vmwrite, vmxoff, vmxon, write_cr0,
    write_cr4,
};

pub(super) struct VtxSmpSlotHw {
    pub(super) apic_id: u8,
    pub(super) vmcs_region: VmxRegion,
    pub(super) vpid: u16,
    pub(super) regs: VtxGuestRegs,
    pub(super) bus: VtxDeviceBus,
    pub(super) base_proc_based: u32,
    pub(super) cur_proc_based: u32,
    pub(super) vmcs_initialized: bool,
    pub(super) launched: bool,
    pub(super) permanently_halted: bool,
    pub(super) exits: u32,
}

pub(super) struct VtxSmpCluster {
    pub(super) caps: VmxCapabilities,
    vmxon_region: VmxRegion,
    pub(super) ept: EptTable,
    pub(super) vcpus: [VtxSmpSlotHw; 2],
    pub(super) coordinator: VtxSmpCoordinator,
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
pub(super) struct SmpProbeTelemetry {
    pub(super) intr_exits: u32,
    pub(super) vmcs_switches: u32,
    pub(super) report_ipi_count: Option<u64>,
    pub(super) report_ap_reply: Option<u64>,
    pub(super) report_ap_echo: Option<u64>,
    pub(super) vm_error: Option<u32>,
    pub(super) error: Option<String>,
}

impl VtxSmpCluster {
    pub(super) fn new(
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

    pub(super) fn program_vcpu_vmcs(
        &mut self,
        idx: usize,
        guest: VmcsGuestState,
    ) -> Result<(), String> {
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

    pub(super) fn select_vmcs(&mut self, idx: usize) -> Result<bool, String> {
        if self.active_idx == Some(idx) {
            return Ok(false);
        }
        let pa = self.vcpus[idx].vmcs_region.phys_addr();
        unsafe { vmptrld(pa) }.map_err(|err| format!("SMP VMPTRLD(vcpu={idx}) failed: {err:?}"))?;
        self.active_idx = Some(idx);
        Ok(true)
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
