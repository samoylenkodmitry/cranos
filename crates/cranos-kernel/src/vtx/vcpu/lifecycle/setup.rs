use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, VmcsGuestState, VmcsPlanParams, VmcsRunConfig, VmxCapabilities, adjust_vmx_fixed_cr,
};
use cranos_runtime::vtx_mmio::{
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, VtxIrqInjector,
};

use crate::vtx::ept::{EptTable, GuestRamBacking};
use crate::vtx::vmx_ops::{
    InveptKind, InvvpidKind, VmxRegion, VmxRootGuard, VtxGuestRegs, allocate_vpid,
    capture_host_state, invept, invvpid, read_cr0, read_cr4, read_gdtr, read_idtr,
    release_vpid_after_invvpid, vmclear, vmptrld, vmwrite, vmxon, write_cr0, write_cr4,
};

use super::state::VtxVcpu;

impl VtxVcpu {
    pub(in crate::vtx) fn activate_vmcs(&self) -> Result<(), String> {
        unsafe { vmptrld(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMPTRLD(vpid={}) failed: {err:?}", self.vpid))
    }

    pub(in crate::vtx) fn new_configured(
        caps: VmxCapabilities,
        ept: EptTable,
        guest_ram: GuestRamBacking,
        guest: VmcsGuestState,
        initial_regs: VtxGuestRegs,
        irq_injector: VtxIrqInjector,
    ) -> Result<Self, String> {
        Self::new_configured_inner(
            caps,
            ept,
            guest_ram,
            guest,
            initial_regs,
            irq_injector,
            None,
        )
    }

    pub(in crate::vtx) fn new_configured_inner(
        caps: VmxCapabilities,
        ept: EptTable,
        guest_ram: GuestRamBacking,
        guest: VmcsGuestState,
        initial_regs: VtxGuestRegs,
        irq_injector: VtxIrqInjector,
        shared_root: Option<&VmxRootGuard>,
    ) -> Result<Self, String> {
        let vmxon_region = if shared_root.is_none() {
            Some(VmxRegion::new(caps.vmcs_revision_id)?)
        } else {
            None
        };
        let vmcs_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let assigned_vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };

        let (saved_cr0, saved_cr4, saved_gdtr, saved_idtr, vmx_cr0, vmx_cr4) =
            if let Some(root) = shared_root {
                (
                    root.saved_cr0,
                    root.saved_cr4,
                    root.saved_gdtr,
                    root.saved_idtr,
                    root.vmx_cr0,
                    root.vmx_cr4,
                )
            } else {
                let cr0 = read_cr0();
                let cr4 = read_cr4();
                let gdtr = read_gdtr();
                let idtr = read_idtr();
                (
                    cr0,
                    cr4,
                    gdtr,
                    idtr,
                    adjust_vmx_fixed_cr(cr0, caps.cr0_fixed0, caps.cr0_fixed1),
                    adjust_vmx_fixed_cr(cr4 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1),
                )
            };
        let host = match capture_host_state(vmx_cr0, vmx_cr4, &saved_gdtr, &saved_idtr) {
            Ok(h) => h,
            Err(err) => {
                release_vpid_after_invvpid(assigned_vpid);
                return Err(err);
            }
        };

        let run_cfg = match VmcsRunConfig::build(
            &caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: ept.eptp(),
                requested_vpid: assigned_vpid,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: host.cr0,
                host_cr4: host.cr4,
                guest_cr0: guest.cr0,
                guest_cr4: guest.cr4,
            },
            host,
            guest,
        ) {
            Ok(cfg) => cfg,
            Err(err) => {
                release_vpid_after_invvpid(assigned_vpid);
                return Err(format!("VMCS pre-entry validation failed: {err:?}"));
            }
        };
        let writes = run_cfg.field_writes();
        let effective_vpid = run_cfg.controls.vpid;
        let base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        if effective_vpid == 0 && assigned_vpid != 0 {
            release_vpid_after_invvpid(assigned_vpid);
        }

        // Construct `vcpu` before touching CR4.VMXE or entering VMX so `Drop` unwinds any partial
        // hardware initialization and releases `vpid` cleanly on error.
        let mut vcpu = Self {
            caps,
            vmxon_region,
            vmcs_region,
            ept,
            _guest_ram: guest_ram,
            cow_pages: Vec::new(),
            regs: initial_regs,
            irq_injector,
            base_proc_based,
            cur_proc_based: run_cfg.controls.proc_based,
            preempt_ticks: 0,
            vpid: effective_vpid,
            guest_mode: guest.mode,
            launched: false,
            vmx_active: false,
            pooled_vmx: shared_root.is_some(),
            vmcs_loaded: false,
            cr_modified: false,
            saved_cr0,
            saved_cr4,
            saved_gdtr,
            saved_idtr,
        };

        if let Some(ref region) = vcpu.vmxon_region {
            unsafe {
                write_cr0(vmx_cr0);
                write_cr4(vmx_cr4);
            }
            vcpu.cr_modified = true;

            unsafe { vmxon(region.phys_addr()) }.map_err(|err| format!("VMXON failed: {err:?}"))?;
            vcpu.vmx_active = true;
        }

        unsafe { vmclear(vcpu.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(vcpu.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMPTRLD failed: {err:?}"))?;
        vcpu.vmcs_loaded = true;

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("VMWRITE({field:?}, {value:#x}) failed: {err:?}"))?;
        }

        if caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, vcpu.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) failed: {err:?}"))?;
        } else if caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) failed: {err:?}"))?;
        }

        if vcpu.vpid != 0 {
            if caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, vcpu.vpid, 0) }
                    .map_err(|err| format!("INVVPID(single) failed: {err:?}"))?;
            } else if caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("INVVPID(all) failed: {err:?}"))?;
            }
        }

        Ok(vcpu)
    }
}
