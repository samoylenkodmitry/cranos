use crate::{cpu, idt};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, EptDirtySummary, EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, GuestMode,
    MSR_IA32_VMX_MISC, PIN_VMX_PREEMPTION_TIMER, PROC_PAUSE_EXITING, VTX_PROBE_CODE_GPA,
    VTX_PROBE_GDT_GPA, VTX_PROBE_PML4_GPA, VTX_PROBE_STACK_TOP_GPA, VTX_PROBE_TSS_GPA, VmcsField,
    VmcsGuestState, VmcsPlanParams, VmcsRunConfig, VmxCapabilities, VtxLinuxBootPlan,
    adjust_vmx_fixed_cr, populate_vtx_ept_fault_probe_ram, populate_vtx_probe_guest_ram,
};
use cranos_runtime::vtx_mmio::{
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, VtxGuestSnapshot, VtxIrqInjector,
};

use super::super::ept::{EptTable, GuestRam2M, GuestRamBacking, VmArenaGuard};
use super::super::vmx_ops::{
    AlignedPage4K, DescriptorTableReg, InveptKind, InvvpidKind, VmxRegion, VmxRootGuard,
    VtxGuestRegs, allocate_vpid, capture_host_state, invept, invvpid, load_gdtr, load_idtr,
    read_cr0, read_cr4, read_gdtr, read_idtr, release_vpid_after_invvpid, vmclear, vmptrld, vmread,
    vmwrite, vmxoff, vmxon, write_cr0, write_cr4,
};

/// Owned Ring-0 Intel VT-x vCPU backed by dedicated `VMXON` (or borrowed [`VmxRootGuard`]),
/// `VMCS`, 4-level `EptTable`, distinct non-zero `VPID`, and guest RAM with guaranteed RAII
/// teardown (`invvpid` -> `vmclear` -> optional `vmxoff` -> restore `GDTR`/`IDTR`/`CR4.VMXE`/`CR0`).
pub struct VtxVcpu {
    pub(in crate::vtx) caps: VmxCapabilities,
    pub(in crate::vtx) vmxon_region: Option<VmxRegion>,
    pub(in crate::vtx) vmcs_region: VmxRegion,
    pub(in crate::vtx) ept: EptTable,
    pub(in crate::vtx) _guest_ram: GuestRamBacking,
    pub(in crate::vtx) cow_pages: Vec<Box<AlignedPage4K>>,
    pub(in crate::vtx) regs: VtxGuestRegs,
    pub(in crate::vtx) irq_injector: VtxIrqInjector,
    pub(in crate::vtx) base_proc_based: u32,
    pub(in crate::vtx) cur_proc_based: u32,
    pub(in crate::vtx) preempt_ticks: u64,
    pub(in crate::vtx) vpid: u16,
    pub(in crate::vtx) guest_mode: GuestMode,
    pub(in crate::vtx) launched: bool,
    pub(in crate::vtx) vmx_active: bool,
    pub(in crate::vtx) pooled_vmx: bool,
    pub(in crate::vtx) vmcs_loaded: bool,
    pub(in crate::vtx) cr_modified: bool,
    pub(in crate::vtx) saved_cr0: u64,
    pub(in crate::vtx) saved_cr4: u64,
    pub(in crate::vtx) saved_gdtr: DescriptorTableReg,
    pub(in crate::vtx) saved_idtr: DescriptorTableReg,
}

/// Summary produced by executing a 64-bit Linux `bzImage` guest inside [`VtxVcpu`].
#[derive(Clone, Debug)]
pub struct VtxLinuxBootReport {
    pub supported: bool,
    pub ok: bool,
    pub path: String,
    pub vpid: u16,
    pub ept_ad_enabled: bool,
    pub dirty_4k_pages: usize,
    pub dirty_2m_pages: usize,
    pub dirty_bytes: u64,
    pub exits: u32,
    pub intr_exits: u32,
    pub cpuid_exits: u32,
    pub io_exits: u32,
    pub msr_exits: u32,
    pub initrd_bytes: usize,
    pub virtio_requests_ok: u64,
    pub virtio_blk_detected: bool,
    pub userspace_reached: bool,
    pub halted: bool,
    pub serial: String,
    pub vm_error: Option<u32>,
    pub error: Option<String>,
    pub arena_bytes_after: usize,
}

impl VtxVcpu {
    /// Allocates and initializes a Ring-0 Intel VT-x vCPU preloaded with the verified 64-bit
    /// guest probe image (`CPUID`, `"VTX_OK"` to COM1 `0x3F8`, `VMCALL(1, 42)`, `HLT`).
    pub fn new_probe(caps: VmxCapabilities) -> Result<Self, String> {
        Self::new_probe_with_loader(caps, populate_vtx_probe_guest_ram)
    }

    pub(in crate::vtx) fn new_ept_fault_probe(caps: VmxCapabilities) -> Result<Self, String> {
        Self::new_probe_with_loader(caps, populate_vtx_ept_fault_probe_ram)
    }

    pub(in crate::vtx) fn new_probe_with_loader(
        caps: VmxCapabilities,
        loader: fn(&mut [u8]) -> Result<(), cranos_runtime::vtx_ept::EptError>,
    ) -> Result<Self, String> {
        let mut guest_ram = GuestRam2M::new()?;
        loader(guest_ram.as_mut_slice())
            .map_err(|err| format!("failed to populate VT-x guest probe RAM: {err:?}"))?;

        let plan = EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0,
                host_hpa: guest_ram.phys_addr(),
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            }],
            caps.ept_2m_pages,
            caps.ept_execute_only,
        )
        .map_err(|err| format!("failed to build VT-x EPT plan: {err:?}"))?;
        let ept = EptTable::from_plan(&caps, &plan)?;
        let guest = VmcsGuestState::identity_long_mode_64(
            &caps,
            VTX_PROBE_PML4_GPA,
            VTX_PROBE_GDT_GPA,
            VTX_PROBE_TSS_GPA,
            VTX_PROBE_CODE_GPA,
            VTX_PROBE_STACK_TOP_GPA,
        )
        .map_err(|err| format!("invalid VT-x guest state: {err:?}"))?;

        Self::new_configured(
            caps,
            ept,
            GuestRamBacking::Owned2M(guest_ram),
            guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
        )
    }

    pub(in crate::vtx) fn new_linux(
        caps: VmxCapabilities,
        ept: EptTable,
        arena: VmArenaGuard,
        plan: &VtxLinuxBootPlan,
    ) -> Result<Self, String> {
        Self::new_linux_with_backing(caps, ept, GuestRamBacking::Arena(arena), plan)
    }

    pub(in crate::vtx) fn new_linux_with_backing(
        caps: VmxCapabilities,
        mut ept: EptTable,
        backing: GuestRamBacking,
        plan: &VtxLinuxBootPlan,
    ) -> Result<Self, String> {
        let _ = ept.enable_ad_bits()?;
        let guest = VmcsGuestState::identity_long_mode_64(
            &caps,
            plan.pml4_gpa,
            plan.gdt_gpa,
            plan.tss_gpa,
            plan.entry_gpa,
            plan.initial_rsp,
        )
        .map_err(|err| format!("invalid VT-x Linux guest state: {err:?}"))?;
        let initial_regs = VtxGuestRegs {
            rsi: plan.boot_params_gpa,
            ..VtxGuestRegs::default()
        };
        let mut vcpu = Self::new_configured(
            caps,
            ept,
            backing,
            guest,
            initial_regs,
            VtxIrqInjector::new(),
        )?;
        vcpu.enable_linux_preemption_timer()?;
        Ok(vcpu)
    }

    pub(in crate::vtx) fn enable_linux_preemption_timer(&mut self) -> Result<(), String> {
        // Enable the ~1 ms hardware VMX preemption timer so a single-vCPU Linux guest can run
        // `PAUSE` natively without hanging Core 0 or starving legacy PIT `jiffies` ticks.
        if self.caps.pinbased.allows_one(PIN_VMX_PREEMPTION_TIMER) {
            let misc = idt::safe_rdmsr_local(MSR_IA32_VMX_MISC).unwrap_or(5);
            let rate = (misc & 0x1F) as u32;
            let tsc_per_ms = (cpu::tsc_hz() / 1_000).max(1_000_000);
            let ticks = (tsc_per_ms >> rate).clamp(4_096, 0x0FFF_FFFF);
            let pin = unsafe { vmread(VmcsField::PinBasedVmExecControls) }
                .map_err(|err| format!("VMREAD(PinBased) failed: {err:?}"))?;
            let new_pin = pin | u64::from(PIN_VMX_PREEMPTION_TIMER);
            unsafe {
                vmwrite(VmcsField::PinBasedVmExecControls, new_pin)
                    .map_err(|err| format!("VMWRITE(PinBased, {new_pin:#x}) failed: {err:?}"))?;
                vmwrite(VmcsField::VmxPreemptionTimerValue, ticks)
                    .map_err(|err| format!("VMWRITE(PreemptTimer, {ticks:#x}) failed: {err:?}"))?;
            }
            self.preempt_ticks = ticks;
            if self.caps.procbased.allows_zero(PROC_PAUSE_EXITING) {
                self.base_proc_based &= !PROC_PAUSE_EXITING;
                self.set_window_exiting_bits(0)?;
            }
        }
        Ok(())
    }

    pub(in crate::vtx) fn build_cow_ept(
        caps: VmxCapabilities,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
    ) -> Result<EptTable, String> {
        let ept_plan = EptPlan::from_ranges(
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
        )
        .map_err(|err| format!("failed to build CoW EPT plan: {err:?}"))?;
        let mut ept = EptTable::from_plan(&caps, &ept_plan)?;
        let _ = ept.enable_ad_bits()?;
        ept.set_read_only_for_cow(0..(base_ram_bytes as u64))?;
        Ok(ept)
    }

    pub(in crate::vtx) fn from_snapshot_cow(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
    ) -> Result<Self, String> {
        let ept = Self::build_cow_ept(caps, base_ram_hpa, base_ram_bytes)?;
        let guest = snapshot.state.to_vmcs_guest_state();
        let regs = VtxGuestRegs::from_arch_regs(snapshot.state.regs);
        let irq_injector =
            VtxIrqInjector::from_raw(snapshot.state.pending_irqs, snapshot.state.pending_nmi);
        Self::new_configured_inner(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest,
            regs,
            irq_injector,
            None,
        )
    }

    pub(in crate::vtx) fn from_snapshot_cow_pooled(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
        root: &VmxRootGuard,
    ) -> Result<Self, String> {
        let ept = Self::build_cow_ept(caps, base_ram_hpa, base_ram_bytes)?;
        let guest = snapshot.state.to_vmcs_guest_state();
        let regs = VtxGuestRegs::from_arch_regs(snapshot.state.regs);
        let irq_injector =
            VtxIrqInjector::from_raw(snapshot.state.pending_irqs, snapshot.state.pending_nmi);
        Self::new_configured_inner(
            caps,
            ept,
            GuestRamBacking::ExternalBorrowed,
            guest,
            regs,
            irq_injector,
            Some(root),
        )
    }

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

    /// Assigned non-zero `VPID` for this vCPU (`0` when VPID is unavailable).
    #[allow(dead_code)]
    pub fn vpid(&self) -> u16 {
        self.vpid
    }

    /// Mutable access to this vCPU's owned 4-level [`EptTable`].
    #[allow(dead_code)]
    pub fn ept_mut(&mut self) -> &mut EptTable {
        &mut self.ept
    }

    /// Harvests dirty EPT pages for this vCPU and flushes EPT translations when requested.
    pub fn harvest_dirty_pages(&mut self, flush_invept: bool) -> Result<EptDirtySummary, String> {
        self.ept
            .harvest_dirty_pages(flush_invept && self.vmx_active)
    }
}

impl Drop for VtxVcpu {
    fn drop(&mut self) {
        if (self.vmx_active || self.pooled_vmx) && self.vpid != 0 {
            if self.caps.invvpid_single_context {
                let _ = unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) };
            } else if self.caps.invvpid_all_context {
                let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
            }
        }
        if self.vpid != 0 {
            release_vpid_after_invvpid(self.vpid);
            self.vpid = 0;
        }
        if self.vmcs_loaded {
            let _ = unsafe { vmclear(self.vmcs_region.phys_addr()) };
            self.vmcs_loaded = false;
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
