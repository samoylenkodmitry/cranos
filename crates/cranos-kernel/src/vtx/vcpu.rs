use crate::{cpu, idt, mem, ring0};
use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, EFER_LMA, EPT_ADDR_MASK_2M, EPT_ADDR_MASK_4K, EptDirtySummary, EptMemoryType,
    EptPageSize, EptPermissions, EptPlan, EptRangeRequest, EptSpan, EptViolationInfo, GuestMode,
    HardwareVirtBackend, IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_EFER, MSR_IA32_PAT,
    MSR_IA32_VMX_MISC, MsrAccessKind, MsrExitInfo, PIN_VMX_PREEMPTION_TIMER, PROC_PAUSE_EXITING,
    VTX_FAULT_PROBE_EXPECTED_IO, VTX_FAULT_PROBE_UNMAPPED_GPA, VTX_LINUX_MAX_RAM_BYTES,
    VTX_LINUX_MIN_RAM_BYTES, VTX_PROBE_CODE_GPA, VTX_PROBE_EXPECTED_IO, VTX_PROBE_GDT_GPA,
    VTX_PROBE_PML4_GPA, VTX_PROBE_SERIAL_PORT, VTX_PROBE_STACK_TOP_GPA, VTX_PROBE_TSS_GPA,
    VTX_PROBE_VMCALL_ARG, VTX_PROBE_VMCALL_NR, VmcallArgs, VmcsField, VmcsGuestSegment,
    VmcsGuestState, VmcsPlanParams, VmcsRunConfig, VmxCapabilities, VmxExitReason,
    VtxLinuxBootPlan, adjust_vmx_fixed_cr, advance_guest_rip, populate_vtx_ept_fault_probe_ram,
    populate_vtx_probe_guest_ram,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxGuestSnapshot, VtxIrqInjector, VtxSnapshotGuestState, apply_mmio_load, decode_mmio_insn,
    extract_mmio_store,
};
use cranos_runtime::vtx_smp::{VTX_LINUX_USERSPACE_BANNER, build_vtx_linux_probe_initramfs};
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxBlkStorage, VtxVirtioBlk, build_vtx_virtio_probe_disk,
};

use super::ept::{EptTable, GuestRam2M, GuestRamBacking, VmArenaGuard};
use super::vmx_ops::{
    AlignedPage4K, DEFAULT_VTX_LINUX_CMDLINE, DescriptorTableReg, EMBEDDED_LINUX_KERNEL,
    GuestSyscallMsrGuard, InveptKind, InvvpidKind, IrqDisableGuard, ShadowMsrMap,
    VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_BZIMAGE_BYTES, VTX_LINUX_MAX_INITRD_BYTES,
    VTX_LINUX_MAX_WALL_NS, VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, VTX_PROBE_MAX_EXITS,
    VTX_PROBE_MAX_IO_BYTES, VmxRegion, VmxRootGuard, VtxGuestRegs, VtxProbeReport,
    alloc_zeroed_page_4k, allocate_vpid, capture_host_state, invept, invvpid, load_gdtr, load_idtr,
    probe, read_cr0, read_cr4, read_gdtr, read_idtr, release_vpid_after_invvpid, vmclear, vmptrld,
    vmread, vmwrite, vmxoff, vmxon, vtx_enter_guest, write_cr0, write_cr4,
};

/// Owned Ring-0 Intel VT-x vCPU backed by dedicated `VMXON` (or borrowed [`VmxRootGuard`]),
/// `VMCS`, 4-level `EptTable`, distinct non-zero `VPID`, and guest RAM with guaranteed RAII
/// teardown (`invvpid` -> `vmclear` -> optional `vmxoff` -> restore `GDTR`/`IDTR`/`CR4.VMXE`/`CR0`).
pub struct VtxVcpu {
    pub(super) caps: VmxCapabilities,
    pub(super) vmxon_region: Option<VmxRegion>,
    pub(super) vmcs_region: VmxRegion,
    pub(super) ept: EptTable,
    pub(super) _guest_ram: GuestRamBacking,
    pub(super) cow_pages: Vec<Box<AlignedPage4K>>,
    pub(super) regs: VtxGuestRegs,
    pub(super) irq_injector: VtxIrqInjector,
    pub(super) base_proc_based: u32,
    pub(super) cur_proc_based: u32,
    pub(super) preempt_ticks: u64,
    pub(super) vpid: u16,
    pub(super) guest_mode: GuestMode,
    pub(super) launched: bool,
    pub(super) vmx_active: bool,
    pub(super) pooled_vmx: bool,
    pub(super) vmcs_loaded: bool,
    pub(super) cr_modified: bool,
    pub(super) saved_cr0: u64,
    pub(super) saved_cr4: u64,
    pub(super) saved_gdtr: DescriptorTableReg,
    pub(super) saved_idtr: DescriptorTableReg,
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

    pub(super) fn new_ept_fault_probe(caps: VmxCapabilities) -> Result<Self, String> {
        Self::new_probe_with_loader(caps, populate_vtx_ept_fault_probe_ram)
    }

    pub(super) fn new_probe_with_loader(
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

    pub(super) fn new_linux(
        caps: VmxCapabilities,
        ept: EptTable,
        arena: VmArenaGuard,
        plan: &VtxLinuxBootPlan,
    ) -> Result<Self, String> {
        Self::new_linux_with_backing(caps, ept, GuestRamBacking::Arena(arena), plan)
    }

    pub(super) fn new_linux_with_backing(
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

    pub(super) fn enable_linux_preemption_timer(&mut self) -> Result<(), String> {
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

    pub(super) fn build_cow_ept(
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

    pub(super) fn from_snapshot_cow(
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

    pub(super) fn from_snapshot_cow_pooled(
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

    pub(super) fn activate_vmcs(&self) -> Result<(), String> {
        unsafe { vmptrld(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("VMPTRLD(vpid={}) failed: {err:?}", self.vpid))
    }

    pub(super) fn new_configured(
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

    pub(super) fn new_configured_inner(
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

    pub(super) fn ept_translate_gpa(&self, gpa: u64) -> Option<u64> {
        self.ept.translate_gpa(gpa)
    }

    pub(super) fn read_guest_gpa_u64(&self, gpa: u64) -> Option<u64> {
        if (gpa & (PAGE_4K - 1)) > (PAGE_4K - 8) {
            return None;
        }
        let hpa = self.ept_translate_gpa(gpa)?;
        Some(unsafe { (hpa as *const u64).read_unaligned() })
    }

    pub(super) fn translate_guest_gva_to_gpa(&self, cr3: u64, gva: u64) -> Option<u64> {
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

    pub(super) fn read_guest_insn_bytes(
        &self,
        cr3: u64,
        guest_rip: u64,
        out: &mut [u8; 15],
    ) -> usize {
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

    pub(super) fn set_window_exiting_bits(&mut self, window_bits: u32) -> Result<(), String> {
        let allowed_bits = window_bits & self.caps.procbased.allowed_1;
        let desired = self.base_proc_based | allowed_bits;
        if desired != self.cur_proc_based {
            unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, desired as u64) }
                .map_err(|err| format!("VMWRITE(ProcBased, {desired:#x}) failed: {err:?}"))?;
            self.cur_proc_based = desired;
        }
        Ok(())
    }

    pub(super) fn prepare_irq_injection(&mut self) -> Result<bool, String> {
        if !self.irq_injector.has_pending() {
            self.set_window_exiting_bits(0)?;
            return Ok(false);
        }
        let state = GuestIrqWindowState {
            guest_rflags: unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2),
            interruptibility_state: unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                .unwrap_or(0) as u32,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match self.irq_injector.next_action(state) {
            IrqInjectAction::None => {
                self.set_window_exiting_bits(0)?;
                Ok(false)
            }
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, info.encode() as u64) }
                    .map_err(|err| format!("VMWRITE(VmEntryIntrInfo) failed: {err:?}"))?;
                if state.activity_state == 1 {
                    let _ = unsafe { vmwrite(VmcsField::GuestActivityState, 0) };
                }
                self.set_window_exiting_bits(more_pending_window_bits)?;
                Ok(true)
            }
            IrqInjectAction::RequestInterruptWindow => {
                self.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                Ok(false)
            }
            IrqInjectAction::RequestNmiWindow => {
                self.set_window_exiting_bits(PROC_NMI_WINDOW_EXITING)?;
                Ok(false)
            }
        }
    }

    pub(super) fn requeue_idt_vectoring_if_aborted(&mut self) {
        let raw = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
        if let Some(aborted) = VmEntryIntrInfo::decode(raw) {
            self.irq_injector.requeue_aborted_injection(aborted);
        }
    }

    pub(super) fn handle_ept_cow_fault(&mut self, gpa: u64) -> Result<(), String> {
        let page_gpa = gpa & !(PAGE_4K - 1);
        let src_hpa = self
            .ept_translate_gpa(page_gpa)
            .ok_or_else(|| format!("CoW EPT fault GPA {page_gpa:#x} has no backing translation"))?;
        let mut private_page = alloc_zeroed_page_4k("EPT CoW private page")?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                src_hpa as *const u8,
                private_page.0.as_mut_ptr() as *mut u8,
                PAGE_4K as usize,
            );
        }
        let new_hpa = private_page.as_ref() as *const AlignedPage4K as u64;
        self.cow_pages.push(private_page);
        self.ept.map_span(EptSpan {
            guest_gpa: page_gpa,
            host_hpa: new_hpa,
            page_size: EptPageSize::Page4K,
            page_count: 1,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        })?;
        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.ept.eptp()) }
                .map_err(|err| format!("INVEPT(single) after CoW split failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("INVEPT(all) after CoW split failed: {err:?}"))?;
        }
        Ok(())
    }

    pub(super) fn capture_snapshot(
        &mut self,
        guest_ram_bytes: u64,
    ) -> Result<VtxGuestSnapshot, String> {
        let rd = |f: VmcsField| -> Result<u64, String> {
            unsafe { vmread(f) }.map_err(|err| format!("VMREAD({f:?}) failed: {err:?}"))
        };
        let rd_seg = |sel: VmcsField,
                      base: VmcsField,
                      lim: VmcsField,
                      ar: VmcsField|
         -> Result<VmcsGuestSegment, String> {
            Ok(VmcsGuestSegment {
                selector: rd(sel)? as u16,
                base: rd(base)?,
                limit: rd(lim)? as u32,
                access_rights: rd(ar)? as u32,
            })
        };

        let dirty = self.harvest_dirty_pages(true)?;
        let ia32_efer = rd(VmcsField::GuestIa32Efer)?;
        let live_mode = if (ia32_efer & EFER_LMA) != 0 {
            GuestMode::LongMode64
        } else {
            self.guest_mode
        };
        Ok(VtxGuestSnapshot {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode: live_mode,
                regs: self.regs.to_arch_regs(),
                rip: rd(VmcsField::GuestRip)?,
                rsp: rd(VmcsField::GuestRsp)?,
                rflags: rd(VmcsField::GuestRflags)?,
                cr0: rd(VmcsField::GuestCr0)?,
                cr3: rd(VmcsField::GuestCr3)?,
                cr4: rd(VmcsField::GuestCr4)?,
                dr7: rd(VmcsField::GuestDr7)?,
                ia32_debugctl: rd(VmcsField::GuestIa32Debugctl)?,
                ia32_pat: rd(VmcsField::GuestIa32Pat)?,
                ia32_efer,
                sysenter_cs: rd(VmcsField::GuestSysenterCs)? as u32,
                sysenter_esp: rd(VmcsField::GuestSysenterEsp)?,
                sysenter_eip: rd(VmcsField::GuestSysenterEip)?,
                es: rd_seg(
                    VmcsField::GuestEsSelector,
                    VmcsField::GuestEsBase,
                    VmcsField::GuestEsLimit,
                    VmcsField::GuestEsAccessRights,
                )?,
                cs: rd_seg(
                    VmcsField::GuestCsSelector,
                    VmcsField::GuestCsBase,
                    VmcsField::GuestCsLimit,
                    VmcsField::GuestCsAccessRights,
                )?,
                ss: rd_seg(
                    VmcsField::GuestSsSelector,
                    VmcsField::GuestSsBase,
                    VmcsField::GuestSsLimit,
                    VmcsField::GuestSsAccessRights,
                )?,
                ds: rd_seg(
                    VmcsField::GuestDsSelector,
                    VmcsField::GuestDsBase,
                    VmcsField::GuestDsLimit,
                    VmcsField::GuestDsAccessRights,
                )?,
                fs: rd_seg(
                    VmcsField::GuestFsSelector,
                    VmcsField::GuestFsBase,
                    VmcsField::GuestFsLimit,
                    VmcsField::GuestFsAccessRights,
                )?,
                gs: rd_seg(
                    VmcsField::GuestGsSelector,
                    VmcsField::GuestGsBase,
                    VmcsField::GuestGsLimit,
                    VmcsField::GuestGsAccessRights,
                )?,
                ldtr: rd_seg(
                    VmcsField::GuestLdtrSelector,
                    VmcsField::GuestLdtrBase,
                    VmcsField::GuestLdtrLimit,
                    VmcsField::GuestLdtrAccessRights,
                )?,
                tr: rd_seg(
                    VmcsField::GuestTrSelector,
                    VmcsField::GuestTrBase,
                    VmcsField::GuestTrLimit,
                    VmcsField::GuestTrAccessRights,
                )?,
                gdtr_base: rd(VmcsField::GuestGdtrBase)?,
                gdtr_limit: rd(VmcsField::GuestGdtrLimit)? as u32,
                idtr_base: rd(VmcsField::GuestIdtrBase)?,
                idtr_limit: rd(VmcsField::GuestIdtrLimit)? as u32,
                activity_state: rd(VmcsField::GuestActivityState)? as u32,
                interruptibility_state: rd(VmcsField::GuestInterruptibilityState)? as u32,
                pending_irqs: self.irq_injector.raw_pending_irqs(),
                pending_nmi: self.irq_injector.pending_nmi(),
            },
            dirty_4k_gpas: dirty.dirty_4k_gpas,
            dirty_2m_gpas: dirty.dirty_2m_gpas,
        })
    }

    /// Executes the loaded guest until `HLT`, error, or `max_exits`, collecting exit telemetry.
    pub fn run_probe_loop(&mut self, max_exits: u32) -> VtxProbeReport {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(1024);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut io_bytes: Vec<u8> = Vec::with_capacity(32);
        let mut vmcall_nr: Option<u64> = None;
        let mut vmcall_arg: Option<u64> = None;
        let mut halted = false;
        let mut vm_error: Option<u32> = None;
        let mut error: Option<String> = None;
        let mut last_exit_reason: Option<u16> = None;

        while exits < max_exits {
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                if status == 2 {
                    vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!("VMLAUNCH/VMRESUME failed (VMfailValid, err={vm_error:?})"),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    error = Some(format!(
                        "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                    break;
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let leaf = self.regs.rax as u32;
                    let subleaf = self.regs.rcx as u32;
                    let (eax, ebx, mut ecx, edx) = ring0::cpuid_read(leaf, subleaf);
                    if leaf == 1 {
                        // Hide VMX from the probe guest.
                        ecx &= !(1 << 5);
                    }
                    self.regs.rax = eax as u64;
                    self.regs.rbx = ebx as u64;
                    self.regs.rcx = ecx as u64;
                    self.regs.rdx = edx as u64;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    match io.direction {
                        IoDirection::Out => {
                            if io.port == VTX_PROBE_SERIAL_PORT
                                && io.size == IoAccessSize::Byte1
                                && !io.is_string
                                && io_bytes.len() < VTX_PROBE_MAX_IO_BYTES
                            {
                                io_bytes.push((self.regs.rax & 0xFF) as u8);
                            }
                        }
                        IoDirection::In => {
                            let val: u64 = if io.port == VTX_PROBE_SERIAL_PORT + 5 {
                                0x20
                            } else {
                                0xFF
                            };
                            match io.size {
                                IoAccessSize::Byte1 => {
                                    self.regs.rax = (self.regs.rax & !0xFF) | (val & 0xFF);
                                }
                                IoAccessSize::Word2 => {
                                    self.regs.rax = (self.regs.rax & !0xFFFF) | (val & 0xFFFF);
                                }
                                IoAccessSize::Dword4 => {
                                    self.regs.rax = val & 0xFFFF_FFFF;
                                }
                            }
                        }
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        error = Some(format!("failed to decode MSR exit {decoded:?}"));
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
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            error = Some(format!(
                                "unexpected guest WRMSR to {:#x} (val={:?})",
                                msr_info.msr, msr_info.write_value
                            ));
                            break;
                        }
                    }
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    vmcall_nr = Some(args.nr);
                    vmcall_arg = Some(args.arg0);
                    self.regs.rax = 0;
                }
                VmxExitReason::Hlt => {
                    halted = true;
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    }
                    break;
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    error = Some(format!(
                        "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                        info.read,
                        info.write,
                        info.execute,
                        info.is_not_present(),
                        info.is_write_protect()
                    ));
                    break;
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                other => {
                    error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }

        if error.is_none() && !halted {
            error = Some(format!(
                "VT-x probe exceeded max_exits ({max_exits}) without HLT (intr_exits={intr_exits}, last_exit={last_exit_reason:?})"
            ));
        }

        let io_out = String::from_utf8_lossy(&io_bytes).into_owned();
        let ok = error.is_none()
            && halted
            && cpuid_exits >= 1
            && io_out == VTX_PROBE_EXPECTED_IO
            && vmcall_nr == Some(VTX_PROBE_VMCALL_NR)
            && vmcall_arg == Some(VTX_PROBE_VMCALL_ARG);
        if error.is_none() && !ok {
            error = Some(format!(
                "VT-x probe assertion mismatch: halted={halted} cpuid_exits={cpuid_exits} io_out={io_out:?} vmcall=({vmcall_nr:?}, {vmcall_arg:?})"
            ));
        }

        VtxProbeReport {
            supported: true,
            ok,
            exits,
            intr_exits,
            cpuid_exits,
            io_out,
            vmcall_arg,
            halted,
            vm_error,
            error,
        }
    }

    pub(super) fn read_guest_gpa_slice(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(done), take);
            }
            done += take;
        }
        true
    }

    pub(super) fn write_guest_gpa_slice(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur_gpa) = gpa.checked_add(done as u64) else {
                return false;
            };
            let Some(hpa) = self.ept_translate_gpa(cur_gpa) else {
                return false;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gpa as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(page_rem);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }

    pub(super) fn dispatch_virtio_mmio<S: VtxBlkStorage>(
        &mut self,
        virtio: &mut VtxVirtioBlk<S>,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !virtio.contains_gpa(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("VirtIO MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let off = gpa - virtio.mmio_base();
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access) as u32;
            let eff = virtio.mmio_write(off, width, written);
            bus.set_ioapic_irq(virtio.gsi(), eff.irq_level);
            if eff.notify_queue == Some(0) {
                let qres = virtio.process_queue(
                    |g, d| self.read_guest_gpa_slice(g, d),
                    |g, s| self.write_guest_gpa_slice(g, s),
                );
                bus.set_ioapic_irq(virtio.gsi(), qres.irq_level);
            }
        } else {
            let val = u64::from(virtio.mmio_read(off, width));
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded VirtIO MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    pub(super) fn dispatch_device_pio(&mut self, bus: &mut VtxDeviceBus, io: IoExitInfo) {
        let width: u8 = match io.size {
            IoAccessSize::Byte1 => 1,
            IoAccessSize::Word2 => 2,
            IoAccessSize::Dword4 => 4,
        };
        match io.direction {
            IoDirection::Out => {
                if !io.is_string {
                    let mask = match io.size {
                        IoAccessSize::Byte1 => 0xFF,
                        IoAccessSize::Word2 => 0xFFFF,
                        IoAccessSize::Dword4 => 0xFFFF_FFFF,
                    };
                    bus.pio_out(io.port, width, (self.regs.rax & mask) as u32);
                }
            }
            IoDirection::In => {
                let val = u64::from(bus.pio_in(io.port, width));
                match io.size {
                    IoAccessSize::Byte1 => {
                        self.regs.rax = (self.regs.rax & !0xFF) | (val & 0xFF);
                    }
                    IoAccessSize::Word2 => {
                        self.regs.rax = (self.regs.rax & !0xFFFF) | (val & 0xFFFF);
                    }
                    IoAccessSize::Dword4 => {
                        self.regs.rax = val & 0xFFFF_FFFF;
                    }
                }
            }
        }
    }

    pub(super) fn dispatch_device_mmio(
        &mut self,
        bus: &mut VtxDeviceBus,
        gpa: u64,
        guest_rip: u64,
    ) -> Result<bool, String> {
        if !bus.handles_mmio(gpa) {
            return Ok(false);
        }
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let mut insn_buf = [0u8; 15];
        let n = self.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
        let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
            format!("device MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
        })?;
        let width = access.width.bytes() as u8;
        if access.is_write {
            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
            let written = extract_mmio_store(reg_val, &access);
            if !bus.mmio_write(gpa, width, written) {
                return Ok(false);
            }
        } else {
            let Some(val) = bus.mmio_read(gpa, width) else {
                return Ok(false);
            };
            if let Some(reg) = access.reg {
                let old = self.regs.read_mmio_reg(reg);
                self.regs
                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
            }
        }
        let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
            format!(
                "invalid decoded device MMIO insn_len={} at rip={guest_rip:#x}",
                access.insn_len
            )
        })?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
        Ok(true)
    }

    pub(super) fn handle_interruptible_hlt(
        &mut self,
        bus: &mut VtxDeviceBus,
        last_ns: &mut u64,
        guest_rip: u64,
        inst_len: u32,
        max_wait_ns: u64,
    ) -> Result<bool, String> {
        let guest_rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0x2);
        if (guest_rflags & RFLAGS_IF_BIT) == 0 {
            if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            }
            return Ok(true);
        }

        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| format!("invalid HLT insn_len={inst_len} at rip={guest_rip:#x}"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|err| format!("VMWRITE(GuestRip) after HLT failed: {err:?}"))?;

        // Completing HLT ends any STI / MOV-SS interrupt shadow before VM-entry IRQ injection.
        let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
        let cleared = intr_state & !u64::from(INTR_BLOCK_STI | INTR_BLOCK_MOV_SS);
        if cleared != intr_state {
            unsafe { vmwrite(VmcsField::GuestInterruptibilityState, cleared) }
                .map_err(|err| format!("VMWRITE(GuestInterruptibilityState) failed: {err:?}"))?;
        }

        let now0 = cpu::now_nanos();
        let d0 = now0.saturating_sub(*last_ns);
        *last_ns = now0;
        bus.poll_interrupts(d0, &mut self.irq_injector);
        if self.irq_injector.has_pending() {
            return Ok(false);
        }
        if !bus.has_armed_timer() {
            return Ok(true);
        }

        let deadline = now0.saturating_add(max_wait_ns);
        while !self.irq_injector.has_pending() {
            let now = cpu::now_nanos();
            let delta = now.saturating_sub(*last_ns);
            *last_ns = now;
            bus.poll_interrupts(delta, &mut self.irq_injector);
            if self.irq_injector.has_pending() {
                return Ok(false);
            }
            if now >= deadline {
                return Err(format!(
                    "VT-x guest HLT timed out after {} us waiting for virtual timer IRQ",
                    max_wait_ns / 1_000
                ));
            }
            core::hint::spin_loop();
        }
        Ok(false)
    }

    pub(super) fn run_linux_loop(
        &mut self,
        path: &str,
        initrd_bytes: usize,
        max_exits: u32,
    ) -> VtxLinuxBootReport {
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
        // Mount at `0xD000_1000` (GSI 5) to match `guest_kernel::DEVICES` (`4K@0xd0001000:5`).
        let mut virtio_blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut cpuid_exits = 0u32;
        let mut io_exits = 0u32;
        let mut msr_exits = 0u32;
        let mut halted = false;
        let mut vm_error: Option<u32> = None;
        let mut error: Option<String> = None;
        let mut last_exit_reason: Option<u16> = None;
        let mut shadow_msrs = ShadowMsrMap::new();
        let mut xstate = VtxGuestXstateRunner::new();

        while exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                error = Some(format!(
                    "VT-x Linux guest exceeded wall timeout ({} ms) at exits={exits} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = xstate.prepare_entry_events(self) {
                error = Some(err);
                break;
            }

            syscall_msrs.load_guest();
            let status = xstate.enter_guest(self);
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                if status == 2 {
                    vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!("VMLAUNCH/VMRESUME failed (VMfailValid, err={vm_error:?})"),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    error = Some(format!(
                        "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                    break;
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    continue;
                }
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Cpuid => {
                    cpuid_exits += 1;
                    let (eax, ebx, ecx, edx) = filter_linux_cpuid_xstate(
                        self.regs.rax as u32,
                        self.regs.rcx as u32,
                        xstate.cpuid_policy(),
                    );
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::Xsetbv => {
                    if !xstate.handle_xsetbv(&self.regs) {
                        continue;
                    }
                }
                VmxExitReason::IoInstruction => {
                    io_exits += 1;
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                        break;
                    };
                    self.dispatch_device_pio(&mut bus, io);
                    if bus.reset_requested() {
                        halted = true;
                        break;
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    msr_exits += 1;
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        error = Some(format!("failed to decode MSR exit {decoded:?}"));
                        break;
                    };
                    self.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
                }
                VmxExitReason::Vmcall => {
                    self.regs.rax = 0;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Hlt => {
                    match self.handle_interruptible_hlt(
                        &mut bus,
                        &mut last_ns,
                        guest_rip,
                        inst_len,
                        VTX_HLT_TIMER_WAIT_CAP_NS,
                    ) {
                        Ok(true) => {
                            halted = true;
                            break;
                        }
                        Ok(false) => continue,
                        Err(_) => {
                            halted = true;
                            break;
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let info = EptViolationInfo::from_qualification(qual);
                    match self.dispatch_virtio_mmio(&mut virtio_blk, &mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            error = Some(err);
                            break;
                        }
                    }
                    match self.dispatch_device_mmio(&mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {
                            error = Some(format!(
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
                            error = Some(err);
                            break;
                        }
                    }
                }
                VmxExitReason::EptMisconfiguration => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                    break;
                }
                VmxExitReason::TripleFault => {
                    // `reboot=t` invokes a triple fault on `SYS_reboot(LINUX_REBOOT_CMD_RESTART)`.
                    let serial = String::from_utf8_lossy(bus.serial_bytes());
                    if serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end())
                        || serial.contains("Restarting system")
                    {
                        halted = true;
                    } else {
                        error = Some(format!(
                            "unexpected VM-exit TripleFault at rip={guest_rip:#x}"
                        ));
                    }
                    break;
                }
                other => {
                    error = Some(format!(
                        "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }

        let dirty = self.harvest_dirty_pages(true).unwrap_or_default();
        let serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
        let virtio_blk_detected = serial.contains("virtio_blk")
            || serial.contains("[vda]")
            || virtio_blk.stats().requests_ok > 0;
        let userspace_reached = serial.contains(VTX_LINUX_USERSPACE_BANNER.trim_end());
        if error.is_none() && serial.is_empty() && !halted {
            error = Some(format!(
                "VT-x Linux guest produced no serial output in {exits} exits (intr_exits={intr_exits}, last_exit={last_exit_reason:?})"
            ));
        }
        let ok = error.is_none() && (!serial.is_empty() || halted);
        VtxLinuxBootReport {
            supported: true,
            ok,
            path: String::from(path),
            vpid: self.vpid,
            ept_ad_enabled: self.ept.ad_enabled(),
            dirty_4k_pages: dirty.dirty_4k_gpas.len(),
            dirty_2m_pages: dirty.dirty_2m_gpas.len(),
            dirty_bytes: dirty.dirty_bytes(),
            exits,
            intr_exits,
            cpuid_exits,
            io_exits,
            msr_exits,
            initrd_bytes,
            virtio_requests_ok: virtio_blk.stats().requests_ok,
            virtio_blk_detected,
            userspace_reached,
            halted,
            serial,
            vm_error,
            error,
            arena_bytes_after: 0,
        }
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

/// Runs the 64-bit Intel VT-x/EPT guest probe, returning `(http_status, json_body)`.
///
/// On AMD or non-VMX CPUs, returns HTTP `501 Not Implemented` with structured JSON without
/// executing any VMX instruction or raising `#GP`.
pub fn run_vtx_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let report = VtxProbeReport {
            supported: false,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(format!("Intel VT-x unavailable: {reason}")),
        };
        return ("501 Not Implemented", format_probe_report_json(&report));
    }

    let Some(caps) = probe_info.caps else {
        let report = VtxProbeReport {
            supported: false,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(String::from(
                "Intel VT-x unavailable: capability snapshot missing",
            )),
        };
        return ("501 Not Implemented", format_probe_report_json(&report));
    };

    let report = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS),
        Err(err) => VtxProbeReport {
            supported: true,
            ok: false,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_out: String::new(),
            vmcall_arg: None,
            halted: false,
            vm_error: None,
            error: Some(err),
        },
    };
    let status = if report.ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, format_probe_report_json(&report))
}

/// Runs two consecutive on-demand 64-bit Intel VT-x/EPT guests followed by an intentional
/// unmapped-GPA hardware EPT violation fault-containment guest, proving repeatable launch,
/// hardware fault isolation, and 0-byte arena/EPT/VMCS leakage (`POST /vm/vtx_ondemand_guest`).
pub fn run_vtx_ondemand_guest_cycle() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let mut out = serde_json::json!({
            "supported": false,
            "ok": false,
            "error": format!("Intel VT-x unavailable: {reason}"),
            "arena_bytes_after": mem::vm_arena_used_bytes(),
        })
        .to_string();
        out.push('\n');
        return ("501 Not Implemented", out);
    }
    let Some(caps) = probe_info.caps else {
        let mut out = serde_json::json!({
            "supported": false,
            "ok": false,
            "error": "Intel VT-x unavailable: capability snapshot missing",
            "arena_bytes_after": mem::vm_arena_used_bytes(),
        })
        .to_string();
        out.push('\n');
        return ("501 Not Implemented", out);
    };

    let arena_before = mem::vm_arena_used_bytes();
    let (run1, vpid1) = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => {
            let vpid = vcpu.vpid();
            let rep = vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS);
            drop(vcpu);
            (rep, vpid)
        }
        Err(err) => {
            let mut out = serde_json::json!({
                "supported": true,
                "ok": false,
                "error": format!("run1 setup failed: {err}"),
                "arena_bytes_after": mem::vm_arena_used_bytes(),
            })
            .to_string();
            out.push('\n');
            return ("500 Internal Server Error", out);
        }
    };
    let arena_after_run1 = mem::vm_arena_used_bytes();

    let (run2, vpid2) = match VtxVcpu::new_probe(caps) {
        Ok(mut vcpu) => {
            let vpid = vcpu.vpid();
            let rep = vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS);
            drop(vcpu);
            (rep, vpid)
        }
        Err(err) => {
            let mut out = serde_json::json!({
                "supported": true,
                "ok": false,
                "error": format!("run2 setup failed: {err}"),
                "arena_bytes_after": mem::vm_arena_used_bytes(),
            })
            .to_string();
            out.push('\n');
            return ("500 Internal Server Error", out);
        }
    };
    let arena_after_run2 = mem::vm_arena_used_bytes();

    let (fault_rep, vpid_fault) = match VtxVcpu::new_ept_fault_probe(caps) {
        Ok(mut vcpu) => {
            let vpid = vcpu.vpid();
            let rep = vcpu.run_probe_loop(VTX_PROBE_MAX_EXITS);
            drop(vcpu);
            (rep, vpid)
        }
        Err(err) => {
            let mut out = serde_json::json!({
                "supported": true,
                "ok": false,
                "error": format!("fault probe setup failed: {err}"),
                "arena_bytes_after": mem::vm_arena_used_bytes(),
            })
            .to_string();
            out.push('\n');
            return ("500 Internal Server Error", out);
        }
    };
    let arena_after_fault = mem::vm_arena_used_bytes();

    let fault_err = fault_rep.error.as_deref().unwrap_or("");
    let expected_gpa_tag = format!("GPA {:#x}", VTX_FAULT_PROBE_UNMAPPED_GPA);
    let fault_trapped = !fault_rep.ok
        && fault_err.contains("EPT violation")
        && fault_err.contains(&expected_gpa_tag)
        && fault_err.contains("w=true")
        && fault_err.contains("not_present=true")
        && fault_rep.io_out == VTX_FAULT_PROBE_EXPECTED_IO;
    let leaked_bytes = arena_after_fault.saturating_sub(arena_before);
    let ok = run1.ok
        && run2.ok
        && fault_trapped
        && arena_after_run1 == arena_before
        && arena_after_run2 == arena_before
        && leaked_bytes == 0;

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "backend": HardwareVirtBackend::IntelVtxEpt.as_str(),
        "run1_ok": run1.ok,
        "run1_exits": run1.exits,
        "run1_io_out": run1.io_out,
        "run1_vmcall_arg": run1.vmcall_arg,
        "run1_vpid": vpid1,
        "run2_ok": run2.ok,
        "run2_exits": run2.exits,
        "run2_io_out": run2.io_out,
        "run2_vmcall_arg": run2.vmcall_arg,
        "run2_vpid": vpid2,
        "fault_trapped": fault_trapped,
        "fault_gpa": VTX_FAULT_PROBE_UNMAPPED_GPA,
        "fault_io_out": fault_rep.io_out,
        "fault_vpid": vpid_fault,
        "fault_detail": fault_rep.error,
        "arena_bytes_before": arena_before,
        "arena_bytes_after_run1": arena_after_run1,
        "arena_bytes_after_run2": arena_after_run2,
        "arena_bytes_after_fault": arena_after_fault,
        "leaked_bytes": leaked_bytes,
    })
    .to_string();
    out.push('\n');
    let status = if ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, out)
}

fn format_probe_report_json(report: &VtxProbeReport) -> String {
    let mut out = serde_json::json!({
        "supported": report.supported,
        "ok": report.ok,
        "exits": report.exits,
        "intr_exits": report.intr_exits,
        "cpuid_exits": report.cpuid_exits,
        "io_out": report.io_out,
        "vmcall_arg": report.vmcall_arg,
        "halted": report.halted,
        "vm_error": report.vm_error,
        "error": report.error,
    })
    .to_string();
    out.push('\n');
    out
}

pub(super) fn read_vtx_boot_file(path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    if let Some(esp_rel) = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"))
    {
        crate::fat32::read_file(esp_rel, max_bytes).map_err(|e| format!("fat32 read {path}: {e}"))
    } else if path.contains(':') {
        crate::ext4::read_file_all(path, max_bytes)
    } else {
        crate::fat32::read_file(path, max_bytes).map_err(|e| format!("fat32 read {path}: {e}"))
    }
}

/// Boots a 64-bit Linux `bzImage` guest directly under Intel VT-x + EPT (`POST /vm/vtx_boot_linux`).
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without allocating guest
/// RAM or executing any VMX instruction.
pub fn boot_linux_bzimage_vtx(
    path: &str,
    initrd_path: Option<&str>,
    mem_mib: usize,
    max_exits: u32,
    cmdline: Option<&str>,
) -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let report = VtxLinuxBootReport {
            supported: false,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(format!("Intel VT-x unavailable: {reason}")),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        return ("501 Not Implemented", format_linux_report_json(&report));
    }
    let Some(caps) = probe_info.caps else {
        let report = VtxLinuxBootReport {
            supported: false,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(String::from(
                "Intel VT-x unavailable: capability snapshot missing",
            )),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        return ("501 Not Implemented", format_linux_report_json(&report));
    };

    let err_reply = |http: &'static str, msg: String| {
        let report = VtxLinuxBootReport {
            supported: true,
            ok: false,
            path: String::from(path),
            vpid: 0,
            ept_ad_enabled: false,
            dirty_4k_pages: 0,
            dirty_2m_pages: 0,
            dirty_bytes: 0,
            exits: 0,
            intr_exits: 0,
            cpuid_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            initrd_bytes: 0,
            virtio_requests_ok: 0,
            virtio_blk_detected: false,
            userspace_reached: false,
            halted: false,
            serial: String::new(),
            vm_error: None,
            error: Some(msg),
            arena_bytes_after: mem::vm_arena_used_bytes(),
        };
        (http, format_linux_report_json(&report))
    };

    let owned_bzimage: Vec<u8>;
    let bzimage: &[u8] = if path == guest_kernel::OWN {
        if EMBEDDED_LINUX_KERNEL.is_empty() {
            return err_reply(
                "422 Unprocessable Entity",
                String::from(guest_kernel::MISSING),
            );
        }
        EMBEDDED_LINUX_KERNEL
    } else {
        owned_bzimage = match read_vtx_boot_file(path, VTX_LINUX_MAX_BZIMAGE_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        };
        &owned_bzimage
    };

    let initrd = match initrd_path {
        Some("none") => Vec::new(),
        Some("builtin" | "") | None => build_vtx_linux_probe_initramfs(),
        Some(p) => match read_vtx_boot_file(p, VTX_LINUX_MAX_INITRD_BYTES) {
            Ok(bytes) => bytes,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        },
    };

    let cmdline_text =
        match guest_kernel::command_line(path, cmdline.unwrap_or(DEFAULT_VTX_LINUX_CMDLINE)) {
            Ok(line) => line,
            Err(err) => return err_reply("422 Unprocessable Entity", err),
        };

    let requested_bytes = mem_mib
        .saturating_mul(1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(bzimage, initrd.len(), &cmdline_text, requested_bytes) {
        Ok(p) => p,
        Err(err) => {
            return err_reply(
                "422 Unprocessable Entity",
                format!("invalid Linux bzImage boot plan: {err:?}"),
            );
        }
    };

    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => return err_reply("503 Service Unavailable", err),
    };
    if let Err(err) =
        plan.write_into_guest_ram(arena.as_mut_slice(), bzimage, &initrd, &cmdline_text)
    {
        return err_reply(
            "422 Unprocessable Entity",
            format!("failed to populate VT-x Linux guest RAM: {err:?}"),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: arena.phys_addr(),
            size: plan.ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return err_reply(
                "500 Internal Server Error",
                format!("failed to build VT-x Linux EPT plan: {err:?}"),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => return err_reply("500 Internal Server Error", err),
    };

    let clamped_exits = max_exits.clamp(64, 4_000_000);
    let mut report = match VtxVcpu::new_linux(caps, ept, arena, &plan) {
        Ok(mut vcpu) => vcpu.run_linux_loop(path, initrd.len(), clamped_exits),
        Err(err) => return err_reply("500 Internal Server Error", err),
    };
    // `vcpu` (and its `VmArenaGuard`) has already dropped before this line.
    report.arena_bytes_after = mem::vm_arena_used_bytes();
    let status = if report.ok {
        "200 OK"
    } else {
        "500 Internal Server Error"
    };
    (status, format_linux_report_json(&report))
}

fn format_linux_report_json(report: &VtxLinuxBootReport) -> String {
    let mut out = serde_json::json!({
        "supported": report.supported,
        "ok": report.ok,
        "path": report.path,
        "vpid": report.vpid,
        "ept_ad_enabled": report.ept_ad_enabled,
        "dirty_4k_pages": report.dirty_4k_pages,
        "dirty_2m_pages": report.dirty_2m_pages,
        "dirty_bytes": report.dirty_bytes,
        "exits": report.exits,
        "intr_exits": report.intr_exits,
        "cpuid_exits": report.cpuid_exits,
        "io_exits": report.io_exits,
        "msr_exits": report.msr_exits,
        "initrd_bytes": report.initrd_bytes,
        "virtio_requests_ok": report.virtio_requests_ok,
        "virtio_blk_detected": report.virtio_blk_detected,
        "userspace_reached": report.userspace_reached,
        "halted": report.halted,
        "serial_len": report.serial.len(),
        "serial": report.serial,
        "vm_error": report.vm_error,
        "error": report.error,
        "arena_bytes_after": report.arena_bytes_after,
    })
    .to_string();
    out.push('\n');
    out
}
// ============================================================================
// Live Linux Ring-3 Userspace Zygote Checkpoint & Dual-Clone CoW Fork Probe
// (`POST /vm/vtx_zygote_probe`)
// ============================================================================

#[repr(C)]
struct VtxXcr0Pair {
    host: u64,
    guest: u64,
}

// Preserves x87/MMX/SSE/XMM0..15/MXCSR across VM-entry and VM-exit when the host lacks
// XSAVE/AVX support.
#[inline(never)]
unsafe fn vtx_enter_guest_with_fx(
    regs: *mut VtxGuestRegs,
    launched: u64,
    host_fx: *mut crate::svm::XsaveState,
    guest_fx: *mut crate::svm::XsaveState,
) -> u64 {
    let status: u64;
    unsafe {
        core::arch::asm!(
            "fxsave64 [rdx]",
            "fxrstor64 [rcx]",
            "push rdx",
            "push rcx",
            "call {enter}",
            "pop rcx",
            "pop rdx",
            "fxsave64 [rcx]",
            "fxrstor64 [rdx]",
            enter = sym vtx_enter_guest,
            inout("rdi") regs => _,
            inout("rsi") launched => _,
            inout("rdx") host_fx => _,
            inout("rcx") guest_fx => _,
            lateout("rax") status,
            clobber_abi("sysv64"),
        );
    }
    status
}

// Preserves 832-byte x87/SSE/AVX XSAVE state (RFBM = 0x7) and switches hardware XCR0
// between host_xcr0 and guest_xcr0 across VM-entry/VM-exit so VT-x Linux guests can run
// x86-64-v3 (AVX/AVX2/FMA/F16C) binaries safely on Emerald Rapids and Granite Rapids.
#[inline(never)]
unsafe fn vtx_enter_guest_with_xsave(
    regs: *mut VtxGuestRegs,
    launched: u64,
    host_xs: *mut crate::svm::XsaveState,
    guest_xs: *mut crate::svm::XsaveState,
    host_xcr0: u64,
    guest_xcr0: u64,
) -> u64 {
    let xcr0 = VtxXcr0Pair {
        host: host_xcr0,
        guest: guest_xcr0,
    };
    let xcr0_ptr = &xcr0 as *const VtxXcr0Pair;
    let status: u64;
    unsafe {
        core::arch::asm!(
            "mov eax, 7",
            "xor edx, edx",
            "xsave64 [r8]",
            "mov eax, 7",
            "xor edx, edx",
            "xrstor64 [r9]",
            "mov rax, [r10 + 8]",
            "cmp rax, [r10 + 0]",
            "je 2f",
            "mov rdx, rax",
            "shr rdx, 32",
            "xor ecx, ecx",
            "xsetbv",
            "2:",
            "push r8",
            "push r9",
            "push r10",
            "sub rsp, 8",
            "call {enter}",
            "add rsp, 8",
            "pop r10",
            "pop r9",
            "pop r8",
            "mov r11, rax",
            "mov rax, [r10 + 0]",
            "cmp rax, [r10 + 8]",
            "je 3f",
            "mov rdx, rax",
            "shr rdx, 32",
            "xor ecx, ecx",
            "xsetbv",
            "3:",
            "mov eax, 7",
            "xor edx, edx",
            "xsave64 [r9]",
            "mov eax, 7",
            "xor edx, edx",
            "xrstor64 [r8]",
            "mov rax, r11",
            enter = sym vtx_enter_guest,
            inout("rdi") regs => _,
            inout("rsi") launched => _,
            inout("r8") host_xs => _,
            inout("r9") guest_xs => _,
            inout("r10") xcr0_ptr => _,
            lateout("rax") status,
            clobber_abi("sysv64"),
        );
    }
    status
}

pub(super) struct VtxGuestXstateRunner {
    host_xsave: Option<crate::svm::HostXsaveCaps>,
    host_xs: crate::svm::XsaveState,
    guest_xs: crate::svm::XsaveState,
    guest_xcr0: u64,
    pending_exception: bool,
}

impl VtxGuestXstateRunner {
    pub(super) fn new() -> Self {
        Self {
            host_xsave: crate::svm::probe_host_xsave_avx(),
            host_xs: crate::svm::XsaveState::reset_default(),
            guest_xs: crate::svm::XsaveState::reset_default(),
            guest_xcr0: 1,
            pending_exception: false,
        }
    }

    pub(super) fn cpuid_policy(&self) -> cranos_runtime::vtx_cpuid::VtxGuestXstate {
        match self.host_xsave {
            Some(caps) => {
                let guest_cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                cranos_runtime::vtx_cpuid::VtxGuestXstate::enabled(
                    guest_cr4,
                    self.guest_xcr0,
                    caps.host_sub1_eax,
                )
            }
            None => cranos_runtime::vtx_cpuid::VtxGuestXstate::disabled(),
        }
    }

    pub(super) fn prepare_entry_events(&mut self, vcpu: &mut VtxVcpu) -> Result<(), String> {
        if self.pending_exception {
            if vcpu.irq_injector.has_pending() {
                vcpu.set_window_exiting_bits(vcpu.irq_injector.desired_window_bits())?;
            }
            return Ok(());
        }
        vcpu.prepare_irq_injection().map(|_| ())
    }

    pub(super) fn enter_guest(&mut self, vcpu: &mut VtxVcpu) -> u64 {
        self.pending_exception = false;
        let regs = &mut vcpu.regs as *mut VtxGuestRegs;
        let launched = u64::from(vcpu.launched);
        let host_xs = &mut self.host_xs as *mut crate::svm::XsaveState;
        let guest_xs = &mut self.guest_xs as *mut crate::svm::XsaveState;
        match self.host_xsave {
            Some(caps) => unsafe {
                vtx_enter_guest_with_xsave(
                    regs,
                    launched,
                    host_xs,
                    guest_xs,
                    caps.host_xcr0,
                    self.guest_xcr0,
                )
            },
            None => unsafe { vtx_enter_guest_with_fx(regs, launched, host_xs, guest_xs) },
        }
    }

    // Validates guest XSETBV and updates guest_xcr0; returns true when GuestRip should advance,
    // or injects #GP(0) and returns false when the guest request is invalid.
    pub(super) fn handle_xsetbv(&mut self, regs: &VtxGuestRegs) -> bool {
        let cpl = (unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0) & 3) as u8;
        let guest_cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
        let valid = self.host_xsave.and_then(|caps| {
            if cpl != 0 || (guest_cr4 & (1 << 18)) == 0 {
                return None;
            }
            cranos_runtime::svm_xstate::validate_guest_xsetbv(
                regs.rcx as u32,
                regs.rax as u32,
                regs.rdx as u32,
                caps.host_xcr0,
            )
        });
        if let Some(new_xcr0) = valid {
            self.guest_xcr0 = new_xcr0;
            true
        } else {
            // Inject #GP(0): Valid (bit 31) | DeliverErrorCode (bit 11) | HardwareException (3 << 8) | 13.
            let gp_info = (1u64 << 31) | (1u64 << 11) | (3u64 << 8) | 13;
            unsafe {
                let _ = vmwrite(VmcsField::VmEntryIntrInfo, gp_info);
                let _ = vmwrite(VmcsField::VmEntryExceptionErrorCode, 0);
            }
            self.pending_exception = true;
            false
        }
    }
}

pub(super) fn filter_linux_cpuid_xstate(
    leaf: u32,
    subleaf: u32,
    xstate: cranos_runtime::vtx_cpuid::VtxGuestXstate,
) -> (u64, u64, u64, u64) {
    let raw = match leaf {
        0x4000_0000 | 0x5 | 0xA..=0x3FFF_FFFF | 0x8000_0009..=0x8000_FFFF => (0, 0, 0, 0),
        _ => ring0::cpuid_read(leaf, subleaf),
    };
    let (eax, ebx, ecx, edx) =
        cranos_runtime::vtx_cpuid::filter_vtx_linux_cpuid_xstate(leaf, subleaf, raw, xstate);
    (
        u64::from(eax),
        u64::from(ebx),
        u64::from(ecx),
        u64::from(edx),
    )
}

pub(super) fn filter_linux_cpuid(leaf: u32, subleaf: u32) -> (u64, u64, u64, u64) {
    filter_linux_cpuid_xstate(
        leaf,
        subleaf,
        cranos_runtime::vtx_cpuid::VtxGuestXstate::disabled(),
    )
}
