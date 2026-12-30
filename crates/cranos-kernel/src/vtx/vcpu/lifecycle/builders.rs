use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, MSR_IA32_VMX_MISC,
    PIN_VMX_PREEMPTION_TIMER, PROC_PAUSE_EXITING, VTX_PROBE_CODE_GPA, VTX_PROBE_GDT_GPA,
    VTX_PROBE_PML4_GPA, VTX_PROBE_STACK_TOP_GPA, VTX_PROBE_TSS_GPA, VmcsField, VmcsGuestState,
    VmxCapabilities, VtxLinuxBootPlan, populate_vtx_ept_fault_probe_ram,
    populate_vtx_probe_guest_ram,
};
use cranos_runtime::vtx_mmio::{VtxGuestSnapshot, VtxIrqInjector};

use crate::vtx::ept::{EptTable, GuestRam2M, GuestRamBacking, VmArenaGuard};
use crate::vtx::vmx_ops::{VmxRootGuard, VtxGuestRegs, vmread, vmwrite};
use crate::{cpu, idt};

use super::state::VtxVcpu;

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

    fn from_snapshot_cow_inner(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
        shared_root: Option<&VmxRootGuard>,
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
            shared_root,
        )
    }

    pub(in crate::vtx) fn from_snapshot_cow(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
    ) -> Result<Self, String> {
        Self::from_snapshot_cow_inner(caps, snapshot, base_ram_hpa, base_ram_bytes, None)
    }

    pub(in crate::vtx) fn from_snapshot_cow_pooled(
        caps: VmxCapabilities,
        snapshot: &VtxGuestSnapshot,
        base_ram_hpa: u64,
        base_ram_bytes: usize,
        root: &VmxRootGuard,
    ) -> Result<Self, String> {
        Self::from_snapshot_cow_inner(caps, snapshot, base_ram_hpa, base_ram_bytes, Some(root))
    }
}
