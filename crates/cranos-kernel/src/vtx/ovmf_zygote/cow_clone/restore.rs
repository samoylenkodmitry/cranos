use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::{APIC_BASE_EN, VirtualLapic};
use cranos_runtime::vtx_ept::{CR0_PE, CR0_PG, PROC_PAUSE_EXITING, VmcsField, VmxCapabilities};
use cranos_runtime::vtx_mmio::{VtxGuestSnapshot, VtxIrqInjector};
use cranos_runtime::vtx_ovmf_platform::{VtxLegacyPcPorts, VtxShadowMtrrs};
use cranos_runtime::vtx_ovmf_zygote::{VtxOvmfZygoteMeta, build_vtx_zygote_boot_disk};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::{
    AcpiPm, BochsVbe, FwCfg, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};

use crate::cpu;

use super::super::super::ept::{GuestRamBacking, SparseVmFramesGuard};
use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::{OvmfCowEptLayout, VmxRootGuard, VtxGuestRegs, vmread, vmwrite};
use super::super::vcpu_snap::build_ovmf_cow_ept;

pub(super) struct CloneRestoreSpec {
    pub(super) ram_chunks: usize,
    pub(super) fb_start: usize,
    pub(super) fb_chunks: usize,
    pub(super) fw_start: usize,
    pub(super) fw_chunks: usize,
    pub(super) flash_gpa: u64,
    pub(super) clone_id: u64,
    pub(super) utc: RtcUtc,
}

pub(super) struct ClonedVm {
    pub(super) vcpu: VtxVcpu,
    pub(super) dev: VtxOvmfDevices,
    pub(super) vpid: u16,
    pub(super) fork_us: u64,
}

pub(super) fn restore_clone_vm(
    caps: VmxCapabilities,
    vmx_root: &VmxRootGuard,
    reloaded_frames: &SparseVmFramesGuard,
    meta: &VtxOvmfZygoteMeta,
    decoded_vcpu0: &VtxGuestSnapshot,
    spec: CloneRestoreSpec,
) -> Result<ClonedVm, String> {
    let now_ns = cpu::now_nanos();
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);

    // Pre-clone isolated disk & ACPI scaffold (static templates); measure live snapshot-restore +
    // CoW EPT + VMCS creation as `cow_fork_us`!
    let ram_layout = GuestRamLayout::new(spec.ram_chunks * (PAGE_2M as usize));
    let acpi_cfg = GuestAcpiConfig::new(meta.vcpu_blobs.len().max(1) as u8, ram_layout);
    let mut fw_cfg = FwCfg::new(&acpi_cfg);
    let disk = build_vtx_zygote_boot_disk();

    let fork_t0 = cpu::now_nanos();
    let pci = VirtualPciBus::decode_snapshot(&meta.pci_blob)
        .map_err(|e| format!("clone pci decode: {e}"))?;
    let nvme = VirtualNvme::decode_snapshot(&meta.nvme_blob)
        .map_err(|e| format!("clone nvme decode: {e}"))?;
    let xhci = VirtualXhci::decode_snapshot(&meta.xhci_blob)
        .map_err(|e| format!("clone xhci decode: {e}"))?;
    let e1000 = VirtualE1000::decode_snapshot(&meta.e1000_blob)
        .map_err(|e| format!("clone e1000 decode: {e}"))?;
    let vbe =
        BochsVbe::decode_snapshot(&meta.vbe_blob).map_err(|e| format!("clone vbe decode: {e}"))?;
    let ioapic = VirtualIoapic::decode_snapshot(&meta.ioapic_blob)
        .map_err(|e| format!("clone ioapic decode: {e}"))?;
    let hpet = VirtualHpet::decode_snapshot(&meta.hpet_blob, now_ns)
        .map_err(|e| format!("clone hpet decode: {e}"))?;
    let acpi_pm = AcpiPm::decode_snapshot(&meta.acpi_pm_blob, now_ns)
        .map_err(|e| format!("clone acpi_pm decode: {e}"))?;
    let cmos = VirtualCmos::decode_snapshot(&meta.cmos_blob)
        .map_err(|e| format!("clone cmos decode: {e}"))?;
    fw_cfg
        .apply_snapshot(&meta.fw_cfg_blob)
        .map_err(|e| format!("clone fw_cfg decode: {e}"))?;
    let ps2 = Ps2Controller::decode_snapshot(&meta.ps2_blob)
        .map_err(|e| format!("clone ps2 decode: {e}"))?;
    let mtrrs = VtxShadowMtrrs::decode_snapshot(&meta.mtrrs_bytes)
        .map_err(|e| format!("clone mtrrs decode: {e}"))?;
    let mut lapic = VirtualLapic::for_pc_firmware(0, tsc_hz);
    let mut irr = [0u64; 4];
    let mut apic_base = VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8);
    if let Some(st) = meta.lapic_states.first() {
        lapic.restore_state(&st.lapic, now_tsc);
        irr = st.irr;
        apic_base = st.apic_base;
    }

    let clone_ept = build_ovmf_cow_ept(
        &caps,
        reloaded_frames,
        OvmfCowEptLayout {
            ram_chunks: spec.ram_chunks,
            fb_start: spec.fb_start,
            fb_chunks: spec.fb_chunks,
            bochs_fb_gpa: meta.bochs_fb_gpa,
            fw_start: spec.fw_start,
            fw_chunks: spec.fw_chunks,
            flash_gpa: spec.flash_gpa,
        },
    )?;
    let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu0.state.regs);
    clone_regs.rax = spec.clone_id;
    let mut clone_guest = decoded_vcpu0.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq = VtxIrqInjector::from_raw(
        decoded_vcpu0.state.pending_irqs,
        decoded_vcpu0.state.pending_nmi,
    );
    let vcpu = VtxVcpu::new_configured_inner(
        caps,
        clone_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(vmx_root),
    )?;
    unsafe {
        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
        if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
            let _ = vmwrite(
                VmcsField::ProcBasedVmExecControls,
                proc_ctls & !u64::from(PROC_PAUSE_EXITING),
            );
        }
    }
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    let dev = VtxOvmfDevices {
        pci,
        vbe,
        nvme,
        disk,
        xhci,
        e1000,
        ioapic,
        hpet,
        acpi_pm,
        cmos,
        fw_cfg,
        lapic,
        irr,
        apic_base,
        mtrrs,
        legacy: VtxLegacyPcPorts::default(),
        ps2,
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(256),
        bochs_fb_gpa: meta.bochs_fb_gpa,
        fb_frames: Vec::new(),
        utc: spec.utc,
    };

    Ok(ClonedVm {
        vcpu,
        dev,
        vpid,
        fork_us,
    })
}
