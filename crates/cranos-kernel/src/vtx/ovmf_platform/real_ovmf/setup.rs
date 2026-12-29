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
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, PROC_PAUSE_EXITING, VmcsField,
    VmxCapabilities,
};
use cranos_runtime::vtx_mmio::VtxIrqInjector;
use cranos_runtime::vtx_ovmf_platform::{VtxLegacyPcPorts, VtxShadowMtrrs, VtxUefiBootDisk};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_uefi_ovmf::uefi_reset_vector_guest_state;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};

use super::super::super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard};
use super::super::super::vcpu::VtxVcpu;
use super::super::super::vmx_ops::{VmxRootGuard, VtxGuestRegs, vmread, vmwrite};
use super::super::devices::{
    VTX_OVMF_FB_CHUNKS, VTX_OVMF_RAM_BYTES, VTX_OVMF_RAM_CHUNKS, VtxOvmfDevices,
};

pub(super) struct OvmfMemorySetup {
    pub(super) frames: SparseVmFramesGuard,
    pub(super) ept: EptTable,
    pub(super) fb_frames: Vec<u64>,
}

pub(super) fn build_ovmf_memory(
    caps: VmxCapabilities,
    fw_bytes: &[u8],
) -> Result<OvmfMemorySetup, String> {
    let fw_len = fw_bytes.len();
    let fw_aligned = (fw_len as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_chunks = (fw_aligned / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned;
    let fw_start_off = (fw_aligned as usize) - fw_len;
    let total_chunks = VTX_OVMF_RAM_CHUNKS + VTX_OVMF_FB_CHUNKS + fw_chunks;

    let frames = SparseVmFramesGuard::acquire(total_chunks)?;
    let fb_start = VTX_OVMF_RAM_CHUNKS;
    let fw_start = fb_start + VTX_OVMF_FB_CHUNKS;

    // Copy unmodified EDK2 OVMF firmware right-aligned to 4 GiB reset boundary.
    let mut copied = 0usize;
    while copied < fw_len {
        let off_in_window = fw_start_off + copied;
        let chunk_i = off_in_window / (PAGE_2M as usize);
        let off_in_chunk = off_in_window % (PAGE_2M as usize);
        let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
        let hpa = frames.frames[fw_start + chunk_i]
            .ok_or_else(|| format!("missing OVMF flash chunk {chunk_i}"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                fw_bytes.as_ptr().add(copied),
                (hpa as *mut u8).add(off_in_chunk),
                take,
            );
        }
        copied += take;
    }

    // Build EPT: 256 MiB RAM + 16 MiB Bochs LFB + 4 MiB RWX OVMF Flash.
    let mut ranges = Vec::with_capacity(total_chunks);
    for (idx, slot) in frames.frames.iter().enumerate().take(VTX_OVMF_RAM_CHUNKS) {
        let hpa = slot.ok_or_else(|| format!("missing OVMF RAM chunk {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let mut fb_frames = Vec::with_capacity(VTX_OVMF_FB_CHUNKS);
    for i in 0..VTX_OVMF_FB_CHUNKS {
        let hpa =
            frames.frames[fb_start + i].ok_or_else(|| format!("missing OVMF FB chunk {i}"))?;
        fb_frames.push(hpa);
        ranges.push(EptRangeRequest {
            guest_gpa: BOCHS_FB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    for i in 0..fw_chunks {
        let hpa =
            frames.frames[fw_start + i].ok_or_else(|| format!("missing OVMF flash chunk {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("OVMF EPT plan failed: {err:?}"))?;
    let ept = EptTable::from_plan(&caps, &plan)?;
    Ok(OvmfMemorySetup {
        frames,
        ept,
        fb_frames,
    })
}

pub(super) fn build_ovmf_devices(
    fb_frames: Vec<u64>,
    utc: RtcUtc,
    start_ns: u64,
    tsc_hz: u64,
) -> VtxOvmfDevices {
    let ram_layout = GuestRamLayout::new(VTX_OVMF_RAM_BYTES);
    let acpi_cfg = GuestAcpiConfig::new(1, ram_layout);
    let disk = VtxUefiBootDisk::build();
    let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
    VtxOvmfDevices {
        pci: VirtualPciBus::new(),
        vbe: BochsVbe::new(),
        nvme,
        disk,
        xhci: VirtualXhci::new(),
        e1000: VirtualE1000::new(true),
        ioapic: VirtualIoapic::new(0),
        hpet: VirtualHpet::new(start_ns),
        acpi_pm: AcpiPm::new(start_ns),
        cmos: VirtualCmos::new(ram_layout, 1),
        fw_cfg: FwCfg::new(&acpi_cfg),
        lapic: VirtualLapic::for_pc_firmware(0, tsc_hz),
        irr: [0u64; 4],
        apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8),
        mtrrs: VtxShadowMtrrs::new(),
        legacy: VtxLegacyPcPorts::default(),
        ps2: Ps2Controller::new(),
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(4096),
        bochs_fb_gpa: BOCHS_FB_GPA,
        fb_frames,
        utc,
    }
}

pub(super) fn create_ovmf_vcpu(
    caps: VmxCapabilities,
    ept: EptTable,
    vmx_root: &VmxRootGuard,
) -> Result<VtxVcpu, String> {
    let reset_guest = uefi_reset_vector_guest_state(&caps)
        .map_err(|err| format!("OVMF reset VMCS failed: {err:?}"))?;
    let vcpu = VtxVcpu::new_configured_inner(
        caps,
        ept,
        GuestRamBacking::ExternalBorrowed,
        reset_guest,
        VtxGuestRegs::default(),
        VtxIrqInjector::new(),
        Some(vmx_root),
    )?;
    // Shadow CR0.CD|CR0.NW so OVMF MtrrLib toggles stay fast without disabling host caches,
    // and disable PAUSE exiting so single-vCPU firmware spin/delay loops run natively!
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
    Ok(vcpu)
}
