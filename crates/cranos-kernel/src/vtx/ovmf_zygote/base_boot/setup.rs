use crate::cpu;
use crate::sync::SpinMutex;
use alloc::vec::Vec;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::{APIC_BASE_EN, VirtualLapic};
use cranos_runtime::vtx_ovmf_platform::{VtxLegacyPcPorts, VtxShadowMtrrs};
use cranos_runtime::vtx_ovmf_zygote::build_vtx_zygote_boot_disk;
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};

use super::super::super::ovmf_platform::VtxOvmfDevices;

pub(super) fn build_devices(
    ram_bytes: u64,
    vcpu_count: u8,
    tsc_hz: u64,
    fb_frames: Vec<u64>,
    utc: RtcUtc,
) -> SpinMutex<VtxOvmfDevices> {
    let ram_layout = GuestRamLayout::new(ram_bytes as usize);
    let acpi_cfg = GuestAcpiConfig::new(vcpu_count, ram_layout);
    let start_ns = cpu::now_nanos();
    let disk = build_vtx_zygote_boot_disk();
    let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
    SpinMutex::new(VtxOvmfDevices {
        pci: VirtualPciBus::new(),
        vbe: BochsVbe::new(),
        nvme,
        disk,
        xhci: VirtualXhci::new(),
        e1000: VirtualE1000::new(true),
        ioapic: VirtualIoapic::new(0),
        hpet: VirtualHpet::new(start_ns),
        acpi_pm: AcpiPm::new(start_ns),
        cmos: VirtualCmos::new(ram_layout, vcpu_count),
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
    })
}
