use cranos_runtime::vtx_pci_smp_linux::{
    IOAPIC_IDX_REDTBL_BASE, IOAPIC_REG_IOREGSEL, IOAPIC_REG_IOWIN, VTX_IOAPIC_MMIO_BASE,
    VTX_PCI_MSI_CAP_OFF, VTX_PCI_MSIX_CAP_OFF, VTX_PCIE_ECAM_BASE, VtxPciEcam,
    verify_vtx_acpi_tables,
};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest};

use crate::sync::SpinMutex;
use crate::vtx::ept::SparseVmFramesGuard;
use crate::vtx::smp_vm::linux_vcpu::SmpLinuxSharedDevices;

pub(super) struct PlatformDeviceAudit {
    pub(super) acpi_verified: bool,
    pub(super) ioapic_verified: bool,
    pub(super) pcie_ecam_verified: bool,
    pub(super) balloon_mmio_probed: bool,
    pub(super) linux_balloon_driver_ok: bool,
}

pub(super) fn verify_platform_devices(
    sparse: &SparseVmFramesGuard,
    smp_guest: &SpinMutex<VtxSmpGuest>,
    shared_devs: &SpinMutex<SmpLinuxSharedDevices>,
) -> PlatformDeviceAudit {
    let acpi_info = verify_vtx_acpi_tables(|gpa, dst| sparse.read_gpa(gpa, dst));
    let acpi_verified = acpi_info.is_some_and(|i| {
        i.vcpu_count == 2
            && i.lapic_addr == VTX_LAPIC_MMIO_BASE as u32
            && i.ioapic_addr == VTX_IOAPIC_MMIO_BASE as u32
            && i.ecam_base == VTX_PCIE_ECAM_BASE
            && i.fadt_hw_reduced
            && i.iso_count == 2
    });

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
    let ioapic_verified = fired && blocked;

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
    let pcie_ecam_verified = hb_id == 0x29C0_8086
        && bar0_mask == 0xFFFF_0000
        && bar0_set == 0xC220_0000
        && msi_ok
        && msix_ok;

    PlatformDeviceAudit {
        acpi_verified,
        ioapic_verified,
        pcie_ecam_verified,
        balloon_mmio_probed: d.balloon_mmio_accesses > 0,
        linux_balloon_driver_ok: d.balloon.driver_ok(),
    }
}
