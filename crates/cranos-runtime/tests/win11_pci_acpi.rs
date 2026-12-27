use cranos_runtime::guest_acpi::{
    ACPI_ECAM_BASE, ACPI_ECAM_SIZE, GuestAcpiConfig, build_guest_acpi,
};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::virtual_e1000::{
    E1000_DEVICE_ID, E1000_EEPROM_CHECKSUM, E1000_REVISION_ID, E1000_SUBSYS_DEVICE_ID,
    E1000_SUBSYS_VENDOR_ID, E1000_VENDOR_ID, VIRTUAL_E1000_BAR0_GPA, VIRTUAL_E1000_BAR0_SIZE,
    VIRTUAL_E1000_GSI, VIRTUAL_E1000_IO_BAR, VIRTUAL_E1000_IO_SIZE, VirtualE1000,
};
use cranos_runtime::virtual_nvme::{
    NvmeBackend, NvmeGuestMem, VIRTUAL_NVME_BAR0_GPA, VIRTUAL_NVME_BAR0_SIZE, VirtualNvme,
};
use cranos_runtime::virtual_pci::{
    MsiDelivery, NVME_MSI_CAP_OFF, PCI_CAP_ID_MSI, PCI_CMD_INTX_DISABLE, PCI_CMD_IO_ENABLE,
    PCI_CMD_MEM_ENABLE, PCI_STATUS_CAP_LIST, VirtualPciBus,
};
use cranos_runtime::virtual_xhci::{VIRTUAL_XHCI_BAR0_GPA, VIRTUAL_XHCI_BAR0_SIZE};

fn ecam_off(dev: u8, reg: u16) -> u64 {
    (u64::from(dev) << 15) | u64::from(reg)
}

fn cf8_addr(dev: u8, reg: u16) -> u32 {
    0x8000_0000 | (u32::from(dev) << 11) | u32::from(reg & !3)
}

#[test]
fn dsdt_contains_valid_pci0_prt_for_nvme_inta_gsi_11_and_clean_windows() {
    let ram = GuestRamLayout::new(4096 << 20);
    let cfg = GuestAcpiConfig::new(1, ram);
    assert!(
        VIRTUAL_NVME_BAR0_GPA >= u64::from(cfg.pci_mmio32_start)
            && VIRTUAL_NVME_BAR0_GPA + VIRTUAL_NVME_BAR0_SIZE - 1 <= u64::from(cfg.pci_mmio32_end),
        "default NVMe BAR0 must lie strictly inside PCI0 32-bit _CRS window"
    );
    const {
        assert!(
            VIRTUAL_NVME_BAR0_GPA + VIRTUAL_NVME_BAR0_SIZE <= ACPI_ECAM_BASE
                || VIRTUAL_NVME_BAR0_GPA >= ACPI_ECAM_BASE + ACPI_ECAM_SIZE,
            "default NVMe BAR0 must not overlap ECAM"
        );
    }
    assert!(
        VIRTUAL_XHCI_BAR0_GPA >= u64::from(cfg.pci_mmio32_start)
            && VIRTUAL_XHCI_BAR0_GPA + VIRTUAL_XHCI_BAR0_SIZE - 1 <= u64::from(cfg.pci_mmio32_end),
        "default xHCI BAR0 must lie strictly inside PCI0 32-bit _CRS window"
    );
    const {
        assert!(
            VIRTUAL_XHCI_BAR0_GPA + VIRTUAL_XHCI_BAR0_SIZE <= ACPI_ECAM_BASE
                || VIRTUAL_XHCI_BAR0_GPA >= ACPI_ECAM_BASE + ACPI_ECAM_SIZE,
            "default xHCI BAR0 must not overlap ECAM"
        );
        assert!(
            VIRTUAL_XHCI_BAR0_GPA + VIRTUAL_XHCI_BAR0_SIZE <= VIRTUAL_NVME_BAR0_GPA
                || VIRTUAL_XHCI_BAR0_GPA >= VIRTUAL_NVME_BAR0_GPA + VIRTUAL_NVME_BAR0_SIZE,
            "default xHCI BAR0 must not overlap NVMe BAR0"
        );
    }
    assert!(
        VIRTUAL_E1000_BAR0_GPA >= u64::from(cfg.pci_mmio32_start)
            && VIRTUAL_E1000_BAR0_GPA + VIRTUAL_E1000_BAR0_SIZE - 1
                <= u64::from(cfg.pci_mmio32_end),
        "default e1000 BAR0 must lie strictly inside PCI0 32-bit _CRS window"
    );
    const {
        assert!(
            VIRTUAL_E1000_BAR0_GPA + VIRTUAL_E1000_BAR0_SIZE <= ACPI_ECAM_BASE
                || VIRTUAL_E1000_BAR0_GPA >= ACPI_ECAM_BASE + ACPI_ECAM_SIZE,
            "default e1000 BAR0 must not overlap ECAM"
        );
        assert!(
            VIRTUAL_E1000_BAR0_GPA + VIRTUAL_E1000_BAR0_SIZE <= VIRTUAL_XHCI_BAR0_GPA
                || VIRTUAL_E1000_BAR0_GPA >= VIRTUAL_XHCI_BAR0_GPA + VIRTUAL_XHCI_BAR0_SIZE,
            "default e1000 BAR0 must not overlap xHCI BAR0"
        );
    }

    let bundle = build_guest_acpi(&cfg);
    // Locate DSDT inside `etc/acpi/tables` and verify its 8-bit ACPI checksum.
    let dsdt_pos = bundle
        .tables
        .windows(4)
        .position(|w| w == b"DSDT")
        .expect("DSDT signature missing");
    let dsdt_len = u32::from_le_bytes(
        bundle.tables[dsdt_pos + 4..dsdt_pos + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    let dsdt = &bundle.tables[dsdt_pos..dsdt_pos + dsdt_len];
    assert_eq!(
        dsdt.iter().fold(0u8, |acc, &b| acc.wrapping_add(b)),
        0,
        "DSDT checksum must be 0"
    );

    // Locate `Name(_PRT, Package(3) { {0x0003FFFF, 0, 0, 11}, {0x0004FFFF, 0, 0, 10}, {0x0005FFFF, 0, 0, 16} })` inside PCI0.
    let expected_prt: [u8; 44] = [
        0x08, b'_', b'P', b'R', b'T', // NameOp "_PRT"
        0x12, 0x26, 0x03, // PackageOp, PkgLen=38, NumElements=3
        0x12, 0x0B, 0x04, // Inner PackageOp, PkgLen=11, NumElements=4
        0x0C, 0xFF, 0xFF, 0x03, 0x00, // DWord 0x0003FFFF (device 3 NVMe, all funcs)
        0x00, // Pin 0 (INTA)
        0x00, // Source 0 (direct GSI)
        0x0A, 0x0B, // Byte 11 (GSI 11)
        0x12, 0x0B, 0x04, // Inner PackageOp, PkgLen=11, NumElements=4
        0x0C, 0xFF, 0xFF, 0x04, 0x00, // DWord 0x0004FFFF (device 4 xHCI, all funcs)
        0x00, // Pin 0 (INTA)
        0x00, // Source 0 (direct GSI)
        0x0A, 0x0A, // Byte 10 (GSI 10)
        0x12, 0x0B, 0x04, // Inner PackageOp, PkgLen=11, NumElements=4
        0x0C, 0xFF, 0xFF, 0x05, 0x00, // DWord 0x0005FFFF (device 5 e1000, all funcs)
        0x00, // Pin 0 (INTA)
        0x00, // Source 0 (direct GSI)
        0x0A, 0x10, // Byte 16 (GSI 16)
    ];
    assert!(
        dsdt.windows(expected_prt.len()).any(|w| w == expected_prt),
        "DSDT PCI0 must encode ACPI 6.6 §6.2.14 _PRT entries for NVMe (GSI 11), xHCI (GSI 10), and e1000 (GSI 16)"
    );

    // Bochs VGA (`00:02.0`) advertises Interrupt Pin = 0; NVMe (`00:03.0`) INTA -> GSI 11;
    // xHCI (`00:04.0`) INTA -> GSI 10; Intel 82540EM (`00:05.0`) INTA -> GSI 16.
    let pci = VirtualPciBus::new();
    assert_eq!(pci.read_cfg(0, 2, 0, 0x3D, 1), 0);
    assert_eq!(pci.read_cfg(0, 3, 0, 0x3D, 1), 1);
    assert_eq!(pci.read_cfg(0, 3, 0, 0x3C, 1), 11);
    assert_eq!(pci.read_cfg(0, 4, 0, 0x3D, 1), 1);
    assert_eq!(pci.read_cfg(0, 4, 0, 0x3C, 1), 10);
    assert_eq!(pci.read_cfg(0, 5, 0, 0x3D, 1), 1);
    assert_eq!(pci.read_cfg(0, 5, 0, 0x3C, 1), u32::from(VIRTUAL_E1000_GSI));
}

#[test]
fn e1000_pci_32bit_bar0_bar2_io_relocation_eeprom_bar32_and_gsi16_routing() {
    let mut pci = VirtualPciBus::new();
    let mut ioapic = VirtualIoapic::new(0);
    let e1000 = VirtualE1000::new(true);

    // 1. Vendor/Device (`8086:100E`), Rev 03, Class `02:00:00`, Subsys `8086:001E`.
    assert_eq!(
        pci.read_ecam(ecam_off(5, 0x00), 4),
        (u32::from(E1000_DEVICE_ID) << 16) | u32::from(E1000_VENDOR_ID)
    );
    assert_eq!(
        pci.read_ecam(ecam_off(5, 0x08), 4),
        0x0200_0000 | u32::from(E1000_REVISION_ID)
    );
    assert_eq!(
        pci.read_ecam(ecam_off(5, 0x2C), 4),
        (u32::from(E1000_SUBSYS_DEVICE_ID) << 16) | u32::from(E1000_SUBSYS_VENDOR_ID)
    );
    // EEPROM word 0x0A has BAR32 (bit 14) + IOSup (bit 13) consistent with 32-bit BAR layout.
    let eeprom = e1000.eeprom();
    assert_ne!(
        eeprom[0x0A] & (1 << 14),
        0,
        "EEPROM ICW1 must advertise BAR32=1"
    );
    assert_ne!(
        eeprom[0x0A] & (1 << 13),
        0,
        "EEPROM ICW1 must advertise IOSup=1"
    );
    assert_eq!(
        eeprom.iter().fold(0u16, |acc, &w| acc.wrapping_add(w)),
        E1000_EEPROM_CHECKSUM
    );

    // 2. Intel 8254x Table 4-2 layout: BAR0 = 128 KiB 32-bit MMIO, BAR1 = Flash (0),
    //    BAR2 @ 0x18 = 8-byte I/O space (size probe 0xFFFF_FFF9).
    assert_eq!(
        pci.read_ecam(ecam_off(5, 0x10), 4),
        VIRTUAL_E1000_BAR0_GPA as u32
    );
    assert_eq!(pci.read_ecam(ecam_off(5, 0x14), 4), 0);
    assert_eq!(
        pci.read_ecam(ecam_off(5, 0x18), 4),
        u32::from(VIRTUAL_E1000_IO_BAR) | 0x01
    );
    assert_eq!(pci.e1000_bar(), VIRTUAL_E1000_BAR0_GPA);
    assert_eq!(pci.e1000_io_bar(), VIRTUAL_E1000_IO_BAR);

    // Sizing BAR0 (128 KiB -> 0xFFFE_0000) and BAR2 (8 B I/O -> 0xFFFF_FFF9) gates active decode.
    pci.write_ecam(ecam_off(5, 0x10), 4, 0xFFFF_FFFF);
    assert_eq!(
        pci.read_ecam(ecam_off(5, 0x10), 4),
        !(VIRTUAL_E1000_BAR0_SIZE as u32 - 1)
    );
    assert_eq!(pci.e1000_bar(), 0);
    pci.write_ecam(ecam_off(5, 0x10), 4, 0xC600_0000);
    assert_eq!(pci.e1000_bar(), 0xC600_0000);

    pci.write_cf8(cf8_addr(5, 0x18));
    pci.write_cfc(0, 4, 0xFFFF_FFFF);
    assert_eq!(
        pci.read_cfc(0, 4),
        (!(u32::from(VIRTUAL_E1000_IO_SIZE) - 1)) | 0x01
    );
    assert_eq!(pci.read_cfc(0, 4), 0xFFFF_FFF9);
    assert_eq!(pci.e1000_io_bar(), 0);
    // Relocate BAR2 to 0xD120 and verify IO_ENABLE / MEM_ENABLE gating.
    pci.write_cfc(0, 4, 0x0000_D120);
    assert_eq!(pci.e1000_io_bar(), 0xD120);
    let cmd = pci.read_ecam(ecam_off(5, 0x04), 2) as u16;
    pci.write_ecam(ecam_off(5, 0x04), 2, u32::from(cmd & !PCI_CMD_IO_ENABLE));
    assert_eq!(pci.e1000_io_bar(), 0);
    assert_eq!(pci.e1000_bar(), 0xC600_0000);
    pci.write_ecam(ecam_off(5, 0x04), 2, u32::from(cmd & !PCI_CMD_MEM_ENABLE));
    assert_eq!(pci.e1000_bar(), 0);
    assert_eq!(pci.e1000_io_bar(), 0xD120);
    pci.write_ecam(
        ecam_off(5, 0x04),
        2,
        u32::from(cmd | PCI_CMD_MEM_ENABLE | PCI_CMD_IO_ENABLE),
    );
    assert_eq!(pci.e1000_bar(), 0xC600_0000);
    assert_eq!(pci.e1000_io_bar(), 0xD120);

    // 3. Level-triggered GSI 16 routing, PCI Status bit 3, and INTX_DISABLE masking.
    let reg_lo = 0x10u32 + u32::from(VIRTUAL_E1000_GSI) * 2;
    ioapic.write32(0x00, reg_lo + 1);
    ioapic.write32(0x10, 0);
    ioapic.write32(0x00, reg_lo);
    let _ = ioapic.write32(0x10, (1 << 15) | 0x52);

    let lvl = pci.recompute_e1000_irq(true);
    assert!(lvl);
    assert_eq!(pci.read_ecam(ecam_off(5, 0x06), 2) & 0x0008, 0x0008);
    assert_eq!(
        ioapic.set_irq(VIRTUAL_E1000_GSI, lvl).map(|d| d.vector),
        Some(0x52)
    );
    assert_eq!(ioapic.eoi(0x52).map(|d| d.vector), Some(0x52));

    // INTX_DISABLE clears the IOAPIC line while keeping PCI Status bit 3 set.
    pci.write_ecam(ecam_off(5, 0x04), 2, u32::from(cmd | PCI_CMD_INTX_DISABLE));
    let lvl_dis = pci.recompute_e1000_irq(true);
    assert!(!lvl_dis);
    assert_eq!(pci.read_ecam(ecam_off(5, 0x06), 2) & 0x0008, 0x0008);
    assert!(ioapic.set_irq(VIRTUAL_E1000_GSI, false).is_none());
    assert!(ioapic.eoi(0x52).is_none());
}

#[test]
fn xhci_pci_device_config_sbrn_bar0_relocation_and_gsi10_msi_routing() {
    let mut pci = VirtualPciBus::new();
    let mut ioapic = VirtualIoapic::new(0);
    let cfg = GuestAcpiConfig::new(1, GuestRamLayout::new(4096 << 20));

    // 1. Vendor/Device (`1B36:000D`), class `0C:03:30` (xHCI), Rev 1, SBRN=0x30 (RO), FLADJ=0x20.
    assert_eq!(pci.read_ecam(ecam_off(4, 0x00), 4), 0x000D_1B36);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x08), 4), 0x0C03_3001);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x60), 1), 0x30);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x61), 1), 0x20);
    // SBRN (`0x60`) MUST stay read-only under 8/16/32-bit writes across ECAM and CFC.
    pci.write_ecam(ecam_off(4, 0x60), 1, 0x20);
    pci.write_ecam(ecam_off(4, 0x60), 2, 0x2520);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x60), 1), 0x30);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x61), 1), 0x25);
    pci.write_cf8(cf8_addr(4, 0x60));
    pci.write_cfc(0, 4, 0x0000_2010);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x60), 1), 0x30);
    assert_eq!(pci.read_ecam(ecam_off(4, 0x61), 1), 0x20);

    // 2. 64-bit 16 KiB BAR0 sizing, MEM_ENABLE gating, and 64-bit high-aperture relocation.
    assert_eq!(
        pci.read_ecam(ecam_off(4, 0x10), 4),
        (VIRTUAL_XHCI_BAR0_GPA as u32) | 0x04
    );
    assert_eq!(pci.xhci_bar(), VIRTUAL_XHCI_BAR0_GPA);
    let cmd = pci.read_ecam(ecam_off(4, 0x04), 2) as u16;
    pci.write_ecam(ecam_off(4, 0x04), 2, u32::from(cmd & !PCI_CMD_MEM_ENABLE));
    assert_eq!(pci.xhci_bar(), 0);
    assert_eq!(pci.xhci_bar_raw(), VIRTUAL_XHCI_BAR0_GPA);

    pci.write_ecam(ecam_off(4, 0x10), 4, 0xFFFF_FFFF);
    pci.write_ecam(ecam_off(4, 0x14), 4, 0xFFFF_FFFF);
    assert_eq!(
        pci.read_ecam(ecam_off(4, 0x10), 4),
        (!(VIRTUAL_XHCI_BAR0_SIZE as u32 - 1)) | 0x04
    );
    assert_eq!(pci.read_ecam(ecam_off(4, 0x14), 4), 0xFFFF_FFFF);

    let high_gpa = cfg.pci_mmio64_start + 0x0200_0000;
    pci.write_ecam(ecam_off(4, 0x10), 4, high_gpa as u32);
    pci.write_ecam(ecam_off(4, 0x14), 4, (high_gpa >> 32) as u32);
    pci.write_ecam(ecam_off(4, 0x04), 2, u32::from(cmd | PCI_CMD_MEM_ENABLE));
    assert_eq!(pci.xhci_bar(), high_gpa);

    // 3. GSI 10 legacy level-triggered INTA + INTX_DISABLE + MSI mode switch (vector 0x71).
    let reg_lo = 0x10u32 + 10 * 2;
    ioapic.write32(0x00, reg_lo + 1);
    ioapic.write32(0x10, 0);
    ioapic.write32(0x00, reg_lo);
    let _ = ioapic.write32(0x10, (1 << 15) | 0x4A);

    let u1 = pci.recompute_xhci_irq(true, true);
    assert!(u1.ioapic_level && u1.msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(4, 0x06), 2) & 0x0008, 0x0008);
    assert_eq!(
        ioapic.set_irq(10, u1.ioapic_level).map(|d| d.vector),
        Some(0x4A)
    );
    // EOI while asserted retriggers level-triggered GSI 10.
    assert_eq!(ioapic.eoi(0x4A).map(|d| d.vector), Some(0x4A));

    // Switch to MSI on 00:04.0 while interrupt is already asserted -> drops INTx, fires MSI 0x71.
    pci.write_ecam(ecam_off(4, 0x44), 4, 0xFEE0_0000);
    pci.write_ecam(ecam_off(4, 0x48), 4, 0x0000_0000);
    pci.write_ecam(ecam_off(4, 0x4C), 2, 0x0071);
    pci.write_ecam(ecam_off(4, 0x50), 4, 0x0000_0000);
    pci.write_ecam(ecam_off(4, 0x42), 2, 0x0001);
    let u_msi = pci.recompute_xhci_irq(true, false);
    assert!(!u_msi.ioapic_level);
    assert_eq!(u_msi.msi.map(|m| m.vector), Some(0x71));
    assert!(ioapic.set_irq(10, false).is_none());
    assert!(ioapic.eoi(0x4A).is_none());
}

#[test]
fn nvme_64bit_bar0_sizing_high_aperture_relocation_and_mem_enable_gating_both_paths() {
    let mut pci = VirtualPciBus::new();
    let cfg = GuestAcpiConfig::new(1, GuestRamLayout::new(4096 << 20));

    // Initial 64-bit BAR0 flags (bit 2 = Mem64, non-prefetchable).
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x10), 4),
        (VIRTUAL_NVME_BAR0_GPA as u32) | 0x04
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x14), 4), 0);
    assert_eq!(pci.nvme_bar(), VIRTUAL_NVME_BAR0_GPA);

    // 1. Disable MEM decode via ECAM 16-bit write -> BAR0 decoding must gate off!
    let cmd = pci.read_ecam(ecam_off(3, 0x04), 2) as u16;
    pci.write_ecam(ecam_off(3, 0x04), 2, u32::from(cmd & !PCI_CMD_MEM_ENABLE));
    assert_eq!(pci.nvme_bar(), 0);
    assert_eq!(pci.nvme_bar_raw(), VIRTUAL_NVME_BAR0_GPA);

    // 2. Full 64-bit BAR sizing via ECAM: write 0xFFFF_FFFF to BAR0 + BAR1, verify mask,
    //    then restore into the 32-bit in-window range (0xC400_0000, disjoint from ECAM).
    pci.write_ecam(ecam_off(3, 0x10), 4, 0xFFFF_FFFF);
    pci.write_ecam(ecam_off(3, 0x14), 4, 0xFFFF_FFFF);
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x10), 4),
        (!(VIRTUAL_NVME_BAR0_SIZE as u32 - 1)) | 0x04
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x14), 4), 0xFFFF_FFFF);
    assert_eq!(pci.nvme_bar(), 0);

    // Relocate inside PCI0 32-bit window & re-enable MEM decode via CFC!
    pci.write_ecam(ecam_off(3, 0x10), 4, 0xC400_0000);
    pci.write_ecam(ecam_off(3, 0x14), 4, 0x0000_0000);
    assert_eq!(pci.nvme_bar(), 0, "MEM_ENABLE is still 0");
    pci.write_cf8(cf8_addr(3, 0x04));
    pci.write_cfc(0, 2, u32::from(cmd | PCI_CMD_MEM_ENABLE));
    assert_eq!(pci.nvme_bar(), 0xC400_0000);

    // 3. Relocate upper 32 bits into the 64-bit high PCI MMIO aperture via CFC!
    let high_gpa = cfg.pci_mmio64_start + 0x0100_0000; // 0x4_0100_0000
    assert!(
        high_gpa >= cfg.pci_mmio64_start
            && high_gpa + VIRTUAL_NVME_BAR0_SIZE - 1 <= cfg.pci_mmio64_end
    );
    pci.write_cf8(cf8_addr(3, 0x10));
    pci.write_cfc(0, 4, high_gpa as u32);
    pci.write_cf8(cf8_addr(3, 0x14));
    pci.write_cfc(0, 4, (high_gpa >> 32) as u32);
    assert_eq!(pci.nvme_bar(), high_gpa);
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x10), 4),
        (high_gpa as u32) | 0x04
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x14), 4), (high_gpa >> 32) as u32);

    // Verify sizing upper half alone disables decode until restored.
    pci.write_cf8(cf8_addr(3, 0x14));
    pci.write_cfc(0, 4, 0xFFFF_FFFF);
    assert_eq!(pci.read_cfc(0, 4), 0xFFFF_FFFF);
    assert_eq!(pci.nvme_bar(), 0);
    pci.write_cfc(0, 4, (high_gpa >> 32) as u32);
    assert_eq!(pci.nvme_bar(), high_gpa);

    // 4. Final 16 KiB of the advertised 64-bit high aperture (`0x7_FFFF_C000`):
    //    low dword `0xFFFF_C000` equals the 16 KiB size mask, so it MUST NOT be mistaken
    //    for a `0xFFFF_FFFF` BAR sizing probe!
    let top_gpa = (cfg.pci_mmio64_end + 1) - VIRTUAL_NVME_BAR0_SIZE; // 0x7_FFFF_C000
    assert_eq!(top_gpa, 0x7_FFFF_C000);
    pci.write_ecam(ecam_off(3, 0x04), 2, u32::from(cmd & !PCI_CMD_MEM_ENABLE));
    pci.write_ecam(ecam_off(3, 0x10), 4, 0xFFFF_FFFF);
    pci.write_ecam(ecam_off(3, 0x14), 4, 0xFFFF_FFFF);
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x10), 4),
        (!(VIRTUAL_NVME_BAR0_SIZE as u32 - 1)) | 0x04
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x14), 4), 0xFFFF_FFFF);
    assert_eq!(pci.nvme_bar(), 0);
    pci.write_ecam(ecam_off(3, 0x10), 4, top_gpa as u32);
    pci.write_ecam(ecam_off(3, 0x14), 4, (top_gpa >> 32) as u32);
    pci.write_ecam(ecam_off(3, 0x04), 2, u32::from(cmd | PCI_CMD_MEM_ENABLE));
    assert_eq!(pci.nvme_bar_raw(), top_gpa);
    assert_eq!(pci.nvme_bar(), top_gpa);
    assert_eq!(pci.read_ecam(ecam_off(3, 0x10), 4), (top_gpa as u32) | 0x04);
    assert_eq!(pci.read_ecam(ecam_off(3, 0x14), 4), (top_gpa >> 32) as u32);

    // Full 0xFFFF_FFFF sizing probe even while MEM_ENABLE is set still disables active decode
    // without clobbering the high-aperture placement once restored.
    pci.write_ecam(ecam_off(3, 0x10), 4, 0xFFFF_FFFF);
    assert_eq!(pci.nvme_bar(), 0);
    assert_eq!(pci.read_ecam(ecam_off(3, 0x10), 4), 0xFFFF_C004);
    pci.write_ecam(ecam_off(3, 0x10), 4, top_gpa as u32);
    assert_eq!(pci.nvme_bar(), top_gpa);
}

#[test]
fn pci_capability_ids_pointers_and_ro_bits_resist_subword_writes_on_ecam_and_cfc() {
    let mut pci = VirtualPciBus::new();

    // Verify Capabilities List bit in Status & CapPtr -> MSI cap at 0x40.
    assert_ne!(
        pci.read_ecam(ecam_off(3, 0x06), 2) & u32::from(PCI_STATUS_CAP_LIST),
        0
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x34), 1), NVME_MSI_CAP_OFF as u32);
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x40), 1),
        u32::from(PCI_CAP_ID_MSI)
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x41), 1), 0x00);

    // Attempt 8-bit, 16-bit, and 32-bit overwrites via ECAM.
    pci.write_ecam(ecam_off(3, 0x06), 2, 0x0000);
    pci.write_ecam(ecam_off(3, 0x34), 1, 0x90);
    pci.write_ecam(ecam_off(3, 0x3D), 1, 0x04);
    pci.write_ecam(ecam_off(3, 0x40), 1, 0x11);
    pci.write_ecam(ecam_off(3, 0x41), 1, 0x60);
    pci.write_ecam(ecam_off(3, 0x40), 2, 0x6011);
    // Attempt writing MME != 0 and clearing 64-bit/PVM capability bits in Message Control.
    pci.write_ecam(ecam_off(3, 0x42), 2, 0x0071); // tries MME=7, clears bits 7 & 8, sets enable=1
    // Attempt writing Pending Bits (0x54) and low 2 bits of Message Address (0x44).
    pci.write_ecam(ecam_off(3, 0x54), 4, 0xFFFF_FFFF);
    pci.write_ecam(ecam_off(3, 0x44), 4, 0xFEE0_0003);

    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x06), 2),
        u32::from(PCI_STATUS_CAP_LIST)
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x34), 1), NVME_MSI_CAP_OFF as u32);
    assert_eq!(pci.read_ecam(ecam_off(3, 0x3D), 1), 1);
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x40), 1),
        u32::from(PCI_CAP_ID_MSI)
    );
    assert_eq!(pci.read_ecam(ecam_off(3, 0x41), 1), 0x00);
    // Message Control MUST keep bits 7 & 8 set, MME clamped to 0, and enable=1!
    assert_eq!(pci.read_ecam(ecam_off(3, 0x42), 2), 0x0181);
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 0);
    assert_eq!(pci.read_ecam(ecam_off(3, 0x44), 4), 0xFEE0_0000);

    // Repeat dword overwrite via 0xCF8/0xCFC at 0x40 (clears enable=0 while attempting to corrupt CapID/Next).
    pci.write_cf8(cf8_addr(3, 0x40));
    pci.write_cfc(0, 4, 0x0000_99AA);
    assert_eq!(pci.read_cfc(0, 4), 0x0180_0005);
}

#[test]
fn nvme_irq_routing_handles_level_eoi_retrigger_msi_mask_latch_and_mode_switches() {
    let mut pci = VirtualPciBus::new();
    let mut ioapic = VirtualIoapic::new(0);

    // Program IOAPIC pin 11 as level-triggered, unmasked, vector 0x4B.
    let reg_lo = 0x10u32 + 11 * 2;
    let reg_hi = reg_lo + 1;
    ioapic.write32(0x00, reg_hi);
    ioapic.write32(0x10, 0); // dest APIC ID 0
    ioapic.write32(0x00, reg_lo);
    let _ = ioapic.write32(0x10, (1 << 15) | 0x4B); // level-triggered, unmasked, vec 0x4B

    // 1. Legacy INTx: completion asserts GSI 11 + PCI Status bit 3; EOI before CQ ack MUST retrigger!
    let u1 = pci.recompute_nvme_irq(true, true);
    assert!(u1.ioapic_level && u1.msi.is_none());
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x06), 2) & 0x0008,
        0x0008,
        "PCI Status Interrupt Status bit 3 must reflect asserted INTx"
    );
    assert_eq!(
        ioapic.set_irq(11, u1.ioapic_level).map(|d| d.vector),
        Some(0x4B)
    );
    // Guest EOI before acknowledging CQ head -> line still asserted -> immediate retrigger!
    assert_eq!(ioapic.eoi(0x4B).map(|d| d.vector), Some(0x4B));

    // 2. PCI_COMMAND.INTX_DISABLE toggled via ECAM deasserts GSI 11 (Status bit 3 stays set!);
    //    re-enable via CFC reasserts GSI 11!
    let cmd = pci.read_ecam(ecam_off(3, 0x04), 2) as u16;
    pci.write_ecam(ecam_off(3, 0x04), 2, u32::from(cmd | PCI_CMD_INTX_DISABLE));
    let u_dis = pci.recompute_nvme_irq(true, false);
    assert!(!u_dis.ioapic_level);
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x06), 2) & 0x0008,
        0x0008,
        "INTX_DISABLE masks wire assertion without clearing Status bit 3"
    );
    assert!(ioapic.set_irq(11, u_dis.ioapic_level).is_none());
    // Clear remote-IRR via EOI while INTx is disabled -> no retrigger!
    assert!(ioapic.eoi(0x4B).is_none());

    // Re-enable INTx via CFC while completion is still pending -> GSI 11 fires again!
    pci.write_cf8(cf8_addr(3, 0x04));
    pci.write_cfc(0, 2, u32::from(cmd & !PCI_CMD_INTX_DISABLE));
    let u_re = pci.recompute_nvme_irq(true, false);
    assert!(u_re.ioapic_level);
    assert_eq!(
        ioapic.set_irq(11, u_re.ioapic_level).map(|d| d.vector),
        Some(0x4B)
    );

    // 3. Mode switch INTx -> MSI with work ALREADY pending!
    // Program MSI destination=APIC 0, physical, vector=0x62, masked=0, enable=1.
    pci.write_ecam(ecam_off(3, 0x44), 4, 0xFEE0_0000);
    pci.write_ecam(ecam_off(3, 0x48), 4, 0x0000_0000);
    pci.write_ecam(ecam_off(3, 0x4C), 2, 0x0062);
    pci.write_ecam(ecam_off(3, 0x50), 4, 0x0000_0000); // unmasked
    pci.write_ecam(ecam_off(3, 0x42), 2, 0x0001); // MSI Enable = 1
    let u_sw = pci.recompute_nvme_irq(true, false);
    assert!(!u_sw.ioapic_level, "enabling MSI must deassert legacy INTx");
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x06), 2) & 0x0008,
        0,
        "PCI Status Interrupt Status bit 3 must be clear when MSI is active"
    );
    assert_eq!(
        u_sw.msi,
        Some(MsiDelivery {
            vector: 0x62,
            dest_apic_id: 0,
            dest_logical: false,
            delivery_mode: 0,
        })
    );
    assert!(ioapic.set_irq(11, u_sw.ioapic_level).is_none());
    assert!(ioapic.eoi(0x4B).is_none());

    // Ack CQ -> line drops cleanly.
    let u_ack = pci.recompute_nvme_irq(false, false);
    assert!(!u_ack.ioapic_level && u_ack.msi.is_none());

    // 4. Mask MSI, post TWO completions -> latches pending ONCE; unmask fires ONCE!
    pci.write_ecam(ecam_off(3, 0x50), 4, 1); // mask vector 0
    let m1 = pci.recompute_nvme_irq(true, true);
    assert!(m1.msi.is_none());
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x54), 4),
        1,
        "Pending bit must latch"
    );
    let m2 = pci.recompute_nvme_irq(true, true); // second completion while masked
    assert!(m2.msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 1);

    // Unmask -> fires EXACTLY ONCE and clears pending!
    pci.write_ecam(ecam_off(3, 0x50), 4, 0);
    let u_unmask = pci.recompute_nvme_irq(true, false);
    assert_eq!(u_unmask.msi.map(|m| m.vector), Some(0x62));
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 0);
    // Repeated recompute with no new completion must NOT re-fire!
    assert!(pci.recompute_nvme_irq(true, false).msi.is_none());

    // 5. Masked completion drained BEFORE unmask -> unmask must NOT fire stale MSI!
    let _ = pci.recompute_nvme_irq(false, false);
    pci.write_ecam(ecam_off(3, 0x50), 4, 1);
    assert!(pci.recompute_nvme_irq(true, true).msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 1);
    // Guest polls & drains CQ before unmasking:
    assert!(pci.recompute_nvme_irq(false, false).msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 0);
    pci.write_ecam(ecam_off(3, 0x50), 4, 0);
    assert!(pci.recompute_nvme_irq(false, false).msi.is_none());

    // 6. Mode switch MSI (masked with pending work) -> legacy INTx asserts GSI 11 immediately!
    pci.write_ecam(ecam_off(3, 0x50), 4, 1);
    assert!(pci.recompute_nvme_irq(true, true).msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 1);
    pci.write_ecam(ecam_off(3, 0x42), 2, 0x0000); // MSI Enable = 0
    let u_back = pci.recompute_nvme_irq(true, false);
    assert!(u_back.ioapic_level && u_back.msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 0);
    assert_eq!(
        ioapic.set_irq(11, u_back.ioapic_level).map(|d| d.vector),
        Some(0x4B)
    );
    // Clean up CQ ack -> deasserts GSI 11 -> EOI does not retrigger.
    let u_done = pci.recompute_nvme_irq(false, false);
    assert!(!u_done.ioapic_level);
    assert!(ioapic.set_irq(11, u_done.ioapic_level).is_none());
    assert!(ioapic.eoi(0x4B).is_none());

    // 7. Controller reset (`CC.EN = 0` -> logical_asserted drops to false) clears BOTH stale
    //    INTx assertion AND latched masked MSI pending bit so neither fires on unmask/re-enable!
    pci.write_ecam(ecam_off(3, 0x42), 2, 0x0001); // MSI Enable = 1
    pci.write_ecam(ecam_off(3, 0x50), 4, 1); // masked
    assert!(pci.recompute_nvme_irq(true, true).msi.is_none());
    assert_eq!(pci.read_ecam(ecam_off(3, 0x54), 4), 1);
    // Reset controller (`CSTS.RDY -> 0`, logical_asserted -> false):
    let u_rst = pci.recompute_nvme_irq(false, false);
    assert!(!u_rst.ioapic_level && u_rst.msi.is_none());
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x54), 4),
        0,
        "reset must clear MSI pending latch"
    );
    // Unmasking after reset must NOT fire a stale MSI!
    pci.write_ecam(ecam_off(3, 0x50), 4, 0);
    assert!(pci.recompute_nvme_irq(false, false).msi.is_none());

    // 8. Non-Fixed / non-LowestPriority MSI delivery mode (e.g. NMI = 0b100) is ignored.
    pci.write_ecam(ecam_off(3, 0x4C), 2, (4 << 8) | 0x62);
    assert!(pci.recompute_nvme_irq(true, true).msi.is_none());
}

struct CombinedMem {
    ram: Vec<u8>,
    deny_read: core::ops::Range<u64>,
}
impl NvmeGuestMem for CombinedMem {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        if self.deny_read.contains(&gpa) {
            return false;
        }
        let s = gpa as usize;
        if s + dst.len() > self.ram.len() {
            return false;
        }
        dst.copy_from_slice(&self.ram[s..s + dst.len()]);
        true
    }
    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        let s = gpa as usize;
        if s + src.len() > self.ram.len() {
            return false;
        }
        self.ram[s..s + src.len()].copy_from_slice(src);
        true
    }
}

struct CombinedDisk {
    data: Vec<u8>,
    writes: Vec<u64>,
}
impl NvmeBackend for CombinedDisk {
    fn total_sectors(&self) -> u64 {
        (self.data.len() / 512) as u64
    }
    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        let off = (lba as usize) * 512;
        dst.copy_from_slice(&self.data[off..off + dst.len()]);
        true
    }
    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        self.writes.push(lba);
        let off = (lba as usize) * 512;
        self.data[off..off + src.len()].copy_from_slice(src);
        true
    }
}

fn make_sqe(opcode: u8, cid: u16, nsid: u32, prp1: u64, cdw10: u32, cdw11: u32) -> [u8; 64] {
    let mut e = [0u8; 64];
    e[0] = opcode;
    e[2..4].copy_from_slice(&cid.to_le_bytes());
    e[4..8].copy_from_slice(&nsid.to_le_bytes());
    e[24..32].copy_from_slice(&prp1.to_le_bytes());
    e[40..44].copy_from_slice(&cdw10.to_le_bytes());
    e[44..48].copy_from_slice(&cdw11.to_le_bytes());
    e
}

fn read_cqe_status_cid(mem: &CombinedMem, cq_gpa: u64, slot: u64) -> (u16, u16) {
    let mut cqe = [0u8; 16];
    assert!(mem.read_gpa(cq_gpa + slot * 16, &mut cqe));
    let cid = u16::from_le_bytes([cqe[12], cqe[13]]);
    let status = u16::from_le_bytes([cqe[14], cqe[15]]) >> 1;
    (cid, status)
}

#[test]
fn combined_nvme_and_pci_handles_two_entry_cq_msi_resume_polled_cq_reset_and_sqe_fault() {
    const ASQ: u64 = 0x1000;
    const ACQ: u64 = 0x2000;
    const CQ3: u64 = 0x5000; // interrupting 2-entry CQ (QID 3)
    const CQ2: u64 = 0x6000; // polled 4-entry CQ (QID 2, IEN=0)
    const SQ1: u64 = 0x7000;
    const SQ2: u64 = 0x8000;
    const SQ3: u64 = 0x9000;

    let mut mem = CombinedMem {
        ram: vec![0u8; 256 << 10],
        deny_read: 0..0,
    };
    let mut disk = CombinedDisk {
        data: vec![0u8; 64 << 10],
        writes: Vec::new(),
    };
    let mut nvme = VirtualNvme::new(disk.total_sectors());
    let mut pci = VirtualPciBus::new();

    // Program single-vector MSI on 00:03.0: APIC 0, vector 0x53, unmasked, enabled.
    pci.write_ecam(ecam_off(3, 0x44), 4, 0xFEE0_0000);
    pci.write_ecam(ecam_off(3, 0x48), 4, 0x0000_0000);
    pci.write_ecam(ecam_off(3, 0x4C), 2, 0x0053);
    pci.write_ecam(ecam_off(3, 0x50), 4, 0x0000_0000);
    pci.write_ecam(ecam_off(3, 0x42), 2, 0x0001);

    // Enable controller with 16-entry Admin SQ/CQ.
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x24, (15 << 16) | 15, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x28, ASQ as u32, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x30, ACQ as u32, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x14, 1, &mut mem, &mut disk)
            .msi
            .is_none()
    );

    // Admin setup:
    //  slot 0: Create CQ4 with PC=0 -> MUST fail with Invalid Field (0x0002).
    //  slot 1: Create CQ3 (2 entries, PC=1, IEN=1) -> interrupting shared CQ.
    //  slot 2: Create SQ1 (16 entries, CQ3, PC=1).
    //  slot 3: Create SQ2 (16 entries, CQ3, PC=1).
    //  slot 4: Create CQ2 (4 entries, PC=1, IEN=0) -> polled CQ.
    //  slot 5: Create SQ3 (16 entries, CQ2, PC=1).
    mem.write_gpa(ASQ, &make_sqe(0x05, 1, 0, 0x4000, (3 << 16) | 4, 0));
    mem.write_gpa(ASQ + 64, &make_sqe(0x05, 2, 0, CQ3, (1 << 16) | 3, 3));
    mem.write_gpa(
        ASQ + 128,
        &make_sqe(0x01, 3, 0, SQ1, (15 << 16) | 1, (3 << 16) | 1),
    );
    mem.write_gpa(
        ASQ + 192,
        &make_sqe(0x01, 4, 0, SQ2, (15 << 16) | 2, (3 << 16) | 1),
    );
    mem.write_gpa(ASQ + 256, &make_sqe(0x05, 5, 0, CQ2, (3 << 16) | 2, 1));
    mem.write_gpa(
        ASQ + 320,
        &make_sqe(0x01, 6, 0, SQ3, (15 << 16) | 3, (2 << 16) | 1),
    );

    let u_admin = pci.nvme_mmio_write32(&mut nvme, 0x1000, 6, &mut mem, &mut disk);
    assert_eq!(u_admin.msi.map(|m| m.vector), Some(0x53));
    assert_eq!(read_cqe_status_cid(&mem, ACQ, 0), (1, 0x0002));
    for slot in 1..6u64 {
        assert_eq!(read_cqe_status_cid(&mem, ACQ, slot).1, 0);
    }
    // Acknowledge Admin CQ -> irq drops cleanly.
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x1004, 6, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert!(!nvme.irq_asserted());

    // 1. Shared 2-entry CQ3 backpressure with MSI 0x53:
    //    SQ1 writes LBA 10 and LBA 11; SQ2 writes LBA 20.
    mem.write_gpa(SQ1, &make_sqe(0x01, 10, 1, 0x10000, 10, 0));
    mem.write_gpa(SQ1 + 64, &make_sqe(0x01, 11, 1, 0x10000, 11, 0));
    mem.write_gpa(SQ2, &make_sqe(0x01, 20, 1, 0x10000, 20, 0));

    // SQ1 doorbell posts LBA 10 -> CQ3 is now full; MSI 0x53 fires once.
    let u_sq1 = pci.nvme_mmio_write32(&mut nvme, 0x1008, 2, &mut mem, &mut disk);
    assert_eq!(u_sq1.msi.map(|m| m.vector), Some(0x53));
    assert_eq!(disk.writes, [10]);

    // SQ2 doorbell while CQ3 is full -> blocked; NO backend write and NO duplicate MSI!
    let u_sq2 = pci.nvme_mmio_write32(&mut nvme, 0x1010, 1, &mut mem, &mut disk);
    assert!(
        u_sq2.msi.is_none(),
        "blocked SQ doorbell must not emit a duplicate MSI"
    );
    assert_eq!(disk.writes, [10]);

    // CQ3 head doorbell (0x101C = 1) frees 1 slot -> immediately drains SQ2 (LBA 20) and MUST
    // emit MSI 0x53 even though the logical level stayed high and no SQ doorbell fired!
    let u_cq3_head = pci.nvme_mmio_write32(&mut nvme, 0x101C, 1, &mut mem, &mut disk);
    assert_eq!(disk.writes, [10, 20]);
    assert_eq!(
        u_cq3_head.msi.map(|m| m.vector),
        Some(0x53),
        "head doorbell posting a waiting completion must emit MSI"
    );

    // Paired 64-bit write at 0x1018 (low=SQ3 tail no-op, high=CQ3 head=0) drains SQ1's LBA 11
    // and emits MSI 0x53 on the second dword update.
    let [u64_lo, u64_hi] = pci.nvme_mmio_write64(&mut nvme, 0x1018, 0, &mut mem, &mut disk);
    assert!(u64_lo.msi.is_none());
    assert_eq!(disk.writes, [10, 20, 11]);
    assert_eq!(u64_hi.msi.map(|m| m.vector), Some(0x53));

    // Ack final CQ3 entry -> empty.
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x101C, 1, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert!(!nvme.irq_asserted());

    // 2. Polled CQ2 (IEN = 0): SQ3 writes LBA 30 -> completes cleanly with ZERO MSI/INTx!
    let posts_before = nvme.interrupting_cqe_posts();
    mem.write_gpa(SQ3, &make_sqe(0x01, 30, 1, 0x10000, 30, 0));
    let u_poll = pci.nvme_mmio_write32(&mut nvme, 0x1018, 1, &mut mem, &mut disk);
    assert_eq!(disk.writes, [10, 20, 11, 30]);
    assert_eq!(read_cqe_status_cid(&mem, CQ2, 0), (30, 0));
    assert_eq!(nvme.interrupting_cqe_posts(), posts_before);
    assert!(!nvme.irq_asserted());
    assert!(u_poll.msi.is_none() && !u_poll.ioapic_level);

    // 3. CC.EN off then on while an interrupting CQ has an unread entry MUST NOT emit a stale
    //    MSI 0x53 before any new command is submitted!
    mem.write_gpa(SQ1 + 128, &make_sqe(0x01, 12, 1, 0x10000, 12, 0));
    assert_eq!(
        pci.nvme_mmio_write32(&mut nvme, 0x1008, 3, &mut mem, &mut disk)
            .msi
            .map(|m| m.vector),
        Some(0x53)
    );
    assert!(nvme.irq_asserted());
    // Reset controller (CC.EN = 0) and re-enable (CC.EN = 1) without acknowledging CQ3:
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x14, 0, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert!(!nvme.irq_asserted() && !nvme.irq_pending);
    let u_reen = pci.nvme_mmio_write32(&mut nvme, 0x14, 1, &mut mem, &mut disk);
    assert_eq!(nvme.read32(0x1C), 1);
    assert!(!nvme.irq_asserted());
    assert!(
        u_reen.msi.is_none(),
        "CC.EN re-enable must not emit a stale MSI"
    );

    // 3b. Controller reset (`CC.EN: 1 -> 0`, NVMe 1.4c §7.3) clears `INTMS` to 0 while retaining
    //     `AQA`/`ASQ`/`ACQ` AND retaining PCI MSI Per-Vector Masking state; first post-reset
    //     Identify Controller (CID 101) must immediately fire MSI 0x53 when PCI MSI is unmasked.
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x0C, 1, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert_eq!(nvme.read32(0x0C), 1);
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x14, 0, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert_eq!(nvme.read32(0x0C), 0, "controller reset must clear INTMS");
    assert_eq!(nvme.read32(0x24), (15 << 16) | 15, "AQA must survive reset");
    assert_eq!(nvme.read32(0x28), ASQ as u32, "ASQ must survive reset");
    assert_eq!(nvme.read32(0x30), ACQ as u32, "ACQ must survive reset");
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x14, 0x0046_0001, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    mem.write_gpa(ASQ, &make_sqe(0x06, 101, 0, 0x4000, 1, 0));
    let u_post_reset = pci.nvme_mmio_write32(&mut nvme, 0x1000, 1, &mut mem, &mut disk);
    assert_eq!(read_cqe_status_cid(&mem, ACQ, 0), (101, 0));
    assert_eq!(
        u_post_reset.msi.map(|m| m.vector),
        Some(0x53),
        "first post-reset Identify must deliver MSI 0x53 because INTMS reset to 0"
    );
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x1004, 1, &mut mem, &mut disk)
            .msi
            .is_none()
    );

    // PCI MSI mask belongs to PCI config state and MUST survive an NVMe controller reset.
    pci.write_ecam(ecam_off(3, 0x50), 4, 1); // mask PCI MSI vector 0
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x14, 0, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x50), 4),
        1,
        "PCI MSI mask must survive CC.EN reset"
    );
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x14, 0x0046_0001, &mut mem, &mut disk)
            .msi
            .is_none()
    );
    mem.write_gpa(ASQ, &make_sqe(0x06, 102, 0, 0x4000, 1, 0));
    let u_masked = pci.nvme_mmio_write32(&mut nvme, 0x1000, 1, &mut mem, &mut disk);
    assert!(u_masked.msi.is_none());
    assert_eq!(
        pci.read_ecam(ecam_off(3, 0x54), 4),
        1,
        "masked MSI must latch pending"
    );
    pci.write_ecam(ecam_off(3, 0x50), 4, 0); // unmask PCI MSI
    let u_unmasked = pci.recompute_nvme_irq(nvme.irq_asserted(), false);
    assert_eq!(u_unmasked.msi.map(|m| m.vector), Some(0x53));
    assert!(
        pci.nvme_mmio_write32(&mut nvme, 0x1004, 1, &mut mem, &mut disk)
            .msi
            .is_none()
    );

    // 4. Failed SQE read sets CSTS.CFS (`0x02`) instead of silently stalling.
    mem.deny_read = ASQ..ASQ + 128;
    let u_fault = pci.nvme_mmio_write32(&mut nvme, 0x1000, 2, &mut mem, &mut disk);
    assert_eq!(
        nvme.read32(0x1C) & 0x02,
        0x02,
        "failed SQE read must set CSTS.CFS"
    );
    assert!(u_fault.msi.is_none());
}
