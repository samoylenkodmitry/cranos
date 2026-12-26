use super::*;

#[test]
fn a_guest_finds_no_removed_network_card() {
    let slots = |pci: &VirtualPciBus| -> Vec<u8> {
        (0..32)
            .filter(|&dev| pci.read_cfg(0, dev, 0, 0, 4) != 0xFFFF_FFFF)
            .collect()
    };
    let mut pci = VirtualPciBus::new();
    assert_eq!(slots(&pci), [0, 2, 3, 4, 5, 0x1F]);
    pci.remove_network_card();
    assert_eq!(slots(&pci), [0, 2, 3, 4, 0x1F]);
    // A guest that writes there all the same gets no device back.
    pci.write_cfg(0, 5, 0, 0x04, 2, 0x0007);
    pci.write_cfg(0, 5, 0, 0x10, 4, 0xC300_0000);
    let kept = VirtualPciBus::decode_snapshot(&pci.encode_snapshot()).unwrap();
    for pci in [pci, kept] {
        assert_eq!(
            (pci.e1000_bar(), pci.e1000_io_bar(), pci.has_network_card()),
            (0, 0, false)
        );
    }
}

#[test]
fn pci_bus_enumerates_q35_bochs_and_nvme_bars() {
    let mut pci = VirtualPciBus::new();
    // Q35 Host Bridge VID/DID = 8086:29C0
    assert_eq!(pci.read_ecam(0, 4), 0x29C0_8086);
    // Bochs VGA @ 00:02.0 VID/DID = 1234:1111, BAR0 = 0xC000_0008 (prefetchable)
    assert_eq!(pci.read_cfg(0, 2, 0, 0x00, 4), 0x1111_1234);
    assert_eq!(pci.read_cfg(0, 2, 0, 0x10, 4), (BOCHS_FB_GPA as u32) | 0x08);
    // NVMe @ 00:03.0 class = 01:08:02, 64-bit BAR0 = 0xC200_0004 (flags=0x04)
    assert_eq!(pci.read_cfg(0, 3, 0, 0x08, 4) >> 8, 0x010802);
    assert_eq!(
        pci.read_cfg(0, 3, 0, 0x10, 4),
        (VIRTUAL_NVME_BAR0_GPA as u32) | 0x04
    );
    assert_eq!(pci.read_cfg(0, 3, 0, 0x14, 4), 0);
    // BAR0 sizing via 0xCF8/0xCFC returns 16 KiB 64-bit mask then restores
    pci.write_cf8(0x8000_0000 | (3 << 11) | 0x10);
    pci.write_cfc(0, 4, 0xFFFF_FFFF);
    assert_eq!(
        pci.read_cfc(0, 4),
        (!(VIRTUAL_NVME_BAR0_SIZE as u32 - 1)) | 0x04
    );
    // While sizing, active BAR decoding is gated off!
    assert_eq!(pci.nvme_bar(), 0);
    // Relocate inside `PCI0._CRS` 32-bit window (`0xC400_0000`, disjoint from ECAM `0xE000_0000`).
    pci.write_cfc(0, 4, 0xC400_0000);
    assert_eq!(pci.nvme_bar(), 0xC400_0000);
}
