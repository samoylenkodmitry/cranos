use cranos_runtime::iommu_domain::{
    PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_IO_SPACE, PCI_CMD_MEM_SPACE,
};
use cranos_runtime::pci_passthrough::{
    AccessWidth, BarKind, BarSpec, HOST_BRIDGE_DEVICE_ID, HOST_BRIDGE_VENDOR_ID,
    HostConfigBackend, MsiCapSpec, MsixCapSpec, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX,
    PassthroughFuncSpec, PciAddress, PciPassthroughBus,
};

#[derive(Default)]
struct RecordingBackend {
    cmd_writes: Vec<(PciAddress, u16)>,
    may_reset: bool,
    resets: Vec<PciAddress>,
}

impl HostConfigBackend for RecordingBackend {
    fn write_pci_command(&mut self, addr: PciAddress, cmd: u16) {
        self.cmd_writes.push((addr, cmd));
    }

    fn reset_function(&mut self, addr: PciAddress) -> bool {
        if self.may_reset {
            self.resets.push(addr);
        }
        self.may_reset
    }
}

fn rtx2070_gpu_and_audio_specs() -> Vec<PassthroughFuncSpec> {
    let mut cfg0 = [0u8; 256];
    cfg0[0x34] = 0x60; // First cap: MSI at 0x60
    cfg0[0x60] = PCI_CAP_ID_MSI;
    cfg0[0x61] = 0x80; // Next cap: MSI-X at 0x80
    cfg0[0x80] = PCI_CAP_ID_MSIX;
    cfg0[0x81] = 0x00;

    let mut cfg1 = [0u8; 256];
    cfg1[0x34] = 0x60;
    cfg1[0x60] = PCI_CAP_ID_MSI;
    cfg1[0x61] = 0x00;

    vec![
        PassthroughFuncSpec {
            guest_dev: 1,
            guest_func: 0,
            host_addr: PciAddress::new(7, 0, 0).unwrap(),
            vendor_id: 0x10DE,
            device_id: 0x1F14,
            revision_id: 0xA1,
            prog_if: 0x00,
            subclass: 0x00,
            class_code: 0x03,
            subsys_vendor_id: 0x1558,
            subsys_id: 0x50F0,
            interrupt_pin: 2,
            bars: vec![
                BarSpec {
                    index: 0,
                    kind: BarKind::Mem32 { prefetchable: false },
                    host_base: 0xF300_0000,
                    size: 16 << 20,
                },
                BarSpec {
                    index: 1,
                    kind: BarKind::Mem64 { prefetchable: true },
                    host_base: 0xE000_0000,
                    size: 256 << 20,
                },
                BarSpec {
                    index: 3,
                    kind: BarKind::Mem64 { prefetchable: true },
                    host_base: 0xF000_0000,
                    size: 32 << 20,
                },
                BarSpec {
                    index: 5,
                    kind: BarKind::Io,
                    host_base: 0x2000,
                    size: 128,
                },
            ],
            rom: Some((0xF408_0000, 512 << 10)),
            msi: Some(MsiCapSpec {
                cap_offset: 0x60,
                is_64bit: true,
                per_vector_masking: true,
                max_vectors_log2: 0,
            }),
            msix: Some(MsixCapSpec {
                cap_offset: 0x80,
                table_size: 8,
                table_bar: 0,
                table_offset: 0x0000_2000,
                pba_bar: 0,
                pba_offset: 0x0000_3000,
            }),
            config_snapshot: cfg0,
        },
        PassthroughFuncSpec {
            guest_dev: 1,
            guest_func: 1,
            host_addr: PciAddress::new(7, 0, 1).unwrap(),
            vendor_id: 0x10DE,
            device_id: 0x10F9,
            revision_id: 0xA1,
            prog_if: 0x00,
            subclass: 0x03,
            class_code: 0x04,
            subsys_vendor_id: 0x1558,
            subsys_id: 0x50F0,
            interrupt_pin: 3,
            bars: vec![BarSpec {
                index: 0,
                kind: BarKind::Mem32 { prefetchable: false },
                host_base: 0xF400_0000,
                size: 16 << 10,
            }],
            rom: None,
            msi: Some(MsiCapSpec {
                cap_offset: 0x60,
                is_64bit: true,
                per_vector_masking: false,
                max_vectors_log2: 0,
            }),
            msix: None,
            config_snapshot: cfg1,
        },
    ]
}

fn cf8_addr(bus: u8, dev: u8, func: u8, reg: u8) -> u32 {
    0x8000_0000
        | ((bus as u32) << 16)
        | ((dev as u32) << 11)
        | ((func as u32) << 8)
        | ((reg as u32) & 0xFC)
}

#[test]
fn type1_enumeration_exposes_host_bridge_and_multifunction_gpu_slot() {
    let mut bus = PciPassthroughBus::new(rtx2070_gpu_and_audio_specs(), true).unwrap();

    // 00:00.0 host bridge
    bus.write_cf8(cf8_addr(0, 0, 0, 0x00));
    assert_eq!(
        bus.read_cfc(0, AccessWidth::Dword),
        (HOST_BRIDGE_VENDOR_ID as u32) | ((HOST_BRIDGE_DEVICE_ID as u32) << 16)
    );

    // 00:01.0 RTX 2070 with automatic multi-function header bit
    bus.write_cf8(cf8_addr(0, 1, 0, 0x00));
    assert_eq!(bus.read_cfc(0, AccessWidth::Word), 0x10DE);
    assert_eq!(bus.read_cfc(2, AccessWidth::Word), 0x1F14);
    bus.write_cf8(cf8_addr(0, 1, 0, 0x0C));
    assert_eq!(bus.read_cfc(2, AccessWidth::Byte), 0x80);
    bus.write_cf8(cf8_addr(0, 1, 0, 0x3C));
    assert_eq!(bus.read_cfc(0, AccessWidth::Byte), 11);
    assert_eq!(bus.read_cfc(1, AccessWidth::Byte), 2);

    // 00:01.1 Audio sibling
    bus.write_cf8(cf8_addr(0, 1, 1, 0x00));
    assert_eq!(bus.read_cfc(0, AccessWidth::Dword), 0x10F9_10DE);

    // Unoccupied slot returns all 1s
    bus.write_cf8(cf8_addr(0, 2, 0, 0x00));
    assert_eq!(bus.read_cfc(0, AccessWidth::Dword), u32::MAX);
}

#[test]
fn bar_sizing_64bit_relocation_and_collision_filtering() {
    let mut bus = PciPassthroughBus::new(rtx2070_gpu_and_audio_specs(), true).unwrap();
    let mut hw = RecordingBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();

    // Probe 32-bit BAR0 (16 MiB)
    bus.config_write(gpu, 0x10, AccessWidth::Dword, u32::MAX, &mut hw);
    assert_eq!(bus.config_read(gpu, 0x10, AccessWidth::Dword), 0xFF00_0000);
    // Restore BAR0
    let eff = bus.config_write(gpu, 0x10, AccessWidth::Dword, 0xF300_0000, &mut hw);
    assert!(!eff.bar_mappings_changed);

    // Probe 64-bit prefetchable BAR1 (256 MiB across 0x14 and 0x18)
    bus.config_write(gpu, 0x14, AccessWidth::Dword, u32::MAX, &mut hw);
    bus.config_write(gpu, 0x18, AccessWidth::Dword, u32::MAX, &mut hw);
    assert_eq!(bus.config_read(gpu, 0x14, AccessWidth::Dword), 0xF000_000C);
    assert_eq!(bus.config_read(gpu, 0x18, AccessWidth::Dword), 0xFFFF_FFFF);

    // Relocate BAR1 above 4 GiB into 64-bit guest physical space (0x4_0000_0000)
    bus.config_write(gpu, 0x14, AccessWidth::Dword, 0x0000_0000, &mut hw);
    let eff = bus.config_write(gpu, 0x18, AccessWidth::Dword, 0x0000_0004, &mut hw);
    assert!(eff.bar_mappings_changed);

    // Probe I/O BAR5 (128 B)
    bus.config_write(gpu, 0x24, AccessWidth::Dword, u32::MAX, &mut hw);
    assert_eq!(bus.config_read(gpu, 0x24, AccessWidth::Dword), 0xFFFF_FF81);
    bus.config_write(gpu, 0x24, AccessWidth::Dword, 0x2000, &mut hw);

    // Probe and enable Expansion ROM (512 KiB)
    bus.config_write(gpu, 0x30, AccessWidth::Dword, 0xFFFF_F800, &mut hw);
    assert_eq!(bus.config_read(gpu, 0x30, AccessWidth::Dword), 0xFFF8_0000);
    bus.config_write(gpu, 0x30, AccessWidth::Dword, 0xF408_0001, &mut hw);

    // With MEM_SPACE disabled, zero active mappings exist
    assert!(bus.active_mmio_mappings(2 << 30).is_empty());

    // Enable MEM_SPACE + BUS_MASTER
    let eff = bus.config_write(
        gpu,
        0x04,
        AccessWidth::Word,
        (PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER) as u32,
        &mut hw,
    );
    assert!(eff.bar_mappings_changed);

    let maps = bus.active_mmio_mappings(2 << 30);
    assert_eq!(maps.len(), 4); // BAR0, BAR1 (relocated to 16 GiB), BAR3, Expansion ROM
    assert_eq!(maps[0].guest_base, 0xF300_0000);
    assert_eq!(maps[0].msix_trap_range, Some(0xF300_2000..0xF300_3000));
    assert_eq!(maps[1].guest_base, 0x4_0000_0000);
    assert_eq!(maps[1].host_base, 0xE000_0000);
    assert!(maps[1].prefetchable);
    assert_eq!(maps[2].guest_base, 0xF000_0000);
    assert!(maps[3].is_rom);
    assert_eq!(maps[3].guest_base, 0xF408_0000);

    // Relocating BAR3 into guest RAM (0x0200_0000) or virtio-mmio (0xD000_0000) must be rejected
    bus.config_write(gpu, 0x1C, AccessWidth::Dword, 0x0200_0000, &mut hw);
    bus.config_write(gpu, 0x20, AccessWidth::Dword, 0, &mut hw);
    let maps = bus.active_mmio_mappings(2 << 30);
    assert!(!maps.iter().any(|m| m.bar_index == Some(3)));
}

#[test]
fn bus_master_is_denied_without_iommu_isolation() {
    let mut bus = PciPassthroughBus::new(rtx2070_gpu_and_audio_specs(), false).unwrap();
    let mut hw = RecordingBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();

    let eff = bus.config_write(
        gpu,
        0x04,
        AccessWidth::Word,
        (PCI_CMD_IO_SPACE | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER) as u32,
        &mut hw,
    );
    assert!(eff.bus_master_denied);
    assert_eq!(
        hw.cmd_writes.last(),
        Some(&(
            PciAddress::new(7, 0, 0).unwrap(),
            PCI_CMD_IO_SPACE | PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE
        ))
    );

    // Once AMD-Vi isolation is active, Bus Master is allowed while physical INTx stays disabled.
    bus.set_iommu_isolated(true, &mut hw);
    let eff = bus.config_write(
        gpu,
        0x04,
        AccessWidth::Word,
        (PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER) as u32,
        &mut hw,
    );
    assert!(!eff.bus_master_denied);
    assert_eq!(
        hw.cmd_writes.last(),
        Some(&(
            PciAddress::new(7, 0, 0).unwrap(),
            PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE
        ))
    );

    // Enable Bus Master on sibling audio function too, then revoke IOMMU isolation:
    // revocation must immediately clear Bus Master on EVERY physical function.
    let audio = PciAddress::new(0, 1, 1).unwrap();
    bus.config_write(
        audio,
        0x04,
        AccessWidth::Word,
        (PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER) as u32,
        &mut hw,
    );
    hw.cmd_writes.clear();
    bus.set_iommu_isolated(false, &mut hw);
    assert_eq!(
        hw.cmd_writes,
        vec![
            (
                PciAddress::new(7, 0, 0).unwrap(),
                PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE
            ),
            (
                PciAddress::new(7, 0, 1).unwrap(),
                PCI_CMD_MEM_SPACE | PCI_CMD_INTX_DISABLE
            ),
        ]
    );
    assert_eq!(
        bus.config_read(gpu, 0x04, AccessWidth::Word) & (PCI_CMD_BUS_MASTER as u32),
        0
    );
    assert_eq!(
        bus.config_read(audio, 0x04, AccessWidth::Word) & (PCI_CMD_BUS_MASTER as u32),
        0
    );
}

#[test]
fn msi_64bit_and_msix_table_virtualize_guest_interrupt_routes() {
    let mut bus = PciPassthroughBus::new(rtx2070_gpu_and_audio_specs(), true).unwrap();
    let mut hw = RecordingBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();

    // Program 64-bit MSI at cap 0x60: addr=0xFEE0_2000 (dest APIC 2), data=0x0051 (vector 0x51)
    bus.config_write(gpu, 0x64, AccessWidth::Dword, 0xFEE0_2000, &mut hw);
    bus.config_write(gpu, 0x68, AccessWidth::Dword, 0x0000_0000, &mut hw);
    bus.config_write(gpu, 0x6C, AccessWidth::Word, 0x0051, &mut hw);
    let eff = bus.config_write(gpu, 0x62, AccessWidth::Word, 0x0001, &mut hw);
    assert!(eff.msi_changed);

    let route = bus.msi_route(gpu).unwrap();
    assert!(route.enabled);
    assert_eq!(route.vector, 0x51);
    assert_eq!(route.dest_apic_id, 2);
    assert!(!route.masked);

    // Program MSI-X vector 3 inside BAR0 @ offset 0x2000 + 3*16
    let off = 0x2000 + 3 * 16;
    assert_eq!(bus.msix_table_read(gpu, 0, off + 12, AccessWidth::Dword), Some(1)); // masked at reset
    assert_eq!(bus.msix_table_write(gpu, 0, off, AccessWidth::Dword, 0xFEE0_4000), Some(true));
    assert_eq!(bus.msix_table_write(gpu, 0, off + 4, AccessWidth::Dword, 0), Some(false));
    assert_eq!(bus.msix_table_write(gpu, 0, off + 8, AccessWidth::Dword, 0x0062), Some(true));
    assert_eq!(bus.msix_table_write(gpu, 0, off + 12, AccessWidth::Dword, 0), Some(true)); // unmask

    // Enable MSI-X at cap 0x80 (bit 15 = enable)
    let eff = bus.config_write(gpu, 0x82, AccessWidth::Word, 0x8000, &mut hw);
    assert!(eff.msi_changed);

    let msix_route = bus.msix_route(gpu, 3).unwrap();
    assert!(msix_route.enabled);
    assert_eq!(msix_route.vector, 0x62);
    assert_eq!(msix_route.dest_apic_id, 4);
    assert!(!msix_route.masked);

    // Setting Function Mask (bit 14) masks the route cleanly
    bus.config_write(gpu, 0x82, AccessWidth::Word, 0xC000, &mut hw);
    assert!(bus.msix_route(gpu, 3).unwrap().masked);

    // MSI per-vector mask bit 0 and invalid LAPIC address reject spurious routing
    bus.config_write(gpu, 0x70, AccessWidth::Dword, 1, &mut hw);
    assert!(bus.msi_route(gpu).unwrap().masked);
    bus.config_write(gpu, 0x64, AccessWidth::Dword, 0x0000_0000, &mut hw);
    assert!(!bus.msi_route(gpu).unwrap().enabled);
}

#[test]
fn probing_bar_is_excluded_and_cross_function_overlap_is_blocked() {
    let mut bus = PciPassthroughBus::new(rtx2070_gpu_and_audio_specs(), true).unwrap();
    let mut hw = RecordingBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let audio = PciAddress::new(0, 1, 1).unwrap();

    bus.config_write(gpu, 0x04, AccessWidth::Word, PCI_CMD_MEM_SPACE as u32, &mut hw);
    bus.config_write(audio, 0x04, AccessWidth::Word, PCI_CMD_MEM_SPACE as u32, &mut hw);

    // While BAR0 is mid-probe, it must not appear in active NPT mappings
    bus.config_write(gpu, 0x10, AccessWidth::Dword, u32::MAX, &mut hw);
    let maps = bus.active_mmio_mappings(2 << 30);
    assert!(!maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(0)));
    bus.config_write(gpu, 0x10, AccessWidth::Dword, 0xF300_0000, &mut hw);

    // Relocating Audio BAR0 onto GPU BAR0 (0xF300_0000) must be rejected by collision check
    bus.config_write(audio, 0x10, AccessWidth::Dword, 0xF300_0000, &mut hw);
    let maps = bus.active_mmio_mappings(2 << 30);
    assert!(maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(0)));
    assert!(!maps.iter().any(|m| m.guest_addr == audio && m.bar_index == Some(0)));
}

#[test]
fn invalid_passthrough_specs_are_rejected() {
    let base = rtx2070_gpu_and_audio_specs().remove(0);

    // Slot 0 reserved for host bridge
    let mut bad_slot = base.clone();
    bad_slot.guest_dev = 0;
    assert!(PciPassthroughBus::new(vec![bad_slot], true).is_err());

    // 64-bit BAR in slot 5
    let mut bad_bar5 = base.clone();
    bad_bar5.bars = vec![BarSpec {
        index: 5,
        kind: BarKind::Mem64 { prefetchable: true },
        host_base: 0xE000_0000,
        size: 16 << 20,
    }];
    assert!(PciPassthroughBus::new(vec![bad_bar5], true).is_err());

    // MSI-X table extending past backing BAR size
    let mut bad_msix = base.clone();
    bad_msix.msix = Some(MsixCapSpec {
        cap_offset: 0x80,
        table_size: 16,
        table_bar: 0,
        table_offset: (16 << 20) - 64,
        pba_bar: 0,
        pba_offset: 0,
    });
    assert!(PciPassthroughBus::new(vec![bad_msix], true).is_err());

    // Duplicate guest PCI address
    assert!(PciPassthroughBus::new(vec![base.clone(), base], true).is_err());
}

#[test]
fn msix_trap_range_overflow_excludes_bar_instead_of_dropping_trap() {
    let mut spec = rtx2070_gpu_and_audio_specs().remove(0);
    // A 256-byte 64-bit BAR initialized at 0xFFFF_FFFF_FFFF_FE00 has a valid u64 span
    // (end = 0xFFFF_FFFF_FFFF_FF00) and is not mid-probe, but rounding its MSI-X table end up
    // to a 4 KiB page boundary overflows u64. It must be excluded instead of mapped without a trap.
    spec.bars = vec![BarSpec {
        index: 0,
        kind: BarKind::Mem64 { prefetchable: false },
        host_base: 0xFFFF_FFFF_FFFF_FE00,
        size: 256,
    }];
    spec.msix = Some(MsixCapSpec {
        cap_offset: 0x80,
        table_size: 4,
        table_bar: 0,
        table_offset: 0,
        pba_bar: 0,
        pba_offset: 64,
    });
    spec.rom = None;

    let mut bus = PciPassthroughBus::new(vec![spec], true).unwrap();
    let mut hw = RecordingBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    bus.config_write(gpu, 0x04, AccessWidth::Word, PCI_CMD_MEM_SPACE as u32, &mut hw);
    assert!(
        bus.active_mmio_mappings(2 << 30).is_empty(),
        "BAR whose required MSI-X trap range overflows u64 must never be mapped untrapped"
    );

    // Relocating the same BAR down to a normal 4 KiB-safe guest address succeeds with a trap.
    bus.config_write(gpu, 0x10, AccessWidth::Dword, 0xF300_0000, &mut hw);
    bus.config_write(gpu, 0x14, AccessWidth::Dword, 0, &mut hw);
    let maps = bus.active_mmio_mappings(2 << 30);
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].msix_trap_range, Some(0xF300_0000..0xF300_1000));
}

#[test]
fn split_ram_above_3gib_allows_pci_hole_bars_and_blocks_low_and_high_ram_overlap() {
    let mut bus = PciPassthroughBus::new(rtx2070_gpu_and_audio_specs(), true).unwrap();
    let mut hw = RecordingBackend::default();
    let gpu = PciAddress::new(0, 1, 0).unwrap();
    let guest_ram_6gib = 6u64 << 30;

    bus.config_write(gpu, 0x04, AccessWidth::Word, PCI_CMD_MEM_SPACE as u32, &mut hw);

    // Default RTX 2070 BARs sit inside the 3..4 GiB PCI hole (0xE000_0000..0xF400_0000),
    // which is unmapped between low RAM (0..3 GiB) and high RAM (4..7 GiB).
    let maps = bus.active_mmio_mappings(guest_ram_6gib);
    assert!(
        maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(0) && m.guest_base == 0xF300_0000),
        "6 GiB split-RAM guest must map BAR0 inside the 3..4 GiB PCI hole"
    );
    assert!(
        maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(1) && m.guest_base == 0xE000_0000),
        "6 GiB split-RAM guest must map 256 MiB BAR1 inside the 3..4 GiB PCI hole"
    );

    // Relocating BAR0 into low RAM (< 3 GiB) must be rejected.
    bus.config_write(gpu, 0x10, AccessWidth::Dword, 0x8000_0000, &mut hw);
    let maps = bus.active_mmio_mappings(guest_ram_6gib);
    assert!(!maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(0)));

    // Relocating 64-bit BAR1 into high RAM (4..7 GiB) must also be rejected.
    bus.config_write(gpu, 0x14, AccessWidth::Dword, 0x0000_0000, &mut hw);
    bus.config_write(gpu, 0x18, AccessWidth::Dword, 0x0000_0001, &mut hw);
    let maps = bus.active_mmio_mappings(guest_ram_6gib);
    assert!(!maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(1)));

    // Relocating 64-bit BAR1 above high RAM (>= 7 GiB) succeeds.
    bus.config_write(gpu, 0x14, AccessWidth::Dword, 0x0000_0000, &mut hw);
    bus.config_write(gpu, 0x18, AccessWidth::Dword, 0x0000_0002, &mut hw);
    let maps = bus.active_mmio_mappings(guest_ram_6gib);
    assert!(
        maps.iter().any(|m| m.guest_addr == gpu && m.bar_index == Some(1) && m.guest_base == 0x2_0000_0000),
        "BAR above 7 GiB high RAM must be accepted"
    );
}

#[test]
fn a_guest_resets_its_card_only_with_permission() {
    let spec = |can_reset: u8| {
        let mut spec = rtx2070_gpu_and_audio_specs().swap_remove(0);
        spec.config_snapshot[0x81] = 0xA0;
        spec.config_snapshot[0xA0] = 0x10; // PCI Express
        spec.config_snapshot[0xA7] = can_reset;
        spec
    };
    let card = PciAddress::new(0, 1, 0).unwrap();
    let start = |bus: &mut PciPassthroughBus, backend: &mut RecordingBackend| {
        // Linux reads the control register, sets the bit and writes 16 bits.
        let control = bus.config_read(card, 0xA8, AccessWidth::Word);
        bus.config_write(card, 0xA8, AccessWidth::Word, control | 1 << 15, backend)
    };
    let mut backend = RecordingBackend { may_reset: true, ..Default::default() };
    let mut bus = PciPassthroughBus::new(vec![spec(1 << 4)], true).unwrap();
    assert!(start(&mut bus, &mut backend).msi_changed);
    assert_eq!(backend.resets, [PciAddress::new(7, 0, 0).unwrap()]);
    // The bit reads as zero again, and another value of the register does nothing.
    assert_eq!(bus.config_read(card, 0xA8, AccessWidth::Word) & 1 << 15, 0);
    assert!(!bus.config_write(card, 0xA8, AccessWidth::Word, 0x20, &mut backend).msi_changed);

    // The graphics service, a card outside of its domain and a card without this reset.
    let mut service = RecordingBackend::default();
    assert!(!start(&mut bus, &mut service).msi_changed);
    let mut open = PciPassthroughBus::new(vec![spec(1 << 4)], false).unwrap();
    assert!(!start(&mut open, &mut backend).msi_changed);
    let mut old = PciPassthroughBus::new(vec![spec(0)], true).unwrap();
    assert!(!start(&mut old, &mut backend).msi_changed);
    assert_eq!((service.resets.len(), backend.resets.len()), (0, 1));
}
