use cranos_runtime::vtx_devices::{
    LAPIC_MMIO_BASE, VTX_DEV_BAR0_EXPECTED_XOR, VTX_DEV_BAR0_WRITE_VAL, VTX_DEV_CODE_GPA,
    VTX_DEV_GUEST_CODE, VTX_DEV_IDT_GPA, VTX_DEV_ISR_PCI_CODE, VTX_DEV_ISR_PCI_GPA,
    VTX_DEV_ISR_PIT_CODE, VTX_DEV_ISR_PIT_GPA, VTX_DEV_ISR_TIMER_CODE, VTX_DEV_ISR_TIMER_GPA,
    VTX_DEV_LAPIC_TIMER_VECTOR, VTX_DEV_PCI_IRQ_VECTOR, VTX_DEV_PIT_IRQ_VECTOR, VTX_DEV_RAM_BYTES,
    VTX_IOAPIC_MMIO_BASE, VTX_PCI_BAR_REG_IRQ_CTRL, VTX_PCI_BAR_REG_IRQ_STATUS,
    VTX_PCI_BAR_REG_SCRATCH, VTX_PCI_BAR_REG_SCRATCH_XOR, VTX_PCI_BAR_XOR_MASK,
    VTX_PCI_PROBE_BAR0_DEFAULT, VTX_PCI_PROBE_CF8_BAR0, VTX_PCI_PROBE_CF8_ID,
    VTX_PCI_PROBE_VENDOR_DEVICE, VtxBarRegisterError, VtxDeviceBus, VtxDeviceBusSnapshot,
    VtxDeviceSnapshotError, device_probe_guest_state, populate_vtx_device_probe_ram,
};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, IrqInjectAction, MmioReg, MmioWidth, RFLAGS_IF_BIT, VtxIrqInjector,
    decode_mmio_insn,
};

fn sample_caps() -> VmxCapabilities {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxCapabilities::from_msrs(VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE),
        procbased_ctls2: ctl(
            0,
            PROC2_ENABLE_EPT
                | PROC2_ENABLE_VPID
                | PROC2_UNRESTRICTED_GUEST
                | PROC2_ENABLE_RDTSCP
                | PROC2_ENABLE_INVPCID,
        ),
        exit_ctls: ctl(0x0003_6DFF, 0x007F_FFFF),
        entry_ctls: ctl(0x0000_11FF, 0x0000_FFFF),
        ept_vpid_cap: EPT_CAP_EXECUTE_ONLY
            | EPT_CAP_PAGE_WALK_4
            | EPT_CAP_MEMORY_TYPE_UC
            | EPT_CAP_MEMORY_TYPE_WB
            | EPT_CAP_2M_PAGES
            | EPT_CAP_1G_PAGES
            | EPT_CAP_INVEPT
            | EPT_CAP_AD_FLAGS
            | EPT_CAP_INVEPT_SINGLE_CONTEXT
            | EPT_CAP_INVEPT_ALL_CONTEXT
            | EPT_CAP_INVVPID
            | EPT_CAP_INVVPID_SINGLE_CONTEXT
            | EPT_CAP_INVVPID_ALL_CONTEXT,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_FFFF,
    })
    .expect("valid sample Intel VMX capabilities")
}

#[test]
fn pci_config_bar0_mmio_pio_and_legacy_ports_route_cleanly() {
    let mut bus = VtxDeviceBus::new(2_500_000_000);

    // 1. Scan 00:03.0 Vendor/Device & BAR0 via 0xCF8 / 0xCFC.
    bus.pio_out(0x0CF8, 4, VTX_PCI_PROBE_CF8_ID);
    assert_eq!(bus.pio_in(0x0CF8, 4), VTX_PCI_PROBE_CF8_ID);
    assert_eq!(bus.pio_in(0x0CFC, 4), VTX_PCI_PROBE_VENDOR_DEVICE);

    bus.pio_out(0x0CF8, 4, VTX_PCI_PROBE_CF8_BAR0);
    let raw_bar0 = bus.pio_in(0x0CFC, 4);
    let bar0 = u64::from(raw_bar0 & !0xF);
    assert_eq!(bar0, VTX_PCI_PROBE_BAR0_DEFAULT);

    // Non-existent PCI slot returns all-ones.
    bus.pio_out(0x0CF8, 4, 0x8000_F000);
    assert_eq!(bus.pio_in(0x0CFC, 4), 0xFFFF_FFFF);

    // 2. Read/write active PCI BAR0 MMIO registers.
    assert!(bus.handles_mmio(bar0));
    assert!(bus.mmio_write(
        bar0 + VTX_PCI_BAR_REG_SCRATCH,
        4,
        u64::from(VTX_DEV_BAR0_WRITE_VAL)
    ));
    assert_eq!(
        bus.mmio_read(bar0 + VTX_PCI_BAR_REG_SCRATCH, 4),
        Some(u64::from(VTX_DEV_BAR0_WRITE_VAL))
    );
    assert_eq!(
        bus.mmio_read(bar0 + VTX_PCI_BAR_REG_SCRATCH_XOR, 4),
        Some(u64::from(VTX_DEV_BAR0_EXPECTED_XOR))
    );

    // 3. ECAM MMIO mirrors 00:00.0 Q35 Host Bridge VID/DID (0x29C0_8086).
    let (ecam_base, _) = bus.pci().pciexbar().expect("ECAM enabled by default");
    assert_eq!(bus.mmio_read(ecam_base, 4), Some(0x29C0_8086));

    // 4. Register an extra synthetic BAR window and verify overlap/misalign rejection.
    assert_eq!(
        bus.register_mmio_bar(0xC300_0001, 0x1000, 12, 0xAAAA_5555),
        Err(VtxBarRegisterError::ZeroOrMisalignedWindow)
    );
    assert_eq!(
        bus.register_mmio_bar(LAPIC_MMIO_BASE, 0x1000, 12, 0xAAAA_5555),
        Err(VtxBarRegisterError::OverlapsExistingWindow)
    );
    assert_eq!(
        bus.register_mmio_bar(bar0, 0x1000, 12, 0xAAAA_5555),
        Err(VtxBarRegisterError::OverlapsExistingWindow)
    );
    bus.register_mmio_bar(0xC300_0000, 0x1000, 12, 0x1122_3344)
        .expect("register custom BAR");
    assert!(bus.mmio_write(0xC300_0000, 4, 0x5566_7788));
    assert_eq!(
        bus.mmio_read(0xC300_0004, 4),
        Some(0x5566_7788 ^ 0x1122_3344)
    );

    // Unmapped MMIO fails closed.
    assert!(!bus.handles_mmio(0x9000_0000));
    assert_eq!(bus.mmio_read(0x9000_0000, 4), None);
    assert!(!bus.mmio_write(0x9000_0000, 4, 1));

    // 5. Legacy PIC, CMOS/RTC, port 0x61, and COM1 DLAB filtering.
    assert_eq!(bus.pio_in(0x0021, 1), 0xFF);
    bus.pio_out(0x0021, 1, 0xFE);
    assert_eq!(bus.pio_in(0x0021, 1), 0xFE);

    bus.pio_out(0x0070, 1, 0x0A);
    assert_eq!(bus.pio_in(0x0071, 1) & 0x80, 0); // UIP=0
    bus.pio_out(0x0070, 1, 0x0D);
    assert_eq!(bus.pio_in(0x0071, 1), 0x80); // VRT=1

    let p61_a = bus.pio_in(0x0061, 1);
    let p61_b = bus.pio_in(0x0061, 1);
    assert_ne!(p61_a & 0x30, p61_b & 0x30);

    // COM1 DLAB=1 writes divisor without polluting serial_bytes; DLAB=0 captures text.
    bus.pio_out(0x03FB, 1, 0x80);
    bus.pio_out(0x03F8, 1, 0x01);
    bus.pio_out(0x03FB, 1, 0x03);
    for &b in b"BUS_OK" {
        bus.pio_out(0x03F8, 1, u32::from(b));
    }
    assert_eq!(bus.serial_bytes(), b"BUS_OK");
    assert_eq!(bus.pio_in(0x03FD, 1), 0x60);
    // 16550A FIFO + THRI interrupt semantics on COM1 (IIR = 0xC2 -> ack clears to 0xC1).
    bus.pio_out(0x03FA, 1, 0xC7); // FCR enable FIFO
    assert_eq!(bus.pio_in(0x03FA, 1), 0xC1);
    bus.pio_out(0x03FC, 1, 0x0B); // MCR: DTR | RTS | OUT2
    bus.pio_out(0x03F9, 1, 0x02); // IER: THRI
    assert_eq!(bus.pio_in(0x03FA, 1), 0xC2);
    assert_eq!(bus.pio_in(0x03FA, 1), 0xC1);
    bus.pio_out(0x03F9, 1, 0x00);
    assert!(!bus.reset_requested());
    bus.pio_out(0x0064, 1, 0xFE);
    assert!(bus.reset_requested());
}

#[test]
fn lapic_ioapic_pit_and_pci_irqs_deliver_with_priority_and_eoi() {
    let mut bus = VtxDeviceBus::new(2_000_000_000);
    let mut injector = VtxIrqInjector::new();
    let ready_state = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    };

    // Enable LAPIC via SVR = 0x1FF.
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x0F0, 4, 0x1FF));

    // Program IOAPIC GSI 11 -> vector 0x51 (level-triggered, unmasked, physical dest APIC 0).
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x27));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x26));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0x0000_8051));

    // Program IOAPIC GSI 2 (PIT IRQ 0) -> vector 0x53 (edge-triggered, unmasked).
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x15));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x14));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0x0000_0053));

    // Raise PCI BAR0 IRQ (level-triggered GSI 11 -> vector 0x51).
    let bar0 = bus.pci().nvme_bar();
    assert!(bus.mmio_write(bar0 + VTX_PCI_BAR_REG_IRQ_CTRL, 4, 1));
    assert_eq!(
        bus.mmio_read(bar0 + VTX_PCI_BAR_REG_IRQ_STATUS, 4),
        Some(0b11)
    );
    assert_eq!(bus.poll_interrupts(0, &mut injector), 1);

    let injected = injector.next_action(ready_state);
    match injected {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, VTX_DEV_PCI_IRQ_VECTOR),
        other => panic!("expected PCI IRQ injection, got {other:?}"),
    }
    assert_eq!(bus.lapic().highest_isr(), Some(VTX_DEV_PCI_IRQ_VECTOR));

    // While 0x51 (priority class 5) is in-service, a lower-priority LAPIC timer 0x40 waits in IRR!
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x3E0, 4, 0x3)); // div 16 -> 6.25 MHz
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x320, 4, 0x40)); // vector 0x40 one-shot
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x380, 4, 625)); // 100 us
    assert!(bus.has_armed_timer());
    assert_eq!(bus.poll_interrupts(150_000, &mut injector), 0);
    assert_eq!(bus.stats().lapic_timer_ticks, 1);
    assert!(!injector.has_pending());

    // Deassert PCI IRQ line and send LAPIC EOI (0xFEE0_00B0) -> clears 0x51 ISR & IOAPIC Remote-IRR.
    assert!(bus.mmio_write(bar0 + VTX_PCI_BAR_REG_IRQ_CTRL, 4, 0));
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x0B0, 4, 0));
    assert_eq!(bus.lapic().highest_isr(), None);
    assert_eq!(bus.stats().lapic_eois, 1);

    // Next poll immediately dispatches the waiting 0x40 LAPIC timer vector!
    assert_eq!(bus.poll_interrupts(0, &mut injector), 1);
    match injector.next_action(ready_state) {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, 0x40),
        other => panic!("expected deferred LAPIC timer vector 0x40, got {other:?}"),
    }
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x0B0, 4, 0));

    // Program PIT channel 0 one-shot (~100 us: 120 ticks at 1.193182 MHz) -> IOAPIC GSI 2 -> 0x53.
    bus.pio_out(0x0043, 1, 0x30);
    bus.pio_out(0x0040, 1, 120);
    bus.pio_out(0x0040, 1, 0);
    assert_eq!(bus.poll_interrupts(50_000, &mut injector), 0);
    assert_eq!(bus.poll_interrupts(100_000, &mut injector), 1);
    assert_eq!(bus.stats().pit_ticks, 1);
    match injector.next_action(ready_state) {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, VTX_DEV_PIT_IRQ_VECTOR),
        other => panic!("expected PIT IRQ vector 0x53, got {other:?}"),
    }
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x0B0, 4, 0));
    assert_eq!(bus.stats().lapic_eois, 3);
}

#[test]
fn device_bus_snapshot_crnvtxd1_roundtrips_detects_crc_tamper_and_survives_100_resets() {
    let mut bus = VtxDeviceBus::new(3_000_000_000);
    bus.register_mmio_bar(0xC400_0000, 0x1000, 14, 0xDEAD_C0DE)
        .unwrap();
    assert!(bus.mmio_write(LAPIC_MMIO_BASE + 0x0F0, 4, 0x1FF));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x26));
    assert!(bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0x0000_8051));
    assert!(bus.mmio_write(
        VTX_PCI_PROBE_BAR0_DEFAULT + VTX_PCI_BAR_REG_SCRATCH,
        4,
        0xCAFE_1234
    ));
    assert!(bus.mmio_write(0xC400_0000, 4, 0x1111_2222));
    bus.pio_out(0x0043, 1, 0x34); // PIT periodic
    bus.pio_out(0x0040, 1, 0xE8);
    bus.pio_out(0x0040, 1, 0x03);
    let mut inj = VtxIrqInjector::new();
    bus.poll_interrupts(10_000, &mut inj);

    let snap = bus.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], b"CRNVTXD1");
    let decoded = VtxDeviceBusSnapshot::decode(&encoded).expect("valid CRNVTXD1 snapshot");
    assert_eq!(decoded, snap);

    // Bit flip anywhere triggers ChecksumMismatch.
    let mut tampered = encoded.clone();
    tampered[24] ^= 0x01;
    assert!(matches!(
        VtxDeviceBusSnapshot::decode(&tampered),
        Err(VtxDeviceSnapshotError::ChecksumMismatch { .. })
    ));

    // Bad magic / truncation rejected fail-closed.
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        VtxDeviceBusSnapshot::decode(&bad_magic),
        Err(VtxDeviceSnapshotError::InvalidMagic)
    );
    assert_eq!(
        VtxDeviceBusSnapshot::decode(&encoded[..12]),
        Err(VtxDeviceSnapshotError::TooShort)
    );

    // Restore into a fresh bus and verify exact device state preservation.
    let mut restored = VtxDeviceBus::new(1_000_000_000);
    restored
        .restore_snapshot(&decoded)
        .expect("restore snapshot");
    assert_eq!(restored.tsc_hz(), 3_000_000_000);
    assert_eq!(restored.clock_ns(), 10_000);
    assert_eq!(
        restored.mmio_read(VTX_PCI_PROBE_BAR0_DEFAULT + VTX_PCI_BAR_REG_SCRATCH_XOR, 4),
        Some(u64::from(0xCAFE_1234 ^ VTX_PCI_BAR_XOR_MASK))
    );
    assert_eq!(
        restored.mmio_read(0xC400_0004, 4),
        Some(0x1111_2222 ^ 0xDEAD_C0DE)
    );

    // 100-cycle device-reset churn leaves zero leaked state.
    for cycle in 0u32..100 {
        bus.pio_out(0x03F8, 1, u32::from(b'A'));
        bus.mmio_write(
            VTX_PCI_PROBE_BAR0_DEFAULT + VTX_PCI_BAR_REG_SCRATCH,
            4,
            u64::from(cycle),
        );
        bus.mmio_write(LAPIC_MMIO_BASE + 0x0F0, 4, 0x1FF);
        bus.mmio_write(VTX_PCI_PROBE_BAR0_DEFAULT + VTX_PCI_BAR_REG_IRQ_CTRL, 4, 1);
        bus.poll_interrupts(5_000, &mut inj);
        bus.reset();
        inj = VtxIrqInjector::new();
        assert_eq!(bus.clock_ns(), 0);
        assert_eq!(bus.serial_bytes(), b"");
        assert_eq!(bus.lapic_irr(), &[0; 4]);
        assert_eq!(bus.lapic().highest_isr(), None);
        assert_eq!(bus.pci_bar0_regs().scratch, 0);
        assert!(!bus.pci_bar0_regs().irq_asserted);
        assert_eq!(bus.stats().pio_writes, 0);
    }
}

#[test]
fn device_probe_guest_ram_idt_and_all_embedded_mmio_instructions_decode_cleanly() {
    let caps = sample_caps();
    let guest_state = device_probe_guest_state(&caps).expect("valid device probe VMCS guest state");
    assert_eq!(guest_state.rip, VTX_DEV_CODE_GPA);
    assert_eq!(guest_state.idtr_base, VTX_DEV_IDT_GPA);

    let mut ram = vec![0u8; VTX_DEV_RAM_BYTES];
    populate_vtx_device_probe_ram(&mut ram).expect("populate device probe RAM");

    // Verify all 3 IDT 64-bit Interrupt Gates point at their exact ISR GPAs.
    for (vec, expected_isr) in [
        (VTX_DEV_PCI_IRQ_VECTOR, VTX_DEV_ISR_PCI_GPA),
        (VTX_DEV_LAPIC_TIMER_VECTOR, VTX_DEV_ISR_TIMER_GPA),
        (VTX_DEV_PIT_IRQ_VECTOR, VTX_DEV_ISR_PIT_GPA),
    ] {
        let off = (VTX_DEV_IDT_GPA as usize) + usize::from(vec) * 16;
        let lo = u64::from(u16::from_le_bytes([ram[off], ram[off + 1]]));
        let mid = u64::from(u16::from_le_bytes([ram[off + 6], ram[off + 7]]));
        let hi = u64::from(u32::from_le_bytes([
            ram[off + 8],
            ram[off + 9],
            ram[off + 10],
            ram[off + 11],
        ]));
        assert_eq!(lo | (mid << 16) | (hi << 32), expected_isr);
        assert_eq!(ram[off + 5], 0x8E);
    }

    // Decode every MMIO instruction embedded in the 3 ISRs.
    let pci_deassert = decode_mmio_insn(&VTX_DEV_ISR_PCI_CODE[6..]).expect("PCI ISR deassert");
    assert!(
        pci_deassert.is_write
            && pci_deassert.width == MmioWidth::Dword4
            && pci_deassert.imm == Some(0)
    );
    assert_eq!(pci_deassert.insn_len, 6);

    let pci_eoi = decode_mmio_insn(&VTX_DEV_ISR_PCI_CODE[25..]).expect("PCI ISR EOI");
    assert!(pci_eoi.is_write && pci_eoi.width == MmioWidth::Dword4 && pci_eoi.imm == Some(0));
    assert_eq!(pci_eoi.insn_len, 6);

    let timer_eoi = decode_mmio_insn(&VTX_DEV_ISR_TIMER_CODE[14..]).expect("Timer ISR EOI");
    assert!(timer_eoi.is_write && timer_eoi.width == MmioWidth::Dword4 && timer_eoi.imm == Some(0));
    assert_eq!(timer_eoi.insn_len, 6);

    let pit_eoi = decode_mmio_insn(&VTX_DEV_ISR_PIT_CODE[14..]).expect("PIT ISR EOI");
    assert!(pit_eoi.is_write && pit_eoi.width == MmioWidth::Dword4 && pit_eoi.imm == Some(0));
    assert_eq!(pit_eoi.insn_len, 6);

    // Decode key MMIO instructions in VTX_DEV_GUEST_CODE:
    // BAR0 write [rbx], eax (at offset 61), BAR0 read ecx, [rbx+4] (at offset 63),
    // LAPIC SVR write [rbp+0xF0], eax (at offset 84), IOAPIC writes (at offset 95..),
    // PCI IRQ raise [rbx+8], 1 (at offset 147), LAPIC timer writes (at offset 157..).
    let bar_wr = decode_mmio_insn(&VTX_DEV_GUEST_CODE[61..]).expect("BAR0 write");
    assert!(bar_wr.is_write && bar_wr.reg == Some(MmioReg::Rax) && bar_wr.insn_len == 2);

    let bar_rd = decode_mmio_insn(&VTX_DEV_GUEST_CODE[63..]).expect("BAR0 read");
    assert!(!bar_rd.is_write && bar_rd.reg == Some(MmioReg::Rcx) && bar_rd.insn_len == 3);

    let svr_wr = decode_mmio_insn(&VTX_DEV_GUEST_CODE[84..]).expect("LAPIC SVR write");
    assert!(svr_wr.is_write && svr_wr.reg == Some(MmioReg::Rax) && svr_wr.insn_len == 6);

    let ioapic_sel = decode_mmio_insn(&VTX_DEV_GUEST_CODE[95..]).expect("IOAPIC IOREGSEL");
    assert!(ioapic_sel.is_write && ioapic_sel.imm == Some(0x27) && ioapic_sel.insn_len == 6);

    let ioapic_win = decode_mmio_insn(&VTX_DEV_GUEST_CODE[101..]).expect("IOAPIC IOWIN");
    assert!(ioapic_win.is_write && ioapic_win.imm == Some(0) && ioapic_win.insn_len == 7);

    let pci_irq_wr = decode_mmio_insn(&VTX_DEV_GUEST_CODE[147..]).expect("PCI IRQ raise");
    assert!(pci_irq_wr.is_write && pci_irq_wr.imm == Some(1) && pci_irq_wr.insn_len == 7);

    let lapic_dcr = decode_mmio_insn(&VTX_DEV_GUEST_CODE[157..]).expect("LAPIC DCR write");
    assert!(lapic_dcr.is_write && lapic_dcr.imm == Some(3) && lapic_dcr.insn_len == 10);

    let lapic_lvt = decode_mmio_insn(&VTX_DEV_GUEST_CODE[167..]).expect("LAPIC LVT write");
    assert!(lapic_lvt.is_write && lapic_lvt.imm == Some(0x52) && lapic_lvt.insn_len == 10);

    let lapic_init = decode_mmio_insn(&VTX_DEV_GUEST_CODE[177..]).expect("LAPIC INIT write");
    assert!(lapic_init.is_write && lapic_init.imm == Some(2000) && lapic_init.insn_len == 10);
}
