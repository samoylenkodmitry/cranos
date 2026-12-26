use core::cell::{Cell, RefCell};
use cranos_runtime::net_irq::{
    ArmOutcome, E1000_IMS_MASK_RX, E1000_ITR_250US, IrqMode, LAPIC_MSI_BASE_ADDR, MsiAddrData,
    NicIrqOps, NicIrqState, PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE,
    PciMsiInfo, PciMsiLayout, RTL8168_INTR_MASK_RX, RTL8168_INTR_MITIGATE_IMMEDIATE,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpEvent {
    ClearStatus,
    Mask,
    UnmaskAndFlush,
    CheckRx(bool),
}

struct MockNic {
    masked: Cell<bool>,
    status_latched: Cell<bool>,
    rx_ready: Cell<bool>,
    /// Optional fault injection: flip `rx_ready` to `true` right inside `unmask_hw_rx_irq_and_flush`
    /// to simulate a packet landing in the exact race window between pre-check and unmask!
    inject_packet_during_unmask: Cell<bool>,
    log: RefCell<Vec<OpEvent>>,
}

impl MockNic {
    fn new() -> Self {
        Self {
            masked: Cell::new(true),
            status_latched: Cell::new(false),
            rx_ready: Cell::new(false),
            inject_packet_during_unmask: Cell::new(false),
            log: RefCell::new(Vec::new()),
        }
    }

    fn take_log(&self) -> Vec<OpEvent> {
        core::mem::take(&mut *self.log.borrow_mut())
    }
}

impl NicIrqOps for MockNic {
    fn clear_hw_irq_status(&self) {
        self.status_latched.set(false);
        self.log.borrow_mut().push(OpEvent::ClearStatus);
    }

    fn mask_hw_rx_irq(&self) {
        self.masked.set(true);
        self.log.borrow_mut().push(OpEvent::Mask);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        self.masked.set(false);
        self.log.borrow_mut().push(OpEvent::UnmaskAndFlush);
        if self.inject_packet_during_unmask.replace(false) {
            self.rx_ready.set(true);
            self.status_latched.set(true);
        }
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        let ready = self.rx_ready.get();
        self.log.borrow_mut().push(OpEvent::CheckRx(ready));
        ready
    }
}

fn sample_msi(vector: u8) -> PciMsiInfo {
    PciMsiInfo {
        cap_offset: 0x50,
        is_64bit: true,
        per_vector_masking: true,
        vector,
        dest_apic_id: 0,
    }
}

#[test]
fn pci_msi_32bit_and_64bit_capability_layout_and_addr_data_encoding() {
    // 32-bit MSI without per-vector masking (`ctrl = 0x0000`).
    let msi32 = PciMsiLayout::decode(0x50, 0x0000).expect("valid 32-bit MSI");
    assert!(!msi32.is_64bit);
    assert!(!msi32.per_vector_masking);
    assert_eq!(msi32.ctrl_offset(), 0x52);
    assert_eq!(msi32.addr_lo_offset(), 0x54);
    assert_eq!(msi32.addr_hi_offset(), None);
    assert_eq!(msi32.data_offset(), 0x58);
    assert_eq!(msi32.mask_offset(), None);

    // 64-bit MSI with per-vector masking (e.g. Realtek RTL8168 / Intel 82574L e1000e).
    let msi64 = PciMsiLayout::decode(0xD0, (1 << 7) | (1 << 8) | (2 << 1)).expect("64-bit MSI");
    assert!(msi64.is_64bit);
    assert!(msi64.per_vector_masking);
    assert_eq!(msi64.multiple_msg_capable_log2, 2);
    assert_eq!(msi64.ctrl_offset(), 0xD2);
    assert_eq!(msi64.addr_lo_offset(), 0xD4);
    assert_eq!(msi64.addr_hi_offset(), Some(0xD8));
    assert_eq!(msi64.data_offset(), 0xDC);
    assert_eq!(msi64.mask_offset(), Some(0xE0));

    // Enabling single-vector MSI clears MME bits [6:4] and sets bit 0.
    let enabled = PciMsiLayout::enable_single_vector_ctrl(0x0180 | (3 << 4));
    assert_eq!(enabled & 0x0071, 0x0001);
    assert_eq!(PciMsiLayout::disable_ctrl(enabled) & 0x0001, 0);

    // PCI command enables Memory Space + Bus Master + INTx Disable while preserving lower bits.
    let cmd = PciMsiLayout::pci_cmd_for_msi(0x0001);
    assert_eq!(
        cmd,
        0x0001 | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE
    );
    assert_eq!(PciMsiLayout::disable_msix_ctrl(0x8004), 0x0004);

    // Physical LAPIC destination MSI encoding for BSP APIC ID 0 and APIC ID 12.
    let ad0 = MsiAddrData::for_bsp_physical(0x43, 0).expect("valid vector 0x43, apic 0");
    assert_eq!(ad0.addr_lo, LAPIC_MSI_BASE_ADDR);
    assert_eq!(ad0.addr_hi, 0);
    assert_eq!(ad0.data, 0x0043);

    let ad12 = MsiAddrData::for_bsp_physical(0x43, 12).expect("valid vector 0x43, apic 12");
    assert_eq!(ad12.addr_lo, 0xFEE0_C000);
    assert_eq!(ad12.data, 0x0043);

    // Fail-closed bounds checks on invalid capability offsets, exception vectors, and >8-bit APIC ID.
    assert!(PciMsiLayout::decode(0x3C, 0).is_none());
    assert!(PciMsiLayout::decode(0x51, 0).is_none());
    assert!(PciMsiLayout::decode(0xF0, (1 << 7) | (1 << 8)).is_none());
    assert!(MsiAddrData::for_bsp_physical(0x1F, 0).is_none());
    assert!(MsiAddrData::for_bsp_physical(0xFF, 0).is_none());
    assert!(MsiAddrData::for_bsp_physical(0x43, 256).is_none());

    // Verify documented hardware register masks stay pinned.
    assert_eq!(RTL8168_INTR_MASK_RX, 0x0013);
    assert_eq!(RTL8168_INTR_MITIGATE_IMMEDIATE, 0x0000);
    assert_eq!(E1000_IMS_MASK_RX, 0x00D0);
    assert_eq!(E1000_ITR_250US, 976);
}

#[test]
fn napi_arm_race_window_double_check_and_burst_suppression_invariants() {
    let nic = MockNic::new();
    let mut state = NicIrqState::with_msi(sample_msi(0x43));

    assert!(state.is_msi_enabled());
    assert!(!state.is_armed());
    assert!(nic.masked.get());

    // 1. Clean idle arm -> packet wakes BSP -> disarm masks NIC before active drain.
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
    assert!(state.is_armed());
    assert!(!nic.masked.get());
    assert_eq!(
        nic.take_log(),
        vec![
            OpEvent::CheckRx(false),
            OpEvent::ClearStatus,
            OpEvent::UnmaskAndFlush,
            OpEvent::CheckRx(false),
        ]
    );

    // Packet arrives during sleep and fires MSI vector 0x43.
    nic.rx_ready.set(true);
    nic.status_latched.set(true);
    assert!(state.disarm_on_wake(&nic, true));
    assert!(!state.is_armed());
    assert!(nic.masked.get());
    assert!(!nic.status_latched.get());
    assert_eq!(nic.take_log(), vec![OpEvent::Mask, OpEvent::ClearStatus]);

    // 2. Pre-unmask race: packet still pending in RX ring when BSP tries to sleep -> zero MMIO unmask!
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::RxAlreadyPending);
    assert!(!state.is_armed());
    assert!(nic.masked.get());
    assert_eq!(nic.take_log(), vec![OpEvent::CheckRx(true)]);

    // Drain finishes.
    nic.rx_ready.set(false);

    // 3. Exact unmask race window: packet lands RIGHT AFTER pre-check and DURING unmask!
    // Post-unmask double-check MUST catch it, re-mask, clear status, and skip HLT!
    nic.inject_packet_during_unmask.set(true);
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::RxAlreadyPending);
    assert!(!state.is_armed());
    assert!(nic.masked.get());
    assert!(!nic.status_latched.get());
    assert_eq!(
        nic.take_log(),
        vec![
            OpEvent::CheckRx(false),
            OpEvent::ClearStatus,
            OpEvent::UnmaskAndFlush,
            OpEvent::CheckRx(true),
            OpEvent::Mask,
            OpEvent::ClearStatus,
        ]
    );

    // 4. Timer tick wake without NIC IRQ: disarm masks NIC cleanly without incrementing `wakes`.
    nic.rx_ready.set(false);
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
    assert!(!state.disarm_on_wake(&nic, false));
    assert!(nic.masked.get());

    // Calling disarm a second time while already masked is a zero-MMIO no-op.
    let _ = nic.take_log();
    assert!(!state.disarm_on_wake(&nic, false));
    assert!(nic.take_log().is_empty());

    let st = state.stats();
    assert_eq!(st.mode, IrqMode::Msi);
    assert_eq!(st.vector, 0x43);
    assert_eq!(st.arms, 2);
    assert_eq!(st.wakes, 1);
    assert_eq!(st.races_caught, 2);
}

#[test]
fn polling_fallback_and_100_cycle_s3_suspend_resume_rearm_invariants() {
    let nic = MockNic::new();

    // Non-MSI NIC (e.g. legacy QEMU e1000 8086:100E): zero MMIO writes, clean fallback.
    let mut legacy = NicIrqState::disabled();
    assert!(!legacy.is_msi_enabled());
    assert_eq!(legacy.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert!(!legacy.disarm_on_wake(&nic, false));
    assert!(nic.take_log().is_empty());
    assert_eq!(legacy.stats().mode, IrqMode::None);
    assert_eq!(legacy.stats().vector, 0);

    // 100 consecutive S3 suspend/resume + idle-arm/wake cycles preserve clean masked/armed states.
    let mut state = NicIrqState::with_msi(sample_msi(0x43));
    for cycle in 0..100u64 {
        assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
        assert!(!nic.masked.get());

        // Suspend mid-armed state must mask & clear cleanly.
        state.on_suspend(&nic);
        assert!(!state.is_armed());
        assert!(nic.masked.get());

        // Resume restores PCI MSI and keeps NIC masked until next idle arm.
        state.on_resume(Some(sample_msi(0x43)), &nic);
        assert!(state.is_msi_enabled());
        assert!(!state.is_armed());
        assert!(nic.masked.get());

        // First post-resume idle arm & RX IRQ wake succeeds immediately.
        assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
        assert!(state.disarm_on_wake(&nic, true));
        assert_eq!(state.stats().wakes, cycle + 1);
    }

    // If S3 resume cannot re-acquire MSI, state cleanly degrades to polling-only fallback.
    state.on_resume(None, &nic);
    assert!(!state.is_msi_enabled());
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert_eq!(state.stats().mode, IrqMode::None);
}
