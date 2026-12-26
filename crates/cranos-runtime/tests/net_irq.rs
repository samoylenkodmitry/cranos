use core::alloc::{GlobalAlloc, Layout};
use core::cell::{Cell, RefCell};
use cranos_runtime::net_irq::{
    AX200_CSR_INT_ACK_RX, AX200_CSR_INT_BIT_FH_RX, AX200_CSR_INT_BIT_FH_TX,
    AX200_CSR_INT_BIT_HW_ERR, AX200_CSR_INT_BIT_RF_KILL, AX200_CSR_INT_BIT_RX_PERIODIC,
    AX200_CSR_INT_BIT_SW_ERR, AX200_CSR_INT_BIT_SW_RX, AX200_CSR_INT_MASK_RX,
    AX200_INT_COALESCING_64US, ArmOutcome, Ax200IrqGate, Ax200Lifecycle, E1000_IMS_MASK_RX,
    E1000_ITR_250US, IrqMode, LAPIC_MSI_BASE_ADDR, MsiAddrData, NicIrqOps, NicIrqState,
    PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE, PciMsiInfo, PciMsiLayout,
    RTL8168_INTR_MASK_RX, RTL8168_INTR_MITIGATE_IMMEDIATE, ax200_status_has_rx_irq,
};
use std::alloc::System;

struct CountingAllocator;

thread_local! {
    static COUNT_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

// SAFETY: Delegates directly to `std::alloc::System` while counting allocations only on the
// calling thread when measurement is active (immune to parallel test thread noise).
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT_ALLOCS.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarding unchanged `layout` to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding pointer/layout produced by `System.alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNT_ALLOCS.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarding unchanged arguments to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    COUNT_ALLOCS.with(|a| a.set(true));
    let out = f();
    COUNT_ALLOCS.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(|c| c.get());
    (out, count)
}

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

struct SilentNic {
    masked: Cell<bool>,
    rx_ready: Cell<bool>,
}

impl NicIrqOps for SilentNic {
    fn clear_hw_irq_status(&self) {}

    fn mask_hw_rx_irq(&self) {
        self.masked.set(true);
    }

    fn unmask_hw_rx_irq_and_flush(&self) {
        self.masked.set(false);
    }

    fn has_pending_rx_descriptor(&self) -> bool {
        self.rx_ready.get()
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
    let msi32 = PciMsiLayout::decode(0x50, 0x0000).expect("valid 32-bit MSI");
    assert!(!msi32.is_64bit);
    assert!(!msi32.per_vector_masking);
    assert_eq!(msi32.ctrl_offset(), 0x52);
    assert_eq!(msi32.addr_lo_offset(), 0x54);
    assert_eq!(msi32.addr_hi_offset(), None);
    assert_eq!(msi32.data_offset(), 0x58);
    assert_eq!(msi32.mask_offset(), None);

    let msi64 = PciMsiLayout::decode(0xD0, (1 << 7) | (1 << 8) | (2 << 1)).expect("64-bit MSI");
    assert!(msi64.is_64bit);
    assert!(msi64.per_vector_masking);
    assert_eq!(msi64.multiple_msg_capable_log2, 2);
    assert_eq!(msi64.ctrl_offset(), 0xD2);
    assert_eq!(msi64.addr_lo_offset(), 0xD4);
    assert_eq!(msi64.addr_hi_offset(), Some(0xD8));
    assert_eq!(msi64.data_offset(), 0xDC);
    assert_eq!(msi64.mask_offset(), Some(0xE0));

    let enabled = PciMsiLayout::enable_single_vector_ctrl(0x0180 | (3 << 4));
    assert_eq!(enabled & 0x0071, 0x0001);
    assert_eq!(PciMsiLayout::disable_ctrl(enabled) & 0x0001, 0);

    let cmd = PciMsiLayout::pci_cmd_for_msi(0x0001);
    assert_eq!(
        cmd,
        0x0001 | PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER | PCI_CMD_INTX_DISABLE
    );
    assert_eq!(PciMsiLayout::disable_msix_ctrl(0x8004), 0x0004);

    let ad0 = MsiAddrData::for_bsp_physical(0x43, 0).expect("valid vector 0x43, apic 0");
    assert_eq!(ad0.addr_lo, LAPIC_MSI_BASE_ADDR);
    assert_eq!(ad0.addr_hi, 0);
    assert_eq!(ad0.data, 0x0043);

    let ad12 = MsiAddrData::for_bsp_physical(0x43, 12).expect("valid vector 0x43, apic 12");
    assert_eq!(ad12.addr_lo, 0xFEE0_C000);
    assert_eq!(ad12.data, 0x0043);

    assert!(PciMsiLayout::decode(0x3C, 0).is_none());
    assert!(PciMsiLayout::decode(0x51, 0).is_none());
    assert!(PciMsiLayout::decode(0xF0, (1 << 7) | (1 << 8)).is_none());
    assert!(MsiAddrData::for_bsp_physical(0x1F, 0).is_none());
    assert!(MsiAddrData::for_bsp_physical(0xFF, 0).is_none());
    assert!(MsiAddrData::for_bsp_physical(0x43, 256).is_none());

    assert_eq!(RTL8168_INTR_MASK_RX, 0x0013);
    assert_eq!(RTL8168_INTR_MITIGATE_IMMEDIATE, 0x0000);
    assert_eq!(E1000_IMS_MASK_RX, 0x00D0);
    assert_eq!(E1000_ITR_250US, 976);

    // Verify AX200 CSR bit masks: RX wake mask excludes TX/periodic noise, and ACK mask
    // preserves HW_ERR / SW_ERR / RF_KILL so `poll_hw_internal` never loses fault visibility.
    assert_ne!(AX200_CSR_INT_MASK_RX & AX200_CSR_INT_BIT_FH_RX, 0);
    assert_ne!(AX200_CSR_INT_MASK_RX & AX200_CSR_INT_BIT_SW_RX, 0);
    assert_eq!(AX200_CSR_INT_MASK_RX & AX200_CSR_INT_BIT_FH_TX, 0);
    assert_eq!(AX200_CSR_INT_MASK_RX & AX200_CSR_INT_BIT_RX_PERIODIC, 0);
    assert_eq!(AX200_CSR_INT_ACK_RX & AX200_CSR_INT_BIT_HW_ERR, 0);
    assert_eq!(AX200_CSR_INT_ACK_RX & AX200_CSR_INT_BIT_SW_ERR, 0);
    assert_eq!(AX200_CSR_INT_ACK_RX & AX200_CSR_INT_BIT_RF_KILL, 0);
    assert_eq!(AX200_INT_COALESCING_64US, 2);

    // AX200 RX status attribution ignores unplugged/power-gated sentinels and non-RX error bits.
    assert!(ax200_status_has_rx_irq(AX200_CSR_INT_BIT_FH_RX, 0));
    assert!(ax200_status_has_rx_irq(AX200_CSR_INT_BIT_SW_RX, 0));
    assert!(ax200_status_has_rx_irq(0, 1 << 16));
    assert!(!ax200_status_has_rx_irq(0, 0));
    assert!(!ax200_status_has_rx_irq(AX200_CSR_INT_BIT_HW_ERR, 0));
    assert!(!ax200_status_has_rx_irq(AX200_CSR_INT_BIT_RF_KILL, 0));
    assert!(!ax200_status_has_rx_irq(u32::MAX, u32::MAX));
    assert!(!ax200_status_has_rx_irq(0xA5A5_A5A0, 0xA5A5_A5AF));
}

#[test]
fn napi_arm_race_window_double_check_and_burst_suppression_invariants() {
    let nic = MockNic::new();
    let mut state = NicIrqState::with_msi(sample_msi(0x43));

    assert!(state.is_msi_enabled());
    assert!(!state.is_armed());
    assert!(nic.masked.get());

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

    nic.rx_ready.set(true);
    nic.status_latched.set(true);
    assert!(state.disarm_on_wake(&nic, true));
    assert!(!state.is_armed());
    assert!(nic.masked.get());
    assert!(!nic.status_latched.get());
    assert_eq!(nic.take_log(), vec![OpEvent::Mask, OpEvent::ClearStatus]);

    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::RxAlreadyPending);
    assert!(!state.is_armed());
    assert!(nic.masked.get());
    assert_eq!(nic.take_log(), vec![OpEvent::CheckRx(true)]);

    nic.rx_ready.set(false);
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

    nic.rx_ready.set(false);
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
    assert!(!state.disarm_on_wake(&nic, false));
    assert!(nic.masked.get());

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

    let mut legacy = NicIrqState::disabled();
    assert!(!legacy.is_msi_enabled());
    assert_eq!(legacy.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert!(!legacy.disarm_on_wake(&nic, false));
    assert!(nic.take_log().is_empty());
    assert_eq!(legacy.stats().mode, IrqMode::None);
    assert_eq!(legacy.stats().vector, 0);

    let mut state = NicIrqState::with_msi(sample_msi(0x43));
    for cycle in 0..100u64 {
        assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
        assert!(!nic.masked.get());

        state.on_suspend(&nic);
        assert!(!state.is_armed());
        assert!(nic.masked.get());

        state.on_resume(Some(sample_msi(0x43)), &nic);
        assert!(state.is_msi_enabled());
        assert!(!state.is_armed());
        assert!(nic.masked.get());

        assert_eq!(state.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
        assert!(state.disarm_on_wake(&nic, true));
        assert_eq!(state.stats().wakes, cycle + 1);
    }

    state.on_resume(None, &nic);
    assert!(!state.is_msi_enabled());
    assert_eq!(state.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert_eq!(state.stats().mode, IrqMode::None);
}

#[test]
fn ax200_lifecycle_gating_race_double_check_rfkill_reset_and_s3_recovery() {
    let nic = MockNic::new();
    let mut gate = Ax200IrqGate::new();

    // 1. Uninitialized and FirmwareLoading states MUST NEVER unmask CSR_INT_MASK!
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Uninitialized);
    assert!(!gate.is_ready_for_msi());
    assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert!(nic.take_log().is_empty());

    gate.begin_firmware_load(&nic);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::FirmwareLoading);
    assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert_eq!(gate.stats().mode, IrqMode::None);

    // 2. Ready after MVM init + PCI MSI programmed: stays masked until idle arm.
    gate.on_firmware_ready(Some(sample_msi(0x43)), &nic);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Ready);
    assert!(gate.is_ready_for_msi());
    assert!(!gate.is_armed());
    assert!(nic.masked.get());
    let _ = nic.take_log();

    // 3. Clean idle arm + post-unmask race catch + normal MSI wake.
    nic.inject_packet_during_unmask.set(true);
    assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::RxAlreadyPending);
    assert!(nic.masked.get());
    assert!(!gate.is_armed());
    assert_eq!(gate.stats().races_caught, 1);

    nic.rx_ready.set(false);
    assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
    assert!(!nic.masked.get());
    assert!(gate.disarm_on_wake(&nic, true));
    assert!(nic.masked.get());
    assert_eq!(gate.stats().wakes, 1);

    // 4. High-rate burst simulation: while draining 1,000 packets with rx_ready == true,
    // `arm_for_idle` never unmasks CSR_INT_MASK (zero interrupt storms under 120 Hz Wi-Fi VR!).
    nic.rx_ready.set(true);
    let _ = nic.take_log();
    for _ in 0..1_000 {
        assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::RxAlreadyPending);
        assert!(nic.masked.get());
    }
    assert!(
        !nic.take_log()
            .iter()
            .any(|ev| *ev == OpEvent::UnmaskAndFlush),
        "active burst must never unmask AX200 CSR_INT_MASK"
    );
    nic.rx_ready.set(false);

    // 5. RF-kill switch engaged mid-armed immediately masks and refuses further arms until cleared.
    assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
    gate.on_rfkill_changed(true, &nic);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::RfKillBlocked);
    assert!(nic.masked.get());
    assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::NotCapable);
    assert_eq!(gate.stats().mode, IrqMode::None);

    gate.on_rfkill_changed(false, &nic);
    assert_eq!(gate.lifecycle(), Ax200Lifecycle::Ready);
    assert!(gate.is_ready_for_msi());

    // 6. 100 cycles of suspend -> reset -> firmware reload -> ready -> arm/wake.
    for _ in 0..100 {
        assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
        gate.on_suspend(&nic);
        assert_eq!(gate.lifecycle(), Ax200Lifecycle::Suspended);
        assert!(nic.masked.get());
        assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::NotCapable);

        gate.on_reset(&nic);
        assert_eq!(gate.lifecycle(), Ax200Lifecycle::Uninitialized);
        gate.begin_firmware_load(&nic);
        assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::NotCapable);

        gate.on_firmware_ready(Some(sample_msi(0x43)), &nic);
        assert_eq!(gate.arm_for_idle(&nic), ArmOutcome::ArmedForIdle);
        assert!(gate.disarm_on_wake(&nic, true));
    }
    assert_eq!(gate.stats().wakes, 101);
    assert_eq!(gate.stats().mode, IrqMode::Msi);
    assert_eq!(gate.stats().vector, 0x43);
}

#[test]
fn zero_allocation_hot_path_over_10000_wired_and_ax200_irq_cycles() {
    let nic = SilentNic {
        masked: Cell::new(true),
        rx_ready: Cell::new(false),
    };
    let mut wired = NicIrqState::with_msi(sample_msi(0x43));
    let mut wifi = Ax200IrqGate::new();
    wifi.on_firmware_ready(Some(sample_msi(0x43)), &nic);

    let (wakes, allocs) = measure_allocs(|| {
        let mut total_wakes = 0usize;
        for i in 0..5_000usize {
            nic.rx_ready.set(false);
            if wired.arm_for_idle(&nic) == ArmOutcome::ArmedForIdle
                && wired.disarm_on_wake(&nic, i & 1 == 0)
            {
                total_wakes += 1;
            }
            if wifi.arm_for_idle(&nic) == ArmOutcome::ArmedForIdle
                && wifi.disarm_on_wake(&nic, i & 1 == 1)
            {
                total_wakes += 1;
            }
        }
        total_wakes
    });

    assert_eq!(wakes, 5_000);
    assert_eq!(
        allocs, 0,
        "expected strictly 0 heap allocations over 10,000 wired+AX200 IRQ cycles, observed {allocs}"
    );
}
