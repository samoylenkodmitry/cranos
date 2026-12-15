use cranos_runtime::vlapic::{
    IcrAction, IpiDest, VLAPIC_BUS_HZ, VirtualLapic, oneshot_host_lapic_ticks,
};

#[test]
fn icr_decodes_init_sipi_fixed_and_ignores_init_deassert() {
    let mut lapic = VirtualLapic::new(0, 3_500_000_000);

    // Physical INIT assert to APIC ID 2.
    lapic.write32(0x310, 2 << 24, 0);
    assert_eq!(
        lapic.write32(0x300, 0x0000_4500, 0),
        IcrAction::Init {
            dest: IpiDest::Physical(2)
        }
    );

    // INIT level de-assert must produce no reset action.
    assert_eq!(lapic.write32(0x300, 0x0000_8500, 0), IcrAction::None);

    // SIPI vector 0x08 to APIC ID 2 -> startup at 0x8000.
    assert_eq!(
        lapic.write32(0x300, 0x0000_4608, 0),
        IcrAction::Sipi {
            dest: IpiDest::Physical(2),
            vector: 0x08
        }
    );

    // Fixed IPI vector 0xFD (Linux reschedule) to all-excluding-self.
    assert_eq!(
        lapic.write32(0x300, (3 << 18) | 0x0000_40FD, 0),
        IcrAction::Fixed {
            dest: IpiDest::AllExcludingSelf,
            vector: 0xFD
        }
    );
}

#[test]
fn irr_priority_tpr_isr_and_eoi_order_follow_xapic_spec() {
    let mut lapic = VirtualLapic::new(1, 3_500_000_000);
    // Enable APIC in SVR.
    lapic.write32(0x0F0, 0x01FF, 0);

    let mut irr = [0u64; 4];
    // Latch vector 0x41 (prio 4) and vector 0xFD (prio 15).
    irr[0x41 >> 6] |= 1u64 << (0x41 & 63);
    irr[0xFD >> 6] |= 1u64 << (0xFD & 63);

    // Highest vector 0xFD wins first.
    assert_eq!(lapic.select_deliverable(&irr), Some(0xFD));
    irr[0xFD >> 6] &= !(1u64 << (0xFD & 63));
    lapic.mark_in_service(0xFD);

    // While 0xFD is in ISR, lower-priority 0x41 must wait.
    assert_eq!(lapic.select_deliverable(&irr), None);

    // EOI retires 0xFD, unblocking 0x41.
    lapic.write32(0x0B0, 0, 0);
    assert_eq!(lapic.select_deliverable(&irr), Some(0x41));

    // Raising TPR to 0x40 masks priority 4 (0x41).
    lapic.write32(0x080, 0x40, 0);
    assert_eq!(lapic.select_deliverable(&irr), None);
    lapic.write32(0x080, 0x00, 0);
    assert_eq!(lapic.select_deliverable(&irr), Some(0x41));
}

#[test]
fn periodic_and_oneshot_lapic_timer_advance_cleanly_on_tsc() {
    let tsc_hz = 3_000_000_000u64; // 3 GHz
    let mut lapic = VirtualLapic::new(0, tsc_hz);
    lapic.write32(0x0F0, 0x01FF, 0);
    // DCR = 0b1011 => divide by 1; 1 ms = VLAPIC_BUS_HZ / 1000 ticks.
    lapic.write32(0x3E0, 0xB, 0);
    // Periodic mode (bit 17 = 1), unmasked, vector 0xEC.
    lapic.write32(0x320, (1 << 17) | 0xEC, 0);
    let ticks_1ms = (VLAPIC_BUS_HZ / 1000) as u32;
    lapic.write32(0x380, ticks_1ms, 10_000);

    // Halfway through 1 ms (1.5M cycles at 3 GHz): not due, CUR_COUNT ~ half.
    assert_eq!(lapic.poll_timer(10_000 + 1_500_000), None);
    let mid = lapic.read32(0x390, 10_000 + 1_500_000, &[0; 4]);
    assert!(mid > ticks_1ms / 3 && mid < (ticks_1ms * 2) / 3);

    // At 1.0 ms (3.0M cycles): fires vector 0xEC and arms next period.
    assert_eq!(lapic.poll_timer(10_000 + 3_000_000), Some(0xEC));
    assert_eq!(lapic.poll_timer(10_000 + 4_000_000), None);
    assert_eq!(lapic.poll_timer(10_000 + 6_000_000), Some(0xEC));
}

#[test]
fn sub_millisecond_timer_deadline_and_host_oneshot_ticks() {
    let tsc_hz = 3_500_000_000u64; // 3.5 GHz => 3,500,000 cycles/ms
    let host_ticks_per_ms = 6_250u32; // 100 MHz / 16 / 1000
    let mut lapic = VirtualLapic::new(0, tsc_hz);
    // Disabled SVR -> no deadline exposed.
    lapic.write32(0x3E0, 0xB, 0);
    lapic.write32(0x320, 0xEC, 0); // one-shot, unmasked
    lapic.write32(0x380, (VLAPIC_BUS_HZ / 2000) as u32, 1_000); // 0.5 ms
    assert_eq!(lapic.next_timer_deadline(), None);
    assert_eq!(lapic.remaining_timer_cycles(1_000), None);

    // Enable SVR -> 0.5 ms remaining => half of host_ticks_per_ms.
    lapic.write32(0x0F0, 0x01FF, 1_000);
    assert_eq!(lapic.next_timer_deadline(), Some(1_000 + 1_750_000));
    assert_eq!(lapic.remaining_timer_cycles(1_000), Some(1_750_000));
    assert_eq!(
        oneshot_host_lapic_ticks(1_750_000, tsc_hz, host_ticks_per_ms, 16),
        Some(3_125)
    );

    // Mask LVT timer -> no sub-ms host wake requested.
    lapic.write32(0x320, (1 << 16) | 0xEC, 1_000);
    assert_eq!(lapic.next_timer_deadline(), None);
    lapic.write32(0x320, 0xEC, 1_000);

    // Overdue deadline returns Some(0) cycles and clamps to 1 host tick (never 0).
    assert_eq!(lapic.remaining_timer_cycles(2_000_000), Some(0));
    assert_eq!(oneshot_host_lapic_ticks(0, tsc_hz, host_ticks_per_ms, 16), Some(1));
    assert_eq!(oneshot_host_lapic_ticks(1, tsc_hz, host_ticks_per_ms, 16), Some(1));

    // 8.33 ms (120 Hz frame) fits cleanly inside a 16 ms one-shot without 1 kHz interruptions.
    assert_eq!(
        oneshot_host_lapic_ticks(29_155_000, tsc_hz, host_ticks_per_ms, 16),
        Some(52_063)
    );
    // Deadlines beyond max_horizon_ms cap cleanly at max_horizon_ms * host_ticks_per_ms.
    assert_eq!(
        oneshot_host_lapic_ticks(100_000_000, tsc_hz, host_ticks_per_ms, 16),
        Some(16 * host_ticks_per_ms)
    );
    assert_eq!(
        oneshot_host_lapic_ticks(3_500_000, tsc_hz, host_ticks_per_ms, 1),
        Some(host_ticks_per_ms)
    );
    assert_eq!(oneshot_host_lapic_ticks(100, 0, host_ticks_per_ms, 16), None);
    assert_eq!(oneshot_host_lapic_ticks(100, tsc_hz, 0, 16), None);
    assert_eq!(oneshot_host_lapic_ticks(100, tsc_hz, host_ticks_per_ms, 0), None);
}
