use cranos_runtime::vlapic::{
    HaltPollState, IcrAction, IpiDest, PC_LAPIC_BUS_HZ, VLAPIC_BUS_HZ, VirtualLapic,
    cpuid_x2apic_topology_leaf, oneshot_host_lapic_ticks, pci_msi_ipi_dest,
};
use cranos_runtime::win_platform::{HV_X64_MSR_APIC_FREQUENCY, HyperVState};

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
fn a_pc_firmware_waits_as_long_as_it_asked_for() {
    let tsc_hz = 3_000_000_000u64;
    let mut lapic = VirtualLapic::for_pc_firmware(0, tsc_hz);
    lapic.write32(0x0F0, 0x01FF, 0);
    lapic.write32(0x3E0, 0xB, 0);
    lapic.write32(0x320, 0x20, 0);
    lapic.write32(0x380, 10_000_000, 0);
    assert_eq!(lapic.next_timer_deadline(), Some(tsc_hz / 100));

    let hyperv = HyperVState::new(0, tsc_hz);
    assert_eq!(
        hyperv.read_msr(HV_X64_MSR_APIC_FREQUENCY, 0, 0),
        Some(PC_LAPIC_BUS_HZ)
    );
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
    assert_eq!(
        oneshot_host_lapic_ticks(0, tsc_hz, host_ticks_per_ms, 16),
        Some(1)
    );
    assert_eq!(
        oneshot_host_lapic_ticks(1, tsc_hz, host_ticks_per_ms, 16),
        Some(1)
    );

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
    assert_eq!(
        oneshot_host_lapic_ticks(100, 0, host_ticks_per_ms, 16),
        None
    );
    assert_eq!(oneshot_host_lapic_ticks(100, tsc_hz, 0, 16), None);
    assert_eq!(
        oneshot_host_lapic_ticks(100, tsc_hz, host_ticks_per_ms, 0),
        None
    );
}

#[test]
fn x2apic_msr_interface_handles_id_ldr_eoi_icr_self_ipi_timer_and_topology() {
    let tsc_hz = 3_000_000_000u64;
    let mut lapic = VirtualLapic::new(3, tsc_hz);
    // Disabled before MSR_IA32_APIC_BASE.EXTD is set.
    assert!(!lapic.is_x2apic());
    assert_eq!(lapic.x2apic_read_msr(0x802, 0, &[0; 4]), None);
    assert_eq!(lapic.x2apic_write_msr(0x80B, 0, 0), None);

    lapic.set_x2apic(true);
    assert_eq!(lapic.x2apic_read_msr(0x802, 0, &[0; 4]), Some(3));
    assert_eq!(lapic.x2apic_read_msr(0x803, 0, &[0; 4]), Some(0x0005_0014));
    assert_eq!(lapic.x2apic_read_msr(0x80D, 0, &[0; 4]), Some(1 << 3));
    assert!(lapic.matches_dest(IpiDest::LogicalX2(1 << 3), 0));
    assert!(!lapic.matches_dest(IpiDest::LogicalX2(1 << 2), 0));
    assert!(!lapic.matches_dest(IpiDest::LogicalX2((1 << 16) | (1 << 3)), 0));

    // Enable SVR + arm one-shot timer via x2APIC MSRs (0x80F, 0x83E, 0x832, 0x838).
    assert_eq!(
        lapic.x2apic_write_msr(0x80F, 0x01FF, 0),
        Some(IcrAction::None)
    );
    assert_eq!(lapic.x2apic_write_msr(0x83E, 0xB, 0), Some(IcrAction::None));
    assert_eq!(
        lapic.x2apic_write_msr(0x832, 0xEC, 0),
        Some(IcrAction::None)
    );
    let ticks_1ms = VLAPIC_BUS_HZ / 1000;
    assert_eq!(
        lapic.x2apic_write_msr(0x838, ticks_1ms, 1_000),
        Some(IcrAction::None)
    );
    assert_eq!(lapic.next_timer_deadline(), Some(1_000 + 3_000_000));
    assert_eq!(lapic.poll_timer(1_000 + 3_000_000), Some(0xEC));

    // Single 64-bit ICR write: physical target 5, vector 0xFD.
    let icr_phys = (5u64 << 32) | 0x0000_40FD;
    assert_eq!(
        lapic.x2apic_write_msr(0x830, icr_phys, 0),
        Some(IcrAction::Fixed {
            dest: IpiDest::Physical(5),
            vector: 0xFD,
        })
    );
    // Physical broadcast (0xFFFF_FFFF) and cluster logical destination.
    let icr_bcast = (0xFFFF_FFFFu64 << 32) | 0x0000_40FC;
    assert_eq!(
        lapic.x2apic_write_msr(0x830, icr_bcast, 0),
        Some(IcrAction::Fixed {
            dest: IpiDest::Physical(0xFF),
            vector: 0xFC,
        })
    );
    let icr_logical = (((1u64 << 1) | (1u64 << 3)) << 32) | (1 << 11) | 0x0000_40FB;
    assert_eq!(
        lapic.x2apic_write_msr(0x830, icr_logical, 0),
        Some(IcrAction::Fixed {
            dest: IpiDest::LogicalX2((1 << 1) | (1 << 3)),
            vector: 0xFB,
        })
    );
    // SELF_IPI MSR (0x83F) and EOI MSR (0x80B).
    assert_eq!(
        lapic.x2apic_write_msr(0x83F, 0xF6, 0),
        Some(IcrAction::Fixed {
            dest: IpiDest::SelfOnly,
            vector: 0xF6,
        })
    );
    assert_eq!(lapic.isr_count(), 0);
    lapic.mark_in_service(0xFD);
    assert_eq!(lapic.isr_count(), 1);
    assert_eq!(lapic.highest_isr(), Some(0xFD));
    lapic.mark_in_service(0x80);
    assert_eq!(lapic.isr_count(), 2);
    assert_eq!(lapic.x2apic_write_msr(0x80B, 0, 0), Some(IcrAction::None));
    assert_eq!(lapic.isr_count(), 1);
    assert_eq!(lapic.highest_isr(), Some(0x80));
    assert_eq!(lapic.x2apic_write_msr(0x80B, 0, 0), Some(IcrAction::None));
    assert_eq!(lapic.isr_count(), 0);
    assert_eq!(lapic.highest_isr(), None);

    // CPUID(0xB) Extended Topology reports exact x2APIC ID and core count.
    assert_eq!(cpuid_x2apic_topology_leaf(0, 3, 6), (0, 1, 1 << 8, 3));
    assert_eq!(cpuid_x2apic_topology_leaf(1, 3, 6), (3, 6, (2 << 8) | 1, 3));
    assert_eq!(cpuid_x2apic_topology_leaf(2, 3, 6), (0, 0, 2, 3));
}

#[test]
fn pci_msi_routing_matches_both_xapic_and_x2apic_physical_and_logical_modes() {
    assert_eq!(pci_msi_ipi_dest(3, false, false), IpiDest::Physical(3));
    assert_eq!(pci_msi_ipi_dest(3, false, true), IpiDest::Physical(3));
    assert_eq!(pci_msi_ipi_dest(0x08, true, false), IpiDest::Logical(0x08));
    assert_eq!(pci_msi_ipi_dest(0x08, true, true), IpiDest::LogicalX2(0x08));

    // In x2APIC cluster mode, Linux programs DM=1 with dest_id = (1 << cpu) without writing
    // legacy xAPIC LDR; pci_msi_ipi_dest(..., true, true) must match the target vCPU's x2APIC ID.
    let mut lapic = VirtualLapic::new(3, 3_000_000_000);
    lapic.set_x2apic(true);
    assert_eq!(lapic.ldr(), 0);
    assert!(lapic.matches_dest(pci_msi_ipi_dest(1 << 3, true, true), 0));
    assert!(!lapic.matches_dest(pci_msi_ipi_dest(1 << 2, true, true), 0));
    assert!(lapic.matches_dest(pci_msi_ipi_dest(3, false, true), 0));
}

#[test]
fn adaptive_halt_poll_grows_on_busy_wakeups_and_decays_to_zero_when_idle() {
    let mut poll = HaltPollState::new(3_000_000_000, 4, 30);
    assert_eq!(poll.poll_cycles(), 0);
    assert_eq!(poll.max_cycles(), 90_000);

    // Long idle C1 sleep keeps polling disabled (0 cycles).
    poll.record_block(1_000_000);
    assert_eq!(poll.poll_cycles(), 0);

    // Quick wakeup (< 30 us) seeds polling at least start_us (4 us = 12,000 cycles).
    poll.record_block(18_000);
    assert_eq!(poll.poll_cycles(), 18_000);

    // Consecutive spin hits double the window up to max_us (30 us = 90,000 cycles).
    poll.record_hit();
    assert_eq!(poll.poll_cycles(), 36_000);
    poll.record_hit();
    assert_eq!(poll.poll_cycles(), 72_000);
    poll.record_hit();
    assert_eq!(poll.poll_cycles(), 90_000);

    // Consecutive misses decay cleanly back to 0 so idle vCPUs return to hardware C1.
    poll.record_miss();
    assert_eq!(poll.poll_cycles(), 45_000);
    poll.record_miss();
    assert_eq!(poll.poll_cycles(), 22_500);
    poll.record_miss();
    assert_eq!(poll.poll_cycles(), 0);
}

#[test]
fn tpr_drop_unmask_prio_matches_select_deliverable_across_all_tpr_levels() {
    let mut lapic = VirtualLapic::new(0, 3_000_000_000);
    // Empty IRR -> 0.
    assert_eq!(lapic.tpr_drop_unmask_prio(&[0; 4]), 0);

    // Software-disabled LAPIC -> 0 even with pending vector 0x62.
    let mut irr = [0u64; 4];
    irr[1] = 1u64 << (0x62 - 64);
    assert_eq!(lapic.tpr_drop_unmask_prio(&irr), 0);

    // Software-enabled LAPIC with vector 0x62 (priority 6).
    lapic.write32(0x0F0, 0x1FF, 0);
    assert_eq!(lapic.tpr_drop_unmask_prio(&irr), 6);
    for tpr_prio in 0..=15u32 {
        lapic.write32(0x080, tpr_prio << 4, 0);
        let deliverable = lapic.select_deliverable(&irr).is_some();
        assert_eq!(
            deliverable,
            (tpr_prio as u8) < lapic.tpr_drop_unmask_prio(&irr),
            "mismatch at tpr_prio={tpr_prio}"
        );
    }

    // Higher ISR (0x81, priority 8) masks vector 0x62 regardless of TPR -> 0.
    lapic.mark_in_service(0x81);
    assert_eq!(lapic.tpr_drop_unmask_prio(&irr), 0);
    for tpr_prio in 0..=15u32 {
        lapic.write32(0x080, tpr_prio << 4, 0);
        assert_eq!(lapic.select_deliverable(&irr), None);
    }

    // Pending vector 0xB3 (priority 11 > ISR 8) -> unmask prio 11.
    irr[2] = 1u64 << (0xB3 - 128);
    assert_eq!(lapic.tpr_drop_unmask_prio(&irr), 11);
    for tpr_prio in 0..=15u32 {
        lapic.write32(0x080, tpr_prio << 4, 0);
        let deliverable = lapic.select_deliverable(&irr).is_some();
        assert_eq!(
            deliverable,
            (tpr_prio as u8) < lapic.tpr_drop_unmask_prio(&irr),
            "mismatch with ISR at tpr_prio={tpr_prio}"
        );
    }

    // Sub-0x10 vectors are never deliverable -> 0.
    lapic.eoi();
    assert_eq!(lapic.tpr_drop_unmask_prio(&[1u64 << 0x0F, 0, 0, 0]), 0);
}
