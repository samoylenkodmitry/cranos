use super::*;

#[test]
fn ioapic_routes_edge_and_level_irqs_and_handles_eoi_retrigger() {
    let mut ioapic = VirtualIoapic::new(1);
    assert_eq!(ioapic.read_reg(REG_IOAPICVER), (23 << 16) | 0x20);

    // Masked pin drops pulses.
    assert_eq!(ioapic.pulse_irq(2), None);

    // Program GSI 2 -> vector 0x32, fixed, physical dest APIC 3, edge-triggered, unmasked.
    ioapic.write32(0x00, REG_REDTBL_BASE + 4);
    ioapic.write32(0x10, 0x32);
    ioapic.write32(0x00, REG_REDTBL_BASE + 5);
    ioapic.write32(0x10, 3 << 24);
    let d = ioapic.pulse_irq(2).unwrap();
    assert_eq!(
        d,
        IoapicDelivery {
            vector: 0x32,
            delivery_mode: 0,
            dest_logical: false,
            dest_id: 3,
            level_triggered: false,
        }
    );
    assert!(!ioapic.needs_eoi(0x32));

    // Program GSI 16 -> vector 0x40, level-triggered, unmasked.
    ioapic.write32(0x00, REG_REDTBL_BASE + 32);
    ioapic.write32(0x10, 0x40 | (1 << 15));
    ioapic.write32(0x00, REG_REDTBL_BASE + 33);
    ioapic.write32(0x10, 0);
    let d1 = ioapic.set_irq(16, true).unwrap();
    assert_eq!(d1.vector, 0x40);
    assert!(ioapic.needs_eoi(0x40));
    assert!(!ioapic.needs_eoi(0x41));
    // Remote-IRR suppresses duplicate delivery until EOI.
    assert_eq!(ioapic.set_irq(16, true), None);
    // EOI while line still asserted re-triggers once.
    let d2 = ioapic.eoi(0x40).unwrap();
    assert_eq!(d2.vector, 0x40);
    assert!(ioapic.needs_eoi(0x40));
    // De-assert then EOI clears cleanly without re-trigger.
    ioapic.set_irq(16, false);
    assert_eq!(ioapic.eoi(0x40), None);
    assert!(!ioapic.needs_eoi(0x40));
}
