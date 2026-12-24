use cranos_runtime::pit::Timer;

const HZ: u64 = 1_193_182;

fn program(t: &mut Timer, mode: u8, count: u16, now: u64) {
    t.control(mode, now);
    for b in count.to_le_bytes() {
        t.write(b, now);
    }
}

#[test]
fn idle_exits_and_device_interrupts_cannot_advance_the_timer() {
    let mut t = Timer::new(3_600_000_000);
    assert!(!t.configured());
    program(&mut t, 0x34, 3977, 0);
    for cycle in 0..10_000 {
        assert!(!t.due(cycle));
    }
    let deadline = (3977 * 3_600_000_000_u64).div_ceil(HZ);
    assert!(!t.due(deadline - 1));
    assert!(t.due(deadline));
    assert!(t.due(5 * deadline + 9));
    t.delivered(5 * deadline + 9);
    assert!(!t.due(6 * deadline - 1));
    assert!(t.due(6 * deadline));
}

#[test]
fn cancelled_and_reprogrammed_oneshots_do_not_leak_interrupts() {
    let mut t = Timer::new(HZ);
    program(&mut t, 0x38, 10, 0);
    t.control(0x30, 2);
    assert!(!t.due(10));
    t.write(0, 11);
    assert!(!t.due(22));
    t.write(0, 25);
    assert!(!t.due(25 + 65_535));
    assert!(t.due(25 + 65_536));
    t.delivered(25 + 65_536);
    assert!(!t.due(500_000));
    program(&mut t, 0x38, 45, 500_001);
    assert!(t.due(500_046));
    t.delivered(500_046);
    assert!(!t.due(500_048));
}

#[test]
fn latch_and_channel_two_do_not_disturb_irq_zero() {
    let mut t = Timer::new(HZ);
    program(&mut t, 0x34, 1017, u64::MAX - 9);
    t.control(0xb0, 0);
    t.control(0, 7);
    let lo = t.read(8);
    let hi = t.read(1000);
    assert_eq!(u16::from_le_bytes([lo, hi]), 1000);
    assert!(!t.due(1006));
    assert!(t.due(1007));
}

#[test]
fn deliver_if_due_preserves_deadline_when_rejected_and_advances_once_accepted() {
    let mut t = Timer::new(HZ);
    assert!(!t.deliver_if_due(100, || true));

    // Oneshot: rejected delivery keeps IRQ 0 due; accepted delivery clears it.
    program(&mut t, 0x38, 25, 100);
    assert!(!t.deliver_if_due(124, || true));
    assert!(!t.deliver_if_due(125, || false));
    assert!(t.due(125));
    assert!(t.deliver_if_due(130, || true));
    assert!(!t.due(130));
    assert!(!t.deliver_if_due(500, || true));

    // Periodic: accepted delivery advances to the next period so device IRQs run next.
    program(&mut t, 0x34, 10, 1000);
    assert!(t.deliver_if_due(1010, || true));
    assert!(!t.deliver_if_due(1019, || true));
    assert!(t.deliver_if_due(1020, || true));
}

#[test]
fn linux_stops_the_timer_and_the_guest_can_sleep() {
    let mut t = Timer::new(1_193_182);
    assert!(!t.runs());
    program(&mut t, 0x34, 4_773, 0);
    assert!(t.runs());
    assert!(t.deliver_if_due(4_773, || true));
    assert!(t.runs(), "a clock with a period goes on");
    // Linux takes the timer of the CPU and stops this one. A last interrupt follows.
    program(&mut t, 0x30, 0, 5_000);
    assert!(t.runs());
    assert!(!t.deliver_if_due(5_000 + 65_536, || false));
    assert!(t.runs(), "the interrupt still waits");
    assert!(t.deliver_if_due(5_000 + 65_536, || true));
    assert!(!t.runs());
}
