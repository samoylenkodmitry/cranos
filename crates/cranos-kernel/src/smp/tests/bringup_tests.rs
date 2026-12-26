use super::*;
use core::cell::RefCell;

#[test]
fn send_init_stamps_after_last_ap_and_partial_overlap_waits_exact_remainder() {
    let calls = RefCell::new(Vec::new());
    let clock = RefCell::new(1_000_000u64);
    let init_sent = send_init(
        &[9, 2, 7],
        |id| {
            *clock.borrow_mut() += 50_000;
            calls.borrow_mut().push((id, 0));
        },
        || {
            let ts = *clock.borrow();
            calls.borrow_mut().push((0xFF, ts));
            ts
        },
    )
    .expect("non-empty targets return init_sent_ns");
    // Timestamp must be taken strictly after all 3 INITs (1_000_000 + 3 * 50_000).
    assert_eq!(init_sent, 1_150_000);

    // Simulate 4_000_001 ns of overlapped BSP work -> 5_999_999 ns left -> ceil = 6_000 us.
    let failed = wake_after_init(
        &[(9, 100), (2, 200), (7, 300)],
        init_sent,
        || init_sent + 4_000_001,
        |us| calls.borrow_mut().push((0, us)),
        |id, stack| {
            calls.borrow_mut().push((id, stack));
            true
        },
    );
    assert_eq!(failed, None);
    assert_eq!(
        calls.into_inner(),
        [
            (9, 0),
            (2, 0),
            (7, 0),
            (0xFF, 1_150_000),
            (0, 6_000),
            (9, 100),
            (2, 200),
            (7, 300),
        ]
    );
}

#[test]
fn full_overlap_skips_wait_and_sub_microsecond_shortfall_waits_one_microsecond() {
    assert_eq!(
        remaining_wait_us(100, 100 + 9_999_999, INIT_RESET_DELAY_US),
        1
    );
    assert_eq!(
        remaining_wait_us(100, 100 + 10_000_000, INIT_RESET_DELAY_US),
        0
    );
    assert_eq!(
        remaining_wait_us(100, 100 + 14_500_000, INIT_RESET_DELAY_US),
        0
    );
    // Non-monotonic clock falls back to the full architectural reset delay.
    assert_eq!(
        remaining_wait_us(500, 400, INIT_RESET_DELAY_US),
        INIT_RESET_DELAY_US
    );

    let waited = RefCell::new(Vec::new());
    let failed = wake_after_init(
        &[(1, 100)],
        5_000_000,
        || 14_999_999,
        |us| waited.borrow_mut().push(us),
        |_, _| true,
    );
    assert_eq!(failed, None);
    assert_eq!(waited.into_inner(), [1]);

    let waited_full = RefCell::new(Vec::new());
    let failed_full = wake_after_init(
        &[(1, 100)],
        5_000_000,
        || 15_000_000,
        |us| waited_full.borrow_mut().push(us),
        |_, _| true,
    );
    assert_eq!(failed_full, None);
    assert!(waited_full.into_inner().is_empty());
}

#[test]
fn empty_targets_do_not_send_init_or_wait() {
    let called = core::cell::Cell::new(false);
    assert_eq!(
        send_init(
            &[],
            |_| called.set(true),
            || {
                called.set(true);
                0
            }
        ),
        None
    );
    assert_eq!(
        wake_after_init(
            &[],
            0,
            || {
                called.set(true);
                0
            },
            |_| called.set(true),
            |_, _| {
                called.set(true);
                true
            }
        ),
        None
    );
    assert!(!called.get());
}

#[test]
fn lapic_calibration_handles_overlapped_window_underflow_and_stuck_counter() {
    // 100 MHz bus / 16 = 6_250_000 Hz over a 14.4 ms overlapped window = 90_000 ticks.
    let cur = u32::MAX - 90_000;
    assert_eq!(
        lapic_ticks_per_sec_from_window(cur, 14_400_000),
        LapicCalibration::Hz(6_250_000)
    );
    // 1 GHz emulated / 16 = 62_500_000 Hz over 2 ms = 125_000 ticks.
    assert_eq!(
        lapic_ticks_per_sec_from_window(u32::MAX - 125_000, 2_000_000),
        LapicCalibration::Hz(62_500_000)
    );
    // Counter hit zero -> Underflowed so caller retries synchronous 2 ms window.
    assert_eq!(
        lapic_ticks_per_sec_from_window(0, 14_400_000),
        LapicCalibration::Underflowed
    );
    // Stuck counter (< 100 ticks) or zero elapsed time -> TooFewTicks (no retry waste).
    assert_eq!(
        lapic_ticks_per_sec_from_window(u32::MAX - 99, 14_400_000),
        LapicCalibration::TooFewTicks
    );
    assert_eq!(
        lapic_ticks_per_sec_from_window(u32::MAX - 10_000, 0),
        LapicCalibration::TooFewTicks
    );
}

#[test]
fn timeout_keeps_the_mailbox_and_rejects_a_late_processor() {
    let reply = Reply::new();
    let failed = wake_after_init(
        &[(1, 100), (2, 200)],
        0,
        || 10_000_000,
        |_| panic!("should not wait after full overlap"),
        |id, _| {
            assert_eq!(id, 1);
            assert!(reply.pending());
            reply.finish().is_some()
        },
    );
    assert_eq!(failed, Some(1));
    assert!(!reply.report(true));
}

#[test]
fn deadline_accepts_a_reply_exactly_once_for_either_role() {
    for primary in [false, true] {
        let reply = Reply::new();
        assert!(reply.report(primary));
        assert!(!reply.pending());
        assert_eq!(reply.finish(), Some(primary));
        assert_eq!(reply.finish(), None);
    }
}
