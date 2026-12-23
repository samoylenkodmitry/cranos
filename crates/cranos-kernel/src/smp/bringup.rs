//! Secondary processors share a reset delay and use one startup mailbox.
use core::sync::atomic::{AtomicU32, Ordering};

/// Architectural AP reset interval between the last `INIT` IPI and the first `SIPI`.
pub const INIT_RESET_DELAY_US: u64 = 10_000;
/// Minimum LAPIC timer calibration window in microseconds against the calibrated TSC.
pub const LAPIC_MIN_CAL_US: u64 = 2_000;

/// Remaining microseconds to busy-wait so at least `min_wait_us` microseconds have
/// elapsed since `started_ns`, rounding any partial microsecond up so hardware
/// minimum reset/calibration intervals are never cut short.
pub fn remaining_wait_us(started_ns: u64, now_ns: u64, min_wait_us: u64) -> u64 {
    let min_wait_ns = min_wait_us.saturating_mul(1_000);
    let elapsed_ns = now_ns.saturating_sub(started_ns);
    if elapsed_ns < min_wait_ns {
        (min_wait_ns - elapsed_ns).div_ceil(1_000)
    } else {
        0
    }
}

/// Outcome of converting an overlapped or synchronous LAPIC div-16 countdown window
/// (started from `u32::MAX`) into ticks per second.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LapicCalibration {
    Hz(u64),
    Underflowed,
    TooFewTicks,
}

/// Computes LAPIC div-16 `ticks_per_sec` from remaining counter `cur` and elapsed
/// nanoseconds `elapsed_ns`, rounding to the nearest Hz.
pub fn lapic_ticks_per_sec_from_window(cur: u32, elapsed_ns: u64) -> LapicCalibration {
    if cur == 0 {
        return LapicCalibration::Underflowed;
    }
    if elapsed_ns == 0 {
        return LapicCalibration::TooFewTicks;
    }
    let elapsed_ticks = u32::MAX.saturating_sub(cur) as u128;
    if elapsed_ticks < 100 {
        return LapicCalibration::TooFewTicks;
    }
    let denom = elapsed_ns as u128;
    let hz = (elapsed_ticks * 1_000_000_000u128 + denom / 2) / denom;
    match u64::try_from(hz) {
        Ok(v) if v > 0 => LapicCalibration::Hz(v),
        _ => LapicCalibration::TooFewTicks,
    }
}

/// Sends `INIT` to every target AP and returns the timestamp captured strictly after
/// the last `INIT` IPI so even the last AP gets the full [`INIT_RESET_DELAY_US`] interval.
pub fn send_init(
    apic_ids: &[u32],
    mut init: impl FnMut(u32),
    now_ns: impl FnOnce() -> u64,
) -> Option<u64> {
    if apic_ids.is_empty() {
        return None;
    }
    for &id in apic_ids {
        init(id);
    }
    // Even the last target gets the full interval before its first SIPI.
    Some(now_ns())
}

/// Waits only the remaining part of [`INIT_RESET_DELAY_US`] since `init_sent_ns`,
/// then wakes each target AP in order with its allocated stack top.
pub fn wake_after_init(
    targets: &[(u32, u64)],
    init_sent_ns: u64,
    now_ns: impl FnOnce() -> u64,
    wait_us: impl FnOnce(u64),
    mut wake: impl FnMut(u32, u64) -> bool,
) -> Option<u32> {
    if targets.is_empty() {
        return None;
    }
    let rem_us = remaining_wait_us(init_sent_ns, now_ns(), INIT_RESET_DELAY_US);
    if rem_us > 0 {
        wait_us(rem_us);
    }
    for &(id, stack_top) in targets {
        if !wake(id, stack_top) {
            // A late processor can still read the trampoline parameters.
            // Leave its stack and the shared mailbox intact.
            return Some(id);
        }
    }
    None
}

const WAITING: u32 = 0;
const PRIMARY: u32 = 1;
const SIBLING: u32 = 2;
const CLOSED: u32 = 3;

#[repr(transparent)]
pub struct Reply(AtomicU32);

impl Reply {
    pub fn new() -> Self {
        Self(AtomicU32::new(WAITING))
    }

    pub fn pending(&self) -> bool {
        self.0.load(Ordering::Acquire) == WAITING
    }

    /// This must be the secondary processor's final mailbox access.
    pub fn report(&self, primary: bool) -> bool {
        let role = if primary { PRIMARY } else { SIBLING };
        self.0
            .compare_exchange(WAITING, role, Ordering::Release, Ordering::Relaxed)
            .is_ok()
    }

    /// The bootstrap processor accepts a concurrent reply or cancels it.
    pub fn finish(&self) -> Option<bool> {
        match self.0.swap(CLOSED, Ordering::AcqRel) {
            PRIMARY => Some(true),
            SIBLING => Some(false),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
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
        assert_eq!(remaining_wait_us(100, 100 + 9_999_999, INIT_RESET_DELAY_US), 1);
        assert_eq!(remaining_wait_us(100, 100 + 10_000_000, INIT_RESET_DELAY_US), 0);
        assert_eq!(remaining_wait_us(100, 100 + 14_500_000, INIT_RESET_DELAY_US), 0);
        // Non-monotonic clock falls back to the full architectural reset delay.
        assert_eq!(remaining_wait_us(500, 400, INIT_RESET_DELAY_US), INIT_RESET_DELAY_US);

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
            send_init(&[], |_| called.set(true), || {
                called.set(true);
                0
            }),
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
}
