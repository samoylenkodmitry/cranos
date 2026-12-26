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
#[path = "tests/bringup_tests.rs"]
mod tests;
