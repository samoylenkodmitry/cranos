//! The Unix time of the whole computer. The desktop, the guests, the dates of files and the check of
//! certificates read this one clock.
//!
//! The clock is the difference between the Unix time and the time since the boot. Every core reads it
//! without a lock. It starts with the hardware clock. A good answer of a time server replaces it.

use core::sync::atomic::{AtomicI64, Ordering};

use crate::time_zone::{DateTime, days_in_month};

const SECOND: i64 = 1_000_000_000;
const UNKNOWN: i64 = i64::MIN;
const STEP: i64 = 2 * SECOND;

pub struct UnixClock(AtomicI64);

impl UnixClock {
    pub const fn new() -> Self {
        Self(AtomicI64::new(UNKNOWN))
    }

    /// `boot_ns` is the time since the boot at which the Unix time was `unix_ns`.
    pub fn set(&self, unix_ns: i64, boot_ns: u64) {
        self.0
            .store(unix_ns.saturating_sub_unsigned(boot_ns), Ordering::Release);
    }

    /// Takes the hardware clock. Returns `false` when the time of this clock is good enough.
    pub fn follow(&self, hardware: i64, boot_ns: u64) -> bool {
        let unix_ns = hardware.saturating_mul(SECOND);
        if self
            .now_ns(boot_ns)
            .is_some_and(|now| now.abs_diff(unix_ns) < STEP as u64)
        {
            return false;
        }
        self.set(unix_ns, boot_ns);
        true
    }

    /// The Unix time at the boot, in nanoseconds.
    pub fn at_boot(&self) -> Option<i64> {
        Some(self.0.load(Ordering::Acquire)).filter(|ns| *ns != UNKNOWN)
    }

    pub fn now_ns(&self, boot_ns: u64) -> Option<i64> {
        self.at_boot().map(|ns| ns.saturating_add_unsigned(boot_ns))
    }

    /// The Unix time in seconds.
    pub fn now(&self, boot_ns: u64) -> Option<i64> {
        self.now_ns(boot_ns).map(|ns| ns.div_euclid(SECOND))
    }
}

impl Default for UnixClock {
    fn default() -> Self {
        Self::new()
    }
}

/// The registers of the hardware clock as they are: second, minute, hour, day, month, year and mode.
pub type Registers = [u8; 7];

/// Unix time of the hardware clock, which has the UTC time. A clock without power gives dates that do
/// not exist.
pub fn hardware_time(registers: Registers) -> Option<i64> {
    let [second, minute, hour, day, month, year, mode] = registers;
    let number = |v: u8| {
        if mode & 0x04 != 0 {
            Some(v)
        } else {
            (v & 0x0F < 10).then_some((v >> 4) * 10 + (v & 0x0F))
        }
    };
    let (afternoon, hour) = (hour & 0x80 != 0, number(hour & 0x7F)?);
    let hour = match mode & 0x02 != 0 {
        true => hour,
        false if (1..=12).contains(&hour) => hour % 12 + if afternoon { 12 } else { 0 },
        false => return None,
    };
    let date = DateTime {
        year: 2000 + i32::from(number(year)?),
        month: number(month)?,
        day: number(day)?,
        weekday: 0,
        hour,
        minute: number(minute)?,
        second: number(second)?,
    };
    let exists = (1..=12).contains(&date.month)
        && (1..=days_in_month(date.year, date.month)).contains(&date.day)
        && date.hour < 24
        && date.minute < 60
        && date.second < 60
        && date.year < 2100;
    exists.then(|| date.to_unix())
}
