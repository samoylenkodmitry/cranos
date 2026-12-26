//! Channel zero of the 8253 timer used by the Linux PIC clock event driver.
//! Deadlines use the host TSC, which keeps running across scheduler yields.

const PIT_HZ: u64 = 1_193_182;

pub struct Timer {
    hz: u64,
    access: u8,
    periodic: bool,
    low: Option<u8>,
    latched: Option<u16>,
    high: Option<u8>,
    period: u64,
    deadline: Option<u64>,
}

impl Timer {
    pub fn new(tsc_hz: u64) -> Self {
        Self {
            hz: tsc_hz.max(1),
            access: 0,
            periodic: false,
            low: None,
            latched: None,
            high: None,
            period: 0,
            deadline: None,
        }
    }

    /// A guest may never program a PIT. Leave its existing wake policy alone.
    #[inline]
    pub fn configured(&self) -> bool {
        self.access != 0
    }

    /// Linux selects binary rate generator (mode 2), software strobe (4)
    /// or terminal count (0). A latch command must not restart the clock.
    pub fn control(&mut self, command: u8, now: u64) {
        if command >> 6 != 0 {
            return;
        }
        let access = (command >> 4) & 3;
        if access == 0 {
            if self.latched.is_none() && self.high.is_none() {
                self.latched = Some(self.count(now));
            }
            return;
        }
        self.access = access;
        self.periodic = matches!((command >> 1) & 7, 2 | 3 | 6 | 7);
        self.deadline = None;
        self.low = None;
        self.high = None;
        self.latched = None;
    }

    pub fn write(&mut self, value: u8, now: u64) {
        let count = match self.access {
            1 => u16::from(value),
            2 => u16::from(value) << 8,
            3 => match self.low.take() {
                None => {
                    self.low = Some(value);
                    return;
                }
                Some(lo) => u16::from_le_bytes([lo, value]),
            },
            _ => return,
        };
        let ticks = if count == 0 { 65_536 } else { u64::from(count) };
        self.period = (ticks * self.hz).div_ceil(PIT_HZ);
        self.deadline = Some(now.wrapping_add(self.period));
    }

    fn count(&self, now: u64) -> u16 {
        let Some(deadline) = self.deadline else {
            return 0;
        };
        let left = deadline.wrapping_sub(now) as i64;
        let cycles = if left > 0 {
            left as u64
        } else if self.periodic {
            next_remaining(self.period, now.wrapping_sub(deadline))
        } else {
            0
        };
        ((cycles * PIT_HZ + self.hz / 2) / self.hz) as u16
    }

    pub fn read(&mut self, now: u64) -> u8 {
        if let Some(high) = self.high.take() {
            return high;
        }
        let value = self.latched.take().unwrap_or_else(|| self.count(now));
        if self.access == 3 {
            self.high = Some((value >> 8) as u8);
        }
        if self.access == 2 {
            (value >> 8) as u8
        } else {
            value as u8
        }
    }

    /// Tells whether an interrupt will come. Linux stops this timer when it has a better one.
    #[inline]
    pub fn runs(&self) -> bool {
        self.deadline.is_some()
    }

    #[inline]
    pub fn due(&self, now: u64) -> bool {
        self.deadline
            .is_some_and(|d| now.wrapping_sub(d) as i64 >= 0)
    }

    /// Call only after the PIC accepted IRQ0. Coalesce overdue periods into
    /// one interrupt and retain the original phase across a long pause.
    #[inline]
    pub fn delivered(&mut self, now: u64) {
        if let Some(d) = self.deadline
            && self.due(now)
        {
            self.deadline = self.periodic.then(|| {
                let remaining = next_remaining(self.period, now.wrapping_sub(d));
                now.wrapping_add(remaining)
            });
        }
    }

    /// Captures `(access, periodic, period)` for VM snapshot serialization.
    pub fn snapshot_state(&self) -> (u8, bool, u64) {
        (self.access, self.periodic, self.period)
    }

    /// Restores PIT channel 0 configuration and arms the next tick from `now`.
    pub fn restore_state(&mut self, access: u8, periodic: bool, period: u64, now: u64) {
        self.access = access;
        self.periodic = periodic;
        self.period = period;
        self.low = None;
        self.high = None;
        self.latched = None;
        self.deadline = (access != 0 && period > 0).then(|| now.wrapping_add(period));
    }

    /// Invokes `deliver` when a configured timer deadline has expired, advancing
    /// the deadline only if the guest PIC accepted IRQ 0.
    #[inline]
    pub fn deliver_if_due(&mut self, now: u64, deliver: impl FnOnce() -> bool) -> bool {
        if !self.configured() || !self.due(now) {
            return false;
        }
        if deliver() {
            self.delivered(now);
            true
        } else {
            false
        }
    }
}

#[inline]
fn next_remaining(period: u64, elapsed: u64) -> u64 {
    let rem = if elapsed < period {
        elapsed
    } else {
        elapsed % period
    };
    period - rem
}
