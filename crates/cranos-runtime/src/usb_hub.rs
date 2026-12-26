//! The ports of a USB hub. A person plugs devices into a hub and pulls them out at any time.
//!
//! [`Port`] says what the driver does next at one port. It never waits by itself: [`Port::is_due`]
//! tells when the driver has to look at the port again.

const MS: u64 = 1_000_000;
// The contacts of a new plug need this time.
const SETTLE: u64 = 150 * MS;
const RESET_LOOK: u64 = 10 * MS;
const RESET_LIMIT: u64 = 500 * MS;
// A device can sleep so long after its reset.
const RECOVER: u64 = 25 * MS;
const RETRY: u64 = 350 * MS;
const TRIES: u8 = 4;

/// Two words that a hub gives for a port.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Status {
    pub now: u16,
    pub changes: u16,
}

impl Status {
    /// Reads the answer of a hub.
    pub fn from_bytes(bytes: [u8; 4]) -> Self {
        let [a, b, c, d] = bytes;
        Self {
            now: u16::from_le_bytes([a, b]),
            changes: u16::from_le_bytes([c, d]),
        }
    }

    const fn is_connected(self) -> bool {
        self.now & 1 != 0
    }

    const fn is_enabled(self) -> bool {
        self.now & 1 << 1 != 0
    }

    const fn is_in_reset(self) -> bool {
        self.now & 1 << 4 != 0
    }

    // Somebody plugged a device in or pulled it out since the last look.
    const fn has_new_plug(self) -> bool {
        self.changes & 1 != 0
    }

    // The speed of the device in the numbers of xHCI.
    const fn speed(self, hub: u32) -> u32 {
        match self.now {
            // A hub for USB 3 has only devices for USB 3. The older half of the same box is another hub.
            _ if hub >= 4 => hub,
            now if now & 1 << 10 != 0 => 3,
            now if now & 1 << 9 != 0 => 2,
            _ => 1,
        }
    }

    /// Returns `(feature_ids, count)` for every set change bit on the stack in O(popcount).
    pub const fn features_array(self) -> ([u16; 8], usize) {
        // USB 2.0 table 11-22 and USB 3.2 table 10-14. Bits 1 and 2 are only for USB 2.
        const MAP: [u16; 8] = [16, 17, 18, 19, 20, 29, 25, 26];
        let mut out = [0u16; 8];
        let mut len = 0usize;
        let mut bits = self.changes & 0xFF;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            out[len] = MAP[bit];
            len += 1;
        }
        (out, len)
    }

    /// The features that the driver clears after a look. The hub reports a change until then.
    pub fn features(self) -> impl Iterator<Item = u16> {
        const MAP: [u16; 8] = [16, 17, 18, 19, 20, 29, 25, 26];
        let mut bits = self.changes & 0xFF;
        core::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(MAP[bit])
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Empty,
    // The contacts of the plug settle, or the driver waits for a new try.
    Settles { until: u64, tries: u8 },
    Resets { look: u64, limit: u64, tries: u8 },
    Recovers { until: u64, tries: u8 },
    // The driver has the device. It waits for [`Port::started`] first.
    Used { tries: u8 },
    // CranOS has no use for the device, or it did not start.
    Refused,
}

/// What the driver does at a port after a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Nothing,
    Reset,
    /// A device of this speed waits for its address. [`Port::started`] takes the result.
    Start(u32),
    /// The device is gone, and the driver forgets it. The port can have another one already.
    Forget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Started {
    /// The driver uses the device.
    Yes,
    /// CranOS has no driver for it.
    Never,
    /// A later try can work.
    NotYet,
}

/// One port of a hub.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port {
    state: State,
    // The hub reported a change, or nobody looked at the port yet.
    news: bool,
    // The port has no power before this time.
    from: u64,
    // The driver started a device here and did not forget it yet.
    known: bool,
}

impl Port {
    /// A port of a hub that gives power at `from`.
    pub const fn new(from: u64) -> Self {
        Self {
            state: State::Empty,
            news: true,
            from,
            known: false,
        }
    }

    /// The hub reported a change at this port.
    pub const fn has_news(&mut self) {
        self.news = true;
    }

    /// Returns true when the driver has to ask the hub for the state of the port.
    pub const fn is_due(&self, now: u64) -> bool {
        let next = match self.state {
            State::Settles { until, .. } | State::Recovers { until, .. } => until,
            State::Resets { look, .. } => look,
            State::Empty | State::Used { .. } | State::Refused => u64::MAX,
        };
        now >= self.from && (self.news || now >= next)
    }

    /// Takes the state of the port. `hub` is the speed of the hub.
    pub const fn look(&mut self, status: Status, hub: u32, now: u64) -> Step {
        self.news = false;
        if !status.is_connected() {
            self.state = State::Empty;
            return self.forget();
        }
        // A reset can look like a new plug too.
        let resets = matches!(self.state, State::Resets { .. } | State::Recovers { .. });
        if status.has_new_plug() && !resets {
            self.state = State::Settles {
                until: now + SETTLE,
                tries: 0,
            };
            return self.forget();
        }
        match self.state {
            State::Empty => {
                self.state = State::Settles {
                    until: now + SETTLE,
                    tries: 0,
                }
            }
            State::Settles { until, tries } if now >= until => {
                self.state = State::Resets {
                    look: now + RESET_LOOK,
                    limit: now + RESET_LIMIT,
                    tries,
                };
                return Step::Reset;
            }
            State::Resets { tries, .. } if status.is_enabled() && !status.is_in_reset() => {
                self.state = State::Recovers {
                    until: now + RECOVER,
                    tries,
                };
            }
            State::Resets { limit, tries, .. } if now >= limit => self.try_later(tries, now),
            State::Resets { limit, tries, .. } => {
                self.state = State::Resets {
                    look: now + RESET_LOOK,
                    limit,
                    tries,
                }
            }
            State::Recovers { until, tries } if now >= until => {
                if status.is_enabled() {
                    self.state = State::Used { tries };
                    self.known = true;
                    return Step::Start(status.speed(hub));
                }
                self.try_later(tries, now);
            }
            // The hub switched the port off after a fault.
            State::Used { tries } if !status.is_enabled() => {
                self.try_later(tries, now);
                return self.forget();
            }
            State::Settles { .. }
            | State::Recovers { .. }
            | State::Used { .. }
            | State::Refused => {}
        }
        Step::Nothing
    }

    /// Takes the result of [`Step::Start`].
    pub const fn started(&mut self, result: Started, now: u64) {
        let State::Used { tries } = self.state else {
            return;
        };
        match result {
            Started::Yes => self.state = State::Used { tries: 0 },
            Started::Never => self.state = State::Refused,
            Started::NotYet => self.try_later(tries, now),
        }
    }

    const fn forget(&mut self) -> Step {
        if core::mem::replace(&mut self.known, false) {
            Step::Forget
        } else {
            Step::Nothing
        }
    }

    const fn try_later(&mut self, tries: u8, now: u64) {
        let tries = tries + 1;
        self.state = if tries < TRIES {
            State::Settles {
                until: now + RETRY,
                tries,
            }
        } else {
            State::Refused
        };
    }
}

/// The position of a device behind hubs. Each hub on the way adds four bits, see xHCI 8.9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    pub root_port: u8,
    /// The ports of the hubs on the way. It is 0 for a device in a port of the computer.
    pub route: u32,
}

impl Position {
    /// Returns true for a device at `other` when it is at this position or behind it.
    pub const fn holds(self, other: Self) -> bool {
        // The highest port on the way of this one ends the part that both have.
        let bits = (32 - self.route.leading_zeros()).next_multiple_of(4);
        let mask = if bits >= 32 {
            u32::MAX
        } else {
            (1 << bits) - 1
        };
        self.root_port == other.root_port && other.route & mask == self.route
    }
}
