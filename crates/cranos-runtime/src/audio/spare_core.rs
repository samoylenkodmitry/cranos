//! One idle core refills the device while the desktop core works on something long.
//!
//! A packet of a Linux guest refills the device from the core of the guest. A native program has only
//! the desktop core. The idle core looks at the time of the last step and makes the next one itself
//! when the desktop core is late. It never waits for a lock.
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The idle core looks after this time.
pub const TURN_NS: u64 = 5_000_000;
/// The desktop core is late when no core moved the clock for this time. The lead of the device is
/// longer than this time and one turn.
pub const LATE_NS: u64 = 10_000_000;

/// The counts since the boot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// The idle core woke up to look at the clock.
    pub turns: u64,
    /// It refilled the device, because the desktop core was late.
    pub refills: u64,
    /// Another core held a lock. The idle core looks again at its next turn.
    pub locked: u64,
    /// No core refilled the device in time, so the late desktop core did it.
    pub missed: u64,
    /// The longest time for which the idle core held the locks.
    pub longest_ns: u64,
    /// The same for the packet of a Linux guest. It does the same step on the core of the guest.
    pub longest_packet_ns: u64,
}

pub struct SpareCore {
    /// The time of the last step of a running device.
    stepped_ns: AtomicU64,
    turns: AtomicU64,
    refills: AtomicU64,
    locked: AtomicU64,
    missed: AtomicU64,
    longest_ns: AtomicU64,
    longest_packet_ns: AtomicU64,
}

impl SpareCore {
    pub const fn new() -> Self {
        Self {
            stepped_ns: AtomicU64::new(0),
            turns: AtomicU64::new(0),
            refills: AtomicU64::new(0),
            locked: AtomicU64::new(0),
            missed: AtomicU64::new(0),
            longest_ns: AtomicU64::new(0),
            longest_packet_ns: AtomicU64::new(0),
        }
    }

    /// The device starts. The time before the start is no delay.
    pub fn starts(&self, now: u64) {
        self.stepped_ns.store(now, Relaxed);
    }

    /// A core moves the clock of the running device. `desktop` is the core that does it by default.
    pub fn steps(&self, now: u64, desktop: bool) {
        let last = self.stepped_ns.swap(now, Relaxed);
        if desktop && now.saturating_sub(last) > 2 * LATE_NS {
            self.missed.fetch_add(1, Relaxed);
        }
    }

    /// A packet of a guest held the lock of the player for this time.
    pub fn packet(&self, held: u64) {
        self.longest_packet_ns.fetch_max(held, Relaxed);
    }

    /// The timer woke the idle core.
    pub fn turn(&self, now: u64, refill: impl FnOnce() -> Option<u64>) {
        self.turns.fetch_add(1, Relaxed);
        self.look(now, refill);
    }

    /// The core became idle or woke up. `refill` returns the time for which it held the locks, or None
    /// when another core held one of them.
    pub fn look(&self, now: u64, refill: impl FnOnce() -> Option<u64>) {
        if now.saturating_sub(self.stepped_ns.load(Relaxed)) < LATE_NS {
            return;
        }
        match refill() {
            Some(held) => {
                self.refills.fetch_add(1, Relaxed);
                self.longest_ns.fetch_max(held, Relaxed);
            }
            None => {
                self.locked.fetch_add(1, Relaxed);
            }
        }
    }

    pub fn counts(&self) -> Counts {
        Counts {
            turns: self.turns.load(Relaxed),
            refills: self.refills.load(Relaxed),
            locked: self.locked.load(Relaxed),
            missed: self.missed.load(Relaxed),
            longest_ns: self.longest_ns.load(Relaxed),
            longest_packet_ns: self.longest_packet_ns.load(Relaxed),
        }
    }
}

impl Default for SpareCore {
    fn default() -> Self {
        Self::new()
    }
}
