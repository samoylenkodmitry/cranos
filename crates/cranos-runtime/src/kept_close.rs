//! Ends a closed program that waits with its graphics card. Such a program can have unsaved work. So it
//! wakes first, and then it gets the request to close. The rules of [`crate::session_end`] follow.

const SECOND: u64 = 1_000_000_000;
/// A woken program shows its windows in this time.
pub const WAKE_NS: u64 = 30 * SECOND;
/// A program that is open for this time after its request shows a question. It stays, and the person
/// answers it.
pub const ASK_NS: u64 = 5 * SECOND;

/// What the desktop knows about the guest of the woken program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Guest {
    Gone,
    Starting,
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Wait,
    /// Start the program from its kept memory. [`KeptClose::woke`] takes the surface of the guest.
    Wake,
    /// Ask the program on this surface to close.
    Ask(u64),
    /// The program has ended, or it stays.
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Kept,
    Waking(u64),
    Asked(u64),
}

#[derive(Clone, Debug)]
pub struct KeptClose {
    phase: Phase,
    since_ns: u64,
}

impl KeptClose {
    pub const fn new(now_ns: u64) -> Self {
        Self { phase: Phase::Kept, since_ns: now_ns }
    }

    pub const fn woke(&mut self, now_ns: u64, surface: u64) {
        *self = Self { phase: Phase::Waking(surface), since_ns: now_ns };
    }

    /// The surface of a woken program without a window.
    pub const fn waking(&self) -> Option<u64> {
        match self.phase {
            Phase::Waking(surface) => Some(surface),
            Phase::Kept | Phase::Asked(_) => None,
        }
    }

    /// `guest` tells about the guest with this surface.
    pub fn update(&mut self, now_ns: u64, guest: impl FnOnce(u64) -> Guest) -> Step {
        let passed = now_ns.saturating_sub(self.since_ns);
        match self.phase {
            // No place for a guest was free in this time.
            Phase::Kept if passed >= WAKE_NS => Step::Done,
            Phase::Kept => Step::Wake,
            Phase::Waking(surface) => match guest(surface) {
                Guest::Open => {
                    *self = Self { phase: Phase::Asked(surface), since_ns: now_ns };
                    Step::Ask(surface)
                }
                // A request before the first window would have no reader. It would end the program.
                Guest::Starting if passed < WAKE_NS => Step::Wait,
                Guest::Starting | Guest::Gone => Step::Done,
            },
            Phase::Asked(surface) if passed < ASK_NS && guest(surface) != Guest::Gone => Step::Wait,
            Phase::Asked(_) => Step::Done,
        }
    }
}
