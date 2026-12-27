//! Ends a closed program that waits with its graphics card. Such a program can have unsaved work. So it
//! wakes first, and then it gets the request to close. The rules of [`crate::session_end`] follow.

use alloc::string::String;
use alloc::vec::Vec;

const SECOND: u64 = 1_000_000_000;
/// A woken program shows its windows in this time.
pub const WAKE_NS: u64 = 30 * SECOND;
/// A program that is open for this time after its request shows a question. It stays, and the person
/// answers it.
pub const ASK_NS: u64 = 5 * SECOND;
/// A program without a place for its guest tries again after this time.
pub const TRY_NS: u64 = SECOND / 4;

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

/// The programs that got no guest at their last wake. Each program has its own entry, so a refusal never
/// holds the wake of another program.
#[derive(Debug, Default)]
pub struct Refusals(Vec<Refusal>);

#[derive(Debug)]
struct Refusal {
    program: String,
    reason: String,
    at_ns: u64,
}

impl Refusals {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Returns false for a short time after a refusal.
    pub fn may_try(&self, now_ns: u64, program: &str) -> bool {
        self.0
            .iter()
            .find(|refusal| refusal.program == program)
            .is_none_or(|refusal| now_ns.saturating_sub(refusal.at_ns) >= TRY_NS)
    }

    /// Returns true for a reason that the log does not have yet.
    pub fn refused(&mut self, now_ns: u64, program: &str, reason: &str) -> bool {
        let Some(last) = self.0.iter_mut().find(|refusal| refusal.program == program) else {
            self.0.push(Refusal { program: program.into(), reason: reason.into(), at_ns: now_ns });
            return true;
        };
        last.at_ns = now_ns;
        if last.reason == reason {
            return false;
        }
        last.reason = reason.into();
        true
    }

    pub fn forget(&mut self, program: &str) {
        self.0.retain(|refusal| refusal.program != program);
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }
}
