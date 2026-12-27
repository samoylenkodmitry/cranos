//! The bell of a program in a guest that waits for the desktop. The program says that it goes to sleep and
//! then reads its console. CranOS rings when there is work: it writes one byte to this console. So the
//! guest and its processors rest between two requests. A program that never says it asks by itself.
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering};

/// The program has not used the bell since its start.
const UNUSED: u8 = 0;
const AWAKE: u8 = 1;
/// The program sleeps, or it does so in a moment.
const ASLEEP: u8 = 2;

/// The sender makes its work visible before it looks at the bell. The program does the opposite. So one of
/// them always sees the other. Both sides need `SeqCst` for this order.
pub struct GuestBell(AtomicU8);

impl GuestBell {
    pub const fn new() -> Self {
        Self(AtomicU8::new(UNUSED))
    }

    /// Call this at the start of a guest.
    pub fn reset(&self) {
        self.0.store(UNUSED, Ordering::SeqCst);
    }

    /// The program wants to sleep. Returns false when work is here. The program then stays awake.
    pub fn sleep(&self, has_work: impl FnOnce() -> bool) -> bool {
        self.0.store(ASLEEP, Ordering::SeqCst);
        if !has_work() {
            return true;
        }
        // A byte that is on its way ends the next sleep early. The program then finds no work and sleeps again.
        self.0.store(AWAKE, Ordering::SeqCst);
        false
    }

    /// Tells whether the guest needs a byte now.
    pub fn must_ring(&self, has_work: bool) -> bool {
        has_work && self.0.load(Ordering::SeqCst) == ASLEEP
    }

    /// Rings for work with `write`, which puts a byte into the console. It returns false when the console
    /// takes none yet. The next look then rings again. A sleep that begins after the byte needs its own.
    pub fn ring(&self, has_work: bool, write: impl FnOnce() -> bool) -> bool {
        if !has_work || self.0.compare_exchange(ASLEEP, AWAKE, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            return false;
        }
        let rang = write();
        if !rang {
            self.0.store(ASLEEP, Ordering::SeqCst);
        }
        rang
    }

    /// Tells whether a processor of the guest stays awake for work. A program without the bell looks at
    /// its next turn. A program with the bell gets a byte.
    pub fn keeps_awake(&self, has_work: bool) -> bool {
        has_work && self.0.load(Ordering::SeqCst) != AWAKE
    }
}

/// A program in a guest asks for its next request. The next one often follows its reply at once, so the first
/// questions after a reply wait in CranOS for a moment. A question later than that gets its answer without a
/// wait, and the program goes to rest as before.
pub struct NextRequest(AtomicU32);

impl NextRequest {
    /// The storage service takes its first nap after this number of questions.
    pub const QUESTIONS: u32 = 64;

    /// A program that has replied to nothing yet does not wait.
    pub const fn new() -> Self {
        Self(AtomicU32::new(Self::QUESTIONS))
    }

    pub fn replied(&self) {
        self.0.store(0, Ordering::Relaxed);
    }

    /// Call this once for each question. Returns whether this question waits.
    pub fn waits(&self) -> bool {
        // Only the processor of the program calls this, so the two steps need no lock.
        let asked = self.0.load(Ordering::Relaxed);
        if asked >= Self::QUESTIONS {
            return false;
        }
        self.0.store(asked + 1, Ordering::Relaxed);
        true
    }
}

impl Default for NextRequest {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for GuestBell {
    fn default() -> Self {
        Self::new()
    }
}
