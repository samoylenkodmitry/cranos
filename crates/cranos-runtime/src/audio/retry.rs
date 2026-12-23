//! The times of the attempts to restore a lost output.
use super::player::STALL_NS;

const FIRST_NS: u64 = 500_000_000;
const LAST_NS: u64 = 60_000_000_000;
/// The playback after which a restored output counts as repaired.
pub const PROOF_NS: u64 = 5_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attempt {
    Restored,
    /// The slot does not hold the device. This check costs no time.
    Empty,
    Failed,
}

pub struct Retry {
    /// The time of the next attempt. None means that the output works.
    next: Option<u64>,
    /// The pause before the attempt after the next loss or failure.
    pause: u64,
    /// The playback since the last restoration.
    played: u64,
    played_at: Option<u64>,
}

impl Retry {
    pub const fn new() -> Self {
        Self {
            next: None,
            pause: 0,
            played: 0,
            played_at: None,
        }
    }

    /// Report a loss. Return false for an output that is already lost.
    pub fn lose(&mut self, now: u64) -> bool {
        let first = self.next.is_none();
        if first {
            self.wait(now);
        }
        first
    }

    pub fn is_due(&self, now: u64) -> bool {
        self.next.is_some_and(|next| now >= next)
    }

    /// Report the result of an attempt that ended at `now`.
    pub fn tried(&mut self, now: u64, attempt: Attempt) {
        match attempt {
            Attempt::Restored => {
                self.next = None;
                self.played = 0;
                self.played_at = None;
            }
            Attempt::Empty => self.next = Some(now + FIRST_NS),
            Attempt::Failed => self.wait(now),
        }
    }

    /// Report a running stream. Only playback proves that the device works.
    pub fn playing(&mut self, now: u64) {
        let since = now.saturating_sub(self.played_at.unwrap_or(now));
        self.played_at = Some(now);
        // The stream can stand still between two distant reports.
        self.played = self.played.saturating_add(since.min(STALL_NS));
        if self.played >= PROOF_NS {
            self.pause = 0;
        }
    }

    fn wait(&mut self, now: u64) {
        self.next = Some(now + self.pause);
        self.pause = (self.pause * 2).clamp(FIRST_NS, LAST_NS);
    }
}

impl Default for Retry {
    fn default() -> Self {
        Self::new()
    }
}
