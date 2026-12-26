//! How often the agent takes a picture of a window.
//!
//! Windows lets a program draw its whole window for each picture. Thirty pictures in a second took a third of
//! the processor for a small window that stood still. So the agent looks less often at a window without a change.

use std::time::{Duration, Instant};

pub const FAST: Duration = Duration::from_millis(33);
pub const SLOW: Duration = Duration::from_millis(250);
/// The keys that wait for a program come first.
pub const TYPING: Duration = Duration::from_millis(100);
/// A new window draws its parts in this time. A program answers a key or a click in this time.
const AWAKE: Duration = Duration::from_secs(1);

pub struct Pace {
    pause: Duration,
    awake_until: Instant,
}

impl Pace {
    /// A new window, or a window that got an input.
    pub fn awake(now: Instant) -> Self {
        Self { pause: FAST, awake_until: now + AWAKE }
    }

    /// The time between two pictures.
    pub fn pause(&self) -> Duration {
        self.pause
    }

    /// The agent asked for a picture.
    pub fn looked(&mut self, now: Instant) {
        if now >= self.awake_until {
            self.pause = (self.pause * 2).min(SLOW);
        }
    }

    /// The picture showed a change. The next pictures come sooner, so a film soon has all of them.
    pub fn changed(&mut self) {
        self.pause = (self.pause / 4).max(FAST);
    }
}
