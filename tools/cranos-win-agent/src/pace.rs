use std::time::{Duration, Instant};

pub const FAST: Duration = Duration::from_millis(33);
pub const SLOW: Duration = Duration::from_millis(250);
pub const TYPING: Duration = Duration::from_millis(100);
const AWAKE: Duration = Duration::from_secs(1);

pub struct Pace {
    pause: Duration,
    awake_until: Instant,
}

impl Pace {
    pub fn awake(now: Instant) -> Self {
        Self {
            pause: FAST,
            awake_until: now + AWAKE,
        }
    }

    pub fn pause(&self) -> Duration {
        self.pause
    }

    pub fn looked(&mut self, now: Instant) {
        if now >= self.awake_until {
            self.pause = (self.pause * 2).min(SLOW);
        }
    }

    pub fn changed(&mut self) {
        self.pause = (self.pause / 4).max(FAST);
    }
}
