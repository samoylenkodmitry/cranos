use std::time::{Duration, Instant};

pub const FAST: Duration = Duration::from_millis(33);
pub const SLOW: Duration = Duration::from_millis(250);
pub const TYPING: Duration = Duration::from_millis(100);
pub const FIRST_FRAME_RETRY: Duration = Duration::from_millis(4);
pub const ENUM_IDLE: Duration = Duration::from_millis(50);
pub const ENUM_LAUNCHING: Duration = Duration::from_millis(8);
pub const ACTIVE_TICK: Duration = Duration::from_millis(4);
pub const LAUNCH_FAST_WINDOW: Duration = Duration::from_secs(5);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopWaitInput {
    pub hello_acked: bool,
    pub has_tx_pending: bool,
    pub has_input_pending: bool,
    pub awaiting_win_mapped: bool,
    pub awaiting_first_window: bool,
    pub awaiting_first_frame: bool,
    pub enum_remaining: Duration,
    pub next_capture_remaining: Option<Duration>,
}

impl LoopWaitInput {
    // True while a launch or first-frame handshake benefits from 1 ms fallback timer precision.
    pub fn needs_fast_timer(&self) -> bool {
        !self.hello_acked
            || self.awaiting_win_mapped
            || self.awaiting_first_window
            || self.awaiting_first_frame
    }

    // Maximum blocking wait for the event multiplexer; native socket, capture, and WinEvent
    // signals wake the loop immediately ahead of this timeout.
    pub fn max_wait(&self) -> Duration {
        if self.has_tx_pending || self.has_input_pending {
            return ACTIVE_TICK;
        }
        if !self.hello_acked || self.awaiting_win_mapped {
            return ACTIVE_TICK;
        }
        let mut wait = self.enum_remaining.min(if self.awaiting_first_window {
            ENUM_LAUNCHING
        } else {
            ENUM_IDLE
        });
        if let Some(cap) = self.next_capture_remaining {
            wait = wait.min(cap);
        }
        if self.awaiting_first_frame {
            wait = wait.min(FIRST_FRAME_RETRY);
        }
        wait
    }
}
