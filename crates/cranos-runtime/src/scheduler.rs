//! Bounded round-robin turns for independent frame producers. The CPU
//! budget excludes time waiting for another task or a device.
#[derive(Default)]
pub struct Cursor(usize);
impl Cursor {
    pub fn next(&mut self, count: usize, mut ready: impl FnMut(usize) -> bool) -> Option<usize> {
        for i in 0..count {
            let index = (self.0 + i) % count;
            if ready(index) {
                self.0 = (index + 1) % count;
                return Some(index);
            }
        }
        None
    }
    pub const fn new() -> Self {
        Self(0)
    }
}

pub struct Budget {
    limit: u64,
    pub charged_ns: u64,
    pub longest_ns: u64,
    pub yields: u32,
    pub requests: usize,
}

impl Budget {
    pub fn new(startup: bool) -> Self {
        Self {
            limit: if startup { 350_000_000 } else { 50_000_000 },
            charged_ns: 0,
            longest_ns: 0,
            yields: 0,
            requests: 0,
        }
    }
    pub fn charge(&mut self, elapsed: u64) -> bool {
        self.charged_ns = self.charged_ns.saturating_add(elapsed);
        self.longest_ns = self.longest_ns.max(elapsed);
        self.charged_ns < self.limit
    }
    pub fn request(&mut self) -> bool {
        if self.requests == crate::service::MAX_REQUESTS {
            return false;
        }
        self.requests += 1;
        true
    }
}

/// A view requests its next frame one reply at a time. The desktop takes
/// one turn for an overdue view and never queues a burst of old ticks.
pub const PERIOD_NS: u64 = 16_666_667;

#[derive(Default)]
pub struct FrameClock {
    due: Option<u64>,
    target: Option<u64>,
    pending: Option<u64>,
    last: Option<u64>,
    pub presented: u64,
    pub missed: u64,
    pub replaced: u64,
    pub max_gap_ns: u64,
}

impl FrameClock {
    pub fn ready(&self, now: u64) -> bool {
        self.due.is_some_and(|due| now >= due)
    }

    pub fn publish(&mut self, seq: u64, now: u64, again: bool) {
        if self.pending.replace(seq).is_some() {
            self.replaced += 1;
        }
        if again {
            let due = *self.due.get_or_insert(now.saturating_add(PERIOD_NS));
            self.target.get_or_insert(due);
            if now >= due {
                self.due = Some(now.saturating_add(PERIOD_NS - (now - due) % PERIOD_NS));
            }
        } else {
            self.due = None;
            self.target = None;
            self.last = None;
        }
    }

    /// One completed update satisfies one elapsed period. A redraw before
    /// the next deadline does not move the periodic clock. A late draw
    /// cannot pay back missed periods by submitting extra frames.
    pub fn present(&mut self, seq: u64, now: u64) {
        if self.pending != Some(seq) {
            return;
        }
        self.pending = None;
        self.presented += 1;
        let Some(due) = self.target else { return };
        if let Some(previous) = self.last.replace(now) {
            self.max_gap_ns = self.max_gap_ns.max(now.saturating_sub(previous));
        }
        if now >= due {
            let missed = (now - due) / PERIOD_NS;
            self.missed += missed;
            self.target = Some(now.saturating_add(PERIOD_NS - (now - due) % PERIOD_NS));
            self.due = self.target;
        }
    }
}
