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
