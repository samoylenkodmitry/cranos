//! The model grows upwards. Guests occupy disjoint huge pages from the top.
//! Slots also identify private SVM control pages. All offsets are arena-relative.

pub const SLOTS: usize = 4;
const PAGE: usize = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lease {
    index: usize,
    generation: u64,
    start: usize,
    len: usize,
}

impl Lease {
    pub fn slot(self) -> usize {
        self.index
    }
    pub fn offset(self) -> usize {
        self.start
    }
    pub fn bytes(self) -> usize {
        self.len
    }
}

#[derive(Default)]
pub struct Arena {
    slots: [Option<Lease>; SLOTS],
    generation: u64,
    quarantined: [bool; SLOTS],
}

impl Arena {
    pub const fn new() -> Self {
        Self {
            slots: [None; SLOTS],
            generation: 0,
            quarantined: [false; SLOTS],
        }
    }

    pub fn reserve(
        &mut self,
        capacity: usize,
        model: usize,
        bytes: usize,
    ) -> Result<Lease, &'static str> {
        let index = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or("no free guest slot")?;
        let short = "insufficient contiguous arena RAM for micro-VM";
        let len = bytes.max(1).div_ceil(PAGE).checked_mul(PAGE).ok_or(short)?;
        let mut end = capacity & !(PAGE - 1);
        // A collision excludes everything above the lowest intersecting start.
        // Recheck the new candidate because a hole may be smaller than len.
        loop {
            let start = end.checked_sub(len).filter(|&s| s >= model).ok_or(short)?;
            let collision = self
                .slots
                .iter()
                .flatten()
                .filter(|s| s.start < end && start < s.start + s.len)
                .map(|s| s.start)
                .min();
            if let Some(next) = collision {
                end = next;
                continue;
            }
            self.generation = self
                .generation
                .checked_add(1)
                .ok_or("guest generation exhausted")?;
            let lease = Lease {
                index,
                generation: self.generation,
                start,
                len,
            };
            self.slots[index] = Some(lease);
            return Ok(lease);
        }
    }

    pub fn contains(&self, lease: Lease) -> bool {
        self.slots[lease.index] == Some(lease)
    }

    /// A failed DMA detach permanently withholds the pages and their control slot.
    pub fn quarantine(&mut self, lease: Lease) -> bool {
        if !self.contains(lease) {
            return false;
        }
        self.quarantined[lease.index] = true;
        true
    }

    pub fn accessible(&self, lease: Lease) -> bool {
        self.contains(lease) && !self.quarantined[lease.index]
    }

    pub fn release(&mut self, lease: Lease) -> bool {
        if !self.accessible(lease) {
            return false;
        }
        self.slots[lease.index] = None;
        true
    }

    pub fn used(&self) -> usize {
        self.slots.iter().flatten().map(|s| s.len).sum()
    }

    /// Holes above the lowest guest are available to other guests only.
    pub fn model_limit(&self, capacity: usize) -> usize {
        self.slots
            .iter()
            .flatten()
            .fold(capacity, |limit, s| limit.min(s.start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_order_release_and_stale_cleanup() {
        let mut a = Arena::new();
        let mut reserve = |n| a.reserve(16 * PAGE, 2 * PAGE, n).unwrap();
        let service = reserve(PAGE + 1);
        let first = reserve(4 * PAGE);
        let second = reserve(6 * PAGE);
        assert_eq!(
            (service.offset(), first.offset(), second.offset()),
            (14 * PAGE, 10 * PAGE, 4 * PAGE)
        );
        assert!(a.release(first));
        assert_eq!(a.used(), 8 * PAGE);
        assert_eq!(a.model_limit(16 * PAGE), 4 * PAGE);
        assert!(a.reserve(16 * PAGE, 2 * PAGE, 5 * PAGE).is_err());
        let next = a.reserve(16 * PAGE, 2 * PAGE, 4 * PAGE).unwrap();
        assert_eq!((next.slot(), next.offset()), (first.slot(), first.offset()));
        assert!(!a.accessible(first));
        assert!(!a.release(first));
        assert!(!a.quarantine(first));
        assert!(a.contains(next));
        for lease in [second, service, next] {
            assert!(a.release(lease));
        }
        assert_eq!(a.used(), 0);
    }

    #[test]
    fn failed_dma_detach_prevents_guest_and_model_reuse() {
        let mut a = Arena::new();
        let lease = a.reserve(4 * PAGE, 1, 3 * PAGE).unwrap();
        assert!(a.accessible(lease));
        assert!(a.quarantine(lease));
        assert!(!a.accessible(lease));
        assert!(!a.release(lease));
        assert_eq!(a.model_limit(4 * PAGE), PAGE);
        assert!(a.reserve(4 * PAGE, 1, PAGE).is_err());
        assert_ne!(a.reserve(4 * PAGE, 0, PAGE).unwrap().slot(), lease.slot());
    }

    #[test]
    fn bounded_slots_alignment_and_overflow() {
        let mut a = Arena::new();
        assert!(a.reserve(2 * PAGE - 1, 1, 1).is_err());
        assert!(a.reserve(usize::MAX, 0, usize::MAX).is_err());
        for _ in 0..SLOTS {
            assert_eq!(a.reserve(8 * PAGE, 0, 0).unwrap().bytes(), PAGE);
        }
        assert!(a.reserve(8 * PAGE, 0, 1).is_err());
    }
}
