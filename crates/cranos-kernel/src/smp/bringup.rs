//! Secondary processors share a reset delay and use one startup mailbox.
use core::sync::atomic::{AtomicU32, Ordering};

pub fn start(
    targets: &[(u32, u64)],
    mut init: impl FnMut(u32),
    wait_us: impl FnOnce(u64),
    mut wake: impl FnMut(u32, u64) -> bool,
) -> Option<u32> {
    if targets.is_empty() {
        return None;
    }
    for &(id, _) in targets {
        init(id);
    }
    // Even the last target gets the full interval before its first SIPI.
    wait_us(10_000);
    for &(id, stack_top) in targets {
        if !wake(id, stack_top) {
            // A late processor can still read the trampoline parameters.
            // Leave its stack and the shared mailbox intact.
            return Some(id);
        }
    }
    None
}

const WAITING: u32 = 0;
const PRIMARY: u32 = 1;
const SIBLING: u32 = 2;
const CLOSED: u32 = 3;

#[repr(transparent)]
pub struct Reply(AtomicU32);

impl Reply {
    pub fn new() -> Self {
        Self(AtomicU32::new(WAITING))
    }

    pub fn pending(&self) -> bool {
        self.0.load(Ordering::Acquire) == WAITING
    }

    /// This must be the secondary processor's final mailbox access.
    pub fn report(&self, primary: bool) -> bool {
        let role = if primary { PRIMARY } else { SIBLING };
        self.0
            .compare_exchange(WAITING, role, Ordering::Release, Ordering::Relaxed)
            .is_ok()
    }

    /// The bootstrap processor accepts a concurrent reply or cancels it.
    pub fn finish(&self) -> Option<bool> {
        match self.0.swap(CLOSED, Ordering::AcqRel) {
            PRIMARY => Some(true),
            SIBLING => Some(false),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    #[test]
    fn reset_all_then_wait_once_and_wake_in_order() {
        let calls = RefCell::new(Vec::new());
        let failed = start(
            &[(9, 100), (2, 200), (7, 300)],
            |id| calls.borrow_mut().push((id, 0)),
            |us| calls.borrow_mut().push((0, us)),
            |id, stack| {
                calls.borrow_mut().push((id, stack));
                true
            },
        );
        assert_eq!(failed, None);
        assert_eq!(
            calls.into_inner(),
            [
                (9, 0),
                (2, 0),
                (7, 0),
                (0, 10_000),
                (9, 100),
                (2, 200),
                (7, 300)
            ]
        );
    }

    #[test]
    fn timeout_keeps_the_mailbox_and_rejects_a_late_processor() {
        let reply = Reply::new();
        let failed = start(
            &[(1, 100), (2, 200)],
            |_| {},
            |_| {},
            |id, _| {
                assert_eq!(id, 1);
                assert!(reply.pending());
                reply.finish().is_some()
            },
        );
        assert_eq!(failed, Some(1));
        assert!(!reply.report(true));
    }

    #[test]
    fn deadline_accepts_a_reply_exactly_once_for_either_role() {
        for primary in [false, true] {
            let reply = Reply::new();
            assert!(reply.report(primary));
            assert!(!reply.pending());
            assert_eq!(reply.finish(), Some(primary));
            assert_eq!(reply.finish(), None);
        }
    }
}
