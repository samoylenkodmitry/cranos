use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn cancel_between_slices_releases_memory_before_reporting_and_readmits() {
    let count = Arc::new(AtomicUsize::new(0));
    struct Arena(Arc<AtomicUsize>);
    impl Drop for Arena {
        fn drop(&mut self) {
            self.0.store(0, Ordering::SeqCst);
        }
    }
    let mut slot = Slot::new();
    let active = Arc::clone(&count);
    let old = slot
        .start(|| {
            (4, async move {
                let _arena = Arena(active.clone());
                active.store(1, Ordering::SeqCst);
                std::future::pending::<()>().await;
                "unreachable"
            })
        })
        .unwrap();
    slot.tick(|| 0);
    assert_eq!(slot.running_id(), Some(4));
    assert_eq!(count.load(Ordering::SeqCst), 1);
    assert!(!slot.cancel(3, || "stale"));
    assert!(slot.start(|| (5, async { "busy" })).is_err());
    assert!(slot.cancel(4, || {
        assert_eq!(count.load(Ordering::SeqCst), 0);
        "cancelled"
    }));
    let next = slot.start(|| (5, async { "done" })).unwrap();
    assert!(!slot.cancel(4, || "stale"));
    slot.tick(|| 0);
    slot.tick(|| 0);
    assert_eq!(slot.running_id(), None);
    assert_eq!(slot.polls, 1);
    assert_eq!(next.result(), Some(&"done"));
    assert_eq!(old.result(), Some(&"cancelled"));
    assert!(!slot.busy());
}
