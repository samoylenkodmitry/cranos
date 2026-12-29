use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use cranos_runtime::page_change::{Changes, Inside};

#[test]
fn leave_for_stop_blocks_reenter_until_cleared() {
    let changes = Changes::new();
    let inside = [Inside::new(), Inside::new()];
    let mut known0 = 0;
    let mut known1 = 0;
    assert!(!inside[0].enter(&changes, &mut known0));
    assert!(!inside[1].enter(&changes, &mut known1));
    inside[0].leave();
    inside[1].leave();

    let _ = changes.leave_for_stop(inside.iter(), |_| {});
    assert!(changes.is_stopping());
    assert_eq!(
        inside[1].reenter_after_shootdown(&changes, &mut known1),
        None
    );

    changes.clear_stopping();
    assert!(!changes.is_stopping());
    assert_eq!(
        inside[1].reenter_after_shootdown(&changes, &mut known1),
        Some(true)
    );
    inside[1].leave();
}

#[test]
fn commit_window_and_lock_free_reenter_preserve_mutual_exclusion() {
    struct Shared {
        changes: Changes,
        inside: [Inside; 2],
        ready: AtomicBool,
        ipi: AtomicBool,
        in_commit_window: AtomicBool,
        done: AtomicBool,
        published_gen: AtomicU64,
        flushes: AtomicU64,
    }

    let shared = Arc::new(Shared {
        changes: Changes::new(),
        inside: [Inside::new(), Inside::new()],
        ready: AtomicBool::new(false),
        ipi: AtomicBool::new(false),
        in_commit_window: AtomicBool::new(false),
        done: AtomicBool::new(false),
        published_gen: AtomicU64::new(0),
        flushes: AtomicU64::new(0),
    });

    let reader_shared = Arc::clone(&shared);
    let reader = thread::spawn(move || {
        let mut known = 0;
        let _ = reader_shared.inside[1].enter(&reader_shared.changes, &mut known);
        reader_shared.ready.store(true, Ordering::Release);
        while !reader_shared.done.load(Ordering::Acquire) {
            if reader_shared.ipi.swap(false, Ordering::AcqRel)
                || reader_shared.changes.newest() != known
            {
                reader_shared.inside[1].leave();
                match reader_shared.inside[1]
                    .reenter_after_shootdown(&reader_shared.changes, &mut known)
                {
                    Some(flushed) => {
                        assert!(
                            !reader_shared.in_commit_window.load(Ordering::SeqCst),
                            "sibling re-entered while writer held commit window open"
                        );
                        if flushed {
                            reader_shared.flushes.fetch_add(1, Ordering::Release);
                            assert!(reader_shared.published_gen.load(Ordering::Acquire) > 0);
                        }
                    }
                    None => break,
                }
            }
            thread::yield_now();
        }
        reader_shared.inside[1].leave();
    });

    while !shared.ready.load(Ordering::Acquire) {
        thread::yield_now();
    }

    let mut round = 0u64;
    while shared.flushes.load(Ordering::Acquire) < 32 || round < 256 {
        round += 1;
        let _ = shared.changes.begin_commit(shared.inside.iter(), |idx| {
            if idx == 1 {
                shared.ipi.store(true, Ordering::Release);
            }
        });
        shared.in_commit_window.store(true, Ordering::SeqCst);
        shared.published_gen.store(round, Ordering::Release);
        shared.in_commit_window.store(false, Ordering::SeqCst);
        shared.changes.end_commit();
        if round.is_multiple_of(8) {
            thread::yield_now();
        }
    }

    let _ = shared.changes.leave_for_stop(shared.inside.iter(), |idx| {
        if idx == 1 {
            shared.ipi.store(true, Ordering::Release);
        }
    });
    shared.done.store(true, Ordering::Release);
    reader.join().expect("reader thread panicked");
    assert!(shared.flushes.load(Ordering::Acquire) >= 32);
}
