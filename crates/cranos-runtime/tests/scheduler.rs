use cranos_runtime::{
    scheduler::{Budget, Cursor},
    service::MAX_REQUESTS,
};
#[test]
fn a_continuously_ready_producer_cannot_monopolize_the_desktop() {
    let mut cursor = Cursor::new();
    assert_eq!(cursor.next(0, |_| true), None);
    let turns: Vec<_> = (0..6)
        .map(|_| cursor.next(4, |i| i != 1).unwrap())
        .collect();
    assert_eq!(turns, [0, 2, 3, 0, 2, 3]);
    assert_eq!(cursor.next(4, |_| false), None);
    assert_eq!(cursor.next(1, |_| true), Some(0));
}
#[test]
fn service_reentry_and_yields_cannot_renew_a_frame_budget() {
    let mut budget = Budget::new(false);
    for _ in 0..MAX_REQUESTS {
        assert!(budget.charge(5_000_000));
        assert!(budget.request());
    }
    assert!(!budget.request());
    assert!(budget.charge(29_999_999));
    assert!(!budget.charge(1));
    assert_eq!(budget.longest_ns, 29_999_999);
    let mut startup = Budget::new(true);
    assert!(startup.charge(349_999_999));
    assert!(!startup.charge(u64::MAX));
}

use cranos_runtime::scheduler::{FrameClock, PERIOD_NS as P};

#[test]
fn one_presentation_covers_only_one_overdue_slot() {
    let mut clock = FrameClock::default();
    assert!(!clock.ready(0));
    clock.publish(1, 0, true);
    clock.present(1, 0);
    assert!(!clock.ready(P - 1));
    assert!(clock.ready(P));
    clock.publish(2, P, true);
    clock.present(2, P + 10);
    clock.publish(3, 2 * P, true);
    clock.present(3, 5 * P + 10);
    assert_eq!(
        (clock.presented, clock.missed, clock.max_gap_ns),
        (3, 3, 4 * P)
    );
    assert!(!clock.ready(6 * P - 1));
    assert!(clock.ready(6 * P));
}

#[test]
fn only_the_current_draw_counts_and_idle_time_is_free() {
    let mut clock = FrameClock::default();
    clock.publish(1, 0, true);
    clock.publish(2, 10, true);
    clock.present(1, 11);
    assert_eq!((clock.presented, clock.replaced), (0, 1));
    clock.present(2, 12);
    clock.present(2, P);
    assert!(clock.ready(P));
    clock.publish(3, P, false);
    clock.present(3, P + 10);
    assert!(!clock.ready(u64::MAX));
    clock.publish(4, 50 * P, true);
    clock.present(4, 50 * P);
    assert_eq!((clock.presented, clock.missed, clock.max_gap_ns), (3, 0, 0));
}
