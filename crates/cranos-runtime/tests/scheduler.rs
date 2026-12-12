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
