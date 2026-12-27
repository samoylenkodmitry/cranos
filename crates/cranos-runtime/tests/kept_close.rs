use cranos_runtime::kept_close::{ASK_NS, Guest, KeptClose, Refusals, Step, TRY_NS, WAKE_NS};

fn woken() -> KeptClose {
    let mut close = KeptClose::new(0);
    assert_eq!(close.update(1, |_| panic!("no guest runs")), Step::Wake);
    close.woke(2, 7);
    close
}

#[test]
fn a_program_gets_its_request_after_its_first_window() {
    let mut close = woken();
    assert_eq!(close.update(3, |id| if id == 7 { Guest::Starting } else { Guest::Gone }), Step::Wait);
    assert_eq!(close.waking(), Some(7));
    assert_eq!(close.update(WAKE_NS - 1, |_| Guest::Starting), Step::Wait);
    assert_eq!(close.update(WAKE_NS, |_| Guest::Open), Step::Ask(7));
    assert_eq!(close.update(WAKE_NS + 1, |_| Guest::Open), Step::Wait);
    assert_eq!(close.update(WAKE_NS + 2, |_| Guest::Gone), Step::Done);
}

#[test]
fn a_program_with_a_question_stays() {
    let mut close = woken();
    assert_eq!(close.update(3, |_| Guest::Open), Step::Ask(7));
    assert_eq!(close.waking(), None);
    assert_eq!(close.update(2 + ASK_NS, |_| Guest::Open), Step::Wait);
    assert_eq!(close.update(3 + ASK_NS, |_| Guest::Open), Step::Done);
}

#[test]
fn a_program_without_a_window_gets_no_request() {
    for seen in [Guest::Starting, Guest::Gone] {
        assert_eq!(woken().update(2 + WAKE_NS, |_| seen), Step::Done, "{seen:?}");
    }
    assert_eq!(woken().update(3, |_| Guest::Gone), Step::Done);
}

#[test]
fn a_program_without_a_place_for_its_guest_sleeps_on() {
    let mut close = KeptClose::new(0);
    assert_eq!(close.update(WAKE_NS - 1, |_| Guest::Gone), Step::Wake);
    assert_eq!(close.update(WAKE_NS, |_| Guest::Gone), Step::Done);
}

#[test]
fn a_refused_wake_holds_no_other_program() {
    let mut refusals = Refusals::new();
    assert!(refusals.may_try(0, "a"));
    assert!(refusals.refused(1, "a", "no place"));
    assert!(!refusals.may_try(TRY_NS, "a"));
    assert!(refusals.may_try(TRY_NS, "b"));
    assert!(refusals.may_try(1 + TRY_NS, "a"));
}

#[test]
fn the_log_gets_each_reason_of_a_refused_wake_once() {
    let mut refusals = Refusals::new();
    assert!(refusals.refused(0, "a", "no place"));
    assert!(!refusals.refused(TRY_NS, "a", "no place"));
    assert!(!refusals.may_try(2 * TRY_NS - 1, "a"));
    assert!(refusals.refused(2 * TRY_NS, "a", "no file"));
    assert!(refusals.refused(2 * TRY_NS, "b", "no file"));
    refusals.forget("a");
    assert!(refusals.may_try(2 * TRY_NS, "a"));
    assert!(!refusals.may_try(2 * TRY_NS, "b"));
    refusals.clear();
    assert!(refusals.may_try(2 * TRY_NS, "b"));
}
