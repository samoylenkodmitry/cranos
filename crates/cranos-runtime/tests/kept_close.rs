use cranos_runtime::kept_close::{ASK_NS, Guest, KeptClose, Step, WAKE_NS};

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
