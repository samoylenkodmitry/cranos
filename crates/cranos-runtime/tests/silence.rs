use cranos_runtime::session_end::PASS_NS;
use cranos_runtime::silence::{ANSWER_NS, Next, Questions, RETURN_NS, Seen, Sight, Why, view};

struct Desk {
    questions: Questions<u8>,
    now: u64,
}

impl Desk {
    fn new() -> Self {
        Self {
            questions: Questions::new(),
            now: 0,
        }
    }

    fn pass(&mut self, seen: Seen) -> Vec<(u8, Next)> {
        self.now += PASS_NS;
        self.questions.update(self.now, |_| seen)
    }

    fn silent(&self) -> Vec<(u8, Why)> {
        self.questions.silent().collect()
    }

    fn wait(&mut self, seen: Seen) {
        for _ in 0..=ANSWER_NS / PASS_NS {
            assert_eq!(self.pass(seen), []);
        }
    }
}

#[test]
fn a_program_that_answers_closes_at_once() {
    let mut desk = Desk::new();
    desk.questions.ask(1, Why::Close);
    // The answer to an older question says nothing about now.
    assert_eq!(desk.pass(Seen::Answered), [(1, Next::Ask)]);
    assert_eq!(desk.pass(Seen::Silent), []);
    assert!(desk.questions.closes(1) && desk.silent().is_empty());
    assert_eq!(desk.pass(Seen::Answered), [(1, Next::Close)]);
    assert!(!desk.questions.closes(1));
}

#[test]
fn a_silent_program_waits_for_the_person() {
    let mut desk = Desk::new();
    desk.questions.ask(1, Why::Close);
    assert_eq!(desk.pass(Seen::Silent), [(1, Next::Ask)]);
    assert_eq!(
        desk.questions.decide(1),
        None,
        "the person has seen no panel yet"
    );
    desk.wait(Seen::Silent);
    // A second click on the red button asks nothing again.
    desk.questions.ask(1, Why::Close);
    assert_eq!(desk.pass(Seen::Silent), []);
    assert_eq!(desk.silent(), [(1, Why::Close)]);
    assert_eq!(desk.questions.decide(1), Some(Why::Close));
    assert_eq!((desk.silent(), desk.questions.closes(1)), (vec![], false));
}

#[test]
fn a_late_answer_takes_the_panel_away() {
    let mut desk = Desk::new();
    desk.questions.ask(1, Why::Close);
    desk.pass(Seen::Silent);
    desk.wait(Seen::Silent);
    assert_eq!(desk.pass(Seen::Answered), [(1, Next::Close)]);
    assert_eq!(desk.silent(), []);
}

#[test]
fn a_program_from_its_memory_answers_before_the_person_works_with_it() {
    let mut desk = Desk::new();
    desk.questions.ask(1, Why::Start);
    // The windows come back after the display program.
    desk.wait(Seen::NoWindow);
    assert_eq!(desk.pass(Seen::Silent), [(1, Next::Ask)]);
    // A window that goes away for a moment takes the question with it, and the next one gets it again.
    assert_eq!(desk.pass(Seen::NoWindow), []);
    assert_eq!(desk.pass(Seen::Silent), [(1, Next::Ask)]);
    desk.wait(Seen::Silent);
    assert_eq!(desk.silent(), [(1, Why::Start)]);
    // A close takes over the question. Its time goes on.
    desk.questions.ask(1, Why::Close);
    assert_eq!(desk.silent(), [(1, Why::Close)]);

    desk.questions.ask(2, Why::Start);
    desk.questions.decide(1);
    assert_eq!(desk.pass(Seen::Silent), [(2, Next::Ask)]);
    assert_eq!(
        desk.pass(Seen::Answered),
        [],
        "nothing closes after a start"
    );
    desk.wait(Seen::Silent);
    assert_eq!(desk.silent(), []);
}

#[test]
fn a_guest_without_a_window_and_a_guest_that_ended_keep_no_question() {
    let mut desk = Desk::new();
    desk.questions.ask(1, Why::Close);
    assert_eq!(desk.pass(Seen::NoWindow), [(1, Next::Close)]);
    desk.questions.ask(1, Why::Close);
    desk.pass(Seen::Silent);
    desk.wait(Seen::Silent);
    assert_eq!(desk.pass(Seen::Gone), []);
    assert_eq!(desk.silent(), []);
}

#[test]
fn a_guest_that_has_closed_its_windows_keeps_no_memory() {
    let closed = Sight {
        counted: true,
        open: false,
        drew: true,
        back_ns: None,
    };
    assert!(closed.is_empty());
    assert!(
        !Sight {
            open: true,
            ..closed
        }
        .is_empty()
    );
    // An older display program does not know the number of its windows.
    assert!(
        !Sight {
            counted: false,
            ..closed
        }
        .is_empty()
    );
    assert!(
        !Sight {
            drew: false,
            ..closed
        }
        .is_empty(),
        "the first window can still come"
    );
}

#[test]
fn an_empty_guest_from_its_memory_does_not_come_back_again() {
    let back = |back_ns| Sight {
        counted: true,
        open: false,
        drew: false,
        back_ns: Some(back_ns),
    };
    assert!(back(RETURN_NS).is_empty());
    assert!(
        !back(RETURN_NS - 1).is_empty(),
        "its windows can still come back"
    );
    assert!(
        !Sight {
            drew: true,
            ..back(0)
        }
        .is_empty(),
        "the picture of the screen comes before the windows"
    );
}

#[test]
fn a_desktop_that_stood_still_blames_no_program() {
    let mut desk = Desk::new();
    desk.questions.ask(1, Why::Close);
    desk.pass(Seen::Silent);
    desk.now += 10 * ANSWER_NS;
    desk.pass(Seen::Silent);
    assert_eq!(desk.silent(), []);
}

#[test]
fn the_panel_names_both_ways() {
    let close = view("Notes".into(), Why::Close);
    assert!(
        close.title == "Notes" && close.lines[0].starts_with("It does not answer."),
        "{close:?}"
    );
    assert_eq!((close.cancel, close.anyway), (Some("Wait"), Some("End")));
    assert_eq!(view("Notes".into(), Why::Start).anyway, Some("Start New"));
}
