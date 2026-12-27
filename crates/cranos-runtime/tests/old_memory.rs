use cranos_runtime::old_memory::{Act, Answer, Kept, Next, OldMemory, Question, Start, names};

fn kept(name: &str) -> Kept {
    Kept {
        name: name.into(),
        label: Some(name.to_uppercase()),
        has_password: true,
        has_files: true,
    }
}

fn start(name: &str) -> Start {
    Start {
        name: name.into(),
        program: format!("container/{name}"),
    }
}

fn asked(next: Option<Next>) -> Question {
    match next {
        Some(Next::Ask(question)) => question,
        other => panic!("no question: {other:?}"),
    }
}

#[test]
fn one_question_comes_for_all_programs() {
    let all = || vec![kept("notes"), kept("safe")];
    let mut desktop = OldMemory::new();
    assert_eq!(desktop.next(Vec::new()), None);
    let question = asked(desktop.next(all()));
    assert_eq!((&question.programs, &question.starts), (&all(), &vec![]));
    assert!(question.has_password() && !question.is_second);
    // Another menu closed it before the person could read it.
    assert_eq!(asked(desktop.next(all())), question);
    // No answer means "Later". It stays so until the next start of the computer.
    desktop.was_seen();
    assert!(!desktop.is_due() && desktop.next(all()).is_none());
    assert!(OldMemory::new().is_due());
    assert_eq!(asked(OldMemory::new().next(all())), question);
}

#[test]
fn the_start_of_a_program_brings_its_own_question() {
    let all = || vec![kept("notes"), kept("safe")];
    let mut desktop = OldMemory::new();
    // The first question can already have a start behind it.
    desktop.start_waits(start("safe"));
    let question = asked(desktop.next(all()));
    assert_eq!(
        (question.programs.len(), question.starts.clone()),
        (2, vec![start("safe")])
    );
    desktop.was_seen();
    // The person closed the question, so the program stays closed.
    assert_eq!(desktop.next(all()), None);
    desktop.start_waits(start("safe"));
    let question = asked(desktop.next(all()));
    assert_eq!(
        (&question.programs, question.delete_button()),
        (&vec![kept("safe")], "Start New…")
    );
    // The key came in the meantime.
    desktop.start_waits(start("safe"));
    assert_eq!(
        desktop.next(vec![kept("notes")]),
        Some(Next::Start(vec!["container/safe".into()]))
    );
    assert_eq!(desktop.next(vec![kept("notes")]), None);
}

#[test]
fn a_program_starts_after_the_right_password_and_stays_closed_after_no_password() {
    for is_right in [true, false] {
        let mut desktop = OldMemory::new();
        desktop.start_waits(start("notes"));
        let question = asked(desktop.next(vec![kept("notes")]));
        assert_eq!(
            desktop.answer(question, Answer::TypePassword, |_| true),
            Act::ShowPassword
        );
        assert!(desktop.is_due());
        let left = if is_right {
            vec![]
        } else {
            vec![kept("notes")]
        };
        assert_eq!(
            desktop.next(left.clone()),
            is_right.then(|| Next::Start(vec!["container/notes".into()]))
        );
        assert!(!desktop.is_due() && desktop.next(left).is_none());
    }
}

#[test]
fn all_programs_that_wait_start_after_the_answer() {
    let all = || vec![kept("notes"), kept("safe"), kept("other")];
    let both = || vec!["container/safe".to_string(), "container/notes".into()];
    for answer in [Answer::TypePassword, Answer::Sure] {
        let mut desktop = OldMemory::new();
        desktop.start_waits(start("safe"));
        let mut question = asked(desktop.next(all()));
        assert!(!desktop.join(&mut question));
        desktop.start_waits(start("notes"));
        desktop.start_waits(start("notes"));
        assert!(desktop.join(&mut question) && !desktop.join(&mut question));
        // "Later" leaves both closed and brings no other question.
        let mut later = desktop;
        later.was_seen();
        assert!(!later.is_due() && later.next(all()).is_none());
        let started = match later.answer(question, answer, |_| true) {
            Act::ShowPassword => match later.next(vec![kept("other")]) {
                Some(Next::Start(programs)) => programs,
                next => panic!("nothing starts: {next:?}"),
            },
            Act::Delete { starts, .. } => starts,
            Act::Ask(question) => panic!("one more question: {question:?}"),
        };
        assert_eq!(started, both(), "{answer:?}");
        assert!(!later.is_due());
    }
}

#[test]
fn only_programs_with_a_key_start_after_a_password() {
    let mut desktop = OldMemory::new();
    ["notes", "safe"]
        .into_iter()
        .for_each(|name| desktop.start_waits(start(name)));
    let question = asked(desktop.next(vec![kept("notes"), kept("safe")]));
    assert_eq!(
        desktop.answer(question, Answer::TypePassword, |_| true),
        Act::ShowPassword
    );
    assert_eq!(
        desktop.next(vec![kept("safe")]),
        Some(Next::Start(vec!["container/notes".into()]))
    );
    assert!(!desktop.is_due() && desktop.next(vec![kept("safe")]).is_none());
}

#[test]
fn nothing_goes_away_without_a_second_question() {
    let mut desktop = OldMemory::new();
    desktop.start_waits(start("safe"));
    let question = asked(desktop.next(vec![kept("notes"), kept("safe")]));
    let Act::Ask(second) = desktop.answer(question.clone(), Answer::Delete, |_| true) else {
        panic!("no second question")
    };
    assert!(
        second.is_second
            && second
                .title()
                .starts_with("Delete the saved memory of NOTES and SAFE?")
    );
    // The person closes the second question.
    assert_eq!(desktop.next(question.programs.clone()), None);
    assert_eq!(
        desktop.answer(second.clone(), Answer::Sure, |_| true),
        Act::Delete {
            names: vec!["notes".into(), "safe".into()],
            starts: vec!["container/safe".into()]
        }
    );
    // A key came while the question was open, so this memory stays.
    assert_eq!(
        desktop.answer(second, Answer::Sure, |name| name != "safe"),
        Act::Delete {
            names: vec!["notes".into()],
            starts: vec!["container/safe".into()]
        }
    );
}

#[test]
fn the_text_names_the_programs_and_what_can_help() {
    let gone = |name| Kept {
        has_password: false,
        ..kept(name)
    };
    let unknown = || Kept {
        label: None,
        ..kept("x")
    };
    assert_eq!(names([kept("a")].iter()), "A");
    assert_eq!(
        names([kept("a"), unknown(), kept("b")].iter()),
        "A, B and a program that CranOS does not know"
    );
    assert_eq!(
        names([unknown(), unknown()].iter()),
        "2 programs that CranOS does not know"
    );
    let many: Vec<Kept> = ["a", "b", "c", "d", "e"].map(kept).into();
    assert_eq!(names(many.iter()), "A, B, C, D and 1 more program");

    let question = Question::about_all(vec![kept("a"), gone("b")]);
    assert_eq!(
        question.title(),
        "CranOS cannot open the saved memory of A and B"
    );
    assert!(
        question
            .text()
            .contains("password that this computer had before. The key for B is gone")
    );
    let question = Question::about_all(vec![gone("b")]);
    assert!(!question.has_password() && question.text().contains("STORE.KEY"));

    let second = |programs| {
        Question {
            is_second: true,
            ..Question::about_all(programs)
        }
        .text()
    };
    assert_eq!(
        second(vec![kept("a")]),
        "Nobody can bring this memory back. The program starts new. Its files stay."
    );
    let no_home = Kept {
        has_files: false,
        ..kept("a")
    };
    assert_eq!(
        second(vec![no_home.clone()]),
        "Nobody can bring this memory back. The program starts new."
    );
    assert!(second(vec![kept("b"), no_home]).ends_with("The files in the homes stay."));
}
