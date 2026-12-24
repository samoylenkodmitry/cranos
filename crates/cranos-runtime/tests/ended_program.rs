use cranos_runtime::ended_program::{End, Notice, Panels, is_clean};

#[test]
fn a_wish_of_the_person_gives_no_message() {
    for shown in [false, true] {
        assert_eq!(End { shown, wanted: true }.notice(), Notice::None);
    }
}

#[test]
fn only_a_program_without_a_window_could_not_start() {
    assert_eq!(End { shown: false, wanted: false }.notice(), Notice::CouldNotStart);
    assert_eq!(End { shown: true, wanted: false }.notice(), Notice::Ended);
}

#[test]
fn the_request_to_end_is_no_crash() {
    for code in [0, 130, 143] {
        assert!(is_clean(code), "{code}");
    }
    for code in [1, 13, 14, 134, 137, 139, -1] {
        assert!(!is_clean(code), "{code}");
    }
}

#[test]
fn a_panel_stays_until_the_person_closes_it() {
    let mut panels = Panels::new();
    panels.add("Editor".into(), Some(3), None);
    panels.add("Browser".into(), None, None);
    let ids: Vec<u64> = panels.iter().map(|panel| panel.id).collect();
    assert_eq!(ids.len(), 2);

    let editor = panels.take(ids[0]).unwrap();
    assert_eq!((editor.name.as_str(), editor.program), ("Editor", Some(3)));
    assert!(panels.take(ids[0]).is_none(), "a second click does nothing");
    assert_eq!(panels.iter().count(), 1);
}

#[test]
fn a_program_has_one_panel() {
    let mut panels = Panels::new();
    panels.add("Editor".into(), Some(3), None);
    let old = panels.iter().next().unwrap().id;
    panels.add("Editor".into(), Some(3), None);
    assert_eq!(panels.iter().count(), 1);
    // A click on the old panel must not act on the new end.
    assert!(panels.take(old).is_none());

    // Two images can have a program with the same name.
    panels.add("Editor".into(), Some(4), None);
    assert_eq!(panels.iter().count(), 2);
}

#[test]
fn the_oldest_panel_leaves_first() {
    let mut panels = Panels::new();
    for number in 0..6 {
        panels.add(format!("Program {number}"), Some(number), None);
    }
    let left: Vec<_> = panels.iter().filter_map(|panel| panel.program).collect();
    assert_eq!(left, [2, 3, 4, 5]);
}

#[test]
fn a_closed_home_keeps_its_reason() {
    let mut panels = Panels::new();
    panels.add("Editor".into(), Some(3), None);
    panels.add("Editor".into(), Some(3), Some("Windows sleeps.".into()));
    let panel = panels.iter().next().unwrap().clone();
    assert_eq!((panels.iter().count(), panel.closed_home.as_deref()), (1, Some("Windows sleeps.")));
}
