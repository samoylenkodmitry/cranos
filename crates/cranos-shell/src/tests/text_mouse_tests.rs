use super::*;

const LINE: Point = Point { x: 0.0, y: 0.0 };

fn at(ms: u64) -> PointerUptime {
    PointerUptime::FrameClock {
        nanos: ms * 1_000_000,
    }
}

// The pointer stands on the left half of the character at a byte.
fn over(byte: usize) -> Spot {
    Spot {
        gap: byte,
        over: byte,
    }
}

fn selected(text: &str, edit: TextEdit) -> (&str, bool) {
    (&text[edit.selection()], edit.cursor() >= edit.mark())
}

#[test]
fn a_drag_selects_in_both_directions() {
    let text = "one two";
    let mut mouse = Presses::default();
    assert_eq!(mouse.drag(text, over(2)), None);
    assert_eq!(
        mouse.press(text, over(4), LINE, at(0), None),
        TextEdit::at(text, 4)
    );
    assert_eq!(
        selected(text, mouse.drag(text, over(6)).unwrap()),
        ("tw", true)
    );
    assert_eq!(
        selected(text, mouse.drag(text, over(1)).unwrap()),
        ("ne ", false)
    );
    assert!(mouse.release() && !mouse.release());
    assert_eq!(mouse.drag(text, over(2)), None);
}

#[test]
fn more_clicks_select_a_word_and_a_line() {
    let text = "one привет  x\nnext";
    let mut mouse = Presses::default();
    mouse.press(text, over(6), LINE, at(0), None);
    assert_eq!(
        selected(text, mouse.press(text, over(6), LINE, at(200), None)),
        ("привет", true)
    );
    // A drag after a double click takes whole words.
    assert_eq!(
        selected(text, mouse.drag(text, over(1)).unwrap()),
        ("one привет", false)
    );
    assert_eq!(
        selected(text, mouse.press(text, over(6), LINE, at(400), None)),
        ("one привет  x", true)
    );
    // A slow click and a click at another place count from one again.
    assert_eq!(
        mouse.press(text, over(6), LINE, at(1000), None),
        TextEdit::at(text, 6)
    );
    let far = Point { x: 90.0, y: 0.0 };
    assert_eq!(
        mouse.press(text, over(2), far, at(1100), None),
        TextEdit::at(text, 2)
    );
}

#[test]
fn a_double_click_takes_the_character_under_the_pointer() {
    let double = |text: &'static str, spot: Spot| {
        let mut mouse = Presses::default();
        mouse.press(text, spot, LINE, at(0), None);
        let edit = mouse.press(text, spot, LINE, at(10), None);
        selected(text, edit).0
    };
    // The right half of the last letter of a word.
    assert_eq!(double("(one) two", Spot { gap: 4, over: 3 }), "one");
    assert_eq!(double("a == b", over(3)), "==");
    assert_eq!(double("a   b", over(2)), "   ");
    assert_eq!(double("•••", over(3)), "•••");
    assert_eq!(double("a\nb", over(1)), "a");
    assert_eq!(double("", over(0)), "");
}

#[test]
fn shift_moves_the_end_of_the_selection() {
    let text = "one two three";
    let mut mouse = Presses::default();
    let start = TextEdit::selecting(text, 4..7);
    assert_eq!(
        selected(text, mouse.press(text, over(13), LINE, at(0), Some(start))),
        ("two three", true)
    );
    assert_eq!(
        selected(text, mouse.press(text, over(0), LINE, at(10), Some(start))),
        ("one ", false)
    );
}

#[test]
fn a_long_line_moves_only_when_it_must() {
    let first =
        |text, first, cursor| first_visible(text, first, cursor, |part| part.chars().count() <= 5);
    assert_eq!(first("", 0, 0), 0);
    assert_eq!(first("abc", 2, 3), 0);
    // The cursor goes to the end, and a click in the visible part moves nothing.
    assert_eq!(first("0123456789", 0, 10), 5);
    assert_eq!(first("0123456789", 5, 7), 5);
    assert_eq!(first("0123456789", 5, 5), 5);
    assert_eq!(first("0123456789", 5, 3), 3);
    assert_eq!(first("0123456789", 3, 9), 4);
    // A shorter text fills the field again.
    assert_eq!(first("0123456", 5, 7), 2);
    assert_eq!(first("жжжжжжж", 0, 14), 4);
}

#[test]
fn a_page_shows_the_line_of_the_cursor() {
    assert_eq!(reveal(100.0, 50.0, 110.0, 130.0), 100.0);
    assert_eq!(reveal(100.0, 50.0, 80.0, 100.0), 80.0);
    assert_eq!(reveal(100.0, 50.0, 140.0, 160.0), 110.0);
    assert_eq!(reveal(100.0, 50.0, 140.0, 240.0), 140.0);
}
