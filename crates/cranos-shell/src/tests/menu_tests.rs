use super::*;

#[test]
fn the_height_counts_every_line() {
    let items = [
        MenuItem::Title("Windows".into()),
        Command::new("Minimize", || {}).into(),
        MenuItem::Separator,
        Command::new("Zoom", || {}).checked(true).into(),
    ];
    assert_eq!(
        menu_height(&items),
        3.0 * metric::CONTROL_H + SEPARATOR_H + 2.0 * PAD
    );
    assert!(!items[1].marked() && items[3].marked());
}

#[test]
fn a_note_gets_the_lines_that_it_needs() {
    let of = |text: &str, room| split_lines(text, room, |line| line.len() as f32);
    assert_eq!(of("Read only.", 20.0), ["Read only."]);
    assert_eq!(
        of("Start Windows and shut it down completely", 14.0),
        ["Start Windows", "and shut it", "down", "completely"]
    );
    assert_eq!(of("unbreakable word", 5.0), ["unbreakable", "word"]);
    assert!(of("", 5.0).is_empty());
}
