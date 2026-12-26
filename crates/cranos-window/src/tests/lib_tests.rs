use super::*;
#[test]
fn keyboard_preserves_layout_and_release() {
    for event in [
        KeyEvent::key_down(Key::Unknown, "Ж"),
        KeyEvent::key_down(Key::Unknown, "📓"),
        KeyEvent::key_up(Key::Enter),
        KeyEvent::key_down_with_modifiers(Key::A, "A", Modifiers::SHIFT),
        KeyEvent::key_down_with_modifiers(
            Key::C,
            "",
            Modifiers {
                ctrl: true,
                ..Modifiers::NONE
            },
        ),
    ] {
        let (a, b) = encode(&event).unwrap();
        assert_eq!(decode(a, b), Some(event));
    }
}
#[test]
fn invalid_events_are_rejected() {
    assert!(decode(0xd800, 1).is_none());
    assert!(decode(65, 4 << 8).is_none());
    assert!(decode(0, 3 << 8).is_none());
    assert!(decode(65, 0x100001).is_none());
    assert!(encode(&KeyEvent::key_down(Key::A, "abc")).is_none());
}
