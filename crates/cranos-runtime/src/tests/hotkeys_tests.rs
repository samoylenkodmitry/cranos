use super::*;

#[test]
fn hotkey_chord_and_binding_round_trip() {
    let chord = HotkeyChord::parse("Ctrl+Shift+PrintScreen").unwrap();
    assert_eq!(chord.encode().unwrap(), "ctrl+shift+printscreen");
    assert_eq!(chord.display_label(), "Ctrl+Shift+PrintScreen");

    let binding = HotkeyBinding {
        id: String::from("my_shot"),
        chord,
        action: HotkeyAction::LaunchApp(String::from("linux:desktop/cranshot")),
        intercept_in_guest: true,
    };
    let encoded = binding.encode_value().unwrap();
    let decoded = HotkeyBinding::decode_entry("my_shot", &encoded).unwrap();
    assert_eq!(decoded, binding);
}

#[test]
fn default_hotkeys_include_printscreen_screenshot() {
    let defs = default_hotkeys();
    assert!(defs.iter().any(|b| {
        b.chord.key == "printscreen" && b.action == HotkeyAction::Screenshot && b.intercept_in_guest
    }));
}
