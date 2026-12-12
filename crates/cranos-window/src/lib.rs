//! Encode the physical key separately from the text produced by the layout.
//! Each message has two 24-bit fields. The wire identifiers follow the USB
//! keyboard usage page. No Cranpose enum discriminant crosses the boundary.
use cranpose_ui::{Key, KeyEvent, KeyEventType, Modifiers};

const KEYS: &[(u8, Key)] = &[
    (4, Key::A),
    (5, Key::B),
    (6, Key::C),
    (7, Key::D),
    (8, Key::E),
    (9, Key::F),
    (10, Key::G),
    (11, Key::H),
    (12, Key::I),
    (13, Key::J),
    (14, Key::K),
    (15, Key::L),
    (16, Key::M),
    (17, Key::N),
    (18, Key::O),
    (19, Key::P),
    (20, Key::Q),
    (21, Key::R),
    (22, Key::S),
    (23, Key::T),
    (24, Key::U),
    (25, Key::V),
    (26, Key::W),
    (27, Key::X),
    (28, Key::Y),
    (29, Key::Z),
    (30, Key::One),
    (31, Key::Two),
    (32, Key::Three),
    (33, Key::Four),
    (34, Key::Five),
    (35, Key::Six),
    (36, Key::Seven),
    (37, Key::Eight),
    (38, Key::Nine),
    (39, Key::Zero),
    (40, Key::Enter),
    (41, Key::Escape),
    (42, Key::Backspace),
    (43, Key::Tab),
    (44, Key::Spacebar),
    (74, Key::MoveHome),
    (75, Key::PageUp),
    (76, Key::Delete),
    (77, Key::MoveEnd),
    (78, Key::PageDown),
    (79, Key::DirectionRight),
    (80, Key::DirectionLeft),
    (81, Key::DirectionDown),
    (82, Key::DirectionUp),
];

pub fn encode(event: &KeyEvent) -> Option<(u32, u32)> {
    let code = KEYS
        .iter()
        .find(|(_, k)| *k == event.key())
        .map_or(0, |p| p.0);
    let mut text = event.text().chars();
    let scalar = text.next().map_or(0, |ch| ch as u32);
    if text.next().is_some() || (code == 0 && scalar == 0) {
        return None;
    }
    let m = event.modifiers();
    let bits = event.is_key_down() as u32
        | ((m.shift as u32) << 1)
        | ((m.ctrl as u32) << 2)
        | ((m.alt as u32) << 3)
        | ((m.meta as u32) << 4);
    Some((scalar, (code as u32) << 8 | bits))
}

pub fn decode(scalar: u32, packed: u32) -> Option<KeyEvent> {
    if packed & !0xff1f != 0 {
        return None;
    }
    let down = packed & 1 != 0;
    let code = (packed >> 8) as u8;
    let key = if code == 0 && scalar != 0 {
        Key::Unknown
    } else {
        KEYS.iter().find(|(c, _)| *c == code)?.1
    };
    let mut text = String::new();
    if scalar != 0 {
        if !down {
            return None;
        }
        text.push(char::from_u32(scalar)?);
    }
    let modifiers = Modifiers {
        shift: packed & 2 != 0,
        ctrl: packed & 4 != 0,
        alt: packed & 8 != 0,
        meta: packed & 16 != 0,
    };
    Some(KeyEvent::new(
        key,
        text,
        modifiers,
        if down {
            KeyEventType::KeyDown
        } else {
            KeyEventType::KeyUp
        },
    ))
}

#[cfg(test)]
mod tests {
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
}
