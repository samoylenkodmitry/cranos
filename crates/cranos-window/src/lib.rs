//! Encode the physical key separately from the text produced by the layout.
//! Each message has two 24-bit fields. The wire identifiers follow the USB
//! keyboard usage page. No Cranpose enum discriminant crosses the boundary.
#![forbid(unsafe_code)]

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

const MAX_USAGE: usize = 82;

const USAGE_TO_KEY: [Option<Key>; MAX_USAGE + 1] = {
    let mut lut = [None; MAX_USAGE + 1];
    let mut i = 0;
    while i < KEYS.len() {
        let (code, key) = KEYS[i];
        lut[code as usize] = Some(key);
        i += 1;
    }
    lut
};

#[inline]
fn usage_code(key: Key) -> u8 {
    match key {
        Key::A => 4,
        Key::B => 5,
        Key::C => 6,
        Key::D => 7,
        Key::E => 8,
        Key::F => 9,
        Key::G => 10,
        Key::H => 11,
        Key::I => 12,
        Key::J => 13,
        Key::K => 14,
        Key::L => 15,
        Key::M => 16,
        Key::N => 17,
        Key::O => 18,
        Key::P => 19,
        Key::Q => 20,
        Key::R => 21,
        Key::S => 22,
        Key::T => 23,
        Key::U => 24,
        Key::V => 25,
        Key::W => 26,
        Key::X => 27,
        Key::Y => 28,
        Key::Z => 29,
        Key::One => 30,
        Key::Two => 31,
        Key::Three => 32,
        Key::Four => 33,
        Key::Five => 34,
        Key::Six => 35,
        Key::Seven => 36,
        Key::Eight => 37,
        Key::Nine => 38,
        Key::Zero => 39,
        Key::Enter => 40,
        Key::Escape => 41,
        Key::Backspace => 42,
        Key::Tab => 43,
        Key::Spacebar => 44,
        Key::MoveHome => 74,
        Key::PageUp => 75,
        Key::Delete => 76,
        Key::MoveEnd => 77,
        Key::PageDown => 78,
        Key::DirectionRight => 79,
        Key::DirectionLeft => 80,
        Key::DirectionDown => 81,
        Key::DirectionUp => 82,
        _ => 0,
    }
}

/// Encodes a [`KeyEvent`] into the two wire words `(scalar, packed)` using O(1) key lookup.
#[inline]
pub fn encode(event: &KeyEvent) -> Option<(u32, u32)> {
    let code = usage_code(event.key());
    let text = event.text();
    let scalar = match text.len() {
        0 => 0,
        1 => u32::from(text.as_bytes()[0]),
        _ => {
            let mut chars = text.chars();
            let ch = chars.next().map_or(0, |ch| ch as u32);
            if chars.next().is_some() {
                return None;
            }
            ch
        }
    };
    if code == 0 && scalar == 0 {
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

/// Decodes wire key words into structured components with zero heap allocations.
#[inline]
pub fn decode_parts(
    scalar: u32,
    packed: u32,
) -> Option<(Key, Option<char>, Modifiers, KeyEventType)> {
    if packed & !0xff1f != 0 {
        return None;
    }
    let down = packed & 1 != 0;
    let code = (packed >> 8) as u8;
    let key = if code == 0 && scalar != 0 {
        Key::Unknown
    } else {
        USAGE_TO_KEY.get(usize::from(code)).copied().flatten()?
    };
    let ch = if scalar != 0 {
        if !down {
            return None;
        }
        Some(char::from_u32(scalar)?)
    } else {
        None
    };
    let modifiers = Modifiers {
        shift: packed & 2 != 0,
        ctrl: packed & 4 != 0,
        alt: packed & 8 != 0,
        meta: packed & 16 != 0,
    };
    let kind = if down {
        KeyEventType::KeyDown
    } else {
        KeyEventType::KeyUp
    };
    Some((key, ch, modifiers, kind))
}

/// Decodes wire key words `(scalar, packed)` into a reusable `text_out` scratch buffer with
/// zero steady-state heap allocations.
#[inline]
pub fn decode_into(
    scalar: u32,
    packed: u32,
    text_out: &mut String,
) -> Option<(Key, Modifiers, KeyEventType)> {
    let (key, ch, modifiers, kind) = decode_parts(scalar, packed)?;
    text_out.clear();
    if let Some(c) = ch {
        let mut utf8 = [0u8; 4];
        text_out.push_str(c.encode_utf8(&mut utf8));
    }
    Some((key, modifiers, kind))
}

/// Decodes a batch of wire key words into `out` reusing capacity; returns the number of rejected
/// invalid entries.
#[inline]
pub fn decode_parts_batch_into(
    wire: &[(u32, u32)],
    out: &mut Vec<(Key, Option<char>, Modifiers, KeyEventType)>,
) -> usize {
    out.clear();
    let mut rejected = 0usize;
    for &(scalar, packed) in wire {
        if let Some(parts) = decode_parts(scalar, packed) {
            out.push(parts);
        } else {
            rejected += 1;
        }
    }
    rejected
}

/// Decodes wire key words `(scalar, packed)` into a [`KeyEvent`] using an O(1) lookup table.
#[inline]
pub fn decode(scalar: u32, packed: u32) -> Option<KeyEvent> {
    let (key, ch, modifiers, kind) = decode_parts(scalar, packed)?;
    let text = match ch {
        Some(c) => {
            let mut utf8 = [0u8; 4];
            String::from(c.encode_utf8(&mut utf8))
        }
        None => String::new(),
    };
    Some(KeyEvent::new(key, text, modifiers, kind))
}

#[cfg(test)]
#[path = "tests/lib_tests.rs"]
mod tests;
