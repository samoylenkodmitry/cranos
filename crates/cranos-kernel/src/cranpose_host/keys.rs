//! KeyCode-to-Cranpose `Key` and `KeyEvent` translation helpers.

use alloc::string::String;

use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{CranposeAsciiKey, map_cranpose_char_key};
use cranos_ui_host::shell_model::should_suppress_key_text;
use cranpose_ui::{Key, KeyEvent, KeyEventType, Modifiers};

use crate::input::KeyCode;

/// Translates a bare-metal CranOS [`KeyCode`] into a Cranpose [`Key`] for both window input
/// and global `cranpose::menu_host::dispatch_shortcut` matching.
pub fn keycode_to_cranpose_key(key: KeyCode) -> Option<Key> {
    Some(match key {
        KeyCode::Char(c) => match map_cranpose_char_key(c) {
            CranposeAsciiKey::Unknown => Key::Unknown,
            CranposeAsciiKey::Spacebar => Key::Spacebar,
            CranposeAsciiKey::A => Key::A,
            CranposeAsciiKey::B => Key::B,
            CranposeAsciiKey::C => Key::C,
            CranposeAsciiKey::D => Key::D,
            CranposeAsciiKey::E => Key::E,
            CranposeAsciiKey::F => Key::F,
            CranposeAsciiKey::G => Key::G,
            CranposeAsciiKey::H => Key::H,
            CranposeAsciiKey::I => Key::I,
            CranposeAsciiKey::J => Key::J,
            CranposeAsciiKey::K => Key::K,
            CranposeAsciiKey::L => Key::L,
            CranposeAsciiKey::M => Key::M,
            CranposeAsciiKey::N => Key::N,
            CranposeAsciiKey::O => Key::O,
            CranposeAsciiKey::P => Key::P,
            CranposeAsciiKey::Q => Key::Q,
            CranposeAsciiKey::R => Key::R,
            CranposeAsciiKey::S => Key::S,
            CranposeAsciiKey::T => Key::T,
            CranposeAsciiKey::U => Key::U,
            CranposeAsciiKey::V => Key::V,
            CranposeAsciiKey::W => Key::W,
            CranposeAsciiKey::X => Key::X,
            CranposeAsciiKey::Y => Key::Y,
            CranposeAsciiKey::Z => Key::Z,
            CranposeAsciiKey::Zero => Key::Zero,
            CranposeAsciiKey::One => Key::One,
            CranposeAsciiKey::Two => Key::Two,
            CranposeAsciiKey::Three => Key::Three,
            CranposeAsciiKey::Four => Key::Four,
            CranposeAsciiKey::Five => Key::Five,
            CranposeAsciiKey::Six => Key::Six,
            CranposeAsciiKey::Seven => Key::Seven,
            CranposeAsciiKey::Eight => Key::Eight,
            CranposeAsciiKey::Nine => Key::Nine,
            CranposeAsciiKey::Comma => Key::Comma,
            CranposeAsciiKey::Period => Key::Period,
            CranposeAsciiKey::Slash => Key::Slash,
            CranposeAsciiKey::Minus => Key::Minus,
            CranposeAsciiKey::Equals => Key::Equals,
        },
        KeyCode::Enter => Key::Enter,
        KeyCode::Backspace => Key::Backspace,
        KeyCode::Delete => Key::Delete,
        KeyCode::Tab => Key::Tab,
        KeyCode::Escape => Key::Escape,
        KeyCode::Left => Key::DirectionLeft,
        KeyCode::Right => Key::DirectionRight,
        KeyCode::Up => Key::DirectionUp,
        KeyCode::Down => Key::DirectionDown,
        KeyCode::Home => Key::MoveHome,
        KeyCode::End => Key::MoveEnd,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::F1 => Key::F1,
        KeyCode::F2 => Key::F2,
        KeyCode::F3 => Key::F3,
        KeyCode::F4 => Key::F4,
        KeyCode::F5 => Key::F5,
        KeyCode::F6 => Key::F6,
        KeyCode::F7 => Key::F7,
        KeyCode::F8 => Key::F8,
        KeyCode::F9 => Key::F9,
        KeyCode::F10 => Key::F10,
        KeyCode::F11 => Key::F11,
        KeyCode::F12 => Key::F12,
        KeyCode::F13 => Key::F13,
        KeyCode::PrintScreen => Key::PrintScreen,
        KeyCode::Other => return None,
    })
}

pub(super) fn build_key_event(
    key: KeyCode,
    shortcut: KeyCode,
    mods: Modifiers,
    event_type: KeyEventType,
) -> Option<KeyEvent> {
    let suppress_text = should_suppress_key_text(
        event_type == KeyEventType::KeyUp,
        mods.ctrl,
        mods.alt,
        mods.meta,
    );
    let ckey = keycode_to_cranpose_key(shortcut)?;
    let text = match key {
        KeyCode::Char(c) if !suppress_text => {
            let mut buf = [0u8; 4];
            String::from(c.encode_utf8(&mut buf))
        }
        _ => String::new(),
    };
    Some(KeyEvent::new(ckey, text, mods, event_type))
}
