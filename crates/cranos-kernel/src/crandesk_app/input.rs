use alloc::string::String;

use cranos_runtime::crandesk_wire::{InputAction, MouseButton, WireKey};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::crandesk_input_modifiers;
use cranpose_foundation::PointerButton;
use cranpose_ui::{Key, KeyEvent};

use super::state::queue_input;

pub(super) fn map_mouse_button(btn: PointerButton) -> MouseButton {
    match btn {
        PointerButton::Primary => MouseButton::Left,
        PointerButton::Secondary => MouseButton::Right,
        PointerButton::Middle => MouseButton::Middle,
        PointerButton::Back => MouseButton::Back,
        PointerButton::Forward => MouseButton::Forward,
    }
}

fn map_key(key: Key) -> Option<WireKey> {
    match key {
        Key::A => Some(WireKey::Char(b'a')),
        Key::B => Some(WireKey::Char(b'b')),
        Key::C => Some(WireKey::Char(b'c')),
        Key::D => Some(WireKey::Char(b'd')),
        Key::E => Some(WireKey::Char(b'e')),
        Key::F => Some(WireKey::Char(b'f')),
        Key::G => Some(WireKey::Char(b'g')),
        Key::H => Some(WireKey::Char(b'h')),
        Key::I => Some(WireKey::Char(b'i')),
        Key::J => Some(WireKey::Char(b'j')),
        Key::K => Some(WireKey::Char(b'k')),
        Key::L => Some(WireKey::Char(b'l')),
        Key::M => Some(WireKey::Char(b'm')),
        Key::N => Some(WireKey::Char(b'n')),
        Key::O => Some(WireKey::Char(b'o')),
        Key::P => Some(WireKey::Char(b'p')),
        Key::Q => Some(WireKey::Char(b'q')),
        Key::R => Some(WireKey::Char(b'r')),
        Key::S => Some(WireKey::Char(b's')),
        Key::T => Some(WireKey::Char(b't')),
        Key::U => Some(WireKey::Char(b'u')),
        Key::V => Some(WireKey::Char(b'v')),
        Key::W => Some(WireKey::Char(b'w')),
        Key::X => Some(WireKey::Char(b'x')),
        Key::Y => Some(WireKey::Char(b'y')),
        Key::Z => Some(WireKey::Char(b'z')),
        Key::One => Some(WireKey::Char(b'1')),
        Key::Two => Some(WireKey::Char(b'2')),
        Key::Three => Some(WireKey::Char(b'3')),
        Key::Four => Some(WireKey::Char(b'4')),
        Key::Five => Some(WireKey::Char(b'5')),
        Key::Six => Some(WireKey::Char(b'6')),
        Key::Seven => Some(WireKey::Char(b'7')),
        Key::Eight => Some(WireKey::Char(b'8')),
        Key::Nine => Some(WireKey::Char(b'9')),
        Key::Zero => Some(WireKey::Char(b'0')),
        Key::Enter => Some(WireKey::Enter),
        Key::Escape => Some(WireKey::Escape),
        Key::Backspace => Some(WireKey::Backspace),
        Key::Tab => Some(WireKey::Tab),
        Key::Spacebar => Some(WireKey::Space),
        Key::Delete => Some(WireKey::Delete),
        Key::MoveHome => Some(WireKey::Home),
        Key::MoveEnd => Some(WireKey::End),
        Key::PageUp => Some(WireKey::PageUp),
        Key::PageDown => Some(WireKey::PageDown),
        Key::DirectionLeft => Some(WireKey::Left),
        Key::DirectionRight => Some(WireKey::Right),
        Key::DirectionUp => Some(WireKey::Up),
        Key::DirectionDown => Some(WireKey::Down),
        _ => None,
    }
}

pub(super) fn forward_key_event(ev: &KeyEvent) -> bool {
    let m = ev.modifiers();
    let mods = crandesk_input_modifiers(m.shift, m.ctrl, m.alt, m.meta);
    let pressed = ev.is_key_down();
    let text = ev.text();
    let mapped = map_key(ev.key());
    if pressed && !text.is_empty() && !m.ctrl && !m.alt && !m.meta {
        let mut chars = text.chars();
        if let Some(ch) = chars.next()
            && chars.next().is_none()
            && !ch.is_control()
        {
            if ch.is_ascii()
                && let Some(wk) = mapped
            {
                queue_input(
                    InputAction::Key {
                        key: wk,
                        pressed: true,
                        modifiers: mods,
                    },
                    true,
                );
                return true;
            }
            queue_input(
                InputAction::Text {
                    text: String::from(text),
                },
                true,
            );
            return true;
        }
    }
    if let Some(wk) = mapped {
        queue_input(
            InputAction::Key {
                key: wk,
                pressed,
                modifiers: mods,
            },
            true,
        );
        return true;
    }
    false
}
