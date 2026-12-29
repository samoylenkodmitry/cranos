use crate::fb;
use crate::input::{self, InputEvent, KeyCode};

use super::vnc::VncSession;

impl VncSession {
    pub(super) fn handle_key_event(&mut self, down: bool, keysym: u32) {
        if crate::lock_screen::is_shown() {
            return;
        }
        let held = match keysym {
            0xFFE1 | 0xFFE2 => Some(&mut self.shift_down),
            0xFFE3 | 0xFFE4 => Some(&mut self.ctrl_down),
            0xFFE9 | 0xFFEA => Some(&mut self.alt_down),
            _ => None,
        };
        if let Some(held) = held {
            *held = down;
            let (shift, ctrl, alt) = (self.shift_down, self.ctrl_down, self.alt_down);
            input::push(InputEvent::ModifiersChanged {
                shift,
                ctrl,
                alt,
                meta: false,
            });
            return;
        }
        let key = match keysym {
            0x0020..=0x007E => KeyCode::Char((keysym as u8) as char),
            0xFF0D | 0xFF8D => KeyCode::Enter,
            0xFF08 => KeyCode::Backspace,
            0xFFFF => KeyCode::Delete,
            0xFF09 => KeyCode::Tab,
            0xFF1B => KeyCode::Escape,
            0xFF50 => KeyCode::Home,
            0xFF51 => KeyCode::Left,
            0xFF52 => KeyCode::Up,
            0xFF53 => KeyCode::Right,
            0xFF54 => KeyCode::Down,
            0xFF55 => KeyCode::PageUp,
            0xFF56 => KeyCode::PageDown,
            0xFF57 => KeyCode::End,
            0xFFBE => KeyCode::F1,
            0xFFBF => KeyCode::F2,
            0xFFC0 => KeyCode::F3,
            0xFFC1 => KeyCode::F4,
            0xFFC2 => KeyCode::F5,
            0xFFC3 => KeyCode::F6,
            0xFFC4 => KeyCode::F7,
            0xFFC5 => KeyCode::F8,
            0xFFC6 => KeyCode::F9,
            0xFFC7 => KeyCode::F10,
            0xFFC8 => KeyCode::F11,
            0xFFC9 => KeyCode::F12,
            0xFFCA => KeyCode::F13,
            0xFF61 => KeyCode::PrintScreen,
            _ => return,
        };
        if down {
            input::push(InputEvent::KeyDown {
                key,
                shift: self.shift_down,
                ctrl: self.ctrl_down,
                alt: self.alt_down,
            });
        } else {
            input::push(InputEvent::KeyUp { key });
        }
    }

    pub(super) fn handle_pointer_event(&mut self, mask: u8, px: u16, py: u16) {
        if crate::lock_screen::is_shown() {
            return;
        }
        let (fw, fh) = fb::screen_dims();
        if fw > 1 && fh > 1 {
            let ax = (((px as u32).min(fw - 1) as u64) * 32767 / (fw - 1) as u64) as u16;
            let ay = (((py as u32).min(fh - 1) as u64) * 32767 / (fh - 1) as u64) as u16;
            input::push(InputEvent::MouseAbs { x: ax, y: ay });
        }
        let changed = mask ^ self.prev_buttons;
        if (changed & 0x01) != 0 {
            input::push(InputEvent::MouseButton {
                button: 0,
                pressed: (mask & 0x01) != 0,
            });
        }
        if (changed & 0x02) != 0 {
            input::push(InputEvent::MouseButton {
                button: 2,
                pressed: (mask & 0x02) != 0,
            });
        }
        if (changed & 0x04) != 0 {
            input::push(InputEvent::MouseButton {
                button: 1,
                pressed: (mask & 0x04) != 0,
            });
        }
        if (changed & 0x08) != 0 && (mask & 0x08) != 0 {
            input::push(InputEvent::MouseWheel { delta: 1 });
        }
        if (changed & 0x10) != 0 && (mask & 0x10) != 0 {
            input::push(InputEvent::MouseWheel { delta: -1 });
        }
        self.prev_buttons = mask;
    }
}
