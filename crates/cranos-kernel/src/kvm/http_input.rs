use cranos_runtime::fb_kvm_stream_hotpath::{
    kvm_json_bool, kvm_json_int, kvm_json_str_cow, kvm_scale_param,
};

use crate::fb;
use crate::input::{self, InputEvent, KeyCode};

pub fn parse_scale_param(path: &str) -> u32 {
    kvm_scale_param(path)
}

fn parse_key_code(code: &str) -> Option<KeyCode> {
    match code {
        "Enter" | "Return" => Some(KeyCode::Enter),
        "Backspace" => Some(KeyCode::Backspace),
        "Delete" => Some(KeyCode::Delete),
        "Tab" => Some(KeyCode::Tab),
        "Escape" | "Esc" => Some(KeyCode::Escape),
        "ArrowLeft" | "Left" => Some(KeyCode::Left),
        "ArrowRight" | "Right" => Some(KeyCode::Right),
        "ArrowUp" | "Up" => Some(KeyCode::Up),
        "ArrowDown" | "Down" => Some(KeyCode::Down),
        "Home" => Some(KeyCode::Home),
        "End" => Some(KeyCode::End),
        "PageUp" => Some(KeyCode::PageUp),
        "PageDown" => Some(KeyCode::PageDown),
        "F1" => Some(KeyCode::F1),
        "F2" => Some(KeyCode::F2),
        "F3" => Some(KeyCode::F3),
        "F4" => Some(KeyCode::F4),
        "F5" => Some(KeyCode::F5),
        "F6" => Some(KeyCode::F6),
        "F7" => Some(KeyCode::F7),
        "F8" => Some(KeyCode::F8),
        "F9" => Some(KeyCode::F9),
        "F10" => Some(KeyCode::F10),
        "F11" => Some(KeyCode::F11),
        "F12" => Some(KeyCode::F12),
        "F13" => Some(KeyCode::F13),
        "PrintScreen" | "PrtScr" | "SysRq" => Some(KeyCode::PrintScreen),
        s if s.chars().count() == 1 => {
            let ch = s.chars().next()?;
            if ch.is_ascii() && !ch.is_ascii_control() {
                Some(KeyCode::Char(ch))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parses a JSON payload from `POST /input` and injects events into `crate::input`.
/// Returns `Ok(true)` if a deferred clean reboot was requested (so the HTTP `200 OK` flushes first).
pub fn handle_input_json(body: &str) -> Result<bool, &'static str> {
    let kind = kvm_json_str_cow(body, "type").ok_or("missing type")?;
    if crate::lock_screen::is_shown() && kind.as_ref() != "reboot" {
        return Err("The lock screen takes keys and clicks only from this computer.");
    }
    match kind.as_ref() {
        "reboot" => Ok(true),
        "text" => {
            let text = crate::tools::extract_json_str(body, "text").ok_or("missing text")?;
            input::push_text(&text, |ch| {
                let key = match ch {
                    '\n' | '\r' => KeyCode::Enter,
                    '\t' => KeyCode::Tab,
                    '\x08' => KeyCode::Backspace,
                    '\x1b' => KeyCode::Escape,
                    c if !c.is_control() => KeyCode::Char(c),
                    _ => return None,
                };
                Some((key, ch.is_ascii_uppercase()))
            })?;
            Ok(false)
        }
        "key" => {
            let code = kvm_json_str_cow(body, "code").ok_or("missing code")?;
            let key = parse_key_code(code.as_ref()).ok_or("unknown key code")?;
            let ctrl = kvm_json_bool(body, "ctrl");
            let alt = kvm_json_bool(body, "alt");
            let shift = kvm_json_bool(body, "shift");
            let action = kvm_json_str_cow(body, "action");
            match action.as_deref().unwrap_or("tap") {
                "down" => input::push(InputEvent::KeyDown {
                    key,
                    shift,
                    ctrl,
                    alt,
                }),
                "up" => input::push(InputEvent::KeyUp { key }),
                _ => {
                    input::push(InputEvent::KeyDown {
                        key,
                        shift,
                        ctrl,
                        alt,
                    });
                    input::push(InputEvent::KeyUp { key });
                    // A click after this key must not see a held Ctrl.
                    if shift || ctrl || alt {
                        input::push(InputEvent::ModifiersChanged {
                            shift: false,
                            ctrl: false,
                            alt: false,
                            meta: false,
                        });
                    }
                }
            }
            Ok(false)
        }
        "mouse" => {
            let (fw, fh) = fb::screen_dims();
            if let (Some(x), Some(y)) = (kvm_json_int(body, "x"), kvm_json_int(body, "y"))
                && fw > 1
                && fh > 1
            {
                let cx = x.clamp(0, (fw - 1) as i64) as u64;
                let cy = y.clamp(0, (fh - 1) as i64) as u64;
                let ax = (cx * 32767 / (fw - 1) as u64) as u16;
                let ay = (cy * 32767 / (fh - 1) as u64) as u16;
                input::push(InputEvent::MouseAbs { x: ax, y: ay });
            }
            let action = kvm_json_str_cow(body, "action");
            let button = kvm_json_int(body, "button").unwrap_or(0).clamp(0, 2) as u8;
            match action.as_deref().unwrap_or("move") {
                "down" => input::push(InputEvent::MouseButton {
                    button,
                    pressed: true,
                }),
                "up" => input::push(InputEvent::MouseButton {
                    button,
                    pressed: false,
                }),
                "click" => {
                    input::push(InputEvent::MouseButton {
                        button,
                        pressed: true,
                    });
                    input::push(InputEvent::MouseButton {
                        button,
                        pressed: false,
                    });
                }
                "wheel" => {
                    let delta = kvm_json_int(body, "delta").unwrap_or(0).clamp(-12, 12) as i8;
                    if delta != 0 {
                        input::push(InputEvent::MouseWheel { delta });
                    }
                }
                _ => {}
            }
            Ok(false)
        }
        _ => Err("unsupported input type"),
    }
}
