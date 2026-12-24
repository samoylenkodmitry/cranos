//! Global system hotkey definitions and `CRANCFG.DAT` serialization.
//!
//! Bindings are user-configurable and never hardcode a single external app:
//! `HotkeyAction::Screenshot` captures the live desktop PNG and dispatches to
//! the user's configured screenshot handler (such as `cranshot --from <png>`
//! when installed, or saves the PNG directly if none is installed), while
//! `HotkeyAction::LaunchApp(id)` launches any registered Native, Linux/AUR,
//! or Windows app.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::system_config::BuiltinBootApp;

pub const MAX_HOTKEY_BINDINGS: usize = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HotkeyModifiers {
    pub ctrl: bool,
    pub alt: bool,
    pub shift: bool,
    pub meta: bool,
}

impl HotkeyModifiers {
    pub const fn none() -> Self {
        Self {
            ctrl: false,
            alt: false,
            shift: false,
            meta: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyChord {
    pub mods: HotkeyModifiers,
    /// Normalized lowercase key token: `"printscreen"`, `"f1"`..`"f13"`,
    /// `"space"`, `"tab"`, `"enter"`, `"escape"`, `"delete"`, `"home"`,
    /// `"end"`, `"pageup"`, `"pagedown"`, `"a"`..`"z"`, `"0"`..`"9"`.
    pub key: String,
}

impl HotkeyChord {
    pub fn new(mods: HotkeyModifiers, key: impl Into<String>) -> Result<Self, &'static str> {
        let normalized = normalize_key(&key.into())?;
        Ok(Self {
            mods,
            key: normalized,
        })
    }

    pub fn matches(&self, mods: HotkeyModifiers, key: &str) -> bool {
        self.mods == mods && self.key.eq_ignore_ascii_case(key)
    }

    pub fn encode(&self) -> Result<String, &'static str> {
        let key = normalize_key(&self.key)?;
        let mut parts: Vec<&str> = Vec::with_capacity(5);
        if self.mods.ctrl {
            parts.push("ctrl");
        }
        if self.mods.alt {
            parts.push("alt");
        }
        if self.mods.shift {
            parts.push("shift");
        }
        if self.mods.meta {
            parts.push("meta");
        }
        parts.push(&key);
        Ok(parts.join("+"))
    }

    pub fn display_label(&self) -> String {
        let mut parts: Vec<String> = Vec::with_capacity(5);
        if self.mods.ctrl {
            parts.push(String::from("Ctrl"));
        }
        if self.mods.alt {
            parts.push(String::from("Alt"));
        }
        if self.mods.shift {
            parts.push(String::from("Shift"));
        }
        if self.mods.meta {
            parts.push(String::from("Super"));
        }
        parts.push(display_key(&self.key));
        parts.join("+")
    }

    pub fn parse(s: &str) -> Result<Self, &'static str> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err("empty hotkey chord");
        }
        let mut mods = HotkeyModifiers::none();
        let mut key: Option<String> = None;
        for part in trimmed.split('+') {
            let p = part.trim().to_ascii_lowercase();
            match p.as_str() {
                "ctrl" | "control" => mods.ctrl = true,
                "alt" | "opt" | "option" => mods.alt = true,
                "shift" => mods.shift = true,
                "meta" | "super" | "win" | "cmd" => mods.meta = true,
                "" => return Err("empty hotkey token"),
                other => {
                    if key.is_some() {
                        return Err("multiple primary keys in hotkey chord");
                    }
                    key = Some(normalize_key(other)?);
                }
            }
        }
        let Some(key) = key else {
            return Err("hotkey chord missing key");
        };
        Ok(Self { mods, key })
    }
}

pub fn normalize_key(raw: &str) -> Result<String, &'static str> {
    let lower = raw.trim().to_ascii_lowercase();
    let canonical = match lower.as_str() {
        "printscreen" | "prtscr" | "prtsc" | "sysrq" => "printscreen",
        "space" | " " => "space",
        "tab" => "tab",
        "enter" | "return" => "enter",
        "escape" | "esc" => "escape",
        "backspace" => "backspace",
        "delete" | "del" => "delete",
        "home" => "home",
        "end" => "end",
        "pageup" | "pgup" => "pageup",
        "pagedown" | "pgdn" => "pagedown",
        "up" | "down" | "left" | "right" => return Ok(lower),
        "f1" | "f2" | "f3" | "f4" | "f5" | "f6" | "f7" | "f8" | "f9" | "f10" | "f11" | "f12"
        | "f13" => return Ok(lower),
        s if s.len() == 1 && s.as_bytes()[0].is_ascii_alphanumeric() => return Ok(lower),
        _ => return Err("unsupported hotkey key"),
    };
    Ok(String::from(canonical))
}

fn display_key(key: &str) -> String {
    match key {
        "printscreen" => String::from("PrintScreen"),
        "space" => String::from("Space"),
        "tab" => String::from("Tab"),
        "enter" => String::from("Enter"),
        "escape" => String::from("Esc"),
        "backspace" => String::from("Backspace"),
        "delete" => String::from("Delete"),
        "home" => String::from("Home"),
        "end" => String::from("End"),
        "pageup" => String::from("PgUp"),
        "pagedown" => String::from("PgDn"),
        "up" => String::from("Up"),
        "down" => String::from("Down"),
        "left" => String::from("Left"),
        "right" => String::from("Right"),
        other => other.to_ascii_uppercase(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HotkeyAction {
    /// Captures the screen to PNG and opens the configured screenshot app (e.g. `cranshot`)
    /// if installed, or saves the PNG directly otherwise.
    Screenshot,
    OpenLauncher,
    ToggleLayout,
    ToggleClipboard,
    /// Goes to the next keyboard layout. Only the binding [`KEYBOARD_SWITCH`] has this action.
    SwitchKeyboard,
    LockScreen,
    OpenBuiltin(BuiltinBootApp),
    LaunchApp(String),
}

impl HotkeyAction {
    pub fn encode(&self) -> Result<String, &'static str> {
        match self {
            Self::Screenshot => Ok(String::from("system:screenshot")),
            Self::OpenLauncher => Ok(String::from("system:launcher")),
            Self::ToggleLayout => Ok(String::from("system:layout")),
            Self::ToggleClipboard => Ok(String::from("system:clipboard")),
            Self::SwitchKeyboard => Ok(String::from("system:keyboard")),
            Self::LockScreen => Ok(String::from("system:lock")),
            Self::OpenBuiltin(app) => Ok(format!("builtin:{}", app.id())),
            Self::LaunchApp(id) => {
                if !valid_hotkey_ident(id) {
                    return Err("invalid hotkey app id");
                }
                Ok(format!("app:{id}"))
            }
        }
    }

    pub fn parse(s: &str) -> Result<Self, &'static str> {
        match s.trim() {
            "system:screenshot" => Ok(Self::Screenshot),
            "system:launcher" => Ok(Self::OpenLauncher),
            "system:layout" => Ok(Self::ToggleLayout),
            "system:clipboard" => Ok(Self::ToggleClipboard),
            "system:keyboard" => Ok(Self::SwitchKeyboard),
            "system:lock" => Ok(Self::LockScreen),
            other => {
                if let Some(id) = other.strip_prefix("builtin:") {
                    return BuiltinBootApp::parse(id)
                        .map(Self::OpenBuiltin)
                        .ok_or("unknown builtin hotkey target");
                }
                if let Some(id) = other.strip_prefix("app:") {
                    if !valid_hotkey_ident(id) {
                        return Err("invalid hotkey app id");
                    }
                    return Ok(Self::LaunchApp(String::from(id)));
                }
                Err("unknown hotkey action")
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Screenshot => String::from("Screenshot / Cranshot"),
            Self::OpenLauncher => String::from("Open App Launcher"),
            Self::ToggleLayout => String::from("Toggle Tiled / Floating Layout"),
            Self::ToggleClipboard => String::from("Open Clipboard Manager"),
            Self::SwitchKeyboard => String::from("Next Keyboard Layout"),
            Self::LockScreen => String::from("Lock Screen"),
            Self::OpenBuiltin(app) => format!("Open {}", app.id()),
            Self::LaunchApp(id) => format!("Launch app '{id}'"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotkeyBinding {
    pub id: String,
    pub chord: HotkeyChord,
    pub action: HotkeyAction,
    pub intercept_in_guest: bool,
}

impl HotkeyBinding {
    pub fn encode_value(&self) -> Result<String, &'static str> {
        if !valid_hotkey_ident(&self.id) {
            return Err("invalid hotkey binding id");
        }
        let chord = self.chord.encode()?;
        let action = self.action.encode()?;
        let guest = if self.intercept_in_guest { "on" } else { "off" };
        Ok(format!("{chord}|{action}|{guest}"))
    }

    pub fn decode_entry(id: &str, value: &str) -> Result<Self, &'static str> {
        if !valid_hotkey_ident(id) {
            return Err("invalid hotkey binding id");
        }
        let mut parts = value.split('|');
        let chord_s = parts.next().ok_or("missing hotkey chord")?;
        let action_s = parts.next().ok_or("missing hotkey action")?;
        let guest_s = parts.next().unwrap_or("on");
        if parts.next().is_some() {
            return Err("extra hotkey fields");
        }
        let intercept_in_guest = match guest_s {
            "on" | "1" | "true" => true,
            "off" | "0" | "false" => false,
            _ => return Err("invalid hotkey guest intercept flag"),
        };
        Ok(Self {
            id: String::from(id),
            chord: HotkeyChord::parse(chord_s)?,
            action: HotkeyAction::parse(action_s)?,
            intercept_in_guest,
        })
    }
}

pub fn valid_hotkey_ident(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/')
        })
}

/// Id of the shortcut for the next keyboard layout.
pub const KEYBOARD_SWITCH: &str = "keyboard";

/// Shortcut for the next keyboard layout. It has its own key in the settings file. An older desktop
/// refuses a file with an unknown action in the list of shortcuts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum KeyboardSwitch {
    /// Super+Space.
    #[default]
    Standard,
    Off,
    Keys(HotkeyBinding),
}

impl KeyboardSwitch {
    pub fn binding(&self) -> Option<HotkeyBinding> {
        match self {
            Self::Standard => Some(HotkeyBinding {
                id: String::from(KEYBOARD_SWITCH),
                chord: HotkeyChord {
                    mods: HotkeyModifiers { meta: true, ..HotkeyModifiers::none() },
                    key: String::from("space"),
                },
                action: HotkeyAction::SwitchKeyboard,
                intercept_in_guest: true,
            }),
            Self::Off => None,
            Self::Keys(binding) => Some(binding.clone()),
        }
    }
}

/// The binding that gets the keys of `id`, when an earlier one in the list has the same keys.
pub fn earlier_binding<'a>(all: &'a [HotkeyBinding], id: &str) -> Option<&'a HotkeyBinding> {
    let own = all.iter().find(|binding| binding.id == id)?;
    all.iter().find(|binding| binding.chord == own.chord).filter(|first| first.id != id)
}

/// Default global system shortcuts used until the user customizes bindings in Settings -> Shortcuts.
pub fn default_hotkeys() -> Vec<HotkeyBinding> {
    vec![
        HotkeyBinding {
            id: String::from("screenshot"),
            chord: HotkeyChord {
                mods: HotkeyModifiers::none(),
                key: String::from("printscreen"),
            },
            action: HotkeyAction::Screenshot,
            intercept_in_guest: true,
        },
        HotkeyBinding {
            id: String::from("launcher"),
            chord: HotkeyChord {
                mods: HotkeyModifiers {
                    alt: true,
                    ..HotkeyModifiers::none()
                },
                key: String::from("space"),
            },
            action: HotkeyAction::OpenLauncher,
            intercept_in_guest: true,
        },
        HotkeyBinding {
            id: String::from("layout"),
            chord: HotkeyChord {
                mods: HotkeyModifiers {
                    alt: true,
                    ..HotkeyModifiers::none()
                },
                key: String::from("l"),
            },
            action: HotkeyAction::ToggleLayout,
            intercept_in_guest: false,
        },
        HotkeyBinding {
            id: String::from("clipboard"),
            chord: HotkeyChord {
                mods: HotkeyModifiers {
                    ctrl: true,
                    shift: true,
                    ..HotkeyModifiers::none()
                },
                key: String::from("v"),
            },
            action: HotkeyAction::ToggleClipboard,
            intercept_in_guest: true,
        },
        HotkeyBinding {
            id: String::from("lock"),
            chord: HotkeyChord {
                mods: HotkeyModifiers {
                    meta: true,
                    ..HotkeyModifiers::none()
                },
                key: String::from("l"),
            },
            action: HotkeyAction::LockScreen,
            intercept_in_guest: true,
        },
    ]
}

#[cfg(test)]
mod tests {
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
            b.chord.key == "printscreen"
                && b.action == HotkeyAction::Screenshot
                && b.intercept_in_guest
        }));
    }
}
