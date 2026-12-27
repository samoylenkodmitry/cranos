//! Global system hotkey definitions and `CRANCFG.DAT` serialization.
//!
//! Bindings are user-configurable and never hardcode a single external app:
//! `HotkeyAction::Screenshot` captures the live desktop PNG and dispatches to
//! the user's configured screenshot handler (such as `cranshot --from <png>`
//! when installed, or saves the PNG directly if none is installed), while
//! `HotkeyAction::LaunchApp(id)` launches any registered Native, Linux/AUR,
//! or Windows app.

use alloc::string::String;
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
        let normalized = normalize_key_static(&key.into())?;
        Ok(Self {
            mods,
            key: String::from(normalized),
        })
    }

    pub fn matches(&self, mods: HotkeyModifiers, key: &str) -> bool {
        self.mods == mods && self.key.eq_ignore_ascii_case(key)
    }

    /// Streams canonical lowercase chord representation directly into `out` with zero intermediate
    /// allocations.
    pub fn write_encoded_into(&self, out: &mut String) -> Result<(), &'static str> {
        let key = normalize_key_static(&self.key)?;
        out.reserve(32);
        let mut need_plus = false;
        for (active, name) in [
            (self.mods.ctrl, "ctrl"),
            (self.mods.alt, "alt"),
            (self.mods.shift, "shift"),
            (self.mods.meta, "meta"),
        ] {
            if active {
                if need_plus {
                    out.push('+');
                }
                out.push_str(name);
                need_plus = true;
            }
        }
        if need_plus {
            out.push('+');
        }
        out.push_str(key);
        Ok(())
    }

    pub fn encode(&self) -> Result<String, &'static str> {
        let mut out = String::with_capacity(32);
        self.write_encoded_into(&mut out)?;
        Ok(out)
    }

    /// Streams the user-visible display label directly into `out` with zero intermediate allocations.
    pub fn write_display_label_into(&self, out: &mut String) {
        out.reserve(32);
        let mut need_plus = false;
        for (active, name) in [
            (self.mods.ctrl, "Ctrl"),
            (self.mods.alt, "Alt"),
            (self.mods.shift, "Shift"),
            (self.mods.meta, "Super"),
        ] {
            if active {
                if need_plus {
                    out.push('+');
                }
                out.push_str(name);
                need_plus = true;
            }
        }
        if need_plus {
            out.push('+');
        }
        push_display_key(out, &self.key);
    }

    pub fn display_label(&self) -> String {
        let mut out = String::with_capacity(32);
        self.write_display_label_into(&mut out);
        out
    }

    /// Parses a hotkey chord directly into `self`, reusing `self.key` capacity (`0` heap allocs
    /// once sized). Leaves `self` unmodified on error.
    pub fn parse_into(&mut self, s: &str) -> Result<(), &'static str> {
        let (mods, canon_key) = parse_chord_parts(s)?;
        self.mods = mods;
        self.key.clear();
        self.key.push_str(canon_key);
        Ok(())
    }

    pub fn parse(s: &str) -> Result<Self, &'static str> {
        let (mods, canon_key) = parse_chord_parts(s)?;
        Ok(Self {
            mods,
            key: String::from(canon_key),
        })
    }
}

fn parse_chord_parts(s: &str) -> Result<(HotkeyModifiers, &'static str), &'static str> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty hotkey chord");
    }
    let mut mods = HotkeyModifiers::none();
    let mut key: Option<&'static str> = None;
    for part in trimmed.split('+') {
        let p = part.trim();
        if p.eq_ignore_ascii_case("ctrl") || p.eq_ignore_ascii_case("control") {
            mods.ctrl = true;
        } else if p.eq_ignore_ascii_case("alt")
            || p.eq_ignore_ascii_case("opt")
            || p.eq_ignore_ascii_case("option")
        {
            mods.alt = true;
        } else if p.eq_ignore_ascii_case("shift") {
            mods.shift = true;
        } else if p.eq_ignore_ascii_case("meta")
            || p.eq_ignore_ascii_case("super")
            || p.eq_ignore_ascii_case("win")
            || p.eq_ignore_ascii_case("cmd")
        {
            mods.meta = true;
        } else if p.is_empty() {
            return Err("empty hotkey token");
        } else {
            if key.is_some() {
                return Err("multiple primary keys in hotkey chord");
            }
            key = Some(normalize_key_static(p)?);
        }
    }
    let Some(key) = key else {
        return Err("hotkey chord missing key");
    };
    Ok((mods, key))
}

/// Normalizes a hotkey primary token case-insensitively into a canonical `&'static str` with zero
/// heap allocations.
pub fn normalize_key_static(raw: &str) -> Result<&'static str, &'static str> {
    const ASCII_SINGLE_LOWER: [&str; 36] = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f", "g", "h",
        "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    ];
    let t = raw.trim();
    if t.len() == 1 {
        let b = t.as_bytes()[0];
        if b.is_ascii_digit() {
            return Ok(ASCII_SINGLE_LOWER[usize::from(b - b'0')]);
        }
        if b.is_ascii_alphabetic() {
            let lower = b | 0x20;
            return Ok(ASCII_SINGLE_LOWER[10 + usize::from(lower - b'a')]);
        }
        return Err("unsupported hotkey key");
    }
    let mut lower_buf = [0u8; 16];
    if t.len() > lower_buf.len() {
        return Err("unsupported hotkey key");
    }
    for (dst, &src) in lower_buf[..t.len()].iter_mut().zip(t.as_bytes()) {
        if !src.is_ascii() {
            return Err("unsupported hotkey key");
        }
        *dst = src.to_ascii_lowercase();
    }
    let lower =
        core::str::from_utf8(&lower_buf[..t.len()]).map_err(|_| "unsupported hotkey key")?;
    let canonical = match lower {
        "printscreen" | "prtscr" | "prtsc" | "sysrq" => "printscreen",
        "space" => "space",
        "tab" => "tab",
        "enter" | "return" => "enter",
        "escape" | "esc" => "escape",
        "backspace" => "backspace",
        "delete" | "del" => "delete",
        "home" => "home",
        "end" => "end",
        "pageup" | "pgup" => "pageup",
        "pagedown" | "pgdn" => "pagedown",
        "up" => "up",
        "down" => "down",
        "left" => "left",
        "right" => "right",
        "f1" => "f1",
        "f2" => "f2",
        "f3" => "f3",
        "f4" => "f4",
        "f5" => "f5",
        "f6" => "f6",
        "f7" => "f7",
        "f8" => "f8",
        "f9" => "f9",
        "f10" => "f10",
        "f11" => "f11",
        "f12" => "f12",
        "f13" => "f13",
        _ => return Err("unsupported hotkey key"),
    };
    Ok(canonical)
}

pub fn normalize_key(raw: &str) -> Result<String, &'static str> {
    normalize_key_static(raw).map(String::from)
}

fn push_display_key(out: &mut String, key: &str) {
    match key {
        "printscreen" => out.push_str("PrintScreen"),
        "space" => out.push_str("Space"),
        "tab" => out.push_str("Tab"),
        "enter" => out.push_str("Enter"),
        "escape" => out.push_str("Esc"),
        "backspace" => out.push_str("Backspace"),
        "delete" => out.push_str("Delete"),
        "home" => out.push_str("Home"),
        "end" => out.push_str("End"),
        "pageup" => out.push_str("PgUp"),
        "pagedown" => out.push_str("PgDn"),
        "up" => out.push_str("Up"),
        "down" => out.push_str("Down"),
        "left" => out.push_str("Left"),
        "right" => out.push_str("Right"),
        other => {
            for ch in other.chars() {
                out.push(ch.to_ascii_uppercase());
            }
        }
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
    /// Streams canonical action wire tag directly into `out` with zero intermediate allocations.
    pub fn write_encoded_into(&self, out: &mut String) -> Result<(), &'static str> {
        match self {
            Self::Screenshot => out.push_str("system:screenshot"),
            Self::OpenLauncher => out.push_str("system:launcher"),
            Self::ToggleLayout => out.push_str("system:layout"),
            Self::ToggleClipboard => out.push_str("system:clipboard"),
            Self::SwitchKeyboard => out.push_str("system:keyboard"),
            Self::LockScreen => out.push_str("system:lock"),
            Self::OpenBuiltin(app) => {
                out.push_str("builtin:");
                out.push_str(app.id());
            }
            Self::LaunchApp(id) => {
                if !valid_hotkey_ident(id) {
                    return Err("invalid hotkey app id");
                }
                out.push_str("app:");
                out.push_str(id);
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<String, &'static str> {
        let mut out = String::with_capacity(24);
        self.write_encoded_into(&mut out)?;
        Ok(out)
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

    /// Streams display label directly into `out` without formatting allocations.
    pub fn write_label_into(&self, out: &mut String) {
        match self {
            Self::Screenshot => out.push_str("Screenshot"),
            Self::OpenLauncher => out.push_str("Applications"),
            Self::ToggleLayout => out.push_str("Tile Windows"),
            Self::ToggleClipboard => out.push_str("Clipboard"),
            Self::SwitchKeyboard => out.push_str("Next Keyboard Layout"),
            Self::LockScreen => out.push_str("Lock Screen"),
            Self::OpenBuiltin(app) => {
                out.push_str("Open ");
                out.push_str(app.name());
            }
            Self::LaunchApp(id) => {
                out.push_str("Launch app '");
                out.push_str(id);
                out.push('\'');
            }
        }
    }

    pub fn label(&self) -> String {
        let mut out = String::with_capacity(24);
        self.write_label_into(&mut out);
        out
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
    /// Streams `chord|action|on|off` via `emit` with zero heap allocations.
    pub fn write_encoded_value_with(&self, mut emit: impl FnMut(&str)) -> Result<(), &'static str> {
        if !valid_hotkey_ident(&self.id) {
            return Err("invalid hotkey binding id");
        }
        let key = normalize_key_static(&self.chord.key)?;
        if let HotkeyAction::LaunchApp(id) = &self.action
            && !valid_hotkey_ident(id)
        {
            return Err("invalid hotkey app id");
        }
        let mut need_plus = false;
        for (active, name) in [
            (self.chord.mods.ctrl, "ctrl"),
            (self.chord.mods.alt, "alt"),
            (self.chord.mods.shift, "shift"),
            (self.chord.mods.meta, "meta"),
        ] {
            if active {
                if need_plus {
                    emit("+");
                }
                emit(name);
                need_plus = true;
            }
        }
        if need_plus {
            emit("+");
        }
        emit(key);
        emit("|");
        match &self.action {
            HotkeyAction::Screenshot => emit("system:screenshot"),
            HotkeyAction::OpenLauncher => emit("system:launcher"),
            HotkeyAction::ToggleLayout => emit("system:layout"),
            HotkeyAction::ToggleClipboard => emit("system:clipboard"),
            HotkeyAction::SwitchKeyboard => emit("system:keyboard"),
            HotkeyAction::LockScreen => emit("system:lock"),
            HotkeyAction::OpenBuiltin(app) => {
                emit("builtin:");
                emit(app.id());
            }
            HotkeyAction::LaunchApp(id) => {
                emit("app:");
                emit(id);
            }
        }
        emit("|");
        emit(if self.intercept_in_guest { "on" } else { "off" });
        Ok(())
    }

    /// Streams `chord|action|on|off` directly into `out` without intermediate heap allocations.
    pub fn write_encoded_value_into(&self, out: &mut String) -> Result<(), &'static str> {
        let start_len = out.len();
        out.reserve(48);
        if let Err(e) = self.write_encoded_value_with(|part| out.push_str(part)) {
            out.truncate(start_len);
            return Err(e);
        }
        Ok(())
    }

    pub fn encode_value(&self) -> Result<String, &'static str> {
        let mut out = String::with_capacity(48);
        self.write_encoded_value_into(&mut out)?;
        Ok(out)
    }

    /// Decodes a binding entry in-place into `self`, reusing string capacities (`0` heap allocs for
    /// non-`LaunchApp` or already-capacitized `LaunchApp` entries). Leaves `self` untouched on error.
    pub fn decode_entry_into(&mut self, id: &str, value: &str) -> Result<(), &'static str> {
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
        let (mods, canon_key) = parse_chord_parts(chord_s)?;
        enum ParsedAction<'a> {
            Fixed(HotkeyAction),
            App(&'a str),
        }
        let parsed_action = match action_s.trim() {
            "system:screenshot" => ParsedAction::Fixed(HotkeyAction::Screenshot),
            "system:launcher" => ParsedAction::Fixed(HotkeyAction::OpenLauncher),
            "system:layout" => ParsedAction::Fixed(HotkeyAction::ToggleLayout),
            "system:clipboard" => ParsedAction::Fixed(HotkeyAction::ToggleClipboard),
            "system:keyboard" => ParsedAction::Fixed(HotkeyAction::SwitchKeyboard),
            "system:lock" => ParsedAction::Fixed(HotkeyAction::LockScreen),
            other => {
                if let Some(bid) = other.strip_prefix("builtin:") {
                    ParsedAction::Fixed(
                        BuiltinBootApp::parse(bid)
                            .map(HotkeyAction::OpenBuiltin)
                            .ok_or("unknown builtin hotkey target")?,
                    )
                } else if let Some(aid) = other.strip_prefix("app:") {
                    if !valid_hotkey_ident(aid) {
                        return Err("invalid hotkey app id");
                    }
                    ParsedAction::App(aid)
                } else {
                    return Err("unknown hotkey action");
                }
            }
        };

        self.id.clear();
        self.id.push_str(id);
        self.chord.mods = mods;
        self.chord.key.clear();
        self.chord.key.push_str(canon_key);
        match parsed_action {
            ParsedAction::Fixed(act) => self.action = act,
            ParsedAction::App(aid) => {
                if let HotkeyAction::LaunchApp(existing) = &mut self.action {
                    existing.clear();
                    existing.push_str(aid);
                } else {
                    self.action = HotkeyAction::LaunchApp(String::from(aid));
                }
            }
        }
        self.intercept_in_guest = intercept_in_guest;
        Ok(())
    }

    pub fn decode_entry(id: &str, value: &str) -> Result<Self, &'static str> {
        let mut binding = Self {
            id: String::new(),
            chord: HotkeyChord {
                mods: HotkeyModifiers::none(),
                key: String::new(),
            },
            action: HotkeyAction::Screenshot,
            intercept_in_guest: false,
        };
        binding.decode_entry_into(id, value)?;
        Ok(binding)
    }
}

pub fn valid_hotkey_ident(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/'))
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
    /// Returns `true` when `(mods, key)` triggers this keyboard-switch binding without allocating.
    pub fn matches(&self, mods: HotkeyModifiers, key: &str) -> bool {
        match self {
            Self::Standard => {
                mods == HotkeyModifiers {
                    meta: true,
                    ..HotkeyModifiers::none()
                } && normalize_key_static(key).is_ok_and(|k| k == "space")
            }
            Self::Off => false,
            Self::Keys(binding) => binding.chord.matches(mods, key),
        }
    }

    /// Populates `out` in-place with the active keyboard-switch binding, reusing `String`
    /// capacities (`0` heap allocs once sized). Returns `false` when `Self::Off`.
    pub fn binding_into(&self, out: &mut HotkeyBinding) -> bool {
        match self {
            Self::Standard => {
                out.id.clear();
                out.id.push_str(KEYBOARD_SWITCH);
                out.chord.mods = HotkeyModifiers {
                    meta: true,
                    ..HotkeyModifiers::none()
                };
                out.chord.key.clear();
                out.chord.key.push_str("space");
                out.action = HotkeyAction::SwitchKeyboard;
                out.intercept_in_guest = true;
                true
            }
            Self::Off => false,
            Self::Keys(binding) => {
                copy_binding_into(binding, out);
                true
            }
        }
    }

    pub fn binding(&self) -> Option<HotkeyBinding> {
        let mut out = HotkeyBinding {
            id: String::new(),
            chord: HotkeyChord {
                mods: HotkeyModifiers::none(),
                key: String::new(),
            },
            action: HotkeyAction::SwitchKeyboard,
            intercept_in_guest: true,
        };
        self.binding_into(&mut out).then_some(out)
    }
}

pub(crate) fn copy_binding_into(src: &HotkeyBinding, dst: &mut HotkeyBinding) {
    dst.id.clear();
    dst.id.push_str(&src.id);
    dst.chord.mods = src.chord.mods;
    dst.chord.key.clear();
    dst.chord.key.push_str(&src.chord.key);
    match (&src.action, &mut dst.action) {
        (HotkeyAction::LaunchApp(src_id), HotkeyAction::LaunchApp(dst_id)) => {
            dst_id.clear();
            dst_id.push_str(src_id);
        }
        _ => dst.action = src.action.clone(),
    }
    dst.intercept_in_guest = src.intercept_in_guest;
}

struct DefaultHotkeySpec {
    id: &'static str,
    mods: HotkeyModifiers,
    key: &'static str,
    action: fn() -> HotkeyAction,
    intercept_in_guest: bool,
}

const DEFAULT_HOTKEY_SPECS: [DefaultHotkeySpec; 5] = [
    DefaultHotkeySpec {
        id: "screenshot",
        mods: HotkeyModifiers::none(),
        key: "printscreen",
        action: || HotkeyAction::Screenshot,
        intercept_in_guest: true,
    },
    DefaultHotkeySpec {
        id: "launcher",
        mods: HotkeyModifiers {
            ctrl: false,
            alt: true,
            shift: false,
            meta: false,
        },
        key: "space",
        action: || HotkeyAction::OpenLauncher,
        intercept_in_guest: true,
    },
    DefaultHotkeySpec {
        id: "layout",
        mods: HotkeyModifiers {
            ctrl: false,
            alt: true,
            shift: false,
            meta: false,
        },
        key: "l",
        action: || HotkeyAction::ToggleLayout,
        intercept_in_guest: false,
    },
    DefaultHotkeySpec {
        id: "clipboard",
        mods: HotkeyModifiers {
            ctrl: true,
            alt: false,
            shift: true,
            meta: false,
        },
        key: "v",
        action: || HotkeyAction::ToggleClipboard,
        intercept_in_guest: true,
    },
    DefaultHotkeySpec {
        id: "lock",
        mods: HotkeyModifiers {
            ctrl: false,
            alt: false,
            shift: false,
            meta: true,
        },
        key: "l",
        action: || HotkeyAction::LockScreen,
        intercept_in_guest: true,
    },
];

/// Matches `(mods, key)` against the built-in default global shortcuts with zero heap allocations.
pub fn match_default_hotkey(mods: HotkeyModifiers, key: &str) -> Option<(HotkeyAction, bool)> {
    let norm = normalize_key_static(key).ok()?;
    for spec in &DEFAULT_HOTKEY_SPECS {
        if spec.mods == mods && spec.key == norm {
            return Some(((spec.action)(), spec.intercept_in_guest));
        }
    }
    None
}

/// The binding that gets the keys of `id`, when an earlier one in the list has the same keys.
pub fn earlier_binding<'a>(all: &'a [HotkeyBinding], id: &str) -> Option<&'a HotkeyBinding> {
    let idx = all.iter().position(|binding| binding.id == id)?;
    let own = &all[idx];
    all[..idx].iter().find(|first| first.chord == own.chord)
}

/// Reusable-buffer variant of [`default_hotkeys`] updating `out` and each entry's `String`
/// buffers in place (`0` steady-state heap allocations).
pub fn default_hotkeys_into(out: &mut Vec<HotkeyBinding>) {
    out.truncate(DEFAULT_HOTKEY_SPECS.len());
    for (idx, spec) in DEFAULT_HOTKEY_SPECS.iter().enumerate() {
        if let Some(slot) = out.get_mut(idx) {
            slot.id.clear();
            slot.id.push_str(spec.id);
            slot.chord.mods = spec.mods;
            slot.chord.key.clear();
            slot.chord.key.push_str(spec.key);
            slot.action = (spec.action)();
            slot.intercept_in_guest = spec.intercept_in_guest;
        } else {
            out.push(HotkeyBinding {
                id: String::from(spec.id),
                chord: HotkeyChord {
                    mods: spec.mods,
                    key: String::from(spec.key),
                },
                action: (spec.action)(),
                intercept_in_guest: spec.intercept_in_guest,
            });
        }
    }
}

/// Default global system shortcuts used until the user customizes bindings in Settings -> Shortcuts.
pub fn default_hotkeys() -> Vec<HotkeyBinding> {
    let mut out = Vec::with_capacity(DEFAULT_HOTKEY_SPECS.len());
    default_hotkeys_into(&mut out);
    out
}

#[cfg(test)]
#[path = "tests/hotkeys_tests.rs"]
mod tests;
