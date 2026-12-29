use cranos_runtime::guest_keyboard::linux_code;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    NamedKeyTag, hotkey_token_for_char, hotkey_token_for_named, named_key_from_usb_usage,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyCode {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Tab,
    Escape,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    F1,
    F2,
    F3,
    F4,
    F5,
    F6,
    F7,
    F8,
    F9,
    F10,
    F11,
    F12,
    F13,
    PrintScreen,
    /// A key without a character or a name in the desktop: a dead key, Insert or Menu. A guest gets it.
    Other,
}

impl KeyCode {
    pub(super) const fn named_tag(self) -> Option<NamedKeyTag> {
        match self {
            Self::Enter => Some(NamedKeyTag::Enter),
            Self::Backspace => Some(NamedKeyTag::Backspace),
            Self::Delete => Some(NamedKeyTag::Delete),
            Self::Tab => Some(NamedKeyTag::Tab),
            Self::Escape => Some(NamedKeyTag::Escape),
            Self::Left => Some(NamedKeyTag::Left),
            Self::Right => Some(NamedKeyTag::Right),
            Self::Up => Some(NamedKeyTag::Up),
            Self::Down => Some(NamedKeyTag::Down),
            Self::Home => Some(NamedKeyTag::Home),
            Self::End => Some(NamedKeyTag::End),
            Self::PageUp => Some(NamedKeyTag::PageUp),
            Self::PageDown => Some(NamedKeyTag::PageDown),
            Self::F1 => Some(NamedKeyTag::F1),
            Self::F2 => Some(NamedKeyTag::F2),
            Self::F3 => Some(NamedKeyTag::F3),
            Self::F4 => Some(NamedKeyTag::F4),
            Self::F5 => Some(NamedKeyTag::F5),
            Self::F6 => Some(NamedKeyTag::F6),
            Self::F7 => Some(NamedKeyTag::F7),
            Self::F8 => Some(NamedKeyTag::F8),
            Self::F9 => Some(NamedKeyTag::F9),
            Self::F10 => Some(NamedKeyTag::F10),
            Self::F11 => Some(NamedKeyTag::F11),
            Self::F12 => Some(NamedKeyTag::F12),
            Self::F13 => Some(NamedKeyTag::F13),
            Self::PrintScreen => Some(NamedKeyTag::PrintScreen),
            Self::Char(_) | Self::Other => None,
        }
    }

    pub(super) const fn from_named_tag(tag: NamedKeyTag) -> Self {
        match tag {
            NamedKeyTag::Enter => Self::Enter,
            NamedKeyTag::Backspace => Self::Backspace,
            NamedKeyTag::Delete => Self::Delete,
            NamedKeyTag::Tab => Self::Tab,
            NamedKeyTag::Escape => Self::Escape,
            NamedKeyTag::Left => Self::Left,
            NamedKeyTag::Right => Self::Right,
            NamedKeyTag::Up => Self::Up,
            NamedKeyTag::Down => Self::Down,
            NamedKeyTag::Home => Self::Home,
            NamedKeyTag::End => Self::End,
            NamedKeyTag::PageUp => Self::PageUp,
            NamedKeyTag::PageDown => Self::PageDown,
            NamedKeyTag::F1 => Self::F1,
            NamedKeyTag::F2 => Self::F2,
            NamedKeyTag::F3 => Self::F3,
            NamedKeyTag::F4 => Self::F4,
            NamedKeyTag::F5 => Self::F5,
            NamedKeyTag::F6 => Self::F6,
            NamedKeyTag::F7 => Self::F7,
            NamedKeyTag::F8 => Self::F8,
            NamedKeyTag::F9 => Self::F9,
            NamedKeyTag::F10 => Self::F10,
            NamedKeyTag::F11 => Self::F11,
            NamedKeyTag::F12 => Self::F12,
            NamedKeyTag::F13 => Self::F13,
            NamedKeyTag::PrintScreen => Self::PrintScreen,
        }
    }

    /// Returns the static normalized hotkey token without allocating.
    pub fn hotkey_name_str(self) -> Option<&'static str> {
        match self {
            Self::Char(c) => hotkey_token_for_char(c),
            other => other.named_tag().map(hotkey_token_for_named),
        }
    }

    /// Returns the normalized hotkey token used by `cranos_runtime::hotkeys::HotkeyChord`.
    pub fn hotkey_name(self) -> Option<alloc::string::String> {
        self.hotkey_name_str().map(alloc::string::String::from)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputEvent {
    KeyDown {
        key: KeyCode,
        shift: bool,
        ctrl: bool,
        alt: bool,
    },
    KeyUp {
        key: KeyCode,
    },
    ModifiersChanged {
        shift: bool,
        ctrl: bool,
        alt: bool,
        meta: bool,
    },
    MouseMove {
        dx: i32,
        dy: i32,
    },
    MouseAbs {
        x: u16, // 0..=32767
        y: u16, // 0..=32767
    },
    MouseButton {
        button: u8, // 0=left, 1=right, 2=middle
        pressed: bool,
    },
    MouseWheel {
        delta: i8,
    },
}

/// An event with what only a key of a real keyboard has.
#[derive(Clone, Copy, Debug)]
pub struct KeyedEvent {
    pub event: InputEvent,
    /// USB usage of the key. The number is zero for text from another source.
    pub usage: u8,
    /// The person holds the key, and an earlier event told its press.
    pub repeat: bool,
    pub(super) latin: Option<char>,
    /// True when this Escape/Ctrl+C already cancelled an in-flight LLM turn via live cancel,
    /// so draining it from the queue preserves normal UI handling (e.g. closing popovers)
    /// without firing a duplicate `StopGeneration` on a subsequent turn.
    pub stop_consumed: bool,
}

impl KeyedEvent {
    pub(super) fn new(event: InputEvent, usage: u8) -> Self {
        Self {
            event,
            usage,
            repeat: false,
            latin: None,
            stop_consumed: false,
        }
    }

    /// The key as a shortcut with one letter knows it. `key` is the one of the event.
    pub fn shortcut(&self, key: KeyCode) -> KeyCode {
        match (key, self.latin) {
            (KeyCode::Char(_), Some(c)) => KeyCode::Char(c),
            _ => key,
        }
    }
}

pub(super) fn named_key(usage: u8) -> Option<KeyCode> {
    named_key_from_usb_usage(usage).map(KeyCode::from_named_tag)
}

pub(super) fn other_key(usage: u8) -> Option<KeyCode> {
    linux_code(usage).map(|_| KeyCode::Other)
}
