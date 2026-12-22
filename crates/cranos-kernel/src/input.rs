use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use cranos_runtime::surface::MAX_TEXT_CHARS;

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
}

impl KeyCode {
    /// Returns the normalized hotkey token used by `cranos_runtime::hotkeys::HotkeyChord`.
    pub fn hotkey_name(self) -> Option<alloc::string::String> {
        let s = match self {
            Self::Char(' ') => "space",
            Self::Char(c) if c.is_ascii_alphanumeric() => {
                return Some(alloc::string::String::from(c.to_ascii_lowercase()));
            }
            Self::Enter => "enter",
            Self::Backspace => "backspace",
            Self::Delete => "delete",
            Self::Tab => "tab",
            Self::Escape => "escape",
            Self::Left => "left",
            Self::Right => "right",
            Self::Up => "up",
            Self::Down => "down",
            Self::Home => "home",
            Self::End => "end",
            Self::PageUp => "pageup",
            Self::PageDown => "pagedown",
            Self::F1 => "f1",
            Self::F2 => "f2",
            Self::F3 => "f3",
            Self::F4 => "f4",
            Self::F5 => "f5",
            Self::F6 => "f6",
            Self::F7 => "f7",
            Self::F8 => "f8",
            Self::F9 => "f9",
            Self::F10 => "f10",
            Self::F11 => "f11",
            Self::F12 => "f12",
            Self::F13 => "f13",
            Self::PrintScreen => "printscreen",
            _ => return None,
        };
        Some(alloc::string::String::from(s))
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

// Retain the original 255 usable slots alongside a complete text request.
// The ring keeps one slot empty so head == tail always means empty.
const QUEUE_CAP: usize = 256 + 2 * MAX_TEXT_CHARS;

struct RingQueue {
    buf: [Option<InputEvent>; QUEUE_CAP],
    head: usize,
    tail: usize,
}

impl RingQueue {
    const fn new() -> Self {
        Self {
            buf: [None; QUEUE_CAP],
            head: 0,
            tail: 0,
        }
    }

    fn len(&self) -> usize {
        (self.tail + QUEUE_CAP - self.head) % QUEUE_CAP
    }

    fn push(&mut self, ev: InputEvent) {
        // Coalesce consecutive relative MouseMove deltas so 1000 Hz mice never overflow
        // the input ring during long prefill batches or cause backward cursor replays.
        if let InputEvent::MouseMove { dx, dy } = ev
            && self.head != self.tail
        {
            let prev = (self.tail + QUEUE_CAP - 1) % QUEUE_CAP;
            if let Some(InputEvent::MouseMove {
                dx: ref mut pdx,
                dy: ref mut pdy,
            }) = self.buf[prev]
            {
                *pdx = pdx.saturating_add(dx);
                *pdy = pdy.saturating_add(dy);
                return;
            }
        }
        let next = (self.tail + 1) % QUEUE_CAP;
        if next == self.head {
            self.head = (self.head + 1) % QUEUE_CAP;
        }
        self.buf[self.tail] = Some(ev);
        self.tail = next;
    }

    fn pop(&mut self) -> Option<InputEvent> {
        if self.head == self.tail {
            return None;
        }
        let ev = self.buf[self.head].take();
        self.head = (self.head + 1) % QUEUE_CAP;
        ev
    }

    fn pop_if(&mut self, pred: impl FnOnce(InputEvent) -> bool) -> Option<InputEvent> {
        if self.head == self.tail {
            return None;
        }
        let ev = self.buf[self.head]?;
        if !pred(ev) {
            return None;
        }
        self.buf[self.head] = None;
        self.head = (self.head + 1) % QUEUE_CAP;
        Some(ev)
    }
}

static LOCK: AtomicBool = AtomicBool::new(false);
static mut QUEUE: RingQueue = RingQueue::new();
static LIVE_DX: AtomicI32 = AtomicI32::new(0);
static LIVE_DY: AtomicI32 = AtomicI32::new(0);
static LIVE_ABS: AtomicU32 = AtomicU32::new(0);
static LIVE_MOUSE_BTNS: AtomicU32 = AtomicU32::new(0);
static LIVE_CANCEL_REQUESTED: AtomicBool = AtomicBool::new(false);
static PENDING_EVENTS: AtomicU32 = AtomicU32::new(0);
static META_PRESSED: AtomicBool = AtomicBool::new(false);

pub fn meta_pressed() -> bool {
    META_PRESSED.load(Ordering::Acquire)
}

fn lock() {
    while LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
}

fn unlock() {
    LOCK.store(false, Ordering::Release);
}

pub fn push(ev: InputEvent) {
    match ev {
        InputEvent::MouseMove { dx, dy } => {
            LIVE_DX.fetch_add(dx, Ordering::Relaxed);
            LIVE_DY.fetch_add(dy, Ordering::Relaxed);
        }
        InputEvent::MouseAbs { x, y } => {
            let packed = (1u32 << 31) | (((x & 0x7FFF) as u32) << 15) | ((y & 0x7FFF) as u32);
            LIVE_ABS.store(packed, Ordering::Relaxed);
        }
        InputEvent::MouseButton { button, pressed } => {
            let mask = 1u32 << (button.min(7) as u32);
            if pressed {
                LIVE_MOUSE_BTNS.fetch_or(mask, Ordering::Relaxed);
            } else {
                LIVE_MOUSE_BTNS.fetch_and(!mask, Ordering::Relaxed);
            }
        }
        InputEvent::ModifiersChanged { meta, .. } => {
            META_PRESSED.store(meta, Ordering::Release);
        }
        InputEvent::KeyDown {
            key: KeyCode::Escape,
            ..
        } => {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
        InputEvent::KeyDown {
            key: KeyCode::Char('c' | 'C'),
            ctrl: true,
            ..
        } => {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
        _ => {}
    }
    lock();
    let queue = unsafe { &mut *(&raw mut QUEUE) };
    queue.push(ev);
    PENDING_EVENTS.store(queue.len() as u32, Ordering::Release);
    unlock();
}

/// Queue complete key taps together. A rejected request leaves earlier input
/// and the live cancellation flag untouched.
pub fn push_text(
    text: &str,
    to_key: fn(char) -> Option<(KeyCode, bool)>,
) -> Result<(), &'static str> {
    let mut keys = alloc::vec::Vec::new();
    for (i, ch) in text.chars().enumerate() {
        if i >= MAX_TEXT_CHARS {
            return Err("text too long");
        }
        if let Some(tap) = to_key(ch) {
            keys.push(tap);
        }
    }
    lock();
    let queue = unsafe { &mut *(&raw mut QUEUE) };
    if queue.len() + 2 * keys.len() >= QUEUE_CAP {
        unlock();
        return Err("input queue full");
    }
    for &(key, shift) in &keys {
        if key == KeyCode::Escape {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
        queue.push(InputEvent::KeyDown { key, shift, ctrl: false, alt: false });
        queue.push(InputEvent::KeyUp { key });
    }
    PENDING_EVENTS.store(queue.len() as u32, Ordering::Release);
    unlock();
    Ok(())
}

/// Drains accumulated pointer deltas for immediate mid-inference hardware cursor updates
/// while keeping the full event queue intact for Cranpose hit-testing and clicks.
pub fn take_live_pointer_delta() -> (i32, i32, Option<(u16, u16)>) {
    let dx = LIVE_DX.swap(0, Ordering::Relaxed);
    let dy = LIVE_DY.swap(0, Ordering::Relaxed);
    let abs_raw = LIVE_ABS.swap(0, Ordering::Relaxed);
    let abs = if (abs_raw & (1u32 << 31)) != 0 {
        Some((((abs_raw >> 15) & 0x7FFF) as u16, (abs_raw & 0x7FFF) as u16))
    } else {
        None
    };
    (dx, dy, abs)
}

pub fn live_mouse_buttons() -> u32 {
    LIVE_MOUSE_BTNS.load(Ordering::Relaxed)
}

pub fn pop() -> Option<InputEvent> {
    lock();
    let ev = unsafe { (*(&raw mut QUEUE)).pop() };
    if ev.is_some() {
        let cur = PENDING_EVENTS.load(Ordering::Relaxed);
        if cur > 0 {
            PENDING_EVENTS.store(cur - 1, Ordering::Release);
        }
    } else {
        PENDING_EVENTS.store(0, Ordering::Release);
    }
    unlock();
    ev
}

/// Pops the front event only if it satisfies `pred`, leaving unrelated input untouched.
pub fn pop_if(pred: impl FnOnce(InputEvent) -> bool) -> Option<InputEvent> {
    lock();
    let ev = unsafe { (*(&raw mut QUEUE)).pop_if(pred) };
    if ev.is_some() {
        let cur = PENDING_EVENTS.load(Ordering::Relaxed);
        if cur > 0 {
            PENDING_EVENTS.store(cur - 1, Ordering::Release);
        }
    }
    unlock();
    ev
}

pub fn has_pending() -> bool {
    PENDING_EVENTS.load(Ordering::Acquire) > 0
}

pub fn request_live_cancel() {
    LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
}

pub fn take_live_cancel() -> bool {
    LIVE_CANCEL_REQUESTED.swap(false, Ordering::AcqRel)
}

pub fn clear_live_cancel() {
    LIVE_CANCEL_REQUESTED.store(false, Ordering::Release);
}

/// Converts a USB HID Usage ID (Keyboard/Keypad page 0x07) + modifier byte into a KeyCode.
pub fn hid_usage_to_keycode(usage: u8, shift: bool) -> Option<KeyCode> {
    match usage {
        0x04..=0x1D => {
            let base = b'a' + (usage - 0x04);
            let ch = if shift { base.to_ascii_uppercase() } else { base } as char;
            Some(KeyCode::Char(ch))
        }
        0x1E..=0x27 => {
            const UNSHIFTED: [u8; 10] = *b"1234567890";
            const SHIFTED: [u8; 10] = *b"!@#$%^&*()";
            let idx = (usage - 0x1E) as usize;
            let b = if shift { SHIFTED[idx] } else { UNSHIFTED[idx] };
            Some(KeyCode::Char(b as char))
        }
        0x28 => Some(KeyCode::Enter),
        0x29 => Some(KeyCode::Escape),
        0x2A => Some(KeyCode::Backspace),
        0x2B => Some(KeyCode::Tab),
        0x2C => Some(KeyCode::Char(' ')),
        0x2D => Some(KeyCode::Char(if shift { '_' } else { '-' })),
        0x2E => Some(KeyCode::Char(if shift { '+' } else { '=' })),
        0x2F => Some(KeyCode::Char(if shift { '{' } else { '[' })),
        0x30 => Some(KeyCode::Char(if shift { '}' } else { ']' })),
        0x31 => Some(KeyCode::Char(if shift { '|' } else { '\\' })),
        0x33 => Some(KeyCode::Char(if shift { ':' } else { ';' })),
        0x34 => Some(KeyCode::Char(if shift { '"' } else { '\'' })),
        0x35 => Some(KeyCode::Char(if shift { '~' } else { '`' })),
        0x36 => Some(KeyCode::Char(if shift { '<' } else { ',' })),
        0x37 => Some(KeyCode::Char(if shift { '>' } else { '.' })),
        0x38 => Some(KeyCode::Char(if shift { '?' } else { '/' })),
        0x3A => Some(KeyCode::F1),
        0x3B => Some(KeyCode::F2),
        0x3C => Some(KeyCode::F3),
        0x3D => Some(KeyCode::F4),
        0x3E => Some(KeyCode::F5),
        0x3F => Some(KeyCode::F6),
        0x40 => Some(KeyCode::F7),
        0x41 => Some(KeyCode::F8),
        0x42 => Some(KeyCode::F9),
        0x43 => Some(KeyCode::F10),
        0x44 => Some(KeyCode::F11),
        0x45 => Some(KeyCode::F12),
        0x46 => Some(KeyCode::PrintScreen),
        0x68 => Some(KeyCode::F13),
        0x4A => Some(KeyCode::Home),
        0x4B => Some(KeyCode::PageUp),
        0x4C => Some(KeyCode::Delete),
        0x4D => Some(KeyCode::End),
        0x4E => Some(KeyCode::PageDown),
        0x4F => Some(KeyCode::Right),
        0x50 => Some(KeyCode::Left),
        0x51 => Some(KeyCode::Down),
        0x52 => Some(KeyCode::Up),
        _ => None,
    }
}

/// Polls COM1 serial input so headless QEMU testing or serial terminals can type into CranOS.
pub fn poll_serial() {
    for _ in 0..32 {
        let Some(b) = crate::serial::try_read_byte() else {
            break;
        };
        let key = match b {
            b'\r' | b'\n' => Some(KeyCode::Enter),
            0x08 | 0x7F => Some(KeyCode::Backspace),
            b'\t' => Some(KeyCode::Tab),
            0x14 => Some(KeyCode::Char('t')), // COM1 Ctrl+T opens Terminal.
            0x1B => Some(KeyCode::Escape),
            0x20..=0x7E => Some(KeyCode::Char(b as char)),
            _ => None,
        };
        if let Some(key) = key {
            push(InputEvent::KeyDown {
                key,
                shift: false,
                ctrl: b == 0x14,
                alt: b == 0x14,
            });
            push(InputEvent::KeyUp { key });
        }
    }
}
