use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use alloc::vec::Vec;
use cranos_runtime::keyboard::{Keyboard, Layout, Modifiers, us_key};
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

impl InputEvent {
    /// Key of a press or a release.
    pub fn key(self) -> Option<KeyCode> {
        match self {
            Self::KeyDown { key, .. } | Self::KeyUp { key } => Some(key),
            _ => None,
        }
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

/// A real keyboard reports keys and modifiers. Their characters come out when the desktop reads the
/// queue, so a key after a change of the layout has a character of the new layout.
#[derive(Clone, Copy)]
enum Entry {
    Event(InputEvent),
    Modifiers(Modifiers),
    Key { usage: u8, down: bool },
}

/// An event with the USB usage of its key. The number is zero for text from another source.
type KeyedEvent = (InputEvent, u8);

struct RingQueue {
    buf: [Option<Entry>; QUEUE_CAP],
    head: usize,
    tail: usize,
    keyboard: Keyboard,
    /// Modifiers of the last entry that a reader took.
    modifiers: Modifiers,
    /// Modifiers of the last report of a keyboard.
    reported: Modifiers,
    /// Events of the last entry. A dead key can give two characters for one key.
    ready: [Option<KeyedEvent>; 3],
}

impl RingQueue {
    const fn new() -> Self {
        Self {
            buf: [None; QUEUE_CAP],
            head: 0,
            tail: 0,
            keyboard: Keyboard::new(),
            modifiers: Modifiers(0),
            reported: Modifiers(0),
            ready: [None; 3],
        }
    }

    fn len(&self) -> usize {
        (self.tail + QUEUE_CAP - self.head) % QUEUE_CAP
    }

    fn pending(&self) -> u32 {
        (self.len() + self.ready.iter().flatten().count()) as u32
    }

    fn push(&mut self, ev: InputEvent) {
        // Coalesce consecutive relative MouseMove deltas so 1000 Hz mice never overflow
        // the input ring during long prefill batches or cause backward cursor replays.
        if let InputEvent::MouseMove { dx, dy } = ev
            && self.head != self.tail
        {
            let prev = (self.tail + QUEUE_CAP - 1) % QUEUE_CAP;
            if let Some(Entry::Event(InputEvent::MouseMove {
                dx: ref mut pdx,
                dy: ref mut pdy,
            })) = self.buf[prev]
            {
                *pdx = pdx.saturating_add(dx);
                *pdy = pdy.saturating_add(dy);
                return;
            }
        }
        self.push_entry(Entry::Event(ev));
    }

    fn push_entry(&mut self, entry: Entry) {
        let next = (self.tail + 1) % QUEUE_CAP;
        if next == self.head {
            self.head = (self.head + 1) % QUEUE_CAP;
        }
        self.buf[self.tail] = Some(entry);
        self.tail = next;
    }

    /// Fills `ready` from the queue. A dead key gives no event, so the next entry follows.
    fn front(&mut self) -> Option<KeyedEvent> {
        while self.ready.iter().all(Option::is_none) {
            if self.head == self.tail {
                return None;
            }
            let entry = self.buf[self.head].take();
            self.head = (self.head + 1) % QUEUE_CAP;
            self.ready = self.events(entry?);
        }
        self.ready.iter().flatten().next().copied()
    }

    fn events(&mut self, entry: Entry) -> [Option<KeyedEvent>; 3] {
        let one = |event| [Some(event), None, None];
        match entry {
            Entry::Event(event) => one((event, 0)),
            Entry::Modifiers(modifiers) => {
                self.modifiers = modifiers;
                let (shift, ctrl, meta) = (modifiers.shift(), modifiers.ctrl(), modifiers.meta());
                one((InputEvent::ModifiersChanged { shift, ctrl, alt: self.alt(), meta }, 0))
            }
            Entry::Key { usage, down: false } => {
                let released = self.keyboard.release(usage).map(KeyCode::Char);
                let key = named_key(usage).or(released);
                [key.map(|key| (InputEvent::KeyUp { key }, usage)), None, None]
            }
            Entry::Key { usage, down: true } => {
                let typed = self.keyboard.press(usage, self.modifiers);
                let (shift, ctrl, alt) = (self.modifiers.shift(), self.modifiers.ctrl(), self.alt());
                let press = |key| InputEvent::KeyDown { key, shift, ctrl, alt };
                let before = typed.before.map(KeyCode::Char);
                let key = named_key(usage).or(typed.key.map(KeyCode::Char));
                [
                    before.map(|key| (press(key), 0)),
                    before.map(|key| (InputEvent::KeyUp { key }, 0)),
                    key.map(|key| (press(key), usage)),
                ]
            }
        }
    }

    fn alt(&self) -> bool {
        self.modifiers.alt(self.keyboard.layout())
    }

    fn pop_if(&mut self, pred: impl FnOnce(InputEvent) -> bool) -> Option<KeyedEvent> {
        let (event, _) = self.front()?;
        if !pred(event) {
            return None;
        }
        self.ready.iter_mut().find_map(Option::take)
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
    with_queue(|queue| queue.push(ev));
}

fn with_queue<R>(change: impl FnOnce(&mut RingQueue) -> R) -> R {
    lock();
    let queue = unsafe { &mut *(&raw mut QUEUE) };
    let result = change(queue);
    PENDING_EVENTS.store(queue.pending(), Ordering::Release);
    unlock();
    result
}

/// Takes the first byte of a USB keyboard report. A PS/2 keyboard builds the same byte.
pub fn push_modifiers(modifiers: u8) {
    with_queue(|queue| {
        queue.reported = Modifiers(modifiers);
        queue.push_entry(Entry::Modifiers(Modifiers(modifiers)));
    });
}

/// Takes a key of a real keyboard by its USB usage number.
pub fn push_key(usage: u8, down: bool) {
    let cancel = with_queue(|queue| {
        queue.push_entry(Entry::Key { usage, down });
        named_key(usage) == Some(KeyCode::Escape)
            || queue.reported.ctrl() && queue.keyboard.shortcut(usage, false) == Some('c')
    });
    if cancel && down {
        LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
    }
}

pub fn set_layouts(layouts: Vec<Layout>) {
    with_queue(|queue| queue.keyboard.set_layouts(layouts));
}

/// Goes to the next keyboard layout of the list.
pub fn next_layout() {
    with_queue(|queue| queue.keyboard.next_layout());
}

/// Keyboard for the menu bar and for a password field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyboardStatus {
    pub layout: Layout,
    /// The list has more than one layout.
    pub can_switch: bool,
    pub caps_lock: bool,
}

pub fn keyboard_status() -> KeyboardStatus {
    with_queue(|RingQueue { keyboard, .. }| KeyboardStatus {
        layout: keyboard.layout(),
        can_switch: keyboard.layout_count() > 1,
        caps_lock: keyboard.caps_lock(),
    })
}

/// The event for a guest that has only the US layout.
pub fn for_us_guest(event: InputEvent, usage: u8) -> InputEvent {
    match event {
        InputEvent::KeyDown { key: KeyCode::Char(c), shift, ctrl, alt } if usage != 0 => match us_key(usage, c, shift) {
            Some((c, shift)) => InputEvent::KeyDown { key: KeyCode::Char(c), shift, ctrl, alt },
            None => event,
        },
        InputEvent::KeyUp { key: KeyCode::Char(c) } if usage != 0 => match us_key(usage, c, false) {
            Some((c, _)) => InputEvent::KeyUp { key: KeyCode::Char(c) },
            None => event,
        },
        _ => event,
    }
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
    PENDING_EVENTS.store(queue.pending(), Ordering::Release);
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
    pop_if(|_| true)
}

/// Pops the front event only if it satisfies `pred`, leaving unrelated input untouched.
pub fn pop_if(pred: impl FnOnce(InputEvent) -> bool) -> Option<InputEvent> {
    take(pred).map(|(event, _)| event)
}

/// Pops the front event with the USB usage of its key, or zero for text from another source.
pub fn pop_key() -> Option<(InputEvent, u8)> {
    take(|_| true)
}

fn take(pred: impl FnOnce(InputEvent) -> bool) -> Option<KeyedEvent> {
    let taken = with_queue(|queue| queue.pop_if(pred));
    // The state belongs to the reader. A quick press of Super and a key may end before the read.
    if let Some((InputEvent::ModifiersChanged { meta, .. }, _)) = taken {
        META_PRESSED.store(meta, Ordering::Release);
    }
    taken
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

/// Key without a character, by its USB usage number.
fn named_key(usage: u8) -> Option<KeyCode> {
    match usage {
        0x28 | 0x58 => Some(KeyCode::Enter),
        0x29 => Some(KeyCode::Escape),
        0x2A => Some(KeyCode::Backspace),
        0x2B => Some(KeyCode::Tab),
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
