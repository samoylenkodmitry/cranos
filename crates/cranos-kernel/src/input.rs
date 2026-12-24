use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use alloc::vec::Vec;
use cranos_runtime::guest_keyboard::{GuestKey, Layouts, linux_code};
use cranos_runtime::keyboard::{Keyboard, LEFT_DEAD_KEY, Layout, Modifiers, Repeat, us_key};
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
    /// A key without a character or a name in the desktop: a dead key, Insert or Menu. A guest gets it.
    Other,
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

/// A real keyboard reports keys and modifiers. Their characters come out when the desktop reads the
/// queue, so a key after a change of the layout has a character of the new layout.
#[derive(Clone, Copy)]
enum Entry {
    Event { event: InputEvent, stop_consumed: bool },
    Modifiers(Modifiers),
    Key { usage: u8, down: bool, stop_consumed: bool },
    /// A keyboard lost reports. One of them can be the release of a key.
    Lost,
}

/// An event with what only a key of a real keyboard has.
#[derive(Clone, Copy, Debug)]
pub struct KeyedEvent {
    pub event: InputEvent,
    /// USB usage of the key. The number is zero for text from another source.
    pub usage: u8,
    /// The person holds the key, and an earlier event told its press.
    pub repeat: bool,
    /// Latin letter or digit of the key while the active layout has other letters.
    latin: Option<char>,
    /// True when this Escape/Ctrl+C already cancelled an in-flight LLM turn via live cancel,
    /// so draining it from the queue preserves normal UI handling (e.g. closing popovers)
    /// without firing a duplicate `StopGeneration` on a subsequent turn.
    pub stop_consumed: bool,
}

impl KeyedEvent {
    fn new(event: InputEvent, usage: u8) -> Self {
        Self { event, usage, repeat: false, latin: None, stop_consumed: false }
    }

    /// The key as a shortcut with one letter knows it. `key` is the one of the event.
    pub fn shortcut(&self, key: KeyCode) -> KeyCode {
        match (key, self.latin) {
            (KeyCode::Char(_), Some(c)) => KeyCode::Char(c),
            _ => key,
        }
    }
}

struct RingQueue {
    buf: [Option<Entry>; QUEUE_CAP],
    head: usize,
    tail: usize,
    keyboard: Keyboard,
    repeat: Repeat,
    /// Modifiers of the last entry that a reader took.
    modifiers: Modifiers,
    /// The same for a remote keyboard.
    remote_modifiers: Modifiers,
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
            repeat: Repeat::new(),
            modifiers: Modifiers(0),
            remote_modifiers: Modifiers(0),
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
            if let Some(Entry::Event {
                event: InputEvent::MouseMove {
                    dx: ref mut pdx,
                    dy: ref mut pdy,
                },
                ..
            }) = self.buf[prev]
            {
                *pdx = pdx.saturating_add(dx);
                *pdy = pdy.saturating_add(dy);
                return;
            }
        }
        self.push_entry(Entry::Event { event: ev, stop_consumed: false });
    }

    fn push_entry(&mut self, entry: Entry) {
        let next = (self.tail + 1) % QUEUE_CAP;
        if next == self.head {
            self.head = (self.head + 1) % QUEUE_CAP;
            // Nobody reads the event. The state of the keys still follows it.
            if let Some(entry) = self.buf[next].take() {
                self.events(entry);
            }
        }
        self.buf[self.tail] = Some(entry);
        self.tail = next;
    }

    /// Fills `ready` from the queue. A dead key gives no event, so the next entry follows. The repeat of a
    /// held key comes after all entries, because one of them can be the release of the key.
    fn front(&mut self, polled_ns: u64) -> Option<KeyedEvent> {
        while self.ready.iter().all(Option::is_none) {
            self.ready = if self.head == self.tail {
                let usage = self.repeat.due(polled_ns)?;
                self.press(usage, true, false)
            } else {
                let entry = self.buf[self.head].take();
                self.head = (self.head + 1) % QUEUE_CAP;
                self.events(entry?)
            };
        }
        self.ready.iter().flatten().next().copied()
    }

    fn events(&mut self, entry: Entry) -> [Option<KeyedEvent>; 3] {
        let one = |event, stop_consumed| {
            [Some(KeyedEvent { stop_consumed, ..KeyedEvent::new(event, 0) }), None, None]
        };
        match entry {
            Entry::Event { event, stop_consumed } => {
                if let InputEvent::ModifiersChanged { shift, ctrl, alt, meta } = event {
                    self.remote_modifiers = Modifiers::new(shift, ctrl, alt, meta);
                }
                one(event, stop_consumed)
            }
            Entry::Modifiers(modifiers) => {
                self.repeat.change_modifiers(self.modifiers, modifiers);
                self.modifiers = modifiers;
                let (shift, ctrl, meta) = (modifiers.shift(), modifiers.ctrl(), modifiers.meta());
                one(InputEvent::ModifiersChanged { shift, ctrl, alt: self.alt(), meta }, false)
            }
            Entry::Key { usage, down: false, .. } => {
                self.repeat.release(usage);
                let released = self.keyboard.release(usage).map(KeyCode::Char);
                let key = named_key(usage).or(released).or_else(|| other_key(usage));
                [key.map(|key| self.keyed(InputEvent::KeyUp { key }, usage)), None, None]
            }
            Entry::Key { usage, down: true, stop_consumed }
                if self.repeat.press(usage, crate::cpu::now_nanos()) =>
            {
                self.press(usage, false, stop_consumed)
            }
            Entry::Key { .. } => [None; 3],
            Entry::Lost => {
                self.repeat = Repeat::new();
                [None; 3]
            }
        }
    }

    fn is_cancel_event(event: InputEvent) -> bool {
        matches!(
            event,
            InputEvent::KeyDown { key: KeyCode::Escape, .. }
                | InputEvent::KeyDown { key: KeyCode::Char('c' | 'C'), ctrl: true, .. }
        )
    }

    fn mark_pending_cancels_consumed(&mut self) {
        for slot in &mut self.ready {
            if let Some(ke) = slot
                && Self::is_cancel_event(ke.event)
            {
                ke.stop_consumed = true;
            }
        }
        let mut idx = self.head;
        let mut mods = self.modifiers;
        while idx != self.tail {
            if let Some(entry) = self.buf[idx].as_mut() {
                match entry {
                    Entry::Event { event, stop_consumed } if Self::is_cancel_event(*event) => {
                        *stop_consumed = true;
                    }
                    Entry::Modifiers(m) => {
                        mods = *m;
                    }
                    Entry::Key { usage, down: true, stop_consumed }
                        if named_key(*usage) == Some(KeyCode::Escape)
                            || (mods.ctrl() && self.keyboard.shortcut(*usage, false) == Some('c')) =>
                    {
                        *stop_consumed = true;
                    }
                    _ => {}
                }
            }
            idx = (idx + 1) % QUEUE_CAP;
        }
    }

    fn press(&mut self, usage: u8, repeat: bool, stop_consumed: bool) -> [Option<KeyedEvent>; 3] {
        let typed = self.keyboard.press(usage, self.modifiers);
        let (shift, ctrl, alt) = (self.modifiers.shift(), self.modifiers.ctrl(), self.alt());
        let press = |key| InputEvent::KeyDown { key, shift, ctrl, alt };
        let before = typed.before.map(KeyCode::Char);
        let key = named_key(usage).or(typed.key.map(KeyCode::Char)).or_else(|| other_key(usage));
        [
            before.map(|key| KeyedEvent::new(press(key), LEFT_DEAD_KEY)),
            before.map(|key| KeyedEvent::new(InputEvent::KeyUp { key }, LEFT_DEAD_KEY)),
            key.map(|key| KeyedEvent { repeat, stop_consumed, ..self.keyed(press(key), usage) }),
        ]
    }

    fn keyed(&self, event: InputEvent, usage: u8) -> KeyedEvent {
        KeyedEvent { latin: self.keyboard.shortcut(usage, false), ..KeyedEvent::new(event, usage) }
    }

    fn alt(&self) -> bool {
        self.modifiers.alt(self.keyboard.layout())
    }

    fn pop_if(&mut self, polled_ns: u64, pred: impl FnOnce(InputEvent) -> bool) -> Option<KeyedEvent> {
        if !pred(self.front(polled_ns)?.event) {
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
static CAPS_LOCK: AtomicBool = AtomicBool::new(false);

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
    crate::pal::event_time();
    let mut cancel = false;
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
        }
        | InputEvent::KeyDown {
            key: KeyCode::Char('c' | 'C'),
            ctrl: true,
            ..
        } => {
            cancel = true;
        }
        _ => {}
    }
    with_queue(|queue| {
        queue.push(ev);
        if cancel {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
    });
}

fn with_queue<R>(change: impl FnOnce(&mut RingQueue) -> R) -> R {
    lock();
    let queue = unsafe { &mut *(&raw mut QUEUE) };
    let result = change(queue);
    PENDING_EVENTS.store(queue.pending(), Ordering::Release);
    CAPS_LOCK.store(queue.keyboard.caps_lock(), Ordering::Release);
    unlock();
    result
}

/// State for the light of a keyboard.
pub fn caps_lock() -> bool {
    CAPS_LOCK.load(Ordering::Acquire)
}

/// Shift, Ctrl, Alt and Super that a person holds at the event of the last [`pop_key`].
pub fn held_modifiers() -> Modifiers {
    with_queue(|queue| Modifiers(queue.modifiers.0 | queue.remote_modifiers.0))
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
    with_queue(|queue| {
        queue.push_entry(Entry::Key { usage, down, stop_consumed: false });
        if down
            && (named_key(usage) == Some(KeyCode::Escape)
                || queue.reported.ctrl() && queue.keyboard.shortcut(usage, false) == Some('c'))
        {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
    });
}

/// Ends the repeat of a key, because its release can be lost.
pub fn keys_lost() {
    with_queue(|queue| queue.push_entry(Entry::Lost));
}

/// Ends the repeat of a held key. What the person sees next did not get its press.
pub fn stop_repeat() {
    with_queue(|queue| queue.repeat.stop());
}

pub fn start_layouts(layouts: Vec<Layout>, found: bool) {
    with_queue(|queue| queue.keyboard.start(layouts, found));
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
        can_switch: keyboard.layouts().len() > 1,
        caps_lock: keyboard.caps_lock(),
    })
}

/// Layouts for the guests.
pub fn layouts() -> Layouts {
    with_queue(|RingQueue { keyboard, .. }| Layouts::new(keyboard.layouts(), keyboard.layout(), keyboard.caps_lock()))
}

/// The key of the event from [`pop_key`] for a guest.
pub fn guest_key(&KeyedEvent { event, usage, repeat, .. }: &KeyedEvent) -> Option<GuestKey> {
    let (key, [shift, ctrl, alt]) = match event {
        InputEvent::KeyDown { key, shift, ctrl, alt } => (key, [shift, ctrl, alt]),
        InputEvent::KeyUp { key } => (key, [false; 3]),
        _ => return None,
    };
    let text = if let KeyCode::Char(c) = key { Some(c) } else { None };
    let us = match text {
        Some(c) if usage != 0 => us_key(usage, c, shift),
        // Text gives the character without its Shift.
        Some(c) => Some((c, shift || "!@#$%^&*()_+{}:\"~|<>?".contains(c) || c.is_ascii_uppercase())),
        None => None,
    };
    let (key, shift) = us.map_or((key, shift), |(c, shift)| (KeyCode::Char(c), shift));
    Some(GuestKey {
        usage,
        repeat,
        modifiers: if usage == 0 { Modifiers(0) } else { with_queue(|queue| queue.modifiers) },
        text,
        us_code: us_linux_code(key),
        us_modifiers: [shift, ctrl, alt],
        layouts: layouts(),
    })
}

/// Linux code of a key by its character in the US layout or by its name.
fn us_linux_code(key: KeyCode) -> Option<u32> {
    let usage = match key {
        KeyCode::Char(c) => Layout::us().find_char(c).map(|(usage, ..)| usage),
        key => (0x28..=0x68).find(|&usage| named_key(usage) == Some(key)),
    };
    usage.and_then(linux_code)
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
        queue.push(InputEvent::KeyDown { key, shift, ctrl: false, alt: false });
        queue.push(InputEvent::KeyUp { key });
        if key == KeyCode::Escape {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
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
    take(crate::cpu::now_nanos(), pred).map(|keyed| keyed.event)
}

/// Pops the front event with what only a real key has.
///
/// `polled_ns` is the time of the last look at the keyboards. A key repeats up to this time. After a
/// slow event its release can wait in the keyboard, and one pass gives one repeat.
pub fn pop_key(polled_ns: u64) -> Option<KeyedEvent> {
    take(polled_ns, |_| true)
}

fn take(polled_ns: u64, pred: impl FnOnce(InputEvent) -> bool) -> Option<KeyedEvent> {
    let taken = with_queue(|queue| queue.pop_if(polled_ns, pred));
    // The state belongs to the reader. A quick press of Super and a key may end before the read.
    if let Some(KeyedEvent { event: InputEvent::ModifiersChanged { meta, .. }, .. }) = taken {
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

pub fn live_cancel_requested() -> bool {
    LIVE_CANCEL_REQUESTED.load(Ordering::Acquire)
}

pub fn take_live_cancel() -> bool {
    if !LIVE_CANCEL_REQUESTED.load(Ordering::Acquire) {
        return false;
    }
    with_queue(|queue| {
        if LIVE_CANCEL_REQUESTED.swap(false, Ordering::AcqRel) {
            queue.mark_pending_cancels_consumed();
            true
        } else {
            false
        }
    })
}

pub fn acknowledge_live_cancel() {
    let _ = take_live_cancel();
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

/// Key that only a guest can use.
fn other_key(usage: u8) -> Option<KeyCode> {
    linux_code(usage).map(|_| KeyCode::Other)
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
