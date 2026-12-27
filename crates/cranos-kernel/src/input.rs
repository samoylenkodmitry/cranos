use crate::sync::SpinMutex;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use cranos_runtime::guest_keyboard::{GuestKey, Layouts, linux_code};
use cranos_runtime::kernel_bridge_winagent_net_hotpath::{
    ring_len, ring_next, ring_prev, us_ascii_hid_usage,
};
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    NamedKeyTag, SerialKeyTarget, char_implies_us_shift, decode_com1_serial_byte,
    hotkey_token_for_char, hotkey_token_for_named, named_key_from_usb_usage, pack_live_abs_pointer,
    unpack_live_abs_pointer, usb_usage_from_named_key,
};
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
    const fn named_tag(self) -> Option<NamedKeyTag> {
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

    const fn from_named_tag(tag: NamedKeyTag) -> Self {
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

// Retain the original 255 usable slots alongside a complete text request.
// The ring keeps one slot empty so head == tail always means empty.
const QUEUE_CAP: usize = 256 + 2 * MAX_TEXT_CHARS;

#[derive(Clone, Copy)]
enum Entry {
    Event {
        event: InputEvent,
        stop_consumed: bool,
    },
    Modifiers(Modifiers),
    Key {
        usage: u8,
        down: bool,
        stop_consumed: bool,
    },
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
    latin: Option<char>,
    /// True when this Escape/Ctrl+C already cancelled an in-flight LLM turn via live cancel,
    /// so draining it from the queue preserves normal UI handling (e.g. closing popovers)
    /// without firing a duplicate `StopGeneration` on a subsequent turn.
    pub stop_consumed: bool,
}

impl KeyedEvent {
    fn new(event: InputEvent, usage: u8) -> Self {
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

struct RingQueue {
    buf: [Option<Entry>; QUEUE_CAP],
    head: usize,
    tail: usize,
    keyboard: Keyboard,
    repeat: Repeat,
    modifiers: Modifiers,
    remote_modifiers: Modifiers,
    reported: Modifiers,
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
        ring_len(self.head, self.tail, QUEUE_CAP)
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
            let prev = ring_prev(self.tail, QUEUE_CAP);
            if let Some(Entry::Event {
                event:
                    InputEvent::MouseMove {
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
        self.push_entry(Entry::Event {
            event: ev,
            stop_consumed: false,
        });
    }

    fn push_entry(&mut self, entry: Entry) {
        let next = ring_next(self.tail, QUEUE_CAP);
        if next == self.head {
            self.head = ring_next(self.head, QUEUE_CAP);
            // Nobody reads the event. The state of the keys still follows it.
            if let Some(entry) = self.buf[next].take() {
                self.events(entry);
            }
        }
        self.buf[self.tail] = Some(entry);
        self.tail = next;
    }

    fn front(&mut self, polled_ns: u64) -> Option<KeyedEvent> {
        while self.ready.iter().all(Option::is_none) {
            self.ready = if self.head == self.tail {
                let usage = self.repeat.due(polled_ns)?;
                self.press(usage, true, false)
            } else {
                let entry = self.buf[self.head].take();
                self.head = ring_next(self.head, QUEUE_CAP);
                self.events(entry?)
            };
        }
        self.ready.iter().flatten().next().copied()
    }

    fn events(&mut self, entry: Entry) -> [Option<KeyedEvent>; 3] {
        let one = |event, stop_consumed| {
            [
                Some(KeyedEvent {
                    stop_consumed,
                    ..KeyedEvent::new(event, 0)
                }),
                None,
                None,
            ]
        };
        match entry {
            Entry::Event {
                event,
                stop_consumed,
            } => {
                if let InputEvent::ModifiersChanged {
                    shift,
                    ctrl,
                    alt,
                    meta,
                } = event
                {
                    self.remote_modifiers = Modifiers::new(shift, ctrl, alt, meta);
                }
                one(event, stop_consumed)
            }
            Entry::Modifiers(modifiers) => {
                self.repeat.change_modifiers(self.modifiers, modifiers);
                self.modifiers = modifiers;
                let (shift, ctrl, meta) = (modifiers.shift(), modifiers.ctrl(), modifiers.meta());
                one(
                    InputEvent::ModifiersChanged {
                        shift,
                        ctrl,
                        alt: self.alt(),
                        meta,
                    },
                    false,
                )
            }
            Entry::Key {
                usage, down: false, ..
            } => {
                self.repeat.release(usage);
                let released = self.keyboard.release(usage).map(KeyCode::Char);
                let key = named_key(usage).or(released).or_else(|| other_key(usage));
                [
                    key.map(|key| self.keyed(InputEvent::KeyUp { key }, usage)),
                    None,
                    None,
                ]
            }
            Entry::Key {
                usage,
                down: true,
                stop_consumed,
            } if self.repeat.press(usage, crate::cpu::now_nanos()) => {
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
            InputEvent::KeyDown {
                key: KeyCode::Escape,
                ..
            } | InputEvent::KeyDown {
                key: KeyCode::Char('c' | 'C'),
                ctrl: true,
                ..
            }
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
                    Entry::Event {
                        event,
                        stop_consumed,
                    } if Self::is_cancel_event(*event) => {
                        *stop_consumed = true;
                    }
                    Entry::Modifiers(m) => {
                        mods = *m;
                    }
                    Entry::Key {
                        usage,
                        down: true,
                        stop_consumed,
                    } if named_key(*usage) == Some(KeyCode::Escape)
                        || (mods.ctrl() && self.keyboard.shortcut(*usage, false) == Some('c')) =>
                    {
                        *stop_consumed = true;
                    }
                    _ => {}
                }
            }
            idx = ring_next(idx, QUEUE_CAP);
        }
    }

    fn press(&mut self, usage: u8, repeat: bool, stop_consumed: bool) -> [Option<KeyedEvent>; 3] {
        let typed = self.keyboard.press(usage, self.modifiers);
        let (shift, ctrl, alt) = (self.modifiers.shift(), self.modifiers.ctrl(), self.alt());
        let press = |key| InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        };
        let before = typed.before.map(KeyCode::Char);
        let key = named_key(usage)
            .or(typed.key.map(KeyCode::Char))
            .or_else(|| other_key(usage));
        [
            before.map(|key| KeyedEvent::new(press(key), LEFT_DEAD_KEY)),
            before.map(|key| KeyedEvent::new(InputEvent::KeyUp { key }, LEFT_DEAD_KEY)),
            key.map(|key| KeyedEvent {
                repeat,
                stop_consumed,
                ..self.keyed(press(key), usage)
            }),
        ]
    }

    fn keyed(&self, event: InputEvent, usage: u8) -> KeyedEvent {
        KeyedEvent {
            latin: self.keyboard.shortcut(usage, false),
            ..KeyedEvent::new(event, usage)
        }
    }

    fn alt(&self) -> bool {
        self.modifiers.alt(self.keyboard.layout())
    }

    fn pop_if(
        &mut self,
        polled_ns: u64,
        pred: impl FnOnce(InputEvent) -> bool,
    ) -> Option<KeyedEvent> {
        if !pred(self.front(polled_ns)?.event) {
            return None;
        }
        self.ready.iter_mut().find_map(Option::take)
    }
}

static QUEUE: SpinMutex<RingQueue> = SpinMutex::new(RingQueue::new());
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

pub fn push(ev: InputEvent) {
    crate::pal::event_time();
    let mut cancel = false;
    match ev {
        InputEvent::MouseMove { dx, dy } => {
            LIVE_DX.fetch_add(dx, Ordering::Relaxed);
            LIVE_DY.fetch_add(dy, Ordering::Relaxed);
        }
        InputEvent::MouseAbs { x, y } => {
            LIVE_ABS.store(pack_live_abs_pointer(x, y), Ordering::Relaxed);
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
    let mut queue = QUEUE.lock();
    let result = change(&mut queue);
    PENDING_EVENTS.store(queue.pending(), Ordering::Release);
    CAPS_LOCK.store(queue.keyboard.caps_lock(), Ordering::Release);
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
        queue.push_entry(Entry::Key {
            usage,
            down,
            stop_consumed: false,
        });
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

pub fn start_layouts(layouts: Vec<Layout>) {
    with_queue(|queue| queue.keyboard.start(layouts));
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
    with_queue(|RingQueue { keyboard, .. }| {
        Layouts::new(keyboard.layouts(), keyboard.layout(), keyboard.caps_lock())
    })
}

/// The key of the event from [`pop_key`] for a guest.
pub fn guest_key(
    &KeyedEvent {
        event,
        usage,
        repeat,
        ..
    }: &KeyedEvent,
) -> Option<GuestKey> {
    let (key, [shift, ctrl, alt]) = match event {
        InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        } => (key, [shift, ctrl, alt]),
        InputEvent::KeyUp { key } => (key, [false; 3]),
        _ => return None,
    };
    let text = if let KeyCode::Char(c) = key {
        Some(c)
    } else {
        None
    };
    let us = match text {
        Some(c) if usage != 0 => us_key(usage, c, shift),
        // Text gives the character without its Shift.
        Some(c) => Some((c, shift || char_implies_us_shift(c))),
        None => None,
    };
    let (key, shift) = us.map_or((key, shift), |(c, shift)| (KeyCode::Char(c), shift));
    let (modifiers, layouts) = with_queue(|queue| {
        let mods = if usage == 0 {
            Modifiers(0)
        } else {
            queue.modifiers
        };
        let l = Layouts::new(
            queue.keyboard.layouts(),
            queue.keyboard.layout(),
            queue.keyboard.caps_lock(),
        );
        (mods, l)
    });
    Some(GuestKey {
        usage,
        repeat,
        modifiers,
        text,
        us_code: us_linux_code(key),
        us_modifiers: [shift, ctrl, alt],
        layouts,
    })
}

fn us_linux_code(key: KeyCode) -> Option<u32> {
    let usage = match key {
        KeyCode::Char(c) => {
            us_ascii_hid_usage(c).or_else(|| Layout::us().find_char(c).map(|(usage, ..)| usage))
        }
        key => key.named_tag().map(usb_usage_from_named_key),
    };
    usage.and_then(linux_code)
}

/// Queue complete key taps together. A rejected request leaves earlier input
/// and the live cancellation flag untouched.
pub fn push_text(
    text: &str,
    to_key: fn(char) -> Option<(KeyCode, bool)>,
) -> Result<(), &'static str> {
    let mut keys = [(KeyCode::Other, false); MAX_TEXT_CHARS];
    let mut count = 0usize;
    for (i, ch) in text.chars().enumerate() {
        if i >= MAX_TEXT_CHARS {
            return Err("text too long");
        }
        if let Some(tap) = to_key(ch) {
            keys[count] = tap;
            count += 1;
        }
    }
    let mut queue = QUEUE.lock();
    if queue.len() + 2 * count >= QUEUE_CAP {
        return Err("input queue full");
    }
    for &(key, shift) in &keys[..count] {
        queue.push(InputEvent::KeyDown {
            key,
            shift,
            ctrl: false,
            alt: false,
        });
        queue.push(InputEvent::KeyUp { key });
        if key == KeyCode::Escape {
            LIVE_CANCEL_REQUESTED.store(true, Ordering::Release);
        }
    }
    PENDING_EVENTS.store(queue.pending(), Ordering::Release);
    Ok(())
}

/// Drains accumulated pointer deltas for immediate mid-inference hardware cursor updates
/// while keeping the full event queue intact for Cranpose hit-testing and clicks.
pub fn take_live_pointer_delta() -> (i32, i32, Option<(u16, u16)>) {
    let dx = LIVE_DX.swap(0, Ordering::Relaxed);
    let dy = LIVE_DY.swap(0, Ordering::Relaxed);
    let abs = unpack_live_abs_pointer(LIVE_ABS.swap(0, Ordering::Relaxed));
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
    if let Some(KeyedEvent {
        event: InputEvent::ModifiersChanged { meta, .. },
        ..
    }) = taken
    {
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

fn named_key(usage: u8) -> Option<KeyCode> {
    named_key_from_usb_usage(usage).map(KeyCode::from_named_tag)
}

fn other_key(usage: u8) -> Option<KeyCode> {
    linux_code(usage).map(|_| KeyCode::Other)
}

/// Polls COM1 serial input so headless QEMU testing or serial terminals can type into CranOS.
pub fn poll_serial() {
    for _ in 0..32 {
        let Some(b) = crate::serial::try_read_byte() else {
            break;
        };
        if let Some(action) = decode_com1_serial_byte(b) {
            let key = match action.key {
                SerialKeyTarget::Char(c) => KeyCode::Char(c),
                SerialKeyTarget::Named(tag) => KeyCode::from_named_tag(tag),
            };
            push(InputEvent::KeyDown {
                key,
                shift: false,
                ctrl: action.ctrl_alt,
                alt: action.ctrl_alt,
            });
            push(InputEvent::KeyUp { key });
        }
    }
}
