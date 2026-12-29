use core::sync::atomic::{AtomicU32, Ordering};

use cranos_runtime::kernel_bridge_winagent_net_hotpath::{ring_len, ring_next, ring_prev};
use cranos_runtime::keyboard::{Keyboard, LEFT_DEAD_KEY, Modifiers, Repeat};
use cranos_runtime::surface::MAX_TEXT_CHARS;

use crate::sync::SpinMutex;

use super::keys::{InputEvent, KeyCode, KeyedEvent, named_key, other_key};
use super::live::CAPS_LOCK;

// Retain the original 255 usable slots alongside a complete text request.
// The ring keeps one slot empty so head == tail always means empty.
pub(super) const QUEUE_CAP: usize = 256 + 2 * MAX_TEXT_CHARS;

#[derive(Clone, Copy)]
pub(super) enum Entry {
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

pub(super) struct RingQueue {
    buf: [Option<Entry>; QUEUE_CAP],
    head: usize,
    tail: usize,
    pub(super) keyboard: Keyboard,
    pub(super) repeat: Repeat,
    pub(super) modifiers: Modifiers,
    pub(super) remote_modifiers: Modifiers,
    pub(super) reported: Modifiers,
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

    pub(super) fn len(&self) -> usize {
        ring_len(self.head, self.tail, QUEUE_CAP)
    }

    pub(super) fn pending(&self) -> u32 {
        (self.len() + self.ready.iter().flatten().count()) as u32
    }

    pub(super) fn push(&mut self, ev: InputEvent) {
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

    pub(super) fn push_entry(&mut self, entry: Entry) {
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

    pub(super) fn mark_pending_cancels_consumed(&mut self) {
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

    pub(super) fn pop_if(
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

pub(super) static QUEUE: SpinMutex<RingQueue> = SpinMutex::new(RingQueue::new());
pub(super) static PENDING_EVENTS: AtomicU32 = AtomicU32::new(0);

pub(super) fn with_queue<R>(change: impl FnOnce(&mut RingQueue) -> R) -> R {
    let mut queue = QUEUE.lock();
    let result = change(&mut queue);
    PENDING_EVENTS.store(queue.pending(), Ordering::Release);
    CAPS_LOCK.store(queue.keyboard.caps_lock(), Ordering::Release);
    result
}
