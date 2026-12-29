use core::sync::atomic::Ordering;

use cranos_runtime::kernel_naga_net_input_pal_hotpath::pack_live_abs_pointer;
use cranos_runtime::keyboard::Modifiers;
use cranos_runtime::surface::MAX_TEXT_CHARS;

use super::keys::{InputEvent, KeyCode, KeyedEvent, named_key};
use super::live::{
    LIVE_ABS, LIVE_CANCEL_REQUESTED, LIVE_DX, LIVE_DY, LIVE_MOUSE_BTNS, META_PRESSED,
};
use super::ring::{Entry, PENDING_EVENTS, QUEUE, QUEUE_CAP, with_queue};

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

pub fn pop() -> Option<InputEvent> {
    pop_if(|_| true)
}

fn pop_if(pred: impl FnOnce(InputEvent) -> bool) -> Option<InputEvent> {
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
