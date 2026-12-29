use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_keyboard::{GuestKey, Layouts, linux_code};
use cranos_runtime::kernel_bridge_winagent_net_hotpath::us_ascii_hid_usage;
use cranos_runtime::kernel_naga_net_input_pal_hotpath::{
    char_implies_us_shift, usb_usage_from_named_key,
};
use cranos_runtime::keyboard::{Layout, Modifiers, us_key};

use super::keys::{InputEvent, KeyCode, KeyedEvent};
use super::live::CAPS_LOCK;
use super::ring::{RingQueue, with_queue};

/// State for the light of a keyboard.
pub fn caps_lock() -> bool {
    CAPS_LOCK.load(Ordering::Acquire)
}

/// Shift, Ctrl, Alt and Super that a person holds at the event of the last [`super::pop_key`].
pub fn held_modifiers() -> Modifiers {
    with_queue(|queue| Modifiers(queue.modifiers.0 | queue.remote_modifiers.0))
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

/// The key of the event from [`super::pop_key`] for a guest.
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
