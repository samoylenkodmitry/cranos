//! Exercise the kernel input ring without a device or a serial port.
extern crate alloc;

#[allow(dead_code)]
#[path = "../../cranos-kernel/src/input.rs"]
mod input;
mod serial {
    pub fn try_read_byte() -> Option<u8> {
        None
    }
}

use input::{InputEvent, KeyCode};

fn tap(ch: char) -> Option<(KeyCode, bool)> {
    match ch {
        '\x1b' => Some((KeyCode::Escape, false)),
        _ => Some((KeyCode::Char(ch), ch.is_ascii_uppercase())),
    }
}

#[test]
fn full_text_and_busy_retries_preserve_order_and_complete_key_pairs() {
    let text = "AbéZ".repeat(64);
    let prior = InputEvent::MouseButton {
        button: 0,
        pressed: true,
    };
    // Keep all 255 ordinary slots occupied. The last tap wraps the ring
    // after the retry below.
    for _ in 0..255 {
        input::push(prior);
    }
    assert_eq!(input::push_text(&text, tap), Ok(()));
    assert!(input::has_pending());
    assert_eq!(
        input::push_text(&"\x1b".repeat(256), tap),
        Err("input queue full")
    );
    assert!(!input::take_live_cancel());
    for _ in 0..255 {
        assert_eq!(input::pop(), Some(prior));
    }
    for ch in text.chars() {
        let (key, shift) = tap(ch).unwrap();
        assert_eq!(
            input::pop(),
            Some(InputEvent::KeyDown {
                key,
                shift,
                ctrl: false,
                alt: false
            })
        );
        assert_eq!(input::pop(), Some(InputEvent::KeyUp { key }));
    }
    assert!(!input::has_pending());
    assert_eq!(
        input::push_text(&"X".repeat(257), tap),
        Err("text too long")
    );
    assert_eq!(input::pop(), None);
    assert_eq!(input::push_text("\x1b", tap), Ok(()));
    assert!(input::take_live_cancel());
    assert!(matches!(
        input::pop(),
        Some(InputEvent::KeyDown {
            key: KeyCode::Escape,
            ..
        })
    ));
    assert_eq!(
        input::pop(),
        Some(InputEvent::KeyUp {
            key: KeyCode::Escape
        })
    );
    assert!(!input::has_pending());
    input::push(InputEvent::MouseMove { dx: 2, dy: 1 });
    input::push(InputEvent::MouseMove { dx: 1, dy: 3 });
    assert_eq!(input::pop(), Some(InputEvent::MouseMove { dx: 3, dy: 4 }));
    assert!(!input::has_pending());
}
