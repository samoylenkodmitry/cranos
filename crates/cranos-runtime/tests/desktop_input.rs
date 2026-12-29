extern crate alloc;

#[allow(dead_code, unused_imports)]
#[path = "../../cranos-kernel/src/input/mod.rs"]
mod input;
#[allow(dead_code)]
#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;
mod serial {
    pub fn try_read_byte() -> Option<u8> {
        None
    }
}

mod pal {
    pub fn event_time() {}
}

mod cpu {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub static NOW: AtomicU64 = AtomicU64::new(0);

    pub fn now_nanos() -> u64 {
        NOW.load(Ordering::Relaxed)
    }
}

use std::sync::{Mutex, atomic::Ordering};

use input::{InputEvent, KeyCode};

static QUEUE: Mutex<()> = Mutex::new(());

fn tap(ch: char) -> Option<(KeyCode, bool)> {
    match ch {
        '\x1b' => Some((KeyCode::Escape, false)),
        _ => Some((KeyCode::Char(ch), ch.is_ascii_uppercase())),
    }
}

#[test]
fn full_text_and_busy_retries_preserve_order_and_complete_key_pairs() {
    let _queue = QUEUE.lock().unwrap_or_else(|error| error.into_inner());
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

fn at(ms: u64) -> Option<(InputEvent, bool)> {
    let now = ms * 1_000_000;
    cpu::NOW.store(now, Ordering::Relaxed);
    input::pop_key(now).map(|keyed| (keyed.event, keyed.repeat))
}

#[test]
fn a_held_key_repeats_until_its_release() {
    const A: u8 = 0x04;
    let _queue = QUEUE.lock().unwrap_or_else(|error| error.into_inner());
    let key = KeyCode::Char('a');
    let down = InputEvent::KeyDown {
        key,
        shift: false,
        ctrl: false,
        alt: false,
    };
    let press = |ms| {
        input::push_key(A, true);
        assert_eq!(at(ms), Some((down, false)));
    };
    press(1000);
    assert_eq!(at(1390), None);
    assert_eq!(at(1410), Some((down, true)));
    assert_eq!(at(1410), None);
    // The desktop was busy for a second. The key gives one repeat and not all of them.
    assert_eq!(at(2500), Some((down, true)));
    assert_eq!(at(2500), None);
    // The release waits in the queue, so no repeat comes before it.
    input::push_key(A, false);
    assert_eq!(at(9000), Some((InputEvent::KeyUp { key }, false)));
    assert_eq!(at(19_000), None);

    // The queue is full and loses the release.
    press(20_000);
    input::push_key(A, false);
    for _ in 0..2000 {
        input::push(InputEvent::MouseButton {
            button: 0,
            pressed: true,
        });
    }
    while let Some((event, _)) = at(20_010) {
        assert!(matches!(event, InputEvent::MouseButton { .. }), "{event:?}");
    }
    assert_eq!(at(30_000), None);

    // The keyboard loses a report or its cable.
    press(40_000);
    input::keys_lost();
    assert_eq!(at(50_000), None);
}

#[test]
fn live_cancel_marks_only_already_queued_stop_keys_and_survives_overflow() {
    const ESC: u8 = 0x29;
    let _queue = QUEUE.lock().unwrap_or_else(|error| error.into_inner());
    while input::pop_key(0).is_some() {}
    input::clear_live_cancel();

    // 1) Synthetic Escape + hardware Escape queued before live cancel are both marked stop_consumed,
    //    while preserving the Escape event for popovers/UI and leaving a later Escape unmarked.
    input::push(InputEvent::KeyDown {
        key: KeyCode::Escape,
        shift: false,
        ctrl: false,
        alt: false,
    });
    input::push_key(ESC, true);
    input::push_key(ESC, false);
    assert!(input::take_live_cancel());
    input::push(InputEvent::KeyDown {
        key: KeyCode::Escape,
        shift: false,
        ctrl: false,
        alt: false,
    });

    let first = input::pop_key(60_000_000_000).expect("first escape");
    assert!(matches!(
        first.event,
        InputEvent::KeyDown {
            key: KeyCode::Escape,
            ..
        }
    ));
    assert!(first.stop_consumed);

    let second = input::pop_key(60_000_000_000).expect("hardware escape down");
    assert!(matches!(
        second.event,
        InputEvent::KeyDown {
            key: KeyCode::Escape,
            ..
        }
    ));
    assert!(second.stop_consumed);

    let up = input::pop_key(60_000_000_000).expect("hardware escape up");
    assert!(matches!(
        up.event,
        InputEvent::KeyUp {
            key: KeyCode::Escape
        }
    ));

    let fresh = input::pop_key(60_000_000_000).expect("later escape");
    assert!(matches!(
        fresh.event,
        InputEvent::KeyDown {
            key: KeyCode::Escape,
            ..
        }
    ));
    assert!(!fresh.stop_consumed);
    assert!(input::take_live_cancel());

    // 2) Overflow drops the consumed Escape cleanly without affecting a subsequent Escape.
    input::push(InputEvent::KeyDown {
        key: KeyCode::Escape,
        shift: false,
        ctrl: false,
        alt: false,
    });
    assert!(input::take_live_cancel());
    for _ in 0..2000 {
        input::push(InputEvent::MouseButton {
            button: 0,
            pressed: true,
        });
    }
    while let Some(ev) = input::pop_key(60_000_000_000) {
        assert!(matches!(ev.event, InputEvent::MouseButton { .. }), "{ev:?}");
    }
    input::push(InputEvent::KeyDown {
        key: KeyCode::Escape,
        shift: false,
        ctrl: false,
        alt: false,
    });
    let after_overflow = input::pop_key(60_000_000_000).expect("escape after overflow");
    assert!(matches!(
        after_overflow.event,
        InputEvent::KeyDown {
            key: KeyCode::Escape,
            ..
        }
    ));
    assert!(!after_overflow.stop_consumed);
    input::clear_live_cancel();
}
