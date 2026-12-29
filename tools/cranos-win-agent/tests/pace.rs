use std::time::{Duration, Instant};

use cranos_win_agent::pace::{
    ACTIVE_TICK, ENUM_IDLE, ENUM_LAUNCHING, FAST, FIRST_FRAME_RETRY, LoopWaitInput, Pace, SLOW,
};

// Counts the pictures in some seconds. `changes(ms)` tells if a picture at this time shows a change.
fn pictures(pace: &mut Pace, start: Instant, from_ms: u64, to_ms: u64, changes: impl Fn(u64, u64) -> bool) -> u32 {
    let (mut at, mut last, mut count) = (from_ms, from_ms, 0);
    while at < to_ms {
        pace.looked(start + Duration::from_millis(at));
        if changes(last, at) {
            pace.changed();
        }
        count += 1;
        last = at;
        at += pace.pause().as_millis() as u64;
    }
    count
}

#[test]
fn a_window_that_stands_still_gets_few_pictures() {
    let start = Instant::now();
    let mut pace = Pace::awake(start);
    assert!(pictures(&mut pace, start, 0, 1000, |_, _| false) >= 30);
    assert!(pictures(&mut pace, start, 1000, 11_000, |_, _| false) <= 44);
    assert_eq!(pace.pause(), SLOW);
}

#[test]
fn a_blinking_cursor_does_not_bring_all_pictures_back() {
    let start = Instant::now();
    let mut pace = Pace::awake(start);
    pictures(&mut pace, start, 0, 3000, |_, _| false);
    let count = pictures(&mut pace, start, 3000, 13_000, |last, at| last / 530 != at / 530);
    assert!((40..=100).contains(&count), "{count}");
}

#[test]
fn a_film_and_an_input_get_all_pictures() {
    let start = Instant::now();
    let mut pace = Pace::awake(start);
    pictures(&mut pace, start, 0, 3000, |_, _| false);
    pictures(&mut pace, start, 3000, 3500, |_, _| true);
    assert_eq!(pace.pause(), FAST);
    assert!(pictures(&mut pace, start, 3500, 4500, |_, _| true) >= 29);
    pictures(&mut pace, start, 4500, 7000, |_, _| false);
    assert_eq!(pace.pause(), SLOW);
    pace = Pace::awake(start + Duration::from_secs(7));
    assert_eq!(pace.pause(), FAST);
    assert!(pictures(&mut pace, start, 7000, 8000, |_, _| false) >= 30);
}

#[test]
fn loop_wait_is_fast_during_launch_and_low_power_at_rest() {
    let idle = LoopWaitInput {
        hello_acked: true,
        has_tx_pending: false,
        has_input_pending: false,
        awaiting_win_mapped: false,
        awaiting_first_window: false,
        awaiting_first_frame: false,
        enum_remaining: ENUM_IDLE,
        next_capture_remaining: Some(SLOW),
    };
    assert!(!idle.needs_fast_timer());
    assert_eq!(idle.max_wait(), ENUM_IDLE);

    let handshake = LoopWaitInput {
        hello_acked: false,
        ..idle
    };
    assert!(handshake.needs_fast_timer());
    assert_eq!(handshake.max_wait(), ACTIVE_TICK);

    let win_mapped = LoopWaitInput {
        awaiting_win_mapped: true,
        ..idle
    };
    assert!(win_mapped.needs_fast_timer());
    assert_eq!(win_mapped.max_wait(), ACTIVE_TICK);

    let launching = LoopWaitInput {
        awaiting_first_window: true,
        ..idle
    };
    assert!(launching.needs_fast_timer());
    assert_eq!(launching.max_wait(), ENUM_LAUNCHING);

    let first_frame = LoopWaitInput {
        awaiting_first_frame: true,
        next_capture_remaining: None,
        ..idle
    };
    assert!(first_frame.needs_fast_timer());
    assert_eq!(first_frame.max_wait(), FIRST_FRAME_RETRY);

    let typing = LoopWaitInput {
        has_input_pending: true,
        ..idle
    };
    assert!(!typing.needs_fast_timer());
    assert_eq!(typing.max_wait(), ACTIVE_TICK);

    let capture_due_soon = LoopWaitInput {
        next_capture_remaining: Some(Duration::from_millis(12)),
        ..idle
    };
    assert!(!capture_due_soon.needs_fast_timer());
    assert_eq!(capture_due_soon.max_wait(), Duration::from_millis(12));
}
