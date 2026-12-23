//! The attempts to restore a lost output must not keep the desktop core busy.
use cranos_runtime::audio::retry::{Attempt, PROOF_NS, Retry};

const MS: u64 = 1_000_000;
const SECOND: u64 = 1_000 * MS;

/// Poll each millisecond until the next attempt. Return the pause in milliseconds.
fn pause(retry: &Retry, now: &mut u64) -> u64 {
    let start = *now;
    while !retry.is_due(*now) {
        *now += MS;
        assert!(*now - start <= 120 * SECOND, "no attempt");
    }
    (*now - start) / MS
}

fn play(retry: &mut Retry, now: &mut u64, time: u64) {
    for _ in 0..time / (10 * MS) {
        *now += 10 * MS;
        retry.playing(*now);
    }
}

#[test]
fn a_device_that_never_answers_gets_fewer_attempts() {
    let (mut retry, mut now) = (Retry::new(), SECOND);
    assert!(!retry.is_due(now));
    assert!(retry.lose(now));
    let mut pauses = Vec::new();
    for _ in 0..11 {
        pauses.push(pause(&retry, &mut now));
        retry.tried(now, Attempt::Failed);
        assert!(!retry.lose(now), "a lost output is lost once");
    }
    assert_eq!(pauses, [0, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 60_000, 60_000, 60_000]);
}

#[test]
fn an_empty_slot_keeps_the_short_pause() {
    let (mut retry, mut now) = (Retry::new(), SECOND);
    retry.lose(now);
    assert_eq!(pause(&retry, &mut now), 0);
    for _ in 0..200 {
        retry.tried(now, Attempt::Empty);
        assert_eq!(pause(&retry, &mut now), 500);
    }
    // The empty slot did not raise the pause for the returned device.
    retry.tried(now, Attempt::Failed);
    assert_eq!(pause(&retry, &mut now), 500);
    retry.tried(now, Attempt::Restored);
    assert!(!retry.is_due(now + 1_000 * SECOND));
}

#[test]
fn a_device_that_fails_after_each_restoration_gets_fewer_attempts() {
    let (mut retry, mut now) = (Retry::new(), SECOND);
    let mut pauses = Vec::new();
    for _ in 0..10 {
        assert!(retry.lose(now));
        pauses.push(pause(&retry, &mut now));
        retry.tried(now, Attempt::Restored);
        // Time without playback proves nothing.
        play(&mut retry, &mut now, SECOND);
        now += 1_000 * SECOND;
        play(&mut retry, &mut now, PROOF_NS - 2 * SECOND);
    }
    assert_eq!(pauses, [0, 500, 1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 60_000, 60_000]);
    retry.lose(now);
    pause(&retry, &mut now);
    retry.tried(now, Attempt::Restored);
    play(&mut retry, &mut now, PROOF_NS + SECOND);
    retry.lose(now);
    assert_eq!(pause(&retry, &mut now), 0, "a repaired output starts again at once");
}
