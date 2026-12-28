use super::*;
use alloc::vec;

fn guest(surface: u64) -> Source {
    Source::Guest(Binding {
        instance: 1,
        surface,
    })
}

fn stereo(l: i16, r: i16) -> [u8; 4] {
    let [a, b] = l.to_le_bytes();
    let [c, d] = r.to_le_bytes();
    [a, b, c, d]
}

#[test]
fn mixed_streams_clip_once_and_cancel_independently() {
    let mut m = Mixer::new();
    let native = Source::Process(1);
    for source in [native, guest(1), guest(2)] {
        assert!(m.open(source));
        assert!(!m.open(source));
    }
    let pcm = stereo(30_000, -30_000);
    assert_eq!(m.write(0, native, &pcm.repeat(3)), Some(12));
    assert_eq!(m.write(0, guest(1), &pcm.repeat(2)), Some(8));
    assert_eq!(m.write(0, guest(2), &stereo(-31_000, 31_000)), Some(4));
    let mut frames = [[0; 2]; 2];
    m.admit(0, 0);
    m.render(&mut frames);
    assert_eq!(frames, [[29_000, -29_000], [i16::MAX, i16::MIN]]);
    assert_eq!(m.underruns, 1);
    m.close(guest(1));
    m.close(guest(2));
    assert!(m.open(guest(3)));
    assert_eq!(m.write(0, guest(1), &pcm), None);
    m.close(guest(1));
    assert_eq!(m.write(0, guest(3), &stereo(1, -2)), Some(4));
    m.admit(0, 0);
    m.render(&mut frames);
    assert_eq!(frames, [[30_001, -30_002], [0, 0]]);
    assert_eq!(m.underruns, 3);
    m.render(&mut frames);
    assert_eq!(m.underruns, 3);
}

#[test]
fn queue_is_bounded_and_drops_backlog_on_close() {
    let mut m = Mixer::new();
    for i in 0..MAX_SLOTS as u64 {
        assert!(m.open(guest(i)));
    }
    assert!(!m.open(guest(MAX_SLOTS as u64 + 1)));
    for n in [0, 1, 5, CHUNK_FRAMES * FRAME_BYTES + 4] {
        assert_eq!(m.write(0, guest(0), &vec![1; n]), None);
    }
    let bytes = [1; PACKET_BYTES];
    for _ in 0..CAPACITY / PACKET_BYTES {
        assert_eq!(m.write(0, guest(0), &bytes), Some(bytes.len()));
    }
    m.admit(0, 0);
    m.render(&mut [[0; 2]; 1]);
    assert_eq!(m.write(0, guest(0), &bytes), Some(0));
    assert_eq!(m.dropped_frames, 0);
    assert_eq!(m.write_or_drop(0, guest(0), &bytes), Some(0));
    assert_eq!(m.dropped_frames, (PACKET_BYTES / FRAME_BYTES) as u64);
    assert_eq!(m.active_sources()[0].dropped_frames, m.dropped_frames);
    assert_eq!(m.pending(), CAPACITY / FRAME_BYTES - 1);
    m.close(guest(0));
    let replacement = guest(MAX_SLOTS as u64 + 1);
    assert!(m.open(replacement));
    assert_eq!(m.pending(), 0);
    assert_eq!(m.write(0, replacement, &bytes), Some(PACKET_BYTES));
    m.admit(0, 0);
    m.render(&mut [[0; 2]; PACKET_BYTES / FRAME_BYTES]);
    m.starved(0);
    m.starved(0);
    assert_eq!(m.underruns, 1);
}

#[test]
fn first_guest_period_has_room_for_dispatch_jitter() {
    let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
    let mut cursor = Cursor::default();
    let period = PACKET_BYTES / FRAME_BYTES;
    assert_eq!(cursor.refill(size, period, period), (LEAD - period, period));
    cursor.advance(period * 2, size);
    assert_eq!(cursor.refill(size, period, period), (LEAD, period));
}

#[test]
fn a_source_joins_with_a_reserve_or_after_a_delay() {
    let mut m = Mixer::new();
    assert!(m.open(guest(0)) && m.open(guest(1)));
    let period = [1; PACKET_BYTES];
    m.write(0, guest(0), &[0; PACKET_BYTES]);
    for _ in 0..RESERVE * FRAME_BYTES / PACKET_BYTES - 1 {
        m.write(0, guest(0), &period);
    }
    m.admit(1, RESERVE);
    assert_eq!((m.pending(), m.ready()), (0, 0));
    m.write(0, guest(0), &period);
    m.write(0, guest(1), &period);
    m.admit(2, RESERVE);
    assert_eq!((m.pending(), m.ready()), (RESERVE, RESERVE));
    m.admit(2 + RESERVE_NS, RESERVE);
    assert_eq!(m.ready(), PACKET_BYTES / FRAME_BYTES);
    m.render(&mut [[0; 2]; RESERVE]);
    // The interrupted source waits again.
    m.write(0, guest(1), &period);
    m.admit(3 + RESERVE_NS, RESERVE);
    assert_eq!(m.underruns, 1);
    assert_eq!((m.pending(), m.active_sources()[1].underruns), (0, 1));
}

#[test]
fn blocks_keep_each_frame_across_the_end_of_a_queue_and_of_its_memory() {
    let frame = |i: usize| {
        [
            (i * 37 % 20_011) as i16 - 9_000,
            5_000 - (i * 53 % 9_001) as i16,
        ]
    };
    let pcm = |frames: core::ops::Range<usize>| -> alloc::vec::Vec<u8> {
        frames.map(&frame).flat_map(|[l, r]| stereo(l, r)).collect()
    };
    let mut m = Mixer::new();
    for id in [1, 2] {
        assert!(m.open(Source::Process(id)));
    }
    m.set_source_gain(Source::Process(2), 30, false);
    let mut at = 1;
    for round in 0..40 {
        // The second source ends inside a block.
        let (long, short) = (BLOCK * 7 + 5, BLOCK * 3 + round);
        m.write(0, Source::Process(1), &pcm(at..at + long));
        m.write(0, Source::Process(2), &pcm(at..at + short));
        m.admit(0, 0);
        let mut out = vec![[0; 2]; long];
        m.render_scaled(&mut out, 80, false);
        for (i, out) in out.iter().enumerate() {
            let wanted = frame(at + i).map(|x| {
                let second = if i < short {
                    i32::from(x) * 30 / 100
                } else {
                    0
                };
                ((i32::from(x) + second) * 80 / 100) as i16
            });
            // The factor of a volume has 14 bits, so the last bit can differ.
            let near = out.iter().zip(wanted).all(|(a, b)| a.abs_diff(b) <= 1);
            assert!(near, "frame {i} of round {round}: {out:?}, not {wanted:?}");
        }
        assert_eq!(m.causes.late_in_mix, round as u64 + 1);
        at += long;
    }
    assert!(at * FRAME_BYTES > CAPACITY);
}

#[test]
fn a_volume_keeps_the_sample_or_its_part() {
    for sample in [i16::MIN, -12_345, -1, 0, 1, 777, i16::MAX] {
        assert_eq!(scaled(sample, factor(100, false)), i32::from(sample));
        assert_eq!(scaled(sample, factor(0, false)), 0);
        assert_eq!(scaled(sample, factor(100, true)), 0);
        for pct in 1..100 {
            let wanted = f64::from(sample) * f64::from(pct) / 100.0;
            assert!((f64::from(scaled(sample, factor(pct, false))) - wanted).abs() < 3.0);
        }
    }
}

#[test]
fn silence_ends_at_the_first_sound_in_any_block() {
    for (length, at) in [
        (0, 0),
        (5, 5),
        (64, 64),
        (200, 200),
        (200, 0),
        (200, 63),
        (200, 64),
        (200, 199),
    ] {
        let mut bytes = vec![0; length];
        if at < length {
            bytes[at] = 1;
        }
        assert_eq!(silent(&bytes), at, "{at} of {length}");
    }
}

#[test]
fn a_full_source_waits_for_a_late_one_until_the_low_mark() {
    let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
    let mut cursor = Cursor {
        position: 0,
        queued: LEAD - 480,
    };
    assert_eq!(cursor.refill(size, 7000, 0).1, 0);
    assert_eq!(cursor.refill(size, 7000, 240), (LEAD - 480, 240));
    cursor.queued = LOW - 100;
    assert_eq!(cursor.refill(size, 7000, 0), (LOW - 100, 100));
    cursor.queued = LOW - 100;
    assert_eq!(
        cursor.refill(size, 7000, 7000),
        (LOW - 100, LEAD - LOW + 100)
    );
}

#[test]
fn dma_cursor_skips_consumed_frames_across_wrap_and_late_poll() {
    let size = super::super::PLAYBACK_BYTES / FRAME_BYTES;
    let mut c = Cursor {
        position: size - 100,
        queued: 400,
    };
    assert_eq!(c.advance(100, size), 200);
    assert_eq!(c.refill(size, 20, 20), (100 + GUARD, 20));
    assert_eq!(c.advance(4200, size), 4100);
    assert_eq!(c.queued, 0);
    assert_eq!(c.refill(size, size, size), (4200 + GUARD, LEAD - GUARD));
    assert_eq!(c.refill(size, 1000, 1000).1, 0);
}
