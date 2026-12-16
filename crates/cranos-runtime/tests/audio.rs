use cranos_runtime::{audio::*, service::INVALID};
use sha2::{Digest, Sha256};

#[test]
fn audio_requires_an_exact_unambiguous_installation() {
    let row = format!("ONE.ELF {:x}", Sha256::digest(b"Music"));
    assert!(permitted(&row, "ONE.ELF", b"Music"));
    assert!(!permitted(&row, "TWO.ELF", b"Music"));
    assert!(!permitted(&row, "ONE.ELF", b"Upgrade"));
    for policy in [
        "".into(),
        format!("{row}\n{row}"),
        format!("{row} extra"),
        format!("{row}\nTWO.ELF short"),
        format!("{row}{}", " ".repeat(4096)),
    ] {
        assert!(!permitted(&policy, "ONE.ELF", b"Music"));
    }
}

#[test]
fn output_cannot_read_outside_the_submitted_stereo_frames() {
    let buffer = vec![42; FRAME_BYTES * MAX_FRAMES];
    assert_eq!(pcm(1, &buffer).unwrap(), &buffer[..4]);
    assert_eq!(pcm(MAX_FRAMES, &buffer).unwrap(), buffer);
    assert_eq!(pcm(MAX_FRAMES, &buffer[1..]), Err(INVALID));
    for count in [0, MAX_FRAMES + 1, usize::MAX] {
        assert_eq!(pcm(count, &buffer), Err(INVALID));
    }
}

#[test]
fn loopback_preserves_long_clips_clock_and_partial_tail() {
    let mut mirror = Loopback::new();
    for bytes in [MAX_FRAMES * FRAME_BYTES, PLAYBACK_BYTES] {
        let clip: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
        let mut received = Vec::new();
        mirror.start(&clip, 1);
        mirror.poll(0, |_, _| panic!("early playback"));
        for now in (1..3_000_000_000).step_by(8_333_333) {
            mirror.poll(now, |time, packet| {
                assert_eq!(
                    time,
                    1 + received.len() as u64 / PACKET_BYTES as u64 * 5_000_000
                );
                assert!(time <= now);
                received.extend_from_slice(packet);
            });
        }
        assert_eq!(received.len(), bytes);
        assert_eq!(received, clip);
        assert_eq!(mirror.skipped_frames, 0);
    }
}

#[test]
fn loopback_replaces_cancels_and_rejects_invalid_clips() {
    let mut mirror = Loopback::new();
    mirror.start(&[1; PACKET_BYTES * 2], 0);
    mirror.start(&[2; PACKET_BYTES * 2], 1);
    let mut count = 0;
    mirror.poll(1, |t, bytes| {
        assert_eq!(t, 1);
        assert_eq!(bytes, &[2; PACKET_BYTES]);
        count += 1;
    });
    assert_eq!(count, 1);
    mirror.stop();
    mirror.poll(5_000_001, |_, _| panic!("cancelled clip"));
    for invalid in [vec![1; 9], vec![2; PLAYBACK_BYTES + FRAME_BYTES]] {
        mirror.start(&invalid, 0);
        mirror.poll(1, |_, _| panic!("invalid clip"));
    }
}

#[test]
fn loopback_bounds_recovery_and_counts_late_samples_once() {
    let mut mirror = Loopback::new();
    mirror.start(&[1; PACKET_BYTES * 20], 0);
    let mut times = Vec::new();
    mirror.poll(50_000_000, |time, _| times.push(time));
    assert_eq!(times, [35_000_000, 40_000_000, 45_000_000, 50_000_000]);
    mirror.poll(50_000_000, |_, _| panic!("duplicate"));
    assert_eq!(mirror.skipped_frames, 7 * 240);
    mirror.poll(u64::MAX, |_, _| panic!("expired"));
    assert_eq!(mirror.skipped_frames, 16 * 240);
}
