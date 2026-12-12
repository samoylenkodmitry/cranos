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
