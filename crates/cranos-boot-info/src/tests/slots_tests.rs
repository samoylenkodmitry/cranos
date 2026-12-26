extern crate std;
use super::*;
use std::{format, string::String};

fn manifest(tries: &str, promoted: u8, size: usize) -> String {
    format!(
        "tries={tries}\r\npromoted={promoted}\r\nsize={size}\r\nsha256={}\r\n",
        "cd".repeat(32)
    )
}

#[test]
fn prefix_and_digest() {
    assert_eq!(core::mem::offset_of!(BootInfoV2, prefix), 0);
    assert_eq!(
        core::mem::offset_of!(BootInfoV2, update),
        size_of::<BootInfo>()
    );
    assert_eq!(
        sha256(b"abc"),
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad
        ]
    );
}

#[test]
fn limits_and_legacy() {
    for n in [256 * 1024, 128 * 1024 * 1024] {
        let old = Candidate::decode(manifest("0", 1, n).as_bytes()).unwrap();
        assert!(old.promoted);
        assert_eq!(old.image.size, n);
        assert_eq!(old.image.hash, [0xcd; 32]);
        assert_eq!(
            Candidate::decode(manifest("5", 0, n).as_bytes())
                .unwrap()
                .tries,
            5
        );
    }
    for raw in [
        manifest("1", 0, MIN_IMAGE - 1),
        manifest("1", 0, MAX_IMAGE + 1),
        manifest("0", 0, 0),
        manifest("1", 1, MIN_IMAGE),
        manifest("6", 0, MIN_IMAGE),
        manifest("1/2", 0, MIN_IMAGE),
        manifest("0/0", 1, MIN_IMAGE),
        manifest("4294967297", 0, MIN_IMAGE),
        manifest("1", 0, MIN_IMAGE) + "tries=1\n",
        manifest("1", 0, MIN_IMAGE) + "bad\n",
        manifest("1", 0, MIN_IMAGE).replace("promoted=0\r\n", ""),
        manifest("1", 0, MIN_IMAGE).replace("cd", "ø"),
        manifest("1", 0, MIN_IMAGE) + &" ".repeat(MAX_META),
    ] {
        assert!(Candidate::decode(raw.as_bytes()).is_none(), "{raw}");
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Failure {
    None,
    Seek,
    Write,
    Short,
    Flush,
    Close,
    Stale,
    Truncated,
}

impl TrialFile for Failure {
    fn seek(&mut self, offset: usize) -> Option<()> {
        assert_eq!(offset, 6);
        (*self != Self::Seek).then_some(())
    }
    fn write(&mut self, count: &[u8]) -> Option<usize> {
        assert!(count == b"1" || count == b"1/1");
        (*self != Self::Write).then_some(count.len() - usize::from(*self == Self::Short))
    }
    fn flush(&mut self) -> Option<()> {
        (*self != Self::Flush).then_some(())
    }
    fn close(self) -> Option<()> {
        (self != Self::Close).then_some(())
    }
}

#[test]
fn trial_requires_a_durable_debit() {
    use Failure::*;
    for error in [None, Seek, Write, Short, Flush, Close, Stale, Truncated] {
        let mut text = manifest("2", 0, MIN_IMAGE).into_bytes();
        let meta = Candidate::decode(&text).unwrap();
        let result = meta.consume(&mut text, error, |buf| {
            let saved = manifest(if error == Stale { "2" } else { "1" }, 0, MIN_IMAGE);
            buf[..saved.len()].copy_from_slice(saved.as_bytes());
            Some(saved.len() - usize::from(error == Truncated))
        });
        assert_eq!(result.is_some(), error == None);
        if result.is_some() {
            assert_eq!(text, manifest("1", 0, MIN_IMAGE).as_bytes());
        }
    }
}

#[test]
fn mirrored_count_cannot_tear() {
    let mut text = manifest("2/2", 0, MIN_IMAGE).into_bytes();
    let meta = Candidate::decode(&text).unwrap();
    let saved = manifest("1/1", 0, MIN_IMAGE);
    assert!(
        meta.consume(&mut text, Failure::None, |buf| {
            buf[..saved.len()].copy_from_slice(saved.as_bytes());
            Some(saved.len())
        })
        .is_some()
    );
    assert_eq!(Candidate::decode(&text).unwrap().tries, 1);
    text[6] = b'2';
    assert!(Candidate::decode(&text).is_none());

    // Desynchronized mirrored buffer must fail consume without mutating disk.
    let mut torn = manifest("2/2", 0, MIN_IMAGE).into_bytes();
    let torn_meta = Candidate::decode(&torn).unwrap();
    torn[8] = b'1';
    assert!(
        torn_meta
            .consume(&mut torn, Failure::None, |_| Some(0))
            .is_none()
    );
}

#[test]
fn health_belongs_to_one_image_and_one_attempt() {
    let raw = manifest("0", 0, MIN_IMAGE);
    let raw = raw.as_bytes();
    let image = Candidate::decode(raw).unwrap().image;
    let boot = BootUpdate::trial(3, image.hash, raw);
    let zero_gen = BootUpdate::trial(0, image.hash, raw);
    let previous = BootUpdate::trial(2, image.hash, raw);
    let stable = BootUpdate::verified(3, image.hash);
    assert!(boot.can_promote(Some(&boot), raw, image));
    assert!(!zero_gen.can_promote(Some(&zero_gen), raw, image));
    assert!(!boot.can_promote(None, raw, image));
    assert!(!boot.can_promote(Some(&previous), raw, image));
    assert!(!stable.can_promote(Some(&stable), raw, image));
    assert!(!boot.can_promote(Some(&boot), manifest("1", 0, MIN_IMAGE).as_bytes(), image));
    assert!(!boot.can_promote(
        Some(&boot),
        raw,
        Image {
            hash: [1; 32],
            ..image
        }
    ));
}

#[test]
fn torn_commit_cannot_displace_previous_generation() {
    let first = Stable {
        image: Image {
            size: MAX_IMAGE,
            hash: [0x55; 32],
        },
        generation: 4,
    };
    let second = Stable {
        generation: 5,
        ..first
    };
    let bytes = second.encode();
    assert_eq!(newest_first(&[Some(first), Stable::decode(&bytes)]), [1, 0]);
    for i in 0..bytes.len() {
        assert_eq!(Stable::decode(&bytes[..i]), None);
        let mut corrupt = bytes;
        corrupt[i] ^= 1;
        assert_eq!(Stable::decode(&corrupt), None);
        assert_eq!(
            newest_first(&[Some(first), Stable::decode(&corrupt)]),
            [0, 1]
        );
    }
}
