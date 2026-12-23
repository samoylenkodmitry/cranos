use cranos_runtime::process::{self, IMAGE_END, IMAGE_START, frame_reply, frame_size};

fn image() -> Vec<u8> {
    let mut b = vec![0; 192];
    b[..6].copy_from_slice(b"\x7fELF\x02\x01");
    b[16..20].copy_from_slice(&[2, 0, 62, 0]);
    b[24..32].copy_from_slice(&IMAGE_START.to_le_bytes());
    b[32..40].copy_from_slice(&64u64.to_le_bytes());
    b[54..58].copy_from_slice(&[56, 0, 2, 0]);
    for (off, flags, addr) in [(64, 5, IMAGE_START), (120, 6, IMAGE_START + 8192)] {
        b[off] = 1;
        b[off + 4] = flags;
        for (i, field) in [(8, 176u64), (16, addr), (32, 16), (40, 4096)] {
            b[off + i..off + i + 8].copy_from_slice(&field.to_le_bytes());
        }
    }
    b
}

#[test]
fn static_images_keep_code_and_private_data_on_distinct_pages() {
    let base = image();
    let parsed = process::image(&base).unwrap();
    assert_eq!(parsed.entry, IMAGE_START);
    assert!(parsed.segments[0].executable && !parsed.segments[0].writable);
    assert!(!parsed.segments[1].executable && parsed.segments[1].writable);
    for cut in 0..base.len() {
        assert!(process::image(&base[..cut]).is_err());
    }
    for (at, value) in [
        (16, 3),
        (68, 7),
        (24, IMAGE_START + 16),
        (24, IMAGE_START + 8192),
        (136, IMAGE_START),
        (136, IMAGE_START + 4097),
        (136, IMAGE_END),
        (136, u64::MAX),
        (128, u64::MAX),
        (160, u64::MAX),
    ] {
        let mut wrong = base.clone();
        if at == 16 || at == 68 {
            wrong[at] = value as u8;
        } else {
            wrong[at..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        assert!(process::image(&wrong).is_err(), "accepted {at} {value}");
    }
}

#[test]
fn frames_require_the_right_version_and_fit_the_output_area() {
    assert_eq!(
        frame_size(frame_reply(1920, 1080)),
        Some((1920, 1080, process::FRAME_CAP))
    );
    for reply in [
        0,
        frame_reply(1921, 1),
        frame_reply(0, 8),
        frame_reply(32, 1081),
        frame_reply(1, 2) ^ (1 << 32),
    ] {
        assert_eq!(frame_size(reply), None);
    }
}

#[test]
fn input_capability_preserves_fixed_producers_and_size_checks() {
    use cranos_runtime::process::{frame_reply, window_reply, window_size};
    assert_eq!(
        window_size(frame_reply(256, 128)),
        Some((256, 128, 131072, false))
    );
    assert_eq!(
        window_size(window_reply(256, 128)),
        Some((256, 128, 131072, true))
    );
    assert_eq!(window_size(window_reply(1921, 1080)), None);
    assert_eq!(window_size(window_reply(1, 0)), None);
    assert_eq!(window_size(window_reply(1, 1) | (1 << 60)), None);
}

#[test]
fn animation_is_a_request_on_one_adaptive_frame() {
    use cranos_runtime::process::*;
    assert!(requests_frame(animation_reply(320, 160)));
    assert_eq!(
        window_size(animation_reply(320, 160)),
        window_size(window_reply(320, 160))
    );
    assert!(!requests_frame(frame_reply(320, 160)));
    assert!(!requests_frame(window_reply(320, 160)));
    assert!(window_size(animation_reply(4096, 160)).is_none());
    assert!(window_size(animation_reply(320, 0)).is_none());
}

#[test]
fn a_device_can_sit_above_512_gib_but_never_in_the_sandbox() {
    use cranos_runtime::process::{BASE, is_device_range};
    const GIB: u64 = 1 << 30;
    for phys in [0xFEBC_0000, BASE - 4096, BASE + GIB, 1008 * GIB, 0x3800_0000_0000, (1 << 47) - 4096] {
        assert!(is_device_range(phys, 4096), "{phys:#x}");
    }
    for phys in [0, BASE - 4095, BASE, BASE + GIB - 1, (1 << 47) - 4095, 1 << 47, u64::MAX] {
        assert!(!is_device_range(phys, 4096), "{phys:#x}");
    }
    assert!(!is_device_range(BASE - 4096, 2 * GIB));
    assert!(!is_device_range(0xFEBC_0000, 0));
}
