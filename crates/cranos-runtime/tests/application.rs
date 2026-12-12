use cranos_runtime::{
    application::{Content, Package, Session},
    saved_apps::PAYLOAD_MAX,
};

const V1: u64 = 0x4352_4601_0000_0000;
const SOURCE: &str = "@field 7\nApply: input\nDiscard: state";

fn handler([button, _, old, len]: [u64; 4], bytes: &mut [u8]) -> Result<u64, String> {
    let (offset, n) = if button == 1 {
        (PAYLOAD_MAX, len)
    } else {
        (0, old)
    };
    bytes.copy_within(offset..offset + n as usize, 2 * PAYLOAD_MAX);
    Ok(V1 | n)
}

#[test]
fn input_and_clock_use_the_same_entry_points_with_independent_schemas() {
    let editor = Package::parse("Document", SOURCE, "").unwrap();
    let watch = Package::parse("Timer", "Start: running=true;", "").unwrap();
    let initial = editor.initial();
    editor.preview(&initial, 123, &mut handler).unwrap();
    let words = "日本語\n📓 résumé";
    let edited = editor
        .press(&initial, 0, 0, Some(words), &mut handler)
        .unwrap();
    let reopened = Session::restore(&edited.snapshot(100)).unwrap();
    let reverted = editor
        .press(&reopened, 0, 1, Some("discard this"), &mut handler)
        .unwrap();
    assert!(matches!(reverted.view(0,"").content,Content::Input(text) if text==words));
    assert!(watch.check(&reopened).is_err());
    assert!(editor.check(&watch.initial()).is_err());
    let updated = Package::parse("Document", "@field 8\nApply: input", "").unwrap();
    assert!(
        updated
            .preview(&edited, 0, &mut |_, _| panic!("ran incompatible code"))
            .is_err()
    );
    let started = watch
        .press(&watch.initial(), 12, 0, None, &mut |_, _| {
            Ok((5 << 61) | (1 << 60))
        })
        .unwrap();
    assert!(started.ticking(125));
    let restored = Session::restore(&started.snapshot(1012)).unwrap();
    assert!(!restored.ticking(1555));
    assert!(matches!(restored.view(1555,"").content,Content::Display(v) if v=="00:00:01.00"));
}

#[test]
fn caller_checks_bounds_reply_version_and_encoding_before_publication() {
    let editor = Package::parse("Draft", SOURCE, "").unwrap();
    let state = editor.initial();
    let full = "a".repeat(PAYLOAD_MAX);
    let original = editor
        .press(&state, 0, 0, Some(&full), &mut handler)
        .unwrap();
    for result in [0, V1 + 1, V1 + PAYLOAD_MAX as u64 + 1, u64::MAX] {
        assert!(
            editor
                .press(&original, 0, 0, Some("edit"), &mut |_, bytes| {
                    bytes[2 * PAYLOAD_MAX] = 0xff;
                    Ok(result)
                })
                .is_err()
        );
    }
    assert!(
        editor
            .press(
                &original,
                0,
                0,
                Some(&format!("{full}b")),
                &mut |_, _| panic!("oversized input")
            )
            .is_err()
    );
    assert!(editor.preview(&original, 0, &mut |_, _| Ok(V1)).is_err());
    assert_eq!(original.snapshot(0).bytes, full.as_bytes());
}
