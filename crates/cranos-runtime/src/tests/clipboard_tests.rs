use alloc::format;

use super::*;

#[test]
fn wire_bundle_round_trips_text_html_png_and_custom_binary_mime_types() {
    let png_bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01];
    let offerings = vec![
        MimeOffering {
            mime: String::from("text/plain;charset=utf-8"),
            data: b"hello CranOS!".to_vec(),
        },
        MimeOffering {
            mime: String::from("text/html"),
            data: b"<b>hello CranOS!</b>".to_vec(),
        },
        MimeOffering {
            mime: String::from("image/png"),
            data: png_bytes.clone(),
        },
        MimeOffering {
            mime: String::from("application/x-custom-bin"),
            data: vec![0, 1, 2, 254, 255],
        },
    ];
    let encoded = encode_bundle(&offerings).expect("encode");
    let decoded = decode_bundle(&encoded).expect("decode");
    assert_eq!(decoded, offerings);
}

#[test]
fn wire_bundle_rejects_malformed_duplicate_and_oversized_inputs() {
    assert!(decode_bundle(b"BAD!1234").is_err());
    assert!(decode_bundle(b"CLP1\x00\x00\x00\x00").is_err());
    let dup = vec![
        MimeOffering {
            mime: String::from("text/plain"),
            data: b"a".to_vec(),
        },
        MimeOffering {
            mime: String::from("text/plain"),
            data: b"b".to_vec(),
        },
    ];
    let encoded_dup = encode_bundle(&dup).unwrap();
    assert!(decode_bundle(&encoded_dup).is_err());
    assert!(
        encode_bundle(&[MimeOffering {
            mime: String::from("bad mime with spaces"),
            data: b"x".to_vec(),
        }])
        .is_err()
    );
}

#[test]
fn manual_gate_blocks_host_to_container_until_explicit_approval_and_auto_skips_self_echo() {
    let mut hist = ClipboardHistory::new();
    let g1 = hist.set_text("CranOS".into(), 100, "secret-pass").unwrap();
    let mut manual = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    assert!(manual.needs_manual_approval(g1));
    assert_eq!(manual.pending_delivery(g1), None);

    // User clicks "Paste Clip" -> generation becomes visible once.
    manual.approve(g1, g1).unwrap();
    assert!(!manual.needs_manual_approval(g1));
    assert_eq!(manual.pending_delivery(g1), Some(g1));
    manual.mark_delivered(g1);
    assert_eq!(manual.pending_delivery(g1), None);

    // New host clipboard entry resets approval requirement in Manual mode.
    let g2 = hist
        .set_text("CranOS".into(), 200, "second-secret")
        .unwrap();
    assert!(manual.needs_manual_approval(g2));
    assert_eq!(manual.pending_delivery(g2), None);

    // Auto policy forwards new entries immediately, except the container's own export.
    let mut auto = ContainerClipboardGate::new(ClipboardPolicy::Auto);
    assert!(!auto.needs_manual_approval(g2));
    assert_eq!(auto.pending_delivery(g2), Some(g2));
    auto.mark_delivered(g2);
    assert_eq!(auto.pending_delivery(g2), None);

    let g3 = hist
        .push_offerings(
            "Chrome".into(),
            Some(7),
            300,
            vec![MimeOffering {
                mime: String::from("image/png"),
                data: vec![1, 2, 3, 4],
            }],
        )
        .unwrap();
    auto.note_exported(g3);
    assert_eq!(auto.pending_delivery(g3), None);
}

#[test]
fn an_approval_never_covers_an_entry_that_the_user_did_not_see() {
    let mut hist = ClipboardHistory::new();
    let mut gate = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    assert!(gate.approve(0, 0).is_err());
    let shown = hist.set_text("CranOS".into(), 1, "shown").unwrap();
    // A new copy arrives between the picture and the click.
    let newer = hist.set_text("CranOS".into(), 2, "secret").unwrap();
    assert!(gate.approve(shown, hist.current_generation()).is_err());
    assert_eq!(gate.pending_delivery(newer), None);
    assert!(gate.needs_manual_approval(newer));
    // The next click sees the new entry.
    gate.approve(newer, hist.current_generation()).unwrap();
    assert_eq!(gate.pending_delivery(newer), Some(newer));
    // A failed approval keeps the older one, but a newer entry still waits.
    let last = hist.set_text("CranOS".into(), 3, "another").unwrap();
    assert!(gate.approve(newer, last).is_err());
    assert_eq!(gate.pending_delivery(last), None);
}

#[test]
fn history_deduplicates_consecutive_entries_and_evicts_oldest_over_cap() {
    let mut hist = ClipboardHistory::new();
    let g1 = hist.set_text("CranOS".into(), 1, "same").unwrap();
    let g1_dup = hist.set_text("CranOS".into(), 2, "same").unwrap();
    assert_eq!(g1, g1_dup);
    assert_eq!(hist.entries().len(), 1);

    for i in 0..20 {
        hist.set_text("CranOS".into(), 10 + i, &format!("item-{i}"))
            .unwrap();
    }
    assert_eq!(hist.entries().len(), MAX_HISTORY_ENTRIES);
    assert_eq!(hist.current().unwrap().primary_text(), Some("item-19"));

    let old_gen = hist.entries().last().unwrap().generation;
    let promoted = hist.select_generation(old_gen, 999).unwrap();
    assert!(promoted > old_gen);
    assert_eq!(hist.current().unwrap().generation, promoted);
}
