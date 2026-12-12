use cranos_runtime::{
    builder::{Builds, decode_output},
    continuation_fits,
};

fn disk(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut d = b"CRWS0001".to_vec();
    d.extend((files.len() as u32).to_le_bytes());
    for (path, data) in files {
        d.extend((path.len() as u32).to_le_bytes());
        d.extend((data.len() as u32).to_le_bytes());
        d.extend(path.as_bytes());
        d.extend(*data);
    }
    d
}
#[test]
fn failed_build_clears_candidate_and_keeps_diagnostics() {
    let mut builds = Builds::new();
    let id = builds.begin();
    let good = disk(&[(".vm_status.txt", b"0\n"), ("app", b"\x7fELF")]);
    builds
        .publish(id, decode_output(&good, Some(0)).unwrap(), None)
        .unwrap();
    assert_eq!(builds.select(None, None, false).unwrap().0, "app");
    builds.begin();
    let bad = disk(&[
        (".vm_status.txt", b"1"),
        (".vm_log.txt", b"bad input"),
        ("app", b"\x7fELF"),
    ]);
    assert!(
        decode_output(&bad, Some(2))
            .unwrap_err()
            .contains("bad input")
    );
    assert!(builds.select(None, None, false).is_err());
    assert!(
        builds
            .publish(id, decode_output(&good, Some(0)).unwrap(), None)
            .is_err()
    );
}
#[test]
fn incomplete_transfers_never_publish_partial_output() {
    let good = disk(&[(".vm_status.txt", b"0\n"), ("app", b"\x7fELF")]);
    for n in 0..good.len() {
        assert!(decode_output(&good[..n], Some(0)).is_err());
    }
    assert!(decode_output(&good, None).is_err());
    assert!(decode_output(&good, Some(3)).is_err());
    for bad in [
        disk(&[("app", b"\x7fELF")]),
        disk(&[(".vm_status.txt", b"0"), (".vm_status.txt", b"1")]),
        disk(&[(".vm_status.txt", b"invalid")]),
        disk(&[(".vm_status.txt", b"0"), ("../app", b"")]),
    ] {
        assert!(decode_output(&bad, Some(0)).is_err());
    }
}
#[test]
fn explicit_artifacts_separate_kernels_from_apps() {
    let mut builds = Builds::new();
    let id = builds.begin();
    let outputs = disk(&[
        (".vm_status.txt", b"0"),
        ("app", b"\x7fELF"),
        ("helper", b"\x7fELF larger"),
        ("kernel", b"\x7fELF"),
        ("readme", b"hello"),
    ]);
    builds
        .publish(
            id,
            decode_output(&outputs, Some(0)).unwrap(),
            Some("kernel".into()),
        )
        .unwrap();
    assert!(builds.select(None, None, false).is_err());
    assert_eq!(
        builds.select(Some(id), Some("app"), false).unwrap().0,
        "app"
    );
    assert!(builds.select(Some(id), Some("readme"), false).is_err());
    assert!(builds.select(Some(id), Some("app"), true).is_err());
    assert!(builds.select(Some(id), None, true).is_err());
    assert!(builds.select(Some(id), Some("kernel"), false).is_err());
    assert!(builds.select(Some(id), Some("kernel"), true).is_ok());
    assert!(builds.select(Some(id + 1), Some("app"), false).is_err());
}
#[test]
fn tool_result_context_boundary() {
    assert!(continuation_fits(1024, 944, 32));
    assert!(!continuation_fits(1024, 945, 32));
    assert!(!continuation_fits(1024, 945, usize::MAX));
}
