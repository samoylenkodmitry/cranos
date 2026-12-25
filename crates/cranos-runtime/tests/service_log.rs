use cranos_runtime::service_log::{
    MAX_ALERT_ECHOES, MAX_LINE_BYTES, MAX_RECENT_LINES, ServiceSerialRing, is_alert_line,
};

#[test]
fn captures_split_xid_line_and_alerts_once() {
    let mut ring = ServiceSerialRing::new();
    let mut alerts = Vec::new();
    ring.push_bytes(b"[   12.345] NVRM: Xid (PCI:0000:00:04): 31, ", &mut alerts);
    assert!(alerts.is_empty());
    assert!(ring.recent_lines().is_empty());

    ring.push_bytes(b"faulted @ 0x2624a00000\r\n", &mut alerts);
    assert_eq!(
        alerts,
        vec!["[   12.345] NVRM: Xid (PCI:0000:00:04): 31, faulted @ 0x2624a00000"]
    );
    assert_eq!(ring.recent_lines(), alerts);
}

#[test]
fn ignores_normal_lines_for_alerts_and_bounds_ring_size() {
    let mut ring = ServiceSerialRing::new();
    let mut alerts = Vec::new();
    for i in 0..(MAX_RECENT_LINES + 10) {
        let line = format!("normal line {i}\n");
        ring.push_bytes(line.as_bytes(), &mut alerts);
    }
    assert!(alerts.is_empty());
    let recent = ring.recent_lines();
    assert_eq!(recent.len(), MAX_RECENT_LINES);
    assert_eq!(recent.first().map(String::as_str), Some("normal line 10"));
    assert_eq!(
        recent.last().map(String::as_str),
        Some(format!("normal line {}", MAX_RECENT_LINES + 9).as_str())
    );
}

#[test]
fn rate_limits_alert_echoes_and_resets_cleanly() {
    let mut ring = ServiceSerialRing::new();
    let mut alerts = Vec::new();
    for i in 0..(MAX_ALERT_ECHOES + 8) {
        let line = format!("NVRM: Xid fault #{i}\n");
        ring.push_bytes(line.as_bytes(), &mut alerts);
    }
    assert_eq!(alerts.len(), MAX_ALERT_ECHOES);
    assert_eq!(ring.recent_lines().len(), MAX_RECENT_LINES);

    ring.reset();
    assert!(ring.recent_lines().is_empty());
    alerts.clear();
    ring.push_bytes(b"cranos_pfnmap: window failed\n", &mut alerts);
    assert_eq!(alerts, vec!["cranos_pfnmap: window failed"]);
}

#[test]
fn truncates_overlong_lines_and_keeps_following_lines() {
    let mut ring = ServiceSerialRing::new();
    let mut alerts = Vec::new();
    let mut payload = vec![b'A'; MAX_LINE_BYTES + 40];
    payload.extend_from_slice(b"\nNVRM: GPU has fallen off the bus.\n");
    ring.push_bytes(&payload, &mut alerts);

    let recent = ring.recent_lines();
    assert_eq!(recent.len(), 2);
    assert_eq!(recent[0].len(), MAX_LINE_BYTES);
    assert_eq!(recent[1], "NVRM: GPU has fallen off the bus.");
    assert_eq!(alerts, vec!["NVRM: GPU has fallen off the bus."]);
    assert!(is_alert_line("NVRM: Xid (PCI:0000:00:04): 31"));
    assert!(!is_alert_line("virtio_mmio: ready"));
}
