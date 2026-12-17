use cranos_runtime::capture_storage::{
    DATA_VOLUME_HEADROOM_BYTES, ESP_CAPTURE_HEADROOM_BYTES, WritableVolumeInfo,
    choose_capture_target, classify_capture_file, is_safe_capture_filename, make_unique_short_name,
};

#[test]
fn target_selection_prefers_cranos_data_volume_and_protects_esp_headroom() {
    let volumes = [
        WritableVolumeInfo {
            mount: "/data0".into(),
            label: "USBSTICK".into(),
            disk_idx: 1,
            part_num: 1,
            free_bytes: 512 << 20,
            total_bytes: 1024 << 20,
            is_esp: false,
        },
        WritableVolumeInfo {
            mount: "/data1".into(),
            label: "CRANOS_DATA".into(),
            disk_idx: 2,
            part_num: 1,
            free_bytes: 64 << 20,
            total_bytes: 256 << 20,
            is_esp: false,
        },
    ];

    // Prefers CRANOS_DATA even when another data volume has more free space.
    let target = choose_capture_target(
        &volumes,
        Some(512 << 20),
        "screenshot",
        "cranvr-2026-12-17-101501-001.png",
        4 << 20,
    )
    .expect("prefer CRANOS_DATA");
    assert_eq!(target.mount, "/data1");
    assert_eq!(target.full_dir, "/data1/Pictures/Screenshots");
    assert_eq!(
        target.full_path,
        "/data1/Pictures/Screenshots/cranvr-2026-12-17-101501-001.png"
    );
    assert!(!target.is_esp);
    assert_eq!(target.min_free_reserve, DATA_VOLUME_HEADROOM_BYTES);

    // Large video exceeding CRANOS_DATA headroom falls back to largest eligible data volume.
    let video_target = choose_capture_target(
        &volumes,
        Some(512 << 20),
        "video",
        "cranvr-2026-12-17-101600-002.mp4",
        60 << 20,
    )
    .expect("fallback to larger data volume");
    assert_eq!(video_target.mount, "/data0");
    assert_eq!(video_target.full_dir, "/data0/Videos/Recordings");
    assert!(!video_target.is_esp);

    // Without data volumes, ESP is used ONLY when strictly >= 128 MiB remains free after write.
    let esp_ok = choose_capture_target(
        &[],
        Some(ESP_CAPTURE_HEADROOM_BYTES + (2 << 20)),
        "screenshot",
        "shot.png",
        2 << 20,
    )
    .expect("esp has exact headroom");
    assert!(esp_ok.is_esp);
    assert_eq!(esp_ok.full_path, "/esp/CRANOS/Pictures/Screenshots/shot.png");
    assert_eq!(esp_ok.min_free_reserve, ESP_CAPTURE_HEADROOM_BYTES);

    // Refuses ESP when write would drop remaining free space below 128 MiB reserve.
    let esp_denied = choose_capture_target(
        &[],
        Some(ESP_CAPTURE_HEADROOM_BYTES + (1 << 20)),
        "screenshot",
        "shot.png",
        2 << 20,
    );
    assert!(esp_denied.is_err());

    // Rejects path traversal filenames.
    assert!(!is_safe_capture_filename("../evil.png"));
    assert!(!is_safe_capture_filename("a/b.png"));
    assert!(
        choose_capture_target(&volumes, Some(512 << 20), "screenshot", "../evil.png", 1024).is_err()
    );
}

#[test]
fn short_names_disambiguate_colliding_long_filenames_uniquely() {
    let mut existing = Vec::new();
    let mut seen = Vec::new();
    for i in 1..=15 {
        let name = format!("cranvr-2026-12-17-101501-{i:03}.png");
        let short = make_unique_short_name(&name, &existing);
        assert!(
            !existing.contains(&short),
            "collision on entry {i}: {:?}",
            core::str::from_utf8(&short)
        );
        assert_eq!(&short[8..11], b"PNG");
        existing.push(short);
        seen.push(short);
    }
    assert_eq!(&seen[0], b"CRANVR~1PNG");
    assert_eq!(&seen[8], b"CRANVR~9PNG");
    assert_eq!(&seen[9], b"CRANV~10PNG");
    assert_eq!(&seen[14], b"CRANV~15PNG");

    assert_eq!(
        classify_capture_file("cranvr-cutout-001.png", false),
        Some(("cutout", "image/png"))
    );
    assert_eq!(
        classify_capture_file("cranvr-2026-12-17.mp4", true),
        Some(("video", "video/mp4"))
    );
    assert_eq!(classify_capture_file("SHOT.BAK", false), None);
}
