use cranos_runtime::capture_storage::{
    CaptureSaveOutcome, CaptureStore, DATA_VOLUME_HEADROOM_BYTES, ESP_CAPTURE_HEADROOM_BYTES,
    RECORDINGS_SUBDIR, SCREENSHOTS_SUBDIR, SavedCaptureNote, WritableVolumeInfo, capture_subdir,
    choose_capture_target, classify_capture_file, is_safe_capture_filename, make_unique_short_name,
    write_storage_destination_summary,
};
use cranos_runtime::work_state::{SaveToken, WorkState};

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
    assert_eq!(
        esp_ok.full_path,
        "/esp/CRANOS/Pictures/Screenshots/shot.png"
    );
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
        choose_capture_target(&volumes, Some(512 << 20), "screenshot", "../evil.png", 1024)
            .is_err()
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

#[test]
fn capture_subdirs_and_user_notes_cover_screenshots_cutouts_recordings_and_quest_sync() {
    assert_eq!(capture_subdir("screenshot"), SCREENSHOTS_SUBDIR);
    assert_eq!(capture_subdir("cutout"), SCREENSHOTS_SUBDIR);
    assert_eq!(capture_subdir("video"), RECORDINGS_SUBDIR);
    assert_eq!(capture_subdir("recording"), RECORDINGS_SUBDIR);

    assert_eq!(
        classify_capture_file("cranshot-001.png", false),
        Some(("cutout", "image/png"))
    );
    assert_eq!(
        classify_capture_file("quest-sync-20261225-001.jpg", false),
        Some(("screenshot", "image/jpeg"))
    );
    assert_eq!(
        classify_capture_file("quest-sync-20261225-002.mp4", true),
        Some(("video", "video/mp4"))
    );

    let volumes = [WritableVolumeInfo {
        mount: "/data0".into(),
        label: "CRANOS_DATA".into(),
        disk_idx: 0,
        part_num: 1,
        free_bytes: 512 << 20,
        total_bytes: 1024 << 20,
        is_esp: false,
    }];

    for (kind, name, expected_dir, verb) in [
        (
            "screenshot",
            "cranvr-screenshot-001.png",
            "/data0/Pictures/Screenshots",
            "Saved",
        ),
        (
            "cutout",
            "cranvr-cutout-002.png",
            "/data0/Pictures/Screenshots",
            "Saved cut",
        ),
        (
            "video",
            "cranvr-rec-003.mp4",
            "/data0/Videos/Recordings",
            "Saved recording",
        ),
        (
            "screenshot",
            "quest-sync-004.jpg",
            "/data0/Pictures/Screenshots",
            "Synced",
        ),
        (
            "video",
            "quest-sync-005.mp4",
            "/data0/Videos/Recordings",
            "Synced",
        ),
    ] {
        let target =
            choose_capture_target(&volumes, None, kind, name, 4096).expect("target resolves");
        assert_eq!(target.full_dir, expected_dir);
        let expected_path = format!("{expected_dir}/{name}");
        assert_eq!(target.full_path, expected_path);

        let ok_note = SavedCaptureNote {
            name: name.into(),
            bytes: 4096,
            persisted_path: Some(target.full_path.clone()),
            persist_error: None,
        };
        assert_eq!(ok_note.user_note(verb), format!("{verb}: {expected_path}"));
    }

    let ram_note = SavedCaptureNote {
        name: "cranvr-screenshot-006.png".into(),
        bytes: 4096,
        persisted_path: None,
        persist_error: Some("no writable storage".into()),
    };
    assert_eq!(
        ram_note.user_note("Saved"),
        "RAM only (no writable storage): cranvr-screenshot-006.png"
    );
}

#[test]
fn durable_confirm_gates_saved_state_and_retains_failed_ram_captures_for_retry() {
    let mut store = CaptureStore::with_limits(1024, 512);
    assert_eq!(store.work_state(), WorkState::Unknown);

    let pending = store
        .stage_capture(
            "cranvr-screenshot-001.png".into(),
            "image/png",
            "screenshot",
            vec![0x89; 256],
            100,
        )
        .expect("stage pending capture");
    // Pending captures must remain Unsaved until durable write + verify completes.
    assert_eq!(store.work_state(), WorkState::Unsaved);
    assert_eq!(store.ram_only_count(), 1);
    assert!(
        store.begin_retries().is_empty(),
        "in-flight save must not duplicate"
    );

    // Stale/mismatched SaveToken must be ignored without marking Saved or clearing in-flight.
    let stale_token = SaveToken {
        instance_id: pending.token.instance_id,
        revision: pending.token.revision,
        attempt_id: pending.token.attempt_id + 99,
    };
    let stale = store.complete_save(
        &pending.name,
        stale_token,
        CaptureSaveOutcome::Durable("/data0/Pictures/Screenshots/wrong.png".into()),
    );
    assert_eq!(stale.persisted_path, None);
    assert_eq!(store.work_state(), WorkState::Unsaved);
    assert!(store.find_by_name(&pending.name).unwrap().is_in_flight());

    // Volatile/no-headroom outcome preserves RAM bytes, stays Unsaved, and clears in-flight.
    let volatile_note = store.complete_save(
        &pending.name,
        pending.token,
        CaptureSaveOutcome::Volatile(
            "no writable CranOS storage with required free headroom".into(),
        ),
    );
    assert_eq!(volatile_note.persisted_path, None);
    assert!(volatile_note.persist_error.is_some());
    assert_eq!(store.work_state(), WorkState::Unsaved);
    assert_eq!(store.ram_bytes(), 256);
    assert_eq!(
        store
            .find_by_name(&pending.name)
            .and_then(|e| e.bytes.as_ref())
            .map(|b| b.len()),
        Some(256)
    );

    // Retry attempt 1 encounters disk write failure: RAM bytes stay intact for a later retry.
    let retries_1 = store.begin_retries();
    assert_eq!(retries_1.len(), 1);
    let failed_note = store.complete_save(
        &retries_1[0].name,
        retries_1[0].token,
        CaptureSaveOutcome::Failed("disk I/O error".into()),
    );
    assert_eq!(failed_note.persisted_path, None);
    assert_eq!(failed_note.persist_error.as_deref(), Some("disk I/O error"));
    assert_eq!(store.work_state(), WorkState::Unsaved);
    assert_eq!(store.ram_bytes(), 256);

    // Retry attempt 2 confirms durable write: ONLY now does WorkState transition to Saved.
    let retries_2 = store.begin_retries();
    assert_eq!(retries_2.len(), 1);
    assert_eq!(retries_2[0].bytes.as_slice(), &[0x89; 256]);
    let durable_path = "/data0/Pictures/Screenshots/cranvr-screenshot-001.png";
    let saved_note = store.complete_save(
        &retries_2[0].name,
        retries_2[0].token,
        CaptureSaveOutcome::Durable(durable_path.into()),
    );
    assert_eq!(saved_note.persisted_path.as_deref(), Some(durable_path));
    assert_eq!(saved_note.persist_error, None);
    assert_eq!(store.ram_only_count(), 0);
    assert_eq!(store.work_state(), WorkState::Saved);
    assert!(store.begin_retries().is_empty());
}

#[test]
fn bounded_ram_budget_evicts_saved_caches_only_and_preserves_unsaved_captures() {
    let mut store = CaptureStore::with_limits(1024, 900);

    // Persist capture 1 (400 B) -> durably Saved with warm 400 B RAM cache.
    let p1 = store
        .stage_capture(
            "shot-1.png".into(),
            "image/png",
            "screenshot",
            vec![1; 400],
            1,
        )
        .unwrap();
    store.complete_save(
        &p1.name,
        p1.token,
        CaptureSaveOutcome::Durable("/data0/Pictures/Screenshots/shot-1.png".into()),
    );

    // Stage capture 2 (400 B) and fail disk write -> Unsaved RAM-only (400 B).
    let p2 = store
        .stage_capture(
            "shot-2.png".into(),
            "image/png",
            "screenshot",
            vec![2; 400],
            2,
        )
        .unwrap();
    store.complete_save(
        &p2.name,
        p2.token,
        CaptureSaveOutcome::Failed("disk full".into()),
    );
    assert_eq!(store.ram_bytes(), 800);

    // Admitting capture 3 (500 B) exceeds 1024 B: must drop Saved cache of shot-1, NEVER shot-2!
    let p3 = store
        .stage_capture("rec-3.mp4".into(), "video/mp4", "video", vec![3; 500], 3)
        .expect("evict saved cache only");
    assert_eq!(store.ram_bytes(), 900);
    let e1 = store.find_by_name("shot-1.png").unwrap();
    assert!(e1.is_persisted());
    assert!(e1.bytes.is_none(), "saved RAM cache should be dropped");
    let e2 = store.find_by_name("shot-2.png").unwrap();
    assert!(!e2.is_persisted());
    assert_eq!(
        e2.bytes.as_ref().unwrap().len(),
        400,
        "unsaved capture must stay in RAM"
    );

    // Both shot-2 (400 B failed) and rec-3 (500 B pending) are Unsaved: admitting 300 B must refuse
    // rather than evicting either unsaved capture!
    let rejected = store.stage_capture(
        "shot-4.png".into(),
        "image/png",
        "screenshot",
        vec![4; 300],
        4,
    );
    assert!(rejected.is_err());
    assert_eq!(p3.bytes.len(), 500);
    assert_eq!(store.ram_bytes(), 900);
    assert!(store.find_by_name("shot-2.png").unwrap().bytes.is_some());
    assert!(store.find_by_name("rec-3.mp4").unwrap().bytes.is_some());
}

#[test]
fn collision_rename_stays_bounded_and_invalidates_hydration() {
    let mut store = CaptureStore::with_limits(4096, 1024);
    store.hydrate_discovered(vec![(
        "existing.png".into(),
        "screenshot",
        "image/png",
        128,
        "/data0/Pictures/Screenshots/existing.png".into(),
    )]);
    assert!(store.is_hydrated());

    // Long 116-char filename must still produce valid <= 120-char collision names cleanly.
    let long_stem = "a".repeat(108);
    let first_name = format!("{long_stem}-001.png");
    assert!(is_safe_capture_filename(&first_name));
    let pending = store
        .stage_capture(
            first_name.clone(),
            "image/png",
            "screenshot",
            vec![9; 64],
            10,
        )
        .unwrap();

    let mut current = pending.name;
    for _ in 0..5 {
        let next = store
            .rename_on_collision(&current)
            .expect("collision rename must succeed");
        assert_ne!(next, current);
        assert!(
            is_safe_capture_filename(&next),
            "renamed name invalid: {next}"
        );
        assert!(
            !store.is_hydrated(),
            "collision must invalidate hydration cache"
        );
        current = next;
    }

    let entry = store.find_by_name(&current).expect("renamed entry tracked");
    assert_eq!(entry.work_state(), WorkState::Unsaved);
}

#[test]
fn explicit_discard_frees_unsaved_ram_capture_and_guards_inflight_and_persisted() {
    let mut store = CaptureStore::with_limits(800, 600);

    // Capture 1: durably persisted (400 B).
    let p1 = store
        .stage_capture(
            "saved-1.png".into(),
            "image/png",
            "screenshot",
            vec![1; 400],
            1,
        )
        .unwrap();
    assert_eq!(
        store.discard_unsaved(&p1.name),
        Err("capture save is in progress")
    );
    store.complete_save(
        &p1.name,
        p1.token,
        CaptureSaveOutcome::Durable("/data0/Pictures/Screenshots/saved-1.png".into()),
    );
    assert_eq!(
        store.discard_unsaved(&p1.name),
        Err("capture is already persisted on disk")
    );

    // Capture 2: failed video recording retained in RAM (500 B), evicting saved-1's warm cache.
    let p2 = store
        .stage_capture("rec-fail.mp4".into(), "video/mp4", "video", vec![2; 500], 2)
        .unwrap();
    store.complete_save(
        &p2.name,
        p2.token,
        CaptureSaveOutcome::Failed("write fault".into()),
    );
    assert_eq!(store.ram_bytes(), 500);
    assert_eq!(store.ram_only_count(), 1);
    assert_eq!(store.work_state(), WorkState::Unsaved);

    // Cannot admit a 400 B capture while 500 B is unsaved (500 + 400 > 800).
    assert!(
        store
            .stage_capture("cut-3.png".into(), "image/png", "cutout", vec![3; 400], 3)
            .is_err()
    );

    // Path traversal and missing names are rejected cleanly.
    assert_eq!(
        store.discard_unsaved("../bad.mp4"),
        Err("invalid capture filename")
    );
    assert_eq!(
        store.discard_unsaved("missing.mp4"),
        Err("capture not found")
    );

    // Explicit user discard frees RAM budget and restores aggregate Saved state.
    assert_eq!(store.discard_unsaved(&p2.name), Ok(500));
    assert_eq!(store.ram_bytes(), 0);
    assert_eq!(store.ram_only_count(), 0);
    assert_eq!(store.work_state(), WorkState::Saved);
    assert!(store.find_by_name(&p2.name).is_none());

    // Now the 400 B cutout admits cleanly.
    let p3 = store
        .stage_capture("cut-3.png".into(), "image/png", "cutout", vec![3; 400], 3)
        .expect("budget restored after explicit discard");
    assert_eq!(p3.bytes.len(), 400);
    assert_eq!(store.ram_bytes(), 400);
}

#[test]
fn storage_destination_summary_shows_paths_and_pending_ram_count() {
    let mut out = String::new();
    write_storage_destination_summary(&mut out, Some("/data0"), 0);
    assert_eq!(
        out,
        "Saves to /data0/Pictures/Screenshots & Videos/Recordings"
    );

    write_storage_destination_summary(&mut out, Some("/data0"), 2);
    assert_eq!(
        out,
        "Saves to /data0/Pictures/Screenshots & Videos/Recordings (2 unsaved in RAM)"
    );

    write_storage_destination_summary(&mut out, None, 0);
    assert_eq!(
        out,
        "RAM-only (no writable FAT32 storage with required free headroom)"
    );

    write_storage_destination_summary(&mut out, None, 3);
    assert_eq!(
        out,
        "RAM-only (no writable FAT32 storage with required free headroom) — 3 pending in RAM"
    );
}
