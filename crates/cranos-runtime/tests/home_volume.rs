use cranos_runtime::home_volume::{
    HomeFsTier, HomeNoticeSeverity, HomeVolumeCandidate, HomeVolumeNotice, NO_EXT4_FALLBACK_NOTICE,
    NO_WRITABLE_HOME_VOLUME, NTFS_HOME_EXPLANATION, NTFS_HOME_WITH_EXT4_EXPLANATION,
    NTFS_UNCHECKED_EXPLANATION, NTFS_UNCHECKED_WITH_EXT4_EXPLANATION, ntfs_read_only_reason,
    plan_home_volumes, plan_ui_home_volumes, volume_of_home_dir, volume_of_home_dir_str,
};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::windows_disk::WindowsDisk;

fn ext4_cand(vol: &str, mib: u64) -> HomeVolumeCandidate {
    HomeVolumeCandidate {
        vol: vol.into(),
        fs: FsKind::Ext4,
        mib,
        is_esp: false,
        writable_backing: true,
        service_running: true,
        mounted_by_service: true,
        service_rw: true,
        legacy_cranvol: false,
        linux_closed: None,
        windows_state: None,
    }
}

fn clean_ntfs_cand(vol: &str, mib: u64) -> HomeVolumeCandidate {
    HomeVolumeCandidate {
        vol: vol.into(),
        fs: FsKind::Ntfs,
        mib,
        is_esp: false,
        writable_backing: true,
        service_running: true,
        mounted_by_service: true,
        service_rw: true,
        legacy_cranvol: false,
        linux_closed: None,
        windows_state: Some(WindowsDisk::Closed),
    }
}

fn blocked_ntfs_cand(vol: &str, mib: u64, state: WindowsDisk) -> HomeVolumeCandidate {
    HomeVolumeCandidate {
        vol: vol.into(),
        fs: FsKind::Ntfs,
        mib,
        is_esp: false,
        writable_backing: true,
        service_running: true,
        mounted_by_service: true,
        service_rw: false,
        legacy_cranvol: false,
        linux_closed: None,
        windows_state: Some(state),
    }
}

#[test]
fn ext4_ranks_first_ahead_of_larger_clean_ntfs_and_other_linux_filesystems() {
    let candidates = vec![
        // Clean NTFS appears first in raw partition discovery order and is 25x larger.
        clean_ntfs_cand("ntfs0", 500 * 1024),
        HomeVolumeCandidate {
            vol: "btrfs0".into(),
            fs: FsKind::Btrfs,
            ..ext4_cand("btrfs0", 120 * 1024)
        },
        // ESP and FAT32 data volumes must be excluded from Linux POSIX home ranking.
        HomeVolumeCandidate {
            vol: "esp0".into(),
            fs: FsKind::Vfat,
            mib: 4096,
            is_esp: true,
            ..ext4_cand("esp0", 4096)
        },
        ext4_cand("vol0", 20 * 1024),
    ];

    let plan = plan_home_volumes(&candidates, 0);
    let preferred = plan.preferred.as_ref().expect("ext4 must be selected");
    assert_eq!(preferred.vol, "vol0");
    assert_eq!(preferred.fs, FsKind::Ext4);
    assert_eq!(preferred.tier, HomeFsTier::Ext4);
    assert!(plan.has_writable_ext4);
    assert_eq!(plan.fallback_notice, None);

    let vols: Vec<&str> = plan.ranked.iter().map(|v| v.vol.as_str()).collect();
    assert_eq!(vols, vec!["vol0", "btrfs0", "ntfs0"]);

    let ui_plan = plan_ui_home_volumes(&candidates);
    let ui_vols: Vec<&str> = ui_plan.ranked.iter().map(|v| v.vol.as_str()).collect();
    assert_eq!(ui_vols, vec!["vol0", "btrfs0", "ntfs0"]);

    // Legacy CRANVOL1 ext4 partition is skipped in favor of the next writable ext4 volume over NTFS.
    let legacy_and_second = vec![
        clean_ntfs_cand("ntfs0", 500 * 1024),
        HomeVolumeCandidate {
            legacy_cranvol: true,
            ..ext4_cand("vol0", 100 * 1024)
        },
        ext4_cand("vol1", 25 * 1024),
    ];
    let legacy_plan = plan_home_volumes(&legacy_and_second, 0);
    assert_eq!(legacy_plan.preferred_vol_or("missing"), "vol1");
    assert!(legacy_plan.has_writable_ext4);
    assert_eq!(legacy_plan.fallback_notice, None);
}

#[test]
fn small_boot_ext4_does_not_beat_full_ntfs_while_small_test_disks_still_rank_ext4_first() {
    // Real dual-boot layout: 500 MiB /boot (ext4) + 200 GiB Windows C: (clean NTFS), no large ext4.
    let real_no_large_ext4 = vec![ext4_cand("vol0", 512), clean_ntfs_cand("ntfs0", 200 * 1024)];
    let plan = plan_home_volumes(&real_no_large_ext4, 0);
    assert_eq!(plan.preferred_vol_or("none"), "ntfs0");
    assert!(!plan.has_writable_ext4);
    assert!(
        plan.fallback_notice
            .as_deref()
            .is_some_and(|n| n.contains("Fast Startup") && n.contains("crash recovery"))
    );

    // UI hides tiny < 2 GiB /boot partitions when full-sized >= 2 GiB volumes exist.
    let ui_plan = plan_ui_home_volumes(&real_no_large_ext4);
    assert_eq!(
        ui_plan
            .ranked
            .iter()
            .map(|v| v.vol.as_str())
            .collect::<Vec<_>>(),
        vec!["ntfs0"]
    );

    // Compact test layout (all volumes < 2 GiB): ext4 (40 MiB) still strictly beats NTFS (64 MiB).
    let compact_test = vec![clean_ntfs_cand("ntfs0", 64), ext4_cand("vol0", 40)];
    let compact_plan = plan_ui_home_volumes(&compact_test);
    assert_eq!(compact_plan.preferred_vol_or("none"), "vol0");
    assert!(compact_plan.has_writable_ext4);
    assert_eq!(compact_plan.fallback_notice, None);
}

#[test]
fn dirty_and_fast_startup_ntfs_surface_clear_explanations_and_fallback() {
    // Case A: ext4 exists alongside Fast-Startup NTFS -> ext4 preferred, NTFS marked read-only with clear reason.
    let with_asleep_ntfs = vec![
        blocked_ntfs_cand("ntfs0", 300 * 1024, WindowsDisk::Asleep),
        ext4_cand("vol0", 40 * 1024),
    ];
    let plan_a = plan_home_volumes(&with_asleep_ntfs, 0);
    assert_eq!(plan_a.preferred_vol_or("none"), "vol0");
    assert!(plan_a.has_read_only_ntfs);
    assert!(plan_a.is_read_only_vol("ntfs0"));
    assert!(!plan_a.is_read_only_vol("vol0"));

    let ntfs_msg = plan_a
        .explain_home_dir("/ntfs0/cranos/homes/firefox")
        .expect("read-only NTFS home must surface explanation");
    assert!(ntfs_msg.contains("Fast Startup"), "{ntfs_msg}");
    assert!(ntfs_msg.contains("reading only"), "{ntfs_msg}");
    assert!(ntfs_msg.contains("ext4"), "{ntfs_msg}");
    assert_eq!(plan_a.explain_home_dir("/vol0/cranos/homes/firefox"), None);

    // Case B: No ext4 exists; ntfs0 has dirty log (NotClosed), ntfs1 is cleanly shut down.
    let dirty_and_clean_ntfs = vec![
        blocked_ntfs_cand("ntfs0", 400 * 1024, WindowsDisk::NotClosed),
        clean_ntfs_cand("ntfs1", 100 * 1024),
    ];
    let plan_b = plan_home_volumes(&dirty_and_clean_ntfs, 0);
    assert_eq!(plan_b.preferred_vol_or("none"), "ntfs1");
    assert!(!plan_b.has_writable_ext4);
    assert!(plan_b.has_read_only_ntfs);
    let dirty_msg = plan_b
        .explain_home_dir("ntfs0:/cranos/homes/notes")
        .expect("dirty NTFS home explanation");
    assert!(dirty_msg.contains("dirty log"), "{dirty_msg}");
    assert!(
        dirty_msg.contains("Crash recovery needs Windows"),
        "{dirty_msg}"
    );
    assert_eq!(
        plan_b.fallback_notice.as_deref(),
        Some(NO_EXT4_FALLBACK_NOTICE)
    );

    assert!(ntfs_read_only_reason(WindowsDisk::CutOff).contains("Crash recovery needs Windows"));
    assert!(ntfs_read_only_reason(WindowsDisk::Unknown).contains("reading only"));
}

#[test]
fn no_ext4_systems_handle_clean_unchecked_and_all_blocked_volumes() {
    // 1. Only clean NTFS (service ready): succeeds as fallback with plain-language NTFS explanation.
    let clean_only = vec![clean_ntfs_cand("ntfs0", 120 * 1024)];
    let clean_plan = plan_home_volumes(&clean_only, 0);
    assert_eq!(clean_plan.preferred_vol_or("none"), "ntfs0");
    assert!(!clean_plan.has_writable_ext4);
    assert_eq!(
        clean_plan.fallback_notice.as_deref(),
        Some(NO_EXT4_FALLBACK_NOTICE)
    );
    assert_eq!(
        clean_plan.installer_notice().as_deref(),
        Some(NO_EXT4_FALLBACK_NOTICE)
    );
    assert_eq!(
        clean_plan
            .explain_home_dir("/ntfs0/cranos/homes/gimp")
            .as_deref(),
        Some(NTFS_HOME_EXPLANATION)
    );

    // 2. Service stopped before probing NTFS (windows_state = None): flags ntfs_unchecked clearly.
    let unchecked_only = vec![HomeVolumeCandidate {
        vol: "ntfs0".into(),
        fs: FsKind::Ntfs,
        mib: 120 * 1024,
        is_esp: false,
        writable_backing: true,
        service_running: false,
        mounted_by_service: false,
        service_rw: false,
        legacy_cranvol: false,
        linux_closed: None,
        windows_state: None,
    }];
    let unchecked_plan = plan_home_volumes(&unchecked_only, 0);
    assert!(
        unchecked_plan
            .preferred
            .as_ref()
            .is_some_and(|p| p.vol == "ntfs0" && p.ntfs_unchecked)
    );
    assert_eq!(
        unchecked_plan
            .explain_home_dir("/ntfs0/cranos/homes/vlc")
            .as_deref(),
        Some(NTFS_UNCHECKED_EXPLANATION)
    );

    // 3. All NTFS volumes locked by Fast Startup and no ext4 exists -> preferred is None with clear reason.
    let all_blocked = vec![blocked_ntfs_cand("ntfs0", 200 * 1024, WindowsDisk::Asleep)];
    let blocked_plan = plan_home_volumes(&all_blocked, 0);
    assert_eq!(blocked_plan.preferred, None);
    let reason = blocked_plan.unavailable_reason();
    assert!(reason.contains("No writable ext4 disk"), "{reason}");
    assert!(reason.contains("Fast Startup"), "{reason}");
    assert_eq!(blocked_plan.installer_notice(), Some(reason));

    // 4. Empty candidate list -> explicit plain-language guidance rather than silent failure.
    let empty_plan = plan_home_volumes(&[], 0);
    assert_eq!(empty_plan.preferred, None);
    assert_eq!(empty_plan.unavailable_reason(), NO_WRITABLE_HOME_VOLUME);

    // Path parsing helper covers both /vol/... and vol:/... forms cleanly.
    assert_eq!(
        volume_of_home_dir("/vol1/cranos/homes/app"),
        Some("vol1".into())
    );
    assert_eq!(
        volume_of_home_dir("ntfs0:/cranos/homes/app"),
        Some("ntfs0".into())
    );
    assert_eq!(volume_of_home_dir("/esp/cranos/bad"), None);
}

#[test]
fn picker_fs_tags_and_default_ext4_home_dir_prefer_ext4_and_reject_invalid_segments() {
    // Mixed layout: writable ext4 + btrfs + xfs + writable NTFS + read-only ext4 + read-only NTFS.
    let mixed = vec![
        clean_ntfs_cand("ntfs0", 500 * 1024),
        blocked_ntfs_cand("ntfs1", 250 * 1024, WindowsDisk::CutOff),
        HomeVolumeCandidate {
            vol: "xfs0".into(),
            fs: FsKind::Xfs,
            ..ext4_cand("xfs0", 90 * 1024)
        },
        HomeVolumeCandidate {
            vol: "btrfs0".into(),
            fs: FsKind::Btrfs,
            ..ext4_cand("btrfs0", 120 * 1024)
        },
        HomeVolumeCandidate {
            service_rw: false,
            ..ext4_cand("vol1", 200 * 1024)
        },
        ext4_cand("vol0", 40 * 1024),
    ];

    let plan = plan_ui_home_volumes(&mixed);
    let ordered: Vec<(&str, bool, &str)> = plan
        .ranked
        .iter()
        .map(|v| (v.vol.as_str(), v.writable, plan.picker_fs_tag(v)))
        .collect();
    assert_eq!(
        ordered,
        vec![
            ("vol0", true, "ext4, recommended"),
            ("btrfs0", true, "btrfs"),
            ("xfs0", true, "xfs"),
            ("ntfs0", true, "NTFS"),
            ("vol1", false, "ext4"),
            ("ntfs1", false, "NTFS"),
        ]
    );

    // Default ext4 home picks the preferred writable ext4 volume and rejects unsafe program names.
    assert_eq!(
        plan.default_ext4_home_dir("editor").as_deref(),
        Some("/vol0/cranos/homes/editor")
    );
    let mut buf = String::with_capacity(64);
    assert!(plan.default_ext4_home_dir_into("notes", &mut buf));
    assert_eq!(buf, "/vol0/cranos/homes/notes");
    for bad in ["", ".", "..", "a/b", "a\\b", "a:b", "bad\0name"] {
        assert_eq!(plan.default_ext4_home_dir(bad), None, "must reject {bad:?}");
        assert!(!plan.default_ext4_home_dir_into(bad, &mut buf));
        assert!(buf.is_empty());
    }

    // Ext4-only system omits the redundant "recommended" tag because every disk is already ext4.
    let ext4_only =
        plan_ui_home_volumes(&[ext4_cand("vol0", 80 * 1024), ext4_cand("vol1", 40 * 1024)]);
    assert_eq!(ext4_only.picker_fs_tag(&ext4_only.ranked[0]), "ext4");
    assert_eq!(ext4_only.picker_fs_tag(&ext4_only.ranked[1]), "ext4");
    assert_eq!(
        ext4_only.settings_notice(Some("/vol0/cranos/homes/app")),
        None
    );
    assert_eq!(ext4_only.settings_notice(None), None);

    // No writable ext4 (only read-only ext4 + clean NTFS): never defaults new containers onto NTFS.
    let ro_ext4_and_ntfs = plan_ui_home_volumes(&[
        HomeVolumeCandidate {
            service_rw: false,
            ..ext4_cand("vol0", 100 * 1024)
        },
        clean_ntfs_cand("ntfs0", 200 * 1024),
    ]);
    assert_eq!(ro_ext4_and_ntfs.preferred_vol_or_str("none"), "ntfs0");
    assert_eq!(ro_ext4_and_ntfs.default_ext4_home_dir("editor"), None);
    assert_eq!(
        ro_ext4_and_ntfs.picker_fs_tag(&ro_ext4_and_ntfs.ranked[1]),
        "ext4"
    );
    let ro_ext4_notice = ro_ext4_and_ntfs
        .home_dir_notice("/vol0/cranos/homes/editor")
        .expect("read-only ext4 must report warning");
    assert_eq!(ro_ext4_notice.severity, HomeNoticeSeverity::Warning);
    assert!(ro_ext4_notice.text.contains("reading only"));
}

#[test]
fn settings_notice_distinguishes_ext4_writable_ntfs_readonly_ntfs_and_case_insensitive_paths() {
    // Dual-boot layout: writable ext4 + writable clean NTFS + read-only Fast-Startup NTFS.
    let dual = plan_ui_home_volumes(&[
        clean_ntfs_cand("ntfs0", 300 * 1024),
        blocked_ntfs_cand("ntfs1", 200 * 1024, WindowsDisk::Asleep),
        ext4_cand("vol0", 64 * 1024),
    ]);

    // 1. Writable NTFS home with ext4 available: explains crash journal, power cut, Files copy, and ext4 above.
    let rw_ntfs = dual
        .settings_notice(Some("/ntfs0/cranos/homes/editor"))
        .expect("writable NTFS must surface explanation");
    assert_eq!(rw_ntfs.severity, HomeNoticeSeverity::Info);
    assert_eq!(rw_ntfs.text, NTFS_HOME_WITH_EXT4_EXPLANATION);
    assert!(rw_ntfs.text.contains("crash journal"));
    assert!(rw_ntfs.text.contains("power cut"));
    assert!(rw_ntfs.text.contains("Fast Startup"));
    assert!(rw_ntfs.text.contains("will not start"));
    assert!(rw_ntfs.text.contains("Files"));
    assert!(rw_ntfs.text.contains("without Windows"));
    assert!(rw_ntfs.text.contains("Choose an ext4 disk above"));

    // 2. Read-only NTFS home: surfaces Warning severity with recovery + Files copy-to-ext4 guidance.
    let ro_ntfs = dual
        .settings_notice(Some("/ntfs1/cranos/homes/editor"))
        .expect("read-only NTFS must surface warning");
    assert_eq!(ro_ntfs.severity, HomeNoticeSeverity::Warning);
    assert!(ro_ntfs.text.contains("Fast Startup"));
    assert!(ro_ntfs.text.contains("will not start"));
    assert!(ro_ntfs.text.contains("without Windows"));

    // 3. Ext4 home when a read-only NTFS disk also exists: NEVER claims their ext4 home is read-only!
    assert_eq!(dual.home_dir_notice("/vol0/cranos/homes/editor"), None);
    let ext4_settings = dual
        .settings_notice(Some("/vol0/cranos/homes/editor"))
        .expect("picker with NTFS volumes still explains what NTFS means");
    assert_eq!(ext4_settings.severity, HomeNoticeSeverity::Info);
    assert_eq!(ext4_settings.text, NTFS_HOME_EXPLANATION);
    assert!(!ext4_settings.text.contains("this NTFS disk"));

    // 4. Temporary home with ext4 + NTFS available shows neutral Info explanation of NTFS.
    assert_eq!(
        dual.settings_notice(None),
        Some(HomeVolumeNotice {
            severity: HomeNoticeSeverity::Info,
            text: NTFS_HOME_EXPLANATION,
        })
    );

    // 5. Unchecked NTFS with ext4 available suggests ext4 above.
    let unchecked_with_ext4 = plan_ui_home_volumes(&[
        ext4_cand("vol0", 64 * 1024),
        HomeVolumeCandidate {
            vol: "ntfs0".into(),
            fs: FsKind::Ntfs,
            mib: 200 * 1024,
            is_esp: false,
            writable_backing: true,
            service_running: false,
            mounted_by_service: false,
            service_rw: false,
            legacy_cranvol: false,
            linux_closed: None,
            windows_state: None,
        },
    ]);
    assert_eq!(
        unchecked_with_ext4.explain_home_dir_str("/ntfs0/cranos/homes/app"),
        Some(NTFS_UNCHECKED_WITH_EXT4_EXPLANATION)
    );

    // 6. Temporary home with no ext4: Info for clean NTFS fallback, Warning when all NTFS are blocked.
    let ntfs_only = plan_ui_home_volumes(&[clean_ntfs_cand("ntfs0", 120 * 1024)]);
    assert_eq!(
        ntfs_only.settings_notice(None),
        Some(HomeVolumeNotice {
            severity: HomeNoticeSeverity::Info,
            text: NO_EXT4_FALLBACK_NOTICE,
        })
    );
    let blocked_only =
        plan_ui_home_volumes(&[blocked_ntfs_cand("ntfs0", 120 * 1024, WindowsDisk::CutOff)]);
    let blocked_temp = blocked_only
        .settings_notice(None)
        .expect("blocked-only system must warn on temporary settings notice");
    assert_eq!(blocked_temp.severity, HomeNoticeSeverity::Warning);
    assert!(blocked_temp.text.contains("power cut"));

    // 7. ASCII case-insensitive mount prefix parsing and matching.
    assert_eq!(
        volume_of_home_dir_str("/VOL0/cranos/homes/app"),
        Some("VOL0")
    );
    assert_eq!(
        volume_of_home_dir_str("NTFS1:/cranos/homes/app"),
        Some("NTFS1")
    );
    assert_eq!(
        volume_of_home_dir_str("/NTFS/NTFS0/cranos/homes/app"),
        Some("NTFS0")
    );
    assert_eq!(volume_of_home_dir_str("/ESP/cranos/bad"), None);
    assert!(dual.is_read_only_vol("NTFS1"));
    assert!(!dual.is_read_only_vol("VOL0"));
    assert!(dual.is_ntfs_home_dir("/NTFS0/cranos/homes/app"));
    assert!(dual.is_ntfs_home_dir("NTFS9:/cranos/homes/offline"));
    assert!(!dual.is_ntfs_home_dir("/VOL0/cranos/homes/app"));
    assert_eq!(dual.fs_of_vol("VOL0"), Some(FsKind::Ext4));
    assert_eq!(dual.fs_of_vol("NTFS0"), Some(FsKind::Ntfs));
    assert_eq!(dual.fs_of_vol("VOL7"), Some(FsKind::Ext4));
    assert_eq!(
        dual.home_dir_notice("NTFS1:/cranos/homes/editor")
            .map(|n| n.severity),
        Some(HomeNoticeSeverity::Warning)
    );
    assert_eq!(
        dual.explain_home_dir_str("/NTFS9/cranos/homes/offline"),
        Some(NTFS_HOME_WITH_EXT4_EXPLANATION)
    );
}
