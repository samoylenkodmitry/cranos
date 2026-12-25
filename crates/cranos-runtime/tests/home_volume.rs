use cranos_runtime::home_volume::{
    HomeFsTier, HomeVolumeCandidate, NTFS_HOME_EXPLANATION, NTFS_UNCHECKED_EXPLANATION,
    NO_EXT4_FALLBACK_NOTICE, NO_WRITABLE_HOME_VOLUME, ntfs_read_only_reason, plan_home_volumes,
    plan_ui_home_volumes, volume_of_home_dir,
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
    let real_no_large_ext4 = vec![
        ext4_cand("vol0", 512),
        clean_ntfs_cand("ntfs0", 200 * 1024),
    ];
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
        ui_plan.ranked.iter().map(|v| v.vol.as_str()).collect::<Vec<_>>(),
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
    assert!(dirty_msg.contains("Crash recovery needs Windows"), "{dirty_msg}");
    assert_eq!(plan_b.fallback_notice.as_deref(), Some(NO_EXT4_FALLBACK_NOTICE));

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
    assert_eq!(clean_plan.fallback_notice.as_deref(), Some(NO_EXT4_FALLBACK_NOTICE));
    assert_eq!(clean_plan.installer_notice().as_deref(), Some(NO_EXT4_FALLBACK_NOTICE));
    assert_eq!(
        clean_plan.explain_home_dir("/ntfs0/cranos/homes/gimp").as_deref(),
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
    assert!(unchecked_plan.preferred.as_ref().is_some_and(|p| p.vol == "ntfs0" && p.ntfs_unchecked));
    assert_eq!(
        unchecked_plan.explain_home_dir("/ntfs0/cranos/homes/vlc").as_deref(),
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
    assert_eq!(volume_of_home_dir("/vol1/cranos/homes/app"), Some("vol1".into()));
    assert_eq!(volume_of_home_dir("ntfs0:/cranos/homes/app"), Some("ntfs0".into()));
    assert_eq!(volume_of_home_dir("/esp/cranos/bad"), None);
}
