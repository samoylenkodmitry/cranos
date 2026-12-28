use cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB;
use cranos_runtime::linux_base::{
    CloneMemoryLimit, MIN_MEMORY_LIMIT_MIB, parse_memory_limit_flag, prepend_memory_limit_script,
    resolve_clone_memory_limit, write_memory_limit_flag_into, write_memory_setting_detail_into,
};
use cranos_runtime::vm_snapshot::{SNAPSHOT_COOKIE_VERSION_V2, SnapshotCookie, kept_size};

#[test]
fn resolve_clone_memory_limit_handles_auto_capped_and_clamped_sizes() {
    // 8 GiB machine (~2048 MiB common Linux ceiling)
    assert_eq!(
        resolve_clone_memory_limit(0, 2048),
        CloneMemoryLimit::Automatic {
            common_mem_mib: 2048
        }
    );
    assert_eq!(resolve_clone_memory_limit(0, 2048).cgroup_limit_mib(), None);
    assert_eq!(resolve_clone_memory_limit(0, 2048).effective_mib(), 2048);
    assert!(!resolve_clone_memory_limit(0, 2048).is_clamped());

    // Below minimum gets clamped up to MIN_MEMORY_LIMIT_MIB (64 MiB), matching auto_guest_resources.
    assert_eq!(
        resolve_clone_memory_limit(16, 2048),
        CloneMemoryLimit::Capped {
            limit_mib: MIN_MEMORY_LIMIT_MIB,
            common_mem_mib: 2048
        }
    );
    assert_eq!(
        resolve_clone_memory_limit(512, 2048),
        CloneMemoryLimit::Capped {
            limit_mib: 512,
            common_mem_mib: 2048
        }
    );
    assert_eq!(
        resolve_clone_memory_limit(512, 2048).cgroup_limit_mib(),
        Some(512)
    );
    assert_eq!(resolve_clone_memory_limit(512, 2048).effective_mib(), 512);
    assert!(!resolve_clone_memory_limit(512, 2048).is_clamped());

    // Exact match to common ceiling still sets an explicit cgroup limit.
    assert_eq!(
        resolve_clone_memory_limit(2048, 2048),
        CloneMemoryLimit::Capped {
            limit_mib: 2048,
            common_mem_mib: 2048
        }
    );
    assert_eq!(
        resolve_clone_memory_limit(2048, 2048).cgroup_limit_mib(),
        Some(2048)
    );

    // Above common ceiling clamps to common Linux without adding a smaller cgroup cap.
    assert_eq!(
        resolve_clone_memory_limit(4096, 2048),
        CloneMemoryLimit::ClampedToCommon {
            requested_mib: 4096,
            common_mem_mib: 2048
        }
    );
    assert_eq!(
        resolve_clone_memory_limit(4096, 2048).cgroup_limit_mib(),
        None
    );
    assert_eq!(resolve_clone_memory_limit(4096, 2048).effective_mib(), 2048);
    assert!(resolve_clone_memory_limit(4096, 2048).is_clamped());

    // 32 GiB host (8192 MiB common ceiling): every UI choice is enforceable directly.
    for mib in [512, 1344, 2048, 4096, 6144, MAX_GUEST_RAM_MIB] {
        let resolved = resolve_clone_memory_limit(mib, MAX_GUEST_RAM_MIB);
        assert_eq!(resolved.cgroup_limit_mib(), Some(mib));
        assert_eq!(resolved.effective_mib(), mib);
        assert!(!resolved.is_clamped());
    }

    // Excessive configured value clamps at MAX_GUEST_RAM_MIB.
    assert_eq!(
        resolve_clone_memory_limit(usize::MAX, 4096),
        CloneMemoryLimit::ClampedToCommon {
            requested_mib: MAX_GUEST_RAM_MIB,
            common_mem_mib: 4096
        }
    );
}

#[test]
fn memory_limit_cookie_flag_roundtrips_through_snapshot_cookie_wire_format() {
    for (configured, common, expected_flag, expected_parsed) in [
        (0, 4096, "mem=max", Some(None)),
        (512, 4096, "mem=512", Some(Some(512))),
        (1024, 4096, "mem=1024", Some(Some(1024))),
        (8192, 4096, "mem=max", Some(None)),
        (8192, 8192, "mem=8192", Some(Some(8192))),
    ] {
        let limit = resolve_clone_memory_limit(configured, common);
        let mut flags = String::new();
        write_memory_limit_flag_into(limit, &mut flags);
        assert_eq!(flags, expected_flag);
        assert_eq!(parse_memory_limit_flag(&flags), expected_parsed);

        let mut cookie = SnapshotCookie {
            restore_gen: 7,
            epoch_secs: 1_750_000_000,
            ..SnapshotCookie::default()
        };
        write_memory_limit_flag_into(limit, &mut cookie.launch_flags);
        let wire = cookie
            .encode_for_version(SNAPSHOT_COOKIE_VERSION_V2)
            .expect("encode v2 cookie");
        let decoded = SnapshotCookie::decode(&wire).expect("decode v2 cookie");
        assert_eq!(decoded.launch_flags, expected_flag);
        assert_eq!(
            parse_memory_limit_flag(&decoded.launch_flags),
            expected_parsed
        );
    }

    // Appending onto existing comma-separated flags preserves earlier tokens.
    let mut existing = String::from("web,audio");
    write_memory_limit_flag_into(resolve_clone_memory_limit(1344, 4096), &mut existing);
    assert_eq!(existing, "web,audio,mem=1344");
    assert_eq!(parse_memory_limit_flag(&existing), Some(Some(1344)));
}

#[test]
fn parse_memory_limit_flag_fails_closed_on_malformed_or_out_of_range_inputs() {
    for invalid in [
        "",
        "web,audio",
        "mem=",
        "mem=0",
        "mem=63",
        "mem=8193",
        "mem=-512",
        "mem=512m",
        "mem=512 ",
        "mem= 512",
        "mem=MAX",
        "mem=99999999999999999999999",
        "memory=512",
    ] {
        assert_eq!(
            parse_memory_limit_flag(invalid),
            None,
            "expected None for {invalid:?}"
        );
    }
}

#[test]
fn prepend_memory_limit_script_preserves_shebang_and_skips_uncapped() {
    let raw =
        String::from("#!/usr/bin/bash\nexport CRANOS_XRGB=1\nexec bash /mnt/launch.sh notes\n");
    let capped = prepend_memory_limit_script(raw.clone(), resolve_clone_memory_limit(1024, 4096));
    assert_eq!(
        capped,
        "#!/usr/bin/bash\nexport CRANOS_MEMORY_MIB=1024\nexport CRANOS_XRGB=1\nexec bash /mnt/launch.sh notes\n"
    );

    // Without a shebang, prepends cleanly at line 1.
    let no_shebang = String::from("export CRANOS_XRGB=1\n");
    let capped_plain =
        prepend_memory_limit_script(no_shebang, resolve_clone_memory_limit(512, 2048));
    assert_eq!(
        capped_plain,
        "export CRANOS_MEMORY_MIB=512\nexport CRANOS_XRGB=1\n"
    );

    // Automatic or clamped leaves the script byte-for-byte identical.
    assert_eq!(
        prepend_memory_limit_script(raw.clone(), resolve_clone_memory_limit(0, 2048)),
        raw
    );
    assert_eq!(
        prepend_memory_limit_script(raw.clone(), resolve_clone_memory_limit(4096, 2048)),
        raw
    );
}

#[test]
fn memory_setting_detail_explains_automatic_capped_and_clamped_modes_clearly() {
    let mut detail = String::new();

    write_memory_setting_detail_into(0, Some(2048), &mut detail);
    assert_eq!(detail, "Uses up to 2048 MB as needed.");

    write_memory_setting_detail_into(512, Some(2048), &mut detail);
    assert_eq!(detail, "Limits this container to 512 MB.");

    write_memory_setting_detail_into(4096, Some(2048), &mut detail);
    assert_eq!(
        detail,
        "This computer gives Linux containers at most 2048 MB."
    );

    // Direct GPU / non-common path: exact E820 sizing.
    write_memory_setting_detail_into(0, None, &mut detail);
    assert_eq!(detail, "Uses an automatic size for this computer.");

    write_memory_setting_detail_into(4096, None, &mut detail);
    assert_eq!(detail, "");

    // Must never contain technical jargon forbidden by test_settings_boot.py.
    for (cfg, common) in [
        (0, Some(2048)),
        (512, Some(2048)),
        (4096, Some(2048)),
        (0, None),
        (4096, None),
    ] {
        write_memory_setting_detail_into(cfg, common, &mut detail);
        for banned in ["owner", "vol0:", "host_ro", "/esp", ".img"] {
            assert!(
                !detail.contains(banned),
                "banned word {banned} in {detail:?}"
            );
        }
    }
}

#[test]
fn kept_size_stays_compatible_with_common_linux_dynamic_cgroup_updates() {
    // Common Linux clones preserve kept memory across host RAM shifts and update cgroup memory.max
    // via SnapshotCookie.launch_flags instead of invalidating the kept snapshot.
    assert_eq!(kept_size(0, 1984, true), 0);
    assert_eq!(kept_size(576, 1984, true), 0);
    assert_eq!(kept_size(2048, 2112, true), 0);
    // Dedicated non-common VMs still require exact E820 RAM match when configured_mib > 0.
    assert_eq!(kept_size(576, 576, false), 576);
}
