use alloc::format;
use super::*;

#[test]
fn audio_is_opt_in_and_works_with_unified_headset_routing() {
    let entries =
        parse(b"disk a+audio A\ndisk b+web B\ndisk c+audio+render=venus+nvenc+vrbus C").unwrap();
    assert!(entries[0].audio && !entries[0].web);
    assert!(entries[0].script().contains("(test -f /mnt/etc/cran-audio-v1 || test -f /mnt/etc/cran-vr-audio) || exit 78\nexport CRANOS_AUDIO=1"));
    assert!(!entries[1].script().contains("CRANOS_AUDIO"));
    assert!(entries[2].audio && entries[2].vrbus);
    assert!(parse(b"disk a+audio+audio A").is_err());
}

#[test]
fn a_second_install_changes_no_entry_and_builds_the_support_in_use() {
    for (catalog, web, audio, venus) in [
        ("pkg_shop shop Mine", false, false, false),
        (
            "pkg_shop shop+web+grants=off+mount=docs=/vol0/docs:ro+ports=27015-27050+ram=4096 Mine",
            true,
            false,
            false,
        ),
        (
            "pkg_shop shop+audio+vfs=ro+home=dir:/vol0/cranos/homes/pkg_shop Mine",
            false,
            true,
            false,
        ),
        (
            "pkg_shop shop+home=00112233445566778899aabbccddeeff Mine",
            false,
            false,
            false,
        ),
        (
            "pkg_shop shop CPU\npkg_shop shop+render=venus GPU",
            false,
            false,
            true,
        ),
        // The needs of another image do not count.
        (
            "pkg_shop shop Mine\nvr game+web+audio+render=venus+nvenc+vrbus Game",
            false,
            false,
            false,
        ),
    ] {
        let mut entries = parse(catalog.as_bytes()).unwrap();
        let before = entries.clone();
        let used = ImageUse {
            programs: alloc::vec!["shop".into()],
            web,
            audio,
            venus,
        };
        assert_eq!(
            plan_install(&entries, "pkg_shop", None),
            Ok(used),
            "{catalog}"
        );
        let new = parse(b"pkg_shop shop+web+audio+render=venus+clip=auto Shop")
            .unwrap()
            .remove(0);
        assert_eq!(
            register_install(&mut entries, new),
            InstalledEntry::Kept(before[0].label.clone())
        );
        assert_eq!(entries, before, "an install must not add access: {catalog}");
        assert!(format_catalog(&entries).is_ok());
    }
}

#[test]
fn an_install_that_would_break_an_entry_stops_before_the_build() {
    for catalog in [
        "pkg_shop shop+render=venus+nvenc A",
        "pkg_shop shop+render=venus+nvenc+vrbus+openvr=steamvr A",
        "pkg_shop shop+render=venus+nvenc+vrbus+openvr=steamvr A\n\
             pkg_shop shop+render=venus+nvenc+vrbus+openvr=opencomposite B",
        "pkg_shop shop+web+render=venus+nvenc+vr=192.168.1.42:9950 A",
        "pkg_shop shop+web+render=direct+vr=192.168.1.42:9950 A",
        "pkg_shop shop+render=cpu A",
    ] {
        let entries = parse(catalog.as_bytes()).unwrap();
        assert!(
            plan_install(&entries, "pkg_shop", None).is_err(),
            "{catalog}"
        );
        assert!(
            plan_install(&entries, "pkg_other", None).is_ok(),
            "{catalog}"
        );
        // An application that joins a container brings the settings of the container.
        assert!(
            plan_install(&[], "pkg_shop", Some(&entries[0])).is_err(),
            "{catalog}"
        );
    }
    let full: String = (0..MAX_ENTRIES)
        .map(|n| format!("pkg_{n} app App {n}\n"))
        .collect();
    let entries = parse(full.as_bytes()).unwrap();
    assert!(plan_install(&entries, "pkg_new", None).is_err());
    assert!(plan_install(&entries, "pkg_0", None).is_ok());

    // A repeated install finds its entry. A new application does not fit and must stop before the move.
    assert!(plan_install(&entries, "pkg_0", Some(&entries[0])).is_ok());
    let mut next = entries.clone();
    assert_eq!(
        register_install(&mut next, entries[0].clone()),
        InstalledEntry::Kept("App 0".into())
    );
    assert!(format_catalog(&next).is_ok());
    let new = parse(b"pkg_0 other Other").unwrap().remove(0);
    assert_eq!(
        register_install(&mut next, new),
        InstalledEntry::Added("Other".into())
    );
    assert!(format_catalog(&next).is_err());
}

#[test]
fn an_image_keeps_every_program_and_the_support_that_each_one_needs() {
    let entries =
        parse(b"pkg_shop shop A\npkg_shop editor+audio B\npkg_shop shop+render=venus C\nvr game D")
            .unwrap();
    let mut used = ImageUse {
        programs: alloc::vec!["shop".into(), "editor".into()],
        web: false,
        audio: true,
        venus: true,
    };
    assert_eq!(plan_install(&entries, "pkg_shop", None), Ok(used.clone()));
    let added = parse(b"pkg_shop app+web New").unwrap().remove(0);
    used.web = true;
    assert_eq!(plan_install(&entries, "pkg_shop", Some(&added)), Ok(used));
}

#[test]
fn each_package_has_its_own_valid_image_name() {
    assert_eq!(package_image("firefox"), "pkg_firefox");
    assert_eq!(package_image("7zip-gui"), "pkg_7zip-gui");
    assert_eq!(package_image("gtk+3.0@x_z"), "pkg2_gtk_p3_d0_ax__z");
    // An older install of "pkg+lib" is pkg_pkg_lib. No package takes that image over.
    assert_eq!(package_image("pkg+lib"), "pkg2_pkg_plib");
    let packages = [
        "a_b", "a.b", "a+b", "a@b", "a-b", "ab", "a_.b", "a._b", "a_db", "a__b", "a_pb",
    ];
    for (n, package) in packages.iter().enumerate() {
        assert!(plan_install(&[], &package_image(package), None).is_ok());
        assert!(
            packages[..n]
                .iter()
                .all(|p| package_image(p) != package_image(package))
        );
        assert!(is_package_image(&package_image(package)));
    }
    assert!(plan_install(&[], &package_image(&"x".repeat(44)), None).is_ok());
    assert!(plan_install(&[], &package_image(&"x".repeat(45)), None).is_err());
}

#[test]
fn a_package_cannot_add_rights_through_its_names() {
    for program in ["", "shop+vfs=ro", "shop Shop\nshop", "../shop", "shop\n"] {
        assert!(package_app("shop", program, "Shop").is_err(), "{program:?}");
    }
    let label = |text: &str| package_app("shop", "shop-app", text).unwrap().1;
    assert_eq!(label(" My Shop "), "My Shop");
    assert_eq!(
        label("Shop\npkg_shop shop+vfs=ro Other"),
        "Shoppkg_shop shop+vfs=ro Other"
    );
    assert_eq!(label("\n\t "), "shop");
    assert_eq!(label(&"x".repeat(500)).chars().count(), MAX_LABEL_CHARS);
    let row = format!("pkg_shop shop-app {}", label("+vfs=ro +web"));
    let entry = parse(row.as_bytes()).unwrap().remove(0);
    assert_eq!(
        (entry.program(), entry.vfs_ro, entry.web),
        ("shop-app", false, false)
    );
}

#[test]
fn an_install_folder_is_known_by_its_name() {
    for id in [0, 7, u64::MAX] {
        assert!(is_install_folder(&install_folder(id)));
    }
    for name in [
        "job-",
        "job-1",
        "pkg_shop.img",
        "job-000000000000000g",
        "xjob-0000000000000000",
    ] {
        assert!(!is_install_folder(name), "{name}");
    }
}

#[test]
fn a_new_package_gets_a_free_label() {
    let mut entries = parse(b"shared firefox+web Firefox\nother b Firefox 2").unwrap();
    let new = parse(b"pkg_firefox firefox+web Firefox").unwrap().remove(0);
    assert_eq!(
        register_install(&mut entries, new),
        InstalledEntry::Added("Firefox 3".into())
    );
    assert_eq!(entries.len(), 3);
    assert!(format_catalog(&entries).is_ok());

    let long = "\u{e9}".repeat(MAX_LABEL_CHARS);
    let row = |image: &str| {
        parse(format!("{image} app {long}").as_bytes())
            .unwrap()
            .remove(0)
    };
    let mut entries = alloc::vec![row("pkg_a")];
    register_install(&mut entries, row("pkg_b"));
    assert_eq!(entries[1].label.chars().count(), MAX_LABEL_CHARS);
    assert!(entries[1].label.ends_with(" 2"));
    assert!(format_catalog(&entries).is_ok());
}

#[test]
fn launch_selects_the_installed_image_without_importing_workspace_files() {
    let entries =
        parse(b"# two clients\r\ndesktop web+web Web browser\ndesktop reader Documents\n").unwrap();
    assert!(entries[0].web);
    assert!(!entries[1].web);
    assert_eq!(entries[0].label, "Web browser");
    assert_eq!(entries[0].disk(), "vol0:/cranos/desktop.img");
    assert_eq!(entries[0].disk(), entries[1].disk());
    assert_eq!(
        entries[1].script(),
        format!(
            "#!/usr/bin/bash\nexport CRANOS_XRGB=1\n{DEVPTS_SETUP}[ -x /mnt/cranos_root ] && exec /mnt/cranos_root reader /mnt/launch.sh\nexec bash /mnt/launch.sh reader\n"
        )
    );
    assert_ne!(entries[0].script(), entries[1].script());
}

#[test]
fn render_backend_requires_a_single_explicit_grant() {
    let entries = parse(b"d a+render=gpu A\nd b+render=cpu B\nd c C\nd v+render=venus V").unwrap();
    assert_eq!(entries[0].render, Some(Backend::Hardware));
    assert_eq!(entries[1].render, Some(Backend::Reference));
    assert!(entries[1].script().contains("/render.sh"));
    assert!(!entries[1].script().contains("CRANOS_VENUS=1"));
    assert_eq!(entries[2].render, None);
    assert!(!entries[2].script().contains("/render.sh"));
    assert_eq!(entries[3].render, Some(Backend::Venus));
    assert!(entries[3].script().contains("CRANOS_VENUS=1"));
    assert!(entries[3].script().contains("CRANOS_WAYLAND=1"));
    assert!(entries[3].script().contains("/render.sh"));
    assert!(parse(b"d a+render=cpu+render=gpu A").is_err());
    assert!(parse(b"d a+render=venus+render=gpu A").is_err());
    assert!(parse(b"d a+render=bad A").is_err());
}

#[test]
fn additional_ports_are_local_to_the_requested_client() {
    let entries =
        parse(b"disk shop+web+ports=27015-27050+ram=3072 Store\ndisk browser+web Web").unwrap();
    assert_eq!(entries[0].extra, Ports::new(27015, 27050));
    assert!(entries[0].web && entries[1].web);
    assert!(entries[1].extra.is_none());
    assert_eq!(entries[0].memory_mib, 3072);
    assert_eq!(entries[1].memory_mib, 0);
    assert_eq!(entries[1].vcpus, 0);
    let offline = parse(b"disk calc+ram=512 Calculator").unwrap();
    assert_eq!(offline[0].memory_mib, 512);
    assert!(!offline[0].web);
    assert!(!entries[0].script().contains("27015"));
}

#[test]
fn homes_are_optional_and_exclusive_to_an_installation() {
    let id = "abcdef1234567890abcdef1234567890";
    let rows = format!("disk a+home={id} A\ndisk b B");
    let parsed = parse(rows.as_bytes()).unwrap();
    assert!(parsed[0].script().contains("CRANOS_HOME=1"));
    assert!(!parsed[1].script().contains("CRANOS_HOME"));
    assert!(!parsed[0].script().contains(id));
    assert!(parse(format!("{rows}\ndisk c+home={id} C").as_bytes()).is_err());
    assert!(parse(format!("disk a+home={id}+home={id} A").as_bytes()).is_err());
    assert!(parse(b"disk a+home=xxx A").is_err());
}

#[test]
fn bad_rows_reject_the_entire_catalog() {
    for row in [
        "../root a A",
        "disk a;id A",
        "disk a+unknown A",
        "disk x+ram=8194 A",
        "disk x+ram=255 A",
        "disk x+ram=511 A",
        "disk x+ram=512+ram=1024 A",
        "disk x+ram= A",
        "disk x++web A",
        "disk x+ports=27015-27050 A",
        "disk x+web+ports=1023-1024 A",
        "disk x+web+ports=27050-27015 A",
        "disk x+web+ports=1024-1088 A",
        "disk x+web+ports=65535-65536 A",
        "disk x+web+ports=9- A",
        "disk x+web+ports=1024-1024+ports=1024-1024 A",
        "disk a+web+web A",
        "disk a+web Alias",
        "disk -x A",
        "disk a/A A",
        "disk a",
        "disk a Foo",
        "disk z Original",
        "x y A\tB",
        "disk vr+nvenc VR",
        "disk vr+render=venus+nvenc+nvenc VR",
        "disk vr+render=venus+vr=192.168.1.42:9950 VR",
        "disk vr+render=venus+nvenc+vr=192.168.1.42:5900 VR",
        "disk vr+render=venus+nvenc+vr=8.8.8.8:9950 VR",
    ] {
        let text = format!("disk a Original\n{row}");
        assert!(parse(text.as_bytes()).is_err(), "{row}");
    }
    assert!(parse(&[0xff]).is_err());
    assert!(parse(&[b' '; MAX_BYTES]).is_ok());
    assert!(parse(&[b' '; MAX_BYTES + 1]).is_err());
    let max_rows: String = (0..MAX_ENTRIES)
        .map(|i| format!("img{i} app{i} App {i}\n"))
        .collect();
    assert_eq!(parse(max_rows.as_bytes()).unwrap().len(), MAX_ENTRIES);
    let mut exact_max = max_rows.into_bytes();
    exact_max.resize(MAX_BYTES, b' ');
    assert_eq!(parse(&exact_max).unwrap().len(), MAX_ENTRIES);
    exact_max.push(b' ');
    assert!(parse(&exact_max).is_err());
    let over_rows: String = (0..=MAX_ENTRIES)
        .map(|i| format!("img{i} app{i} App {i}\n"))
        .collect();
    assert!(parse(over_rows.as_bytes()).is_err());
}

#[test]
fn nvenc_and_scoped_vr_grants_require_venus_and_never_leak_peer_ip_into_script() {
    let entries = parse(
        b"desktop steamvr+web+render=venus+nvenc+vr=192.168.1.42:9950:9951-9966 SteamVR\n\
              desktop vr_tcp+render=venus+nvenc+vr=192.168.1.42:9950 Offline VR\n",
    )
    .unwrap();
    assert!(entries[0].nvenc && entries[0].web);
    assert_eq!(
        entries[0].vr_grant,
        VrPeerGrant::new([192, 168, 1, 42], 9950, Ports::new(9951, 9966))
    );
    assert!(entries[0].script().contains("CRANOS_NVENC=1"));
    assert!(entries[0].script().contains("CRANOS_VR_PORT=9950"));
    assert!(
        entries[0]
            .script()
            .contains("CRANOS_VR_UDP_PORTS=9951-9966")
    );
    assert!(!entries[0].script().contains("192.168.1.42"));

    assert!(entries[1].nvenc && !entries[1].web);
    assert_eq!(
        entries[1].vr_grant,
        VrPeerGrant::new([192, 168, 1, 42], 9950, None)
    );
    assert!(entries[1].script().contains("CRANOS_VR_PORT=9950"));
    assert!(!entries[1].script().contains("CRANOS_VR_UDP_PORTS"));
}

#[test]
fn direct_gpu_and_vcpus_grants_validate_bounds_and_export_env() {
    let home = "abcdef1234567890abcdef1234567890";
    let cfg = format!(
        "vrbs steam+web+ports=27015-27050+ram=6144+vcpus=6+render=direct+home={home}+vr=192.168.1.42:9950:50000-50063 Beat Saber Direct\n\
             vrbs steam+web+ram=6144+vcpus=6+render=venus+nvenc+home={home}+vr=192.168.1.42:9950 Beat Saber Venus\n"
    );
    let entries = parse(cfg.as_bytes()).unwrap();
    assert_eq!(entries[0].render, Some(Backend::DirectGpu));
    assert_eq!(entries[0].vcpus, 6);
    assert_eq!(entries[0].home, entries[1].home);
    assert!(!entries[0].nvenc);
    assert!(entries[0].script().contains("CRANOS_DIRECT_GPU=1"));
    assert!(entries[0].script().contains("CRANOS_HOME=1"));
    assert!(entries[0].script().contains("CRANOS_VR_PORT=9950"));
    assert!(
        entries[0]
            .script()
            .contains("CRANOS_VR_UDP_PORTS=50000-50063")
    );
    assert!(!entries[0].script().contains("192.168.1.42"));
    assert!(!entries[0].script().contains("CRANOS_VENUS=1"));

    assert_eq!(entries[1].render, Some(Backend::Venus));
    assert_eq!(entries[1].vcpus, 6);
    assert!(entries[1].script().contains("CRANOS_VENUS=1"));
    assert!(entries[1].script().contains("CRANOS_WL_DIRECT=1"));
    assert!(entries[1].script().contains("mount -n -t devpts"));
    assert!(entries[1].script().contains("CRANOS_HOME=1"));
    assert!(!entries[1].script().contains("CRANOS_DIRECT_GPU=1"));

    // Duplicate same image+program+render must still be rejected, and another installation cannot share home.
    assert!(
        parse(b"vrbs steam+render=direct Direct A\nvrbs steam+render=direct Direct B\n").is_err()
    );
    assert!(
        parse(
            format!(
                "vrbs steam+render=direct+home={home} Steam Direct\n\
                     vrbs other+render=venus+home={home} Other Venus\n"
            )
            .as_bytes()
        )
        .is_err()
    );

    // Same-index and sibling-renderer saved-home conflict detection (Temporary skips this check).
    let other_home = "11111111111111111111111111111111";
    let mixed = parse(
        format!(
            "vrbs steam+render=direct+home={home} Steam Direct\n\
                 vrbs steam+render=venus+nvenc+home={home} Steam Venus\n\
                 desktop chrome+home={other_home} Chrome\n\
                 desktop calc Calc\n"
        )
        .as_bytes(),
    )
    .unwrap();
    assert!(saved_home_conflict(&mixed, 0, 0));
    assert!(saved_home_conflict(&mixed, 0, 1));
    assert!(saved_home_conflict(&mixed, 1, 0));
    assert!(!saved_home_conflict(&mixed, 0, 2));
    assert!(!saved_home_conflict(&mixed, 0, 3));
    assert!(saved_home_conflict(&mixed, 3, 3));
    assert!(saved_home_conflict(&[], 0, 0));

    for bad in [
        "disk a+vcpus=0 A",
        "disk a+vcpus=9 A",
        "disk a+vcpus=2+vcpus=4 A",
        "disk a+vcpus=abc A",
        "disk a+render=direct+nvenc A",
        "disk a+render=direct+render=venus A",
        "disk a+vrbus A",
        "disk a+render=venus+vrbus A",
        "disk a+render=venus+nvenc+vrbus+vrbus A",
        "disk a+render=venus+nvenc+vrbus+vr=192.168.1.42:9950 A",
    ] {
        assert!(parse(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn vrbus_exports_env_without_guest_network_or_legacy_vr_port() {
    let entries =
        parse(b"vrbs steam+render=venus+nvenc+vrbus+ram=6144+vcpus=6 Beat Saber Bare-Metal\n")
            .unwrap();
    assert_eq!(entries.len(), 1);
    assert!(entries[0].nvenc);
    assert!(entries[0].vrbus);
    assert!(!entries[0].web);
    assert!(entries[0].vr_grant.is_none());
    let script = entries[0].script();
    assert!(script.contains("CRANOS_VENUS=1"));
    assert!(script.contains("CRANOS_NVENC=1"));
    assert!(script.contains("CRANOS_VR_BUS=1"));
    assert!(!script.contains("CRANOS_WEB=1"));
    assert!(!script.contains("CRANOS_VR_PORT="));
}

#[test]
fn clipboard_policy_grant_round_trips_and_rejects_duplicates() {
    use crate::clipboard::ClipboardPolicy;
    let entries = parse(
        b"venus chrome+web+clip=auto Chrome Auto\n\
              venus calc+clip=manual Calc Manual\n\
              venus notes Notes Default\n",
    )
    .unwrap();
    assert_eq!(entries[0].clipboard_policy, ClipboardPolicy::Auto);
    assert_eq!(entries[1].clipboard_policy, ClipboardPolicy::Manual);
    assert_eq!(entries[2].clipboard_policy, ClipboardPolicy::Manual);

    let updated = entries[2]
        .clone()
        .with_clipboard_policy(ClipboardPolicy::Auto);
    assert_eq!(updated.clipboard_policy, ClipboardPolicy::Auto);
    let serialized = format_catalog(&[entries[0].clone(), entries[1].clone(), updated]).unwrap();
    let reparsed = parse(serialized.as_bytes()).unwrap();
    assert_eq!(reparsed[0].clipboard_policy, ClipboardPolicy::Auto);
    assert_eq!(reparsed[1].clipboard_policy, ClipboardPolicy::Manual);
    assert_eq!(reparsed[2].clipboard_policy, ClipboardPolicy::Auto);

    for bad in [
        "venus a+clip=invalid A",
        "venus a+clip=auto+clip=manual A",
        "venus a+clip= A",
    ] {
        assert!(parse(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn vrbus_and_legacy_vr_coexist_on_one_image_with_shared_home_mutex() {
    let home = "abcdef1234567890abcdef1234567890";
    let cfg = format!(
        "vrbs steam+web+ram=6144+vcpus=6+render=venus+nvenc+home={home}+vr=192.168.1.42:9950 Beat Saber Legacy\n\
             vrbs steam+web+ram=6144+vcpus=6+render=venus+nvenc+home={home}+vrbus Beat Saber Bare-Metal\n"
    );
    let entries = parse(cfg.as_bytes()).unwrap();
    assert_eq!(entries.len(), 2);
    assert!(!entries[0].vrbus && entries[0].vr_grant.is_some());
    assert!(entries[1].vrbus && entries[1].vr_grant.is_none());
    assert!(saved_home_conflict(&entries, 0, 1));
    assert!(
        parse(
            b"vrbs steam+render=venus+nvenc+vrbus First\n\
                  vrbs steam+render=venus+nvenc+vrbus Second\n"
        )
        .is_err()
    );
}

#[test]
fn openvr_variants_share_home_with_mutex_and_export_runtime() {
    let home = "abcdef1234567890abcdef1234567890";
    let cfg = format!(
        "vrsteam steam+web+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=opencomposite+home={home} Steam VR (OpenXR)\n\
             vrsteam steam+web+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=steamvr+home={home} Steam VR (SteamVR)\n"
    );
    let entries = parse(cfg.as_bytes()).unwrap();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0].openvr, Some(OpenVrRuntime::OpenComposite));
    assert_eq!(entries[1].openvr, Some(OpenVrRuntime::SteamVr));
    assert!(
        entries[0]
            .script()
            .contains("export CRANVR_OPENVR=opencomposite\n")
    );
    assert!(
        entries[1]
            .script()
            .contains("export CRANVR_OPENVR=steamvr\n")
    );
    assert!(saved_home_conflict(&entries, 0, 1));
    for bad in [
        "vrsteam steam+openvr=steamvr NoVr",
        "vrsteam steam+render=venus+nvenc+openvr=steamvr NoTransport",
        "vrsteam steam+render=venus+nvenc+vrbus+openvr=bogus Bad",
        "vrsteam steam+render=venus+nvenc+vrbus+openvr=opencomposite+openvr=steamvr Dup",
        "vrsteam steam+render=venus+nvenc+vrbus+openvr=steamvr A\nvrsteam steam+render=venus+nvenc+vrbus+openvr=steamvr B\n",
    ] {
        assert!(parse(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn vfs_ro_is_opt_in_and_rejects_write_or_duplicate_grants() {
    let entries = parse(b"fm ranger+vfs=ro Ranger\nplain calc Calc\n").unwrap();
    assert!(entries[0].vfs_ro);
    assert!(!entries[1].vfs_ro);
    assert!(
        entries[0]
            .script()
            .contains("test -f /mnt/etc/cran-vfs-ro-v1 || exit 79\n")
    );
    assert!(entries[0].script().contains("export CRANOS_VFS_RO=1\n"));
    assert!(!entries[1].script().contains("CRANOS_VFS_RO"));
    for bad in [
        "fm ranger+vfs=rw Ranger",
        "fm ranger+vfs=ro+vfs=ro Ranger",
        "fm ranger+vfs Ranger",
    ] {
        assert!(parse(bad.as_bytes()).is_err(), "{bad}");
    }
}

#[test]
fn format_catalog_round_trips_all_capabilities_and_rejects_invalid_entries() {
    let home_a = crate::block_volume::Id::parse("abcdef1234567890abcdef1234567890").unwrap();
    let home_b = crate::block_volume::Id::parse("11223344556677889900aabbccddeeff").unwrap();
    let raw = format!(
        "venus chrome+web+audio+vfs=ro+ram=2048+vcpus=4+render=venus+home={h_a} Chrome\n\
             vrsteam steam+web+ports=27015-27050+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=opencomposite+home={h_b} Beat Saber VR\n\
             vrsteam steam+web+ram=6144+vcpus=6+render=venus+nvenc+vrbus+openvr=steamvr+home={h_b} SteamVR\n\
             tools calc+ram=512 Calculator\n",
        h_a = home_a.to_hex(),
        h_b = home_b.to_hex(),
    );
    let parsed = parse(raw.as_bytes()).unwrap();
    let formatted = format_catalog(&parsed).unwrap();
    assert_eq!(parse(formatted.as_bytes()).unwrap(), parsed);

    // Constructing an invalid entry (vrbus without nvenc) fails closed.
    assert!(
        Entry::new(
            "vr".into(),
            "steam".into(),
            "Bad VR".into(),
            true,
            false,
            false,
            None,
            Some(Backend::Venus),
            false,
            true,
            Some(OpenVrRuntime::OpenComposite),
            None,
            None,
            4096,
            4,
        )
        .is_err()
    );
    // Duplicate home across distinct installations fails in format_catalog.
    let mut conflict = parsed.clone();
    conflict[3].home = Some(home_a);
    assert!(format_catalog(&conflict).is_err());
}

#[test]
fn a_share_group_writes_its_home_in_one_row() {
    let rows = "a one+share=work+home=dir:/vol0/homes/a A\n#group-home\na two+share=work B\nb two+share=work C\na three D\n";
    let mut entries = parse(rows.as_bytes()).unwrap();
    let homes = |entries: &[Entry]| {
        entries
            .iter()
            .map(|e| e.home_dir.clone())
            .collect::<Vec<_>>()
    };
    let a = Some(String::from("/vol0/homes/a"));
    assert_eq!(homes(&entries), [a.clone(), a.clone(), None, None]);
    assert_eq!(format_catalog(&entries).unwrap(), rows);
    // A row without the line keeps its temporary home, as in the file of an older version.
    let old = rows.replace("#group-home\n", "");
    let entries_of_old = parse(old.as_bytes()).unwrap();
    assert_eq!(homes(&entries_of_old), [a.clone(), None, None, None]);
    assert_eq!(format_catalog(&entries_of_old).unwrap(), old);

    // Each row can change the home of its group.
    for (index, home) in [
        (1, Some("/vol0/homes/new")),
        (0, None),
        (0, Some("/vol0/homes/a")),
    ] {
        let changed = entries[index]
            .clone()
            .with_home_dir(home.map(String::from))
            .unwrap();
        replace_entry(&mut entries, index, changed);
        let home = home.map(String::from);
        // The group has no common home after the second change.
        let other = if index == 0 && home.is_some() {
            None
        } else {
            home.clone()
        };
        assert_eq!(homes(&entries), [home, other, None, None]);
        assert_eq!(
            parse(format_catalog(&entries).unwrap().as_bytes()).unwrap(),
            entries
        );
    }
    let mut entries = parse(rows.as_bytes()).unwrap();
    // The other rows keep the home when the first row goes away.
    let mut rest = entries.clone();
    rest.remove(0);
    assert_eq!(
        homes(&parse(format_catalog(&rest).unwrap().as_bytes()).unwrap()),
        [a, None, None]
    );
    // An application that leaves the group cannot take the home with it.
    let alone = entries[1]
        .clone()
        .with_policy(true, Vec::new(), None)
        .unwrap();
    replace_entry(&mut entries, 1, alone);
    assert!(format_catalog(&entries).is_err());

    for conflict in [
        "#group-home\na two+share=work B\n",
        "a one+share=work+home=dir:/h/a A\n#group-home\na two+share=play B\n",
        "a one+share=work+home=dir:/h/a A\n#group-home\na two+share=work+home=dir:/h/b B\n",
        "a one+home=dir:/h/a A\na two+home=dir:/h/a B\n",
        "a one+share=work+home=dir:/h/a A\na two+share=play+home=dir:/h/a B\n",
        "a one+share=work+home=dir:/h/a A\nb one+share=work+home=dir:/h/a B\n",
        "a one+home=dir:/h/a A\na two+share=work+home=dir:/h/a B\n",
    ] {
        assert!(parse(conflict.as_bytes()).is_err(), "{conflict}");
    }
    // A row with another home keeps it.
    let own = parse(
        b"a one+share=work+home=dir:/vol0/homes/a A\na two+share=work+home=dir:/vol0/homes/b B\n",
    )
    .unwrap();
    assert_eq!(own[1].home_dir.as_deref(), Some("/vol0/homes/b"));
    assert_eq!(
        parse(format_catalog(&own).unwrap().as_bytes()).unwrap(),
        own
    );
}

#[test]
fn the_switch_for_the_memory_is_a_line_that_an_older_version_skips() {
    let rows = "pkg_notes notes Notes\n#keep-memory=off\npkg_mail mail+share=work+home=dir:/vol0/homes/a Mail\n\
                    #keep-memory=off\n#group-home\npkg_mail news+share=work News\npkg_gimp gimp GIMP\n";
    let entries = parse(rows.as_bytes()).unwrap();
    assert_eq!(keeps(&entries), [true, false, false, true]);
    assert_eq!(entries[2].home_dir, entries[1].home_dir);
    assert_eq!(format_catalog(&entries).unwrap(), rows);

    // An older version reads each row without an option that it does not know.
    let old: String = rows
        .lines()
        .filter(|l| !l.starts_with("#keep"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_eq!(keeps(&parse(old.as_bytes()).unwrap()), [true; 4]);
    assert!(!format_entry(&entries[1]).contains("memory"));
}

fn keeps(entries: &[Entry]) -> Vec<bool> {
    entries.iter().map(|e| e.keep_memory).collect()
}

#[test]
fn the_switch_for_the_memory_belongs_to_the_container() {
    let rows =
        "a one+share=work One\na two+share=work Two\na three Three\nb one+share=work Other image\n";
    let mut entries = parse(rows.as_bytes()).unwrap();
    let mut change = |index: usize, group: Option<&str>, keep: bool| {
        let row = entries[index]
            .clone()
            .with_policy(true, Vec::new(), group.map(String::from))
            .unwrap();
        replace_entry(&mut entries, index, row.with_keep_memory(keep));
        assert_eq!(
            parse(format_catalog(&entries).unwrap().as_bytes()).unwrap(),
            entries
        );
        keeps(&entries)
    };
    assert_eq!(change(1, Some("work"), false), [false, false, true, true]);
    // A program that comes into the container takes its switch. One that leaves it keeps its own.
    assert_eq!(change(2, Some("work"), true), [false, false, false, true]);
    assert_eq!(change(2, None, true), [false, false, true, true]);
    assert_eq!(change(0, Some("work"), true), [true, true, true, true]);
    assert_eq!(change(2, None, false), [true, true, false, true]);

    // The same holds for a new program.
    let new = |keep: bool| {
        parse(b"a four+share=work Four\n")
            .unwrap()
            .remove(0)
            .with_keep_memory(keep)
    };
    let mut on = entries.clone();
    register_install(&mut on, new(true));
    assert_eq!(keeps(&on), [true, true, false, true, true]);
    add_entry(&mut entries, new(false));
    assert_eq!(keeps(&entries), [false, false, false, true, false]);
    entries.pop();
    add_entry(&mut entries, new(true));
    assert_eq!(keeps(&entries), [false, false, false, true, false]);
}

#[test]
fn container_mounts_grants_and_share_policy_round_trip_and_validate() {
    let raw = b"vrsteam steam+web+mount=steamwin=/ntfs2/steamwin:cow+mount=media=/ntfs2/Media:ro+share=desktop+grants=off+ram=6144+vcpus=6 Steam VR\n";
    let entries = parse(raw).unwrap();
    assert_eq!(entries.len(), 1);
    assert!(!entries[0].allow_grants);
    assert_eq!(entries[0].share_group.as_deref(), Some("desktop"));
    assert_eq!(entries[0].mounts.len(), 2);
    assert_eq!(entries[0].mounts[0].alias, "steamwin");
    assert_eq!(entries[0].mounts[0].host_path, "/ntfs2/steamwin");
    assert_eq!(entries[0].mounts[0].mode, MountMode::CopyOnWrite);
    let script = entries[0].script_with_open_file(Some("/grants/7/Big Movie.mp4"));
    assert!(script.contains("export CRANOS_GRANTS=0\n"));
    assert!(script.contains("export CRANOS_MOUNTS=steamwin:cow,media:ro\n"));
    assert!(script.contains("export CRANOS_SHARE_GROUP=desktop\n"));
    assert!(script.contains("export CRANOS_OPEN_FILE='/grants/7/Big Movie.mp4'\n"));
    let formatted = format_catalog(&entries).unwrap();
    assert_eq!(parse(formatted.as_bytes()).unwrap(), entries);

    for bad in [
        "a b+mount=bad=/esp0/WIFI.DAT:ro Secret",
        "a b+mount=dup=/ntfs2/a:ro+mount=dup=/ntfs2/b:ro Dup",
        "a b+mount=../esc=/ntfs2/a:ro BadAlias",
        "a b+mount=ok=/ntfs2/../Windows:ro Traversal",
        "a b+share=BAD_UPPER BadShare",
        "a b+grants=bogus BadGrant",
    ] {
        assert!(parse(bad.as_bytes()).is_err(), "{bad}");
    }

    // Dynamic auto RAM and vCPU sizing is the default and round-trips cleanly.
    let auto_raw = b"venus chrome+web+render=venus+ram=auto+vcpus=auto Chrome Auto\n";
    let auto_entries = parse(auto_raw).unwrap();
    assert_eq!(auto_entries[0].memory_mib, 0);
    assert_eq!(auto_entries[0].vcpus, 0);
    let auto_fmt = format_catalog(&auto_entries).unwrap();
    assert!(!auto_fmt.contains("+ram="));
    assert!(!auto_fmt.contains("+vcpus="));
    assert_eq!(parse(auto_fmt.as_bytes()).unwrap(), auto_entries);
}

#[test]
fn native_directory_home_round_trips_and_enforces_exclusivity() {
    let raw = b"venus chrome+web+render=venus+home=dir:/vol0/cranos/homes/chrome+mount=steamwin=/ntfs2/steamwin:rw Chrome Dir\n\
                    venus chrome+web+render=cpu+home=dir:/vol0/cranos/homes/chrome Chrome Dir CPU\n\
                    venus calc+home=dir:/ntfs2/cranos/homes/calc Calc Dir\n";
    let entries = parse(raw).unwrap();
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].home, None);
    assert_eq!(
        entries[0].home_dir.as_deref(),
        Some("/vol0/cranos/homes/chrome")
    );
    assert!(entries[0].has_persistent_home());
    assert_eq!(entries[0].mounts[0].mode, MountMode::ReadWrite);
    assert!(entries.iter().all(Entry::writes_to_folders));
    let inside = parse(b"venus a A\nvenus b+mount=steam=/ntfs2/steam:ro B\nvenus c+mount=steam=/ntfs2/steam:rw C\n").unwrap();
    assert_eq!(
        inside
            .iter()
            .map(Entry::writes_to_folders)
            .collect::<Vec<_>>(),
        [false, false, true]
    );
    let script = entries[0].script();
    assert!(script.contains("export CRANOS_DIR_HOME=1\n"));
    assert!(!script.contains("export CRANOS_HOME=1\n"));
    assert!(script.contains("export CRANOS_MOUNTS=steamwin:rw\n"));
    assert!(saved_home_conflict(&entries, 0, 1));
    assert!(!saved_home_conflict(&entries, 0, 2));
    let formatted = format_catalog(&entries).unwrap();
    assert!(formatted.contains("+home=dir:/vol0/cranos/homes/chrome"));
    assert_eq!(parse(formatted.as_bytes()).unwrap(), entries);

    for bad in [
        "a b+home=dir:/vol0 RootDir",
        "a b+home=dir:/esp0/homes/a EspDir",
        "a b+home=dir:/ram/tmp RamDir",
        "a b+home=dir:/vol0/../etc TraversalDir",
        "a b+home=dir:/vol0/h/a+home=0123456789abcdef0123456789abcdef BothHomes",
    ] {
        assert!(parse(bad.as_bytes()).is_err(), "{bad}");
    }
}
