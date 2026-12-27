use super::*;

#[test]
fn a_new_package_finds_its_container_by_id_or_by_a_unique_image() {
    let entries = crate::linux_app::parse(
        b"pkg_a one A\npkg_a two B\npkg_b app C\npkg_c app+share=work D\npkg_c other+share=work E",
    )
    .unwrap();
    let (mut profiles, _) = synthesize_from_linux_entries(&entries);
    let id = |wanted: &str| install_target(&profiles, wanted).map(|p| p.id.as_str());
    assert_eq!(id("pkg_a_two"), Ok("pkg_a_two"));
    assert_eq!(id("pkg_b"), Ok("pkg_b_app"));
    assert_eq!(id("pkg_c"), Ok("pkg_c_work"));
    assert!(id("pkg_a").unwrap_err().contains("More than one container"));
    assert!(id("pkg_").is_err() && id("").is_err());
    // A container can have the image name of another one as its ID.
    profiles[2].id = String::from("pkg_c");
    assert_eq!(install_target(&profiles, "pkg_c").unwrap().image, "pkg_b");
    profiles[2].image = String::from("pkgbuilder");
    assert!(install_target(&profiles, "pkg_c").is_err());
}

#[test]
fn an_added_application_starts_with_the_settings_of_its_container() {
    for (row, expected_group, home) in [
        (
            "pkg_a one+web+audio+vfs=ro+share=work+render=venus+clip=auto+ram=2048+vcpus=2 A",
            "work",
            None,
        ),
        (
            "pkg_a one+web+mount=docs=/vol0/docs:ro+home=dir:/vol0/homes/pkg_a A",
            "one",
            Some("/vol0/homes/pkg_a"),
        ),
        ("pkg_a one+web+audio+render=venus A", "one", None),
        (
            "pkg_a one+share=work+mount=docs=/vol0/docs:ro+home=dir:/vol0/homes/pkg_a A",
            "work",
            Some("/vol0/homes/pkg_a"),
        ),
    ] {
        let mut entries = crate::linux_app::parse(row.as_bytes()).unwrap();
        let before = entries[0].clone();
        let saved_cfg = crate::system_config::SystemConfig::default();
        let (profiles, _) = synthesize_from_linux_entries(&entries);
        let target = install_target(&profiles, "pkg_a").unwrap();
        assert!(target.added_entry("two", "B").is_ok());
        let added = add_app_to_container(&mut entries, &saved_cfg, target, "two", "B").unwrap();
        assert_eq!(
            added.installed,
            crate::linux_app::InstalledEntry::Added(String::from("B"))
        );
        assert!(added.catalog_changed);
        assert_eq!(added.share_group.as_deref(), Some(expected_group));
        assert_eq!(added.promoted, before.share_group.is_none());

        let saved = crate::linux_app::format_catalog(&entries).unwrap();
        if home.is_some() {
            assert!(
                saved.contains("#group-home\n"),
                "expected #group-home in:\n{saved}"
            );
        }
        assert_eq!(crate::linux_app::parse(saved.as_bytes()).unwrap(), entries);
        assert_eq!(entries[0].share_group.as_deref(), Some(expected_group));
        assert_eq!(entries[1].share_group.as_deref(), Some(expected_group));
        assert_eq!(
            (entries[0].home, entries[0].home_dir.as_deref()),
            (None, home)
        );
        assert_eq!(
            (entries[1].home, entries[1].home_dir.as_deref()),
            (None, home)
        );
        let settings = |e: &Entry| {
            (
                e.web,
                e.audio,
                e.vfs_ro,
                e.allow_grants,
                e.render,
                e.memory_mib,
                e.vcpus,
            )
        };
        assert_eq!(settings(&entries[1]), settings(&before));
        assert_eq!(entries[1].mounts, before.mounts);
        assert_eq!(entries[1].clipboard_policy, before.clipboard_policy);

        // Both applications share one container profile, and one guest when they have a folder home.
        let (after, apps) = synthesize_from_linux_entries(&entries);
        assert_eq!(after.len(), 1);
        assert!(after[0].shared);
        assert_eq!(after[0].id, added.profile_id);
        let placed = resolve_linux_placement(&apps[1], &after, &entries, &[]).unwrap();
        let ResolvedLinuxPlacement::CatalogEntry {
            catalog_index,
            profile_id,
            ..
        } = placed
        else {
            panic!("no catalog entry: {placed:?}");
        };
        assert_eq!(catalog_index, 1);
        assert_eq!(profile_id, after[0].id);
        for entry in &entries {
            assert_eq!(shares_home(entry, &after, &apps), home.is_some());
        }
    }

    // Switching a saved profile to Temporary clears home_dir on the added entry.
    let entries =
        crate::linux_app::parse(b"pkg_a one+share=work+home=dir:/vol0/homes/pkg_a A").unwrap();
    let (mut profiles, _) = synthesize_from_linux_entries(&entries);
    profiles[0].persistence = LaunchPersistence::Temporary;
    assert_eq!(profiles[0].added_entry("two", "B").unwrap().home_dir, None);

    // Containers with a legacy CRANVOL1 home volume or a mount without a folder home are rejected.
    for row in [
        "pkg_a one+share=work+mount=docs=/vol0/docs:ro A",
        "pkg_a one+mount=docs=/vol0/docs:ro A",
        "pkg_a one+share=work+home=00112233445566778899aabbccddeeff A",
        "pkg_a one+home=00112233445566778899aabbccddeeff A",
    ] {
        let entries = crate::linux_app::parse(row.as_bytes()).unwrap();
        let (profiles, _) = synthesize_from_linux_entries(&entries);
        assert!(profiles[0].added_entry("two", "B").is_err(), "{row}");
    }
}

#[test]
fn a_repeated_install_saves_a_container_that_the_first_one_did_not_save() {
    let entries =
        crate::linux_app::parse(b"pkg_a one+share=work A\npkg_a two+share=work B").unwrap();
    let (_, mut apps) = synthesize_from_linux_entries(&entries);
    let mine = ContainerTarget::Assigned(String::from("mine"));
    assert!(joins_container(&[], &apps[1], &mine, true));
    assert!(joins_container(&[], &apps[1], &mine, false));

    // The user moved the application to another container after the first install.
    apps[1].container_target = ContainerTarget::Dedicated;
    let saved = [apps[1].clone()];
    assert!(!joins_container(&saved, &apps[1], &mine, false));
    assert!(joins_container(&saved, &apps[1], &mine, true));
    apps[1].container_target = mine.clone();
    assert!(!joins_container(&saved, &apps[1], &mine, true));
}

#[test]
fn only_applications_with_one_home_need_one_guest() {
    let place = |rows: &str| {
        let entries = crate::linux_app::parse(rows.as_bytes()).unwrap();
        let (profiles, apps) = synthesize_from_linux_entries(&entries);
        // The launcher gives an application the home of its container.
        apps.iter()
            .map(
                |app| match resolve_linux_placement(app, &profiles, &entries, &[]).unwrap() {
                    ResolvedLinuxPlacement::CatalogEntry { catalog_index, .. } => {
                        shares_home(&entries[catalog_index], &profiles, &apps)
                    }
                    ResolvedLinuxPlacement::Synthesized { entry, .. } => {
                        shares_home(&entry, &profiles, &apps)
                    }
                },
            )
            .collect::<Vec<_>>()
    };
    const HOME: &str = "home=dir:/vol0/homes/a";
    for line in ["", "#group-home\n"] {
        assert_eq!(
            place(&format!(
                "a one+share=work+{HOME} A\n{line}a two+share=work B\n"
            )),
            [true, true]
        );
    }
    // One application, another image, another group or no home.
    assert_eq!(place(&format!("a one+share=work+{HOME} A\n")), [false]);
    assert_eq!(
        place(&format!("a one+share=work+{HOME} A\nb two+share=work B\n")),
        [false, false]
    );
    assert_eq!(
        place(&format!("a one+share=work+{HOME} A\na two+share=play B\n")),
        [false, false]
    );
    assert_eq!(
        place("a one+share=work A\na two+share=work B\n"),
        [false, false]
    );
    assert_eq!(
        place(&format!("a one+{HOME} A\na two+share=work B\n")),
        [false, false]
    );
    // No name of a program changes the rule. A tool of CranOS keeps its own guest.
    for name in ["steam", "wine", "twinery"] {
        assert_eq!(
            place(&format!(
                "a one+share=work+{HOME} A\na {name}+share=work B\n"
            )),
            [true, true]
        );
    }
    assert_eq!(
        place(&format!(
            "a one+share=work+{HOME} A\na shared+share=work B\n"
        )),
        [false]
    );
    // A program from a Windows disk brings its own folder. The guest of the group does not have this folder.
    let rows = format!("a one+share=work+{HOME} A\na wine+share=work B\n");
    let entries = crate::linux_app::parse(rows.as_bytes()).unwrap();
    let (profiles, apps) = synthesize_from_linux_entries(&entries);
    let images = [(String::from("a"), Vec::from(["steam", "wine"].map(String::from)))];
    for number in [None, Some(String::from("10"))] {
        let app = AppRecord {
            id: String::from("win_app"),
            label: String::from("Editor"),
            source: AppSource::Windows,
            command: String::from("/ntfs2/Suite/Editor.exe"),
            backend: AppBackend::LinuxWine,
            container_target: apps[0].container_target.clone(),
            steam_app_id: number,
            library_root: Some(String::from("/ntfs2/Suite")),
        };
        let ResolvedLinuxPlacement::Synthesized { entry, .. } =
            resolve_wine_placement(&app, &profiles, &images).unwrap()
        else {
            panic!("expected a synthesized entry");
        };
        assert!(entry.home_dir.is_some() && !shares_home(&entry, &profiles, &apps));
    }

    // A dedicated launch and a temporary launch do not use the home of the group.
    let rows = format!("a one+share=work+{HOME} A\na two+share=work B\n");
    let entries = crate::linux_app::parse(rows.as_bytes()).unwrap();
    let (profiles, mut apps) = synthesize_from_linux_entries(&entries);
    apps[1].container_target = ContainerTarget::Dedicated;
    let placed = resolve_linux_placement(&apps[1], &profiles, &entries, &[]).unwrap();
    let ResolvedLinuxPlacement::Synthesized { entry, .. } = placed else {
        panic!("{placed:?}")
    };
    assert_eq!(
        (entry.home_dir.as_deref(), entry.share_group.as_deref()),
        (None, None)
    );
    assert!(!shares_home(&entry, &profiles, &apps));
    assert!(!shares_home(&entries[0], &profiles, &apps));
}

#[test]
fn only_the_tools_of_cranos_stay_out_of_the_list_of_programs() {
    let rows = "tools venuscheck GPU Check\n\
                group shared Editor + Calculator\n\
                a calc Calculator\n\
                b wine Wine configuration\n\
                c editor Demo of an editor\n\
                d notes Notes + Tasks\n";
    let entries = crate::linux_app::parse(rows.as_bytes()).unwrap();
    let (_, apps) = synthesize_from_linux_entries(&entries);
    let labels: Vec<&str> = apps.iter().map(|app| app.label.as_str()).collect();
    assert_eq!(
        labels,
        [
            "Calculator",
            "Wine configuration",
            "Demo of an editor",
            "Notes + Tasks"
        ]
    );
    // The other programs keep the numbers that they had without the calculator and Wine.
    let others: Vec<Entry> = entries.into_iter().filter(|entry| !matches!(entry.program(), "calc" | "wine")).collect();
    let (_, without) = synthesize_from_linux_entries(&others);
    let ids = |apps: &[AppRecord]| apps.iter().map(|app| app.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&without), ids(&apps[2..]));
}

#[test]
fn focus_rule_distinguishes_saved_and_temporary_across_launch_triggers() {
    // App Open (System Settings -> Apps -> Open):
    // Temporary never focuses a running Saved (or Temporary) session; Saved focuses only Saved.
    assert_eq!(
        focus_rule_for_launch(
            LaunchTrigger::AppOpen {
                has_open_file: false
            },
            true
        ),
        FocusRunningSession::Never
    );
    assert_eq!(
        focus_rule_for_launch(
            LaunchTrigger::AppOpen {
                has_open_file: false
            },
            false
        ),
        FocusRunningSession::MatchingMode { saved: true }
    );
    assert_eq!(
        focus_rule_for_launch(
            LaunchTrigger::AppOpen {
                has_open_file: true
            },
            false
        ),
        FocusRunningSession::Never
    );

    // Explicit StartGuest (All Containers / context menu / VR):
    // Temporary always starts fresh; Saved focuses only a running Saved session (never Temporary).
    assert_eq!(
        focus_rule_for_launch(LaunchTrigger::ExplicitGuestStart, true),
        FocusRunningSession::Never
    );
    assert_eq!(
        focus_rule_for_launch(LaunchTrigger::ExplicitGuestStart, false),
        FocusRunningSession::MatchingMode { saved: true }
    );

    // Launcher / Dock icon (OpenOrResumeContainer):
    // Only focuses a running session matching the configured mode; switching Saved <-> Temporary
    // never raises the opposite mode.
    assert_eq!(
        focus_rule_for_launch(LaunchTrigger::ContainerIcon, true),
        FocusRunningSession::MatchingMode { saved: false }
    );
    assert_eq!(
        focus_rule_for_launch(LaunchTrigger::ContainerIcon, false),
        FocusRunningSession::MatchingMode { saved: true }
    );
}

#[test]
fn ephemeral_session_applies_only_to_temporary_override_of_persistent_home() {
    let entries = crate::linux_app::parse(
        b"desktop note_dir+home=dir:/vol0/homes/note NoteDir\n\
              desktop note_vol+home=00112233445566778899aabbccddeeff NoteVol\n\
              desktop calc Calc\n",
    )
    .unwrap();
    let (persistent_dir, persistent_vol, stateless) = (&entries[0], &entries[1], &entries[2]);
    assert!(persistent_dir.has_persistent_home());
    assert!(persistent_vol.has_persistent_home());
    assert!(!stateless.has_persistent_home());

    assert!(is_ephemeral_session(persistent_dir, true));
    assert!(!is_ephemeral_session(persistent_dir, false));
    assert!(is_ephemeral_session(persistent_vol, true));
    assert!(!is_ephemeral_session(persistent_vol, false));
    assert!(!is_ephemeral_session(stateless, true));
    assert!(!is_ephemeral_session(stateless, false));
}
