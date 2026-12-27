use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, ResolvedLinuxPlacement,
    LinuxIds, add_app_to_container, apply_saved_app_overrides, can_dispatch_to_warm_zygote,
    matches_linux_install, reconcile_promoted_container_config, resolve_linux_placement,
    resolve_windows_placement, resolve_wine_app_launch, resolve_wine_placement, sanitize_id,
    shares_home, synthesize_from_linux_entries, synthesize_linux_catalog, valid_id,
};
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::LaunchPersistence;
use cranos_runtime::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};
use cranos_runtime::zygote::{
    CAP_WAYLAND, SPAWN_FLAG_WAYLAND, ZygoteCommand, ZygoteGroupTable, decode_command,
    encode_command,
};

fn make_catalog_chrome(share_group: Option<&str>, home_dir: Option<&str>) -> Entry {
    let mut e = Entry::new(
        String::from("venus"),
        String::from("chrome"),
        String::from("Google Chrome"),
        true,
        true,
        false,
        None,
        Some(Backend::Venus),
        false,
        false,
        None,
        None,
        None,
        0,
        0,
    )
    .unwrap()
    .with_policy(true, Vec::new(), share_group.map(String::from))
    .unwrap();
    if let Some(hd) = home_dir {
        e = e.with_home_dir(Some(String::from(hd))).unwrap();
    }
    e
}

fn make_profile(id: &str, image: &str, shared: bool, share_group: Option<&str>, home_dir: Option<&str>) -> ContainerProfile {
    let mut p = ContainerProfile::new_default(String::from(id), format!("Profile {id}"), String::from(image));
    p.shared = shared;
    p.share_group = share_group.map(String::from);
    p.home_dir = home_dir.map(String::from);
    p.persistence = if home_dir.is_some() {
        LaunchPersistence::Saved
    } else {
        LaunchPersistence::Temporary
    };
    p
}

#[test]
fn placement_isolates_same_image_profiles_and_fails_closed_on_deleted_profile() {
    // Catalog row 0 belongs to `prof_work` on image `venus` with share_group `work`.
    let catalog = vec![make_catalog_chrome(Some("work"), Some("/ntfs2/cranos/homes/work"))];
    let prof_work = make_profile("prof_work", "venus", true, Some("work"), Some("/ntfs2/cranos/homes/work"));
    let mut prof_personal = make_profile(
        "prof_personal",
        "venus",
        true,
        Some("personal"),
        Some("/ntfs2/cranos/homes/personal"),
    );
    prof_personal.mounts.push(ContainerMount {
        alias: String::from("docs"),
        host_path: String::from("/vol0/home/s/docs"),
        mode: MountMode::ReadOnly,
    });
    let profiles = vec![prof_work.clone(), prof_personal.clone()];
    let discovered = vec![(String::from("venus"), vec![String::from("chrome")])];

    let app_work = AppRecord {
        id: String::from("linux_work_chrome"),
        label: String::from("Work Chrome"),
        source: AppSource::Linux,
        command: String::from("chrome"),
        backend: AppBackend::LinuxContainer,
        container_target: ContainerTarget::Assigned(String::from("prof_work")),
        steam_app_id: None,
        library_root: None,
    };
    assert!(matches!(
        resolve_linux_placement(&app_work, &profiles, &catalog, &discovered).unwrap(),
        ResolvedLinuxPlacement::CatalogEntry { catalog_index: 0, .. }
    ));

    // Second profile sharing the EXACT same `venus` image MUST NOT match catalog row 0!
    let app_personal = AppRecord {
        id: String::from("linux_personal_chrome"),
        label: String::from("Personal Chrome"),
        source: AppSource::Linux,
        command: String::from("chrome"),
        backend: AppBackend::LinuxContainer,
        container_target: ContainerTarget::Assigned(String::from("prof_personal")),
        steam_app_id: None,
        library_root: None,
    };
    match resolve_linux_placement(&app_personal, &profiles, &catalog, &discovered).unwrap() {
        ResolvedLinuxPlacement::Synthesized { entry, profile_id, .. } => {
            assert_eq!(profile_id, "prof_personal");
            assert_eq!(entry.share_group.as_deref(), Some("personal"));
            assert_eq!(entry.home_dir.as_deref(), Some("/ntfs2/cranos/homes/personal"));
        }
        ResolvedLinuxPlacement::CatalogEntry { catalog_index, .. } => {
            panic!("prof_personal must not collide with catalog row {catalog_index}");
        }
    }

    // Dedicated target MUST NOT match shared catalog row 0 and MUST strip shared home/mounts.
    let app_dedicated = AppRecord {
        container_target: ContainerTarget::Dedicated,
        ..app_personal.clone()
    };
    match resolve_linux_placement(&app_dedicated, &profiles, &catalog, &discovered).unwrap() {
        ResolvedLinuxPlacement::Synthesized { entry, .. } => {
            assert_eq!(entry.share_group, None);
            assert_eq!(entry.home_dir, None);
            assert!(entry.mounts.is_empty());
        }
        ResolvedLinuxPlacement::CatalogEntry { catalog_index, .. } => {
            panic!("Dedicated launch must not reuse shared catalog row {catalog_index}");
        }
    }

    // Deleting `prof_personal` MUST fail closed and NEVER reach catalog row 0!
    let profiles_after_delete = vec![prof_work];
    let err = resolve_linux_placement(&app_personal, &profiles_after_delete, &catalog, &discovered)
        .expect_err("deleted assigned profile must fail closed");
    assert!(err.contains("prof_personal"), "unexpected error: {err}");

    // Effective policy differences (`allow_grants=false` or `ClipboardPolicy::Auto`) MUST NOT
    // match a catalog row with grants enabled / Manual clipboard!
    let cat_no_home = vec![make_catalog_chrome(Some("work"), None)];
    let mut prof_no_grants = make_profile("work_nogrants", "venus", true, Some("work"), None);
    prof_no_grants.allow_grants = false;
    let mut prof_auto_clip = make_profile("work_autoclip", "venus", true, Some("work"), None);
    prof_auto_clip.clipboard_policy = ClipboardPolicy::Auto;
    let policy_profiles = vec![prof_no_grants, prof_auto_clip];
    for (pid, expect_grants, expect_clip) in [
        ("work_nogrants", false, ClipboardPolicy::Manual),
        ("work_autoclip", true, ClipboardPolicy::Auto),
    ] {
        let app = AppRecord {
            container_target: ContainerTarget::Assigned(String::from(pid)),
            ..app_work.clone()
        };
        match resolve_linux_placement(&app, &policy_profiles, &cat_no_home, &discovered).unwrap() {
            ResolvedLinuxPlacement::Synthesized { entry, profile_id, .. } => {
                assert_eq!(profile_id, pid);
                assert_eq!(entry.allow_grants, expect_grants);
                assert_eq!(entry.clipboard_policy, expect_clip);
            }
            ResolvedLinuxPlacement::CatalogEntry { catalog_index, .. } => {
                panic!("profile '{pid}' with distinct policy must not match catalog row {catalog_index}");
            }
        }
    }
}

#[test]
fn only_an_image_that_runs_windows_programs_gets_one() {
    let profiles = vec![
        make_profile("twine", "pkg_twinery", true, None, None),
        make_profile("games", "winebox", false, None, None),
    ];
    // The property of an image decides, so the list holds only the images that have it.
    let old_image = [(String::from("winebox"), vec![String::from("wine")])];
    let mut app = AppRecord {
        id: String::from("win_app_editor"),
        label: String::from("Editor"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/Suite/Editor.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::AnyShared,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/Suite")),
    };
    for target in [ContainerTarget::AnyShared, ContainerTarget::Dedicated] {
        app.container_target = target;
        let ResolvedLinuxPlacement::Synthesized {
            entry, profile_id, ..
        } = resolve_wine_placement(&app, &profiles, &old_image).unwrap()
        else {
            panic!("expected a synthesized entry");
        };
        assert_eq!((profile_id.as_str(), entry.image()), ("games", "winebox"));
        let error = resolve_wine_placement(&app, &profiles, &[]).unwrap_err();
        assert!(error.starts_with("No Linux+Wine container configured"), "{error}");
    }
    // A game of a library needs the start script for its number.
    app.steam_app_id = Some(String::from("10"));
    assert!(resolve_wine_placement(&app, &profiles, &old_image).is_err());
    let with_library = [(
        String::from("winebox"),
        vec![String::from("steam"), String::from("wine")],
    )];
    assert!(resolve_wine_placement(&app, &profiles, &with_library).is_ok());
}

#[test]
fn a_program_of_an_image_is_a_linux_program_with_any_name() {
    let rows = b"pkg_twinery twinery Twinery\nvrsteam wine Wine configuration\nvrsteam steam Store\n";
    let entries = cranos_runtime::linux_app::parse(rows).unwrap();
    let (profiles, mut apps) = synthesize_from_linux_entries(&entries);
    assert_eq!(apps.len(), 3);
    // An older version saved the other choice for each name with these letters.
    let saved: Vec<AppRecord> = apps
        .iter()
        .cloned()
        .map(|app| AppRecord {
            backend: AppBackend::LinuxWine,
            ..app
        })
        .collect();
    apply_saved_app_overrides(&mut apps, saved);
    for (index, app) in apps.iter().enumerate() {
        assert_eq!(app.backend, AppBackend::LinuxContainer, "{}", app.command);
        assert!(matches!(
            resolve_linux_placement(app, &profiles, &entries, &[]).unwrap(),
            ResolvedLinuxPlacement::CatalogEntry { catalog_index, .. } if catalog_index == index
        ));
    }
}

#[test]
fn wine_placement_selects_two_exes_on_same_image_separately_from_documents_cold_and_warm() {
    let wine_prof = make_profile(
        "wine_shared",
        "vrsteam_direct",
        true,
        Some("winebox"),
        Some("/ntfs2/cranos/homes/winebox"),
    );
    let profiles = vec![wine_prof];
    let discovered = vec![(
        String::from("vrsteam_direct"),
        vec![String::from("wine"), String::from("steam")],
    )];

    let editor_app = AppRecord {
        id: String::from("win_app_editor"),
        label: String::from("Win Editor"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/Program Files/Suite/Editor.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::Assigned(String::from("wine_shared")),
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/Program Files/Suite")),
    };
    let viewer_app = AppRecord {
        id: String::from("win_app_viewer"),
        label: String::from("Win Viewer"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/Program Files/Suite/Tools/Viewer.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::Assigned(String::from("wine_shared")),
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/Program Files/Suite")),
    };

    let ResolvedLinuxPlacement::Synthesized { entry: ed_entry, .. } =
        resolve_wine_placement(&editor_app, &profiles, &discovered).unwrap()
    else {
        panic!("expected synthesized Wine entry for Editor");
    };
    let ResolvedLinuxPlacement::Synthesized { entry: vw_entry, .. } =
        resolve_wine_placement(&viewer_app, &profiles, &discovered).unwrap()
    else {
        panic!("expected synthesized Wine entry for Viewer");
    };

    // Cold path: launch scripts carry distinct CRANOS_WINE_EXE + CRANOS_WINE_WORKDIR + separate CRANOS_OPEN_FILE.
    assert_eq!(ed_entry.program(), "wine");
    assert_eq!(vw_entry.program(), "wine");
    let ed_script = ed_entry.script_with_open_file(Some("/grants/1/draft.txt"));
    let vw_script = vw_entry.script_with_open_file(Some("/grants/2/diagram.svg"));
    assert!(ed_script.contains("export CRANOS_WINE_EXE='/host/winapp/Editor.exe'\n"));
    assert!(ed_script.contains("export CRANOS_WINE_WORKDIR='/host/winapp'\n"));
    assert!(ed_script.contains("export CRANOS_OPEN_FILE='/grants/1/draft.txt'\n"));
    assert!(vw_script.contains("export CRANOS_WINE_EXE='/host/winapp/Tools/Viewer.exe'\n"));
    assert!(vw_script.contains("export CRANOS_WINE_WORKDIR='/host/winapp/Tools'\n"));
    assert!(vw_script.contains("export CRANOS_OPEN_FILE='/grants/2/diagram.svg'\n"));

    // Already-running shared container (Zygote) path: distinct wine_exe/workdir + open_file round-trip!
    let mut grp = ZygoteGroupTable::new(
        String::from("winebox"),
        String::from("vrsteam_direct"),
        1,
    );
    grp.mark_ready(CAP_WAYLAND);
    let ed_spec = ed_entry.wine_launch.as_ref().unwrap();
    let vw_spec = vw_entry.wine_launch.as_ref().unwrap();
    let id1 = grp
        .enqueue_spawn_with_wine(
            10,
            None,
            String::from(ed_entry.program()),
            ed_entry.label.clone(),
            SPAWN_FLAG_WAYLAND,
            0,
            String::new(),
            String::from("winapp:cow"),
            String::from("/grants/1/draft.txt"),
            ed_spec.exe.clone(),
            ed_spec.workdir.clone().unwrap_or_default(),
            ed_spec.args.join(" "),
        )
        .unwrap();
    let id2 = grp
        .enqueue_spawn_with_wine(
            10,
            None,
            String::from(vw_entry.program()),
            vw_entry.label.clone(),
            SPAWN_FLAG_WAYLAND,
            0,
            String::new(),
            String::from("winapp:cow"),
            String::from("/grants/2/diagram.svg"),
            vw_spec.exe.clone(),
            vw_spec.workdir.clone().unwrap_or_default(),
            vw_spec.args.join(" "),
        )
        .unwrap();
    assert_eq!(grp.app_label(id1), Some("Win Editor"));
    assert_eq!(grp.app_label(id2), Some("Win Viewer"));

    let c1 = decode_command(&encode_command(&grp.pop_command().unwrap()).unwrap()).unwrap();
    let c2 = decode_command(&encode_command(&grp.pop_command().unwrap()).unwrap()).unwrap();
    assert_eq!(
        c1,
        ZygoteCommand::Spawn {
            app_id: id1,
            surface_id: 10,
            flags: SPAWN_FLAG_WAYLAND,
            mem_limit_mib: 0,
            program: String::from("wine"),
            home_subpath: String::new(),
            mounts_csv: String::from("winapp:cow"),
            open_file: String::from("/grants/1/draft.txt"),
            wine_exe: String::from("/host/winapp/Editor.exe"),
            wine_workdir: String::from("/host/winapp"),
            wine_args: String::new(),
        }
    );
    assert_eq!(
        c2,
        ZygoteCommand::Spawn {
            app_id: id2,
            surface_id: 10,
            flags: SPAWN_FLAG_WAYLAND,
            mem_limit_mib: 0,
            program: String::from("wine"),
            home_subpath: String::new(),
            mounts_csv: String::from("winapp:cow"),
            open_file: String::from("/grants/2/diagram.svg"),
            wine_exe: String::from("/host/winapp/Tools/Viewer.exe"),
            wine_workdir: String::from("/host/winapp/Tools"),
            wine_args: String::new(),
        }
    );

    // Deleting the assigned Wine profile fails closed.
    assert!(resolve_wine_placement(&editor_app, &[], &discovered).is_err());

    // An executable outside `library_root` fails closed.
    let escape_app = AppRecord {
        command: String::from("/ntfs2/Windows/System32/cmd.exe"),
        ..editor_app.clone()
    };
    assert!(resolve_wine_placement(&escape_app, &profiles, &discovered).is_err());

    // Conflicting `winapp=/ntfs2/old:cow` mount in profile MUST fail closed (never back `/host/winapp` with old!).
    let mut conflict_prof = profiles[0].clone();
    conflict_prof.mounts.push(ContainerMount {
        alias: String::from("winapp"),
        host_path: String::from("/ntfs2/old"),
        mode: MountMode::CopyOnWrite,
    });
    let new_root_app = AppRecord {
        command: String::from("/ntfs2/new/Editor.exe"),
        library_root: Some(String::from("/ntfs2/new")),
        ..editor_app.clone()
    };
    let conflict_err = resolve_wine_placement(&new_root_app, &[conflict_prof], &discovered)
        .expect_err("conflicting winapp alias must be rejected");
    assert!(conflict_err.contains("conflicts"), "unexpected error: {conflict_err}");

    // A full mount table missing the required Wine root MUST fail closed.
    let mut full_prof = profiles[0].clone();
    for i in 0..MAX_CONTAINER_MOUNTS {
        full_prof.mounts.push(ContainerMount {
            alias: format!("m{i}"),
            host_path: format!("/ntfs2/dir{i}"),
            mode: MountMode::ReadOnly,
        });
    }
    let full_err = resolve_wine_placement(&new_root_app, &[full_prof], &discovered)
        .expect_err("full mount table missing winapp root must fail closed");
    assert!(full_err.contains("full"), "unexpected error: {full_err}");

    // Warm Zygote dispatch guard refuses entries needing profile mounts, persistent homes,
    // copied files, OR ANY VM-level capability mismatch against the running host VM.
    let host_caps = cranos_runtime::zygote::ZygoteHostCaps {
        web: true,
        audio: false,
        vfs_ro: false,
        allow_grants: true,
        clipboard_policy: ClipboardPolicy::Manual,
        render: Some(Backend::Venus),
        nvenc: false,
        vrbus: false,
        openvr: None,
        ..Default::default()
    };
    assert!(!can_dispatch_to_warm_zygote(&ed_entry, false, &host_caps));
    assert!(!can_dispatch_to_warm_zygote(&ed_entry, true, &host_caps));
    let mut plain_shared = make_catalog_chrome(Some("desktop"), None);
    plain_shared.audio = false;
    assert!(can_dispatch_to_warm_zygote(&plain_shared, false, &host_caps));
    assert!(!can_dispatch_to_warm_zygote(&plain_shared, true, &host_caps));

    // VM-level policy mismatches MUST reject warm reuse (cannot revoke VM rights via guest env).
    let mut no_grants = plain_shared.clone();
    no_grants.allow_grants = false;
    assert!(!can_dispatch_to_warm_zygote(&no_grants, false, &host_caps));

    let mut offline = plain_shared.clone();
    offline.web = false;
    assert!(!can_dispatch_to_warm_zygote(&offline, false, &host_caps));

    let mut needs_audio = plain_shared.clone();
    needs_audio.audio = true;
    assert!(!can_dispatch_to_warm_zygote(&needs_audio, false, &host_caps));

    let mut clip_auto = plain_shared.clone();
    clip_auto.clipboard_policy = ClipboardPolicy::Auto;
    assert!(!can_dispatch_to_warm_zygote(&clip_auto, false, &host_caps));

    let mut no_venus = plain_shared.clone();
    no_venus.render = None;
    assert!(!can_dispatch_to_warm_zygote(&no_venus, false, &host_caps));

    let mut vfs_ro = plain_shared.clone();
    vfs_ro.vfs_ro = true;
    assert!(!can_dispatch_to_warm_zygote(&vfs_ro, false, &host_caps));

    // The host of a saved entry takes an entry with the same home and the same mounts only.
    let mut saved = plain_shared.clone().with_home_dir(Some(String::from("/vol0/homes/a"))).unwrap();
    saved.mounts.push(ContainerMount {
        alias: String::from("docs"),
        host_path: String::from("/vol0/docs"),
        mode: MountMode::ReadOnly,
    });
    let host = saved.group_host().unwrap();
    assert_eq!((host.program(), host.label.as_str()), ("zygote", "Shared: desktop"));
    let host_caps = cranos_runtime::zygote::ZygoteHostCaps::from_entry(&host);
    assert!(can_dispatch_to_warm_zygote(&saved, false, &host_caps));
    assert!(!can_dispatch_to_warm_zygote(&plain_shared, false, &host_caps));
    let mut other_home = saved.clone();
    other_home.home_dir = Some(String::from("/vol0/homes/b"));
    assert!(!can_dispatch_to_warm_zygote(&other_home, false, &host_caps));
    let mut ports = saved.clone();
    ports.extra = cranos_runtime::guest_net::Ports::new(6000, 6010);
    assert!(!can_dispatch_to_warm_zygote(&ports, false, &host_caps));
    let mut writable = saved.clone();
    writable.mounts[0].mode = MountMode::ReadWrite;
    assert!(!can_dispatch_to_warm_zygote(&writable, false, &host_caps));
}

#[test]
fn windows_placement_never_reinterprets_a_host_install_as_a_guest_program() {
    let profiles = [make_profile("win", "win11.img", true, None, None)];
    let mut app = AppRecord {
        id: String::from("viewer"),
        label: String::from("Viewer"),
        source: AppSource::Windows,
        command: String::from("/ntfs2/Program Files/Viewer/Viewer.exe"),
        backend: AppBackend::Windows11Vm,
        container_target: ContainerTarget::AnyShared,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs2/Program Files/Viewer")),
    };
    for target in [
        ContainerTarget::AnyShared,
        ContainerTarget::Assigned(String::from("win")),
        ContainerTarget::Dedicated,
    ] {
        app.container_target = target;
        let error = resolve_windows_placement(&app, &profiles).unwrap_err();
        assert_eq!(error, "Use Linux + Wine for this host app.");
    }
    // An arbitrary catalog label must not push the recovery action out of the toast.
    app.label = "Viewer ".repeat(40);
    let warning = resolve_windows_placement(&app, &profiles).unwrap_err();
    assert_eq!(warning, "Use Linux + Wine for this host app.");
    app.backend = AppBackend::LinuxWine;
    let wine = resolve_wine_app_launch(&app).unwrap();
    assert_eq!(wine.mount.unwrap().host_path, "/ntfs2/Program Files/Viewer");
    assert_eq!(wine.spec.exe, "/host/winapp/Viewer.exe");
}

#[test]
fn windows_placement_preserves_guest_commands_for_shared_and_dedicated_apps() {
    let profiles = [make_profile("win", "win11.img", true, None, None)];
    let mut app = AppRecord {
        id: String::from("notepad"),
        label: String::from("Notepad"),
        source: AppSource::Windows,
        command: String::from("  notepad.exe  "),
        backend: AppBackend::Windows11Vm,
        container_target: ContainerTarget::Assigned(String::from("win")),
        steam_app_id: None,
        library_root: None,
    };
    let editor = resolve_windows_placement(&app, &profiles).unwrap();
    assert_eq!(editor.exe_path, "notepad.exe");
    app.id = String::from("charmap");
    app.label = String::from("Character Map");
    app.command = String::from("charmap.exe");
    app.container_target = ContainerTarget::AnyShared;
    let map = resolve_windows_placement(&app, &profiles).unwrap();
    assert_eq!(map.profile_id, editor.profile_id);
    assert_eq!(map.overlay_id, editor.overlay_id);
    assert_eq!(map.exe_path, "charmap.exe");

    app.container_target = ContainerTarget::Dedicated;
    for path in [
        r"C:\Program Files\Editor\編集.exe",
        r#""D:\Other Apps\Map.exe""#,
        "D:/Other Apps/Map.exe",
    ] {
        app.command = String::from(path);
        assert!(!app.uses_host_path(), "{path}");
        let dedicated = resolve_windows_placement(&app, &profiles).unwrap();
        assert!(!dedicated.shared);
        assert_ne!(dedicated.profile_id, map.profile_id);
        assert_eq!(dedicated.exe_path, path);
    }
    for (path, host) in [
        (" ", false),
        ("\"\"", false),
        ("vol0:/Apps/Map.exe", true),
        (" \"/ntfs0/Apps/Map.exe\" ", true),
    ] {
        app.command = String::from(path);
        assert_eq!(app.uses_host_path(), host, "{path}");
        assert!(
            resolve_windows_placement(&app, &profiles).is_err(),
            "{path}"
        );
    }
}

#[test]
fn saved_app_overrides_preserve_fresh_discovery_while_applying_valid_user_choices() {

    let mut discovered = vec![
        AppRecord {
            id: String::from("native_files"),
            label: String::from("Files"),
            source: AppSource::Native,
            command: String::from("files"),
            backend: AppBackend::Native,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: None,
            library_root: None,
        },
        AppRecord {
            id: String::from("win_app_mozilla_firefox"),
            label: String::from("Mozilla Firefox"),
            source: AppSource::Windows,
            command: String::from("/ntfs0/Program Files/Mozilla Firefox/firefox.exe"),
            backend: AppBackend::LinuxWine,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: Some(String::from("/ntfs0/Program Files/Mozilla Firefox")),
        },
        AppRecord {
            id: String::from("linux_pkg_firefox_firefox"),
            label: String::from("Firefox"),
            source: AppSource::Linux,
            command: String::from("firefox"),
            backend: AppBackend::LinuxContainer,
            container_target: ContainerTarget::Assigned(String::from("pkg_firefox_shared")),
            steam_app_id: None,
            library_root: None,
        },
    ];

    let saved = vec![
        // Corrupt native override must be ignored completely.
        AppRecord {
            id: String::from("native_files"),
            label: String::from("Hijacked"),
            source: AppSource::Native,
            command: String::from("rm"),
            backend: AppBackend::LinuxContainer,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: None,
        },
        // Stale Windows override with old helper exe must keep fresh firefox.exe while keeping Win11Vm + Dedicated.
        AppRecord {
            id: String::from("win_app_mozilla_firefox"),
            label: String::from("Old Firefox"),
            source: AppSource::Windows,
            command: String::from("/ntfs0/Program Files/Mozilla Firefox/default-browser-agent.exe"),
            backend: AppBackend::Windows11Vm,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: Some(String::from("999")),
            library_root: Some(String::from("/stale")),
        },
        // Linux override with invalid Windows11Vm backend keeps fresh backend + command but applies target.
        AppRecord {
            id: String::from("linux_pkg_firefox_firefox"),
            label: String::from("Stale Label"),
            source: AppSource::Linux,
            command: String::from("stale_cmd"),
            backend: AppBackend::Windows11Vm,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: None,
            library_root: None,
        },
        // Unmounted Windows app is preserved.
        AppRecord {
            id: String::from("win_steam_620980"),
            label: String::from("Beat Saber"),
            source: AppSource::Windows,
            command: String::from("/ntfs1/SteamLibrary/steamapps/common/Beat Saber/Beat Saber.exe"),
            backend: AppBackend::LinuxWine,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: Some(String::from("620980")),
            library_root: Some(String::from("/ntfs1/SteamLibrary")),
        },
        // Deleted native app record is dropped.
        AppRecord {
            id: String::from("native_removed_demo"),
            label: String::from("Removed"),
            source: AppSource::Native,
            command: String::from("removed"),
            backend: AppBackend::Native,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: None,
            library_root: None,
        },
    ];

    apply_saved_app_overrides(&mut discovered, saved);

    assert_eq!(discovered.len(), 4);

    let native = discovered.iter().find(|a| a.id == "native_files").unwrap();
    assert_eq!(native.label, "Files");
    assert_eq!(native.command, "files");
    assert_eq!(native.backend, AppBackend::Native);
    assert_eq!(native.container_target, ContainerTarget::Dedicated);

    let win_ff = discovered
        .iter()
        .find(|a| a.id == "win_app_mozilla_firefox")
        .unwrap();
    assert_eq!(win_ff.label, "Mozilla Firefox");
    assert_eq!(
        win_ff.command,
        "/ntfs0/Program Files/Mozilla Firefox/firefox.exe"
    );
    assert_eq!(win_ff.backend, AppBackend::Windows11Vm);
    assert_eq!(win_ff.container_target, ContainerTarget::Dedicated);
    assert!(resolve_windows_placement(win_ff, &[]).is_err());
    assert_eq!(win_ff.steam_app_id, None);
    assert_eq!(
        win_ff.library_root.as_deref(),
        Some("/ntfs0/Program Files/Mozilla Firefox")
    );

    let lin_ff = discovered
        .iter()
        .find(|a| a.id == "linux_pkg_firefox_firefox")
        .unwrap();
    assert_eq!(lin_ff.label, "Firefox");
    assert_eq!(lin_ff.command, "firefox");
    assert_eq!(lin_ff.backend, AppBackend::LinuxContainer);
    assert_eq!(lin_ff.container_target, ContainerTarget::Dedicated);

    assert!(discovered.iter().any(|a| a.id == "win_steam_620980"));
    assert!(!discovered.iter().any(|a| a.id == "native_removed_demo"));

    // Cross-source ID collision: a saved Linux record with the same ID as a discovered Windows
    // app must neither overwrite the discovered entry nor append a duplicate.
    let mut cross = vec![AppRecord {
        id: String::from("win_app_browser"),
        label: String::from("Browser"),
        source: AppSource::Windows,
        command: String::from("/ntfs0/Program Files/Browser/browser.exe"),
        backend: AppBackend::Windows11Vm,
        container_target: ContainerTarget::Dedicated,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs0/Program Files/Browser")),
    }];
    let conflicting_saved = vec![AppRecord {
        id: String::from("win_app_browser"),
        label: String::from("Linux Browser"),
        source: AppSource::Linux,
        command: String::from("browser"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::Assigned(String::from("games")),
        steam_app_id: None,
        library_root: None,
    }];
    apply_saved_app_overrides(&mut cross, conflicting_saved);
    assert_eq!(cross.len(), 1);
    assert_eq!(cross[0].source, AppSource::Windows);
    assert_eq!(cross[0].backend, AppBackend::Windows11Vm);
    assert_eq!(cross[0].container_target, ContainerTarget::Dedicated);
}

#[test]
fn long_linux_names_keep_their_own_launcher_and_home() {
    let image = format!("pkg_{}", "w".repeat(44));
    let rows = format!(
        "{image} calculator_scientific+home=dir:/vol0/homes/first First\n\
         {image} calculator_scientist+home=dir:/vol0/homes/second Second\n"
    );
    let mut entries = cranos_runtime::linux_app::parse(rows.as_bytes()).unwrap();
    let (profiles, apps) = synthesize_from_linux_entries(&entries);
    assert_eq!((apps.len(), profiles.len()), (2, 2));
    assert_ne!(apps[0].id, apps[1].id);
    assert_ne!(apps[0].container_target, apps[1].container_target);
    for (index, app) in apps.iter().enumerate() {
        assert!(valid_id(&app.id));
        assert!(valid_id(&profiles[index].id));
        let placement = resolve_linux_placement(app, &profiles, &entries, &[]).unwrap();
        assert!(matches!(placement, ResolvedLinuxPlacement::CatalogEntry {
            catalog_index, ..
        } if catalog_index == index));
    }
    entries.reverse();
    let (reordered, reversed) = synthesize_from_linux_entries(&entries);
    assert_eq!(reversed[0], apps[1]);
    assert_eq!(reordered[0], profiles[1]);
    entries.pop();
    let (remaining, only) = synthesize_from_linux_entries(&entries);
    assert_eq!(only, apps[1..]);
    assert_eq!(remaining, profiles[1..]);
}

#[test]
fn long_linux_names_keep_a_shared_group_and_distinct_shortcuts() {
    let image = format!("pkg_{}", "w".repeat(44));
    let rows = format!(
        "{image} calculator1+share=long_group_for_work First\n\
         {image} calculator2+share=long_group_for_work Second\n"
    );
    let entries = cranos_runtime::linux_app::parse(rows.as_bytes()).unwrap();
    let (profiles, apps) = synthesize_from_linux_entries(&entries);
    assert_eq!((apps.len(), profiles.len()), (2, 1));
    assert_eq!(apps[0].container_target, apps[1].container_target);
    let shortcut = |app: &AppRecord| sanitize_id(&format!("hk_{}", app.id));
    assert_ne!(shortcut(&apps[0]), shortcut(&apps[1]));
    assert_eq!(apps[1].command, "calculator2");
}

#[test]
fn saved_linux_ids_follow_the_original_program_on_upgrade() {
    use cranos_runtime::system_config::SystemConfig;

    let image = format!("pkg_{}", "w".repeat(44));
    let rows = format!(
        "{image} calculator_scientist+home=dir:/vol0/homes/new New\n\
         {image} calculator_scientific+home=dir:/vol0/homes/old Old\n"
    );
    let entries = cranos_runtime::linux_app::parse(rows.as_bytes()).unwrap();
    let (profiles, apps) = synthesize_from_linux_entries(&entries[1..]);
    let mut old = apps[0].clone();
    let mut profile = profiles[0].clone();
    old.id = sanitize_id(&format!("linux_{image}_{}", old.command));
    profile.id = sanitize_id(&format!("{image}_{}", old.command));
    old.container_target = ContainerTarget::Assigned(profile.id.clone());
    let mut saved = SystemConfig::default();
    saved.upsert_app(old.clone()).unwrap();
    saved.upsert_profile(profile.clone()).unwrap();
    let saved = SystemConfig::decode(&saved.encode().unwrap()).unwrap();

    let (profiles, mut apps) = synthesize_linux_catalog(&entries, &mut LinuxIds::new(&saved));
    apply_saved_app_overrides(&mut apps, saved.apps);
    assert_eq!(apps.len(), 2);
    assert_eq!(apps[1], old);
    assert_eq!(profiles[1], profile);
    assert_ne!(apps[0].container_target, apps[1].container_target);
    assert!(matches_linux_install(&apps[0], &image, entries[0].program()));
    assert!(matches_linux_install(&apps[1], &image, entries[1].program()));
    assert!(!matches_linux_install(&apps[1], &image, entries[0].program()));
    assert!(!matches_linux_install(&apps[0], "pkg_other", entries[0].program()));
}

#[test]
fn saved_shortcuts_and_boot_apps_keep_their_old_linux_target() {
    use cranos_runtime::hotkeys::{HotkeyAction, HotkeyBinding};
    use cranos_runtime::system_config::{BootApp, SystemConfig};

    let image = format!("pkg_{}", "w".repeat(44));
    let old = sanitize_id(&format!("linux_{image}_calculator1"));
    for boot in [true, false] {
        let mut saved = SystemConfig::default();
        if boot {
            saved.set_boot_on_start(BootApp::App(old.clone()), true).unwrap();
        } else {
            let mut binding = HotkeyBinding::decode_entry("hk_old", "ctrl+f12|system:launcher|on").unwrap();
            binding.action = HotkeyAction::LaunchApp(old.clone());
            saved.set_hotkey(binding).unwrap();
        }
        let mut ids = LinuxIds::new(&saved);
        assert_eq!(ids.app_id(&image, "calculator1"), old);
        let second = ids.app_id(&image, "calculator2");
        assert_ne!(second, old);
        assert_eq!(ids.app_id(&image, "calculator2"), second);
        assert_eq!(ids.app_id(&image, "calculator1"), old);
        saved.set_boot_on_start(BootApp::App(second.clone()), true).unwrap();
        let restored = SystemConfig::decode(&saved.encode().unwrap()).unwrap();
        assert!(restored.boot_on_start(&BootApp::App(second)));
    }
}

#[test]
fn linux_ids_keep_short_names_and_distinguish_long_image_boundaries() {
    let saved = cranos_runtime::system_config::SystemConfig::default();
    let mut ids = LinuxIds::new(&saved);
    assert_eq!(ids.app_id("pkg_Word", "Writer"), "linux_pkg_word_writer");
    let image = format!("pkg_{}", "w".repeat(40));
    let program = "calculator_scientific";
    let first = ids.app_id(&image, &format!("x_{program}"));
    let second = ids.app_id(&format!("{image}_x"), program);
    assert_ne!(first, second);
}

#[test]
fn adding_keepassxc_to_unshared_firefox_container_promotes_shared_home_and_reinstall_is_noop() {
    use cranos_runtime::linux_app::{InstalledEntry, format_catalog, parse};
    use cranos_runtime::system_config::SystemConfig;

    let mut entries = parse(
        b"pkg_firefox firefox+web+audio+render=venus+home=dir:/vol0/cranos/homes/pkg_firefox Firefox\n",
    )
    .unwrap();
    let saved = SystemConfig::default();
    let (profiles, _) = synthesize_from_linux_entries(&entries);
    assert_eq!(profiles.len(), 1);
    assert!(!profiles[0].shared);
    assert_eq!(profiles[0].id, "pkg_firefox_firefox");

    // Reinstalling Firefox into its own unshared container must not promote it.
    let kept = add_app_to_container(&mut entries, &saved, &profiles[0], "firefox", "Firefox").unwrap();
    assert_eq!(kept.installed, InstalledEntry::Kept(String::from("Firefox")));
    assert!(!kept.catalog_changed && !kept.promoted);
    assert_eq!(entries[0].share_group, None);

    // Installing KeePassXC into Firefox Container promotes both into one shared home.
    let added =
        add_app_to_container(&mut entries, &saved, &profiles[0], "keepassxc", "KeePassXC").unwrap();
    assert_eq!(added.installed, InstalledEntry::Added(String::from("KeePassXC")));
    assert!(added.catalog_changed && added.promoted);
    assert_eq!(added.share_group.as_deref(), Some("firefox"));
    assert_eq!(added.profile_id, "pkg_firefox_firefox");

    let catalog_text = format_catalog(&entries).unwrap();
    assert!(catalog_text.contains("#group-home\n"), "{catalog_text}");
    let reparsed = parse(catalog_text.as_bytes()).unwrap();
    assert_eq!(reparsed, entries);
    assert_eq!(reparsed[0].home_dir.as_deref(), Some("/vol0/cranos/homes/pkg_firefox"));
    assert_eq!(reparsed[1].home_dir.as_deref(), Some("/vol0/cranos/homes/pkg_firefox"));
    assert_eq!(reparsed[0].share_group.as_deref(), Some("firefox"));
    assert_eq!(reparsed[1].share_group.as_deref(), Some("firefox"));

    let (after_profiles, after_apps) = synthesize_from_linux_entries(&reparsed);
    assert_eq!(after_profiles.len(), 1);
    assert_eq!(after_profiles[0].id, "pkg_firefox_firefox");
    assert!(after_profiles[0].shared);
    assert_eq!(after_apps.len(), 2);
    assert_eq!(after_apps[0].container_target, after_apps[1].container_target);
    assert!(shares_home(&reparsed[0], &after_profiles, &after_apps));
    assert!(shares_home(&reparsed[1], &after_profiles, &after_apps));

    // A third application joins the already-shared container and keeps the exact same home.
    let third = add_app_to_container(
        &mut entries,
        &saved,
        &after_profiles[0],
        "thunderbird",
        "Thunderbird",
    )
    .unwrap();
    assert_eq!(third.installed, InstalledEntry::Added(String::from("Thunderbird")));
    assert!(!third.promoted);
    assert_eq!(third.share_group.as_deref(), Some("firefox"));
    let (p3, a3) = synthesize_from_linux_entries(&entries);
    assert_eq!(p3.len(), 1);
    assert_eq!(a3.len(), 3);
    for entry in &entries {
        assert_eq!(entry.home_dir.as_deref(), Some("/vol0/cranos/homes/pkg_firefox"));
        assert!(shares_home(entry, &p3, &a3));
    }
}

#[test]
fn promotion_avoids_share_group_collisions_and_migrates_saved_config() {
    use cranos_runtime::linux_app::{format_catalog, parse};
    use cranos_runtime::system_config::SystemConfig;

    // 1. Existing share group "desktop" and an unrelated container on the same image stay isolated;
    //    an uppercase/long program name falls back to a free group and migrates saved CRANCFG.DAT apps.
    let mut entries = parse(
        b"pkg_suite existing+share=desktop+home=dir:/vol0/homes/existing Existing\n\
          pkg_suite MyVeryLongUpperCaseProgramName+home=dir:/vol0/homes/custom Custom\n",
    )
    .unwrap();
    let mut saved = SystemConfig::default();
    let (profiles, apps) = synthesize_linux_catalog(&entries, &mut LinuxIds::new(&saved));
    assert_eq!(profiles.len(), 2);
    let old_profile_id = profiles[1].id.clone();
    saved.upsert_app(apps[1].clone()).unwrap();

    let added =
        add_app_to_container(&mut entries, &saved, &profiles[1], "helper", "Helper").unwrap();
    assert!(added.promoted);
    // "desktop" is already taken on pkg_suite, and the program name is not a valid share group.
    assert_eq!(added.share_group.as_deref(), Some("group2"));
    assert_ne!(added.profile_id, old_profile_id);
    assert_eq!(entries[0].share_group.as_deref(), Some("desktop"));
    assert_eq!(entries[0].home_dir.as_deref(), Some("/vol0/homes/existing"));
    assert_eq!(entries[1].share_group.as_deref(), Some("group2"));
    assert_eq!(entries[2].share_group.as_deref(), Some("group2"));
    assert_eq!(entries[2].home_dir.as_deref(), Some("/vol0/homes/custom"));
    assert!(format_catalog(&entries).is_ok());

    assert!(reconcile_promoted_container_config(&mut saved, &old_profile_id, &added));
    assert!(!reconcile_promoted_container_config(&mut saved, &old_profile_id, &added));
    let (after_profiles, mut after_apps) =
        synthesize_linux_catalog(&entries, &mut LinuxIds::new(&saved));
    apply_saved_app_overrides(&mut after_apps, saved.apps.clone());
    // Saved override followed the new profile ID so placement resolves cleanly and both share home.
    assert!(resolve_linux_placement(&after_apps[1], &after_profiles, &entries, &[]).is_ok());
    assert!(resolve_linux_placement(&after_apps[2], &after_profiles, &entries, &[]).is_ok());
    assert!(!shares_home(&entries[0], &after_profiles, &after_apps));
    assert!(shares_home(&entries[1], &after_profiles, &after_apps));
    assert!(shares_home(&entries[2], &after_profiles, &after_apps));

    // 2. A custom saved unshared CRANCFG.DAT profile is also promoted in-place.
    let mut custom_entries =
        parse(b"pkg_box browser+home=dir:/vol0/homes/mybox Browser\n").unwrap();
    let mut custom_profile = make_profile(
        "my_custom_box",
        "pkg_box",
        false,
        None,
        Some("/vol0/homes/mybox"),
    );
    custom_profile.persistence = LaunchPersistence::Saved;
    let mut custom_cfg = SystemConfig::default();
    custom_cfg.upsert_profile(custom_profile.clone()).unwrap();
    let custom_added = add_app_to_container(
        &mut custom_entries,
        &custom_cfg,
        &custom_profile,
        "vault",
        "Vault",
    )
    .unwrap();
    assert_eq!(custom_added.profile_id, "my_custom_box");
    assert_eq!(custom_added.share_group.as_deref(), Some("browser"));
    assert!(format_catalog(&custom_entries).is_ok());
    assert!(reconcile_promoted_container_config(
        &mut custom_cfg,
        "my_custom_box",
        &custom_added
    ));
    assert!(custom_cfg.profiles[0].shared);
    assert_eq!(custom_cfg.profiles[0].share_group.as_deref(), Some("browser"));
}
