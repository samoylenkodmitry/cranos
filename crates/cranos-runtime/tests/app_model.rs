use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, ResolvedLinuxPlacement,
    resolve_linux_placement, resolve_wine_placement,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::LaunchPersistence;
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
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
    let catalog = Vec::new();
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
        resolve_wine_placement(&editor_app, &profiles, &catalog, &discovered).unwrap()
    else {
        panic!("expected synthesized Wine entry for Editor");
    };
    let ResolvedLinuxPlacement::Synthesized { entry: vw_entry, .. } =
        resolve_wine_placement(&viewer_app, &profiles, &catalog, &discovered).unwrap()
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
    assert!(resolve_wine_placement(&editor_app, &[], &catalog, &discovered).is_err());

    // An executable outside `library_root` fails closed.
    let escape_app = AppRecord {
        command: String::from("/ntfs2/Windows/System32/cmd.exe"),
        ..editor_app
    };
    assert!(resolve_wine_placement(&escape_app, &profiles, &catalog, &discovered).is_err());
}
