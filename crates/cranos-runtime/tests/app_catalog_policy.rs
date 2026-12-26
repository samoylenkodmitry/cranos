use cranos_runtime::app_catalog_policy::{
    AppCatalog, AppDescriptorInput, AppOrigin, CanonicalAppId, CatalogPolicyError,
    CatalogRecoveryOutcome, ContainerGroup, ContainerGroupId, ContainerPlacement, LaunchPlan,
    MAX_BOOT_AUTOSTART_APPS, PrewarmSnapshotKind, RuntimeKind, WindowCloseOutcome,
    decode_or_default, decode_policy_snapshot, run_selftest,
};

fn id(raw: &str) -> CanonicalAppId {
    CanonicalAppId::new(raw).expect("valid app id")
}

fn gid(raw: &str) -> ContainerGroupId {
    ContainerGroupId::new(raw).expect("valid group id")
}

fn entry(
    app_id: &str,
    origin: AppOrigin,
    title: &str,
    version: Option<&str>,
    exec_spec: &str,
    visible: bool,
) -> AppDescriptorInput {
    AppDescriptorInput {
        app_id: String::from(app_id),
        origin,
        title: String::from(title),
        version: version.map(String::from),
        exec_spec: String::from(exec_spec),
        args: Vec::new(),
        workdir: None,
        icon_path: None,
        default_show_in_launcher: visible,
    }
}

#[test]
fn cross_source_auto_discovery_and_over_100_malformed_entries_rejected() {
    let mut catalog = AppCatalog::new();

    let mut batch = vec![
        entry(
            "native:sys-clock",
            AppOrigin::BareMetalNative,
            "System Clock",
            Some("1.0.0"),
            "builtin:clock",
            true,
        ),
        entry(
            "cranpose:note-board",
            AppOrigin::CranposeApp,
            "Note Board",
            Some("0.9.1"),
            "cranpose:note-board",
            true,
        ),
        entry(
            "aur:vector-draw",
            AppOrigin::LinuxAurPackage,
            "Vector Draw",
            Some("2.3.4"),
            "/bin/vector-draw",
            true,
        ),
        entry(
            "desktop:pkg-helper",
            AppOrigin::LinuxDesktopEntry,
            "Package Helper",
            None,
            "/bin/pkg-helper",
            false,
        ),
        entry(
            "pe:mesh-studio",
            AppOrigin::WindowsPeBinary,
            "Mesh Studio",
            Some("4.2"),
            "C:/Tools/MeshStudio/mesh.exe",
            true,
        ),
        entry(
            "steam:730011",
            AppOrigin::WindowsSteamApp { app_id: 730011 },
            "Voxel Quest",
            Some("1.18"),
            "C:/Games/VoxelQuest/voxel.exe",
            true,
        ),
        entry(
            "llm:budget-chart",
            AppOrigin::GeneratedLlmApp,
            "Budget Chart",
            Some("3"),
            "cranscript:budget-chart",
            true,
        ),
    ];

    // Generate > 100 malformed, bidi-spoofed, control-char, shell-injected, and traversal entries.
    let bidis = [
        "\u{202E}", "\u{202D}", "\u{202A}", "\u{2066}", "\u{2069}", "\u{200F}", "\u{061C}",
        "\u{FEFF}",
    ];
    for (idx, bidi) in bidis.iter().enumerate() {
        batch.push(entry(
            &format!("bad:bidi-title-{idx}"),
            AppOrigin::LinuxDesktopEntry,
            &format!("Spoof{bidi}exe"),
            Some("1.0"),
            "/bin/app",
            true,
        ));
        batch.push(entry(
            &format!("bad:bidi-exec-{idx}"),
            AppOrigin::LinuxDesktopEntry,
            "Normal Title",
            Some("1.0"),
            &format!("/bin/app{bidi}"),
            true,
        ));
    }

    for i in 0..30 {
        batch.push(entry(
            &format!("bad:dotdot-{i}"),
            AppOrigin::LinuxAurPackage,
            "Traversal App",
            None,
            &format!("/apps/{}secret/bin", "../".repeat((i % 5) + 1)),
            true,
        ));
        batch.push(entry(
            &format!("bad:win-dotdot-{i}"),
            AppOrigin::WindowsPeBinary,
            "Win Traversal",
            None,
            &format!("C:\\Apps\\{}evil.exe", "..\\".repeat((i % 4) + 1)),
            true,
        ));
        batch.push(entry(
            &format!("bad:shell-{i}"),
            AppOrigin::LinuxDesktopEntry,
            "Injected App",
            None,
            match i % 4 {
                0 => "/bin/app; id",
                1 => "/bin/app | sh",
                2 => "/bin/app && evil",
                _ => "/bin/$(whoami)",
            },
            true,
        ));
        batch.push(entry(
            &format!("bad:ctrl-{i}"),
            AppOrigin::CranposeApp,
            &format!("Ctrl\x07Title{i}"),
            None,
            "/bin/app",
            true,
        ));
    }

    // Invalid IDs, empty title, Steam app_id=0, NUL in icon/workdir, > 16 args.
    batch.push(entry(
        "",
        AppOrigin::BareMetalNative,
        "Empty Id",
        None,
        "x",
        true,
    ));
    batch.push(entry(
        "bad/../id",
        AppOrigin::BareMetalNative,
        "Slash Id",
        None,
        "x",
        true,
    ));
    batch.push(entry(
        "bad:empty-title",
        AppOrigin::BareMetalNative,
        "   ",
        None,
        "x",
        true,
    ));
    batch.push(entry(
        "bad:steam-zero",
        AppOrigin::WindowsSteamApp { app_id: 0 },
        "Steam Zero",
        None,
        "C:/game.exe",
        true,
    ));
    let mut bad_icon = entry(
        "bad:icon-trav",
        AppOrigin::LinuxDesktopEntry,
        "Icon Trav",
        None,
        "/bin/ok",
        true,
    );
    bad_icon.icon_path = Some(String::from("../../etc/shadow"));
    batch.push(bad_icon);

    let mut bad_args = entry(
        "bad:too-many-args",
        AppOrigin::LinuxDesktopEntry,
        "Many Args",
        None,
        "/bin/ok",
        true,
    );
    bad_args.args = (0..18).map(|i| format!("--flag-{i}")).collect();
    batch.push(bad_args);

    assert!(batch.len() > 130);
    let report = catalog.ingest_discovered_apps(batch);
    assert_eq!(report.accepted, 7);
    assert!(report.rejected.len() > 125);

    // Launcher visibility hides helper marked default_show_in_launcher=false.
    let visible_ids: Vec<String> = catalog
        .launcher_visible_apps()
        .into_iter()
        .map(|e| String::from(e.descriptor.app_id.as_str()))
        .collect();
    assert_eq!(visible_ids.len(), 6);
    assert!(!visible_ids.iter().any(|x| x == "desktop:pkg-helper"));

    // Hidden system helper can still be launched natively/directly or overridden to visible.
    catalog
        .set_launcher_visibility(&id("desktop:pkg-helper"), Some(true))
        .unwrap();
    assert_eq!(catalog.launcher_visible_apps().len(), 7);
}

#[test]
fn runtime_switching_and_incompatible_origin_or_group_rejection() {
    let mut catalog = AppCatalog::new();
    catalog.ingest_discovered_apps(vec![
        entry(
            "aur:sheet-app",
            AppOrigin::LinuxAurPackage,
            "Sheet App",
            Some("1.0"),
            "/bin/sheet",
            true,
        ),
        entry(
            "pe:cad-view",
            AppOrigin::WindowsPeBinary,
            "CAD View",
            Some("2.0"),
            "C:/CAD/cad.exe",
            true,
        ),
        entry(
            "steam:550100",
            AppOrigin::WindowsSteamApp { app_id: 550100 },
            "Rally Track",
            Some("3.1"),
            "C:/Steam/rally.exe",
            true,
        ),
        entry(
            "llm:timer-card",
            AppOrigin::GeneratedLlmApp,
            "Timer Card",
            Some("1"),
            "cranscript:timer-card",
            true,
        ),
    ]);

    // Linux AUR cannot bind to Windows11Container or LinuxWineContainer or NativeHost.
    for bad_rt in [
        RuntimeKind::Windows11Container,
        RuntimeKind::LinuxWineContainer,
        RuntimeKind::NativeHost,
    ] {
        assert!(matches!(
            catalog.set_app_runtime(&id("aur:sheet-app"), bad_rt),
            Err(CatalogPolicyError::IncompatibleOriginRuntime { .. })
        ));
    }

    // Native/LLM apps cannot bind to containers or container placements.
    assert!(matches!(
        catalog.set_app_runtime(&id("llm:timer-card"), RuntimeKind::LinuxContainer),
        Err(CatalogPolicyError::IncompatibleOriginRuntime { .. })
    ));
    assert_eq!(
        catalog.set_app_placement(
            &id("llm:timer-card"),
            ContainerPlacement::AnyRunningCompatible
        ),
        Err(CatalogPolicyError::NativeRuntimePlacementRejected)
    );

    // Windows PE & Steam default to Windows11Container and switch freely to LinuxWineContainer and back.
    assert_eq!(
        catalog.get(&id("pe:cad-view")).unwrap().effective_runtime(),
        RuntimeKind::Windows11Container
    );
    catalog
        .set_app_runtime(&id("pe:cad-view"), RuntimeKind::LinuxWineContainer)
        .unwrap();
    assert_eq!(
        catalog.plan_launch(&id("pe:cad-view"), false).unwrap(),
        LaunchPlan::SpawnContainerAndApp {
            app_id: id("pe:cad-view"),
            runtime: RuntimeKind::LinuxWineContainer,
            prewarm: PrewarmSnapshotKind::LinuxPrewarmed,
            placement: ContainerPlacement::DedicatedIsolated,
            exclusive: true,
            teardown:
                cranos_runtime::app_catalog_policy::ContainerTeardownPolicy::QuiesceToSnapshot,
        }
    );
    catalog
        .set_app_runtime(&id("steam:550100"), RuntimeKind::LinuxWineContainer)
        .unwrap();
    catalog
        .set_app_runtime(&id("steam:550100"), RuntimeKind::Windows11Container)
        .unwrap();
    assert_eq!(
        catalog
            .get(&id("steam:550100"))
            .unwrap()
            .effective_runtime(),
        RuntimeKind::Windows11Container
    );

    // Named groups reject NativeHost and reject mixing Linux and Win11 apps in the same group.
    assert_eq!(
        ContainerGroup::new(gid("Invalid"), RuntimeKind::NativeHost, true, 4),
        Err(CatalogPolicyError::InvalidGroupRuntime)
    );
    catalog
        .upsert_group(
            ContainerGroup::new(gid("Gaming"), RuntimeKind::Windows11Container, true, 4).unwrap(),
        )
        .unwrap();
    catalog
        .set_app_placement(
            &id("steam:550100"),
            ContainerPlacement::NamedGroup(gid("Gaming")),
        )
        .unwrap();

    // Linux app cannot enter Windows11Container group "Gaming".
    assert_eq!(
        catalog.set_app_placement(
            &id("aur:sheet-app"),
            ContainerPlacement::NamedGroup(gid("Gaming")),
        ),
        Err(CatalogPolicyError::GroupRuntimeMismatch {
            app_runtime: RuntimeKind::LinuxContainer,
            group_runtime: RuntimeKind::Windows11Container,
        })
    );

    // Cannot switch a grouped app to a mismatched runtime without leaving the group.
    assert_eq!(
        catalog.set_app_runtime(&id("steam:550100"), RuntimeKind::LinuxWineContainer),
        Err(CatalogPolicyError::GroupRuntimeMismatch {
            app_runtime: RuntimeKind::LinuxWineContainer,
            group_runtime: RuntimeKind::Windows11Container,
        })
    );
}

#[test]
fn multi_window_shared_container_and_placement_strategies() {
    let mut catalog = AppCatalog::new();
    catalog.ingest_discovered_apps(vec![
        entry(
            "aur:notes-a",
            AppOrigin::LinuxAurPackage,
            "Notes A",
            Some("1.0"),
            "/bin/notes-a",
            true,
        ),
        entry(
            "desktop:graph-b",
            AppOrigin::LinuxDesktopEntry,
            "Graph B",
            Some("1.0"),
            "/bin/graph-b",
            true,
        ),
        entry(
            "desktop:isolated-c",
            AppOrigin::LinuxDesktopEntry,
            "Isolated C",
            Some("1.0"),
            "/bin/isolated-c",
            true,
        ),
        entry(
            "desktop:any-d",
            AppOrigin::LinuxDesktopEntry,
            "Any D",
            Some("1.0"),
            "/bin/any-d",
            true,
        ),
        entry(
            "desktop:scratch-e",
            AppOrigin::LinuxDesktopEntry,
            "Scratch E",
            Some("1.0"),
            "/bin/scratch-e",
            true,
        ),
        entry(
            "desktop:extra-f",
            AppOrigin::LinuxDesktopEntry,
            "Extra F",
            Some("1.0"),
            "/bin/extra-f",
            true,
        ),
    ]);

    catalog
        .upsert_group(
            ContainerGroup::new(gid("Personal"), RuntimeKind::LinuxContainer, true, 2).unwrap(),
        )
        .unwrap();
    catalog
        .set_app_placement(
            &id("aur:notes-a"),
            ContainerPlacement::NamedGroup(gid("Personal")),
        )
        .unwrap();
    catalog
        .set_app_placement(
            &id("desktop:graph-b"),
            ContainerPlacement::NamedGroup(gid("Personal")),
        )
        .unwrap();
    catalog
        .set_app_placement(
            &id("desktop:any-d"),
            ContainerPlacement::AnyRunningCompatible,
        )
        .unwrap();
    catalog
        .set_app_placement(
            &id("desktop:scratch-e"),
            ContainerPlacement::EphemeralDisposable,
        )
        .unwrap();
    catalog
        .set_app_placement(
            &id("desktop:extra-f"),
            ContainerPlacement::NamedGroup(gid("Personal")),
        )
        .unwrap();

    // Launch app A -> spawns shared Personal container + window 1.
    let exec_a = catalog.execute_launch(&id("aur:notes-a"), false).unwrap();
    let shared_cid = exec_a.container_id.expect("container id");
    assert!(matches!(
        exec_a.plan,
        LaunchPlan::SpawnContainerAndApp {
            prewarm: PrewarmSnapshotKind::LinuxPrewarmed,
            exclusive: false,
            ..
        }
    ));

    // Launch app B in same Personal group -> attaches independent window 2 inside shared_cid!
    let exec_b = catalog
        .execute_launch(&id("desktop:graph-b"), false)
        .unwrap();
    assert_eq!(exec_b.container_id, Some(shared_cid));
    assert_ne!(exec_b.window_id, exec_a.window_id);
    assert!(matches!(
        exec_b.plan,
        LaunchPlan::AttachWindowToRunningContainer {
            container_id,
            group_id: Some(_),
            ..
        } if container_id == shared_cid
    ));
    assert_eq!(
        catalog.running_container(shared_cid).unwrap().windows,
        vec![exec_a.window_id, exec_b.window_id]
    );

    // Focusing an existing running app returns ReuseFocusedWindow and switches focus flag.
    let refocus_a = catalog.execute_launch(&id("aur:notes-a"), true).unwrap();
    assert_eq!(refocus_a.window_id, exec_a.window_id);
    assert!(matches!(
        refocus_a.plan,
        LaunchPlan::ReuseFocusedWindow { .. }
    ));
    assert!(catalog.running_window(exec_a.window_id).unwrap().focused);
    assert!(!catalog.running_window(exec_b.window_id).unwrap().focused);

    // DedicatedIsolated ignores existing shared containers and starts its own exclusive container.
    let exec_iso = catalog
        .execute_launch(&id("desktop:isolated-c"), false)
        .unwrap();
    assert_ne!(exec_iso.container_id, Some(shared_cid));
    assert!(
        catalog
            .running_container(exec_iso.container_id.unwrap())
            .unwrap()
            .exclusive
    );

    // EphemeralDisposable spawns clean exclusive container and discards on window close.
    let exec_eph = catalog
        .execute_launch(&id("desktop:scratch-e"), false)
        .unwrap();
    assert_ne!(exec_eph.container_id, Some(shared_cid));
    assert_eq!(
        catalog.close_window(exec_eph.window_id).unwrap(),
        WindowCloseOutcome::ContainerDiscarded {
            container_id: exec_eph.container_id.unwrap(),
        }
    );

    // Group limit is enforced (Personal has max_concurrent_apps=2, currently holding A & B).
    let exec_f_err = catalog.execute_launch(&id("desktop:extra-f"), false);
    assert_eq!(
        exec_f_err,
        Err(CatalogPolicyError::GroupWindowLimitReached {
            group_id: gid("Personal"),
            limit: 2,
        })
    );

    // Closing window A keeps Personal container alive for sibling window B!
    assert_eq!(
        catalog.close_window(exec_a.window_id).unwrap(),
        WindowCloseOutcome::ContainerStillActive {
            container_id: shared_cid,
            remaining_windows: 1,
        }
    );
    assert!(catalog.running_window(exec_b.window_id).is_some());

    // AnyRunningCompatible attaches onto Personal container once capacity opens up!
    let exec_d = catalog.execute_launch(&id("desktop:any-d"), false).unwrap();
    assert_eq!(exec_d.container_id, Some(shared_cid));

    // Close B then D -> closing final window marks persistent Personal container for quiesce.
    assert_eq!(
        catalog.close_window(exec_b.window_id).unwrap(),
        WindowCloseOutcome::ContainerStillActive {
            container_id: shared_cid,
            remaining_windows: 1,
        }
    );
    assert_eq!(
        catalog.close_window(exec_d.window_id).unwrap(),
        WindowCloseOutcome::ContainerEligibleForQuiesce {
            container_id: shared_cid,
        }
    );
    assert!(catalog.running_container(shared_cid).is_none());
}

#[test]
fn rediscovery_preserves_overrides_autostart_bounds_and_crncat01_recovery() {
    let mut catalog = AppCatalog::new();
    let batch: Vec<AppDescriptorInput> = (0..18)
        .map(|i| {
            entry(
                &format!("pe:tool-{i:02}"),
                AppOrigin::WindowsPeBinary,
                &format!("Tool {i}"),
                Some("1.0"),
                &format!("C:/Tools/tool_{i}.exe"),
                true,
            )
        })
        .collect();
    catalog.ingest_discovered_apps(batch);

    catalog
        .upsert_group(
            ContainerGroup::new(gid("Work"), RuntimeKind::LinuxWineContainer, true, 8).unwrap(),
        )
        .unwrap();

    // Configure runtime override, group placement, dock pin, and boot_autostart on 16 apps.
    let app0 = id("pe:tool-00");
    catalog
        .set_app_runtime(&app0, RuntimeKind::LinuxWineContainer)
        .unwrap();
    catalog
        .set_app_placement(&app0, ContainerPlacement::NamedGroup(gid("Work")))
        .unwrap();
    catalog.set_dock_pin(&app0, true).unwrap();

    for i in 0..MAX_BOOT_AUTOSTART_APPS {
        catalog
            .set_boot_autostart(&id(&format!("pe:tool-{i:02}")), true)
            .unwrap();
    }
    assert_eq!(
        catalog.set_boot_autostart(&id("pe:tool-16"), true),
        Err(CatalogPolicyError::TooManyBootAutostartApps)
    );
    assert_eq!(
        catalog.boot_autostart_queue().len(),
        MAX_BOOT_AUTOSTART_APPS
    );

    // Re-discover pe:tool-00 with updated title, version, and binary path; user overrides MUST survive.
    catalog
        .upsert_discovered(entry(
            "pe:tool-00",
            AppOrigin::WindowsPeBinary,
            "Tool Zero Pro",
            Some("2.5.1"),
            "C:/Tools/tool_0_v2.exe",
            true,
        ))
        .unwrap();
    let updated = catalog.get(&app0).unwrap();
    assert_eq!(updated.descriptor.title, "Tool Zero Pro");
    assert_eq!(updated.descriptor.version.as_deref(), Some("2.5.1"));
    assert_eq!(updated.effective_runtime(), RuntimeKind::LinuxWineContainer);
    assert_eq!(
        updated.policy.placement,
        ContainerPlacement::NamedGroup(gid("Work"))
    );
    assert!(updated.policy.boot_autostart);
    assert!(updated.policy.pinned_to_dock);

    // Persist and restore CRNCAT01 cleanly.
    let encoded = catalog.encode_policy();
    assert!(encoded.starts_with("CRNCAT01\ncrc32="));
    let snapshot = decode_policy_snapshot(&encoded).unwrap();
    assert_eq!(snapshot.groups.len(), 1);
    assert_eq!(snapshot.overrides.len(), MAX_BOOT_AUTOSTART_APPS);

    let mut fresh = AppCatalog::new();
    fresh.ingest_discovered_apps(vec![entry(
        "pe:tool-00",
        AppOrigin::WindowsPeBinary,
        "Tool Zero Pro",
        Some("2.5.1"),
        "C:/Tools/tool_0_v2.exe",
        true,
    )]);
    assert_eq!(
        decode_or_default(&mut fresh, &encoded),
        CatalogRecoveryOutcome::Recovered
    );
    let restored0 = fresh.get(&app0).unwrap();
    assert_eq!(
        restored0.effective_runtime(),
        RuntimeKind::LinuxWineContainer
    );
    assert_eq!(
        restored0.policy.placement,
        ContainerPlacement::NamedGroup(gid("Work"))
    );
    assert!(restored0.policy.pinned_to_dock);
    assert!(restored0.policy.boot_autostart);

    // Corrupting CRC, magic, or truncated CRNCAT01 falls back cleanly without breaking default state.
    let mut tampered = encoded.clone();
    tampered.push_str("GROUP Rogue linux_container 1 4\n");
    assert!(matches!(
        decode_policy_snapshot(&tampered),
        Err(CatalogPolicyError::CorruptLedger("CRC32 checksum mismatch"))
    ));
    let mut clean_target = AppCatalog::new();
    assert!(matches!(
        decode_or_default(&mut clean_target, &tampered),
        CatalogRecoveryOutcome::ResetToDefault { .. }
    ));
    assert!(matches!(
        decode_or_default(&mut clean_target, "BAD_HEADER\n"),
        CatalogRecoveryOutcome::ResetToDefault { .. }
    ));
    assert!(clean_target.groups().next().is_none());

    // Built-in selftest passes cleanly.
    let summary = run_selftest().unwrap();
    assert_eq!(summary.ingested_apps, 4);
    assert_eq!(summary.rejected_unsafe_entries, 2);
    assert!(summary.zero_hardcoded_app_names);
}
