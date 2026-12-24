use cranos_runtime::zygote::{
    CAP_CGROUP2, CAP_VENUS, CAP_VFS, CAP_WAYLAND, CAP_X11, EVT_EXITED, EVT_SPAWNED,
    MAX_ZYGOTE_APPS_PER_GROUP, SPAWN_FLAG_DIR_HOME, SPAWN_FLAG_WAYLAND, ZYGOTE_MAGIC,
    ZygoteAppState, ZygoteCommand, ZygoteEvent, ZygoteGroupTable, ZygoteHostCaps, decode_command, decode_event,
    encode_command,
};

#[test]
fn zygote_commands_and_events_round_trip_and_reject_malformed_inputs() {
    let spawn = ZygoteCommand::Spawn {
        app_id: 7,
        surface_id: 42,
        flags: SPAWN_FLAG_WAYLAND | SPAWN_FLAG_DIR_HOME,
        mem_limit_mib: 2048,
        program: String::from("chrome"),
        home_subpath: String::from("chrome"),
        mounts_csv: String::from("steamwin:cow,ntfs2:rw"),
        open_file: String::from("/grants/1/report.pdf"),
        wine_exe: String::new(),
        wine_workdir: String::new(),
        wine_args: String::new(),
    };
    let wire = encode_command(&spawn).unwrap();
    assert_eq!(decode_command(&wire).unwrap(), spawn);

    let wine_spawn = ZygoteCommand::Spawn {
        app_id: 8,
        surface_id: 42,
        flags: SPAWN_FLAG_WAYLAND,
        mem_limit_mib: 0,
        program: String::from("wine"),
        home_subpath: String::new(),
        mounts_csv: String::from("winapp:cow"),
        open_file: String::from("/grants/2/notes.txt"),
        wine_exe: String::from("/host/winapp/Editor.exe"),
        wine_workdir: String::from("/host/winapp"),
        wine_args: String::from("--readonly"),
    };
    let wine_wire = encode_command(&wine_spawn).unwrap();
    assert_eq!(decode_command(&wine_wire).unwrap(), wine_spawn);

    let bad_prog = ZygoteCommand::Spawn {
        app_id: 1,
        surface_id: 1,
        flags: 0,
        mem_limit_mib: 512,
        program: String::from("../evil"),
        home_subpath: String::new(),
        mounts_csv: String::new(),
        open_file: String::new(),
        wine_exe: String::new(),
        wine_workdir: String::new(),
        wine_args: String::new(),
    };
    assert!(encode_command(&bad_prog).is_err());

    let mut evt = [0u8; 24];
    evt[0..4].copy_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    evt[4..6].copy_from_slice(&EVT_SPAWNED.to_le_bytes());
    evt[6..8].copy_from_slice(&0u16.to_le_bytes());
    evt[8..12].copy_from_slice(&7u32.to_le_bytes());
    evt[12..16].copy_from_slice(&18400u32.to_le_bytes()); // 18.4 ms spawn!
    evt[16..24].copy_from_slice(&1234u64.to_le_bytes()); // guest PID 1234
    assert_eq!(
        decode_event(&evt).unwrap(),
        ZygoteEvent::Spawned {
            app_id: 7,
            guest_pid: 1234,
            spawn_us: 18400,
        }
    );

    let mut exit_evt = [0u8; 24];
    exit_evt[0..4].copy_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    exit_evt[4..6].copy_from_slice(&EVT_EXITED.to_le_bytes());
    exit_evt[8..12].copy_from_slice(&7u32.to_le_bytes());
    exit_evt[16..24].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        decode_event(&exit_evt).unwrap(),
        ZygoteEvent::Exited {
            app_id: 7,
            exit_code: 0,
        }
    );
}

#[test]
fn zygote_group_table_enforces_readiness_limits_and_independent_lifecycle() {
    let mut grp = ZygoteGroupTable::new(String::from("desktop"), String::from("venus"), 1);
    assert!(grp
        .enqueue_spawn(
            10,
            Some(0),
            String::from("calc"),
            String::from("Calculator"),
            0,
            512,
            String::new(),
            String::new(),
            String::new(),
        )
        .is_err());

    grp.mark_ready(CAP_WAYLAND | CAP_X11 | CAP_VENUS | CAP_VFS | CAP_CGROUP2);
    let mut ids = Vec::new();
    for i in 0..MAX_ZYGOTE_APPS_PER_GROUP {
        let id = grp
            .enqueue_spawn(
                100 + i as u64,
                Some(i),
                String::from("calc"),
                String::from("Calc"),
                SPAWN_FLAG_WAYLAND,
                512,
                String::new(),
                String::new(),
                String::new(),
            )
            .unwrap();
        ids.push(id);
    }
    assert!(grp
        .enqueue_spawn(
            999,
            None,
            String::from("calc"),
            String::from("Overflow"),
            0,
            512,
            String::new(),
            String::new(),
            String::new(),
        )
        .is_err());

    assert!(grp.apply_event(&ZygoteEvent::Spawned {
        app_id: ids[0],
        guest_pid: 420,
        spawn_us: 12500,
    }));
    assert_eq!(grp.total_spawns, 1);
    assert_eq!(grp.last_spawn_us, 12500);
    assert_eq!(grp.apps()[0].state, ZygoteAppState::Running);

    grp.enqueue_kill(ids[0]).unwrap();
    assert!(grp.apply_event(&ZygoteEvent::Exited {
        app_id: ids[0],
        exit_code: 0,
    }));
    assert_eq!(grp.active_app_count(), MAX_ZYGOTE_APPS_PER_GROUP - 1);
    // Releasing one slot immediately permits another spawn.
    assert!(grp
        .enqueue_spawn(
            1000,
            None,
            String::from("chrome"),
            String::from("Chrome"),
            SPAWN_FLAG_WAYLAND,
            2048,
            String::from("chrome"),
            String::new(),
            String::new(),
        )
        .is_ok());
}

#[test]
fn zygote_host_caps_captures_vm_policy_and_rejects_mismatched_entries() {
    use cranos_runtime::clipboard::ClipboardPolicy;
    use cranos_runtime::linux_app::Entry;
    use cranos_runtime::render::Backend;

    let host_entry = Entry::new(
        String::from("shared_chrome_keepassxc"),
        String::from("zygote"),
        String::from("Shared: desktop"),
        true,
        false,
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
    .with_policy(true, Vec::new(), Some(String::from("desktop")))
    .unwrap();

    let caps = ZygoteHostCaps::from_entry(&host_entry);
    let grp = ZygoteGroupTable::new_with_caps(
        String::from("desktop"),
        String::from("shared_chrome_keepassxc"),
        1,
        caps,
    );
    assert!(grp.host_caps.matches_entry(&host_entry));

    let mut no_grants = host_entry.clone();
    no_grants.allow_grants = false;
    assert!(!grp.host_caps.matches_entry(&no_grants));

    let mut auto_clip = host_entry.clone();
    auto_clip.clipboard_policy = ClipboardPolicy::Auto;
    assert!(!grp.host_caps.matches_entry(&auto_clip));
}

#[test]
fn a_host_on_demand_queues_early_and_ends_with_its_last_application() {
    let host = |on_demand| {
        let mut table = ZygoteGroupTable::new(String::from("work"), String::from("pkg_a"), 1);
        table.on_demand = on_demand;
        table
    };
    let spawn = |table: &mut ZygoteGroupTable, program: &str| {
        table.enqueue_spawn(7, None, program.into(), program.into(), SPAWN_FLAG_DIR_HOME, 0,
            String::from("/vol0/homes/a"), String::new(), String::new())
    };
    let exited = |app_id| ZygoteEvent::Exited { app_id, exit_code: 0 };
    let spawned = |app_id| ZygoteEvent::Spawned { app_id, guest_pid: 1, spawn_us: 1 };

    // Two launches arrive before the guest is ready.
    let mut table = host(true);
    let one = spawn(&mut table, "one").unwrap();
    let two = spawn(&mut table, "two").unwrap();
    assert!(table.is_running("two") && !table.is_running("three"));
    table.mark_ready(CAP_X11);
    for id in [one, two] {
        assert!(matches!(table.pop_command(), Some(ZygoteCommand::Spawn { app_id, .. }) if app_id == id));
        table.apply_event(&spawned(id));
    }
    // The end of one application leaves the other one alone.
    table.apply_event(&exited(one));
    assert!(!table.is_closing() && table.pop_command().is_none() && table.is_running("two"));
    table.apply_event(&exited(two));
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Shutdown));
    assert!(table.is_closing() && spawn(&mut table, "one").is_err());
    assert_eq!(table.pop_command(), None);

    // A close during the start drops the waiting launches.
    let mut table = host(true);
    spawn(&mut table, "one").unwrap();
    table.begin_shutdown();
    table.begin_shutdown();
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Shutdown));
    assert_eq!(table.pop_command(), None);

    // The end of a waiting launch takes back its order. The other one goes on.
    let mut table = host(true);
    assert!(!table.starts_first(), "no application");
    let one = spawn(&mut table, "one").unwrap();
    assert!(table.starts_first());
    table.pop_command();
    assert!(!table.starts_first(), "the guest has the order");
    table.apply_event(&spawned(one));
    let two = spawn(&mut table, "two").unwrap();
    table.enqueue_focus(two).unwrap();
    table.enqueue_kill(two).unwrap();
    assert!(table.pop_command().is_none() && table.is_running("one") && !table.is_running("two"));
    table.enqueue_kill(one).unwrap();
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Kill { app_id: one }));

    // The guest ends with its only launch.
    let mut table = host(true);
    let one = spawn(&mut table, "one").unwrap();
    table.enqueue_kill(one).unwrap();
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Shutdown));

    // The guest also ends when no application started.
    let mut table = host(true);
    let id = spawn(&mut table, "one").unwrap();
    table.pop_command();
    table.apply_event(&ZygoteEvent::Error { app_id: id, errno: -2, message: "missing app script".into() });
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Shutdown));

    // A host from the API stays open without an application.
    let mut table = host(false);
    assert!(spawn(&mut table, "one").is_err());
    table.mark_ready(CAP_X11);
    let id = spawn(&mut table, "one").unwrap();
    table.pop_command();
    table.apply_event(&spawned(id));
    table.apply_event(&exited(id));
    assert!(!table.is_closing() && table.pop_command().is_none());
}
