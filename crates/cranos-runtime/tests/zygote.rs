use cranos_runtime::zygote::{
    CAP_CGROUP2, CAP_VENUS, CAP_VFS, CAP_WAYLAND, CAP_X11, EVT_EXITED, EVT_SPAWNED,
    MAX_ZYGOTE_APPS_PER_GROUP, SPAWN_FLAG_DIR_HOME, SPAWN_FLAG_WAYLAND, ZYGOTE_MAGIC,
    ZygoteAppState, ZygoteCommand, ZygoteEvent, ZygoteGroupTable, ZygoteHostCaps, decode_command,
    decode_event, encode_command, keep_only,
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
    assert!(
        grp.enqueue_spawn(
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
        .is_err()
    );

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
    assert!(
        grp.enqueue_spawn(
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
        .is_err()
    );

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
    assert!(
        grp.enqueue_spawn(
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
        .is_ok()
    );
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
        table.enqueue_spawn(
            7,
            None,
            program.into(),
            program.into(),
            SPAWN_FLAG_DIR_HOME,
            0,
            String::from("/vol0/homes/a"),
            String::new(),
            String::new(),
        )
    };
    let exited = |app_id| ZygoteEvent::Exited {
        app_id,
        exit_code: 0,
    };
    let spawned = |app_id| ZygoteEvent::Spawned {
        app_id,
        guest_pid: 1,
        spawn_us: 1,
    };

    // Two launches arrive before the guest is ready.
    let mut table = host(true);
    let one = spawn(&mut table, "one").unwrap();
    let two = spawn(&mut table, "two").unwrap();
    assert!(table.is_running("two") && !table.is_running("three"));
    table.mark_ready(CAP_X11);
    assert!(!table.cancel_before_ready());
    for id in [one, two] {
        assert!(
            matches!(table.pop_command(), Some(ZygoteCommand::Spawn { app_id, .. }) if app_id == id)
        );
        table.apply_event(&spawned(id));
    }
    // The end of one application leaves the other one alone.
    table.apply_event(&exited(one));
    assert!(!table.is_closing() && table.pop_command().is_none() && table.is_running("two"));
    table.apply_event(&exited(two));
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Shutdown));
    assert!(table.is_closing() && spawn(&mut table, "one").is_err());
    assert_eq!(table.pop_command(), None);

    // A close during restore drops both launches even if the supervisor reports ready late.
    let mut table = host(true);
    spawn(&mut table, "one").unwrap();
    spawn(&mut table, "two").unwrap();
    assert!(table.cancel_before_ready());
    assert!(table.cancel_before_ready());
    table.mark_ready(CAP_X11);
    assert_eq!(table.active_app_count(), 0);
    assert!(spawn(&mut table, "three").is_err());
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Shutdown));
    assert_eq!(table.pop_command(), None);

    // The guest also ends when no application started.
    let mut table = host(true);
    let id = spawn(&mut table, "one").unwrap();
    table.pop_command();
    table.apply_event(&ZygoteEvent::Error {
        app_id: id,
        errno: -2,
        message: "missing app script".into(),
    });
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

fn running_group() -> ZygoteGroupTable {
    let mut table = ZygoteGroupTable::new(String::from("work"), String::from("pkg_a"), 1);
    table.on_demand = true;
    for program in ["one", "two"] {
        launch(&mut table, program, "");
    }
    table.mark_ready(CAP_X11);
    for (app_id, guest_pid) in [(1, 41), (2, 42)] {
        table.pop_command().unwrap();
        table.apply_event(&ZygoteEvent::Spawned {
            app_id,
            guest_pid,
            spawn_us: 9,
        });
    }
    table
}

fn launch(table: &mut ZygoteGroupTable, program: &str, file: &str) -> u32 {
    table
        .enqueue_spawn(
            7,
            Some(3),
            program.into(),
            program.into(),
            SPAWN_FLAG_DIR_HOME,
            0,
            String::from("/vol0/homes/a"),
            String::new(),
            file.into(),
        )
        .unwrap()
}

fn spawns(table: &mut ZygoteGroupTable) -> Vec<(u32, String, String)> {
    core::iter::from_fn(|| table.pop_command())
        .map(|command| match command {
            ZygoteCommand::Spawn {
                app_id,
                program,
                open_file,
                ..
            } => (app_id, program, open_file),
            other => panic!("{other:?}"),
        })
        .collect()
}

#[test]
fn a_shared_guest_is_saved_only_with_the_state_of_all_its_programs() {
    let mut table = running_group();
    let saved = table.saved().unwrap();
    assert_eq!((saved.capabilities, saved.next_app_id), (CAP_X11, 3));
    assert!(saved.has("one") && saved.has("two") && !saved.has("three"));
    let pids: Vec<_> = saved
        .apps
        .iter()
        .map(|app| (app.app_id, app.guest_pid))
        .collect();
    assert_eq!(pids, [(1, 41), (2, 42)]);

    // The guest has not seen this launch yet, or it starts the program now.
    launch(&mut table, "three", "");
    assert_eq!(table.saved(), None);
    table.pop_command().unwrap();
    assert_eq!(table.saved(), None);
    table.apply_event(&ZygoteEvent::Spawned {
        app_id: 3,
        guest_pid: 43,
        spawn_us: 9,
    });
    assert_eq!(table.saved().unwrap().apps.len(), 3);

    // A program that has ended is no part of the copy.
    table.apply_event(&ZygoteEvent::Exited {
        app_id: 1,
        exit_code: 0,
    });
    let left = table.saved().unwrap();
    assert!(!left.has("one") && left.apps.len() == 2 && left.next_app_id == 4);
    table.enqueue_kill(2).unwrap();
    assert_eq!(table.saved(), None);
    table.pop_command().unwrap();
    for app_id in [2, 3] {
        table.apply_event(&ZygoteEvent::Exited {
            app_id,
            exit_code: 0,
        });
    }
    assert_eq!(table.saved(), None);
}

#[test]
fn a_shared_guest_continues_with_its_programs_and_starts_the_new_ones() {
    let saved = running_group().saved().unwrap();
    let fresh = || {
        let mut table = ZygoteGroupTable::new(String::from("work"), String::from("pkg_a"), 2);
        table.on_demand = true;
        table
    };

    // The person opens a program of the copy. The guest gets no command.
    let mut table = fresh();
    assert_eq!(launch(&mut table, "two", ""), 1);
    assert_eq!(
        table.continue_from(&saved, 9, false),
        Some(2),
        "it can be behind the other one"
    );
    assert!(table.ready && !table.has_pending_commands());
    assert_eq!(table.active_app_count(), 2);
    assert!(table.apps().iter().all(|app| app.surface_id == 9));
    let two = table
        .apps()
        .iter()
        .find(|app| app.program == "two")
        .unwrap();
    assert_eq!(
        (two.app_id, two.guest_pid, two.catalog_index),
        (2, 42, Some(3))
    );
    // The next launch and the end of the guest work as before the save.
    assert_eq!(launch(&mut table, "three", ""), 3);
    assert_eq!(spawns(&mut table), [(3, "three".into(), String::new())]);
    for app_id in [1, 2, 3] {
        table.apply_event(&ZygoteEvent::Exited {
            app_id,
            exit_code: 0,
        });
    }
    assert!(table.is_closing());

    // Another program starts beside the ones of the copy. Its first number belongs to one of them.
    let mut table = fresh();
    assert_eq!(launch(&mut table, "three", ""), 1);
    assert_eq!(launch(&mut table, "one", "/grants/a.txt"), 2);
    assert_eq!(launch(&mut table, "one", ""), 3);
    assert_eq!(table.continue_from(&saved, 9, false), Some(1));
    let spawned = spawns(&mut table);
    assert_eq!(
        spawned,
        [
            (3, "three".into(), String::new()),
            (4, "one".into(), "/grants/a.txt".into())
        ]
    );
    assert_eq!(table.active_app_count(), 4);

    // An order for a waiting launch follows it to its new number. It never reaches a program of the copy.
    let mut table = fresh();
    launch(&mut table, "one", "");
    launch(&mut table, "three", "");
    assert_eq!(
        table.clone().continue_from(&saved, 9, false),
        None,
        "a new program comes to the front itself"
    );

    let mut table = fresh();
    launch(&mut table, "one", "/grants/a.txt");
    assert_eq!(
        table.continue_from(&saved, 9, false),
        Some(1),
        "it opens the file in its old window"
    );

    let mut table = fresh();
    launch(&mut table, "three", "");
    table.enqueue_kill(1).unwrap();
    table.continue_from(&saved, 9, false);
    assert!(matches!(
        table.pop_command(),
        Some(ZygoteCommand::Spawn { app_id: 3, .. })
    ));
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Kill { app_id: 3 }));
    assert_eq!(table.pop_command(), None);
}

#[test]
fn a_guest_that_wakes_starts_no_new_program() {
    let saved = running_group().saved().unwrap();
    let wake = |program| {
        let mut table = ZygoteGroupTable::new(String::from("work"), String::from("pkg_a"), 2);
        table.on_demand = true;
        table.wakes_with = Some(launch(&mut table, program, ""));
        table
    };
    // The kept guest does not run the program that names the container.
    let mut table = wake("three");
    assert_eq!(table.continue_from(&saved, 9, false), None);
    assert!(table.ready && !table.has_pending_commands());
    assert!(!table.is_running("three") && table.active_app_count() == 2);

    let mut table = wake("two");
    assert_eq!(table.continue_from(&saved, 9, false), Some(2));
    assert!(!table.has_pending_commands() && table.active_app_count() == 2);

    // A person opens another program while the guest wakes.
    let mut table = wake("three");
    launch(&mut table, "four", "");
    table.continue_from(&saved, 9, false);
    assert_eq!(spawns(&mut table), [(3, "four".into(), String::new())]);
    assert_eq!(table.active_app_count(), 3);
}

#[test]
fn a_program_that_nobody_asked_for_ends_after_the_new_one_has_started() {
    let mut one = ZygoteGroupTable::new(String::from("work"), String::from("pkg_a"), 1);
    one.on_demand = true;
    launch(&mut one, "one", "");
    one.mark_ready(CAP_X11);
    one.pop_command().unwrap();
    one.apply_event(&ZygoteEvent::Spawned {
        app_id: 1,
        guest_pid: 41,
        spawn_us: 9,
    });
    let saved = one.saved().unwrap();
    let open = |program| {
        let mut table = ZygoteGroupTable::new(String::from("work"), String::from("pkg_a"), 2);
        table.on_demand = true;
        launch(&mut table, program, "");
        table.continue_from(&saved, 9, true);
        table
    };
    assert!(!open("one").has_pending_commands());

    let mut table = open("two");
    assert!(matches!(
        table.pop_command(),
        Some(ZygoteCommand::Spawn { app_id: 2, .. })
    ));
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Kill { app_id: 1 }));
    table.apply_event(&ZygoteEvent::Spawned {
        app_id: 2,
        guest_pid: 42,
        spawn_us: 9,
    });
    table.apply_event(&ZygoteEvent::Exited {
        app_id: 1,
        exit_code: 143,
    });
    assert!(!table.is_closing() && table.is_running("two") && !table.is_running("one"));
}

#[test]
fn a_person_gets_a_window_only_from_a_guest_that_still_runs() {
    let mut table = running_group();
    assert!(keep_only(Some(&mut table), "two", Err(String::from("no place"))).is_err());
    assert!(!table.has_pending_commands());
    keep_only(Some(&mut table), "two", Ok(())).unwrap();
    assert_eq!(table.pop_command(), Some(ZygoteCommand::Kill { app_id: 1 }));
    assert!(!table.has_pending_commands());
    // The guest took the order and then ended.
    assert!(keep_only(None, "two", Ok(())).is_err());
    assert!(keep_only(None, "two", Err(String::from("no place"))).is_err());
}
