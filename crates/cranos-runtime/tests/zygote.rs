use cranos_runtime::zygote::{
    CAP_CGROUP2, CAP_VENUS, CAP_VFS, CAP_WAYLAND, CAP_X11, EVT_EXITED, EVT_SPAWNED,
    MAX_ZYGOTE_APPS_PER_GROUP, SPAWN_FLAG_DIR_HOME, SPAWN_FLAG_WAYLAND, ZYGOTE_MAGIC,
    ZygoteAppState, ZygoteCommand, ZygoteEvent, ZygoteGroupTable, decode_command, decode_event,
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
