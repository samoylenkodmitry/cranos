use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::application::{AppExchangeScratch, Package};
use cranos_runtime::config_backup_policy::{
    BackupError, ConfigBundle, ConfigDomain, ConfigSection, ConfigStore, ExportMode,
    run_selftest as backup_selftest,
};
use cranos_runtime::dnd_transfer_policy::{
    DndBroker, DndDirectionPolicy, DndError, DndItemInput, DragParticipant, DropOutcome,
    MAX_RETAINED_GRANTS, PersistedDndPolicy, decode_policy, decode_policy_into,
    sanitize_drop_filename, sanitize_drop_filename_ref, verify_payload_header,
    verify_payload_header_check, verify_payload_header_into,
};
use cranos_runtime::saved_apps::PAYLOAD_MAX;
use cranos_runtime::stick::Volume;
use cranos_runtime::sticks::{Row, Sticks};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::tasks::{Action, Program, Registry};
use cranos_runtime::user_message::{
    InstallFailure, MAX_TOAST_CHARS, app_ended, app_ended_into, app_launch_failure,
    app_launch_failure_into, did_not_start, did_not_start_into, file_not_saved,
    file_not_saved_into, file_open_status, file_open_status_into, home_closed, home_closed_into,
    install_notice, install_notice_into, memory_is_missing, memory_is_missing_into,
    network_refresh_failure, network_refresh_failure_into, silent_disk, silent_disk_into,
    stick_not_opened,
};
use cranos_runtime::wgsl_pipeline::json_escape_into;

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    (
        res,
        THREAD_ALLOCS.with(|c| c.get()),
        THREAD_ALLOC_BYTES.with(|b| b.get()),
    )
}

fn json_esc_owned(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    json_escape_into(s, &mut out);
    out
}

fn make_vol(label: &str, len: u64, part: usize) -> Volume {
    Volume {
        part,
        start: 1 << 20,
        len,
        fs: FsKind::Exfat,
        id: vec![1, 2, 3, part as u8],
        label: String::from(label),
    }
}

#[test]
fn user_message_into_parity_utf8_truncation_and_prefix_buffer() {
    let launch_cases = [
        ("", "error: unknown Linux application"),
        ("Éditeur café 🚀", "container image not found: /ram/x.img"),
        (
            "VeryLongAppLabelExceedingTwentyEightCharactersWith\nNewlines\tTabs",
            "error: The disk NVMe_00_Super_Long_Disk_Label_Here gives no answer",
        ),
        ("Firefox", "it needs 128 MB more memory"),
        (
            "Windows 11",
            "Windows ended before it was ready: debug\nsecond line",
        ),
        ("Editor", "Linux container 'Editor' exited with status 139"),
        ("Editor", "Linux container 'Editor' exited with status 14"),
        ("Editor", "Linux container 'Editor' exited with status 13"),
        (
            "Player",
            "unexpected internal failure\twith   multiple   spaces",
        ),
    ];
    for &(label, raw) in &launch_cases {
        let owned = app_launch_failure(label, raw);
        let mut buf = String::from("PREFIX:");
        app_launch_failure_into(label, raw, &mut buf);
        assert_eq!(&buf["PREFIX:".len()..], owned);
        assert!(owned.chars().count() <= MAX_TOAST_CHARS);
        assert!(!owned.contains('\n'));
    }

    for &(label, reason) in &[("", "stopped"), ("CaféApp", "error: too many   open")] {
        let mut b = String::new();
        did_not_start_into(label, reason, &mut b);
        assert_eq!(b, did_not_start(label, reason));
        b.clear();
        app_ended_into(label, &mut b);
        assert_eq!(b, app_ended(label));
        b.clear();
        home_closed_into(label, &mut b);
        assert_eq!(b, home_closed(label));
    }

    for &raw in &[
        "air-gap mode active",
        "no link on eth0",
        "dhcp renew timeout",
    ] {
        let mut b = String::new();
        network_refresh_failure_into(raw, &mut b);
        assert_eq!(b, network_refresh_failure(raw));
    }

    for &raw in &[
        "Installed 'VLC' without the GPU, because pkgbuilder.img",
        "Installed 'App' — ready",
        "Installing 'mesa' (core)...",
        "Install failed: no space left on device",
        "Plain status message\nnext line",
    ] {
        let mut b = String::new();
        install_notice_into(raw, &mut b);
        assert_eq!(b, install_notice(raw));
    }

    for &(path, reason) in &[
        ("/esp0/crancfg.dat", "full"),
        ("/esp0/EFI/cranos/LINUX.CFG", "timeout"),
        ("/esp0/wifi.key", "io error"),
        ("/esp0/custom.cfg", "out of free cluster"),
    ] {
        let mut b = String::new();
        file_not_saved_into(path, reason, &mut b);
        assert_eq!(b, file_not_saved(path, reason));
    }

    for (live, running) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut b = String::new();
        file_open_status_into("Mousepad", "doc.txt", live, running, &mut b);
        assert_eq!(b, file_open_status("Mousepad", "doc.txt", live, running));
    }

    for bytes in [1u64, 62 << 20, 1 << 30, 4120 << 20] {
        let mut b = String::new();
        memory_is_missing_into(bytes, &mut b);
        assert_eq!(b, memory_is_missing(bytes));
    }

    let mut sb = String::new();
    silent_disk_into("NVMe0", &mut sb);
    assert_eq!(sb, silent_disk("NVMe0"));
}

#[test]
fn sticks_tasks_dnd_app_backup_differential_parity_and_corner_cases() {
    // 1. sticks
    let mut sticks = Sticks::new();
    sticks.add(10, vec![make_vol("MEDIA", 16_000_000_000, 1)]);
    sticks.add(
        20,
        vec![
            make_vol("MEDIA", 8_000_000_000, 1),
            make_vol("", 15_502_147_584, 2),
            make_vol("MEDIA", 4_000_000_000, 3),
        ],
    );
    let mut rows = Vec::new();
    sticks.write_rows_into(&mut rows);
    assert_eq!(rows, sticks.rows());
    let s20 = sticks.find("usb2").unwrap();
    let mut title_buf = String::new();
    s20.write_title_into(&mut title_buf);
    assert_eq!(title_buf, s20.title());
    assert_eq!(title_buf, "MEDIA (2), USB Stick 16 GB and MEDIA (3)");
    let mut ro_buf = String::new();
    assert!(s20.read_only_into("usb3", &mut ro_buf));
    assert_eq!(Some(ro_buf), s20.read_only("usb3"));
    let mut gone = Vec::new();
    sticks.keep_into(|n| n == 20, &mut gone);
    assert_eq!(gone, vec![10]);

    // 2. tasks
    let mut reg = Registry::new();
    reg.apply("cpu", Action::Run("cpu_c 250 16 4 line"), 0, |_| Ok(()))
        .unwrap();
    reg.apply("cpu", Action::Pin(true), 0, |_| Ok(())).unwrap();
    for step in 0..20u64 {
        let val = if step == 14 {
            None
        } else {
            Some(5000 + step as u32)
        };
        reg.tick(step * 250, |_| val);
    }
    let t = reg.get("cpu").unwrap();
    let ser = t.series();
    let mut ser_into = Vec::new();
    t.series_into(&mut ser_into);
    assert_eq!(ser, ser_into);
    assert_eq!(t.latest_smoothed(), ser.last().copied().flatten());
    // Tick until missing gap leaves rolling mean(4) window cleanly.
    for step in 20..24u64 {
        reg.tick(step * 250, |_| Some(6000 + step as u32));
    }
    let t = reg.get("cpu").unwrap();
    assert_eq!(t.latest_smoothed(), t.series().last().copied().flatten());
    let mut rep_into = String::new();
    t.write_report_into(&mut rep_into);
    assert_eq!(rep_into, t.report());
    let mut snap_into = String::new();
    reg.snapshot_into(&mut snap_into);
    assert_eq!(snap_into, reg.snapshot());
    let mut prev_into = String::new();
    reg.preview_run_into("cpu", "cpu_c 250 16 2 bars", &mut prev_into)
        .unwrap();
    assert_eq!(
        prev_into,
        reg.preview_run("cpu", "cpu_c 250 16 2 bars").unwrap()
    );

    // 3. dnd_transfer_policy: churn > MAX_RETAINED_GRANTS to verify prune_old_grants_if_full
    let mut broker = DndBroker::default();
    for cid in 1..=32u32 {
        broker
            .set_container_policy(cid, DndDirectionPolicy::HostBidirectional)
            .unwrap();
    }
    for i in 0..(MAX_RETAINED_GRANTS + 32) {
        let g = broker
            .start_drag(
                DragParticipant::HostFileManager,
                &[DndItemInput {
                    filename: "doc.pdf",
                    declared_mime: "APPLICATION/PDF",
                    header_bytes: b"%PDF-1.7\n",
                    declared_size_bytes: 512,
                }],
                i as u64,
            )
            .unwrap();
        broker
            .update_hover_target(g, Some(DragParticipant::Container(1)))
            .unwrap();
        let DropOutcome::Granted(grant) = broker
            .commit_drop(g, DragParticipant::Container(1), i as u64 + 1)
            .unwrap()
        else {
            panic!("expected grant");
        };
        if i % 2 == 0 {
            broker
                .consume_drop_grant(DragParticipant::Container(1), grant.grant_id, g)
                .unwrap();
        }
    }
    let mut policy_wire = String::new();
    broker.encode_policy_into(&mut policy_wire);
    assert_eq!(policy_wire, broker.encode_policy());
    let mut decoded_into = PersistedDndPolicy::default();
    decode_policy_into(&policy_wire, &mut decoded_into).unwrap();
    assert_eq!(decoded_into, decode_policy(&policy_wire).unwrap());
    // Bit flip in CRC fails cleanly and clears `container_policies`.
    let bad_wire = policy_wire.replacen("CONTAINER 1 ", "CONTAINER 1x ", 1);
    assert!(matches!(
        decode_policy_into(&bad_wire, &mut decoded_into),
        Err(DndError::CorruptLedger(_))
    ));
    assert_eq!(
        sanitize_drop_filename_ref("photo_01.png").unwrap(),
        sanitize_drop_filename("photo_01.png").unwrap()
    );
    let mut mime_out = String::new();
    let is_exec =
        verify_payload_header_into("IMAGE/PNG", b"\x89PNG\r\n\x1A\n", 512, &mut mime_out).unwrap();
    let v = verify_payload_header("IMAGE/PNG", b"\x89PNG\r\n\x1A\n", 512).unwrap();
    assert_eq!((mime_out, is_exec), (v.normalized_mime, v.is_executable));

    // 4. application
    let pkg = Package::parse(
        "Notes",
        "@field 3\n@migrate 2: state\nSave: input\nClear: \"\"",
        "",
    )
    .unwrap();
    let mut rust_into = String::new();
    pkg.write_rust_into(&mut rust_into);
    assert_eq!(rust_into, pkg.rust());
    let mut scratch = AppExchangeScratch::new();
    let mut sess = pkg.initial();
    const V1: u64 = 0x4352_4601_0000_0000;
    let mut exec = |[btn, _, old, len]: [u64; 4], buf: &mut [u8]| -> Result<u64, String> {
        let (off, n) = if btn == 1 {
            (PAYLOAD_MAX, len)
        } else {
            (0, old)
        };
        buf.copy_within(off..off + n as usize, 2 * PAYLOAD_MAX);
        Ok(V1 | n)
    };
    pkg.preview_with_scratch(&sess, 0, &mut exec, &mut scratch)
        .unwrap();
    pkg.press_into_with_scratch(
        &mut sess,
        1,
        0,
        Some("hello \"λ\""),
        &mut exec,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(sess.input(), Some("hello \"λ\""));
    let mut fields_into = String::new();
    sess.write_fields_into(2, "", json_escape_into, &mut fields_into);
    assert_eq!(fields_into, sess.fields(2, "", json_esc_owned));

    // 5. config_backup_policy
    let mut store = ConfigStore::new();
    for domain in ConfigDomain::ALL {
        let sec = ConfigSection::new(
            domain,
            domain.default_magic(),
            1,
            false,
            vec![domain.as_u8(); 1024],
        )
        .unwrap();
        store.set_section(sec).unwrap();
    }
    let bundle = store
        .export_bundle(ExportMode::PortableNoSecrets, 1_700_000_000, None)
        .unwrap();
    let mut enc_buf = Vec::new();
    bundle.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, bundle.encode().unwrap());
    assert_eq!(
        ConfigBundle::verify_wire(&enc_buf, Some(&store)),
        Ok(ConfigDomain::ALL.len())
    );
    let mut tampered = enc_buf.clone();
    tampered[20] ^= 0x01;
    assert_eq!(
        ConfigBundle::verify_wire(&tampered, Some(&store)),
        Err(BackupError::ChecksumMismatch)
    );
    let rep = backup_selftest();
    assert!(rep.ok);
    let mut rep_json = String::new();
    rep.write_json_into(&mut rep_json);
    assert_eq!(rep_json, rep.to_json());
}

#[test]
fn steady_state_zero_allocations_across_all_six_modules() {
    // 1. user_message
    let mut str_buf = String::with_capacity(512);
    app_launch_failure_into(
        "Firefox",
        "container image not found: /cranos/firefox.img",
        &mut str_buf,
    );
    let (_, msg_allocs, msg_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            str_buf.clear();
            app_launch_failure_into(
                "Firefox",
                "container image not found: /cranos/firefox.img",
                &mut str_buf,
            );
            str_buf.clear();
            did_not_start_into("Firefox", "error: too many open", &mut str_buf);
            str_buf.clear();
            app_ended_into("Firefox", &mut str_buf);
            str_buf.clear();
            home_closed_into("Firefox", &mut str_buf);
            str_buf.clear();
            network_refresh_failure_into("no link", &mut str_buf);
            str_buf.clear();
            install_notice_into(
                "Installed 'VLC' without the GPU, because pkgbuilder.img",
                &mut str_buf,
            );
            str_buf.clear();
            file_not_saved_into("/esp0/CRANCFG.DAT", "full", &mut str_buf);
            str_buf.clear();
            file_open_status_into("Mousepad", "doc.txt", true, true, &mut str_buf);
            str_buf.clear();
            memory_is_missing_into(256 << 20, &mut str_buf);
            str_buf.clear();
            silent_disk_into("NVMe0", &mut str_buf);
            let _ = stick_not_opened("all SMP pool slots are busy");
            let _ = InstallFailure::new("no space left on device");
        }
    });
    assert_eq!(msg_allocs, 0, "user_message allocated {msg_bytes} bytes");

    // 2. sticks
    let mut sticks = Sticks::new();
    for num in 0..4usize {
        sticks.add(
            num,
            vec![
                make_vol("MEDIA", 16_000_000_000, 1),
                make_vol("DOCS", 8_000_000_000, 2),
            ],
        );
    }
    let mut rows: Vec<Row> = Vec::with_capacity(16);
    sticks.write_rows_into(&mut rows);
    let mut gone: Vec<usize> = Vec::with_capacity(8);
    let (_, stick_allocs, stick_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            sticks.write_rows_into(&mut rows);
            let s = sticks.find("usb1").unwrap();
            str_buf.clear();
            s.write_title_into(&mut str_buf);
            str_buf.clear();
            assert!(s.read_only_into("usb1", &mut str_buf));
            sticks.keep_into(|_| true, &mut gone);
        }
    });
    assert_eq!(stick_allocs, 0, "sticks allocated {stick_bytes} bytes");

    // 3. tasks
    let mut reg = Registry::new();
    reg.apply("cpu", Action::Run("cpu_c 250 120 8 line"), 0, |_| Ok(()))
        .unwrap();
    reg.apply("cpu", Action::Pin(true), 0, |_| Ok(())).unwrap();
    for step in 0..120u64 {
        reg.tick(step * 250, |_| Some(4000));
    }
    let mut series_buf = Vec::with_capacity(128);
    reg.get("cpu").unwrap().series_into(&mut series_buf);
    reg.get("cpu").unwrap().write_report_into(&mut str_buf);
    reg.snapshot_into(&mut str_buf);
    Program::parse("cpu_c 250 120 8 line")
        .unwrap()
        .write_source_into(&mut str_buf);
    let (_, task_allocs, task_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            reg.apply("cpu", Action::Pin(true), 50_000, |_| Ok(()))
                .unwrap();
            reg.apply("cpu", Action::Run("cpu_c 250 120 8 line"), 50_000, |_| {
                Ok(())
            })
            .unwrap();
            let t = reg.get("cpu").unwrap();
            let _ = t.latest_smoothed();
            t.series_into(&mut series_buf);
            str_buf.clear();
            t.write_report_into(&mut str_buf);
            str_buf.clear();
            t.program().write_source_into(&mut str_buf);
            str_buf.clear();
            reg.snapshot_into(&mut str_buf);
        }
    });
    assert_eq!(task_allocs, 0, "tasks allocated {task_bytes} bytes");

    // 4. dnd_transfer_policy
    let mut broker = DndBroker::default();
    for cid in 1..=64u32 {
        broker
            .set_container_policy(cid, DndDirectionPolicy::HostBidirectional)
            .unwrap();
    }
    let mut policy_wire = String::with_capacity(4096);
    broker.encode_policy_into(&mut policy_wire);
    let mut parsed_policy = PersistedDndPolicy::default();
    parsed_policy.container_policies.reserve(64);
    decode_policy_into(&policy_wire, &mut parsed_policy).unwrap();
    let mut mime_buf = String::with_capacity(128);
    let (_, dnd_allocs, dnd_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            let _ = sanitize_drop_filename_ref("photo_01.png").unwrap();
            let _ =
                verify_payload_header_check("IMAGE/PNG", b"\x89PNG\r\n\x1A\nIHDR", 2048).unwrap();
            let _ =
                verify_payload_header_into("APPLICATION/PDF", b"%PDF-1.7\n", 2048, &mut mime_buf)
                    .unwrap();
            policy_wire.clear();
            broker.encode_policy_into(&mut policy_wire);
            decode_policy_into(&policy_wire, &mut parsed_policy).unwrap();
        }
    });
    assert_eq!(
        dnd_allocs, 0,
        "dnd_transfer_policy allocated {dnd_bytes} bytes"
    );

    // 5. application
    let pkg = Package::parse("Editor", "@field 7\nApply: input\nKeep: state", "").unwrap();
    let mut sess = pkg.initial();
    const V1: u64 = 0x4352_4601_0000_0000;
    let mut exec = |[btn, _, old, len]: [u64; 4], buf: &mut [u8]| -> Result<u64, String> {
        let (off, n) = if btn == 1 {
            (PAYLOAD_MAX, len)
        } else {
            (0, old)
        };
        buf.copy_within(off..off + n as usize, 2 * PAYLOAD_MAX);
        Ok(V1 | n)
    };
    let mut scratch = AppExchangeScratch::new();
    pkg.press_into_with_scratch(
        &mut sess,
        0,
        0,
        Some("steady payload"),
        &mut exec,
        &mut scratch,
    )
    .unwrap();
    let mut large_buf = String::with_capacity(4096);
    pkg.write_rust_into(&mut large_buf);
    sess.write_fields_into(1, "", json_escape_into, &mut large_buf);
    let (_, app_allocs, app_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            pkg.preview_with_scratch(&sess, 10, &mut exec, &mut scratch)
                .unwrap();
            pkg.press_into_with_scratch(
                &mut sess,
                11,
                0,
                Some("steady payload"),
                &mut exec,
                &mut scratch,
            )
            .unwrap();
            large_buf.clear();
            sess.write_fields_into(12, "", json_escape_into, &mut large_buf);
            large_buf.clear();
            pkg.write_rust_into(&mut large_buf);
        }
    });
    assert_eq!(app_allocs, 0, "application allocated {app_bytes} bytes");

    // 6. config_backup_policy
    let mut store = ConfigStore::new();
    for domain in ConfigDomain::ALL {
        let sec = ConfigSection::new(domain, domain.default_magic(), 1, false, vec![0x5Au8; 4096])
            .unwrap();
        store.set_section(sec).unwrap();
    }
    let bundle = store
        .export_bundle(ExportMode::PortableNoSecrets, 1_700_000_000, None)
        .unwrap();
    let mut wire = Vec::with_capacity(64 * 1024);
    bundle.encode_into(&mut wire).unwrap();
    let rep = backup_selftest();
    let (_, bck_allocs, bck_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            bundle.encode_into(&mut wire).unwrap();
            assert_eq!(
                ConfigBundle::verify_wire(&wire, Some(&store)),
                Ok(ConfigDomain::ALL.len())
            );
            large_buf.clear();
            rep.write_json_into(&mut large_buf);
        }
    });
    assert_eq!(
        bck_allocs, 0,
        "config_backup_policy allocated {bck_bytes} bytes"
    );
}
