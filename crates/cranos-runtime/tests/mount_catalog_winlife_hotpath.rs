// Parity, adversarial security, zero-allocation steady-state proofs, and `--release`
// benchmarks for `container_mount_policy`, `app_catalog_policy`, and `win_lifecycle`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrd};

use cranos_runtime::app_catalog_policy::{
    AppCatalog, AppDescriptorInput, AppOrigin, CanonicalAppId, CatalogPolicyError,
    CatalogRecoveryOutcome, ContainerGroup, ContainerGroupId, ContainerPlacement, LaunchPlan,
    LaunchPlanRef, MAX_BOOT_AUTOSTART_APPS, RuntimeKind, decode_or_default, decode_policy_snapshot,
    run_selftest as catalog_selftest,
};
use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    MountAccess, MountPathScratch, MountPolicyError, PortalGrantRequest, PortalLifetime,
    PortalScope, VolumeId, canonicalize_probe_path, canonicalize_strict_path,
};
use cranos_runtime::win_lifecycle::{
    ActiveWindowsBacking, AgentGen, EnvId, RunId, SessionGen, TempDiskContainer, TempDiskOverlayId,
    TempDiskUsage, TempDiskWarning, TempDiskWarningTracker, UefiDiskSpecRef, WindowContinuityProof,
    WindowsEnvController, classify_uefi_disk_spec_ref, classify_uefi_disk_spec_with_mode,
    sanitize_host_label, sanitize_host_label_into,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

fn thread_is_measuring() -> bool {
    if !COUNT_ACTIVE.load(AtomicOrd::Relaxed) {
        return false;
    }
    IN_HOOK
        .try_with(|h| {
            if h.get() {
                return false;
            }
            h.set(true);
            let active = IN_MEASURE.try_with(|m| m.get()).unwrap_or(false);
            h.set(false);
            active
        })
        .unwrap_or(false)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), AtomicOrd::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, AtomicOrd::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs(f: impl FnOnce()) -> (usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    IN_HOOK.with(|h| h.set(false));
    IN_MEASURE.with(|m| m.set(true));
    ALLOC_CALLS.store(0, AtomicOrd::SeqCst);
    ALLOC_BYTES.store(0, AtomicOrd::SeqCst);
    COUNT_ACTIVE.store(true, AtomicOrd::SeqCst);
    f();
    COUNT_ACTIVE.store(false, AtomicOrd::SeqCst);
    IN_MEASURE.with(|m| m.set(false));
    (
        ALLOC_CALLS.load(AtomicOrd::SeqCst),
        ALLOC_BYTES.load(AtomicOrd::SeqCst),
    )
}

fn setup_mount_broker() -> (ContainerMountBroker, ContainerId, String, String) {
    let mut broker = ContainerMountBroker::new();
    let cid = ContainerId::new("work-box").unwrap();
    let mut spec = ContainerIsolationSpec::minimal(cid.clone());
    spec.shared_group = Some(String::from("devs"));
    spec.mounts = vec![
        BindMountRule {
            volume: VolumeId::new("proj0").unwrap(),
            host_subpath: String::from("/repos/cranos"),
            guest_mount_path: String::from("/mnt/code"),
            access: MountAccess::ReadWrite,
            follow_symlinks_within_root: true,
        },
        BindMountRule {
            volume: VolumeId::new("proj0").unwrap(),
            host_subpath: String::from("/repos/cranos/vendor"),
            guest_mount_path: String::from("/mnt/code/vendor"),
            access: MountAccess::ReadOnly,
            follow_symlinks_within_root: true,
        },
        BindMountRule {
            volume: VolumeId::new("proj0").unwrap(),
            host_subpath: String::from("/repos/cranos/secrets"),
            guest_mount_path: String::from("/mnt/code/secrets"),
            access: MountAccess::Hidden,
            follow_symlinks_within_root: false,
        },
    ];
    broker.register_container(spec).unwrap();
    broker
        .register_container(ContainerIsolationSpec::minimal(
            ContainerId::new("other-box").unwrap(),
        ))
        .unwrap();

    let p_file = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid.clone(),
            volume: VolumeId::new("docs0").unwrap(),
            host_path: String::from("/Home/report with space.pdf"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadWrite,
            lifetime: PortalLifetime::TtlMs(10_000),
            now_ms: 1_000,
        })
        .unwrap();
    let p_dir = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid.clone(),
            volume: VolumeId::new("docs0").unwrap(),
            host_path: String::from("/Shared/Refs"),
            scope: PortalScope::DirectoryTree,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::UntilContainerExit,
            now_ms: 1_000,
        })
        .unwrap();
    (
        broker,
        cid,
        p_file.guest_portal_path,
        p_dir.guest_portal_path,
    )
}

fn setup_catalog() -> AppCatalog {
    let mut catalog = AppCatalog::new();
    let dev = ContainerGroupId::new("DevBox").unwrap();
    catalog
        .upsert_group(
            ContainerGroup::new(dev.clone(), RuntimeKind::LinuxContainer, true, 8).unwrap(),
        )
        .unwrap();
    let mut batch = Vec::with_capacity(24);
    for i in 0..20usize {
        let (origin, exec) = match i % 4 {
            0 => (AppOrigin::BareMetalNative, format!("builtin:tool-{i}")),
            1 => (AppOrigin::LinuxAurPackage, format!("/usr/bin/app-{i}")),
            2 => (
                AppOrigin::WindowsSteamApp {
                    app_id: 1000 + i as u32,
                },
                format!("C:/Steam/game_{i}.exe"),
            ),
            _ => (AppOrigin::LinuxDesktopEntry, format!("/opt/tool_{i}/run")),
        };
        batch.push(AppDescriptorInput {
            app_id: format!("org.cranos.app_{i:02}"),
            origin,
            title: format!("App Tool {i:02}"),
            version: Some(format!("1.{i}")),
            exec_spec: exec,
            args: vec![String::from("--fast")],
            workdir: Some(String::from("/work")),
            icon_path: None,
            default_show_in_launcher: i % 5 != 0,
        });
    }
    let rep = catalog.ingest_discovered_apps(batch);
    assert_eq!(rep.accepted, 20);
    let a1 = CanonicalAppId::new("org.cranos.app_01").unwrap();
    let a5 = CanonicalAppId::new("org.cranos.app_05").unwrap();
    catalog
        .set_app_placement(&a1, ContainerPlacement::NamedGroup(dev.clone()))
        .unwrap();
    catalog
        .set_app_placement(&a5, ContainerPlacement::NamedGroup(dev))
        .unwrap();
    catalog.set_boot_autostart(&a1, true).unwrap();
    catalog.set_boot_autostart(&a5, true).unwrap();
    catalog.set_dock_pin(&a1, true).unwrap();
    catalog.execute_launch(&a1, false).unwrap();
    catalog
}

fn ref_authorize_canonical(raw: &str) -> Result<String, MountPolicyError> {
    canonicalize_probe_path(raw)
}

#[test]
fn parity_and_1200_adversarial_probes_mount_catalog_winlife() {
    // 1. Mount policy parity + 1,000+ traversal, symlink, portal, and persistence checks.
    let (mut broker, cid, file_portal, dir_portal) = setup_mount_broker();
    let mut scratch = MountPathScratch::new();
    let cases: [(&str, AccessOp, u64, Option<&str>); 14] = [
        ("/mnt/code/src/main.rs", AccessOp::Write, 2_000, None),
        ("/mnt/code/./src/../src/lib.rs", AccessOp::Read, 2_000, None),
        ("/mnt/code/vendor/crate/lib.rs", AccessOp::Read, 2_000, None),
        (
            "/mnt/code/vendor/crate/lib.rs",
            AccessOp::Write,
            2_000,
            None,
        ),
        ("/mnt/code/secrets/key.pem", AccessOp::Read, 2_000, None),
        ("/mnt/code/secrets/../src/x.rs", AccessOp::Read, 2_000, None),
        ("/mnt/code2/etc/passwd", AccessOp::Read, 2_000, None),
        (
            "/mnt/code/a",
            AccessOp::Read,
            2_000,
            Some("/repos/cranos/secrets/x"),
        ),
        ("/mnt/code/a", AccessOp::Read, 2_000, Some("/etc/shadow")),
        (file_portal.as_str(), AccessOp::Write, 5_000, None),
        (file_portal.as_str(), AccessOp::Read, 15_000, None),
        (dir_portal.as_str(), AccessOp::List, 2_000, None),
        (dir_portal.as_str(), AccessOp::Delete, 2_000, None),
        ("/run/cranos/portals/001/foo", AccessOp::Read, 2_000, None),
    ];

    for (path, op, now_ms, sym) in cases {
        let mut s_ref = broker.authorize_guest_path(&cid, path, op, now_ms, sym);
        let s_fast =
            broker.check_guest_path_borrowed(cid.as_str(), path, op, now_ms, sym, &mut scratch);
        match (&mut s_ref, s_fast) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a.container_id.as_str(), b.container_id);
                assert_eq!(a.volume.as_str(), b.volume);
                assert_eq!(a.host_path.as_str(), b.host_path);
                assert_eq!(a.guest_path.as_str(), b.guest_path);
                assert_eq!(a.effective_access, b.effective_access);
                assert_eq!(a.via_portal_id, b.via_portal_id);
            }
            (Err(ea), Err(eb)) => assert_eq!(ea, &eb, "error mismatch for {path}"),
            _ => panic!("allow/deny mismatch for {path}"),
        }
    }

    // 400+ traversal / invalid byte probes.
    for n in 0..420usize {
        let probe = match n % 6 {
            0 => format!("/mnt/code/{}etc/passwd", "../".repeat((n % 8) + 2)),
            1 => format!("/mnt/code/a\\b{n}"),
            2 => format!("/mnt/code/bad\0_{n}"),
            3 => format!("relative/path/{n}"),
            4 => format!("/mnt/code/secrets/../sub/{n}"),
            _ => format!("{file_portal}/../escape/{n}"),
        };
        assert!(
            broker
                .check_guest_path_borrowed(
                    cid.as_str(),
                    &probe,
                    AccessOp::Read,
                    2_000,
                    None,
                    &mut scratch
                )
                .is_err()
        );
        if n < 50 {
            let clean = format!("/mnt/code/./dir_{n}/../file_{n}");
            assert_eq!(
                canonicalize_probe_path(&clean).unwrap(),
                ref_authorize_canonical(&clean).unwrap()
            );
            assert_eq!(
                canonicalize_strict_path(&format!("/a//b/{n}/")).unwrap(),
                format!("/a/b/{n}")
            );
        }
    }

    // Mount policy codec roundtrip & corrupted field rejection.
    let mut enc_buf = String::new();
    broker.encode_policy_into(&mut enc_buf);
    assert_eq!(enc_buf, broker.encode_policy());
    let decoded = ContainerMountBroker::decode_policy(&enc_buf).unwrap();
    assert_eq!(decoded.encode_policy(), enc_buf);
    for bad_line in [
        "BAD_HEADER\nNEXT_PORTAL_ID 1\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 3\nPORTAL 3 work-box p /a single_file ro persistent 0 1 0\n",
    ] {
        assert!(ContainerMountBroker::decode_policy(bad_line).is_err());
    }

    // 2. AppCatalog policy parity & 400+ adversarial probes.
    let mut catalog = setup_catalog();
    assert!(catalog_selftest().unwrap().zero_hardcoded_app_names);
    assert_eq!(
        catalog
            .find_entry("  ORG.CRANOS.APP_01  ")
            .map(|e| e.descriptor.app_id.as_str()),
        Some("org.cranos.app_01")
    );
    let mut vis = Vec::new();
    catalog.launcher_visible_apps_into(&mut vis);
    assert_eq!(vis, catalog.launcher_visible_apps());
    let mut queue = Vec::new();
    catalog.boot_autostart_queue_into(&mut queue);
    assert_eq!(
        queue.iter().map(|id| (*id).clone()).collect::<Vec<_>>(),
        catalog.boot_autostart_queue()
    );
    let mut search_hits = Vec::new();
    catalog.search_apps_into("APP TOOL 1", &mut search_hits);
    assert!(search_hits.len() >= 8);

    // Check plan_launch_ref parity against plan_launch for all apps & modes.
    for i in 0..20usize {
        let raw_id = format!("org.cranos.app_{i:02}");
        let cid_app = CanonicalAppId::new(&raw_id).unwrap();
        for focus in [false, true] {
            let owned = catalog.plan_launch(&cid_app, focus);
            let borrowed = catalog.plan_launch_ref(&raw_id.to_ascii_uppercase(), focus);
            match (owned, borrowed) {
                (
                    Ok(LaunchPlan::ReuseFocusedWindow {
                        app_id: a,
                        window_id: w,
                        container_id: c,
                    }),
                    Ok(LaunchPlanRef::ReuseFocusedWindow {
                        app_id: ba,
                        window_id: bw,
                        container_id: bc,
                    }),
                ) => assert_eq!((&a, w, c), (ba, bw, bc)),
                (
                    Ok(LaunchPlan::SpawnNative {
                        app_id: a,
                        origin: o,
                        exec_spec: e,
                    }),
                    Ok(LaunchPlanRef::SpawnNative {
                        app_id: ba,
                        origin: bo,
                        exec_spec: be,
                    }),
                ) => assert_eq!((&a, o, e.as_str()), (ba, bo, be)),
                (
                    Ok(LaunchPlan::SpawnContainerAndApp {
                        app_id: a,
                        runtime: r,
                        prewarm: p,
                        placement: pl,
                        exclusive: ex,
                        teardown: t,
                    }),
                    Ok(LaunchPlanRef::SpawnContainerAndApp {
                        app_id: ba,
                        runtime: br,
                        prewarm: bp,
                        placement: bpl,
                        exclusive: bex,
                        teardown: bt,
                    }),
                ) => assert_eq!((&a, r, p, &pl, ex, t), (ba, br, bp, bpl, bex, bt)),
                (
                    Ok(LaunchPlan::AttachWindowToRunningContainer {
                        app_id: a,
                        runtime: r,
                        container_id: c,
                        group_id: g,
                    }),
                    Ok(LaunchPlanRef::AttachWindowToRunningContainer {
                        app_id: ba,
                        runtime: br,
                        container_id: bc,
                        group_id: bg,
                    }),
                ) => assert_eq!((&a, r, c, g.as_ref()), (ba, br, bc, bg)),
                (Err(ea), Err(eb)) => assert_eq!(ea, eb),
                _ => panic!("LaunchPlan mismatch"),
            }
        }
    }

    // Malformed / trimmed / whitespace ingestion preserves exact behavior + CRNCAT01 codec parity.
    let mut bad_batch = Vec::with_capacity(420);
    for n in 0..420usize {
        let mut inp = AppDescriptorInput {
            app_id: format!("bad:probe_{n}"),
            origin: AppOrigin::LinuxDesktopEntry,
            title: String::from("Safe"),
            version: None,
            exec_spec: String::from("/bin/safe"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        };
        match n % 4 {
            0 => inp.title = format!("Evil\u{202E}{n}"),
            1 => inp.exec_spec = format!("/apps/../../secret_{n}"),
            2 => inp.exec_spec = format!("/bin/run_{n}; id"),
            _ => inp.app_id = String::from("..bad..id"),
        }
        bad_batch.push(inp);
    }
    let bad_rep = catalog.ingest_discovered_apps(bad_batch);
    assert_eq!((bad_rep.accepted, bad_rep.rejected.len()), (0, 420));

    let mut body_scratch = String::new();
    let mut cat_encoded = String::new();
    catalog.encode_policy_into(&mut body_scratch, &mut cat_encoded);
    assert_eq!(cat_encoded, catalog.encode_policy());
    assert!(decode_policy_snapshot(&cat_encoded).is_ok());
    let mut restored = setup_catalog();
    assert_eq!(
        decode_or_default(&mut restored, &cat_encoded),
        CatalogRecoveryOutcome::Recovered
    );
    let mut tampered = cat_encoded.clone();
    tampered.replace_range(cat_encoded.len() - 3..cat_encoded.len() - 1, "XX");
    assert!(matches!(
        decode_or_default(&mut restored, &tampered),
        CatalogRecoveryOutcome::ResetToDefault { .. }
    ));

    // 3. Windows lifecycle parity checks.
    for (spec_in, expected_ref) in [
        (
            Some("  AuTo  "),
            UefiDiskSpecRef::LegacyWholeDisk { disk_spec: "AuTo" },
        ),
        (
            Some("disk:0, img.qcow2"),
            UefiDiskSpecRef::LegacyWholeDisk {
                disk_spec: "disk:0, img.qcow2",
            },
        ),
        (
            Some("nvme0"),
            UefiDiskSpecRef::LegacyWholeDisk { disk_spec: "nvme0" },
        ),
        (
            Some(" /win11/base.img "),
            UefiDiskSpecRef::ManagedImage {
                image_path: "/win11/base.img",
            },
        ),
    ] {
        assert_eq!(classify_uefi_disk_spec_ref(spec_in), expected_ref);
    }
    assert!(matches!(
        classify_uefi_disk_spec_with_mode(Some("  AuTo  "), true),
        ActiveWindowsBacking::LegacyWholeDisk { .. }
    ));
    assert!(matches!(
        classify_uefi_disk_spec_with_mode(Some("disk:0, img.qcow2"), true),
        ActiveWindowsBacking::LegacyWholeDisk { .. }
    ));
    assert!(matches!(
        classify_uefi_disk_spec_with_mode(Some(" /win11/base.img "), true),
        ActiveWindowsBacking::ManagedImage {
            agent_enabled: true,
            ..
        }
    ));

    let mut lbl_out = String::new();
    for raw_lbl in [
        "  My Cool App  ",
        "\x07\x1bVeryLongApplicationNameOverLimit",
        "   ",
        "Unicode \u{1F980} Name Longer Than Cap",
    ] {
        sanitize_host_label_into(raw_lbl, 15, "Windows", &mut lbl_out);
        assert_eq!(lbl_out, sanitize_host_label(raw_lbl, 15, "Windows"));
    }

    let u = TempDiskUsage {
        used_pages: 450_000,
        cap_pages: 524_288,
    };
    let mut u_buf = String::new();
    u.format_apps_usage_into(&mut u_buf);
    assert_eq!(u_buf, u.format_apps_usage());
    let warn = TempDiskWarning {
        overlay_id: TempDiskOverlayId(9),
        container_name: String::from("WinBox"),
        shared: true,
        usage: u,
        affected_apps: vec![
            String::from("Word"),
            String::from("Excel"),
            String::from("CAD"),
            String::from("Viewer"),
        ],
    };
    let mut s_buf = String::new();
    warn.summary_line_into(&mut s_buf);
    assert_eq!(s_buf, warn.summary_line());
    warn.scope_line_into(&mut s_buf);
    assert_eq!(s_buf, warn.scope_line());
    let _ = (MAX_BOOT_AUTOSTART_APPS, CatalogPolicyError::CatalogFull);
}

#[test]
fn zero_alloc_hotpath_10k_mount_catalog_winlife() {
    // 1. 10,000 mount authorization + policy encoding cycles = 0 heap allocations.
    let (broker, cid, file_portal, dir_portal) = setup_mount_broker();
    let mut scratch = MountPathScratch::with_capacity(128);
    let mut mount_policy_out = String::with_capacity(4096);
    broker.encode_policy_into(&mut mount_policy_out);

    // Warm up scratch buffers once before measuring steady state.
    let _ = broker.check_guest_path_borrowed(
        cid.as_str(),
        "/mnt/code/./sub/../sub/deep/file.rs",
        AccessOp::Write,
        2_000,
        Some("/repos/cranos/./sub/deep/file.rs"),
        &mut scratch,
    );
    let _ = broker.check_guest_path_borrowed(
        cid.as_str(),
        file_portal.as_str(),
        AccessOp::Read,
        2_000,
        None,
        &mut scratch,
    );

    let (m_calls, m_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let p = match i & 3 {
                0 => "/mnt/code/src/main.rs",
                1 => "/mnt/code/vendor/../src/mod.rs",
                2 => file_portal.as_str(),
                _ => dir_portal.as_str(),
            };
            let op = if (i & 3) == 3 {
                AccessOp::List
            } else {
                AccessOp::Read
            };
            let sym = if (i & 3) == 0 {
                Some("/repos/cranos/src/main.rs")
            } else {
                None
            };
            let res = broker
                .check_guest_path_borrowed(cid.as_str(), p, op, 2_000, sym, &mut scratch)
                .unwrap();
            acc = acc.wrapping_add(res.host_path.len() + res.guest_path.len());
            if i < 200 {
                broker.encode_policy_into(&mut mount_policy_out);
                acc = acc.wrapping_add(mount_policy_out.len());
            }
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (m_calls, m_bytes),
        (0, 0),
        "mount hotpath allocated {m_calls} times / {m_bytes} bytes"
    );

    // 2. 10,000 AppCatalog query, search, launch planning, and CRNCAT01 codec cycles = 0 heap allocations.
    let catalog = setup_catalog();
    let mut vis = Vec::with_capacity(32);
    let mut hits = Vec::with_capacity(32);
    let mut pinned = Vec::with_capacity(16);
    let mut autostart = Vec::with_capacity(16);
    let mut cat_body = String::with_capacity(2048);
    let mut cat_out = String::with_capacity(2048);
    catalog.encode_policy_into(&mut cat_body, &mut cat_out);

    let (c_calls, c_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let entry = catalog.find_entry("org.cranos.app_05").unwrap();
            let grp = catalog.group_by_str("DevBox").unwrap();
            let plan = catalog
                .plan_launch_ref("ORG.CRANOS.APP_05", (i & 1) == 0)
                .unwrap();
            catalog.launcher_visible_apps_into(&mut vis);
            catalog.search_apps_into("app tool", &mut hits);
            catalog.dock_pinned_apps_into(&mut pinned);
            catalog.boot_autostart_queue_into(&mut autostart);
            if i < 200 {
                catalog.encode_policy_into(&mut cat_body, &mut cat_out);
                acc = acc.wrapping_add(cat_out.len());
            }
            let plan_tag = match plan {
                LaunchPlanRef::AttachWindowToRunningContainer { .. }
                | LaunchPlanRef::SpawnContainerAndApp { .. } => 1,
                _ => 2,
            };
            acc = acc.wrapping_add(
                entry.descriptor.title.len()
                    + grp.max_concurrent_apps
                    + vis.len()
                    + hits.len()
                    + pinned.len()
                    + autostart.len()
                    + plan_tag,
            );
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (c_calls, c_bytes),
        (0, 0),
        "app_catalog hotpath allocated {c_calls} times / {c_bytes} bytes"
    );

    // 3. 10,000 win_lifecycle tracker, formatting, input routing, and reconnect cycles = 0 heap allocations.
    let mut tracker = TempDiskWarningTracker::new();
    let ov_id = TempDiskOverlayId(1);
    tracker.begin_overlay(
        TempDiskContainer {
            overlay_id: ov_id,
            container_name: String::from("Win11Work"),
            shared: true,
        },
        10_000,
    );
    let warn_usage = TempDiskUsage {
        used_pages: 8_500,
        cap_pages: 10_000,
    };
    let app_labels = ["Excel", "Word", "PowerPoint", "Visio"];
    // Warm up warning banner & scratch slots on first >=80% tick.
    tracker.update_usage_with(ov_id, warn_usage, || app_labels.iter().copied());
    let warn_snapshot = tracker.active_warning().unwrap();

    let mut str_a = String::with_capacity(128);
    let mut str_b = String::with_capacity(128);
    let mut ctrl = WindowsEnvController::new(EnvId(1));
    let s1 = SessionGen(1);
    ctrl.on_agent_connected(s1, AgentGen(1));
    ctrl.on_desktop_ready(s1, AgentGen(1), true);
    let proofs: Vec<(RunId, WindowContinuityProof)> = (1..=6u64)
        .map(|k| {
            let r = RunId(k);
            let p = WindowContinuityProof {
                hwnd: 0x1000 + k,
                pid: 2000 + k as u32,
                process_create_time_100ns: 50_000 + k,
                win_token_prop: 0xDEAD_0000 + k,
            };
            ctrl.map_window(r, s1, p);
            (r, p)
        })
        .collect();
    let first_wid = ctrl.windows()[0].host_id;
    // Warm up held-key buffer capacity once before steady-state measurement.
    let _ = ctrl.route_key(30, true, Some(first_wid));
    let _ = ctrl.route_key(30, false, Some(first_wid));

    let (w_calls, w_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let usage = TempDiskUsage {
                used_pages: 8_500 + (i % 100),
                cap_pages: 10_000,
            };
            let _ = tracker.update_usage_with(ov_id, usage, || app_labels.iter().copied());
            usage.format_apps_usage_into(&mut str_a);
            warn_snapshot.summary_line_into(&mut str_b);
            warn_snapshot.scope_line_into(&mut str_b);
            sanitize_host_label_into("  Contoso CAD Pro  ", 16, "Win", &mut str_b);
            let _ = ctrl.route_key(30, (i & 1) == 0, Some(first_wid));
            let disk_ref = classify_uefi_disk_spec_ref(Some("disk:0,nvme1"));
            let disk_tag = usize::from(matches!(disk_ref, UefiDiskSpecRef::LegacyWholeDisk { .. }));
            acc = acc.wrapping_add(str_a.len() + str_b.len() + proofs.len() + disk_tag);
        }
        assert_ne!(acc, 0);
    });
    assert_eq!(
        (w_calls, w_bytes),
        (0, 0),
        "win_lifecycle hotpath allocated {w_calls} times / {w_bytes} bytes"
    );
}

#[test]
#[ignore = "Paired --release benchmark; run explicitly with --ignored --nocapture"]
fn bench_mount_catalog_winlife_hotpaths() {
    use std::hint::black_box;
    use std::time::Instant;

    let (mut broker, cid, file_portal, dir_portal) = setup_mount_broker();
    let mut scratch = MountPathScratch::with_capacity(128);
    let _ = broker.check_guest_path_borrowed(
        cid.as_str(),
        file_portal.as_str(),
        AccessOp::Read,
        2_000,
        None,
        &mut scratch,
    );

    // 1. Mount authorization: owned+audit `authorize_guest_path` vs zero-alloc `check_guest_path_borrowed`.
    let n_mount = 200_000usize;
    let paths = [
        "/mnt/code/src/main.rs",
        "/mnt/code/./vendor/crate/lib.rs",
        file_portal.as_str(),
        dir_portal.as_str(),
    ];
    let mut msum = 0usize;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for i in 0..n_mount {
                    let r = broker
                        .authorize_guest_path(
                            &cid,
                            black_box(paths[i & 3]),
                            AccessOp::Read,
                            2_000,
                            None,
                        )
                        .unwrap();
                    msum ^= black_box(r.host_path.len());
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for i in 0..n_mount {
                    let r = broker
                        .check_guest_path_borrowed(
                            cid.as_str(),
                            black_box(paths[i & 3]),
                            AccessOp::Read,
                            2_000,
                            None,
                            &mut scratch,
                        )
                        .unwrap();
                    msum ^= black_box(r.host_path.len());
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "mount_authorize_200k[P{}]: owned={:.2} ns/iter vs borrowed_zero_alloc={:.2} ns/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_mount as f64,
            zero_ns as f64 / n_mount as f64,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(msum);

    // 2. AppCatalog lookup, launcher list, dock pins, autostart, and launch planning.
    let catalog = setup_catalog();
    let mut vis_buf = Vec::with_capacity(32);
    let mut pin_buf = Vec::with_capacity(16);
    let mut autostart_buf = Vec::with_capacity(16);
    let n_cat = 100_000usize;
    let mut csum = 0usize;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for i in 0..n_cat {
                    let id_dyn = CanonicalAppId::new(black_box("  ORG.CRANOS.APP_05 ")).unwrap();
                    let vis = catalog.launcher_visible_apps();
                    let pins = catalog.dock_pinned_apps();
                    let q = catalog.boot_autostart_queue();
                    let p = catalog.plan_launch(&id_dyn, (i & 1) == 0).unwrap();
                    csum ^= vis.len()
                        + pins.len()
                        + q.len()
                        + usize::from(matches!(p, LaunchPlan::SpawnNative { .. }));
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for i in 0..n_cat {
                    catalog.launcher_visible_apps_into(&mut vis_buf);
                    catalog.dock_pinned_apps_into(&mut pin_buf);
                    catalog.boot_autostart_queue_into(&mut autostart_buf);
                    let p = catalog
                        .plan_launch_ref(black_box("  ORG.CRANOS.APP_05 "), (i & 1) == 0)
                        .unwrap();
                    csum ^= vis_buf.len()
                        + pin_buf.len()
                        + autostart_buf.len()
                        + usize::from(matches!(p, LaunchPlanRef::SpawnNative { .. }));
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "catalog_query_and_plan_100k[P{}]: owned={:.2} ns/iter vs zero_alloc_into={:.2} ns/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_cat as f64,
            zero_ns as f64 / n_cat as f64,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(csum);

    // 3. Windows UI usage/label formatting + UEFI disk classification (owned allocs vs zero-alloc).
    let mut usage_buf = String::with_capacity(64);
    let mut label_buf = String::with_capacity(64);
    let n_win = 500_000usize;
    let mut wsum = 0usize;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for i in 0..n_win {
                    let u = TempDiskUsage {
                        used_pages: 8_500 + (i % 64),
                        cap_pages: 10_000,
                    };
                    let s = u.format_apps_usage();
                    let l = sanitize_host_label(black_box("  Contoso CAD Pro Suite  "), 16, "Win");
                    let d =
                        classify_uefi_disk_spec_with_mode(black_box(Some("disk:0,nvme1")), true);
                    wsum ^= black_box(
                        s.len()
                            + l.len()
                            + usize::from(matches!(
                                d,
                                ActiveWindowsBacking::LegacyWholeDisk { .. }
                            )),
                    );
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for i in 0..n_win {
                    let u = TempDiskUsage {
                        used_pages: 8_500 + (i % 64),
                        cap_pages: 10_000,
                    };
                    u.format_apps_usage_into(&mut usage_buf);
                    sanitize_host_label_into(
                        black_box("  Contoso CAD Pro Suite  "),
                        16,
                        "Win",
                        &mut label_buf,
                    );
                    let d = classify_uefi_disk_spec_ref(black_box(Some("disk:0,nvme1")));
                    wsum ^= black_box(
                        usage_buf.len()
                            + label_buf.len()
                            + usize::from(matches!(d, UefiDiskSpecRef::LegacyWholeDisk { .. })),
                    );
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "win_ui_fmt_and_classify_500k[P{}]: owned={:.2} ns/iter vs zero_alloc={:.2} ns/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_win as f64,
            zero_ns as f64 / n_win as f64,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    black_box(wsum);

    // 4. Policy persistence encoding (`encode_policy` vs zero-alloc `encode_policy_into`) + decode.
    let mut p_body = String::with_capacity(2048);
    let mut p_out = String::with_capacity(2048);
    let mut m_out = String::with_capacity(2048);
    catalog.encode_policy_into(&mut p_body, &mut p_out);
    broker.encode_policy_into(&mut m_out);
    let n_enc = 20_000usize;
    let mut ksum = 0usize;
    for pair in 0..2usize {
        let mut owned_ns = 0u128;
        let mut zero_ns = 0u128;
        for step in 0..2usize {
            let run_zero = (pair + step) % 2 == 1;
            let t = Instant::now();
            if !run_zero {
                for _ in 0..n_enc {
                    let cs = catalog.encode_policy();
                    let ms = broker.encode_policy();
                    ksum ^= black_box(cs.len() + ms.len());
                }
                owned_ns = t.elapsed().as_nanos();
            } else {
                for _ in 0..n_enc {
                    catalog.encode_policy_into(&mut p_body, &mut p_out);
                    broker.encode_policy_into(&mut m_out);
                    ksum ^= black_box(p_out.len() + m_out.len());
                }
                zero_ns = t.elapsed().as_nanos();
            }
        }
        println!(
            "policy_encode_20k[P{}]: owned={:.2} us/iter vs zero_alloc_into={:.2} us/iter ({:.2}x)",
            pair + 1,
            owned_ns as f64 / n_enc as f64 / 1000.0,
            zero_ns as f64 / n_enc as f64 / 1000.0,
            owned_ns as f64 / zero_ns as f64,
        );
    }
    let snap = decode_policy_snapshot(&p_out).unwrap();
    let mb = ContainerMountBroker::decode_policy(&m_out).unwrap();
    ksum ^= snap.overrides.len() + mb.next_portal_id() as usize;
    black_box(ksum);
}
