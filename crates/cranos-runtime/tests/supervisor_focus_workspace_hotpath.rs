use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::focus_contract::{
    AppCapabilities, FocusSnapshot, HostWindowId, KeyDownInput, KeyRecipientTracker,
    MenuClickToken, MenuOwnerId, ModalScope, NotificationClickResult, NotificationId, RunId,
    ShellFocusState, V2WindowEntry, WindowKind, build_v2_dock_tasks, build_v2_dock_tasks_into,
    capture_focused_owner_chain, capture_focused_owner_chain_into, is_last_window,
    purge_v2_session_windows, purge_v2_session_windows_into, put_windows_away,
    resolve_blocking_modal, resolve_v2_focus_after_sync, topmost_v2_window, window_group,
    window_group_into, window_of_session,
};
use cranos_runtime::service_supervisor::{
    DependencyEdge, RestartPolicy, ServiceId, ServiceSpec, ServiceState, ServiceSupervisor,
    ServiceTier, SupervisorAction, SupervisorPolicyOverlay, WatchdogConfig,
    canonical_cranos_services, run_selftest as supervisor_selftest,
};
use cranos_runtime::workspace_window_policy::{
    AppKeyHash, AppLayoutStore, DirectScanoutDecision, LogicalRect, MAX_REMEMBERED_APPS, MonitorId,
    MonitorWorkArea, SnapZone, WindowId, WindowLayer, WindowSpec, WorkAreaInsets, WorkspaceId,
    WorkspaceWindowPolicy, ZOrderEntry, run_selftest as workspace_selftest,
};

struct CountingAlloc;

std::thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|cnt| cnt.set(cnt.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs(f: impl FnOnce()) -> usize {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    f();
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn service_supervisor_hot_path_zero_allocs_and_parity() {
    let mut specs = canonical_cranos_services();
    // Exercise both dense LUT IDs (<=127) and sparse binary-searched IDs (>=128).
    specs.push(ServiceSpec {
        id: ServiceId(200),
        name: String::from("metrics-collector"),
        tier: ServiceTier::OnDemandHelper,
        enabled: true,
        dependencies: vec![
            DependencyEdge::hard(ServiceId(1)),
            DependencyEdge::soft(ServiceId(3)),
        ],
        watchdog: Some(WatchdogConfig {
            interval_ms: 1_000,
            max_missed_heartbeats: 3,
            startup_timeout_ms: 5_000,
        }),
        restart: RestartPolicy::default(),
    });
    specs.push(ServiceSpec {
        id: ServiceId(512),
        name: String::from("telemetry-relay"),
        tier: ServiceTier::OnDemandHelper,
        enabled: true,
        dependencies: vec![DependencyEdge::hard(ServiceId(200))],
        watchdog: Some(WatchdogConfig {
            interval_ms: 1_000,
            max_missed_heartbeats: 3,
            startup_timeout_ms: 5_000,
        }),
        restart: RestartPolicy::default(),
    });

    let mut sup = ServiceSupervisor::from_specs(&specs).unwrap();
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 64];

    // Bring all services through startup waves to Ready.
    let mut now = 100u64;
    for _ in 0..8 {
        let count = sup.tick_into(now, &mut actions);
        for &act in &actions[..count] {
            if let SupervisorAction::StartService { service_id } = act {
                sup.report_ready(service_id, now + 5).unwrap();
            }
        }
        now += 10;
    }
    assert_eq!(sup.state(ServiceId(200)), Some(ServiceState::Ready));
    assert_eq!(sup.state(ServiceId(512)), Some(ServiceState::Ready));

    let rep = supervisor_selftest();
    assert!(rep.passed);

    let mut status_buf = String::with_capacity(512);
    let mut policy_buf = Vec::with_capacity(1024);
    let mut shutdown_buf = Vec::with_capacity(specs.len());

    sup.status_json_into(2, Some(&rep), &mut status_buf);
    assert_eq!(status_buf, sup.status_json(2, Some(&rep)));

    sup.encode_policy_into(&mut policy_buf);
    assert_eq!(policy_buf, sup.encode_policy());
    let overlay = sup.export_policy_overlay();
    assert_eq!(policy_buf, overlay.encode());
    assert_eq!(
        SupervisorPolicyOverlay::decode(&policy_buf).unwrap(),
        overlay
    );

    sup.dag().compute_shutdown_order_into(&mut shutdown_buf);
    assert_eq!(shutdown_buf, sup.dag().compute_shutdown_order());

    let steady_allocs = measure_allocs(|| {
        for iter in 0..5_000u64 {
            let t = now + iter * 100;
            if iter % 5 == 0 {
                for spec in &specs {
                    sup.report_heartbeat(spec.id, t).unwrap();
                }
            }
            let _ = sup.tick_into(t, &mut actions);
            let _ = sup.state(ServiceId(512));
            let _ = sup.snapshot(ServiceId(200));
            sup.status_json_into(2, Some(&rep), &mut status_buf);
            sup.encode_policy_into(&mut policy_buf);
            sup.dag().compute_shutdown_order_into(&mut shutdown_buf);
        }
    });
    assert_eq!(steady_allocs, 0);

    // Put ServiceId(512) into BackoffWaiting before shutdown, proving shutdown cascade handles
    // BackoffWaiting -> Stopped immediately so ServiceId(200) stops on the exact same tick.
    let crash_actions = sup
        .report_crash(ServiceId(512), 137, now + 600_000, &mut actions)
        .unwrap();
    assert!(crash_actions >= 1);
    assert!(matches!(
        sup.state(ServiceId(512)),
        Some(ServiceState::BackoffWaiting { .. })
    ));

    sup.begin_shutdown();
    let shutdown_allocs = measure_allocs(|| {
        let count = sup.tick_into(now + 600_001, &mut actions);
        assert!(actions[..count].iter().any(|a| matches!(
            a,
            SupervisorAction::StopService {
                service_id: ServiceId(200),
                ..
            }
        )));
    });
    assert_eq!(shutdown_allocs, 0);
    assert_eq!(sup.state(ServiceId(512)), Some(ServiceState::Stopped));
}

fn mk_v2(
    ids: (u64, u64, u64, Option<u64>),
    kind: WindowKind,
    modal_scope: ModalScope,
    app_label: &str,
    title: &str,
    hidden: bool,
) -> V2WindowEntry {
    V2WindowEntry {
        host_id: HostWindowId(ids.0),
        session_id: ids.1,
        run_id: RunId(ids.2),
        parent_host_id: ids.3.map(HostWindowId),
        kind,
        modal_scope,
        app_label: String::from(app_label),
        title: String::from(title),
        hidden,
    }
}

#[test]
fn focus_contract_hot_path_zero_allocs_and_differential_parity() {
    let mut focus = ShellFocusState::new();
    focus.register_windowless_menu_owner("com.cranos.editor", MenuOwnerId(77));
    let r_native = focus.start_run(
        "com.cranos.editor",
        "CranEditor Main Document",
        1,
        false,
        AppCapabilities {
            can_new_window: true,
            can_reactivate: true,
        },
    );
    let r_guest = focus.start_run(
        "com.cranos.browser",
        "Guest Browser",
        1,
        true,
        AppCapabilities::default(),
    );
    let w_main = focus
        .map_window(
            r_native,
            0,
            WindowKind::Normal,
            ModalScope::None,
            false,
            true,
            None,
        )
        .unwrap();
    let w_modal = focus
        .map_window(
            r_native,
            0,
            WindowKind::Dialog,
            ModalScope::Window(w_main),
            false,
            true,
            Some(MenuOwnerId(78)),
        )
        .unwrap();
    let _w_guest = focus
        .map_window(
            r_guest,
            1,
            WindowKind::Normal,
            ModalScope::None,
            true,
            false,
            None,
        )
        .unwrap();
    focus.bind_notification(NotificationId(9), r_native);

    let token = MenuClickToken {
        owner: MenuOwnerId(78),
        focus_gen: focus.focus_gen(),
        menu_rev: 42,
    };
    let mut snap_buf = FocusSnapshot::default();
    focus.snapshot_into(42, &mut snap_buf);
    assert_eq!(snap_buf, focus.snapshot(42));
    assert_eq!(snap_buf.effective_target, Some(w_modal));

    let mut dock_buf = Vec::with_capacity(8);
    focus.dock_windows_for_app_into("com.cranos.editor", &mut dock_buf);
    assert_eq!(dock_buf, focus.dock_windows_for_app("com.cranos.editor"));

    let mut tracker = KeyRecipientTracker::new();
    let mut blur_buf = Vec::with_capacity(8);
    // Warm `tracker`'s held Vec once before measuring steady-state zero-alloc dispatch.
    let _ = tracker.on_key_down(
        KeyDownInput {
            key_code: 30,
            is_repeat: false,
            matches_host_global: false,
            one_shot_global: false,
            intercept_in_guest: false,
            matches_focused_menu_shortcut: false,
        },
        &snap_buf,
    );
    tracker.release_for_blur_into(w_modal, &mut blur_buf);
    assert_eq!(blur_buf.len(), 1);

    let shell_allocs = measure_allocs(|| {
        for i in 0..5_000u32 {
            focus.snapshot_into(42, &mut snap_buf);
            let cur_tok = MenuClickToken {
                owner: token.owner,
                focus_gen: focus.focus_gen(),
                menu_rev: 42,
            };
            assert!(focus.validate_menu_click(cur_tok, 42));
            let res = focus.click_notification(NotificationId(9));
            assert!(matches!(res, NotificationClickResult::ActivateRun { .. }));
            focus.dock_windows_for_app_into("com.cranos.editor", &mut dock_buf);
            let _ = tracker.on_key_down(
                KeyDownInput {
                    key_code: 30 + (i % 4),
                    is_repeat: false,
                    matches_host_global: false,
                    one_shot_global: false,
                    intercept_in_guest: false,
                    matches_focused_menu_shortcut: false,
                },
                &snap_buf,
            );
            tracker.release_for_blur_into(w_modal, &mut blur_buf);
        }
    });
    assert_eq!(shell_allocs, 0);

    // Build realistic multi-session v2 window stack with hidden entries, stacked run modals,
    // nested window modals, and UTF-8 / truncated dock label collisions ('abcd…' vs 'abcdef').
    let v2_windows = vec![
        mk_v2(
            (1, 10, 1, None),
            WindowKind::Normal,
            ModalScope::None,
            "AppA",
            "abcd…",
            false,
        ),
        mk_v2(
            (2, 10, 1, None),
            WindowKind::Normal,
            ModalScope::None,
            "AppA",
            "abcdef",
            false,
        ),
        mk_v2(
            (3, 10, 1, Some(1)),
            WindowKind::Dialog,
            ModalScope::Run(RunId(1)),
            "AppA",
            "RunModal1",
            false,
        ),
        mk_v2(
            (4, 10, 1, Some(3)),
            WindowKind::Dialog,
            ModalScope::Window(HostWindowId(3)),
            "AppA",
            "WinModal",
            false,
        ),
        mk_v2(
            (5, 10, 1, Some(1)),
            WindowKind::Dialog,
            ModalScope::Run(RunId(1)),
            "AppA",
            "RunModal2",
            true,
        ),
        mk_v2(
            (6, 20, 2, None),
            WindowKind::Normal,
            ModalScope::None,
            "Reader",
            "Spec",
            false,
        ),
        mk_v2(
            (7, 20, 2, Some(6)),
            WindowKind::Popup,
            ModalScope::None,
            "Reader",
            "Menu",
            false,
        ),
    ];

    let mut chain_buf = Vec::with_capacity(16);
    let mut group_buf = Vec::with_capacity(16);
    let mut purged_buf = Vec::with_capacity(16);
    let mut dock_tasks = Vec::with_capacity(16);

    // Warm once so caller-owned Vec/String buffers hold steady-state capacities.
    capture_focused_owner_chain_into(&v2_windows, Some(HostWindowId(4)), &mut chain_buf);
    window_group_into(&v2_windows, HostWindowId(4), &mut group_buf);
    let purge_res =
        purge_v2_session_windows_into(&v2_windows, Some(HostWindowId(4)), 10, &mut purged_buf);
    build_v2_dock_tasks_into(&v2_windows, Some(HostWindowId(4)), 5, &mut dock_tasks);

    // Differential parity against existing allocating APIs:
    assert_eq!(
        chain_buf,
        capture_focused_owner_chain(&v2_windows, Some(HostWindowId(4)))
    );
    assert_eq!(group_buf, window_group(&v2_windows, HostWindowId(4)));
    assert_eq!(
        (purged_buf.clone(), purge_res),
        purge_v2_session_windows(&v2_windows, Some(HostWindowId(4)), 10)
    );
    assert_eq!(
        dock_tasks,
        build_v2_dock_tasks(&v2_windows, Some(HostWindowId(4)), 5)
    );
    assert_eq!(dock_tasks.iter().filter(|t| t.collides).count(), 2);
    assert!(
        dock_tasks
            .iter()
            .any(|t| t.host_id == HostWindowId(1) && t.focused)
    );
    assert!(is_last_window(&v2_windows, HostWindowId(6)));

    let v2_allocs = measure_allocs(|| {
        for _ in 0..5_000 {
            let eff = resolve_blocking_modal(&v2_windows, HostWindowId(1));
            assert_eq!(eff, HostWindowId(4));
            let top = topmost_v2_window(&v2_windows);
            assert_eq!(top, Some(HostWindowId(6)));
            let next =
                resolve_v2_focus_after_sync(&v2_windows, Some(HostWindowId(6)), &chain_buf, &[]);
            assert_eq!(next, Some(HostWindowId(6)));
            assert_eq!(window_of_session(&v2_windows, 10), Some(HostWindowId(4)));
            capture_focused_owner_chain_into(&v2_windows, Some(HostWindowId(4)), &mut chain_buf);
            window_group_into(&v2_windows, HostWindowId(4), &mut group_buf);
            let p = purge_v2_session_windows_into(
                &v2_windows,
                Some(HostWindowId(4)),
                10,
                &mut purged_buf,
            );
            assert_eq!(p, Some(HostWindowId(6)));
            build_v2_dock_tasks_into(&v2_windows, Some(HostWindowId(4)), 5, &mut dock_tasks);
        }
    });
    assert_eq!(v2_allocs, 0);

    // Zero-alloc verification for `put_windows_away`:
    let mut win_items: Vec<(u64, bool, bool)> = Vec::with_capacity(16);
    let mut away_items: Vec<(u64, bool, bool)> = Vec::with_capacity(16);
    win_items.extend([(1, true, true), (2, false, true), (3, false, false)]);
    away_items.extend([(4, true, true), (5, false, true), (6, false, false)]);
    let away_allocs = measure_allocs(|| {
        let brought = put_windows_away(&mut win_items, &mut away_items, |x| x.1, |x| x.2);
        assert_eq!(brought, 1);
    });
    assert_eq!(away_allocs, 0);
    assert_eq!(win_items, vec![(1, true, true), (4, true, true)]);
    assert_eq!(away_items, vec![(5, false, true), (2, false, true)]);
}

#[test]
fn workspace_window_policy_hot_path_zero_allocs_and_parity() {
    let mut policy = WorkspaceWindowPolicy::new();
    let mon1 = MonitorWorkArea {
        id: MonitorId(1),
        bounds: LogicalRect::new(0, 0, 1920, 1080),
        scale_pct: 100,
        insets: WorkAreaInsets::default(),
        is_primary: true,
    };
    let mon2 = MonitorWorkArea {
        id: MonitorId(2),
        bounds: LogicalRect::new(1920, 0, 3840, 2160),
        scale_pct: 150,
        insets: WorkAreaInsets::default(),
        is_primary: false,
    };
    policy.add_or_reconnect_monitor(mon1).unwrap();
    policy.add_or_reconnect_monitor(mon2).unwrap();

    // Populate 64 windows spanning monitors, workspaces, layers, and fullscreen direct scanout.
    for i in 1..=64u64 {
        let mon = if i % 2 == 1 { mon1.id } else { mon2.id };
        let ws = WorkspaceId::new(((i - 1) % 3) as u8 + 1).unwrap();
        let (layer, snap, opaque) = match i {
            2 => (WindowLayer::NormalWindow, SnapZone::Fullscreen, true),
            60 => (WindowLayer::Background, SnapZone::Fullscreen, true),
            61 => (WindowLayer::SystemChrome, SnapZone::Floating, false),
            62 => (WindowLayer::LockScreenCover, SnapZone::Fullscreen, true),
            _ => (WindowLayer::NormalWindow, SnapZone::Floating, false),
        };
        policy
            .open_window(WindowSpec {
                window_id: WindowId(i),
                app_key_hash: AppKeyHash(1000 + i),
                monitor_id: Some(mon),
                workspace_id: Some(ws),
                layer,
                snap_zone: snap,
                floating_rect: LogicalRect::new(100, 100, 640, 480),
                min_size: (200, 120),
                max_size: None,
                opaque,
                focusable: layer != WindowLayer::Background && layer != WindowLayer::SystemChrome,
                use_remembered_layout: false,
            })
            .unwrap();
    }
    // Focus fullscreen opaque window 2 on monitor 2, occluded by sticky SystemChrome (61).
    policy.focus_window(WindowId(2)).unwrap();
    assert!(matches!(
        policy.direct_scanout_decision(mon2.id).unwrap(),
        DirectScanoutDecision::Denied(_)
    ));

    let rep = workspace_selftest();
    assert!(rep.ok);

    let mut zbuf = [ZOrderEntry::default(); 128];
    let mut json_buf = String::with_capacity(1024);
    let mut store_blob = Vec::with_capacity(6 * 1024);

    policy.status_json_into(1, Some(&rep), &mut json_buf);
    assert_eq!(json_buf, policy.status_json(1, Some(&rep)));

    policy.layout_store().encode_into(&mut store_blob).unwrap();
    assert_eq!(store_blob, policy.layout_store().encode().unwrap());

    let n = policy.compute_z_order_into(mon1.id, &mut zbuf).unwrap();
    assert!(n > 0);
    for w in 1..n {
        assert!(zbuf[w - 1].layer <= zbuf[w].layer);
    }

    // Exercise hot steady-state compositor frame + lookup + persistence encoding -> 0 allocs!
    let steady_allocs = measure_allocs(|| {
        for i in 0..5_000u64 {
            let mon = if i % 2 == 0 { mon1.id } else { mon2.id };
            let n_vis = policy.compute_z_order_into(mon, &mut zbuf).unwrap();
            assert!(n_vis > 0);
            let _ = policy.direct_scanout_decision(mon).unwrap();
            let _ = policy.focused_window_on(mon, WorkspaceId::ONE);
            let _ = policy.summary();
            let _ = policy.layout_store().lookup(AppKeyHash(1002));
            policy.status_json_into(1, Some(&rep), &mut json_buf);
            if i % 50 == 0 {
                policy.layout_store().encode_into(&mut store_blob).unwrap();
            }
        }
    });
    assert_eq!(steady_allocs, 0);

    // Also prove AppLayoutStore LRU eviction and sorted/unsorted decode parity over > MAX_REMEMBERED_APPS.
    let mut store = AppLayoutStore::new();
    for k in 1..=(MAX_REMEMBERED_APPS as u64 + 40) {
        let rev_hash = (MAX_REMEMBERED_APPS as u64 + 100) - k + 1;
        store.remember(
            AppKeyHash(rev_hash),
            MonitorId(1),
            WorkspaceId::ONE,
            SnapZone::LeftHalf,
            LogicalRect::new(0, 32, 960, 976),
        );
    }
    assert_eq!(store.len(), MAX_REMEMBERED_APPS);
    let encoded = store.encode().unwrap();
    let (decoded, ok) = AppLayoutStore::decode_or_default(&encoded);
    assert!(ok);
    assert_eq!(decoded, store);
}
