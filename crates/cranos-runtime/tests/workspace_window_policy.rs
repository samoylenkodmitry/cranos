use cranos_runtime::workspace_window_policy::{
    AppKeyHash, AppLayoutStore, DirectScanoutDecision, DirectScanoutDenied, LogicalRect,
    MAX_REMEMBERED_APPS, MonitorId, MonitorWorkArea, SnapZone, WORKSPACE_LAYOUT_MAGIC, WindowId,
    WindowLayer, WindowSpec, WorkAreaInsets, WorkspaceId, WorkspacePolicyError,
    WorkspaceWindowPolicy, ZOrderEntry, run_selftest,
};

fn laptop_edp() -> MonitorWorkArea {
    MonitorWorkArea {
        id: MonitorId(1),
        bounds: LogicalRect::new(0, 0, 1920, 1080),
        scale_pct: 100,
        insets: WorkAreaInsets {
            top_system_bar: 32,
            bottom_dock: 72,
            left_inset: 0,
            right_inset: 0,
        },
        is_primary: true,
    }
}

fn external_4k_hdmi() -> MonitorWorkArea {
    MonitorWorkArea {
        id: MonitorId(2),
        bounds: LogicalRect::new(1920, 0, 3840, 2160),
        scale_pct: 150,
        insets: WorkAreaInsets {
            top_system_bar: 40,
            bottom_dock: 80,
            left_inset: 8,
            right_inset: 8,
        },
        is_primary: false,
    }
}

#[test]
fn dual_monitor_tiling_snapping_quadrants_and_clamps_respect_work_area_insets() {
    let mut policy = WorkspaceWindowPolicy::new();
    let edp = laptop_edp();
    let hdmi = external_4k_hdmi();
    policy.add_or_reconnect_monitor(edp).unwrap();
    policy.add_or_reconnect_monitor(hdmi).unwrap();

    let edp_safe = edp.safe_work_area().unwrap();
    assert_eq!(edp_safe, LogicalRect::new(0, 32, 1920, 976));
    let hdmi_safe = hdmi.safe_work_area().unwrap();
    assert_eq!(hdmi_safe, LogicalRect::new(1928, 40, 3824, 2040));

    // Verify every non-fullscreen snap zone stays strictly inside safe work-area insets on both monitors.
    let zones = [
        SnapZone::LeftHalf,
        SnapZone::RightHalf,
        SnapZone::TopLeft,
        SnapZone::TopRight,
        SnapZone::BottomLeft,
        SnapZone::BottomRight,
        SnapZone::Maximized,
        SnapZone::PictureInPicture,
        SnapZone::Floating,
    ];
    let mut next_wid = 1u64;
    for (mon, safe) in [(edp, edp_safe), (hdmi, hdmi_safe)] {
        let mut rects = Vec::new();
        for zone in zones {
            let p = policy
                .open_window(WindowSpec {
                    window_id: WindowId(next_wid),
                    app_key_hash: AppKeyHash::new(1000 + next_wid).unwrap(),
                    monitor_id: Some(mon.id),
                    workspace_id: Some(WorkspaceId::ONE),
                    layer: WindowLayer::NormalWindow,
                    snap_zone: zone,
                    // Intentionally off-screen negative coordinates & oversized bounds to prove clamping!
                    floating_rect: LogicalRect::new(-9999, -500, 9000, 5000),
                    min_size: (320, 240),
                    max_size: Some((1400, 900)),
                    opaque: true,
                    focusable: true,
                    use_remembered_layout: false,
                })
                .unwrap();
            next_wid += 1;
            assert!(
                safe.contains_rect(p.rect),
                "zone {zone:?} on monitor {:?} escaped safe area {:?}: got {:?}",
                mon.id,
                safe,
                p.rect
            );
            assert!(p.rect.y >= safe.y, "titlebar overlapped top system bar");
            assert!(
                p.rect.bottom() <= safe.bottom(),
                "window overlapped bottom dock"
            );
            rects.push((zone, p.rect));
        }

        // LeftHalf + RightHalf partition the safe work area pixel-tight without overlap.
        let left = rects[0].1;
        let right = rects[1].1;
        assert_eq!(left.right(), right.x as i64);
        assert_eq!(left.width + right.width, safe.width);
        assert!(!left.intersects(right));

        // Four quadrants partition safe work area cleanly without overlap.
        let tl = rects[2].1;
        let tr = rects[3].1;
        let bl = rects[4].1;
        let br = rects[5].1;
        assert!(
            !tl.intersects(tr) && !tl.intersects(bl) && !tr.intersects(br) && !bl.intersects(br)
        );
        assert_eq!(tl.width + tr.width, safe.width);
        assert_eq!(tl.height + bl.height, safe.height);
    }

    // Fullscreen spans full monitor bounds (covering system bar & dock).
    let fs = policy
        .open_window(WindowSpec {
            window_id: WindowId(next_wid),
            app_key_hash: AppKeyHash::from_app_id("fs-player"),
            monitor_id: Some(hdmi.id),
            workspace_id: Some(WorkspaceId::new(2).unwrap()),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Fullscreen,
            floating_rect: LogicalRect::new(2000, 100, 1280, 720),
            min_size: (640, 480),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .unwrap();
    assert_eq!(fs.rect, hdmi.bounds);
}

#[test]
fn z_order_security_layers_lock_screen_dominance_and_direct_scanout_policy() {
    let mut policy = WorkspaceWindowPolicy::new();
    let hdmi = external_4k_hdmi();
    policy.add_or_reconnect_monitor(hdmi).unwrap();

    // Open surfaces across every layer in scrambled order.
    let layers = [
        (
            WindowId(10),
            WindowLayer::Background,
            SnapZone::Fullscreen,
            true,
            false,
        ),
        (
            WindowId(11),
            WindowLayer::BottomWidget,
            SnapZone::Floating,
            false,
            false,
        ),
        (
            WindowId(12),
            WindowLayer::NormalWindow,
            SnapZone::Fullscreen,
            true,
            true,
        ),
        (
            WindowId(13),
            WindowLayer::AlwaysOnTop,
            SnapZone::PictureInPicture,
            false,
            true,
        ),
        (
            WindowId(14),
            WindowLayer::LockScreenCover,
            SnapZone::Fullscreen,
            true,
            true,
        ),
    ];
    for (wid, layer, snap, opaque, focusable) in layers {
        policy
            .open_window(WindowSpec {
                window_id: wid,
                app_key_hash: AppKeyHash::new(wid.0).unwrap(),
                monitor_id: Some(hdmi.id),
                workspace_id: Some(WorkspaceId::ONE),
                layer,
                snap_zone: snap,
                floating_rect: LogicalRect::new(2100, 120, 600, 400),
                min_size: (240, 160),
                max_size: None,
                opaque,
                focusable,
                use_remembered_layout: false,
            })
            .unwrap();
    }

    // Focus the opaque fullscreen normal window (`WindowId(12)`) and verify direct scanout is eligible
    // while no PopupMenu / SystemChrome / FullscreenOverlay / LockScreenCover is active!
    // First minimize AlwaysOnTop (which doesn't occlude direct scanout layers, but keep focus on WindowId(12)):
    policy.set_minimized(WindowId(13), true).unwrap();
    policy.focus_window(WindowId(12)).unwrap();
    assert_eq!(
        policy.direct_scanout_decision(hdmi.id).unwrap(),
        DirectScanoutDecision::Eligible {
            monitor_id: hdmi.id,
            window_id: WindowId(12),
            bypass_backdrop_blur: true,
        }
    );

    // Zero-allocation z-order computation into reusable stack buffer marks WindowId(12) direct_scanout=true.
    let mut zbuf = [ZOrderEntry::default(); 16];
    let n = policy.compute_z_order_into(hdmi.id, &mut zbuf).unwrap();
    assert_eq!(n, 3); // Background, BottomWidget, NormalWindow (LockScreenCover hidden while unlocked)
    assert_eq!(zbuf[0].layer, WindowLayer::Background);
    assert_eq!(zbuf[1].layer, WindowLayer::BottomWidget);
    assert_eq!(zbuf[2].window_id, WindowId(12));
    assert!(zbuf[2].direct_scanout);

    // Undersized output buffer fails closed with exact needed count.
    assert_eq!(
        policy.compute_z_order_into(hdmi.id, &mut zbuf[..2]),
        Err(WorkspacePolicyError::OutputBufferTooSmall {
            needed: 3,
            available: 2,
        })
    );

    // Opening a PopupMenu denies direct scanout cleanly!
    policy
        .open_window(WindowSpec {
            window_id: WindowId(15),
            app_key_hash: AppKeyHash::from_app_id("context-menu"),
            monitor_id: Some(hdmi.id),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::PopupMenu,
            snap_zone: SnapZone::Floating,
            floating_rect: LogicalRect::new(2200, 200, 240, 200),
            min_size: (200, 120),
            max_size: None,
            opaque: false,
            focusable: false,
            use_remembered_layout: false,
        })
        .unwrap();
    assert_eq!(
        policy.direct_scanout_decision(hdmi.id).unwrap(),
        DirectScanoutDecision::Denied(DirectScanoutDenied::OccludedByLayer(WindowLayer::PopupMenu))
    );
    policy.close_window(WindowId(15)).unwrap();

    // Translucent fullscreen window is denied direct scanout (must use Liquid Glass compositor).
    policy
        .open_window(WindowSpec {
            window_id: WindowId(16),
            app_key_hash: AppKeyHash::from_app_id("glass-fullscreen"),
            monitor_id: Some(hdmi.id),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Fullscreen,
            floating_rect: hdmi.bounds,
            min_size: (320, 240),
            max_size: None,
            opaque: false,
            focusable: true,
            use_remembered_layout: false,
        })
        .unwrap();
    assert_eq!(
        policy.direct_scanout_decision(hdmi.id).unwrap(),
        DirectScanoutDecision::Denied(DirectScanoutDenied::SurfaceNotOpaque)
    );
    policy.close_window(WindowId(16)).unwrap();

    // Activate lock screen: LockScreenCover unconditionally dominates z-order, blocks raising
    // normal/fullscreen windows, and forcibly denies direct scanout!
    policy.set_lock_screen_active(true);
    assert_eq!(
        policy.direct_scanout_decision(hdmi.id).unwrap(),
        DirectScanoutDecision::Denied(DirectScanoutDenied::LockScreenActive)
    );
    assert_eq!(
        policy.focus_window(WindowId(12)),
        Err(WorkspacePolicyError::BlockedByLockScreen)
    );
    assert_eq!(
        policy.focused_window_on(hdmi.id, WorkspaceId::ONE),
        Some(WindowId(14))
    );
    let n_locked = policy.compute_z_order_into(hdmi.id, &mut zbuf).unwrap();
    assert_eq!(zbuf[n_locked - 1].layer, WindowLayer::LockScreenCover);
    assert_eq!(zbuf[n_locked - 1].window_id, WindowId(14));
    for entry in &zbuf[..n_locked] {
        assert!(!entry.direct_scanout);
    }
    for pair in zbuf[..n_locked].windows(2) {
        assert!(pair[0].layer <= pair[1].layer);
    }
}

#[test]
fn monitor_hotplug_unplug_rescues_all_windows_and_reconnect_restores_placement() {
    let mut policy = WorkspaceWindowPolicy::new();
    let edp = laptop_edp();
    let hdmi = external_4k_hdmi();
    policy.add_or_reconnect_monitor(edp).unwrap();
    policy.add_or_reconnect_monitor(hdmi).unwrap();

    // Place 4 windows on the external 4K HDMI monitor across workspaces & snap zones.
    let specs = [
        (
            WindowId(1),
            WorkspaceId::ONE,
            SnapZone::LeftHalf,
            LogicalRect::new(2000, 100, 1600, 1200),
        ),
        (
            WindowId(2),
            WorkspaceId::ONE,
            SnapZone::Floating,
            LogicalRect::new(4200, 1400, 1200, 800),
        ),
        (
            WindowId(3),
            WorkspaceId::new(2).unwrap(),
            SnapZone::BottomRight,
            LogicalRect::new(2500, 600, 1000, 700),
        ),
        (
            WindowId(4),
            WorkspaceId::ONE,
            SnapZone::PictureInPicture,
            LogicalRect::new(5000, 1800, 480, 270),
        ),
    ];
    for (wid, ws, snap, rect) in specs {
        policy
            .open_window(WindowSpec {
                window_id: wid,
                app_key_hash: AppKeyHash::new(500 + wid.0).unwrap(),
                monitor_id: Some(hdmi.id),
                workspace_id: Some(ws),
                layer: WindowLayer::NormalWindow,
                snap_zone: snap,
                floating_rect: rect,
                min_size: (240, 160),
                max_size: None,
                opaque: true,
                focusable: true,
                use_remembered_layout: false,
            })
            .unwrap();
    }

    // Cannot unplug the last remaining monitor (verify error after unplugging HDMI).
    let mig = policy.unplug_monitor(hdmi.id).unwrap();
    assert_eq!(mig.unplugged_monitor, hdmi.id);
    assert_eq!(mig.target_monitor, edp.id);
    assert_eq!(mig.rescued_windows, 4);
    assert_eq!(
        policy.unplug_monitor(edp.id),
        Err(WorkspacePolicyError::CannotRemoveLastMonitor)
    );

    // Every single rescued window is now on primary eDP and 100% inside eDP's safe work area
    // (zero off-screen stranded windows!), while remembering `preferred_monitor_id == hdmi.id`.
    let edp_safe = edp.safe_work_area().unwrap();
    for (wid, ws, snap, _) in specs {
        let win = policy.window(wid).unwrap();
        assert_eq!(win.monitor_id, edp.id);
        assert_eq!(win.preferred_monitor_id, hdmi.id);
        assert_eq!(win.workspace_id, ws);
        assert_eq!(win.snap_zone, snap);
        assert!(
            edp_safe.contains_rect(win.rect),
            "rescued window {wid:?} stranded outside eDP safe work area: {:?}",
            win.rect
        );
    }

    // Reconnect the 4K HDMI monitor -> all 4 rescued windows deterministically restore back!
    let attach = policy.add_or_reconnect_monitor(hdmi).unwrap();
    assert_eq!(attach.monitor_id, hdmi.id);
    assert_eq!(attach.restored_windows, 4);

    let hdmi_safe = hdmi.safe_work_area().unwrap();
    for (wid, _, _, _) in specs {
        let win = policy.window(wid).unwrap();
        assert_eq!(win.monitor_id, hdmi.id);
        assert!(hdmi_safe.contains_rect(win.rect));
    }

    let summary = policy.summary();
    assert_eq!(summary.total_hotplug_rescues, 4);
    assert_eq!(summary.total_hotplug_restores, 4);
}

#[test]
fn workspace_mru_focus_and_crnwsp01_persistence_across_hundred_cycles() {
    let mut policy = WorkspaceWindowPolicy::new();
    let edp = laptop_edp();
    let hdmi = external_4k_hdmi();
    policy.add_or_reconnect_monitor(edp).unwrap();
    policy.add_or_reconnect_monitor(hdmi).unwrap();

    let ws1 = WorkspaceId::new(1).unwrap();
    let ws2 = WorkspaceId::new(2).unwrap();
    let ws3 = WorkspaceId::new(3).unwrap();
    assert_eq!(
        WorkspaceId::new(0),
        Err(WorkspacePolicyError::InvalidWorkspace(0))
    );
    assert_eq!(
        WorkspaceId::new(10),
        Err(WorkspacePolicyError::InvalidWorkspace(10))
    );

    // Run 120 open/focus/minimize/switch/close cycles across workspaces 1..=3.
    let mut next_wid = 1u64;
    for cycle in 0..120u64 {
        let ws = WorkspaceId::new(((cycle % 3) + 1) as u8).unwrap();
        let w_a = WindowId(next_wid);
        let w_b = WindowId(next_wid + 1);
        let w_c = WindowId(next_wid + 2);
        next_wid += 3;

        for (wid, snap) in [
            (w_a, SnapZone::LeftHalf),
            (w_b, SnapZone::RightHalf),
            (w_c, SnapZone::Floating),
        ] {
            policy
                .open_window(WindowSpec {
                    window_id: wid,
                    app_key_hash: AppKeyHash::new(2000 + wid.0).unwrap(),
                    monitor_id: Some(edp.id),
                    workspace_id: Some(ws),
                    layer: WindowLayer::NormalWindow,
                    snap_zone: snap,
                    floating_rect: LogicalRect::new(100, 100, 700, 500),
                    min_size: (240, 160),
                    max_size: None,
                    opaque: true,
                    focusable: true,
                    use_remembered_layout: false,
                })
                .unwrap();
        }
        // Focus order: w_a -> w_c -> w_b (MRU stack: [w_b, w_c, w_a]).
        policy.focus_window(w_a).unwrap();
        policy.focus_window(w_c).unwrap();
        policy.focus_window(w_b).unwrap();
        assert_eq!(policy.switch_workspace(edp.id, ws).unwrap(), Some(w_b));

        // Switch away to another workspace and back -> w_b is restored!
        let other_ws = if ws == ws1 { ws2 } else { ws1 };
        let _ = policy.switch_workspace(edp.id, other_ws).unwrap();
        assert_eq!(policy.switch_workspace(edp.id, ws).unwrap(), Some(w_b));

        // Minimizing w_b promotes w_c; closing w_c promotes w_a; closing w_a & w_b leaves None!
        assert_eq!(policy.set_minimized(w_b, true).unwrap(), Some(w_c));
        assert_eq!(policy.close_window(w_c).unwrap(), Some(w_a));
        assert_eq!(policy.close_window(w_a).unwrap(), None);
        assert_eq!(policy.close_window(w_b).unwrap(), None);
    }
    assert_eq!(policy.summary().window_count, 0);
    // Bounded layout store caps at MAX_REMEMBERED_APPS even after 360 distinct app keys.
    assert_eq!(policy.layout_store().len(), MAX_REMEMBERED_APPS);

    // Remember a specific app on HDMI workspace 3 RightHalf, persist CRNWSP01, and restore after restart!
    let ide_app = AppKeyHash::from_app_id("cranos-ide");
    let ide_win = policy
        .open_window(WindowSpec {
            window_id: WindowId(99_001),
            app_key_hash: ide_app,
            monitor_id: Some(edp.id),
            workspace_id: Some(ws1),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Floating,
            floating_rect: LogicalRect::new(120, 120, 900, 600),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .unwrap();
    policy
        .move_window_to(ide_win.window_id, hdmi.id, ws3)
        .unwrap();
    policy
        .set_window_snap(ide_win.window_id, SnapZone::RightHalf, None)
        .unwrap();
    policy.close_window(ide_win.window_id).unwrap();

    let encoded = policy.layout_store().encode().unwrap();
    assert_eq!(&encoded[0..8], WORKSPACE_LAYOUT_MAGIC);

    // Bit-flip tamper detection falls back cleanly via decode_or_default.
    let mut tampered = encoded.clone();
    tampered[24] ^= 0x80;
    assert_eq!(
        AppLayoutStore::decode(&tampered),
        Err(WorkspacePolicyError::CorruptLayoutStore("CRC32 mismatch"))
    );
    let (fallback, valid) = AppLayoutStore::decode_or_default(&tampered);
    assert!(!valid);
    assert!(fallback.is_empty());

    // Fresh policy instance after restart loads CRNWSP01 and restores exact monitor/workspace/snap!
    let mut restarted = WorkspaceWindowPolicy::new();
    restarted.add_or_reconnect_monitor(edp).unwrap();
    restarted.add_or_reconnect_monitor(hdmi).unwrap();
    assert!(restarted.load_layout_store_bytes(&encoded));
    let reopened = restarted
        .open_window(WindowSpec {
            window_id: WindowId(1),
            app_key_hash: ide_app,
            monitor_id: None,
            workspace_id: None,
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::Floating,
            floating_rect: LogicalRect::new(0, 0, 500, 400),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: true,
        })
        .unwrap();
    assert_eq!(reopened.monitor_id, hdmi.id);
    assert_eq!(reopened.workspace_id, ws3);
    assert_eq!(reopened.snap_zone, SnapZone::RightHalf);

    // Built-in deterministic selftest passes all 5 checks and produces clean JSON.
    let selftest = run_selftest();
    assert!(selftest.ok, "selftest error: {:?}", selftest.error);
    assert_eq!(selftest.checks_passed, 5);
    let status = restarted.status_json(1, Some(&selftest));
    assert!(status.contains("\"ok\":true"));
    assert!(status.contains("\"format_magic\":\"CRNWSP01\""));
    assert!(status.contains("\"monitor_count\":2"));
    assert!(status.contains("\"z_order_security_verified\":true"));
}
