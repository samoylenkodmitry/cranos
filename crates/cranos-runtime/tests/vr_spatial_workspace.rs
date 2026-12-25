use cranos_runtime::vr_spatial_workspace::{
    ControllerHand, ControllerRay, DEFAULT_ARC_RADIUS_M, DualControllerArbiter, EyeHeightProfile,
    HostTransport, MAX_EYE_HEIGHT_M, MIN_EYE_HEIGHT_M, PanelSource, SEATED_EYE_HEIGHT_M,
    STANDING_EYE_HEIGHT_M, SavedPanelLayout, SpatialPose, SpatialQuat, SpatialVec3,
    VrSpatialWorkspace, WorkspaceError, curved_arc_pose, decode_layout, encode_layout,
};

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

fn ray_toward(origin: SpatialVec3, target: SpatialVec3) -> ControllerRay {
    ControllerRay {
        tracked: true,
        origin,
        direction: target - origin,
        ..ControllerRay::default()
    }
}

#[test]
fn multi_host_wifi_and_usb_workspace_eye_height_non_overlap_and_selective_disconnect() {
    // Reject floor-level, ceiling, or non-finite eye heights fail-closed.
    assert!(matches!(
        VrSpatialWorkspace::new(EyeHeightProfile::Custom(0.0)),
        Err(WorkspaceError::InvalidEyeHeight(_))
    ));
    assert!(matches!(
        VrSpatialWorkspace::new(EyeHeightProfile::Custom(MIN_EYE_HEIGHT_M - 0.05)),
        Err(WorkspaceError::InvalidEyeHeight(_))
    ));
    assert!(matches!(
        VrSpatialWorkspace::new(EyeHeightProfile::Custom(MAX_EYE_HEIGHT_M + 0.1)),
        Err(WorkspaceError::InvalidEyeHeight(_))
    ));
    assert!(matches!(
        VrSpatialWorkspace::new(EyeHeightProfile::Custom(f32::NAN)),
        Err(WorkspaceError::InvalidEyeHeight(_))
    ));

    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Standing).unwrap();
    assert!(approx_eq(ws.eye_height_m(), STANDING_EYE_HEIGHT_M, 1e-4));

    // Register CranOS over Wi-Fi + macOS over USB simultaneously in one workspace.
    let wifi_host = ws
        .register_host(
            "cranos-wifi",
            "CranOS Desktop",
            HostTransport::WifiLan,
            [2560, 1440],
        )
        .unwrap();
    let usb_host = ws
        .register_host(
            "macos-usb",
            "macOS Workstation",
            HostTransport::UsbDirect,
            [2560, 1600],
        )
        .unwrap();
    assert_ne!(wifi_host, usb_host);

    // Lift individual CranOS/container windows alongside both full desktop panels.
    let w_editor = ws
        .lift_window(
            wifi_host,
            101,
            Some(String::from("work-sandbox")),
            "Editor Window",
            [1280, 900],
        )
        .unwrap();
    let w_browser = ws
        .lift_window(
            wifi_host,
            102,
            Some(String::from("web-sandbox")),
            "Browser Window",
            [1400, 960],
        )
        .unwrap();
    assert_eq!(ws.panels().len(), 4);

    // Duplicate window lift rejected cleanly.
    assert_eq!(
        ws.lift_window(
            wifi_host,
            101,
            Some(String::from("work-sandbox")),
            "Editor Window",
            [1280, 900],
        ),
        Err(WorkspaceError::AlreadyLifted(w_editor))
    );

    // Verify every panel sits comfortably at standing eye height (never floor-level) and pairs do
    // not overlap horizontally in 3D space.
    for p in ws.panels() {
        assert!(p.pose.position.y >= MIN_EYE_HEIGHT_M);
        assert!(approx_eq(p.pose.position.y, STANDING_EYE_HEIGHT_M, 0.7));
    }
    for (i, a) in ws.panels().iter().enumerate() {
        for b in &ws.panels()[i + 1..] {
            let center_dist = (a.pose.position - b.pose.position).length();
            let min_clear = 0.5 * (a.physical_size_m[0] + b.physical_size_m[0]) * 0.70;
            assert!(
                center_dist >= min_clear,
                "panels '{}' and '{}' overlap: dist={center_dist:.3} min_clear={min_clear:.3}",
                a.title,
                b.title
            );
        }
    }

    // Adjusting eye height to Seated shifts all panels cleanly without floor collapse.
    ws.set_eye_height(EyeHeightProfile::Seated).unwrap();
    assert!(approx_eq(ws.eye_height_m(), SEATED_EYE_HEIGHT_M, 1e-4));
    assert!(ws.panel(w_browser).unwrap().pose.position.y >= MIN_EYE_HEIGHT_M);

    // Disconnect ONLY the USB host: USB desktop vanishes cleanly while Wi-Fi desktop + lifted
    // windows stay live and focused cleanly.
    let removed = ws.on_host_disconnected(usb_host);
    assert_eq!(removed, 1);
    assert_eq!(ws.panels().len(), 3);
    assert!(ws.panels().iter().all(|p| p.host_id == wifi_host));
    assert!(!ws.host(usb_host).unwrap().connected);

    // Dock one lifted window cleanly.
    ws.dock_panel(w_editor).unwrap();
    assert_eq!(ws.panels().len(), 2);
    assert!(ws.panel(w_editor).is_none());
}

#[test]
fn dual_controller_arbitration_eliminates_fighting_and_fixes_single_hand_clicks() {
    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Seated).unwrap();
    let host_a = ws
        .register_host("host-a", "Host A", HostTransport::WifiLan, [1920, 1080])
        .unwrap();
    let host_b = ws
        .register_host("host-b", "Host B", HostTransport::UsbDirect, [1920, 1080])
        .unwrap();

    // Place Host A straight ahead flat at (0, 1.2, -2.0) and Host B to the right curved at angle.
    let panel_a = ws
        .panels()
        .iter()
        .find(|p| p.host_id == host_a && matches!(p.source, PanelSource::HostDesktop))
        .unwrap()
        .id;
    let panel_b = ws
        .panels()
        .iter()
        .find(|p| p.host_id == host_b && matches!(p.source, PanelSource::HostDesktop))
        .unwrap()
        .id;
    ws.reposition_panel(
        panel_a,
        SpatialPose {
            position: SpatialVec3::new(0.0, SEATED_EYE_HEIGHT_M, -DEFAULT_ARC_RADIUS_M),
            orientation: SpatialQuat::IDENTITY,
            scale: 1.0,
            curvature_rad: 0.0,
        },
    )
    .unwrap();
    ws.reposition_panel(
        panel_b,
        curved_arc_pose(0.9, DEFAULT_ARC_RADIUS_M, SEATED_EYE_HEIGHT_M, 0.0, 0.4),
    )
    .unwrap();

    let center_a = ws.panel(panel_a).unwrap().pose.position;
    let center_b = ws.panel(panel_b).unwrap().pose.position;
    let mut arbiter = DualControllerArbiter::new(ControllerHand::Right);

    // 1. Single-hand click: Right is UNTRACKED, Left aims directly at Panel A center and clicks!
    // Must succeed immediately on the very first frame without waiting or requiring Right.
    let untracked = ControllerRay::default();
    let mut left_a_click = ray_toward(SpatialVec3::new(-0.2, 1.2, -0.3), center_a);
    left_a_click.primary_click = true;
    let out1 = arbiter.update(&mut ws, &left_a_click, &untracked);
    assert_eq!(out1.active_hand, ControllerHand::Left);
    let ev1 = out1.event.expect("single-hand left click must hit Panel A");
    assert_eq!(ev1.host_id, host_a);
    assert_eq!(ev1.panel_id, panel_a);
    assert_eq!(ev1.hand, ControllerHand::Left);
    assert_eq!(ev1.buttons, 1);
    assert!(approx_eq(ev1.u, 0.5, 0.02));
    assert!(approx_eq(ev1.v, 0.5, 0.02));

    // Verify UV corners on flat Panel A (1.50m wide x 0.84375m tall at z=-2.0).
    let half_w = 0.5 * ws.panel(panel_a).unwrap().physical_size_m[0];
    let half_h = 0.5 * ws.panel(panel_a).unwrap().physical_size_m[1];
    let top_left_world =
        SpatialVec3::new(-half_w + 0.02, SEATED_EYE_HEIGHT_M + half_h - 0.02, -2.0);
    let left_tl = ray_toward(
        SpatialVec3::new(0.0, SEATED_EYE_HEIGHT_M, -0.2),
        top_left_world,
    );
    let out_tl = arbiter.update(&mut ws, &left_tl, &untracked);
    let ev_tl = out_tl.event.unwrap();
    assert!(
        ev_tl.u < 0.05 && ev_tl.v < 0.05,
        "expected top-left UV, got ({}, {})",
        ev_tl.u,
        ev_tl.v
    );

    // 2. Simultaneous two-hand pointing: Left stays on Panel A, Right enters pointing at curved Panel B.
    // Left MUST retain pointer lock across many frames with ZERO cursor oscillation!
    let left_hover = ray_toward(SpatialVec3::new(-0.2, 1.2, -0.3), center_a);
    let right_hover_b = ray_toward(SpatialVec3::new(0.2, 1.2, -0.3), center_b);
    for step in 0..50 {
        let mut right_jitter = right_hover_b;
        right_jitter.direction.y += ((step % 5) as f32 - 2.0) * 0.01;
        let out = arbiter.update(&mut ws, &left_hover, &right_jitter);
        assert_eq!(out.active_hand, ControllerHand::Left);
        assert_eq!(out.hovered_panel, Some((host_a, panel_a)));
        assert_eq!(out.release, None);
    }

    // 3. Right controller initiates explicit trigger click -> cleanly transfers ownership to Right,
    // emits leave/release for Panel A, and routes click UV (0.5, 0.5) strictly to Panel B (Host B)!
    let mut right_click_b = right_hover_b;
    right_click_b.trigger_pressed = true;
    let out_swap = arbiter.update(&mut ws, &left_hover, &right_click_b);
    assert_eq!(out_swap.active_hand, ControllerHand::Right);
    assert_eq!(
        out_swap.release.map(|r| (r.host_id, r.panel_id)),
        Some((host_a, panel_a))
    );
    let ev_b = out_swap.event.unwrap();
    assert_eq!(ev_b.host_id, host_b);
    assert_eq!(ev_b.panel_id, panel_b);
    assert_eq!(ev_b.hand, ControllerHand::Right);
    assert_eq!(ev_b.buttons, 1);
    assert!(approx_eq(ev_b.u, 0.5, 0.02));
    assert!(approx_eq(ev_b.v, 0.5, 0.02));

    // 4. Right pointing while Left drops off-panel, then Right grip-drags Panel B smoothly!
    let off_panel = ray_toward(
        SpatialVec3::new(-0.2, 1.2, -0.3),
        SpatialVec3::new(0.0, 8.0, 1.0),
    );
    let mut right_grip = right_hover_b;
    right_grip.grip_pressed = true;
    let out_grab = arbiter.update(&mut ws, &off_panel, &right_grip);
    assert_eq!(out_grab.grabbed_panel, Some(panel_b));

    let moved_target = SpatialVec3::new(center_b.x - 0.35, center_b.y + 0.15, center_b.z);
    let mut right_moved = ray_toward(right_grip.origin, moved_target);
    right_moved.grip_pressed = true;
    let out_drag = arbiter.update(&mut ws, &off_panel, &right_moved);
    assert_eq!(out_drag.grabbed_panel, Some(panel_b));
    let new_pos = ws.panel(panel_b).unwrap().pose.position;
    assert!((new_pos - center_b).length() > 0.15);

    // Release grip cleanly ends drag.
    let right_rel = ray_toward(right_moved.origin, new_pos);
    let out_rel = arbiter.update(&mut ws, &off_panel, &right_rel);
    assert_eq!(out_rel.grabbed_panel, None);

    // 5. Non-finite ray coordinates fail closed without panicking or corrupting cursor state.
    let bad_ray = ControllerRay {
        tracked: true,
        origin: SpatialVec3::new(f32::NAN, 1.0, 0.0),
        direction: SpatialVec3::new(0.0, 0.0, -1.0),
        primary_click: true,
        ..ControllerRay::default()
    };
    let out_nan = arbiter.update(&mut ws, &bad_ray, &untracked);
    assert_eq!(out_nan.hovered_panel, None);
    assert_eq!(out_nan.event, None);
}

#[test]
fn hundred_cycle_lift_dock_disconnect_churn_and_persistence_fail_closed() {
    let mut ws = VrSpatialWorkspace::new(EyeHeightProfile::Seated).unwrap();
    let local = ws
        .register_host(
            "cranos-local",
            "CranOS Desktop",
            HostTransport::LocalCranOs,
            [1920, 1080],
        )
        .unwrap();

    for cycle in 1..=105u32 {
        let ephemeral_usb = ws
            .register_host(
                format!("usb-host-{cycle}"),
                "USB Companion",
                HostTransport::UsbDirect,
                [1920, 1200],
            )
            .unwrap();
        let w1 = ws
            .lift_window(
                local,
                cycle * 10 + 1,
                Some(String::from("dev")),
                format!("Window A {cycle}"),
                [1024, 768],
            )
            .unwrap();
        let w2 = ws
            .lift_window(
                ephemeral_usb,
                cycle * 10 + 2,
                None,
                format!("Window B {cycle}"),
                [1200, 800],
            )
            .unwrap();
        assert_eq!(ws.panels().len(), 4);

        ws.dock_panel(w1).unwrap();
        assert!(!ws.reclaim_window(local, cycle * 10 + 1));
        assert_eq!(ws.on_host_disconnected(ephemeral_usb), 2);
        assert!(ws.panel(w2).is_none());
        assert_eq!(ws.panels().len(), 1);
    }

    // Reposition desktop + lift a custom curved window and export CRNVRS01 layout.
    let desktop_id = ws.panels()[0].id;
    let custom_pose = SpatialPose {
        position: SpatialVec3::new(-0.35, 1.38, -1.85),
        orientation: SpatialQuat::from_yaw(0.18),
        scale: 1.25,
        curvature_rad: 0.45,
    };
    ws.reposition_panel(desktop_id, custom_pose).unwrap();
    let w_saved = ws
        .lift_window(local, 777, None, "Pinned Panel", [1280, 720])
        .unwrap();
    let win_pose = SpatialPose {
        position: SpatialVec3::new(0.85, 1.42, -1.70),
        orientation: SpatialQuat::from_yaw(-0.42),
        scale: 0.90,
        curvature_rad: 0.20,
    };
    ws.reposition_panel(w_saved, win_pose).unwrap();
    ws.set_eye_height(EyeHeightProfile::Custom(1.48)).unwrap();

    let encoded = ws.export_layout().unwrap();
    assert!(encoded.starts_with("CRNVRS01\n"));

    // Corrupt CRC32, degenerate zero-norm quaternion, floor eye height, and NaN float MUST reject.
    let corrupt_crc = encoded.replace("eye_height=", "eye_height=standing #");
    assert!(matches!(
        decode_layout(&corrupt_crc),
        Err(WorkspaceError::InvalidPersistence(_))
    ));

    let bad_quat_doc = encode_layout(
        EyeHeightProfile::Seated,
        &[SavedPanelLayout {
            host_key: String::from("h"),
            panel_key: String::from("desktop"),
            pose: SpatialPose {
                position: SpatialVec3::new(0.0, 1.2, -2.0),
                orientation: SpatialQuat::new(0.0, 0.0, 0.0, 0.0),
                scale: 1.0,
                curvature_rad: 0.0,
            },
        }],
    );
    assert!(matches!(bad_quat_doc, Err(WorkspaceError::InvalidPose(_))));

    let bad_nan_pose = SpatialPose {
        position: SpatialVec3::new(0.0, f32::INFINITY, -2.0),
        orientation: SpatialQuat::IDENTITY,
        scale: 1.0,
        curvature_rad: 0.0,
    };
    assert!(matches!(
        bad_nan_pose.validated(),
        Err(WorkspaceError::InvalidPose(_))
    ));

    // Fresh workspace after reconnect restores exact eye height, host pose, and window pose.
    let mut fresh = VrSpatialWorkspace::default();
    fresh.import_layout(&encoded).unwrap();
    assert!(approx_eq(fresh.eye_height_m(), 1.48, 1e-3));

    let local2 = fresh
        .register_host(
            "cranos-local",
            "CranOS Desktop",
            HostTransport::LocalCranOs,
            [1920, 1080],
        )
        .unwrap();
    let d2 = &fresh.panels()[0];
    assert!(approx_eq(d2.pose.position.x, -0.35, 1e-4));
    assert!(approx_eq(d2.pose.scale, 1.25, 1e-4));
    assert!(approx_eq(d2.pose.curvature_rad, 0.45, 1e-4));

    let w_restored = fresh
        .lift_window(local2, 777, None, "Pinned Panel", [1280, 720])
        .unwrap();
    let p_restored = fresh.panel(w_restored).unwrap();
    assert!(approx_eq(p_restored.pose.position.x, 0.85, 1e-4));
    assert!(approx_eq(p_restored.pose.scale, 0.90, 1e-4));
    assert!(approx_eq(p_restored.pose.curvature_rad, 0.20, 1e-4));
}
