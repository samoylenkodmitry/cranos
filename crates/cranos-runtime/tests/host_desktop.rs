use cranos_runtime::host_desktop::{
    BTN_LEFT, BTN_RIGHT, BridgeStatus, DisplayRectPx, HostDesktopPolicy, HostInputAction, MOD_CTRL,
    MOD_SHIFT, WindowDescriptor, WindowIdentity, copy_packed_rect,
};
use cranos_runtime::surface::Binding;

#[test]
fn grant_revocation_rejects_stale_grant_and_releases_held_buttons_and_modifiers() {
    let mut policy = HostDesktopPolicy::new();
    assert!(!policy.is_active());
    assert_eq!(
        policy.inject_mouse(1, true, 0.5, 0.5, BTN_LEFT, 0.0),
        Err(BridgeStatus::Denied)
    );

    let (g1, initial_releases) = policy.grant();
    assert!(g1 > 0);
    assert!(initial_releases.is_empty());

    let actions = policy
        .inject_mouse(g1, true, 0.5, 0.25, BTN_LEFT | BTN_RIGHT, 1.0)
        .expect("mouse inject");
    assert_eq!(
        actions,
        vec![
            HostInputAction::MouseAbs { x: 16384, y: 8192 },
            HostInputAction::MouseButton {
                button: 0,
                pressed: true
            },
            HostInputAction::MouseButton {
                button: 1,
                pressed: true
            },
            HostInputAction::MouseWheel { delta: 3 },
        ]
    );

    let mod_ev = policy
        .set_modifiers(g1, MOD_CTRL | MOD_SHIFT)
        .expect("set modifiers");
    assert_eq!(
        mod_ev,
        Some(HostInputAction::Modifiers {
            shift: true,
            ctrl: true,
            alt: false,
            meta: false,
        })
    );

    // Revoking immediately releases both held mouse buttons and modifiers.
    let releases = policy.revoke();
    assert_eq!(
        releases,
        vec![
            HostInputAction::MouseButton {
                button: 0,
                pressed: false
            },
            HostInputAction::MouseButton {
                button: 1,
                pressed: false
            },
            HostInputAction::Modifiers {
                shift: false,
                ctrl: false,
                alt: false,
                meta: false,
            },
        ]
    );
    assert!(!policy.is_grant_valid(g1));
    assert_eq!(
        policy.inject_mouse(g1, true, 0.1, 0.1, 0, 0.0),
        Err(BridgeStatus::Denied)
    );

    // A replacement grant receives a new monotonic ID; stale grant stays denied.
    let (g2, _) = policy.grant();
    assert!(g2 > g1);
    assert!(!policy.is_grant_valid(g1));
    assert!(policy.is_grant_valid(g2));

    // Ray exit (`hit = false`) releases held buttons without requiring full revoke.
    let _ = policy
        .inject_mouse(g2, true, 0.2, 0.2, BTN_LEFT, 0.0)
        .unwrap();
    let exit_actions = policy.inject_mouse(g2, false, 0.0, 0.0, 0, 0.0).unwrap();
    assert_eq!(
        exit_actions,
        vec![HostInputAction::MouseButton {
            button: 0,
            pressed: false
        }]
    );
}

#[test]
fn generation_checked_windows_separate_guest_bindings_detect_occlusion_and_retire_closed_ids() {
    let mut policy = HostDesktopPolicy::new();
    let b_chrome = Binding {
        instance: 10,
        surface: 101,
    };
    let b_steam = Binding {
        instance: 11,
        surface: 102,
    };

    // Front-to-back order: Chat (top) overlaps Chrome and Files; Steam does not overlap.
    let descs = vec![
        WindowDescriptor {
            identity: WindowIdentity::Native {
                app_index: 0,
                open_gen: 1,
            },
            title: "AI Chat".into(),
            owner: "CranOS".into(),
            bounds: DisplayRectPx {
                x: 100,
                y: 100,
                width: 500,
                height: 400,
            },
            isolated_surface: false,
        },
        WindowDescriptor {
            identity: WindowIdentity::LiveSurface(b_chrome),
            title: "Chromium".into(),
            owner: "Linux".into(),
            bounds: DisplayRectPx {
                x: 200,
                y: 200,
                width: 600,
                height: 400,
            },
            isolated_surface: true,
        },
        WindowDescriptor {
            identity: WindowIdentity::LiveSurface(b_steam),
            title: "Steam".into(),
            owner: "Linux".into(),
            bounds: DisplayRectPx {
                x: 900,
                y: 100,
                width: 500,
                height: 400,
            },
            isolated_surface: true,
        },
        WindowDescriptor {
            identity: WindowIdentity::Native {
                app_index: 2,
                open_gen: 1,
            },
            title: "Files".into(),
            owner: "CranOS".into(),
            bounds: DisplayRectPx {
                x: 150,
                y: 150,
                width: 400,
                height: 300,
            },
            isolated_surface: false,
        },
    ];
    policy.sync_windows(&descs);
    assert_eq!(policy.windows().len(), 4);

    let id_chat = policy.windows()[0].window_id;
    let id_chrome = policy.windows()[1].window_id;
    let id_steam = policy.windows()[2].window_id;
    let id_files = policy.windows()[3].window_id;
    assert_ne!(id_chrome, id_steam);
    assert!(!policy.windows()[0].occluded);
    assert!(policy.windows()[1].occluded);
    assert!(!policy.windows()[2].occluded);
    assert!(policy.windows()[3].occluded);

    // Close Chrome and reopen Chat with a new open_gen -> old IDs are retired!
    let descs2 = vec![
        WindowDescriptor {
            identity: WindowIdentity::Native {
                app_index: 0,
                open_gen: 2,
            },
            title: "AI Chat".into(),
            owner: "CranOS".into(),
            bounds: DisplayRectPx {
                x: 100,
                y: 100,
                width: 500,
                height: 400,
            },
            isolated_surface: false,
        },
        WindowDescriptor {
            identity: WindowIdentity::LiveSurface(b_steam),
            title: "Steam".into(),
            owner: "Linux".into(),
            bounds: DisplayRectPx {
                x: 900,
                y: 100,
                width: 500,
                height: 400,
            },
            isolated_surface: true,
        },
    ];
    policy.sync_windows(&descs2);
    assert!(policy.resolve_window(id_chrome).is_none());
    assert!(policy.resolve_window(id_chat).is_none());
    assert!(policy.resolve_window(id_files).is_none());
    assert_eq!(
        policy.resolve_window(id_steam).unwrap().identity,
        WindowIdentity::LiveSurface(b_steam)
    );
    assert_ne!(policy.windows()[0].window_id, id_chat);
}

#[test]
fn packed_rect_crop_preserves_pixels_and_checks_bounds() {
    let mut src = vec![0u32; 8 * 4];
    src[8 + 2] = 0x1122_3344;
    src[2 * 8 + 5] = 0x5566_7788;
    let mut dst = vec![0u8; 4 * 2 * 4];
    let n = copy_packed_rect(
        &src,
        8,
        4,
        DisplayRectPx {
            x: 2,
            y: 1,
            width: 4,
            height: 2,
        },
        &mut dst,
    )
    .expect("crop rect");
    assert_eq!(n, 32);
    assert_eq!(&dst[0..4], &0x1122_3344u32.to_le_bytes());
    assert_eq!(&dst[28..32], &0x5566_7788u32.to_le_bytes());
    assert_eq!(
        copy_packed_rect(
            &src,
            8,
            4,
            DisplayRectPx {
                x: 6,
                y: 1,
                width: 4,
                height: 2
            },
            &mut dst,
        ),
        Err(BridgeStatus::Invalid)
    );
    let mut tiny = [0u8; 8];
    assert_eq!(
        copy_packed_rect(
            &src,
            8,
            4,
            DisplayRectPx {
                x: 2,
                y: 1,
                width: 4,
                height: 2
            },
            &mut tiny,
        ),
        Err(BridgeStatus::BufferTooSmall)
    );
}

#[test]
fn vr_lobby_enforces_saved_busy_stale_focus_and_verified_vr_owner_stop() {
    use cranos_runtime::host_desktop::{
        CatalogItem, CatalogKind, ContainerCommand, ContainerPersistence, RunningContainer,
    };

    let b_chrome = Binding {
        instance: 1,
        surface: 10,
    };
    let b_vr_old = Binding {
        instance: 2,
        surface: 20,
    };
    let b_vr_restarted = Binding {
        instance: 3,
        surface: 21,
    };

    // 1) Busy saved group: entry 0 (Steam VR) holds the saved home, sibling entry 1 shares it.
    let busy_catalog = vec![
        CatalogItem {
            id: "linux:0".into(),
            title: "Steam VR (Venus)".into(),
            detail: CatalogItem::container_detail(
                ContainerPersistence::SavedInUse,
                Some(RunningContainer {
                    binding: b_vr_old,
                    saved: true,
                }),
            )
            .into(),
            kind: CatalogKind::Container {
                persistence: ContainerPersistence::SavedInUse,
                running: Some(RunningContainer {
                    binding: b_vr_old,
                    saved: true,
                }),
            },
        },
        CatalogItem {
            id: "linux:1".into(),
            title: "Steam VR (Direct)".into(),
            detail: CatalogItem::container_detail(ContainerPersistence::SavedInUse, None).into(),
            kind: CatalogKind::Container {
                persistence: ContainerPersistence::SavedInUse,
                running: None,
            },
        },
        CatalogItem {
            id: "linux:2".into(),
            title: "Scratch App".into(),
            detail: CatalogItem::container_detail(ContainerPersistence::TemporaryOnly, None).into(),
            kind: CatalogKind::Container {
                persistence: ContainerPersistence::TemporaryOnly,
                running: None,
            },
        },
        CatalogItem {
            id: "linux:3".into(),
            title: "Google Chrome".into(),
            detail: CatalogItem::container_detail(
                ContainerPersistence::SavedAvailable,
                Some(RunningContainer {
                    binding: b_chrome,
                    saved: false,
                }),
            )
            .into(),
            kind: CatalogKind::Container {
                persistence: ContainerPersistence::SavedAvailable,
                running: Some(RunningContainer {
                    binding: b_chrome,
                    saved: false,
                }),
            },
        },
    ];

    // Stale Launch (Saved) on busy saved owner, busy sibling, or temporary-only entry MUST be
    // rejected instead of silently creating an empty temporary session.
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.open", "linux:0", &busy_catalog),
        Err(BridgeStatus::Denied)
    );
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.open", "linux:1", &busy_catalog),
        Err(BridgeStatus::Denied)
    );
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.open", "linux:2", &busy_catalog),
        Err(BridgeStatus::Denied)
    );
    // Explicit Temporary launch succeeds on every valid entry.
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.open_temp", "linux:1", &busy_catalog),
        Ok(ContainerCommand::LaunchTemporary(1))
    );
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.open_temp", "linux:2", &busy_catalog),
        Ok(ContainerCommand::LaunchTemporary(2))
    );
    // Saved launch succeeds only when its saved home is genuinely free (linux:3 has a temporary
    // session running, so its saved home is still SavedAvailable).
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.open", "linux:3", &busy_catalog),
        Ok(ContainerCommand::LaunchSaved(3))
    );

    // 2) Parallel non-VR app (Chrome on b_chrome) alongside active VR game (b_vr_old):
    // Active VR Session top Stop MUST target only the verified VR owner, never Chrome.
    let (owner_item, owner_binding) =
        CatalogItem::active_vr_stop_target(&busy_catalog, Some(b_vr_old)).unwrap();
    assert_eq!(owner_item.title, "Steam VR (Venus)");
    assert_eq!(owner_binding, b_vr_old);
    // If VR owner is unknown (None) or stale, omit top Stop cleanly (never pick Chrome).
    assert!(CatalogItem::active_vr_stop_target(&busy_catalog, None).is_none());
    assert!(CatalogItem::active_vr_stop_target(&busy_catalog, Some(b_vr_restarted)).is_none());

    // 3) Stale Focus & Stop after exit/restart: old binding fails with StaleWindow and never
    // relaunches or touches the restarted instance.
    let old_subj = CatalogItem::format_binding_subject(b_vr_old);
    let new_subj = CatalogItem::format_binding_subject(b_vr_restarted);
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.focus", &old_subj, &busy_catalog),
        Ok(ContainerCommand::Focus(b_vr_old))
    );
    let restarted_catalog = vec![
        CatalogItem {
            id: "linux:0".into(),
            title: "Steam VR (Venus)".into(),
            detail: CatalogItem::container_detail(
                ContainerPersistence::SavedInUse,
                Some(RunningContainer {
                    binding: b_vr_restarted,
                    saved: true,
                }),
            )
            .into(),
            kind: CatalogKind::Container {
                persistence: ContainerPersistence::SavedInUse,
                running: Some(RunningContainer {
                    binding: b_vr_restarted,
                    saved: true,
                }),
            },
        },
        busy_catalog[3].clone(),
    ];
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.focus", &old_subj, &restarted_catalog),
        Err(BridgeStatus::StaleWindow)
    );
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.close", &old_subj, &restarted_catalog),
        Err(BridgeStatus::StaleWindow)
    );
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.focus", &new_subj, &restarted_catalog),
        Ok(ContainerCommand::Focus(b_vr_restarted))
    );
    assert_eq!(
        CatalogItem::resolve_container_action("cranos.close", &new_subj, &restarted_catalog),
        Ok(ContainerCommand::Stop(b_vr_restarted))
    );
}

#[test]
fn vr_pointer_click_stabilizes_trigger_recoil_without_blocking_drags() {
    let mut policy = HostDesktopPolicy::new();
    let (grant, _) = policy.grant();

    // 1. Trigger press pins anchor at (0.50, 0.50).
    let down = policy
        .inject_mouse(grant, true, 0.50, 0.50, BTN_LEFT, 0.0)
        .expect("down");
    assert_eq!(
        down,
        vec![
            HostInputAction::MouseAbs { x: 16384, y: 16384 },
            HostInputAction::MouseButton {
                button: 0,
                pressed: true
            },
        ]
    );

    // 2. Typical VR trigger-squeeze recoil (~19 px right, ~22 px down on 1920x1080) stays pinned.
    let jitter = policy
        .inject_mouse(grant, true, 0.51, 0.52, BTN_LEFT, 0.0)
        .expect("jitter");
    assert!(
        jitter.is_empty(),
        "expected trigger recoil to stay pinned: {jitter:?}"
    );

    // 3. Release within stabilization emits MouseButton(up) BEFORE moving cursor to final point.
    let up = policy
        .inject_mouse(grant, true, 0.51, 0.52, 0, 0.0)
        .expect("up");
    assert_eq!(
        up,
        vec![
            HostInputAction::MouseButton {
                button: 0,
                pressed: false
            },
            HostInputAction::MouseAbs { x: 16711, y: 17039 },
        ]
    );

    // 4. Intentional drag past stabilization radius unlocks 1:1 tracking and drops at drag end.
    let _ = policy
        .inject_mouse(grant, true, 0.40, 0.40, BTN_LEFT, 0.0)
        .unwrap();
    let drag = policy
        .inject_mouse(grant, true, 0.45, 0.40, BTN_LEFT, 0.0)
        .expect("drag");
    assert_eq!(drag, vec![HostInputAction::MouseAbs { x: 14745, y: 13107 }]);
    let drop = policy
        .inject_mouse(grant, true, 0.46, 0.41, 0, 0.0)
        .expect("drop");
    assert_eq!(
        drop,
        vec![
            HostInputAction::MouseAbs { x: 15073, y: 13434 },
            HostInputAction::MouseButton {
                button: 0,
                pressed: false
            },
        ]
    );
}

#[test]
fn cranvr_host_window_id_overlapping_siblings_move_and_stale_click_after_remap() {
    use cranos_runtime::focus_contract::HostWindowId;

    let mut policy = HostDesktopPolicy::new();
    let (grant, _) = policy.grant();

    let h_chrome = HostWindowId(1001);
    let h_keepass = HostWindowId(1002);

    // Sync 1: overlapping siblings in same container (Chrome on top, KeePassXC underneath).
    let sync1 = vec![
        WindowDescriptor {
            identity: WindowIdentity::HostWindow(h_chrome),
            title: "Google Chrome".into(),
            owner: "Linux".into(),
            bounds: DisplayRectPx {
                x: 100,
                y: 80,
                width: 800,
                height: 600,
            },
            isolated_surface: true,
        },
        WindowDescriptor {
            identity: WindowIdentity::HostWindow(h_keepass),
            title: "KeePassXC".into(),
            owner: "Linux".into(),
            bounds: DisplayRectPx {
                x: 300,
                y: 200,
                width: 640,
                height: 480,
            },
            isolated_surface: true,
        },
    ];
    policy.sync_windows(&sync1);
    let gen1 = policy.layout_gen();
    let id_chrome = policy.windows()[0].window_id;
    let id_kp = policy.windows()[1].window_id;
    assert_ne!(id_chrome, id_kp);
    assert!(!policy.windows()[0].occluded);
    assert!(policy.windows()[1].occluded);

    // Sync 2: same layout preserves both window_ids and layout_gen cleanly.
    policy.sync_windows(&sync1);
    assert_eq!(policy.layout_gen(), gen1);
    assert_eq!(policy.windows()[0].window_id, id_chrome);
    assert_eq!(policy.windows()[1].window_id, id_kp);

    // Targeted click inside KeePassXC succeeds with matching layout_gen and emits motion + press edge.
    let click = policy
        .inject_window_pointer(grant, id_kp, gen1, 0.5, 0.5, BTN_LEFT, 0.0)
        .expect("targeted window pointer");
    assert_eq!(
        click,
        vec![
            HostInputAction::WindowPointerMotion {
                window_id: id_kp,
                identity: WindowIdentity::HostWindow(h_keepass),
                local_x: 320,
                local_y: 240,
            },
            HostInputAction::WindowPointerButton {
                window_id: id_kp,
                identity: WindowIdentity::HostWindow(h_keepass),
                local_x: 320,
                local_y: 240,
                button: 0,
                pressed: true,
            },
        ]
    );
    // Repeated held mask emits motion only (ZERO duplicate button press edges).
    let held = policy
        .inject_window_pointer(grant, id_kp, gen1, 0.5, 0.5, BTN_LEFT, 0.0)
        .expect("held targeted pointer");
    assert_eq!(
        held,
        vec![HostInputAction::WindowPointerMotion {
            window_id: id_kp,
            identity: WindowIdentity::HostWindow(h_keepass),
            local_x: 320,
            local_y: 240,
        }]
    );
    // Release emits single release edge.
    let rel = policy
        .inject_window_pointer(grant, id_kp, gen1, 0.5, 0.5, 0, 0.0)
        .expect("release targeted pointer");
    assert_eq!(
        rel,
        vec![
            HostInputAction::WindowPointerMotion {
                window_id: id_kp,
                identity: WindowIdentity::HostWindow(h_keepass),
                local_x: 320,
                local_y: 240,
            },
            HostInputAction::WindowPointerButton {
                window_id: id_kp,
                identity: WindowIdentity::HostWindow(h_keepass),
                local_x: 320,
                local_y: 240,
                button: 0,
                pressed: false,
            },
        ]
    );

    // Move KeePassXC -> bumps layout_gen; stale click with gen1 MUST fail!
    let mut sync_moved = sync1.clone();
    sync_moved[1].bounds.x = 950; // no longer occluded by Chrome
    policy.sync_windows(&sync_moved);
    let gen2 = policy.layout_gen();
    assert!(gen2 > gen1);
    assert!(!policy.windows()[1].occluded);
    assert_eq!(
        policy.inject_window_pointer(grant, id_kp, gen1, 0.5, 0.5, BTN_LEFT, 0.0),
        Err(BridgeStatus::StaleWindow)
    );
    assert!(
        policy
            .inject_window_pointer(grant, id_kp, gen2, 0.5, 0.5, BTN_LEFT, 0.0)
            .is_ok()
    );

    // Close and remap Chrome with a new HostWindowId -> old id_chrome is permanently retired!
    let h_chrome_remapped = HostWindowId(1003);
    let sync_remapped = vec![
        WindowDescriptor {
            identity: WindowIdentity::HostWindow(h_chrome_remapped),
            title: "Google Chrome".into(),
            owner: "Linux".into(),
            bounds: DisplayRectPx {
                x: 100,
                y: 80,
                width: 800,
                height: 600,
            },
            isolated_surface: true,
        },
        sync_moved[1].clone(),
    ];
    policy.sync_windows(&sync_remapped);
    let gen3 = policy.layout_gen();
    assert!(policy.resolve_window(id_chrome).is_none());
    assert_ne!(policy.windows()[0].window_id, id_chrome);
    assert_eq!(
        policy.inject_window_pointer(grant, id_chrome, gen3, 0.5, 0.5, BTN_LEFT, 0.0),
        Err(BridgeStatus::StaleWindow)
    );
}

#[test]
fn cranvr_targeted_click_dismisses_grabbed_popup_without_leaking_edges_to_parent() {
    use cranos_runtime::focus_contract::{
        GrabDismissGate, HostWindowId, TargetedButtonAction, decide_targeted_window_button,
    };

    let mut policy = HostDesktopPolicy::new();
    let (grant, _) = policy.grant();
    let h_parent = HostWindowId(2001);
    policy.sync_windows(&[WindowDescriptor {
        identity: WindowIdentity::HostWindow(h_parent),
        title: "Parent Browser".into(),
        owner: "Linux".into(),
        bounds: DisplayRectPx {
            x: 100,
            y: 80,
            width: 800,
            height: 600,
        },
        isolated_surface: true,
    }]);
    let wid = policy.windows()[0].window_id;
    let layout_gen = policy.layout_gen();

    struct Sim {
        policy: HostDesktopPolicy,
        gate: GrabDismissGate,
        popup_grabbing: bool,
        parent_edges: Vec<(u32, bool)>,
        parent_focus_count: u32,
        popup_dismissals: u32,
    }
    impl Sim {
        fn send_mask(&mut self, grant: u64, wid: u32, layout_gen: u64, mask: u8) {
            let actions = self
                .policy
                .inject_window_pointer(grant, wid, layout_gen, 0.5, 0.5, mask, 0.0)
                .expect("targeted packet");
            for action in actions {
                if let HostInputAction::WindowPointerButton {
                    identity: WindowIdentity::HostWindow(hid),
                    button,
                    pressed,
                    ..
                } = action
                {
                    match decide_targeted_window_button(
                        &mut self.gate,
                        hid,
                        button,
                        pressed,
                        self.popup_grabbing,
                        false,
                        false,
                        None,
                    ) {
                        TargetedButtonAction::DismissGrabbingPopups => {
                            self.popup_grabbing = false;
                            self.popup_dismissals += 1;
                        }
                        TargetedButtonAction::ConsumeRelease
                        | TargetedButtonAction::Ignore
                        | TargetedButtonAction::FocusModal(_) => {}
                        TargetedButtonAction::DeliverButton {
                            linux_code,
                            pressed,
                            focus_target,
                            ..
                        } => {
                            if focus_target {
                                self.parent_focus_count += 1;
                            }
                            self.parent_edges.push((linux_code, pressed));
                        }
                    }
                }
            }
        }
    }

    let mut sim = Sim {
        policy,
        gate: GrabDismissGate::new(),
        popup_grabbing: true,
        parent_edges: Vec::new(),
        parent_focus_count: 0,
        popup_dismissals: 0,
    };

    // First click sequence (0, 1, 1, 0) while grabbed popup is open:
    // dismisses popup once and delivers ZERO button edges and ZERO focus to the lifted parent!
    for mask in [0u8, 1, 1, 0] {
        sim.send_mask(grant, wid, layout_gen, mask);
    }
    assert!(!sim.popup_grabbing);
    assert_eq!(sim.popup_dismissals, 1);
    assert_eq!(sim.parent_focus_count, 0);
    assert!(sim.parent_edges.is_empty());
    assert!(!sim.gate.has_suppressed_buttons());

    // Next click sequence (1, 1, 0) now delivers EXACTLY one press (with focus) + one release!
    for mask in [1u8, 1, 0] {
        sim.send_mask(grant, wid, layout_gen, mask);
    }
    assert_eq!(sim.parent_focus_count, 1);
    assert_eq!(sim.parent_edges, vec![(272, true), (272, false)]);

    // Hit loss (`release_window_pointer`) cancels the held button on the original recipient.
    sim.send_mask(grant, wid, layout_gen, 1);
    assert_eq!(sim.parent_edges.len(), 3);
    let hit_loss = sim
        .policy
        .release_window_pointer(grant, wid)
        .expect("hit loss release");
    assert_eq!(
        hit_loss,
        vec![HostInputAction::WindowPointerButton {
            window_id: wid,
            identity: WindowIdentity::HostWindow(h_parent),
            local_x: 0,
            local_y: 0,
            button: 0,
            pressed: false,
        }]
    );
    // Stale layout_gen click fails closed and never focuses or delivers edges.
    assert_eq!(
        sim.policy
            .inject_window_pointer(grant, wid, layout_gen + 99, 0.5, 0.5, 1, 0.0),
        Err(BridgeStatus::StaleWindow)
    );
    assert_eq!(sim.parent_focus_count, 2);

    // Switching back to desktop pointer releases any held targeted button cleanly.
    sim.send_mask(grant, wid, layout_gen, 1);
    let desk_actions = sim
        .policy
        .inject_mouse(grant, true, 0.25, 0.25, 0, 0.0)
        .expect("desktop mouse");
    assert!(desk_actions.iter().any(|a| matches!(
        a,
        HostInputAction::WindowPointerButton {
            window_id,
            button: 0,
            pressed: false,
            ..
        } if *window_id == wid
    )));

    // Invalid NaN desktop pointer packet MUST fail without consuming held targeted state,
    // leaving the release available for revoke().
    sim.send_mask(grant, wid, layout_gen, 1);
    assert_eq!(
        sim.policy.inject_mouse(grant, true, f32::NAN, 0.1, 0, 0.0),
        Err(BridgeStatus::Invalid)
    );
    let revoke_after_nan = sim.policy.revoke();
    assert!(revoke_after_nan.iter().any(|a| matches!(
        a,
        HostInputAction::WindowPointerButton {
            window_id,
            button: 0,
            pressed: false,
            ..
        } if *window_id == wid
    )));

    // Modal-redirected press consumes its matching release whether modal stays open or closes
    // before release; a press delivered BEFORE a modal opens still receives its release!
    let mut modal_gate = GrabDismissGate::new();
    let h_modal = HostWindowId(2002);
    assert_eq!(
        decide_targeted_window_button(
            &mut modal_gate,
            h_parent,
            0,
            true,
            false,
            false,
            false,
            Some(h_modal)
        ),
        TargetedButtonAction::FocusModal(h_modal)
    );
    assert_eq!(
        decide_targeted_window_button(
            &mut modal_gate,
            h_parent,
            0,
            false,
            false,
            false,
            false,
            Some(h_modal)
        ),
        TargetedButtonAction::ConsumeRelease
    );
    assert!(!modal_gate.has_suppressed_buttons());

    // Modal closes before release -> matching release is STILL consumed.
    assert_eq!(
        decide_targeted_window_button(
            &mut modal_gate,
            h_parent,
            0,
            true,
            false,
            false,
            false,
            Some(h_modal)
        ),
        TargetedButtonAction::FocusModal(h_modal)
    );
    assert_eq!(
        decide_targeted_window_button(
            &mut modal_gate,
            h_parent,
            0,
            false,
            false,
            false,
            false,
            None
        ),
        TargetedButtonAction::ConsumeRelease
    );
    assert!(!modal_gate.has_suppressed_buttons());

    // Press delivered BEFORE modal appears -> matching release STILL delivers cleanly!
    assert_eq!(
        decide_targeted_window_button(
            &mut modal_gate,
            h_parent,
            0,
            true,
            false,
            false,
            false,
            None
        ),
        TargetedButtonAction::DeliverButton {
            host_id: h_parent,
            linux_code: 272,
            pressed: true,
            focus_target: true,
        }
    );
    assert_eq!(
        decide_targeted_window_button(
            &mut modal_gate,
            h_parent,
            0,
            false,
            false,
            false,
            false,
            Some(h_modal)
        ),
        TargetedButtonAction::DeliverButton {
            host_id: h_parent,
            linux_code: 272,
            pressed: false,
            focus_target: false,
        }
    );
}

#[test]
fn a_late_press_of_a_headset_leaves_a_window_in_the_dock_alone() {
    use cranos_runtime::focus_contract::{
        GrabDismissGate, HostWindowId, TargetedButtonAction, decide_targeted_window_button,
    };

    let window = HostWindowId(2001);
    let mut gate = GrabDismissGate::new();
    let mut button = |pressed, menu_open, hidden| {
        decide_targeted_window_button(
            &mut gate, window, 0, pressed, menu_open, false, hidden, None,
        )
    };
    let delivered = |pressed| TargetedButtonAction::DeliverButton {
        host_id: window,
        linux_code: 272,
        pressed,
        focus_target: pressed,
    };
    // The press also leaves an open menu of another window alone. Its release goes nowhere, also
    // when the window is back by then.
    assert_eq!(button(true, true, true), TargetedButtonAction::Ignore);
    assert_eq!(
        button(false, true, false),
        TargetedButtonAction::ConsumeRelease
    );
    // The guest gets the release of a press that came before the window went to the dock.
    assert_eq!(button(true, false, false), delivered(true));
    assert_eq!(button(false, false, true), delivered(false));
}

#[test]
fn running_vr_container_resolves_by_vrbus_property_not_title_words() {
    use cranos_runtime::host_desktop::{
        CatalogItem, CatalogKind, ContainerPersistence, RunningContainer,
    };

    let entries = cranos_runtime::linux_app::parse(
        b"calc calc Steam Calculator\n\
          notes notes VR Notepad\n\
          playbox playbox+web+render=venus+nvenc+vrbus+openvr=opencomposite My Play Box\n\
          playbox2 playbox2+web+render=venus+nvenc+vrbus+openvr=steamvr Second Play Box\n",
    )
    .expect("parse LINUX.CFG entries");

    let b_calc = Binding {
        instance: 1,
        surface: 10,
    };
    let b_notes = Binding {
        instance: 2,
        surface: 20,
    };
    let b_vr_primary = Binding {
        instance: 3,
        surface: 30,
    };
    let b_vr_secondary = Binding {
        instance: 4,
        surface: 40,
    };

    let make_item = |idx: usize, title: &str, binding: Option<Binding>| CatalogItem {
        id: format!("linux:{idx}"),
        title: String::from(title),
        detail: String::new(),
        kind: CatalogKind::Container {
            persistence: ContainerPersistence::TemporaryOnly,
            running: binding.map(|b| RunningContainer {
                binding: b,
                saved: false,
            }),
        },
    };

    // 1) Running non-VR containers whose titles contain "Steam" and "VR" MUST NOT match.
    let decoy_only = vec![
        make_item(0, "Steam Calculator", Some(b_calc)),
        make_item(1, "VR Notepad", Some(b_notes)),
        make_item(2, "My Play Box", None),
        make_item(3, "Second Play Box", None),
    ];
    assert!(CatalogItem::running_vr_container(&decoy_only, &entries, Some(2)).is_none());
    assert!(CatalogItem::running_vr_container(&decoy_only, &entries, None).is_none());

    // 2) Running container with `+vrbus` matches even when its title contains neither "steam" nor "vr".
    let with_primary_vr = vec![
        make_item(0, "Steam Calculator", Some(b_calc)),
        make_item(1, "VR Notepad", Some(b_notes)),
        make_item(2, "My Play Box", Some(b_vr_primary)),
        make_item(3, "Second Play Box", Some(b_vr_secondary)),
    ];
    let (item_pref, bind_pref) =
        CatalogItem::running_vr_container(&with_primary_vr, &entries, Some(3))
            .expect("preferred running VR entry must be selected");
    assert_eq!(item_pref.id, "linux:3");
    assert_eq!(item_pref.container_index(), Some(3));
    assert_eq!(bind_pref, b_vr_secondary);

    // 3) When the preferred VR entry is not running, fall back to any other running `+vrbus` entry.
    let only_secondary = vec![
        make_item(0, "Steam Calculator", Some(b_calc)),
        make_item(2, "My Play Box", None),
        make_item(3, "Second Play Box", Some(b_vr_secondary)),
    ];
    let (item_fb, bind_fb) = CatalogItem::running_vr_container(&only_secondary, &entries, Some(2))
        .expect("fallback running VR entry must match");
    assert_eq!(item_fb.id, "linux:3");
    assert_eq!(bind_fb, b_vr_secondary);
}
