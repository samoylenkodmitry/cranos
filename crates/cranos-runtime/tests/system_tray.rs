use cranos_runtime::focus_contract::{FocusSnapshot, HostWindowId, RunId, WindowKind};
use cranos_runtime::hotkeys::{
    HotkeyAction, HotkeyBinding, HotkeyChord, HotkeyModifiers, default_hotkeys,
};
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DecorationCapabilities, DecorationFallbackReason, DecorationMode,
    DecorationPolicy, DecorationPreference, DecorationRegistry, DesktopOwner, GlobalHotkeyBroker,
    HotkeyBindStatus, HotkeyConflictSource, HotkeyDispatchTarget, HotkeyError,
    MAX_GLOBAL_TRAY_ITEMS, MAX_TRAY_ITEMS_PER_OWNER, MAX_TRAY_MENU_ENTRIES, SystemTrayRegistry,
    TrayError, TrayIcon, TrayId, TrayItemSpec, TrayMenuEntry, TrayStatus, UserHotkeyOverride,
    decode_overrides, encode_overrides, negotiate_decoration,
};
use cranos_runtime::window_protocol_v2::META_FLAG_RESIZABLE;

fn focus_native(app_id: &str) -> FocusSnapshot {
    FocusSnapshot {
        focused_window: Some(HostWindowId(1)),
        effective_target: Some(HostWindowId(1)),
        owning_run: Some(RunId(1)),
        owning_app: Some(String::from(app_id)),
        focused_label: Some(String::from(app_id)),
        is_guest: false,
        menu_owner: None,
        focus_gen: 1,
        menu_rev: 1,
        has_host_popover: false,
        capabilities: Default::default(),
    }
}

fn focus_guest(container_label: &str) -> FocusSnapshot {
    FocusSnapshot {
        focused_window: Some(HostWindowId(9)),
        effective_target: Some(HostWindowId(9)),
        owning_run: None,
        owning_app: Some(String::from(container_label)),
        focused_label: Some(String::from(container_label)),
        is_guest: true,
        menu_owner: None,
        focus_gen: 2,
        menu_rev: 1,
        has_host_popover: false,
        capabilities: Default::default(),
    }
}

fn chord(mods: HotkeyModifiers, key: &str) -> HotkeyChord {
    HotkeyChord::new(mods, key).expect("valid test chord")
}

fn sample_spec(item_key: &str, action_prefix: &str, toggle_initial: bool) -> TrayItemSpec {
    TrayItemSpec {
        item_key: String::from(item_key),
        icon: TrayIcon::Named(String::from("status-indicator")),
        tooltip: String::from("Generic App Tray"),
        badge: String::from("1"),
        status: TrayStatus::Active,
        primary_action_id: Some(format!("{action_prefix}:primary")),
        menu: vec![
            TrayMenuEntry::Action {
                action_id: format!("{action_prefix}:open"),
                label: String::from("Open Panel"),
                shortcut_hint: Some(String::from("Ctrl+Shift+O")),
                enabled: true,
            },
            TrayMenuEntry::Toggle {
                action_id: format!("{action_prefix}:mute"),
                label: String::from("Quiet Mode"),
                checked: toggle_initial,
                enabled: true,
            },
            TrayMenuEntry::Separator,
            TrayMenuEntry::Action {
                action_id: format!("{action_prefix}:locked"),
                label: String::from("Unavailable Action"),
                shortcut_hint: None,
                enabled: false,
            },
            TrayMenuEntry::Submenu {
                label: String::from("Presets"),
                enabled: true,
                entries: vec![TrayMenuEntry::Submenu {
                    label: String::from("Depth Two"),
                    enabled: true,
                    entries: vec![TrayMenuEntry::Action {
                        action_id: format!("{action_prefix}:deep"),
                        label: String::from("Apply Deep Preset"),
                        shortcut_hint: None,
                        enabled: true,
                    }],
                }],
            },
            TrayMenuEntry::Submenu {
                label: String::from("Disabled Group"),
                enabled: false,
                entries: vec![TrayMenuEntry::Action {
                    action_id: format!("{action_prefix}:child-disabled"),
                    label: String::from("Cannot Run"),
                    shortcut_hint: None,
                    enabled: true,
                }],
            },
        ],
    }
}

#[test]
fn tray_multi_app_registration_toggle_routing_bounds_and_fail_closed_validation() {
    let mut reg = SystemTrayRegistry::new();
    let app_a = DesktopOwner::NativeRun {
        run_id: RunId(10),
        app_id: String::from("tool.alpha"),
    };
    let app_b = DesktopOwner::GuestSession {
        binding_id: 20,
        launch_id: 1,
        container_key: String::from("work"),
        app_id: String::from("viewer.beta"),
    };

    let tray_a = reg
        .register(app_a.clone(), sample_spec("main", "alpha", false))
        .unwrap();
    let tray_b = reg
        .register(app_b.clone(), sample_spec("helper", "beta", true))
        .unwrap();
    assert_ne!(tray_a, tray_b);
    assert_eq!(reg.items().len(), 2);

    // Idempotent upsert by (owner, item_key) updates in place without allocating a second icon.
    let tray_a_same = reg
        .register(app_a.clone(), sample_spec("main", "alpha", true))
        .unwrap();
    assert_eq!(tray_a_same, tray_a);
    assert_eq!(reg.items().len(), 2);

    // Primary and nested submenu routing resolve back to the owning app.
    let primary_inv = reg.invoke_primary_action(tray_a).unwrap();
    assert_eq!(primary_inv.owner, app_a);
    assert_eq!(primary_inv.action_id, "alpha:primary");
    assert!(primary_inv.is_primary);

    let deep_inv = reg.invoke_menu_action(tray_b, "beta:deep").unwrap();
    assert_eq!(deep_inv.owner, app_b);
    assert_eq!(deep_inv.action_id, "beta:deep");

    // Toggle flips state deterministically and persists in registry snapshot.
    let t1 = reg.invoke_menu_action(tray_a, "alpha:mute").unwrap();
    assert_eq!(t1.toggled_to, Some(false));
    let t2 = reg.invoke_menu_action(tray_a, "alpha:mute").unwrap();
    assert_eq!(t2.toggled_to, Some(true));
    reg.set_toggle_checked(&app_a, tray_a, "alpha:mute", false)
        .unwrap();

    // Fail-closed rejection of disabled leaves, disabled submenu descendants, foreign action IDs,
    // unknown tray IDs, and cross-owner mutations.
    assert_eq!(
        reg.invoke_menu_action(tray_a, "alpha:locked"),
        Err(TrayError::ActionDisabled(String::from("alpha:locked")))
    );
    assert_eq!(
        reg.invoke_menu_action(tray_a, "alpha:child-disabled"),
        Err(TrayError::ActionDisabled(String::from(
            "alpha:child-disabled"
        )))
    );
    assert_eq!(
        reg.invoke_menu_action(tray_a, "beta:open"),
        Err(TrayError::ActionNotFound(String::from("beta:open")))
    );
    assert_eq!(
        reg.invoke_menu_action(TrayId(9999), "alpha:open"),
        Err(TrayError::TrayNotFound(TrayId(9999)))
    );
    assert_eq!(
        reg.invoke_owned_menu_action(&app_b, tray_a, "alpha:open"),
        Err(TrayError::ForeignOwner)
    );
    assert_eq!(
        reg.set_toggle_checked(&app_b, tray_a, "alpha:mute", true),
        Err(TrayError::ForeignOwner)
    );
    assert_eq!(reg.unregister(&app_b, tray_a), Err(TrayError::ForeignOwner));

    // Submenu depth > 2 rejected cleanly.
    let mut too_deep = sample_spec("too-deep", "deep", false);
    too_deep.menu = vec![TrayMenuEntry::Submenu {
        label: String::from("L1"),
        enabled: true,
        entries: vec![TrayMenuEntry::Submenu {
            label: String::from("L2"),
            enabled: true,
            entries: vec![TrayMenuEntry::Submenu {
                label: String::from("L3"),
                enabled: true,
                entries: vec![TrayMenuEntry::Separator],
            }],
        }],
    }];
    assert_eq!(
        reg.register(app_a.clone(), too_deep),
        Err(TrayError::SubmenuDepthExceeded)
    );

    // Menu entry count > MAX_TRAY_MENU_ENTRIES rejected cleanly.
    let mut too_many_entries = sample_spec("too-many-entries", "many", false);
    too_many_entries.menu = (0..=MAX_TRAY_MENU_ENTRIES)
        .map(|i| TrayMenuEntry::Action {
            action_id: format!("act-{i}"),
            label: format!("Action {i}"),
            shortcut_hint: None,
            enabled: true,
        })
        .collect();
    assert_eq!(
        reg.register(app_a.clone(), too_many_entries),
        Err(TrayError::MenuEntryLimitExceeded)
    );

    // Per-owner quota enforcement (<= 4).
    for idx in 1..MAX_TRAY_ITEMS_PER_OWNER {
        let spec = sample_spec(&format!("extra-{idx}"), &format!("ex{idx}"), false);
        reg.register(app_a.clone(), spec).unwrap();
    }
    assert_eq!(
        reg.register(app_a.clone(), sample_spec("overflow", "ov", false)),
        Err(TrayError::OwnerQuotaExceeded)
    );

    // Global quota enforcement (<= 32) across independent owners.
    reg.reclaim_owner(&app_a);
    reg.reclaim_owner(&app_b);
    assert_eq!(reg.items().len(), 0);
    for slot in 0..MAX_GLOBAL_TRAY_ITEMS {
        let owner = DesktopOwner::HostService {
            service_id: format!("svc-{slot}"),
        };
        reg.register(owner, sample_spec("item", &format!("s{slot}"), false))
            .unwrap();
    }
    let one_too_many = DesktopOwner::HostService {
        service_id: String::from("svc-overflow"),
    };
    assert_eq!(
        reg.register(one_too_many, sample_spec("item", "ovf", false)),
        Err(TrayError::GlobalQuotaExceeded)
    );
}

#[test]
fn hundred_cycle_client_exit_churn_leaks_zero_tray_items_or_hotkeys() {
    let mut trays = SystemTrayRegistry::new();
    let mut hotkeys = GlobalHotkeyBroker::default();
    let mut decorations = DecorationRegistry::new(DecorationPolicy::default());

    let persistent_owner = DesktopOwner::HostService {
        service_id: String::from("persistent-service"),
    };
    let persistent_tray = trays
        .register(persistent_owner.clone(), sample_spec("stay", "stay", false))
        .unwrap();
    let persistent_hk = hotkeys
        .register_app_hotkey(
            persistent_owner.clone(),
            AppHotkeyRequest {
                binding_id: String::from("stay-key"),
                action_id: String::from("stay:trigger"),
                chord: chord(
                    HotkeyModifiers {
                        ctrl: true,
                        alt: true,
                        ..HotkeyModifiers::none()
                    },
                    "k",
                ),
                intercept_in_guest: true,
            },
        )
        .unwrap();
    assert!(persistent_hk.is_active());

    for cycle in 1..=120u64 {
        let native_run = RunId(cycle * 2);
        let native_owner = DesktopOwner::NativeRun {
            run_id: native_run,
            app_id: format!("ephemeral.app.{}", cycle % 5),
        };
        let guest_binding = 10_000 + cycle;
        let guest_owner = DesktopOwner::GuestSession {
            binding_id: guest_binding,
            launch_id: (cycle as u32) + 1,
            container_key: String::from("scratch"),
            app_id: format!("guest.app.{}", cycle % 3),
        };

        let n_tray = trays
            .register(native_owner.clone(), sample_spec("n", "n", false))
            .unwrap();
        let g_tray = trays
            .register(guest_owner.clone(), sample_spec("g", "g", true))
            .unwrap();
        assert_ne!(n_tray, g_tray);

        let n_hk = hotkeys
            .register_app_hotkey(
                native_owner.clone(),
                AppHotkeyRequest {
                    binding_id: String::from("n-bind"),
                    action_id: String::from("n:go"),
                    chord: chord(
                        HotkeyModifiers {
                            ctrl: true,
                            shift: true,
                            ..HotkeyModifiers::none()
                        },
                        "y",
                    ),
                    intercept_in_guest: false,
                },
            )
            .unwrap();
        assert!(n_hk.is_active());

        // Contested key while native owner is alive: guest gets Conflicted, then unblocks once
        // native owner exits!
        let g_hk = hotkeys
            .register_app_hotkey(
                guest_owner.clone(),
                AppHotkeyRequest {
                    binding_id: String::from("g-bind"),
                    action_id: String::from("g:go"),
                    chord: chord(
                        HotkeyModifiers {
                            ctrl: true,
                            shift: true,
                            ..HotkeyModifiers::none()
                        },
                        "y",
                    ),
                    intercept_in_guest: true,
                },
            )
            .unwrap();
        assert!(!g_hk.is_active());

        decorations
            .negotiate_window(
                HostWindowId(cycle * 10 + 1),
                native_owner.clone(),
                "Native",
                DecorationCapabilities {
                    kind: WindowKind::Normal,
                    is_guest: false,
                    supports_csd: true,
                    preference: DecorationPreference::PreferClientSide,
                    wants_frameless_overlay: false,
                    has_titlebar_move_resize: true,
                    has_close_affordance: true,
                    is_fullscreen: false,
                },
            )
            .unwrap();
        decorations
            .negotiate_window(
                HostWindowId(cycle * 10 + 2),
                guest_owner.clone(),
                "Guest",
                DecorationCapabilities::from_v2_surface(
                    true,
                    META_FLAG_RESIZABLE,
                    WindowKind::Normal,
                    true,
                    false,
                ),
            )
            .unwrap();

        // Exit native run -> its tray, hotkey, and decoration vanish, unblocking guest's contested chord!
        assert_eq!(trays.reclaim_run(native_run), 1);
        assert_eq!(hotkeys.reclaim_run(native_run), 1);
        assert_eq!(decorations.reclaim_run(native_run), 1);
        assert_eq!(hotkeys.conflicts().len(), 0);

        let snap = focus_guest("scratch");
        match hotkeys.dispatch(
            HotkeyModifiers {
                ctrl: true,
                shift: true,
                ..HotkeyModifiers::none()
            },
            "y",
            &snap,
        ) {
            Some(HotkeyDispatchTarget::App {
                owner, action_id, ..
            }) => {
                assert_eq!(owner, guest_owner);
                assert_eq!(action_id, "g:go");
            }
            other => panic!("expected unblocked guest hotkey on cycle {cycle}, got {other:?}"),
        }

        // Exit guest session -> zero zombie tray items, zero leaked hotkeys, zero decorations!
        assert_eq!(trays.reclaim_guest_session(guest_binding), 1);
        assert_eq!(hotkeys.reclaim_guest_session(guest_binding), 1);
        assert_eq!(decorations.reclaim_guest_session(guest_binding), 1);

        assert_eq!(trays.items().len(), 1);
        assert_eq!(trays.items()[0].id, persistent_tray);
        assert_eq!(hotkeys.app_hotkeys().len(), 1);
        assert_eq!(decorations.entries().len(), 0);
    }
}

#[test]
fn global_hotkey_security_gates_conflicts_user_overrides_and_guest_intercept() {
    let mut broker = GlobalHotkeyBroker::default();
    let app_one = DesktopOwner::NativeRun {
        run_id: RunId(50),
        app_id: String::from("tool.capture"),
    };
    let app_two = DesktopOwner::NativeRun {
        run_id: RunId(51),
        app_id: String::from("tool.notes"),
    };

    // 1. OS security chords and unmodified typing/Escape keys are rejected fail-closed.
    let forbidden = [
        (
            HotkeyModifiers {
                meta: true,
                ..HotkeyModifiers::none()
            },
            "l",
        ),
        (
            HotkeyModifiers {
                ctrl: true,
                alt: true,
                ..HotkeyModifiers::none()
            },
            "delete",
        ),
        (
            HotkeyModifiers {
                ctrl: true,
                alt: true,
                ..HotkeyModifiers::none()
            },
            "f1",
        ),
        (
            HotkeyModifiers {
                ctrl: true,
                shift: true,
                ..HotkeyModifiers::none()
            },
            "escape",
        ),
        (HotkeyModifiers::none(), "a"),
        (HotkeyModifiers::none(), "escape"),
    ];
    for (mods, key) in forbidden {
        let res = broker.register_app_hotkey(
            app_one.clone(),
            AppHotkeyRequest {
                binding_id: String::from("hijack"),
                action_id: String::from("hijack:act"),
                chord: chord(mods, key),
                intercept_in_guest: true,
            },
        );
        assert!(res.is_err(), "expected security rejection for {key}");
    }

    // Even a user override or corrupt override store cannot assign a reserved security chord.
    let sec_override = broker.set_user_override(UserHotkeyOverride {
        stable_owner_key: app_one.stable_key(),
        binding_id: String::from("grab"),
        chord: chord(
            HotkeyModifiers {
                meta: true,
                ..HotkeyModifiers::none()
            },
            "l",
        ),
        intercept_in_guest: None,
    });
    assert!(matches!(
        sec_override,
        Err(HotkeyError::ReservedSecurityChord(_))
    ));

    // Also custom lock screen chord set via system hotkeys immediately protects that chord.
    let mut sys_custom = default_hotkeys();
    sys_custom.push(HotkeyBinding {
        id: String::from("custom-lock"),
        chord: chord(
            HotkeyModifiers {
                ctrl: true,
                alt: true,
                ..HotkeyModifiers::none()
            },
            "l",
        ),
        action: HotkeyAction::LockScreen,
        intercept_in_guest: true,
    });
    broker.set_system_hotkeys(sys_custom);
    assert!(matches!(
        broker.register_app_hotkey(
            app_one.clone(),
            AppHotkeyRequest {
                binding_id: String::from("grab-custom-lock"),
                action_id: String::from("x"),
                chord: chord(
                    HotkeyModifiers {
                        ctrl: true,
                        alt: true,
                        ..HotkeyModifiers::none()
                    },
                    "l",
                ),
                intercept_in_guest: true,
            },
        ),
        Err(HotkeyError::ReservedSecurityChord(_))
    ));
    broker.set_system_hotkeys(default_hotkeys());

    // 2. Non-security system conflict detection (`PrintScreen` held by default "screenshot").
    let contested_app = broker
        .register_app_hotkey(
            app_one.clone(),
            AppHotkeyRequest {
                binding_id: String::from("region-grab"),
                action_id: String::from("capture:region"),
                chord: chord(HotkeyModifiers::none(), "printscreen"),
                intercept_in_guest: true,
            },
        )
        .unwrap();
    assert!(!contested_app.is_active());
    assert!(matches!(
        contested_app.status,
        HotkeyBindStatus::Conflicted {
            blocked_by: HotkeyConflictSource::SystemBinding { .. }
        }
    ));
    assert_eq!(broker.conflicts().len(), 1);

    // Without user override, PrintScreen still dispatches to System Screenshot.
    let snap_native = focus_native("editor");
    match broker.dispatch(HotkeyModifiers::none(), "printscreen", &snap_native) {
        Some(HotkeyDispatchTarget::System(b)) => assert_eq!(b.id, "screenshot"),
        other => panic!("expected system screenshot, got {other:?}"),
    }

    // 3. User override grants explicit precedence to app_one over non-security system shortcut
    // and persists cleanly through CRC32 encoding/decoding!
    let ov = UserHotkeyOverride {
        stable_owner_key: app_one.stable_key(),
        binding_id: String::from("region-grab"),
        chord: chord(HotkeyModifiers::none(), "printscreen"),
        intercept_in_guest: Some(true),
    };
    let encoded = encode_overrides(core::slice::from_ref(&ov)).unwrap();
    let decoded = decode_overrides(&encoded, &default_hotkeys()).unwrap();
    assert_eq!(decoded, vec![ov]);
    let tampered = encoded.replace("printscreen", "super+l");
    assert!(decode_overrides(&tampered, &default_hotkeys()).is_err());

    // Simulated restart: fresh broker loads saved overrides BEFORE app restarts with new RunId(99).
    let mut rebooted = GlobalHotkeyBroker::default();
    rebooted.load_overrides(decoded.clone()).unwrap();
    let restarted_owner = DesktopOwner::NativeRun {
        run_id: RunId(99),
        app_id: String::from("tool.capture"),
    };
    let rebound = rebooted
        .register_app_hotkey(
            restarted_owner.clone(),
            AppHotkeyRequest {
                binding_id: String::from("region-grab"),
                action_id: String::from("capture:region"),
                chord: chord(
                    HotkeyModifiers {
                        ctrl: true,
                        shift: true,
                        ..HotkeyModifiers::none()
                    },
                    "r",
                ),
                intercept_in_guest: false,
            },
        )
        .unwrap();
    assert_eq!(
        rebound.effective_chord,
        chord(HotkeyModifiers::none(), "printscreen")
    );
    assert!(matches!(
        rebound.status,
        HotkeyBindStatus::ActiveOverridden { .. }
    ));

    broker.load_overrides(decoded).unwrap();
    let app_one_entry = broker
        .app_hotkeys()
        .iter()
        .find(|e| e.id == contested_app.id)
        .unwrap();
    assert!(matches!(
        app_one_entry.status,
        HotkeyBindStatus::ActiveOverridden { .. }
    ));

    // Dispatch inside a focused guest now delivers to app_one (`intercept_in_guest = true`).
    let snap_guest = focus_guest("browser-sandbox");
    match broker.dispatch(HotkeyModifiers::none(), "printscreen", &snap_guest) {
        Some(HotkeyDispatchTarget::App {
            owner,
            action_id,
            intercept_in_guest,
            ..
        }) => {
            assert_eq!(owner, app_one);
            assert_eq!(action_id, "capture:region");
            assert!(intercept_in_guest);
        }
        other => panic!("expected user-overridden app shortcut in guest, got {other:?}"),
    }

    // 4. App-local shortcut with `intercept_in_guest = false` runs on native focus and yields cleanly to guest focus.
    let local_mods = HotkeyModifiers {
        ctrl: true,
        alt: true,
        ..HotkeyModifiers::none()
    };
    let app_two_entry = broker
        .register_app_hotkey(
            app_two.clone(),
            AppHotkeyRequest {
                binding_id: String::from("quick-note"),
                action_id: String::from("notes:toggle"),
                chord: chord(local_mods, "n"),
                intercept_in_guest: false,
            },
        )
        .unwrap();
    assert!(app_two_entry.is_active());
    assert!(matches!(
        broker.dispatch(local_mods, "n", &snap_native),
        Some(HotkeyDispatchTarget::App { .. })
    ));
    assert_eq!(broker.dispatch(local_mods, "n", &snap_guest), None);

    // Non-security system shortcut `OpenBuiltin` / `Alt+Space` remains untouched when no override targets it.
    assert!(matches!(
        broker.dispatch(
            HotkeyModifiers {
                alt: true,
                ..HotkeyModifiers::none()
            },
            "space",
            &snap_guest
        ),
        Some(HotkeyDispatchTarget::System(b)) if b.action == HotkeyAction::OpenLauncher
    ));
    assert_ne!(HotkeyAction::OpenBuiltin(BuiltinBootApp::Files).label(), "");
}

#[test]
fn csd_ssd_decoration_negotiation_preserves_container_safety_invariants() {
    let policy = DecorationPolicy::default();

    // Guest Wayland/X11 client advertising CSD + move/resize/close gets CSD without duplicate OS titlebar,
    // while retaining OS container boundary indicator, clipboard control, and emergency close.
    let guest_csd = negotiate_decoration(
        DecorationCapabilities {
            kind: WindowKind::Normal,
            is_guest: true,
            supports_csd: true,
            preference: DecorationPreference::PreferClientSide,
            wants_frameless_overlay: false,
            has_titlebar_move_resize: true,
            has_close_affordance: true,
            is_fullscreen: false,
        },
        policy,
    );
    assert_eq!(guest_csd.mode, DecorationMode::ClientSide);
    assert!(!guest_csd.draw_os_titlebar);
    assert!(guest_csd.os_boundary_indicator);
    assert!(guest_csd.clipboard_control_available);
    assert!(guest_csd.emergency_close_affordance);
    assert!(guest_csd.host_resize_affordance);
    assert!(guest_csd.host_drag_move_allowed);
    assert_eq!(guest_csd.fallback_reason, None);

    // Guest client attempting to claim frameless overlay or missing move/resize controls falls back to SSD.
    let incomplete_guest = negotiate_decoration(
        DecorationCapabilities {
            kind: WindowKind::Normal,
            is_guest: true,
            supports_csd: true,
            preference: DecorationPreference::PreferClientSide,
            wants_frameless_overlay: true,
            has_titlebar_move_resize: false,
            has_close_affordance: true,
            is_fullscreen: false,
        },
        policy,
    );
    assert_eq!(incomplete_guest.mode, DecorationMode::ServerSide);
    assert!(incomplete_guest.draw_os_titlebar);
    assert!(incomplete_guest.os_boundary_indicator);
    assert_eq!(
        incomplete_guest.fallback_reason,
        Some(DecorationFallbackReason::MissingClientControls)
    );

    // Native transparent overlay (`wants_frameless_overlay = true, is_guest = false`) gets borderless CSD.
    let native_overlay = negotiate_decoration(
        DecorationCapabilities {
            kind: WindowKind::Normal,
            is_guest: false,
            supports_csd: false,
            preference: DecorationPreference::NoPreference,
            wants_frameless_overlay: true,
            has_titlebar_move_resize: false,
            has_close_affordance: true,
            is_fullscreen: false,
        },
        policy,
    );
    assert_eq!(native_overlay.mode, DecorationMode::ClientSide);
    assert!(!native_overlay.draw_os_titlebar);
    assert!(!native_overlay.os_boundary_indicator);
    assert!(native_overlay.clipboard_control_available);
    assert!(native_overlay.emergency_close_affordance);

    // Strict host policy disabling guest CSD overrides client preference to ServerSide cleanly.
    let strict_policy = DecorationPolicy {
        allow_guest_csd: false,
        default_csd_when_capable: true,
    };
    let forced_ssd = negotiate_decoration(
        DecorationCapabilities {
            kind: WindowKind::Normal,
            is_guest: true,
            supports_csd: true,
            preference: DecorationPreference::PreferClientSide,
            wants_frameless_overlay: false,
            has_titlebar_move_resize: true,
            has_close_affordance: true,
            is_fullscreen: false,
        },
        strict_policy,
    );
    assert_eq!(forced_ssd.mode, DecorationMode::ServerSide);
    assert!(forced_ssd.draw_os_titlebar);
    assert!(forced_ssd.os_boundary_indicator);
    assert_eq!(
        forced_ssd.fallback_reason,
        Some(DecorationFallbackReason::PolicyDisallowsGuestCsd)
    );
}
