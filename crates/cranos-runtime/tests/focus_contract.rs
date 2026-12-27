use cranos_runtime::focus_contract::{
    ActivationTarget, AppCapabilities, GrabDismissGate, GrabDismissOutcome, HostWindowId,
    KeyDownDecision, KeyDownInput, KeyRecipient, KeyRecipientTracker, KeyUpDecision,
    MenuClickToken, MenuOwnerId, ModalScope, NotificationClickResult, NotificationId,
    PointerButtonCode, RunId, ShellFocusState, V2WindowEntry, WindowKind, build_v2_dock_tasks,
    capture_focused_owner_chain, compute_dock_layout, is_last_window, purge_v2_session_windows,
    put_windows_away, resolve_blocking_modal, resolve_global_bar_app_label,
    resolve_v2_focus_after_sync, topmost_v2_window, window_group, window_of_session,
};

#[test]
fn focus_a_to_b_to_a_rejects_stale_menu_click_with_unchanged_menu_rev() {
    let mut shell = ShellFocusState::new();
    let native_run = shell.start_run(
        "native_fixture",
        "Fixture Editor",
        1,
        true,
        AppCapabilities {
            can_new_window: true,
            can_reactivate: true,
        },
    );
    let guest_run = shell.start_run(
        "linux_chrome",
        "Google Chrome",
        1,
        false,
        AppCapabilities::default(),
    );

    let menu_owner = MenuOwnerId(42);
    let win_a = shell
        .map_window(
            native_run,
            0,
            WindowKind::Normal,
            ModalScope::None,
            false,
            false,
            Some(menu_owner),
        )
        .unwrap();
    let win_b = shell
        .map_window(
            guest_run,
            0,
            WindowKind::Normal,
            ModalScope::None,
            true,
            true,
            None,
        )
        .unwrap();

    // Focus native window A and open its menu bar popover at Cranpose menu_rev=7.
    shell.focus_window(win_a);
    let snap_a1 = shell.snapshot(7);
    assert_eq!(snap_a1.focused_label.as_deref(), Some("Fixture Editor"));
    assert_eq!(snap_a1.menu_owner, Some(menu_owner));
    let stale_token = MenuClickToken {
        owner: menu_owner,
        focus_gen: snap_a1.focus_gen,
        menu_rev: snap_a1.menu_rev,
    };

    // Switch focus to Guest B -> Global Bar shows Guest B label, NOT native MenuBar.
    shell.focus_window(win_b);
    let snap_b = shell.snapshot(7);
    assert_eq!(snap_b.focused_label.as_deref(), Some("Google Chrome"));
    assert_eq!(snap_b.menu_owner, None);
    assert!(!shell.validate_menu_click(stale_token, 7));

    // Switch back to native A while the exact same Cranpose menu_rev=7 stays mounted.
    shell.focus_window(win_a);
    let snap_a2 = shell.snapshot(7);
    assert_eq!(snap_a2.menu_owner, Some(menu_owner));
    assert_ne!(snap_a2.focus_gen, snap_a1.focus_gen);
    // Delayed click from first A MUST still fail!
    assert!(!shell.validate_menu_click(stale_token, 7));
    // Fresh token from second A succeeds.
    let fresh_token = MenuClickToken {
        owner: menu_owner,
        focus_gen: snap_a2.focus_gen,
        menu_rev: 7,
    };
    assert!(shell.validate_menu_click(fresh_token, 7));
}

#[test]
fn shortcuts_key_down_recipient_repeat_suppression_and_blur_release() {
    let mut shell = ShellFocusState::new();
    let native_run = shell.start_run(
        "native_fixture",
        "Fixture",
        1,
        true,
        AppCapabilities::default(),
    );
    let guest_run = shell.start_run(
        "linux_app",
        "Guest App",
        1,
        false,
        AppCapabilities::default(),
    );

    let win_native = shell
        .map_window(
            native_run,
            0,
            WindowKind::Normal,
            ModalScope::None,
            false,
            false,
            Some(MenuOwnerId(10)),
        )
        .unwrap();
    let win_guest = shell
        .map_window(
            guest_run,
            0,
            WindowKind::Normal,
            ModalScope::None,
            true,
            false,
            None,
        )
        .unwrap();

    shell.focus_window(win_guest);
    let snap_guest = shell.snapshot(1);
    let mut tracker = KeyRecipientTracker::new();

    // 1. Alt+L with intercept_in_guest=false passes through to guest (not stolen by host).
    const KEY_L: u32 = 38;
    assert_eq!(
        tracker.on_key_down(
            KeyDownInput {
                key_code: KEY_L,
                is_repeat: false,
                matches_host_global: true,
                one_shot_global: true,
                intercept_in_guest: false,
                matches_focused_menu_shortcut: false,
            },
            &snap_guest,
        ),
        KeyDownDecision::DeliverToGuest(win_guest)
    );
    assert!(tracker.is_held(KEY_L));
    assert_eq!(
        tracker.on_key_up(KEY_L),
        KeyUpDecision::DeliverToGuest(win_guest)
    );
    assert!(!tracker.is_held(KEY_L));

    // 2. PrintScreen with intercept_in_guest=true fires ONCE, suppresses repeat, consumes key-up.
    const KEY_PRTSCR: u32 = 99;
    assert_eq!(
        tracker.on_key_down(
            KeyDownInput {
                key_code: KEY_PRTSCR,
                is_repeat: false,
                matches_host_global: true,
                one_shot_global: true,
                intercept_in_guest: true,
                matches_focused_menu_shortcut: false,
            },
            &snap_guest,
        ),
        KeyDownDecision::InvokeHostGlobal
    );
    assert_eq!(
        tracker.on_key_down(
            KeyDownInput {
                key_code: KEY_PRTSCR,
                is_repeat: tracker.is_held(KEY_PRTSCR),
                matches_host_global: true,
                one_shot_global: true,
                intercept_in_guest: true,
                matches_focused_menu_shortcut: false,
            },
            &snap_guest,
        ),
        KeyDownDecision::Swallow
    );
    assert_eq!(tracker.on_key_up(KEY_PRTSCR), KeyUpDecision::Swallow);

    // 3. Ctrl+S while guest focused goes to guest, NEVER stolen by unfocused native MenuBar.
    const KEY_S: u32 = 31;
    assert_eq!(
        tracker.on_key_down(
            KeyDownInput {
                key_code: KEY_S,
                is_repeat: false,
                matches_host_global: false,
                one_shot_global: false,
                intercept_in_guest: false,
                matches_focused_menu_shortcut: true,
            },
            &snap_guest,
        ),
        KeyDownDecision::DeliverToGuest(win_guest)
    );
    // Focus shifts to native while KEY_S is still held -> blur releases KEY_S strictly to guest,
    // and the subsequent physical KeyUp never leaks into win_native.
    let released = tracker.release_for_blur(win_guest);
    assert_eq!(
        released,
        vec![(KEY_S, KeyRecipient::GuestWindow(win_guest))]
    );
    shell.focus_window(win_native);
    assert_eq!(tracker.on_key_up(KEY_S), KeyUpDecision::Swallow);

    // 4. Now that native window owns focus, Ctrl+S triggers its focused MenuBar shortcut.
    let snap_native = shell.snapshot(1);
    assert_eq!(
        tracker.on_key_down(
            KeyDownInput {
                key_code: KEY_S,
                is_repeat: false,
                matches_host_global: false,
                one_shot_global: false,
                intercept_in_guest: false,
                matches_focused_menu_shortcut: true,
            },
            &snap_native,
        ),
        KeyDownDecision::InvokeFocusedMenuBar(win_native)
    );

    // 5. The lock screen takes the keys, so the release of its own shortcut does not come here. The
    // same shortcut works again later. The guest still gets the release of its key.
    const KEY_A: u32 = 30;
    let press = |tracker: &KeyRecipientTracker, key_code, matches_host_global| KeyDownInput {
        key_code,
        is_repeat: tracker.is_held(key_code),
        matches_host_global,
        one_shot_global: true,
        intercept_in_guest: true,
        matches_focused_menu_shortcut: false,
    };
    let input = press(&tracker, KEY_A, false);
    assert_eq!(
        tracker.on_key_down(input, &snap_guest),
        KeyDownDecision::DeliverToGuest(win_guest)
    );
    for _ in 0..2 {
        let input = press(&tracker, KEY_L, true);
        assert_eq!(
            tracker.on_key_down(input, &snap_guest),
            KeyDownDecision::InvokeHostGlobal
        );
        tracker.forget_host_keys();
    }
    assert_eq!(
        tracker.release_for_blur(win_guest),
        vec![(KEY_A, KeyRecipient::GuestWindow(win_guest))]
    );
}

#[test]
fn document_modal_blocks_only_parent_and_popup_is_excluded_from_dock() {
    let mut shell = ShellFocusState::new();
    let run_ed = shell.start_run("editor", "Editor", 1, false, AppCapabilities::default());
    let run_other = shell.start_run("browser", "Browser", 1, false, AppCapabilities::default());

    let doc1 = shell
        .map_window(
            run_ed,
            0,
            WindowKind::Normal,
            ModalScope::None,
            true,
            false,
            None,
        )
        .unwrap();
    let doc2 = shell
        .map_window(
            run_ed,
            0,
            WindowKind::Normal,
            ModalScope::None,
            true,
            false,
            None,
        )
        .unwrap();
    let browser = shell
        .map_window(
            run_other,
            0,
            WindowKind::Normal,
            ModalScope::None,
            true,
            true,
            None,
        )
        .unwrap();

    // Document-scoped modal on doc1: blocks doc1, leaves doc2 and browser completely usable!
    let save_modal = shell
        .map_window(
            run_ed,
            0,
            WindowKind::Dialog,
            ModalScope::Window(doc1),
            true,
            false,
            None,
        )
        .unwrap();
    assert!(shell.is_modal_blocked(doc1));
    assert!(!shell.is_modal_blocked(doc2));
    assert!(!shell.is_modal_blocked(browser));

    // Clicking blocked doc1 redirects focus & input to save_modal.
    assert_eq!(shell.focus_window(doc1), Some(save_modal));
    assert_eq!(shell.snapshot(1).effective_target, Some(save_modal));

    // Clicking sibling doc2 focuses doc2 directly without modal interference.
    assert_eq!(shell.focus_window(doc2), Some(doc2));
    assert_eq!(shell.snapshot(1).effective_target, Some(doc2));

    // Context menu popup never shows as an independent Dock window.
    let popup = shell
        .map_window(
            run_ed,
            0,
            WindowKind::Popup,
            ModalScope::None,
            true,
            true,
            None,
        )
        .unwrap();
    let dock_wins = shell.dock_windows_for_app("editor");
    assert!(!dock_wins.contains(&popup));
    assert!(dock_wins.contains(&doc1));
    assert!(dock_wins.contains(&doc2));

    // Unmapping modal unblocks doc1 cleanly.
    assert!(shell.unmap_window(save_modal));
    assert!(!shell.is_modal_blocked(doc1));
}

#[test]
fn close_to_tray_preserves_run_and_notification_expires_on_run_exit() {
    let mut shell = ShellFocusState::new();
    let tray_run = shell.start_run(
        "native_tray_app",
        "Tray Fixture",
        1,
        true,
        AppCapabilities {
            can_new_window: false,
            can_reactivate: true,
        },
    );
    let win = shell
        .map_window(
            tray_run,
            1,
            WindowKind::Normal,
            ModalScope::None,
            false,
            false,
            Some(MenuOwnerId(77)),
        )
        .unwrap();

    // Cross-workspace activation raises window on workspace 1 even while on workspace 0.
    shell.set_active_workspace(0);
    assert_eq!(
        shell.resolve_activation("native_tray_app"),
        ActivationTarget::RaiseWindow {
            window_id: win,
            workspace: 1,
            run_id: tray_run,
        }
    );

    let notif = NotificationId(500);
    assert!(shell.bind_notification(notif, tray_run));

    // Close window to tray -> run stays alive with 0 windows; Dock reactivates exact run.
    assert!(shell.unmap_window(win));
    assert!(shell.run(tray_run).is_some());
    assert_eq!(
        shell.resolve_activation("native_tray_app"),
        ActivationTarget::ReactivateRun(tray_run)
    );
    assert_eq!(
        shell.click_notification(notif),
        NotificationClickResult::ActivateRun {
            run_id: tray_run,
            window_id: None,
        }
    );

    // Once the run exits, the notification expires (never targets a new run), while Dock launches fresh.
    shell.exit_run(tray_run);
    assert_eq!(
        shell.click_notification(notif),
        NotificationClickResult::Expired
    );
    assert_eq!(
        shell.resolve_activation("native_tray_app"),
        ActivationTarget::LaunchFresh
    );
}

#[test]
fn pointer_button_codes_preserve_left_right_and_middle() {
    assert_eq!(PointerButtonCode::from_host_index(0).linux_code(), 272);
    assert_eq!(PointerButtonCode::from_host_index(1).linux_code(), 273);
    assert_eq!(PointerButtonCode::from_host_index(2).linux_code(), 274);
    assert_eq!(PointerButtonCode::from_host_index(3).linux_code(), 275);
    assert_eq!(PointerButtonCode::from_host_index(4).linux_code(), 276);
}

#[test]
fn grabbed_popup_outside_click_consumes_press_and_release_before_underlying_counter() {
    fn dispatch_click(
        gate: &mut GrabDismissGate,
        popup_grabbing: &mut bool,
        underlying_press_seen: &mut bool,
        underlying_button_clicks: &mut u32,
        inside_popup: bool,
    ) {
        match gate.on_button(0, true, *popup_grabbing, inside_popup) {
            GrabDismissOutcome::DismissAndConsumePress => {
                *popup_grabbing = false;
            }
            GrabDismissOutcome::ConsumeRelease => {}
            GrabDismissOutcome::Dispatch => {
                if !inside_popup {
                    *underlying_press_seen = true;
                }
            }
        }
        match gate.on_button(0, false, *popup_grabbing, inside_popup) {
            GrabDismissOutcome::DismissAndConsumePress | GrabDismissOutcome::ConsumeRelease => {}
            GrabDismissOutcome::Dispatch => {
                if !inside_popup && *underlying_press_seen {
                    *underlying_button_clicks += 1;
                    *underlying_press_seen = false;
                }
            }
        }
    }

    let mut gate = GrabDismissGate::new();
    let mut popup_grabbing = true;
    let mut underlying_button_clicks = 0u32;
    let mut underlying_press_seen = false;

    // Click inside grabbed popup dispatches normally and keeps popup open.
    dispatch_click(
        &mut gate,
        &mut popup_grabbing,
        &mut underlying_press_seen,
        &mut underlying_button_clicks,
        true,
    );
    assert!(popup_grabbing);
    assert_eq!(underlying_button_clicks, 0);

    // 1st outside click over underlying native or v2 counter button: dismisses popup and leaves counter at 0!
    dispatch_click(
        &mut gate,
        &mut popup_grabbing,
        &mut underlying_press_seen,
        &mut underlying_button_clicks,
        false,
    );
    assert!(!popup_grabbing);
    assert!(!underlying_press_seen);
    assert_eq!(underlying_button_clicks, 0);
    assert!(!gate.has_suppressed_buttons());

    // 2nd click over the same underlying button: increments counter exactly once!
    dispatch_click(
        &mut gate,
        &mut popup_grabbing,
        &mut underlying_press_seen,
        &mut underlying_button_clicks,
        false,
    );
    assert_eq!(underlying_button_clicks, 1);
}

#[test]
fn global_menu_bar_uses_installed_app_label_not_document_title() {
    let bar_a = resolve_global_bar_app_label(
        Some("Editor A"),
        Some("Shared: desktop"),
        Some("org.example.editor"),
    );
    let bar_b = resolve_global_bar_app_label(
        Some("Viewer B"),
        Some("Shared: desktop"),
        Some("org.example.viewer"),
    );
    assert_eq!(bar_a, "Editor A");
    assert_eq!(bar_b, "Viewer B");
    assert_ne!(bar_a, bar_b);

    assert_eq!(
        resolve_global_bar_app_label(None, Some("Google Chrome"), Some("google-chrome")),
        "Google Chrome"
    );
    assert_eq!(
        resolve_global_bar_app_label(
            None,
            Some("Shared: desktop"),
            Some("org.keepassxc.KeePassXC")
        ),
        "org.keepassxc.KeePassXC"
    );
}

fn v2_win_scoped(
    id: u64,
    (session_id, run_id): (u64, u64),
    parent: Option<u64>,
    kind: WindowKind,
    modal_scope: ModalScope,
    app: &str,
    title: &str,
) -> V2WindowEntry {
    V2WindowEntry {
        host_id: HostWindowId(id),
        session_id,
        run_id: RunId(run_id),
        parent_host_id: parent.map(HostWindowId),
        kind,
        modal_scope,
        app_label: String::from(app),
        title: String::from(title),
        hidden: false,
    }
}

fn v2_win(
    id: u64,
    parent: Option<u64>,
    kind: WindowKind,
    modal_scope: ModalScope,
    app: &str,
    title: &str,
) -> V2WindowEntry {
    v2_win_scoped(id, (1, 1), parent, kind, modal_scope, app, title)
}

#[test]
fn v2_modal_close_restores_owner_over_later_sibling_and_dock_raises_active_modal() {
    let owner = HostWindowId(1000);
    let sibling = HostWindowId(1001);
    let modal = HostWindowId(1002);

    // Owner A mapped, later sibling B mapped above A, then modal M on A is focused.
    let before = vec![
        v2_win(
            1000,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Note 1",
        ),
        v2_win(
            1001,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Note 2",
        ),
        v2_win(
            1002,
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(owner),
            "Editor",
            "Save Changes?",
        ),
    ];

    // Dock entries cover only ordinary top-level windows (A and B, never modal M).
    let tasks = build_v2_dock_tasks(&before, Some(modal), 9);
    assert_eq!(tasks.len(), 2);
    assert_eq!(tasks[0].host_id, owner);
    assert_eq!(tasks[0].effective_target_id, modal);
    assert!(tasks[0].blocked_by_modal);
    assert!(
        tasks[0].focused,
        "owner Dock task highlights while its modal holds focus"
    );
    assert_eq!(tasks[0].dock_label, "Note 1");
    assert_eq!(tasks[1].host_id, sibling);
    assert_eq!(tasks[1].effective_target_id, sibling);
    assert!(!tasks[1].blocked_by_modal);
    assert!(!tasks[1].focused);
    assert_eq!(tasks[1].dock_label, "Note 2");

    // Selecting blocked owner A resolves directly to active modal M.
    assert_eq!(resolve_blocking_modal(&before, owner), modal);

    // Capture focused owner chain BEFORE removal, then remove modal M.
    let chain = capture_focused_owner_chain(&before, Some(modal));
    assert_eq!(chain, vec![owner]);
    let after_modal_close = vec![before[0].clone(), before[1].clone()];
    // Even though sibling B sits above owner A in z-order, closing modal M restores focus to owner A!
    assert_eq!(
        resolve_v2_focus_after_sync(&after_modal_close, Some(modal), &chain, &[]),
        Some(owner)
    );
    let tasks_after = build_v2_dock_tasks(&after_modal_close, Some(owner), 9);
    assert_eq!(tasks_after.len(), 2);
    assert!(!tasks_after[0].blocked_by_modal);
    assert_eq!(tasks_after[0].effective_target_id, owner);
    assert!(tasks_after[0].focused);
}

#[test]
fn v2_nested_and_stacked_modals_respect_remaining_modal_and_avoid_background_focus_theft() {
    let owner = HostWindowId(1000);
    let sibling = HostWindowId(1001);
    let modal1 = HostWindowId(1002);
    let modal2 = HostWindowId(1003);

    // Case 1: Two modals stacked on owner A (M1 blocks A, M2 blocks A). Closing M2 must focus M1.
    let stacked = vec![
        v2_win(
            1000,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Draft",
        ),
        v2_win(
            1001,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Calc",
            "Calculator",
        ),
        v2_win(
            1002,
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(owner),
            "Editor",
            "Find",
        ),
        v2_win(
            1003,
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(owner),
            "Editor",
            "Confirm",
        ),
    ];
    let chain_m2 = capture_focused_owner_chain(&stacked, Some(modal2));
    assert_eq!(chain_m2, vec![owner]);
    let after_m2 = vec![stacked[0].clone(), stacked[1].clone(), stacked[2].clone()];
    assert_eq!(
        resolve_v2_focus_after_sync(&after_m2, Some(modal2), &chain_m2, &[]),
        Some(modal1),
        "remaining modal on owner must take focus instead of blocked owner"
    );

    // Case 2: Nested modal M2 -> M1 -> A; both M2 and M1 unmap in one tick -> restores nearest surviving owner A.
    let nested = vec![
        v2_win(
            1000,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Draft",
        ),
        v2_win(
            1001,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Calc",
            "Calculator",
        ),
        v2_win(
            1002,
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(owner),
            "Editor",
            "Prefs",
        ),
        v2_win(
            1003,
            Some(1002),
            WindowKind::Dialog,
            ModalScope::Window(modal1),
            "Editor",
            "Confirm",
        ),
    ];
    assert_eq!(resolve_blocking_modal(&nested, owner), modal2);
    let chain_nested = capture_focused_owner_chain(&nested, Some(modal2));
    assert_eq!(chain_nested, vec![modal1, owner]);
    let after_both = vec![nested[0].clone(), nested[1].clone()];
    assert_eq!(
        resolve_v2_focus_after_sync(&after_both, Some(modal2), &chain_nested, &[]),
        Some(owner)
    );

    // Case 3: Background modal M1 closes while sibling B is focused -> ZERO focus theft!
    let bg_before = vec![
        v2_win(
            1000,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Draft",
        ),
        v2_win(
            1002,
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(owner),
            "Editor",
            "Prefs",
        ),
        v2_win(
            1001,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Calc",
            "Calculator",
        ),
    ];
    let chain_sib = capture_focused_owner_chain(&bg_before, Some(sibling));
    let bg_after = vec![bg_before[0].clone(), bg_before[2].clone()];
    assert_eq!(
        resolve_v2_focus_after_sync(&bg_after, Some(sibling), &chain_sib, &[]),
        Some(sibling),
        "closing a background modal must never steal focus from the active sibling"
    );

    // Case 4: Closing sibling B while only blocked owner A + modal M1 remain redirects to M1.
    let only_owner_and_modal = vec![
        v2_win(
            1002,
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(owner),
            "Editor",
            "Prefs",
        ),
        v2_win(
            1000,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Draft",
        ),
    ];
    assert_eq!(
        resolve_v2_focus_after_sync(&only_owner_and_modal, Some(sibling), &[], &[]),
        Some(modal1)
    );

    // Case 5: Native window has focus (`prev_focused == None`); background modal M1 closes -> stays None (no focus theft!).
    assert_eq!(
        resolve_v2_focus_after_sync(&bg_after, None, &[], &[]),
        None,
        "closing a background guest modal must never steal focus from a native window"
    );

    // Case 6: Background modal M1 maps for unfocused owner A while sibling B or native is focused -> no focus theft!
    assert_eq!(
        resolve_v2_focus_after_sync(&bg_before, Some(sibling), &[], &[modal1]),
        Some(sibling),
        "opening a modal on an unfocused background owner must not steal focus from active sibling"
    );
    assert_eq!(
        resolve_v2_focus_after_sync(&bg_before, None, &[], &[modal1]),
        None,
        "opening a modal on an unfocused background owner must not steal focus from a native window"
    );
}

#[test]
fn dock_layout_keeps_one_place_for_the_overflow_list() {
    let shown = |p: cranos_runtime::focus_contract::DockLayoutPlan| {
        (
            p.vis_kept,
            p.vis_dynamic_apps,
            p.vis_running_native,
            p.vis_v2_tasks,
        )
    };
    // Everything fits, also when the dock is exactly full.
    assert_eq!(shown(compute_dock_layout(17, 3, 7, 2, 0)), (3, 7, 2, 0));
    assert_eq!(shown(compute_dock_layout(17, 3, 7, 2, 4)), (3, 7, 2, 4));

    // One more window than places: the last place opens the list with the two hidden windows.
    assert_eq!(shown(compute_dock_layout(17, 3, 7, 2, 5)), (3, 7, 2, 3));

    // The kept programs go first, then the built-in apps, native processes and guest windows.
    assert_eq!(shown(compute_dock_layout(10, 3, 4, 2, 3)), (3, 4, 1, 0));
    assert_eq!(shown(compute_dock_layout(5, 3, 1, 1, 1)), (3, 0, 0, 0));

    // More kept programs than places. The launcher and the list keep their places.
    assert_eq!(shown(compute_dock_layout(17, 16, 0, 0, 0)), (16, 0, 0, 0));
    assert_eq!(shown(compute_dock_layout(17, 17, 0, 0, 0)), (15, 0, 0, 0));
    assert_eq!(shown(compute_dock_layout(17, 16, 0, 0, 1)), (15, 0, 0, 0));
    assert_eq!(shown(compute_dock_layout(2, 3, 1, 0, 0)), (0, 0, 0, 0));
}

#[test]
fn foreground_modal_close_with_concurrent_background_or_owner_modal_map() {
    let a = HostWindowId(1);
    let b = HostWindowId(2);
    let m3 = HostWindowId(3);
    let m4 = HostWindowId(4);

    let before = [
        v2_win(
            1,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Doc A",
        ),
        v2_win(
            2,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Doc B",
        ),
        v2_win(
            3,
            Some(1),
            WindowKind::Dialog,
            ModalScope::Window(a),
            "Editor",
            "Dialog 3",
        ),
    ];
    let chain = capture_focused_owner_chain(&before, Some(m3));
    assert_eq!(chain, vec![a]);

    // Modal 3 closes while unrelated background owner B maps modal 4 in the same sync tick:
    // owner A must regain focus instead of background modal 4 stealing it!
    let after_bg_modal = [
        before[0].clone(),
        before[1].clone(),
        v2_win(
            4,
            Some(2),
            WindowKind::Dialog,
            ModalScope::Window(b),
            "Editor",
            "Dialog 4",
        ),
    ];
    assert_eq!(
        resolve_v2_focus_after_sync(&after_bg_modal, Some(m3), &chain, &[m4]),
        Some(a)
    );

    // Control: modal 3 closes while its OWN owner A maps replacement modal 4 in the same sync tick:
    // modal 4 must take focus!
    let after_owner_modal = [
        before[0].clone(),
        before[1].clone(),
        v2_win(
            4,
            Some(1),
            WindowKind::Dialog,
            ModalScope::Window(a),
            "Editor",
            "Dialog 4",
        ),
    ];
    assert_eq!(
        resolve_v2_focus_after_sync(&after_owner_modal, Some(m3), &chain, &[m4]),
        Some(m4)
    );
}

#[test]
fn run_scoped_modal_isolates_guests_and_handles_stacked_run_modals() {
    let a1 = HostWindowId(1000);
    let a2 = HostWindowId(1001);
    let other_run = HostWindowId(1002);
    let other_guest = HostWindowId(1003);
    let m_run1 = HostWindowId(1004);
    let m_run2 = HostWindowId(1005);

    // Guest 10 has run 1 (windows A1, A2, run-modals M1 & M2) and run 2 (`other_run`).
    // Guest 20 also has run 1 (`other_guest`) — same launch_id=1 in a different guest session!
    let windows = [
        v2_win_scoped(
            1000,
            (10, 1),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Doc 1",
        ),
        v2_win_scoped(
            1001,
            (10, 1),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Doc 2",
        ),
        v2_win_scoped(
            1002,
            (10, 2),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Calc",
            "Calc",
        ),
        v2_win_scoped(
            1003,
            (20, 1),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Browser",
            "Tab",
        ),
        v2_win_scoped(
            1004,
            (10, 1),
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Run(RunId(1)),
            "Editor",
            "Prefs",
        ),
        v2_win_scoped(
            1005,
            (10, 1),
            Some(1004),
            WindowKind::Dialog,
            ModalScope::Run(RunId(1)),
            "Editor",
            "Confirm",
        ),
    ];

    // Both windows of (guest=10, run=1) resolve to the topmost run modal M2.
    assert_eq!(resolve_blocking_modal(&windows, a1), m_run2);
    assert_eq!(resolve_blocking_modal(&windows, a2), m_run2);
    assert_eq!(resolve_blocking_modal(&windows, m_run1), m_run2);
    assert_eq!(resolve_blocking_modal(&windows, m_run2), m_run2);

    // Different run in the SAME guest and same launch_id=1 in a DIFFERENT guest remain unblocked!
    assert_eq!(resolve_blocking_modal(&windows, other_run), other_run);
    assert_eq!(resolve_blocking_modal(&windows, other_guest), other_guest);

    // Dock includes only ordinary top-level windows (A1, A2, other_run, other_guest), never M1/M2.
    let tasks = build_v2_dock_tasks(&windows, Some(m_run2), 9);
    assert_eq!(tasks.len(), 4);
    assert!(tasks[0].blocked_by_modal && tasks[0].effective_target_id == m_run2);
    assert!(tasks[1].blocked_by_modal && tasks[1].effective_target_id == m_run2);
    assert!(!tasks[2].blocked_by_modal && tasks[2].effective_target_id == other_run);
    assert!(!tasks[3].blocked_by_modal && tasks[3].effective_target_id == other_guest);

    // Closing M2 restores focus to M1 (respecting remaining run modal); background run modal in
    // guest 10 never steals focus while guest 20 is active.
    let chain = capture_focused_owner_chain(&windows, Some(m_run2));
    let after_m2 = &windows[..5];
    assert_eq!(
        resolve_v2_focus_after_sync(after_m2, Some(m_run2), &chain, &[]),
        Some(m_run1)
    );
    assert_eq!(
        resolve_v2_focus_after_sync(&windows, Some(other_guest), &[], &[m_run2]),
        Some(other_guest)
    );
}

#[test]
fn nested_window_modal_on_run_modal_is_idempotent_and_preserves_higher_stacked_run_modal() {
    let w1 = HostWindowId(1);
    let run_m2 = HostWindowId(2);
    let child_m3 = HostWindowId(3);
    let higher_run_m4 = HostWindowId(4);

    // Window 1 owns run modal 2, which owns window modal 3 (all in session 10, run 5).
    let nested = [
        v2_win_scoped(
            1,
            (10, 5),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Doc",
        ),
        v2_win_scoped(
            2,
            (10, 5),
            Some(1),
            WindowKind::Dialog,
            ModalScope::Run(RunId(5)),
            "Editor",
            "Prefs",
        ),
        v2_win_scoped(
            3,
            (10, 5),
            Some(2),
            WindowKind::Dialog,
            ModalScope::Window(run_m2),
            "Editor",
            "Confirm",
        ),
    ];
    let eff = resolve_blocking_modal(&nested, w1);
    assert_eq!(eff, child_m3);
    // Repeated resolution MUST remain stable on child_m3 (never alternate 3 <-> 2!).
    assert_eq!(resolve_blocking_modal(&nested, eff), child_m3);
    assert_eq!(resolve_blocking_modal(&nested, run_m2), child_m3);

    // Closing child_m3 restores focus to run_m2.
    let chain = capture_focused_owner_chain(&nested, Some(child_m3));
    assert_eq!(chain, vec![run_m2, w1]);
    assert_eq!(
        resolve_v2_focus_after_sync(&nested[..2], Some(child_m3), &chain, &[]),
        Some(run_m2)
    );

    // A strictly higher stacked run modal 4 still supersedes 1, 2, and 3 idempotently.
    let with_higher = [
        nested[0].clone(),
        nested[1].clone(),
        nested[2].clone(),
        v2_win_scoped(
            4,
            (10, 5),
            Some(1),
            WindowKind::Dialog,
            ModalScope::Run(RunId(5)),
            "Editor",
            "Alert",
        ),
    ];
    for id in [w1, run_m2, child_m3, higher_run_m4] {
        let resolved = resolve_blocking_modal(&with_higher, id);
        assert_eq!(resolved, higher_run_m4);
        assert_eq!(
            resolve_blocking_modal(&with_higher, resolved),
            higher_run_m4
        );
    }

    // Even if a lower run modal sits below a higher run modal that has a window-modal child,
    // resolution stays idempotently on that child!
    let higher_with_child = [
        nested[0].clone(),
        nested[1].clone(),
        v2_win_scoped(
            4,
            (10, 5),
            Some(1),
            WindowKind::Dialog,
            ModalScope::Run(RunId(5)),
            "Editor",
            "Alert",
        ),
        v2_win_scoped(
            5,
            (10, 5),
            Some(4),
            WindowKind::Dialog,
            ModalScope::Window(higher_run_m4),
            "Editor",
            "Details",
        ),
    ];
    let child_m5 = HostWindowId(5);
    for id in [w1, run_m2, higher_run_m4, child_m5] {
        let resolved = resolve_blocking_modal(&higher_with_child, id);
        assert_eq!(resolved, child_m5);
        assert_eq!(
            resolve_blocking_modal(&higher_with_child, resolved),
            child_m5
        );
    }
}

#[test]
fn colliding_dock_labels_fit_max_chars_even_for_large_host_ids() {
    let windows = [
        v2_win(
            1_000_000,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Document",
        ),
        v2_win(
            1_000_001,
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Editor",
            "Document",
        ),
    ];
    let tasks = build_v2_dock_tasks(&windows, None, 8);
    assert_eq!(tasks.len(), 2);
    assert_ne!(tasks[0].dock_label, tasks[1].dock_label);
    for t in &tasks {
        assert!(
            t.dock_label.chars().count() <= 8,
            "dock label '{}' exceeded 8 chars",
            t.dock_label
        );
    }
}

#[test]
fn departing_v2_session_purge_removes_only_departing_windows_and_preserves_sibling_guest_and_focus()
{
    let linux_session = 17u64;
    let win_session = 42u64;
    let windows = [
        v2_win_scoped(
            1000,
            (linux_session, 1),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Mousepad",
            "notes.txt",
        ),
        v2_win_scoped(
            1001,
            (linux_session, 2),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Galculator",
            "Galculator",
        ),
        v2_win_scoped(
            1002,
            (linux_session, 1),
            Some(1000),
            WindowKind::Dialog,
            ModalScope::Window(HostWindowId(1000)),
            "Mousepad",
            "Save Changes",
        ),
        v2_win_scoped(
            1005,
            (win_session, 1),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Notepad",
            "Untitled - Notepad",
        ),
        v2_win_scoped(
            1006,
            (win_session, 2),
            None,
            WindowKind::Normal,
            ModalScope::None,
            "Character Map",
            "Character Map",
        ),
        v2_win_scoped(
            1007,
            (win_session, 1),
            Some(1005),
            WindowKind::Dialog,
            ModalScope::Window(HostWindowId(1005)),
            "Notepad",
            "Save as",
        ),
        v2_win_scoped(
            1008,
            (win_session, 1),
            Some(1005),
            WindowKind::Popup,
            ModalScope::None,
            "Notepad",
            "File menu",
        ),
    ];

    // 1. Departing Windows session was focused on its modal 1007: ALL Windows entries (including
    //    dialogs & popups) are removed, sibling Linux windows & modal survive untouched, and focus
    //    falls back cleanly to the highest surviving focus-eligible sibling window (1002).
    let (removed, next_focus) =
        purge_v2_session_windows(&windows, Some(HostWindowId(1007)), win_session);
    assert_eq!(
        removed,
        vec![
            HostWindowId(1005),
            HostWindowId(1006),
            HostWindowId(1007),
            HostWindowId(1008),
        ]
    );
    assert_eq!(next_focus, Some(HostWindowId(1002)));

    // 2. Sibling Linux guest Galculator (1001) was focused when Windows exited: sibling focus
    //    remains completely undisturbed on 1001.
    let (removed2, next_focus2) =
        purge_v2_session_windows(&windows, Some(HostWindowId(1001)), win_session);
    assert_eq!(removed2.len(), 4);
    assert_eq!(next_focus2, Some(HostWindowId(1001)));

    // 3. When the departing Windows session is the only session, focus clears to None cleanly.
    let win_only = &windows[3..];
    let (removed3, next_focus3) =
        purge_v2_session_windows(win_only, Some(HostWindowId(1005)), win_session);
    assert_eq!(removed3.len(), 4);
    assert_eq!(next_focus3, None);
}

#[test]
fn a_window_goes_to_the_dock_with_its_dialogs_and_menus() {
    let none = ModalScope::None;
    let mut windows = vec![
        v2_win(1000, None, WindowKind::Normal, none, "Editor", "Note 1"),
        v2_win(1001, None, WindowKind::Normal, none, "Editor", "Note 2"),
        v2_win(1002, Some(1000), WindowKind::Dialog, none, "Editor", "Find"),
        v2_win(
            1003,
            None,
            WindowKind::Dialog,
            ModalScope::Window(HostWindowId(1002)),
            "Editor",
            "Error",
        ),
        v2_win(1004, Some(1003), WindowKind::Popup, none, "Editor", ""),
        // The owner of this menu is gone.
        v2_win(1005, Some(900), WindowKind::Popup, none, "Editor", ""),
        v2_win_scoped(
            1006,
            (1, 2),
            None,
            WindowKind::Normal,
            none,
            "Clock",
            "Clock",
        ),
    ];
    let group = |windows: &[V2WindowEntry], id| {
        window_group(windows, HostWindowId(id))
            .iter()
            .map(|w| w.0)
            .collect::<Vec<_>>()
    };
    // The window and each of its dialogs name the same group.
    for id in [1000, 1002, 1003, 1004] {
        assert_eq!(group(&windows, id), [1000, 1002, 1003, 1004]);
    }
    assert_eq!(group(&windows, 1001), [1001]);
    assert_eq!(group(&windows, 900), []);

    // A dialog that blocks the whole program takes the program with it.
    let run = ModalScope::Run(RunId(1));
    windows.push(v2_win(
        1007,
        None,
        WindowKind::Dialog,
        run,
        "Editor",
        "Save changes?",
    ));
    for id in [1000, 1001, 1007] {
        assert_eq!(
            group(&windows, id),
            [1000, 1001, 1002, 1003, 1004, 1005, 1007]
        );
    }
    assert_eq!(group(&windows, 1006), [1006]);
}

#[test]
fn a_hidden_window_never_gets_the_focus() {
    let none = ModalScope::None;
    let shown = |id, guest| {
        v2_win_scoped(
            id,
            (guest, 1),
            None,
            WindowKind::Normal,
            none,
            "App",
            "Window",
        )
    };
    let hidden = |id, guest| V2WindowEntry {
        hidden: true,
        ..shown(id, guest)
    };
    let id = |id| Some(HostWindowId(id));

    // Guest 1 ends. The highest window of the other guests is in the dock.
    let windows = [
        shown(1000, 2),
        hidden(1001, 1),
        hidden(1002, 3),
        shown(1003, 1),
    ];
    let (removed, next) = purge_v2_session_windows(&windows, id(1003), 1);
    assert_eq!(removed, [HostWindowId(1001), HostWindowId(1003)]);
    assert_eq!(next, id(1000));
    let (_, next) = purge_v2_session_windows(&windows, id(1000), 2);
    assert_eq!(next, id(1003));
    let (_, next) = purge_v2_session_windows(&[hidden(1002, 3), shown(1003, 1)], id(1003), 1);
    assert_eq!(next, None);

    // The recovery desktop closes. The window that had the focus before is in the dock now.
    let windows = [shown(1000, 1), shown(1001, 2), hidden(1002, 1)];
    assert_eq!(
        resolve_v2_focus_after_sync(&windows, id(1002), &[], &[]),
        id(1001)
    );
    assert_eq!(topmost_v2_window(&windows), id(1001));
    assert_eq!(topmost_v2_window(&[hidden(1002, 1)]), None);

    // A person asks for a running program. A window on the desktop comes first. With all windows
    // in the dock the highest one comes back.
    assert_eq!(window_of_session(&windows, 1), id(1000));
    assert_eq!(
        window_of_session(&[hidden(1000, 1), hidden(1002, 1), shown(1003, 2)], 1),
        id(1002)
    );
    assert_eq!(window_of_session(&windows, 3), None);

    // A new window that is already hidden, and a dialog in the dock that blocks nothing.
    let newest = [HostWindowId(1002)];
    assert_eq!(
        resolve_v2_focus_after_sync(&windows, id(1000), &[], &newest),
        id(1000)
    );
    let owner = ModalScope::Window(HostWindowId(1000));
    let mut dialog = v2_win(1002, Some(1000), WindowKind::Dialog, owner, "App", "Error");
    assert_eq!(
        resolve_blocking_modal(&[shown(1000, 1), dialog.clone()], HostWindowId(1000)),
        HostWindowId(1002)
    );
    dialog.hidden = true;
    assert_eq!(
        resolve_blocking_modal(&[shown(1000, 1), dialog], HostWindowId(1000)),
        HostWindowId(1000)
    );
}

#[test]
fn the_last_ordinary_window_closes_the_program() {
    let window = |id, guest, parent, kind| {
        v2_win_scoped(id, (guest, 1), parent, kind, ModalScope::None, "Notes", "")
    };
    let mut windows = vec![
        window(1, 7, None, WindowKind::Normal),
        window(2, 7, None, WindowKind::Normal),
        window(3, 7, Some(1), WindowKind::Dialog),
        window(4, 7, None, WindowKind::Tooltip),
        window(5, 8, None, WindowKind::Normal),
    ];
    let last = |windows: &[V2WindowEntry]| -> Vec<u64> {
        windows
            .iter()
            .map(|w| w.host_id)
            .filter(|id| is_last_window(windows, *id))
            .map(|id| id.0)
            .collect()
    };
    assert_eq!(last(&windows), [5]);
    // A window in the dock is still a window of the program.
    windows[1].hidden = true;
    assert_eq!(last(&windows), [5]);
    // The dialog and the tooltip do not hold the program open. Their own close does not close it.
    windows.remove(1);
    assert_eq!(last(&windows), [1, 5]);
    assert!(!is_last_window(&windows, HostWindowId(2)));
    // Another program in the same guest goes on, so this window gets a request.
    windows.push(v2_win_scoped(
        6,
        (7, 2),
        None,
        WindowKind::Normal,
        ModalScope::None,
        "Mail",
        "",
    ));
    assert_eq!(last(&windows), [5]);
}

#[test]
fn the_windows_of_a_closed_program_come_back_at_their_places() {
    // A window: its number, its guest and its place.
    let (mut windows, mut away) = (vec![(1, 7, 10), (2, 8, 20), (3, 7, 30)], Vec::new());
    let mut step = |shown: &[i32], closed: &[i32]| {
        let back = put_windows_away(
            &mut windows,
            &mut away,
            |w| shown.contains(&w.0),
            |w| closed.contains(&w.1),
        );
        (back, windows.clone(), away.clone())
    };
    assert_eq!(
        step(&[1, 2, 3], &[]),
        (0, vec![(1, 7, 10), (2, 8, 20), (3, 7, 30)], vec![])
    );
    // A person closes guest 7. It still saves.
    let closed = (0, vec![(2, 8, 20)], vec![(1, 7, 10), (3, 7, 30)]);
    assert_eq!(step(&[2], &[7]), closed);
    assert_eq!(step(&[2], &[7]), closed);
    // It cannot save and asks. The program has closed window 1 itself.
    assert_eq!(
        step(&[2, 3], &[]),
        (1, vec![(2, 8, 20), (3, 7, 30)], vec![])
    );
    // It closes again and ends. Guest 8 closes one of its windows in the ordinary way.
    assert_eq!(step(&[2], &[7]), (0, vec![(2, 8, 20)], vec![(3, 7, 30)]));
    assert_eq!(step(&[], &[]), (0, vec![], vec![]));
}
