use alloc::string::String;

use cranos_runtime::session_end::Goal;

use crate::cranpose_host::Modifiers;
#[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
use crate::demo_host;
use crate::desktop_host::*;
use crate::desktop_nav::*;
use crate::input::{InputEvent, KeyCode};
use crate::ui::UiAction;
use crate::*;

use super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn drain_input_events(&mut self, pass: &mut PassState) {
        let boot_info = self.boot_info;
        let ui_scale = self.ui_scale;
        let logical_w = self.logical_w;
        let logical_h = self.logical_h;
        let mut cursor_x = self.cursor_x;
        let mut cursor_y = self.cursor_y;
        let mut cursor_moved = self.cursor_moved;
        let mut ring_field = self.ring_field;
        let mut delete_held = self.delete_held;
        let mut was_guest_target = self.was_guest_target;
        let dark = self.dark;
        let mut watchdog_activity_ns = self.watchdog_activity_ns;
        let mut input_triggered_render = pass.input_triggered_render;
        let polled_ns = pass.polled_ns;
        let DesktopLoop {
            trace,
            shared,
            hw_fb,
            ui,
            #[cfg(feature = "desktop-demo")]
            demo_ui,
            key_tracker,
            cover,
            idle,
            ..
        } = self;
        let trace = trace;
        let hw_fb = hw_fb;
        let ui = ui;
        let key_tracker = key_tracker;
        let mut cover = cover;
        let idle = idle;
        (|| {
            // 1. Process hardware input events (USB xHCI, PS/2, COM1 serial)
            trace.dispatch();
            if shared
                .borrow_mut()
                .desktop
                .sync_active_native_window(ui.top_normal_window())
            {
                shared.borrow_mut().notify();
            }
            if let Some((_, ws)) = live_window::take_v2_pending_raise() {
                let _ = ui.raise_window_by_state(ws);
            }
            if let Some(ws) = live_window::take_pending_guest_raise() {
                let _ = ui.raise_window_by_state(ws);
            }
            let v2_active_wid = if cover.is_none() && !shared.borrow().desktop.has_popover() {
                ui.top_normal_window()
                    .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                    .and_then(|wid| {
                        let eff = live_window::resolve_v2_focus_target(wid)?;
                        if eff != wid
                            && let Some(ws) = live_window::v2_window_state(eff)
                        {
                            let _ = ui.raise_window_by_state(ws);
                        }
                        Some(eff)
                    })
            } else {
                None
            };
            let now_guest_target = if let Some(v2_wid) = v2_active_wid {
                Some(v2_wid)
            } else if cover.is_none()
                && ui
                    .active_window_state()
                    .is_some_and(live_window::is_dedicated_guest_window)
                && shared.borrow().desktop.is_focused(desktop::AppId::Guest)
                && !shared.borrow().desktop.has_popover()
            {
                Some(cranos_runtime::focus_contract::HostWindowId(
                    desktop::AppId::Guest.index() as u64 + 1,
                ))
            } else {
                None
            };
            // The guest window of a drag keeps the focus until the release, also when a panel opens
            // above it. A guest releases its buttons when it loses the focus. The release of the drag
            // would then reach the window a second time.
            let dragged = ui
                .pressed_window_state()
                .and_then(live_window::v2_host_id_for_state);
            if was_guest_target != now_guest_target
                && (dragged.is_none() || dragged != was_guest_target)
            {
                if let Some(old_wid) = was_guest_target {
                    for (key, _) in key_tracker.release_for_blur(old_wid) {
                        if old_wid.0 >= 1000 {
                            live_window::release_v2_key(old_wid, key);
                        } else {
                            live_window::release_guest_key(key);
                        }
                    }
                }
                live_window::set_v2_focus(v2_active_wid);
                was_guest_target = now_guest_target;
            }
            let mut first_action = None;
            let mut pointer_dirty = false;
            while let Some(keyed) = input::pop_key(polled_ns) {
                let (ev, repeat) = (keyed.event, keyed.repeat);
                let guest_key = input::guest_key(&keyed);
                let key_code = guest_key.as_ref().map_or(0, |key| key.id());
                if first_action.is_none()
                    && matches!(
                        ev,
                        InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. }
                    )
                {
                    first_action = Some(cranos_boot_info::timing::stamp());
                }
                watchdog_activity_ns = cpu::now_nanos();
                // The first key or click only turns the display on.
                let presses = matches!(
                    ev,
                    InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. }
                );
                if idle.used(cpu::now_nanos()) && presses {
                    input::stop_repeat();
                    continue;
                }
                if let Some(cover) = &mut cover {
                    if cover.takes(&keyed) {
                        input_triggered_render = true;
                        continue;
                    }
                    if let RoutedInput::Consumed(true) | RoutedInput::WheelConsumed(true) =
                        route_host_input(
                            cover.host(),
                            &keyed,
                            boot_info.fb.width,
                            boot_info.fb.height,
                            ui_scale,
                            &mut cursor_x,
                            &mut cursor_y,
                            &mut cursor_moved,
                            &mut pointer_dirty,
                        )
                    {
                        input_triggered_render = true;
                    }
                    continue;
                }
                #[cfg(feature = "desktop-demo")]
                if let Some(d_ui) = demo_ui.as_mut() {
                    if matches!(
                        ev,
                        InputEvent::KeyDown {
                            key: KeyCode::Escape,
                            ..
                        } | InputEvent::KeyDown {
                            key: KeyCode::F10,
                            shift: true,
                            ..
                        }
                    ) {
                        close_demo_session(demo_ui, ui, hw_fb, cursor_moved);
                        pointer_dirty = false;
                        input_triggered_render = true;
                        continue;
                    }
                    match route_host_input(
                        d_ui,
                        &keyed,
                        boot_info.fb.width,
                        boot_info.fb.height,
                        ui_scale,
                        &mut cursor_x,
                        &mut cursor_y,
                        &mut cursor_moved,
                        &mut pointer_dirty,
                    ) {
                        RoutedInput::Consumed(dirty) | RoutedInput::WheelConsumed(dirty) => {
                            input_triggered_render |= dirty;
                        }
                        RoutedInput::UnhandledKeyDown { .. } => {}
                    }
                    continue;
                }
                let delete_was_held = delete_held;
                match ev {
                    InputEvent::KeyDown {
                        key: KeyCode::Delete,
                        ..
                    } => delete_held = true,
                    InputEvent::KeyUp {
                        key: KeyCode::Delete,
                    } => delete_held = false,
                    _ => {}
                }
                if let InputEvent::KeyDown {
                    key,
                    shift,
                    ctrl,
                    alt,
                } = ev
                {
                    let asked = shared.borrow().desktop.end_dialog;
                    if key == KeyCode::Delete && ctrl && alt {
                        // Each new press goes one step on, so a computer without a pointer can do it. A
                        // held key repeats its down event. Such a repeat confirms nothing.
                        let next = match asked {
                            Some(goal) => (!delete_was_held).then_some(UiAction::EndSession(goal)),
                            None if session_end::is_active() => {
                                let next = UiAction::EndAnyway(session_end::SESSION);
                                (!delete_was_held && session_end::panel_was_read()).then_some(next)
                            }
                            None => Some(UiAction::AskEnd(Goal::Restart { entry: None })),
                        };
                        shared.borrow_mut().actions.extend(next);
                        input_triggered_render = true;
                        continue;
                    }
                    let waits = |d: &desktop::DesktopState| {
                        d.link_question.is_some() || d.memory_question.is_some()
                    };
                    if asked.is_some() || waits(&shared.borrow().desktop) {
                        // Only Escape has a meaning here. No other key reaches a program.
                        if key == KeyCode::Escape {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.notify();
                            input_triggered_render = true;
                        }
                        continue;
                    }
                    let recording_hk = shared.borrow().hotkey_recording_id.clone();
                    if let Some(rec_id) = recording_hk {
                        if repeat {
                            continue;
                        }
                        if key == KeyCode::Escape {
                            shared
                                .borrow_mut()
                                .actions
                                .push(UiAction::HotkeyCancelRecord);
                            input_triggered_render = true;
                            continue;
                        }
                        if let Some(key_tok) = key.hotkey_name() {
                            let mods = cranos_runtime::hotkeys::HotkeyModifiers {
                                ctrl,
                                alt,
                                shift,
                                meta: input::meta_pressed(),
                            };
                            if let Ok(chord) =
                                cranos_runtime::hotkeys::HotkeyChord::new(mods, key_tok)
                            {
                                let hks = system_config::effective_hotkeys();
                                if let Some(mut cur) = hks.into_iter().find(|h| h.id == rec_id) {
                                    cur.chord = chord;
                                    let mut s = shared.borrow_mut();
                                    s.hotkey_recording_id = None;
                                    s.actions.push(UiAction::UpdateConfig(
                                        system_config::ConfigChange::SetHotkey(cur),
                                    ));
                                    s.notify();
                                    input_triggered_render = true;
                                    continue;
                                }
                            }
                        }
                    }
                    let v2_focused_wid = if !shared.borrow().desktop.has_popover() {
                        ui.top_normal_window()
                            .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                            .and_then(live_window::resolve_v2_focus_target)
                    } else {
                        None
                    };
                    let guest_focused = v2_focused_wid.is_some()
                        || (ui
                            .active_window_state()
                            .is_some_and(live_window::is_dedicated_guest_window)
                            && shared.borrow().desktop.is_focused(desktop::AppId::Guest)
                            && !shared.borrow().desktop.has_popover());
                    let focus_snap = {
                        let s = shared.borrow();
                        let foc = s.desktop.focused();
                        let target = v2_focused_wid.or_else(|| {
                            foc.map(|id| {
                                cranos_runtime::focus_contract::HostWindowId(id.index() as u64 + 1)
                            })
                        });
                        cranos_runtime::focus_contract::FocusSnapshot {
                            focused_window: target,
                            effective_target: target,
                            owning_run: None,
                            owning_app: None,
                            focused_label: None,
                            is_guest: guest_focused,
                            menu_owner: None,
                            focus_gen: s.desktop.focus_gen,
                            menu_rev: cranpose::menu_host::revision(),
                            has_host_popover: s.desktop.has_popover(),
                            capabilities: Default::default(),
                        }
                    };
                    // 1. Unified host-reserved global hotkeys run FIRST under explicit `intercept_in_guest`
                    //    policy, recording `HostIntercepted` so repeats are suppressed and KeyUp is consumed.
                    if let Some(key_tok) = key.hotkey_name() {
                        let mods = cranos_runtime::hotkeys::HotkeyModifiers {
                            ctrl,
                            alt,
                            shift,
                            meta: input::meta_pressed(),
                        };
                        let matched = system_config::effective_hotkeys()
                            .into_iter()
                            .find(|h| h.chord.matches(mods, &key_tok));
                        // The press of a repeat can be the end of the record of this shortcut.
                        if matched.is_some() && repeat && !key_tracker.is_held(key_code) {
                            continue;
                        }
                        if let Some(binding) = matched {
                            let decision = key_tracker.on_key_down(
                                cranos_runtime::focus_contract::KeyDownInput {
                                    key_code,
                                    is_repeat: key_code != 0 && key_tracker.is_held(key_code),
                                    matches_host_global: true,
                                    one_shot_global: true,
                                    intercept_in_guest: binding.intercept_in_guest,
                                    matches_focused_menu_shortcut: false,
                                },
                                &focus_snap,
                            );
                            if decision
                                == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                            {
                                let mut s = shared.borrow_mut();
                                match binding.action {
                                    cranos_runtime::hotkeys::HotkeyAction::Screenshot => {
                                        s.actions.push(UiAction::TriggerScreenshot);
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::OpenLauncher => {
                                        s.desktop.toggle_launcher();
                                        s.notify();
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::ToggleLayout => {
                                        s.actions.push(UiAction::ToggleLayout);
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::ToggleClipboard => {
                                        s.desktop.toggle_clipboard();
                                        s.notify();
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::SwitchKeyboard => {
                                        input::next_layout();
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::LockScreen => {
                                        s.actions.push(UiAction::LockScreen);
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::OpenBuiltin(b) => {
                                        s.actions.push(
                                            desktop::AppId::from_builtin_boot_app(b).map_or(
                                                UiAction::OpenAppInstaller,
                                                UiAction::WinOpen,
                                            ),
                                        );
                                    }
                                    cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id) => {
                                        s.actions.push(UiAction::LaunchAppRecord(app_id));
                                    }
                                }
                                input_triggered_render = true;
                                continue;
                            } else if decision
                                == cranos_runtime::focus_contract::KeyDownDecision::Swallow
                            {
                                continue;
                            }
                        }
                    }
                    // 2. App-registered Cranpose `GlobalShortcut`s run only when not shadowed by a guest
                    //    (or for explicit host-intercepted chords), never firing twice on PrintScreen.
                    if let Some(ckey) = cranpose_host::keycode_to_cranpose_key(key) {
                        let cmods = cranpose_ui::Modifiers {
                            shift,
                            ctrl,
                            alt,
                            meta: input::meta_pressed(),
                        };
                        let sc = cranpose::menu_host::KeyShortcut::new(ckey, cmods);
                        let registered = cranpose::menu_host::shortcuts()
                            .iter()
                            .any(|s| s.shortcut == sc);
                        if registered {
                            let intercept_guest = matches!(key, KeyCode::PrintScreen);
                            let decision = key_tracker.on_key_down(
                                cranos_runtime::focus_contract::KeyDownInput {
                                    key_code,
                                    is_repeat: key_code != 0 && key_tracker.is_held(key_code),
                                    matches_host_global: true,
                                    one_shot_global: true,
                                    intercept_in_guest: intercept_guest,
                                    matches_focused_menu_shortcut: false,
                                },
                                &focus_snap,
                            );
                            if decision
                                == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                                && cranpose::menu_host::dispatch_shortcut(sc)
                            {
                                shared.borrow_mut().notify();
                                input_triggered_render = true;
                                continue;
                            } else if decision
                                == cranos_runtime::focus_contract::KeyDownDecision::Swallow
                            {
                                continue;
                            }
                        }
                    }
                    if matches!(key, KeyCode::Escape)
                        && !ctrl
                        && !alt
                        && !shift
                        && !shared.borrow().desktop.has_popover()
                        && !live_window::has_grabbing_v2_popup()
                        && let Some(fs_wid) = ui
                            .top_normal_window()
                            .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                            .and_then(live_window::resolve_v2_focus_target)
                            .filter(|&wid| live_window::is_v2_window_fullscreen(wid))
                    {
                        let decision = key_tracker.on_key_down(
                            cranos_runtime::focus_contract::KeyDownInput {
                                key_code,
                                is_repeat: key_code != 0 && key_tracker.is_held(key_code),
                                matches_host_global: true,
                                one_shot_global: true,
                                intercept_in_guest: true,
                                matches_focused_menu_shortcut: false,
                            },
                            &focus_snap,
                        );
                        if decision
                            == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                            && live_window::exit_v2_fullscreen(fs_wid)
                        {
                            shared.borrow_mut().notify();
                            input_triggered_render = true;
                            continue;
                        } else if decision
                            == cranos_runtime::focus_contract::KeyDownDecision::Swallow
                        {
                            continue;
                        }
                    }
                    if key_code != 0 {
                        let _ = key_tracker.on_key_down(
                            cranos_runtime::focus_contract::KeyDownInput {
                                key_code,
                                is_repeat: key_tracker.is_held(key_code),
                                matches_host_global: false,
                                one_shot_global: false,
                                intercept_in_guest: false,
                                matches_focused_menu_shortcut: false,
                            },
                            &focus_snap,
                        );
                    }
                }
                if let InputEvent::KeyUp { .. } = ev
                    && key_code != 0
                {
                    match key_tracker.on_key_up(key_code) {
                        cranos_runtime::focus_contract::KeyUpDecision::Swallow => continue,
                        cranos_runtime::focus_contract::KeyUpDecision::DeliverToGuest(wid) => {
                            if wid.0 >= 1000 {
                                live_window::release_v2_key(wid, key_code);
                            } else {
                                live_window::release_guest_key(key_code);
                            }
                            continue;
                        }
                        cranos_runtime::focus_contract::KeyUpDecision::DeliverToNative(_) => {}
                    }
                }
                // The open launcher takes the keys before every window.
                if let InputEvent::KeyDown {
                    key,
                    shift,
                    ctrl,
                    alt,
                } = ev
                    && !(repeat && key == KeyCode::Enter)
                    && launcher::key(&shared, key, shift, ctrl, alt)
                {
                    input_triggered_render = true;
                    continue;
                }
                if let Some(guest_key) = &guest_key {
                    let pressed = matches!(ev, InputEvent::KeyDown { .. });
                    let v2_wid = if !shared.borrow().desktop.has_popover() {
                        ui.top_normal_window()
                            .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                            .and_then(live_window::resolve_v2_focus_target)
                    } else {
                        None
                    };
                    if let Some(wid) = v2_wid
                        && if pressed {
                            live_window::press_v2_key(wid, guest_key)
                        } else {
                            live_window::release_v2_key(wid, key_code)
                        }
                    {
                        continue;
                    }
                    if ui
                        .active_window_state()
                        .is_some_and(live_window::is_dedicated_guest_window)
                        && if pressed {
                            live_window::press_guest_key(&shared.borrow().desktop, guest_key)
                        } else {
                            live_window::release_guest_key(key_code)
                        }
                    {
                        continue;
                    }
                }
                if let InputEvent::KeyDown { key, .. } = ev
                    && repeat
                    && !takes_repeat(&shared.borrow(), key)
                {
                    continue;
                }
                if let InputEvent::ModifiersChanged { .. } = ev {
                    live_window::change_modifiers(ui.pressed_window_state().is_some());
                }
                if let InputEvent::KeyDown {
                    key: KeyCode::Char('t' | 'T'),
                    ctrl: true,
                    alt: true,
                    ..
                } = ev
                {
                    shared
                        .borrow_mut()
                        .actions
                        .push(UiAction::WinOpen(desktop::AppId::Terminal));
                    input_triggered_render = true;
                    continue;
                }
                if let InputEvent::KeyDown {
                    key: KeyCode::Tab,
                    ctrl: false,
                    alt: false,
                    ..
                } = ev
                {
                    let mut s = shared.borrow_mut();
                    if s.desktop.is_focused(desktop::AppId::Triage)
                        && matches!(
                            s.desktop.active_input,
                            desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase
                        )
                        && !s.wifi.open_network
                    {
                        s.desktop.active_input = match s.desktop.active_input {
                            desktop::InputTarget::WifiSsid => desktop::InputTarget::WifiPassphrase,
                            _ => desktop::InputTarget::WifiSsid,
                        };
                        s.caret_visible = true;
                        s.notify();
                        input_triggered_render = true;
                        continue;
                    }
                }
                if let InputEvent::MouseButton { button, pressed } = ev {
                    let lx = cursor_x / ui_scale;
                    let ly = cursor_y / ui_scale;
                    if live_window::intercept_grabbing_popup_mouse_button(button, pressed, lx, ly) {
                        input_triggered_render = true;
                        continue;
                    }
                }
                // Return and Space go to the newest of both, the ring or a text field.
                let field = shared.borrow().desktop.active_input;
                let new_field = field != ring_field && field != desktop::InputTarget::None;
                if new_field || matches!(ev, InputEvent::MouseButton { pressed: true, .. }) {
                    ui.hide_ring();
                }
                ring_field = field;
                let reader = match ev {
                    InputEvent::KeyDown { key, .. } => key_reader(&ui, &shared.borrow(), key),
                    _ => KeyReader::Cranpose,
                };
                if let InputEvent::KeyDown { .. } | InputEvent::MouseButton { .. } = ev {
                    // The key can open the menu of this control. The pointer can be far away from it.
                    let presses = matches!(
                        ev,
                        InputEvent::KeyDown {
                            key: KeyCode::Enter | KeyCode::Char(' '),
                            ..
                        }
                    ) && reader == KeyReader::Cranpose
                        && cranpose_ui::keyboard_focus_visible();
                    let ring = if presses {
                        ui.controls().into_iter().find(|control| control.focused)
                    } else {
                        None
                    };
                    shared.borrow_mut().ring_place =
                        ring.map(|control| (control.x, control.y + control.h));
                }
                let routed = match ev {
                    InputEvent::KeyDown {
                        key,
                        shift,
                        ctrl,
                        alt,
                    } if reader == KeyReader::Window => {
                        ui.set_modifiers(Modifiers {
                            shift,
                            ctrl,
                            alt,
                            meta: ui.modifiers().meta,
                        });
                        RoutedInput::UnhandledKeyDown { key, ctrl, alt }
                    }
                    InputEvent::KeyDown { .. } if reader == KeyReader::Nobody => {
                        RoutedInput::Consumed(false)
                    }
                    _ => route_host_input(
                        ui,
                        &keyed,
                        boot_info.fb.width,
                        boot_info.fb.height,
                        ui_scale,
                        &mut cursor_x,
                        &mut cursor_y,
                        &mut cursor_moved,
                        &mut pointer_dirty,
                    ),
                };
                match routed {
                    RoutedInput::Consumed(dirty) => {
                        input_triggered_render |= dirty;
                    }
                    RoutedInput::WheelConsumed(consumed) => {
                        input_triggered_render |= consumed;
                        if consumed {
                            let chat_scroll =
                                shared.borrow().win_scrolls[desktop::AppId::Chat.index()];
                            if let Some(st) = chat_scroll {
                                let max = st.max_value();
                                let val = st.value_non_reactive();
                                shared.borrow_mut().pin_to_bottom = (max - val) <= 36.0;
                            }
                        }
                        if power::snapshot().is_hypervisor {
                            let s = shared.borrow();
                            let foc = s.desktop.focused();
                            let val = foc
                                .and_then(|id| s.win_scrolls[id.index()])
                                .map_or(-1.0, |st| st.value_non_reactive());
                            kprintln!(
                                "[cranpose-host] wheel consumed={} focused={:?} scroll_y={:.1}",
                                consumed,
                                foc,
                                val
                            );
                        }
                    }
                    RoutedInput::UnhandledKeyDown { key, ctrl, alt } => {
                        input_triggered_render = true;
                        let (in_chooser, in_triage, active_input) = {
                            let s = shared.borrow();
                            (
                                s.desktop.is_focused(desktop::AppId::Models),
                                s.desktop.is_focused(desktop::AppId::Triage),
                                s.desktop.active_input,
                            )
                        };
                        let in_triage_text =
                            in_triage && active_input != desktop::InputTarget::None;
                        let moves = matches!(
                            key,
                            KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown
                        );
                        // A field gets the typed letter. The shortcuts below compare the Latin one.
                        match keyed.shortcut(key) {
                            // Files knows Enter and Escape for a name.
                            _ if (moves || !repeat)
                                && files_ui::key(&shared, key, ctrl, alt, ui.modifiers().shift) => {
                            }
                            // The field with the focus comes first. The page gets Home and End only without one.
                            _ if fields::key(&shared, key, ui.modifiers().shift, ctrl, alt) => {}
                            _ if repeat && !moves => {}
                            KeyCode::F9 => {
                                shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                            }
                            KeyCode::F5 => {
                                shared
                                    .borrow_mut()
                                    .actions
                                    .push(UiAction::CyclePowerProfile);
                            }
                            KeyCode::F7 => {
                                let mut s = shared.borrow_mut();
                                if s.desktop.is_focused(desktop::AppId::Models) && s.sys.has_model {
                                    s.actions.push(UiAction::CloseModelChooser);
                                } else {
                                    s.actions.push(UiAction::OpenModelChooser);
                                }
                            }
                            KeyCode::F8 => {
                                shared.borrow_mut().actions.push(UiAction::ToggleRing0);
                            }
                            KeyCode::PageUp => {
                                shared.borrow_mut().scroll_by(-260.0);
                            }
                            KeyCode::PageDown => {
                                shared.borrow_mut().scroll_by(260.0);
                            }
                            KeyCode::Escape if shared.borrow().desktop.has_popover() => {
                                let mut s = shared.borrow_mut();
                                s.desktop.close_popovers();
                                s.notify();
                            }
                            KeyCode::Up if in_triage && !in_triage_text => {
                                shared.borrow_mut().scroll_by(-90.0);
                            }
                            KeyCode::Down if in_triage && !in_triage_text => {
                                shared.borrow_mut().scroll_by(90.0);
                            }
                            KeyCode::Home if in_triage && !in_triage_text => {
                                shared.borrow_mut().scroll_to_top();
                            }
                            KeyCode::End if in_triage && !in_triage_text => {
                                shared
                                    .borrow_mut()
                                    .scroll_app_to_end(desktop::AppId::Triage);
                            }
                            KeyCode::Escape if in_triage && !in_triage_text => {
                                shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                            }
                            KeyCode::Char('r' | 'R')
                                if in_triage && !in_triage_text && !ctrl && !alt =>
                            {
                                shared.borrow_mut().actions.push(UiAction::RefreshTriage);
                            }
                            _ if in_triage && !in_triage_text => {}
                            KeyCode::Char(c @ '1'..='9') if in_chooser && !ctrl && !alt => {
                                let idx = (c as usize) - ('1' as usize);
                                let mut s = shared.borrow_mut();
                                if idx < s.discovered_models.len() {
                                    s.actions.push(UiAction::LoadModel(idx));
                                }
                            }
                            KeyCode::Char('r' | 'R') if in_chooser && !ctrl && !alt => {
                                shared.borrow_mut().actions.push(UiAction::RescanModels);
                            }
                            KeyCode::Escape if in_chooser => {
                                let mut s = shared.borrow_mut();
                                if s.loading_progress.is_some() {
                                    s.actions.push(UiAction::StopGeneration);
                                } else if s.sys.has_model {
                                    s.actions.push(UiAction::CloseModelChooser);
                                }
                            }
                            _ if in_chooser => {}
                            KeyCode::Char(c) if ctrl && (c == 'c' || c == 'C') => {
                                if !keyed.stop_consumed {
                                    shared.borrow_mut().actions.push(UiAction::StopGeneration);
                                }
                            }
                            KeyCode::Char('f' | 'F')
                                if ctrl
                                    && shared
                                        .borrow()
                                        .desktop
                                        .is_focused(desktop::AppId::Files) =>
                            {
                                let mut s = shared.borrow_mut();
                                s.desktop.active_input = desktop::InputTarget::FilesSearch;
                                s.notify();
                            }
                            KeyCode::Char(c) if ctrl && (c == 'l' || c == 'L') => {
                                if active_input == desktop::InputTarget::TerminalCmd {
                                    shared
                                        .borrow_mut()
                                        .actions
                                        .push(UiAction::TerminalExec(String::from("clear")));
                                } else {
                                    shared.borrow_mut().actions.push(UiAction::ClearChat);
                                }
                            }
                            KeyCode::Up => {
                                shared.borrow_mut().scroll_by(-90.0);
                            }
                            KeyCode::Down => {
                                shared.borrow_mut().scroll_by(90.0);
                            }
                            KeyCode::Home => {
                                shared.borrow_mut().scroll_to_top();
                            }
                            KeyCode::End => {
                                let focused = shared.borrow().desktop.focused();
                                if let Some(fid) = focused {
                                    shared.borrow_mut().scroll_app_to_end(fid);
                                }
                            }
                            KeyCode::Enter => match active_input {
                                desktop::InputTarget::ChatDraft => {
                                    let draft = shared.borrow().draft.clone();
                                    if !draft.trim().is_empty() {
                                        shared
                                            .borrow_mut()
                                            .actions
                                            .push(UiAction::SendPrompt(draft));
                                    }
                                }
                                desktop::InputTarget::KiwixQuery => {
                                    shared.borrow_mut().actions.push(UiAction::KiwixSearch);
                                }
                                desktop::InputTarget::FilesSearch => {
                                    shared.borrow_mut().actions.push(UiAction::FilesQuery);
                                }
                                desktop::InputTarget::FilesName
                                | desktop::InputTarget::EditorBody => {}
                                desktop::InputTarget::EditorName => {
                                    shared.borrow_mut().actions.push(UiAction::EditorSave);
                                }
                                desktop::InputTarget::WebQuery => {
                                    shared.borrow_mut().actions.push(UiAction::WebGo);
                                }
                                desktop::InputTarget::TerminalCmd => {
                                    let mut s = shared.borrow_mut();
                                    match s.terminal.take_submission() {
                                        Some(Ok(cmd)) => {
                                            s.actions.push(UiAction::TerminalExec(cmd))
                                        }
                                        Some(Err(())) => s.actions.push(UiAction::TerminalOverflow),
                                        None => {}
                                    }
                                }
                                desktop::InputTarget::WifiSsid
                                | desktop::InputTarget::WifiPassphrase => {
                                    shared.borrow_mut().actions.push(UiAction::WifiConnect);
                                }
                                desktop::InputTarget::ContainerLabel => {
                                    shared
                                        .borrow_mut()
                                        .actions
                                        .push(UiAction::SaveContainerDraft);
                                }
                                desktop::InputTarget::InstallerQuery => {
                                    shared.borrow_mut().actions.push(UiAction::InstallerSearch);
                                }
                                desktop::InputTarget::None => {
                                    let mut s = shared.borrow_mut();
                                    if s.desktop.is_focused(desktop::AppId::Files)
                                        && let Some(open) = s.files.open_selected()
                                    {
                                        s.actions.push(open);
                                    }
                                }
                            },
                            KeyCode::Escape if files_ui::leave(&shared) => {}
                            KeyCode::Escape => {
                                let mut s = shared.borrow_mut();
                                if s.desktop.active_input == desktop::InputTarget::WifiPassphrase {
                                    s.wifi.clear_passphrase();
                                    s.desktop.active_input = desktop::InputTarget::None;
                                    s.notify();
                                } else if matches!(
                                    s.desktop.active_input,
                                    desktop::InputTarget::WifiSsid
                                        | desktop::InputTarget::ContainerLabel
                                        | desktop::InputTarget::InstallerQuery
                                ) {
                                    s.desktop.active_input = desktop::InputTarget::None;
                                    s.notify();
                                } else if !keyed.stop_consumed {
                                    s.actions.push(UiAction::StopGeneration);
                                }
                            }
                            KeyCode::F1 => {
                                shared.borrow_mut().actions.push(UiAction::ToggleThinking);
                            }
                            KeyCode::F2 => {
                                shared.borrow_mut().actions.push(UiAction::RunBenchmark);
                            }
                            KeyCode::F3 => {
                                shared.borrow_mut().actions.push(UiAction::ClearChat);
                            }
                            KeyCode::F4 => {
                                shared.borrow_mut().actions.push(UiAction::CycleLoopCd);
                            }
                            KeyCode::F6 => {
                                shared.borrow_mut().actions.push(UiAction::ToggleTools);
                            }
                            _ => {}
                        }
                    }
                }
            }
            // Coalesce cursor hover/drag updates once per event batch and honor the returned dirty flag.
            let _ = input::take_live_pointer_delta();
            fb::sync_live_cursor(cursor_x as u32, cursor_y as u32);
            if pointer_dirty {
                let lx = cursor_x / ui_scale;
                let ly = cursor_y / ui_scale;
                let top_ui = cover.as_mut().map_or(&mut *ui, lock_screen::Cover::host);
                #[cfg(feature = "desktop-demo")]
                let moved_dirty = match demo_ui {
                    Some(demo) if !lock_screen::is_shown() => demo.pointer_move(lx, ly),
                    _ => top_ui.pointer_move(lx, ly),
                };
                #[cfg(not(feature = "desktop-demo"))]
                let moved_dirty = top_ui.pointer_move(lx, ly);
                input_triggered_render |= moved_dirty;
            }
            if cursor_moved || fb::is_live_cursor_active() {
                cursor_moved = true;
                #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
                let demo_is_gpu = demo_ui.as_ref().is_some_and(demo_host::DemoSession::is_gpu);
                #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
                let demo_is_gpu = false;
                if demo_is_gpu {
                    #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
                    hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, false);
                } else {
                    hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
                }
            }

            let keyboard = input::keyboard_status();
            if shared.borrow().desktop.keyboard != keyboard {
                let mut s = shared.borrow_mut();
                s.desktop.keyboard = keyboard;
                s.notify();
                input_triggered_render = true;
            }
            let response = first_action.filter(|_| input_triggered_render);
            // 2. Apply committed HTTP/async tool effects, then drain UI actions.

            pass.response = response;
        })();
        self.boot_info = boot_info;
        self.ui_scale = ui_scale;
        self.logical_w = logical_w;
        self.logical_h = logical_h;
        self.cursor_x = cursor_x;
        self.cursor_y = cursor_y;
        self.cursor_moved = cursor_moved;
        self.ring_field = ring_field;
        self.delete_held = delete_held;
        self.was_guest_target = was_guest_target;
        self.dark = dark;
        self.watchdog_activity_ns = watchdog_activity_ns;
        pass.input_triggered_render = input_triggered_render;
    }
}
