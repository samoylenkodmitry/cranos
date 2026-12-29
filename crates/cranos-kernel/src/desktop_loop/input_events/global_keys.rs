use cranos_runtime::session_end::Goal;

use crate::input::{InputEvent, KeyCode, KeyedEvent};
use crate::ui::UiAction;
use crate::{cranpose_host, desktop, input, live_window, session_end, system_config};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn handle_global_key_event(
        &mut self,
        keyed: &KeyedEvent,
        key_code: u32,
        delete_was_held: bool,
        input_triggered_render: &mut bool,
    ) -> bool {
        let (ev, repeat) = (keyed.event, keyed.repeat);
        if let InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        } = ev
        {
            let asked = self.shared.borrow().desktop.end_dialog;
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
                self.shared.borrow_mut().actions.extend(next);
                *input_triggered_render = true;
                return true;
            }
            let waits = |d: &desktop::DesktopState| {
                d.link_question.is_some() || d.memory_question.is_some()
            };
            if asked.is_some() || waits(&self.shared.borrow().desktop) {
                // Only Escape has a meaning here. No other key reaches a program.
                if key == KeyCode::Escape {
                    let mut s = self.shared.borrow_mut();
                    s.desktop.close_popovers();
                    s.notify();
                    *input_triggered_render = true;
                }
                return true;
            }
            let recording_hk = self.shared.borrow().hotkey_recording_id.clone();
            if let Some(rec_id) = recording_hk {
                if repeat {
                    return true;
                }
                if key == KeyCode::Escape {
                    self.shared
                        .borrow_mut()
                        .actions
                        .push(UiAction::HotkeyCancelRecord);
                    *input_triggered_render = true;
                    return true;
                }
                if let Some(key_tok) = key.hotkey_name() {
                    let mods = cranos_runtime::hotkeys::HotkeyModifiers {
                        ctrl,
                        alt,
                        shift,
                        meta: input::meta_pressed(),
                    };
                    if let Ok(chord) = cranos_runtime::hotkeys::HotkeyChord::new(mods, key_tok) {
                        let hks = system_config::effective_hotkeys();
                        if let Some(mut cur) = hks.into_iter().find(|h| h.id == rec_id) {
                            cur.chord = chord;
                            let mut s = self.shared.borrow_mut();
                            s.hotkey_recording_id = None;
                            s.actions.push(UiAction::UpdateConfig(
                                system_config::ConfigChange::SetHotkey(cur),
                            ));
                            s.notify();
                            *input_triggered_render = true;
                            return true;
                        }
                    }
                }
            }
            let v2_focused_wid = if !self.shared.borrow().desktop.has_popover() {
                self.ui
                    .top_normal_window()
                    .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                    .and_then(live_window::resolve_v2_focus_target)
            } else {
                None
            };
            let guest_focused = v2_focused_wid.is_some()
                || (self
                    .ui
                    .active_window_state()
                    .is_some_and(live_window::is_dedicated_guest_window)
                    && self
                        .shared
                        .borrow()
                        .desktop
                        .is_focused(desktop::AppId::Guest)
                    && !self.shared.borrow().desktop.has_popover());
            let focus_snap = {
                let s = self.shared.borrow();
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
                if matched.is_some() && repeat && !self.key_tracker.is_held(key_code) {
                    return true;
                }
                if let Some(binding) = matched {
                    let decision = self.key_tracker.on_key_down(
                        cranos_runtime::focus_contract::KeyDownInput {
                            key_code,
                            is_repeat: key_code != 0 && self.key_tracker.is_held(key_code),
                            matches_host_global: true,
                            one_shot_global: true,
                            intercept_in_guest: binding.intercept_in_guest,
                            matches_focused_menu_shortcut: false,
                        },
                        &focus_snap,
                    );
                    if decision == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                    {
                        let mut s = self.shared.borrow_mut();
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
                                    desktop::AppId::from_builtin_boot_app(b)
                                        .map_or(UiAction::OpenAppInstaller, UiAction::WinOpen),
                                );
                            }
                            cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id) => {
                                s.actions.push(UiAction::LaunchAppRecord(app_id));
                            }
                        }
                        *input_triggered_render = true;
                        return true;
                    } else if decision == cranos_runtime::focus_contract::KeyDownDecision::Swallow {
                        return true;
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
                    let decision = self.key_tracker.on_key_down(
                        cranos_runtime::focus_contract::KeyDownInput {
                            key_code,
                            is_repeat: key_code != 0 && self.key_tracker.is_held(key_code),
                            matches_host_global: true,
                            one_shot_global: true,
                            intercept_in_guest: intercept_guest,
                            matches_focused_menu_shortcut: false,
                        },
                        &focus_snap,
                    );
                    if decision == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                        && cranpose::menu_host::dispatch_shortcut(sc)
                    {
                        self.shared.borrow_mut().notify();
                        *input_triggered_render = true;
                        return true;
                    } else if decision == cranos_runtime::focus_contract::KeyDownDecision::Swallow {
                        return true;
                    }
                }
            }
            if matches!(key, KeyCode::Escape)
                && !ctrl
                && !alt
                && !shift
                && !self.shared.borrow().desktop.has_popover()
                && !live_window::has_grabbing_v2_popup()
                && let Some(fs_wid) = self
                    .ui
                    .top_normal_window()
                    .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                    .and_then(live_window::resolve_v2_focus_target)
                    .filter(|&wid| live_window::is_v2_window_fullscreen(wid))
            {
                let decision = self.key_tracker.on_key_down(
                    cranos_runtime::focus_contract::KeyDownInput {
                        key_code,
                        is_repeat: key_code != 0 && self.key_tracker.is_held(key_code),
                        matches_host_global: true,
                        one_shot_global: true,
                        intercept_in_guest: true,
                        matches_focused_menu_shortcut: false,
                    },
                    &focus_snap,
                );
                if decision == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                    && live_window::exit_v2_fullscreen(fs_wid)
                {
                    self.shared.borrow_mut().notify();
                    *input_triggered_render = true;
                    return true;
                } else if decision == cranos_runtime::focus_contract::KeyDownDecision::Swallow {
                    return true;
                }
            }
            if key_code != 0 {
                let _ = self.key_tracker.on_key_down(
                    cranos_runtime::focus_contract::KeyDownInput {
                        key_code,
                        is_repeat: self.key_tracker.is_held(key_code),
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
            match self.key_tracker.on_key_up(key_code) {
                cranos_runtime::focus_contract::KeyUpDecision::Swallow => return true,
                cranos_runtime::focus_contract::KeyUpDecision::DeliverToGuest(wid) => {
                    if wid.0 >= 1000 {
                        live_window::release_v2_key(wid, key_code);
                    } else {
                        live_window::release_guest_key(key_code);
                    }
                    return true;
                }
                cranos_runtime::focus_contract::KeyUpDecision::DeliverToNative(_) => {}
            }
        }
        false
    }
}
