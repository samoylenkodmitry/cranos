use crate::cranpose_host::Modifiers;
use crate::desktop_host::{RoutedInput, route_host_input};
use crate::desktop_nav::{KeyReader, key_reader, takes_repeat};
use crate::input::{InputEvent, KeyCode};
use crate::ui::UiAction;
use crate::{cpu, desktop, input, kprintln, launcher, live_window, power};

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(in crate::desktop_loop) fn drain_input_events(&mut self, pass: &mut PassState) {
        // 1. Process hardware input events (USB xHCI, PS/2, COM1 serial)
        self.sync_focus_before_input();

        let polled_ns = pass.polled_ns;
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
            self.watchdog_activity_ns = cpu::now_nanos();
            // The first key or click only turns the display on.
            let presses = matches!(
                ev,
                InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. }
            );
            if self.idle.used(cpu::now_nanos()) && presses {
                input::stop_repeat();
                continue;
            }
            if self.try_route_overlay_input(
                &keyed,
                &mut pointer_dirty,
                &mut pass.input_triggered_render,
            ) {
                continue;
            }
            let delete_was_held = self.delete_held;
            match ev {
                InputEvent::KeyDown {
                    key: KeyCode::Delete,
                    ..
                } => self.delete_held = true,
                InputEvent::KeyUp {
                    key: KeyCode::Delete,
                } => self.delete_held = false,
                _ => {}
            }
            if self.handle_global_key_event(
                &keyed,
                key_code,
                delete_was_held,
                &mut pass.input_triggered_render,
            ) {
                continue;
            }
            // The open launcher takes the keys before every window.
            if let InputEvent::KeyDown {
                key,
                shift,
                ctrl,
                alt,
            } = ev
                && !(repeat && key == KeyCode::Enter)
                && launcher::key(&self.shared, key, shift, ctrl, alt)
            {
                pass.input_triggered_render = true;
                continue;
            }
            if let Some(guest_key) = &guest_key {
                let pressed = matches!(ev, InputEvent::KeyDown { .. });
                let v2_wid = if !self.shared.borrow().desktop.has_popover() {
                    self.ui
                        .top_normal_window()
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
                if self
                    .ui
                    .active_window_state()
                    .is_some_and(live_window::is_dedicated_guest_window)
                    && if pressed {
                        live_window::press_guest_key(&self.shared.borrow().desktop, guest_key)
                    } else {
                        live_window::release_guest_key(key_code)
                    }
                {
                    continue;
                }
            }
            if let InputEvent::KeyDown { key, .. } = ev
                && repeat
                && !takes_repeat(&self.shared.borrow(), key)
            {
                continue;
            }
            if let InputEvent::ModifiersChanged { .. } = ev {
                live_window::change_modifiers(self.ui.pressed_window_state().is_some());
            }
            if let InputEvent::KeyDown {
                key: KeyCode::Char('t' | 'T'),
                ctrl: true,
                alt: true,
                ..
            } = ev
            {
                self.shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::WinOpen(desktop::AppId::Terminal));
                pass.input_triggered_render = true;
                continue;
            }
            if let InputEvent::KeyDown {
                key: KeyCode::Tab,
                ctrl: false,
                alt: false,
                ..
            } = ev
            {
                let mut s = self.shared.borrow_mut();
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
                    pass.input_triggered_render = true;
                    continue;
                }
            }
            if let InputEvent::MouseButton { button, pressed } = ev {
                let lx = self.cursor_x / self.ui_scale;
                let ly = self.cursor_y / self.ui_scale;
                if live_window::intercept_grabbing_popup_mouse_button(button, pressed, lx, ly) {
                    pass.input_triggered_render = true;
                    continue;
                }
            }
            // Return and Space go to the newest of both, the ring or a text field.
            let field = self.shared.borrow().desktop.active_input;
            let new_field = field != self.ring_field && field != desktop::InputTarget::None;
            if new_field || matches!(ev, InputEvent::MouseButton { pressed: true, .. }) {
                self.ui.hide_ring();
            }
            self.ring_field = field;
            let reader = match ev {
                InputEvent::KeyDown { key, .. } => key_reader(&self.ui, &self.shared.borrow(), key),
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
                    self.ui
                        .controls()
                        .into_iter()
                        .find(|control| control.focused)
                } else {
                    None
                };
                self.shared.borrow_mut().ring_place =
                    ring.map(|control| (control.x, control.y + control.h));
            }
            let routed = match ev {
                InputEvent::KeyDown {
                    key,
                    shift,
                    ctrl,
                    alt,
                } if reader == KeyReader::Window => {
                    self.ui.set_modifiers(Modifiers {
                        shift,
                        ctrl,
                        alt,
                        meta: self.ui.modifiers().meta,
                    });
                    RoutedInput::UnhandledKeyDown { key, ctrl, alt }
                }
                InputEvent::KeyDown { .. } if reader == KeyReader::Nobody => {
                    RoutedInput::Consumed(false)
                }
                _ => route_host_input(
                    &mut self.ui,
                    &keyed,
                    self.boot_info.fb.width,
                    self.boot_info.fb.height,
                    self.ui_scale,
                    &mut self.cursor_x,
                    &mut self.cursor_y,
                    &mut self.cursor_moved,
                    &mut pointer_dirty,
                ),
            };
            match routed {
                RoutedInput::Consumed(dirty) => {
                    pass.input_triggered_render |= dirty;
                }
                RoutedInput::WheelConsumed(consumed) => {
                    pass.input_triggered_render |= consumed;
                    if consumed {
                        let chat_scroll =
                            self.shared.borrow().win_scrolls[desktop::AppId::Chat.index()];
                        if let Some(st) = chat_scroll {
                            let max = st.max_value();
                            let val = st.value_non_reactive();
                            self.shared.borrow_mut().pin_to_bottom = (max - val) <= 36.0;
                        }
                    }
                    if power::snapshot().is_hypervisor {
                        let s = self.shared.borrow();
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
                    pass.input_triggered_render = true;
                    self.handle_unhandled_host_key(&keyed, key, ctrl, alt);
                }
            }
        }
        // 2. Apply committed HTTP/async tool effects, then drain UI actions.
        self.finish_pointer_and_keyboard(pointer_dirty, first_action, pass);
    }
}
