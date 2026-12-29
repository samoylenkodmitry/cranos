#[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
use crate::demo_host;
use crate::desktop_host::{RoutedInput, route_host_input};
#[cfg(feature = "desktop-demo")]
use crate::desktop_llm::close_demo_session;
use crate::input::KeyedEvent;
#[cfg(feature = "desktop-demo")]
use crate::input::{InputEvent, KeyCode};
use crate::{desktop, fb, input, live_window, lock_screen};

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn sync_focus_before_input(&mut self) {
        self.trace.dispatch();
        if self
            .shared
            .borrow_mut()
            .desktop
            .sync_active_native_window(self.ui.top_normal_window())
        {
            self.shared.borrow_mut().notify();
        }
        if let Some((_, ws)) = live_window::take_v2_pending_raise() {
            let _ = self.ui.raise_window_by_state(ws);
        }
        if let Some(ws) = live_window::take_pending_guest_raise() {
            let _ = self.ui.raise_window_by_state(ws);
        }
        let v2_active_wid = if self.cover.is_none() && !self.shared.borrow().desktop.has_popover() {
            self.ui
                .top_normal_window()
                .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                .and_then(|wid| {
                    let eff = live_window::resolve_v2_focus_target(wid)?;
                    if eff != wid
                        && let Some(ws) = live_window::v2_window_state(eff)
                    {
                        let _ = self.ui.raise_window_by_state(ws);
                    }
                    Some(eff)
                })
        } else {
            None
        };
        let now_guest_target = if let Some(v2_wid) = v2_active_wid {
            Some(v2_wid)
        } else if self.cover.is_none()
            && self
                .ui
                .active_window_state()
                .is_some_and(live_window::is_dedicated_guest_window)
            && self
                .shared
                .borrow()
                .desktop
                .is_focused(desktop::AppId::Guest)
            && !self.shared.borrow().desktop.has_popover()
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
        let dragged = self
            .ui
            .pressed_window_state()
            .and_then(live_window::v2_host_id_for_state);
        if self.was_guest_target != now_guest_target
            && (dragged.is_none() || dragged != self.was_guest_target)
        {
            if let Some(old_wid) = self.was_guest_target {
                for (key, _) in self.key_tracker.release_for_blur(old_wid) {
                    if old_wid.0 >= 1000 {
                        live_window::release_v2_key(old_wid, key);
                    } else {
                        live_window::release_guest_key(key);
                    }
                }
            }
            live_window::set_v2_focus(v2_active_wid);
            self.was_guest_target = now_guest_target;
        }
    }

    pub(super) fn try_route_overlay_input(
        &mut self,
        keyed: &KeyedEvent,
        pointer_dirty: &mut bool,
        input_triggered_render: &mut bool,
    ) -> bool {
        if let Some(cover) = self.cover.as_mut() {
            if cover.takes(keyed) {
                *input_triggered_render = true;
                return true;
            }
            if let RoutedInput::Consumed(true) | RoutedInput::WheelConsumed(true) = route_host_input(
                cover.host(),
                keyed,
                self.boot_info.fb.width,
                self.boot_info.fb.height,
                self.ui_scale,
                &mut self.cursor_x,
                &mut self.cursor_y,
                &mut self.cursor_moved,
                pointer_dirty,
            ) {
                *input_triggered_render = true;
            }
            return true;
        }
        #[cfg(feature = "desktop-demo")]
        if self.demo_ui.is_some() {
            if matches!(
                keyed.event,
                InputEvent::KeyDown {
                    key: KeyCode::Escape,
                    ..
                } | InputEvent::KeyDown {
                    key: KeyCode::F10,
                    shift: true,
                    ..
                }
            ) {
                close_demo_session(
                    &mut self.demo_ui,
                    &mut self.ui,
                    &mut self.hw_fb,
                    self.cursor_moved,
                );
                *pointer_dirty = false;
                *input_triggered_render = true;
                return true;
            }
            if let Some(d_ui) = self.demo_ui.as_mut() {
                match route_host_input(
                    d_ui,
                    keyed,
                    self.boot_info.fb.width,
                    self.boot_info.fb.height,
                    self.ui_scale,
                    &mut self.cursor_x,
                    &mut self.cursor_y,
                    &mut self.cursor_moved,
                    pointer_dirty,
                ) {
                    RoutedInput::Consumed(dirty) | RoutedInput::WheelConsumed(dirty) => {
                        *input_triggered_render |= dirty;
                    }
                    RoutedInput::UnhandledKeyDown { .. } => {}
                }
            }
            return true;
        }
        false
    }

    pub(super) fn finish_pointer_and_keyboard(
        &mut self,
        pointer_dirty: bool,
        first_action: Option<u64>,
        pass: &mut PassState,
    ) {
        // Coalesce cursor hover/drag updates once per event batch and honor the returned dirty flag.
        let _ = input::take_live_pointer_delta();
        fb::sync_live_cursor(self.cursor_x as u32, self.cursor_y as u32);
        if pointer_dirty {
            let lx = self.cursor_x / self.ui_scale;
            let ly = self.cursor_y / self.ui_scale;
            let top_ui = self
                .cover
                .as_mut()
                .map_or(&mut self.ui, lock_screen::Cover::host);
            #[cfg(feature = "desktop-demo")]
            let moved_dirty = match self.demo_ui.as_mut() {
                Some(demo) if !lock_screen::is_shown() => demo.pointer_move(lx, ly),
                _ => top_ui.pointer_move(lx, ly),
            };
            #[cfg(not(feature = "desktop-demo"))]
            let moved_dirty = top_ui.pointer_move(lx, ly);
            pass.input_triggered_render |= moved_dirty;
        }
        if self.cursor_moved || fb::is_live_cursor_active() {
            self.cursor_moved = true;
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            let demo_is_gpu = self
                .demo_ui
                .as_ref()
                .is_some_and(demo_host::DemoSession::is_gpu);
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            let demo_is_gpu = false;
            if demo_is_gpu {
                #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
                self.hw_fb
                    .draw_cursor_direct(self.cursor_x as u32, self.cursor_y as u32, false);
            } else {
                self.hw_fb
                    .draw_cursor(self.cursor_x as u32, self.cursor_y as u32);
            }
        }

        let keyboard = input::keyboard_status();
        if self.shared.borrow().desktop.keyboard != keyboard {
            let mut s = self.shared.borrow_mut();
            s.desktop.keyboard = keyboard;
            s.notify();
            pass.input_triggered_render = true;
        }
        pass.response = first_action.filter(|_| pass.input_triggered_render);
    }
}
