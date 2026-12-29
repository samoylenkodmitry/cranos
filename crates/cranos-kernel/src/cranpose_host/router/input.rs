use cranpose_app_shell::{AppShell, RootId, WheelScroll};
use cranpose_foundation::PointerSource;
use cranpose_render_common::Renderer;
use cranpose_ui::{KeyEventType, Modifiers, Point};

use super::super::keys::build_key_event;
use super::state::WindowRouter;
use crate::input::KeyCode;

impl WindowRouter {
    pub(super) fn leave_root<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        root: RootId,
    ) -> bool {
        self.window_host.in_scope(|| match shell.surface(root) {
            Some(mut surface) if !surface.has_active_pointer_gesture() => {
                surface.set_cursor(-1.0, -1.0)
            }
            _ => false,
        })
    }

    pub(super) fn local_coords(
        &self,
        root: RootId,
        lx: f32,
        ly: f32,
        force_local: bool,
    ) -> Option<(f32, f32)> {
        match root {
            RootId::Primary => Some((lx, ly)),
            RootId::Window(id) => self.window_index(id).and_then(|idx| {
                let win = &self.windows[idx];
                if force_local {
                    let (cx, cy) = win.content_origin();
                    Some((lx - cx, ly - cy))
                } else {
                    win.content_local(lx, ly)
                }
            }),
        }
    }

    pub(super) fn deliver_cursor<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        root: RootId,
        lx: f32,
        ly: f32,
        force_local: bool,
    ) -> bool {
        let (tx, ty) = self
            .local_coords(root, lx, ly, force_local)
            .unwrap_or((-1.0, -1.0));
        let mut new_icon = None;
        let dirty = self.window_host.in_scope(|| {
            let Some(mut surface) = shell.surface(root) else {
                return false;
            };
            surface.set_pointer_source(PointerSource::Mouse);
            let moved = surface.set_cursor(tx, ty);
            new_icon = surface.take_pointer_icon_change();
            moved
        });
        if let Some(icon) = new_icon {
            self.pointer_icon = icon;
        }
        dirty
    }

    fn is_guest(&self, root: RootId) -> bool {
        let RootId::Window(id) = root else {
            return false;
        };
        let state = self
            .window_index(id)
            .and_then(|index| self.windows[index].window.state());
        state.is_some_and(|state| {
            crate::live_window::v2_host_id_for_state(state).is_some()
                || crate::desktop_apps::is_builtin_window_state(crate::desktop::AppId::Guest, state)
        })
    }

    pub fn pointer_wheel<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        dx: f32,
        dy: f32,
        uptime_ms: u64,
    ) -> bool {
        let target = self.hit_test(self.cursor_x, self.cursor_y);
        let Some((tx, ty)) = self.local_coords(target, self.cursor_x, self.cursor_y, false) else {
            return false;
        };
        let mods = self.modifiers;
        let mut wheel = WheelScroll::new(Point::new(dx, dy), uptime_ms).with_modifiers(mods);
        // Ctrl makes a zoom of the wheel and Alt a turn to the side. A guest decides this itself.
        if self.is_guest(target) {
            wheel.modifiers = Modifiers::default();
        }
        self.window_host.in_scope(|| {
            shell.set_modifiers(mods);
            let Some(mut surface) = shell.surface(target) else {
                return false;
            };
            surface.set_pointer_source(PointerSource::Mouse);
            surface.wheel_scrolled_at(tx, ty, wheel)
        })
    }

    pub fn key_event<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        key: KeyCode,
        shortcut: KeyCode,
        event_type: KeyEventType,
    ) -> bool {
        let Some(ev) = build_key_event(key, shortcut, self.modifiers, event_type) else {
            return false;
        };
        let target = self.active_root();
        self.window_host.in_scope(|| {
            shell
                .surface(target)
                .is_some_and(|mut surface| surface.on_key_event(&ev))
        })
    }
}
