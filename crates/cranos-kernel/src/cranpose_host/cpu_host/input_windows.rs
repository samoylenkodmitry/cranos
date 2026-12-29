use alloc::string::String;

use cranpose_app_shell::RootId;
use cranpose_foundation::PointerButton;
use cranpose_ui::{KeyEventType, Modifiers};

use super::super::managed::{ActiveDrag, PressCallback};
use super::host::CranposeHost;
use crate::input::KeyCode;

impl CranposeHost {
    pub fn set_hidden(&mut self, hidden: bool) {
        self.hidden = hidden;
        self.needs_initial_paint = true;
    }

    pub fn set_work_area(&mut self, top: f32, bottom: f32) {
        self.router.set_work_area(top, bottom);
    }

    pub fn set_on_press(&mut self, callback: PressCallback) {
        self.router.set_on_press(callback);
    }

    pub fn set_modifiers(&mut self, modifiers: Modifiers) {
        self.router.set_modifiers(&mut self.shell, modifiers);
    }

    pub fn modifiers(&self) -> Modifiers {
        self.router.modifiers()
    }

    pub fn pointer_move(&mut self, lx: f32, ly: f32) -> bool {
        self.router.pointer_move(&mut self.shell, lx, ly)
    }

    pub fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        self.router.pointer_button(&mut self.shell, button, pressed)
    }

    pub fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        self.router
            .pointer_wheel(&mut self.shell, dx, dy, uptime_ms)
    }

    pub fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        self.router
            .key_event(&mut self.shell, key, shortcut, event_type)
    }

    pub fn raise_window_matching(
        &mut self,
        pred: impl FnMut(&str, Option<cranpose::WindowState>) -> bool,
    ) -> bool {
        self.router.raise_window_matching(&mut self.shell, pred)
    }

    pub fn raise_window_by_state(&mut self, state: cranpose::WindowState) -> bool {
        self.router.raise_window_by_state(&mut self.shell, state)
    }

    pub fn top_normal_window(&self) -> Option<(&str, Option<cranpose::WindowState>)> {
        self.router.top_normal_window()
    }

    pub fn active_window_state(&self) -> Option<cranpose::WindowState> {
        self.router
            .windows
            .iter()
            .find(|w| w.visible && self.router.active_root() == RootId::Window(w.id))
            .and_then(|w| w.window.state())
    }

    pub fn pressed_window_state(&self) -> Option<cranpose::WindowState> {
        let router = &self.router;
        let RootId::Window(id) = router
            .pressed_root
            .filter(|_| router.pressed_buttons != 0)?
        else {
            return None;
        };
        router
            .window_index(id)
            .and_then(|index| router.windows[index].window.state())
    }

    pub fn start_move_drag_by_state(&mut self, state: cranpose::WindowState) -> bool {
        let Some(win) = self
            .router
            .windows
            .iter()
            .rev()
            .find(|w| w.visible && w.window.state() == Some(state))
        else {
            return false;
        };
        let id = win.id;
        let grab_dx = self.router.cursor_x - win.outer_x;
        let grab_dy = self.router.cursor_y - win.outer_y;
        self.router.active_drag = Some(ActiveDrag::Move {
            id,
            grab_dx,
            grab_dy,
        });
        true
    }

    pub fn wants_picture(&mut self, state: cranpose::WindowState) -> bool {
        self.cached_surface(state)
            .is_some_and(|cached| cached.wants_picture)
    }

    pub fn use_scene(&mut self, state: cranpose::WindowState) {
        if let Some(cached) = self.cached_surface(state) {
            cached.use_scene();
        }
    }

    pub fn window_count(&self) -> usize {
        self.router.windows.len()
    }

    pub fn active_root(&self) -> RootId {
        self.router.active_root()
    }

    pub fn hovered_root(&self) -> RootId {
        self.router.hovered_root()
    }

    pub fn debug_summary(&self) -> String {
        self.router.debug_summary()
    }

    pub fn hide_ring(&mut self) {
        let changed = {
            let _scope = self.shell.app_context().enter_scope();
            if cranpose_ui::set_keyboard_focus_visible(false) {
                cranpose_ui::request_render_invalidation();
                true
            } else {
                false
            }
        };
        if changed {
            self.shell.mark_dirty();
        }
    }
}
