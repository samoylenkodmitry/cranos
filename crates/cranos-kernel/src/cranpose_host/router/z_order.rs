use cranpose::{WindowFocus, WindowLevel};
use cranpose_app_shell::{AppShell, RootId};
use cranpose_core::NodeId;
use cranpose_render_common::Renderer;

use super::super::managed::{ActiveDrag, level_rank};
use super::state::WindowRouter;

impl WindowRouter {
    pub(in super::super) fn detach_interaction<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        id: NodeId,
    ) {
        if self.hovered_root == RootId::Window(id) {
            self.hovered_root = RootId::Primary;
        }
        if self.pressed_root == Some(RootId::Window(id)) {
            self.pressed_root = None;
            self.pressed_buttons = 0;
        }
        if matches!(
            self.active_drag,
            Some(ActiveDrag::Move { id: did, .. } | ActiveDrag::Resize { id: did, .. })
                if did == id
        ) {
            self.active_drag = None;
        }
        if self.active_root == RootId::Window(id) {
            let next_active = self
                .windows
                .iter()
                .rev()
                .find(|w| w.id != id && w.visible && w.focus != WindowFocus::Never)
                .map_or(RootId::Primary, |w| RootId::Window(w.id));
            self.active_root = next_active;
            self.window_host
                .in_scope(|| shell.set_active_root(next_active));
            self.z_dirty = true;
        }
    }

    pub(in super::super) fn insert_order_index(&self, level: WindowLevel) -> usize {
        let rank = level_rank(level);
        self.windows
            .iter()
            .position(|w| level_rank(w.level) > rank)
            .unwrap_or(self.windows.len())
    }

    pub(in super::super) fn sort_by_level(&mut self) {
        self.windows.sort_by_key(|w| level_rank(w.level));
    }

    pub fn raise_window<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        id: NodeId,
    ) -> bool {
        let Some(idx) = self.window_index(id) else {
            return false;
        };
        let level = self.windows[idx].level;
        let focus = self.windows[idx].focus;
        let mut changed = false;
        let target_pos = {
            let rank = level_rank(level);
            self.windows
                .iter()
                .rposition(|w| level_rank(w.level) == rank)
                .unwrap_or(idx)
        };
        if idx != target_pos {
            let win = self.windows.remove(idx);
            self.windows.insert(target_pos, win);
            self.z_dirty = true;
            changed = true;
        }
        if focus != WindowFocus::Never && self.active_root != RootId::Window(id) {
            self.active_root = RootId::Window(id);
            self.window_host
                .in_scope(|| shell.set_active_root(RootId::Window(id)));
            self.z_dirty = true;
            changed = true;
        }
        changed
    }

    pub fn raise_window_matching<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        mut pred: impl FnMut(&str, Option<cranpose::WindowState>) -> bool,
    ) -> bool {
        let Some(id) = self
            .windows
            .iter()
            .find(|w| pred(&w.title, w.window.state()))
            .map(|w| w.id)
        else {
            return false;
        };
        self.raise_window(shell, id)
    }

    pub fn raise_window_by_state<R: Renderer<Error: core::fmt::Debug>>(
        &mut self,
        shell: &mut AppShell<R>,
        state: cranpose::WindowState,
    ) -> bool {
        self.raise_window_matching(shell, |_, s| s == Some(state))
    }

    pub fn top_normal_window(&self) -> Option<(&str, Option<cranpose::WindowState>)> {
        self.windows
            .iter()
            .rev()
            .find(|w| w.visible && w.level == WindowLevel::Normal)
            .map(|w| (w.title.as_str(), w.window.state()))
    }
}
