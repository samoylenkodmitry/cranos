use crate::desktop_nav::{
    focus_running_program, is_builtin_window, open_builtin_window, open_containers,
    raise_builtin_window, refresh_app_open_state,
};
use crate::ui::UiAction;
use crate::{applications, cpu, desktop, live_window, system_config, tools};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn open_application(&mut self, handle: u64) {
        let opened = match applications::open(handle) {
            Ok(()) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.close_popovers();
                s.notify();
                true
            }
            Err(message) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.close_popovers();
                s.desktop.show_toast(message, cpu::now_nanos());
                s.notify();
                false
            }
        };
        if opened && let Some(state) = applications::window_state(handle) {
            let _ = self.ui.raise_window_by_state(state);
        }
    }

    pub(super) fn focus_v2_window(
        &mut self,
        host_id: cranos_runtime::focus_contract::HostWindowId,
    ) {
        {
            let mut s = self.shared.borrow_mut();
            s.desktop.close_popovers();
            s.notify();
        }
        if let Some(eff) = live_window::activate_v2_dock_task(host_id) {
            if eff != host_id
                && let Some(owner_state) = live_window::v2_window_state(host_id)
            {
                let _ = self.ui.raise_window_by_state(owner_state);
            }
            if let Some((_, state)) = live_window::take_v2_pending_raise() {
                let _ = self.ui.raise_window_by_state(state);
            } else if let Some(state) = live_window::v2_window_state(eff) {
                let _ = self.ui.raise_window_by_state(state);
            }
        }
    }

    pub(super) fn win_open(&mut self, id: desktop::AppId) {
        refresh_app_open_state(&self.shared, id);
        open_builtin_window(&mut self.ui, &self.shared, id);
    }

    pub(super) fn show_containers(&mut self, dock: bool) {
        let id = desktop::AppId::Guest;
        let top = self
            .ui
            .top_normal_window()
            .is_some_and(|(title, state)| is_builtin_window(id, title, state));
        if live_window::shows_guest()
            || !(dock && top && self.shared.borrow().desktop.is_focused(id))
        {
            open_containers(&mut self.ui, &self.shared);
        } else {
            self.shared
                .borrow_mut()
                .actions
                .push(UiAction::WinMinimize(id));
        }
    }

    pub(super) fn win_dock_click(&mut self, id: desktop::AppId) {
        refresh_app_open_state(&self.shared, id);
        let top_builtin = self
            .ui
            .top_normal_window()
            .is_some_and(|(title, state)| is_builtin_window(id, title, state));
        if self.shared.borrow().desktop.is_focused(id) && top_builtin {
            let mut s = self.shared.borrow_mut();
            s.desktop.minimize(id);
            s.desktop.close_popovers();
            s.notify();
        } else {
            open_builtin_window(&mut self.ui, &self.shared, id);
        }
    }

    pub(super) fn start_guest(&mut self, entry: Option<usize>, temporary: bool) {
        if entry.is_some_and(|app| live_window::open_after_close(app, temporary, None)) {
            return;
        }
        if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
            cranos_runtime::app_model::focus_rule_for_launch(
                cranos_runtime::app_model::LaunchTrigger::ExplicitGuestStart,
                temporary,
            )
            && let Some(idx) = entry
            && focus_running_program(&mut self.ui, &self.shared, idx, saved)
        {
            return;
        }
        if let Some(text) = tools::start_error(entry, &tools::start_guest(entry, temporary)) {
            let mut s = self.shared.borrow_mut();
            s.desktop.show_toast(text, cpu::now_nanos());
            s.notify();
        } else {
            let mut s = self.shared.borrow_mut();
            s.desktop.launcher = None;
            s.desktop.open_or_focus(desktop::AppId::Guest);
            s.notify();
        }
    }

    pub(super) fn open_or_resume_container(&mut self, idx: usize) {
        let catalog = live_window::catalog();
        let temporary = catalog
            .get(idx)
            .is_some_and(system_config::default_temporary);
        if live_window::open_after_close(idx, temporary, None) {
            return;
        }
        if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
            cranos_runtime::app_model::focus_rule_for_launch(
                cranos_runtime::app_model::LaunchTrigger::ContainerIcon,
                temporary,
            )
            && focus_running_program(&mut self.ui, &self.shared, idx, saved)
        {
            return;
        }
        let answer = tools::start_guest(Some(idx), temporary);
        if let Some(text) = tools::start_error(Some(idx), &answer) {
            let mut s = self.shared.borrow_mut();
            s.desktop.show_toast(text, cpu::now_nanos());
            s.notify();
        } else {
            open_builtin_window(&mut self.ui, &self.shared, desktop::AppId::Guest);
        }
    }

    pub(super) fn close_or_quit_guest(&mut self, surface: u64, quits: bool) {
        #[cfg(feature = "wgpu-custom")]
        crate::wgpu_custom::revoke_surface_shaders(surface);
        live_window::close_and_show_next(
            surface,
            if quits {
                live_window::quit
            } else {
                live_window::close
            },
        );
        self.shared.borrow_mut().notify();
    }

    pub(super) fn show_guest(
        &mut self,
        binding: cranos_runtime::surface::Binding,
        launch: Option<u32>,
        dock: bool,
    ) {
        let hides = live_window::common_guests().iter().any(|guest| {
            guest.binding == binding && guest.launch == launch && guest.shown && guest.hides
        });
        let next = if dock && hides {
            live_window::use_guest(binding);
            UiAction::WinDockClick(desktop::AppId::Guest)
        } else if live_window::show_program(binding, launch.as_slice()) {
            UiAction::WinOpen(desktop::AppId::Guest)
        } else {
            return;
        };
        let mut s = self.shared.borrow_mut();
        s.actions.push(next);
        s.notify();
    }

    pub(super) fn win_maximize(&mut self, id: desktop::AppId) {
        {
            let mut s = self.shared.borrow_mut();
            s.desktop.toggle_maximize(id);
            s.notify();
        }
        let _ = raise_builtin_window(&mut self.ui, id);
    }

    pub(super) fn zoom_v2_window(&mut self, host_id: cranos_runtime::focus_contract::HostWindowId) {
        let mut s = self.shared.borrow_mut();
        live_window::toggle_v2_window_maximize(
            host_id,
            s.desktop.workspace_w(),
            s.desktop.workspace_h(),
        );
        s.notify();
    }

    pub(super) fn win_minimize_all(&mut self) {
        live_window::minimize_v2_windows(None);
        let mut s = self.shared.borrow_mut();
        s.desktop.minimize_all();
        s.notify();
    }
}
