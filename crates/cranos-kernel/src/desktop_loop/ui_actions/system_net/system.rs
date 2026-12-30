use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::desktop_llm::set_str_in_place;
use crate::desktop_loop::DesktopLoop;
use crate::desktop_nav::raise_builtin_window;
use crate::llm_session::LlmSession;
use crate::{
    app_registry, cpu, desktop, disk_look, kprintln, power, ring0, system_config, system_ui,
    triage_look,
};

impl DesktopLoop {
    pub(in crate::desktop_loop::ui_actions) fn set_power_profile(&mut self, name: &'static str) {
        let prof = match name {
            "Quiet" => power::PowerProfile::Quiet,
            "Turbo" => power::PowerProfile::Turbo,
            _ => power::PowerProfile::Auto,
        };
        power::set_profile(prof);
        let mut s = self.shared.borrow_mut();
        set_str_in_place(&mut s.power_label, prof.label());
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn cycle_power_profile(&mut self) {
        let prof = power::cycle_profile();
        power::tick(self.session.as_ref().is_some_and(LlmSession::is_busy));
        kprintln!("[power] Profile -> {}", prof.label());
        let mut s = self.shared.borrow_mut();
        set_str_in_place(&mut s.power_label, prof.label());
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn toggle_ring0(&mut self) {
        let unlocked = ring0::toggle_write_unlock();
        let mut s = self.shared.borrow_mut();
        s.ring0_unlocked = unlocked;
        s.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn toggle_triage(&mut self) {
        let opening = !self
            .shared
            .borrow()
            .desktop
            .is_visible(desktop::AppId::Triage);
        if opening {
            let on_triage = self.shared.borrow().system_tab == system_ui::SystemTab::Triage;
            disk_look::start();
            if on_triage {
                triage_look::start_if_idle();
            }
            {
                let mut s = self.shared.borrow_mut();
                s.desktop.open_or_focus(desktop::AppId::Triage);
                s.scroll_app_to_top(desktop::AppId::Triage);
                s.notify();
            }
            let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Triage);
        } else {
            let mut s = self.shared.borrow_mut();
            s.desktop.close(desktop::AppId::Triage);
            s.notify();
        }
    }

    pub(in crate::desktop_loop::ui_actions) fn update_config(
        &mut self,
        change: system_config::ConfigChange,
    ) {
        self.shared.borrow_mut().desktop.dock_pull = None;
        match system_config::apply_change(change) {
            Ok(_) => {
                app_registry::refresh();
                // The control shows the new value. Only a failure needs a message.
                self.shared.borrow_mut().notify();
            }
            Err(err) => {
                let mut s = self.shared.borrow_mut();
                s.desktop
                    .show_toast(join2("The setting was not saved: ", &err), cpu::now_nanos());
                s.notify();
            }
        }
    }
}
