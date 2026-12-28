use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::sanitize_hk_app_id;
use cranos_runtime::session_end::{Goal, Origin};

use crate::desktop_host::run_sleep_request;
use crate::desktop_nav::open_containers;
use crate::{
    cpu, ended_programs, lock_screen, session_end, shell_ui, system_config, system_ui,
    zygote_bridge,
};

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn hotkey_start_record(&mut self, id: String) {
        let mut s = self.shared.borrow_mut();
        s.hotkey_recording_id = Some(id);
        s.notify();
    }

    pub(super) fn hotkey_cancel_record(&mut self) {
        let mut s = self.shared.borrow_mut();
        s.hotkey_recording_id = None;
        s.notify();
    }

    pub(super) fn hotkey_toggle_guest(&mut self, id: &str) {
        if let Some(mut cur) = system_config::effective_hotkeys()
            .into_iter()
            .find(|h| h.id == id)
        {
            cur.intercept_in_guest = !cur.intercept_in_guest;
            let _ = system_config::apply_change(system_config::ConfigChange::SetHotkey(cur));
            self.shared.borrow_mut().notify();
        }
    }

    pub(super) fn hotkey_add_app(&mut self, app_id: String) {
        let id = sanitize_hk_app_id(&app_id);
        let binding = cranos_runtime::hotkeys::HotkeyBinding {
            id: id.clone(),
            chord: cranos_runtime::hotkeys::HotkeyChord {
                mods: cranos_runtime::hotkeys::HotkeyModifiers {
                    ctrl: true,
                    alt: true,
                    shift: false,
                    meta: false,
                },
                key: String::from("f12"),
            },
            action: cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id),
            intercept_in_guest: true,
        };
        match system_config::apply_change(system_config::ConfigChange::SetHotkey(binding)) {
            Ok(_) => {
                let mut s = self.shared.borrow_mut();
                s.hotkey_recording_id = Some(id);
                s.notify();
            }
            Err(err) => {
                let mut s = self.shared.borrow_mut();
                s.desktop.show_toast(err, cpu::now_nanos());
                s.notify();
            }
        }
    }

    pub(super) fn sleep(&mut self, pass: &mut PassState) {
        run_sleep_request(&self.shared, &mut self.idle, false);
        pass.input_triggered_render = true;
    }

    pub(super) fn ask_end(&mut self, goal: Goal) {
        let mut s = self.shared.borrow_mut();
        s.desktop.close_popovers();
        s.desktop.end_dialog = Some(goal);
        s.notify();
    }

    pub(super) fn end_session(&mut self, goal: Goal) {
        let mut s = self.shared.borrow_mut();
        s.desktop.close_popovers();
        if let Err(why) = session_end::request(goal, Origin::Person) {
            s.desktop.show_toast(why.into(), cpu::now_nanos());
        }
        s.notify();
    }

    pub(super) fn open_again(&mut self, panel: u64) {
        if ended_programs::shows_programs(panel) {
            ended_programs::close(panel);
            open_containers(&mut self.ui, &self.shared);
        } else if let Err(why) = ended_programs::open_again(panel) {
            zygote_bridge::set_notice(why);
        }
    }

    // Without a password the page says how to set one.
    pub(super) fn lock_screen(&mut self) {
        if !lock_screen::lock() {
            shell_ui::open_settings(&self.shared, system_ui::SystemTab::LockScreen)();
        }
    }
}
