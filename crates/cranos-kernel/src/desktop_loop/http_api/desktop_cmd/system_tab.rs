use alloc::rc::Rc;

use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::desktop_loop::DesktopLoop;
use crate::desktop_nav::raise_builtin_window;
use crate::{desktop, gpu_bridge, system_ui, ui, vr_host};

fn parse_system_tab(tab_s: &str) -> system_ui::SystemTab {
    if tab_s.eq_ignore_ascii_case("general") {
        system_ui::SystemTab::General
    } else if tab_s.eq_ignore_ascii_case("appearance") {
        system_ui::SystemTab::Appearance
    } else if tab_s.eq_ignore_ascii_case("apps") {
        system_ui::SystemTab::Apps
    } else if tab_s.eq_ignore_ascii_case("keyboard") {
        system_ui::SystemTab::Keyboard
    } else if tab_s.eq_ignore_ascii_case("shortcuts") {
        system_ui::SystemTab::Shortcuts
    } else if tab_s.eq_ignore_ascii_case("installer") {
        system_ui::SystemTab::Installer
    } else if tab_s.eq_ignore_ascii_case("audio") || tab_s.eq_ignore_ascii_case("sound") {
        system_ui::SystemTab::Audio
    } else if tab_s.eq_ignore_ascii_case("network") || tab_s.eq_ignore_ascii_case("wifi") {
        system_ui::SystemTab::Network
    } else if tab_s.eq_ignore_ascii_case("vr")
        || tab_s.eq_ignore_ascii_case("display")
        || tab_s.eq_ignore_ascii_case("displays")
    {
        system_ui::SystemTab::Displays
    } else if tab_s.eq_ignore_ascii_case("triage") || tab_s.eq_ignore_ascii_case("hardware") {
        system_ui::SystemTab::Triage
    } else {
        system_ui::SystemTab::Storage
    }
}

impl DesktopLoop {
    pub(super) fn handle_system_tab(&mut self, payload: &str) {
        let tab_cow = extract_json_str_cow(payload, "tab");
        let tab = parse_system_tab(tab_cow.as_deref().unwrap_or(""));
        let input_opt = extract_json_str_cow(payload, "input");
        let disp_bundle = (tab == system_ui::SystemTab::Displays).then(|| {
            (
                gpu_bridge::display_outputs_snapshot().map(Rc::new),
                Rc::new(vr_host::virtual_displays_summary()),
            )
        });
        let mut s = self.shared.borrow_mut();
        s.desktop.open_or_focus(desktop::AppId::Triage);
        s.system_tab = tab;
        if tab == system_ui::SystemTab::Triage && s.triage_report.is_empty() {
            s.actions.push(ui::UiAction::RefreshTriage);
        }
        if let Some((disp_out, virt_disp)) = disp_bundle {
            s.display_outputs = disp_out;
            s.virtual_displays = virt_disp;
        }
        if tab == system_ui::SystemTab::Network {
            match input_opt.as_deref() {
                Some(v) if v.eq_ignore_ascii_case("wifi_ssid") => {
                    s.desktop.active_input = desktop::InputTarget::WifiSsid;
                }
                Some(v) if v.eq_ignore_ascii_case("wifi_passphrase") => {
                    s.desktop.active_input = desktop::InputTarget::WifiPassphrase;
                }
                _ => {}
            }
        } else if matches!(
            s.desktop.active_input,
            desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase
        ) {
            s.desktop.active_input = desktop::InputTarget::None;
        }
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Triage);
        s.notify();
    }
}
