use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::{
    format_apply_display_toast, format_audio_toast, format_clipboard_sent, join2, join3,
};

use crate::desktop_llm::set_str_in_place;
use crate::desktop_nav::raise_builtin_window;
use crate::llm_session::LlmSession;
use crate::{
    app_registry, audio, clipboard, cpu, desktop, disk_look, gpu_bridge, kprintln, net, power,
    ring0, system_config, system_ui, triage_look, vr_host, wifi,
};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn approve_clipboard(
        &mut self,
        binding: cranos_runtime::surface::Binding,
        shown: u64,
    ) {
        let now = cpu::now_nanos();
        let msg = match clipboard::approve_container(binding, Some(shown)) {
            Ok((g, label)) => format_clipboard_sent(g, &label),
            Err(e) => join2("Clipboard: ", e),
        };
        let mut sh = self.shared.borrow_mut();
        sh.desktop.show_toast(msg, now);
        sh.notify();
    }

    pub(super) fn toggle_container_clipboard_policy(
        &mut self,
        binding: cranos_runtime::surface::Binding,
    ) {
        let now = cpu::now_nanos();
        if let Some((pol, label)) = clipboard::toggle_container_policy(binding) {
            let mut sh = self.shared.borrow_mut();
            sh.desktop.show_toast(
                match pol {
                    cranos_runtime::clipboard::ClipboardPolicy::Auto => {
                        join2(&label, " reads the clipboard without a question")
                    }
                    cranos_runtime::clipboard::ClipboardPolicy::Manual => {
                        join2(&label, " gets the clipboard only from you")
                    }
                },
                now,
            );
            sh.notify();
        }
    }

    pub(super) fn select_clipboard_entry(&mut self, generation: u64) {
        let now = cpu::now_nanos();
        if clipboard::select_history(generation).is_some() {
            let mut sh = self.shared.borrow_mut();
            sh.desktop
                .show_toast(String::from("The clipboard holds this text again"), now);
            sh.notify();
        }
    }

    pub(super) fn delete_clipboard_entry(&mut self, generation: u64) {
        if clipboard::remove_history(generation) {
            self.shared.borrow_mut().notify();
        }
    }

    pub(super) fn clear_clipboard(&mut self) {
        let now = cpu::now_nanos();
        clipboard::clear_history();
        let mut sh = self.shared.borrow_mut();
        sh.desktop
            .show_toast(String::from("Clipboard cleared"), now);
        sh.notify();
    }

    pub(super) fn set_audio_config(&mut self, audio_cfg: cranos_runtime::audio::AudioConfig) {
        let now = cpu::now_nanos();
        match audio::apply_config(audio_cfg) {
            Ok(applied) => {
                let label = if applied.muted {
                    String::from("Audio muted")
                } else {
                    format_audio_toast(applied.volume_pct, applied.output_sink.label())
                };
                let mut sh = self.shared.borrow_mut();
                sh.desktop.show_toast(label, now);
                sh.notify();
            }
            Err(err) => {
                let mut sh = self.shared.borrow_mut();
                sh.desktop
                    .show_toast(join2("The sound setting did not change: ", &err), now);
                sh.notify();
            }
        }
    }

    pub(super) fn play_audio_test_chime(&mut self) {
        let now = cpu::now_nanos();
        let ok = audio::play_test_chime();
        let mut sh = self.shared.borrow_mut();
        sh.desktop.show_toast(
            String::from(if ok {
                "Played the test sound"
            } else {
                "The sound is off or has no output"
            }),
            now,
        );
        sh.notify();
    }

    pub(super) fn set_power_profile(&mut self, name: &'static str) {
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

    pub(super) fn cycle_power_profile(&mut self) {
        let prof = power::cycle_profile();
        power::tick(self.session.as_ref().is_some_and(LlmSession::is_busy));
        kprintln!("[power] Profile -> {}", prof.label());
        let mut s = self.shared.borrow_mut();
        set_str_in_place(&mut s.power_label, prof.label());
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }

    pub(super) fn toggle_ring0(&mut self) {
        let unlocked = ring0::toggle_write_unlock();
        let mut s = self.shared.borrow_mut();
        s.ring0_unlocked = unlocked;
        s.notify();
    }

    pub(super) fn toggle_triage(&mut self) {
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

    pub(super) fn refresh_displays(&mut self) {
        let _ = gpu_bridge::request_display_refresh();
        let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
        let vdisps = Rc::new(vr_host::virtual_displays_summary());
        let mut s = self.shared.borrow_mut();
        s.display_outputs = outputs;
        s.virtual_displays = vdisps;
        s.notify();
    }

    pub(super) fn apply_display_mode(
        &mut self,
        pref: cranos_runtime::system_config::DisplayOutputPref,
    ) {
        let name = pref.name.clone();
        let enabled = pref.enabled;
        let width = pref.width;
        let height = pref.height;
        let millihz = pref.millihz;
        let layout = pref.layout;
        let save_err =
            system_config::apply_change(system_config::ConfigChange::SetDisplayMode(pref)).err();
        let msg = match gpu_bridge::request_display_mode(
            &name, enabled, width, height, millihz, layout,
        ) {
            Ok(()) => format_apply_display_toast(
                &name,
                enabled,
                width,
                height,
                millihz,
                layout.label(),
                save_err.as_deref(),
            ),
            Err(e) => e,
        };
        let mut s = self.shared.borrow_mut();
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn refresh_vr_menu(&mut self) {
        let menu = Rc::new(vr_host::local_menu_snapshot());
        let mut s = self.shared.borrow_mut();
        s.vr_menu = menu;
        s.notify();
    }

    pub(super) fn vr_menu_request(&mut self, req: cranvr_common::menu::Request) {
        let note = vr_host::apply_local_menu_request(req);
        let menu = Rc::new(vr_host::local_menu_snapshot());
        let vdisps = Rc::new(vr_host::virtual_displays_summary());
        let mut s = self.shared.borrow_mut();
        s.vr_menu = menu;
        s.virtual_displays = vdisps;
        if let Some(msg) = note {
            s.desktop.show_toast(msg, cpu::now_nanos());
        }
        s.notify();
    }

    pub(super) fn network_dhcp_refresh(&mut self) {
        let msg = match net::run_dhcp_refresh() {
            Ok(ok) => ok,
            Err(err) => {
                kprintln!("[net] DHCP refresh failed: {err}");
                cranos_runtime::user_message::network_refresh_failure(err)
            }
        };
        let mut s = self.shared.borrow_mut();
        s.wifi.notice = cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn wifi_scan(&mut self) {
        let notice = match wifi::request_scan() {
            Ok(()) => cranos_runtime::wifi::notice::WifiUiNotice::Scanning,
            Err(err) => cranos_runtime::wifi::notice::WifiUiNotice::Message(join2(
                "Wi-Fi scan failed: ",
                &err,
            )),
        };
        let mut s = self.shared.borrow_mut();
        s.wifi.notice = notice;
        s.notify();
    }

    pub(super) fn wifi_connect(&mut self) {
        let (ssid, mut pass, open, save, auto_connect) = {
            let mut s = self.shared.borrow_mut();
            let pass = s.wifi.take_passphrase();
            if matches!(
                s.desktop.active_input,
                desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase
            ) {
                s.desktop.active_input = desktop::InputTarget::None;
            }
            (
                // Preserve exact IEEE 802.11 SSID (spaces may be significant).
                s.wifi.ssid_input.clone(),
                pass,
                s.wifi.open_network,
                s.wifi.save_profile,
                s.wifi.auto_connect,
            )
        };
        let res = if open {
            wifi::connect_open(&ssid, save, auto_connect)
        } else {
            wifi::connect_wpa2(&ssid, &pass, save, auto_connect)
        };
        unsafe {
            for b in pass.as_bytes_mut() {
                core::ptr::write_volatile(b, 0);
            }
        }
        drop(pass);
        let (notice, toast) = match res {
            Ok(()) => {
                let toast = join3("Connecting to '", &ssid, "'...");
                (
                    cranos_runtime::wifi::notice::WifiUiNotice::Connecting { target_ssid: ssid },
                    toast,
                )
            }
            Err(err) => {
                let msg = join2("Wi-Fi connect failed: ", &err);
                (
                    cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone()),
                    msg,
                )
            }
        };
        let mut s = self.shared.borrow_mut();
        s.wifi.notice = notice;
        let live = wifi::status_info();
        let _ = s.wifi.notice.reconcile(live.as_live_status());
        s.desktop.show_toast(toast, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn wifi_connect_saved(&mut self, ssid: String) {
        let (notice, toast) = match wifi::connect_saved(&ssid) {
            Ok(()) => {
                let toast = join3("Connecting to saved profile '", &ssid, "'...");
                (
                    cranos_runtime::wifi::notice::WifiUiNotice::Connecting { target_ssid: ssid },
                    toast,
                )
            }
            Err(err) => {
                let msg = join2("Wi-Fi connect failed: ", &err);
                (
                    cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone()),
                    msg,
                )
            }
        };
        let mut s = self.shared.borrow_mut();
        s.wifi.clear_passphrase();
        s.wifi.notice = notice;
        let live = wifi::status_info();
        let _ = s.wifi.notice.reconcile(live.as_live_status());
        s.desktop.show_toast(toast, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn wifi_disconnect(&mut self) {
        let msg = match wifi::disconnect() {
            Ok(()) => String::from("Wi-Fi disconnected"),
            Err(err) => join2("Wi-Fi disconnect failed: ", &err),
        };
        let mut s = self.shared.borrow_mut();
        s.wifi.clear_passphrase();
        s.wifi.notice = cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn wifi_forget(&mut self, ssid: &str) {
        let msg = match wifi::forget_profile(ssid) {
            Ok(true) => join3("Removed saved Wi-Fi profile '", ssid, "'"),
            Ok(false) => join3("Saved profile '", ssid, "' not found"),
            Err(err) => join2("Forget failed: ", &err),
        };
        let mut s = self.shared.borrow_mut();
        s.wifi.notice = cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
        s.desktop.show_toast(msg, cpu::now_nanos());
        s.notify();
    }

    pub(super) fn update_config(&mut self, change: system_config::ConfigChange) {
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
