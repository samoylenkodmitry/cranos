use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::{join2, join3};

use crate::desktop_loop::DesktopLoop;
use crate::{cpu, desktop, kprintln, net, wifi};

impl DesktopLoop {
    pub(in crate::desktop_loop::ui_actions) fn network_dhcp_refresh(&mut self) {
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

    pub(in crate::desktop_loop::ui_actions) fn wifi_scan(&mut self) {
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

    pub(in crate::desktop_loop::ui_actions) fn wifi_connect(&mut self) {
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

    pub(in crate::desktop_loop::ui_actions) fn wifi_connect_saved(&mut self, ssid: String) {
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

    pub(in crate::desktop_loop::ui_actions) fn wifi_disconnect(&mut self) {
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

    pub(in crate::desktop_loop::ui_actions) fn wifi_forget(&mut self, ssid: &str) {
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
}
