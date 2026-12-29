use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    WifiCountersView, append_wifi_connected_detail_into, append_wifi_counters_line_into,
    append_wifi_scan_detail_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_bullets, format_paren_count, join2};
use cranos_shell::controls::{Badge, ButtonKind, Group, PushButton, SectionTitle, TextField};
use cranos_shell::theme::palette;
use cranpose::prelude::*;

use crate::desktop::InputTarget;
use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit, type_into};

use super::super::shell::{Rows, SystemViewProps, button};

pub(super) fn wifi_state(props: &Rc<SystemViewProps>, shared: &Shared) {
    let notice = props
        .wifi_ui
        .notice
        .display_text(props.wifi_info.as_live_status());
    let (p_st, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let info = &p_st.wifi_info;
        let rows = Rows::default();
        let (name, detail) = match info.ssid.as_deref() {
            Some(ssid) if info.data_port_open => {
                let sec = info.security.unwrap_or("unknown");
                let mut d = String::with_capacity(38 + sec.len());
                append_wifi_connected_detail_into(
                    &mut d,
                    info.channel,
                    info.freq_mhz,
                    info.rssi_dbm,
                    sec,
                );
                (String::from(ssid), d)
            }
            Some(ssid) => (join2("Joining ", ssid), join2("State: ", info.state)),
            None => ("Not connected".into(), join2("State: ", info.state)),
        };
        let (sh, online, busy) = (Rc::clone(&sh), info.data_port_open, info.state != "idle");
        rows.row(name, detail, move || {
            if online {
                Badge("Connected".into(), palette().green);
            }
            if busy {
                button(
                    &sh,
                    "wifi:disconnect",
                    "Disconnect",
                    ButtonKind::Normal,
                    UiAction::WifiDisconnect,
                );
            }
        });
        if let Some(error) = &info.last_error {
            rows.note(join2("Last message: ", error));
        }
        if let Some(notice) = notice.as_deref() {
            rows.note(notice);
        }
        let mut stats_line = String::with_capacity(108 + info.fw_version.len());
        append_wifi_counters_line_into(
            &mut stats_line,
            &WifiCountersView {
                mac: info.mac,
                fw_version: &info.fw_version,
                tx_packets: info.tx_packets,
                rx_packets: info.rx_packets,
                tx_errors: info.tx_errors,
                rx_ccmp_errors: info.rx_ccmp_errors,
                rx_replays: info.rx_replays,
            },
        );
        rows.note(stats_line);
    });
}

pub(super) fn wifi_join(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Join a Network".into());
    let (p_form, sh) = (Rc::clone(props), Rc::clone(shared));
    let [name, password] =
        [InputTarget::WifiSsid, InputTarget::WifiPassphrase].map(|field| props.cursor_in(field));
    Group(move || {
        let form = &p_form.wifi_ui;
        let rows = Rows::default();
        let (sh2, p_ssid) = (Rc::clone(&sh), Rc::clone(&p_form));
        rows.row("Network name", "", move || {
            let focus = type_into(&sh2, InputTarget::WifiSsid);
            TextField(
                "wifi:ssid".into(),
                None,
                p_ssid.wifi_ui.ssid_input.clone(),
                "Name".into(),
                name,
                Modifier::empty().width(260.0),
                focus,
            );
        });
        if !form.open_network {
            let (sh2, pass_len) = (Rc::clone(&sh), form.passphrase_len);
            rows.row("Password", "", move || {
                let focus = type_into(&sh2, InputTarget::WifiPassphrase);
                TextField(
                    "wifi:password".into(),
                    None,
                    format_bullets(pass_len),
                    "Password".into(),
                    password,
                    Modifier::empty().width(260.0),
                    focus,
                );
            });
        }
        rows.switch_static(
            "wifi:open",
            "Network without a password",
            "",
            form.open_network,
            edit(&sh, |s| {
                s.wifi.open_network = !s.wifi.open_network;
                s.wifi.clear_passphrase();
                if s.wifi.open_network && s.desktop.active_input == InputTarget::WifiPassphrase {
                    s.desktop.active_input = InputTarget::WifiSsid;
                }
            }),
        );
        rows.switch_static(
            "wifi:save",
            "Remember this network",
            "CranOS keeps the password in its private store.",
            form.save_profile,
            edit(&sh, |s| {
                s.wifi.save_profile = !s.wifi.save_profile;
                if !s.wifi.save_profile {
                    s.wifi.auto_connect = false;
                }
            }),
        );
        if form.save_profile {
            rows.switch_static(
                "wifi:auto",
                "Join this network automatically",
                "",
                form.auto_connect,
                edit(&sh, |s| {
                    s.wifi.auto_connect = !s.wifi.auto_connect;
                }),
            );
        }
        let sh2 = Rc::clone(&sh);
        rows.row("", "", move || {
            button(
                &sh2,
                "wifi:connect",
                "Join",
                ButtonKind::Primary,
                UiAction::WifiConnect,
            )
        });
    });
}

pub(super) fn wifi_networks(props: &Rc<SystemViewProps>, shared: &Shared) {
    if !props.wifi_saved.is_empty() {
        SectionTitle("Known Networks".into());
        let (p_saved, sh) = (Rc::clone(props), Rc::clone(shared));
        Group(move || {
            let rows = Rows::default();
            for (idx, profile) in p_saved.wifi_saved.iter().enumerate() {
                let detail = if profile.auto_connect {
                    join2(profile.security, ", joins automatically")
                } else {
                    String::from(profile.security)
                };
                let (sh, p_row) = (Rc::clone(&sh), Rc::clone(&p_saved));
                rows.row(profile.ssid.clone(), detail, move || {
                    let Some(profile) = p_row.wifi_saved.get(idx) else {
                        return;
                    };
                    let p_fg = Rc::clone(&p_row);
                    let forget = edit(&sh, move |s| {
                        if let Some(p) = p_fg.wifi_saved.get(idx) {
                            s.actions.push(UiAction::WifiForget(p.ssid.clone()));
                        }
                    });
                    let p_jn = Rc::clone(&p_row);
                    let join = edit(&sh, move |s| {
                        if let Some(p) = p_jn.wifi_saved.get(idx) {
                            s.actions.push(UiAction::WifiConnectSaved(p.ssid.clone()));
                        }
                    });
                    PushButton(
                        join2("wifi:forget:", &profile.ssid),
                        "Forget".into(),
                        ButtonKind::Destructive,
                        true,
                        forget,
                    );
                    PushButton(
                        join2("wifi:join:", &profile.ssid),
                        "Join".into(),
                        ButtonKind::Normal,
                        true,
                        join,
                    );
                });
            }
        });
    }
    SectionTitle(format_paren_count(
        "Other Networks",
        props.wifi_scans.len(),
        "",
    ));
    let (p_scans, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let sh2 = Rc::clone(&sh);
        rows.row("Search for networks", "", move || {
            button(
                &sh2,
                "wifi:scan",
                "Search",
                ButtonKind::Normal,
                UiAction::WifiScan,
            )
        });
        for (idx, entry) in p_scans.wifi_scans.iter().enumerate() {
            let name = if entry.ssid.is_empty() {
                "Hidden network".into()
            } else {
                entry.ssid.clone()
            };
            let mut detail = String::with_capacity(36 + entry.security.len());
            append_wifi_scan_detail_into(
                &mut detail,
                entry.channel,
                entry.freq_mhz,
                entry.rssi_dbm,
                entry.security,
            );
            let open = entry.security == "open";
            let joinable = entry.joinable && !entry.ssid.is_empty();
            let (sh, p_row) = (Rc::clone(&sh), Rc::clone(&p_scans));
            rows.row(name, detail, move || {
                let p_pick = Rc::clone(&p_row);
                let pick = edit(&sh, move |s| {
                    if let Some(e) = p_pick.wifi_scans.get(idx) {
                        s.wifi.ssid_input.clone_from(&e.ssid);
                        s.wifi.clear_passphrase();
                        s.wifi.open_network = open;
                        s.desktop.active_input = if open {
                            InputTarget::WifiSsid
                        } else {
                            InputTarget::WifiPassphrase
                        };
                    }
                });
                PushButton(
                    String::new(),
                    "Choose".into(),
                    ButtonKind::Normal,
                    joinable,
                    pick,
                );
            });
        }
    });
}
