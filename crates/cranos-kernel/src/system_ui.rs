//! Structured System Configuration, Storage/Container Persistence, VR & Hardware Triage view.
//!
//! Keeps all system-wide hardware storage visibility, per-container persistence defaults,
//! CranVR runtime/stream/floor settings, and bare-metal hardware triage in one clean surface.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::prelude::*;
use cranos_runtime::system_config::{
    LaunchPersistence, MAX_FLOOR_OFFSET_MM, MIN_FLOOR_OFFSET_MM, STORE_PATH, SystemConfig,
    VrRuntimePref, container_key,
};
use cranos_runtime::vr_bus::Codec;
use cranos_runtime::vr_presentation::{BITRATE_PRESETS_MBPS, REFRESH_PRESETS, SCALE_PRESETS};

use crate::desktop::InputTarget;
use crate::desktop_apps::{DeBtn, DeChip, de_txt};
use crate::net::InterfaceUiSummary;
use crate::system_config::{ConfigChange, StorageSnapshot};
use crate::ui::{UiAction, UiShared, WifiUiSnapshot};
use crate::wifi::{WifiInterfaceInfo, WifiSavedProfileSummary, WifiScanEntry};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SystemTab {
    #[default]
    Storage,
    Network,
    Vr,
    Triage,
}

#[derive(Clone)]
pub struct SystemViewProps {
    pub tab: SystemTab,
    pub cfg: SystemConfig,
    pub storage: StorageSnapshot,
    pub report: String,
    pub has_model: bool,
    pub power_label: String,
    pub ring0_unlocked: bool,
    pub vr_connected: bool,
    pub interfaces: Vec<InterfaceUiSummary>,
    pub wifi_info: WifiInterfaceInfo,
    pub wifi_scans: Vec<WifiScanEntry>,
    pub wifi_saved: Vec<WifiSavedProfileSummary>,
    pub wifi_ui: WifiUiSnapshot,
    pub active_input: InputTarget,
}

#[composable(no_skip)]
pub fn SystemWindowView(
    props: SystemViewProps,
    scroll: ScrollState,
    shared: Rc<RefCell<UiShared>>,
) {
    let SystemViewProps {
        tab,
        cfg,
        storage,
        report,
        has_model,
        power_label,
        ring0_unlocked,
        vr_connected,
        interfaces,
        wifi_info,
        wifi_scans,
        wifi_saved,
        wifi_ui,
        active_input,
    } = props;
    let accent_cyan = Color::from_rgb_u8(56, 189, 248);
    let accent_green = Color::from_rgb_u8(74, 222, 128);
    let accent_amber = Color::from_rgb_u8(251, 191, 36);
    let accent_rose = Color::from_rgb_u8(251, 113, 133);
    let text_primary = Color::from_rgb_u8(238, 244, 252);
    let text_muted = Color::from_rgb_u8(142, 158, 184);

    Column(
        Modifier::empty().fill_max_size().padding(12.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
        move || {
            let s_bar = Rc::clone(&shared);
            let pl = power_label.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let s_tabs = Rc::clone(&s_bar);
                    Row(
                        Modifier::empty(),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            for (t, label) in [
                                (SystemTab::Storage, "Storage & Containers"),
                                (SystemTab::Network, "Network & Wi-Fi"),
                                (SystemTab::Vr, "VR & Display"),
                                (SystemTab::Triage, "Hardware Triage"),
                            ] {
                                let st = Rc::clone(&s_tabs);
                                DeChip(String::from(label), tab == t, accent_cyan, move || {
                                    let mut sh = st.borrow_mut();
                                    sh.system_tab = t;
                                    if t != SystemTab::Network
                                        && matches!(
                                            sh.desktop.active_input,
                                            InputTarget::WifiSsid | InputTarget::WifiPassphrase
                                        )
                                    {
                                        sh.desktop.active_input = InputTarget::None;
                                    }
                                    if t == SystemTab::Storage {
                                        sh.actions.push(UiAction::RefreshStorage);
                                    } else if t == SystemTab::Triage && sh.triage_report.is_empty()
                                    {
                                        sh.actions.push(UiAction::RefreshTriage);
                                    }
                                    sh.notify();
                                });
                            }
                        },
                    );
                    let s_sys = Rc::clone(&s_bar);
                    let plc = pl.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            let sp = Rc::clone(&s_sys);
                            DeChip(format!("Power: {}", plc), false, accent_amber, move || {
                                sp.borrow_mut().actions.push(UiAction::CyclePowerProfile);
                            });
                            let s0 = Rc::clone(&s_sys);
                            DeChip(
                                if ring0_unlocked {
                                    String::from("Ring-0: ON")
                                } else {
                                    String::from("Ring-0: Locked")
                                },
                                ring0_unlocked,
                                accent_rose,
                                move || {
                                    s0.borrow_mut().actions.push(UiAction::ToggleRing0);
                                },
                            );
                        },
                    );
                },
            );

            let body_card = Modifier::empty()
                .fill_max_width()
                .weight(1.0)
                .background(Color::from_rgb_u8(13, 20, 33))
                .rounded_corners(8.0)
                .border(
                    1.0,
                    Color::from_rgb_u8(30, 42, 64),
                    RoundedCornerShape::uniform(8.0),
                )
                .vertical_scroll(scroll, false)
                .padding(12.0);

            match tab {
                SystemTab::Storage => {
                    let cfg_s = cfg.clone();
                    let stor_s = storage.clone();
                    let sh_s = Rc::clone(&shared);
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            let sr = Rc::clone(&sh_s);
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        format!("Persisted config: {} (atomic CoW + CRC32)", STORE_PATH),
                                        Modifier::empty(),
                                        de_txt(text_muted, 11.5),
                                    );
                                    let sref = Rc::clone(&sr);
                                    DeBtn(
                                        String::from("Rescan Volumes"),
                                        Color::from_rgb_u8(24, 34, 52),
                                        accent_cyan,
                                        move || {
                                            sref.borrow_mut().actions.push(UiAction::RefreshStorage);
                                        },
                                    );
                                },
                            );

                            Text(
                                String::from("CranOS Storage & Captures"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            if let Some(ref root) = stor_s.captures_root {
                                Text(
                                    format!(
                                        "Active root: {root}  |  Screenshots: {root}/Pictures/Screenshots  |  Recordings: {root}/Videos/Recordings"
                                    ),
                                    Modifier::empty(),
                                    de_txt(accent_green, 11.5),
                                );
                            } else {
                                Text(
                                    String::from(
                                        "Active root: RAM-only (attach a writable FAT32 CRANOS_DATA volume or leave >= 128 MiB free on ESP)",
                                    ),
                                    Modifier::empty(),
                                    de_txt(accent_amber, 11.5),
                                );
                            }
                            if let (Some(free), Some(tot)) = (stor_s.esp_free_mib, stor_s.esp_total_mib) {
                                Text(
                                    format!(
                                        "Boot ESP (/esp0): {free} MiB free / {tot} MiB total (128 MiB strictly reserved for boot slots & configs)"
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            }
                            for w in &stor_s.writable_volumes {
                                Text(
                                    format!(
                                        "{} (nvme{}p{}, label='{}')  |  {} MiB free / {} MiB total  |  FAT32 writable",
                                        w.mount,
                                        w.disk_idx,
                                        w.part_num,
                                        if w.label.is_empty() { "unnamed" } else { &w.label },
                                        w.free_bytes >> 20,
                                        w.total_bytes >> 20,
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_primary, 11.5),
                                );
                            }

                            Text(
                                format!("NVMe Storage ({} namespace(s))", stor_s.disks.len()),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            if stor_s.disks.is_empty() {
                                Text(
                                    String::from("No NVMe namespaces detected."),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for d in &stor_s.disks {
                                    Text(
                                        format!(
                                            "nvme{} nsid={}  {}  |  {} MiB  |  {} B/sector  |  PCI {:02x}:{:02x}.{}",
                                            d.disk_idx,
                                            d.nsid,
                                            d.model,
                                            d.size_mib,
                                            d.sector_size,
                                            d.pci_loc.0,
                                            d.pci_loc.1,
                                            d.pci_loc.2
                                        ),
                                        Modifier::empty(),
                                        de_txt(text_primary, 11.5),
                                    );
                                }
                            }

                            Text(
                                format!(
                                    "Verified CRANVOL1 Home Volumes ({})",
                                    stor_s.volumes.len()
                                ),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            if stor_s.volumes.is_empty() {
                                Text(
                                    String::from(
                                        "No verified GPT or raw CRANVOL1 home partitions detected.",
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for v in &stor_s.volumes {
                                    let loc = match v.gpt_part {
                                        Some(p) => format!("nvme{}p{} (GPT)", v.disk_idx, p),
                                        None => format!("nvme{} (raw)", v.disk_idx),
                                    };
                                    let bound = if v.bound_apps.is_empty() {
                                        String::from("unbound")
                                    } else {
                                        v.bound_apps.join(", ")
                                    };
                                    let warn = if v.duplicate { " [DUPLICATE UUID]" } else { "" };
                                    Text(
                                        format!(
                                            "{}  |  {} MiB  |  uuid={}  |  bound: {}{}",
                                            loc, v.size_mib, v.id_hex, bound, warn
                                        ),
                                        Modifier::empty(),
                                        de_txt(
                                            if v.duplicate { accent_rose } else { accent_green },
                                            11.5,
                                        ),
                                    );
                                }
                            }

                            let catalog = crate::live_window::catalog();
                            Text(
                                format!("Container Launch Persistence ({} app(s))", catalog.len()),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            if catalog.is_empty() {
                                Text(
                                    String::from("No Linux containers listed in LINUX.CFG."),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for entry in catalog {
                                    let key = container_key(entry);
                                    let label = entry.label.clone();
                                    let has_home = entry.home.is_some();
                                    let def_temp = cfg_s.default_temporary(entry);
                                    let has_override = cfg_s.container_persistence(&key).is_some();
                                    let sh_row = Rc::clone(&sh_s);
                                    let mem = entry.memory_mib;
                                    let vcpus = entry.vcpus;
                                    Row(
                                        Modifier::empty().fill_max_width(),
                                        RowSpec::default()
                                            .horizontal_arrangement(
                                                LinearArrangement::SpaceBetween,
                                            )
                                            .vertical_alignment(VerticalAlignment::CenterVertically),
                                        move || {
                                            Text(
                                                format!(
                                                    "{}  ({} MiB, {} vCPU{})",
                                                    label,
                                                    mem,
                                                    vcpus,
                                                    if has_home { ", CRANVOL1" } else { ", no volume" }
                                                ),
                                                Modifier::empty(),
                                                de_txt(text_primary, 11.5),
                                            );
                                            if has_home {
                                                let k_saved = key.clone();
                                                let k_temp = key.clone();
                                                let k_clear = key.clone();
                                                let s1 = Rc::clone(&sh_row);
                                                let s2 = Rc::clone(&sh_row);
                                                let s3 = Rc::clone(&sh_row);
                                                Row(
                                                    Modifier::empty(),
                                                    RowSpec::default().horizontal_arrangement(
                                                        LinearArrangement::spaced_by(6.0),
                                                    ),
                                                    move || {
                                                        let ks = k_saved.clone();
                                                        let s_a = Rc::clone(&s1);
                                                        DeChip(
                                                            String::from("Default: Saved"),
                                                            !def_temp,
                                                            accent_green,
                                                            move || {
                                                                s_a.borrow_mut().actions.push(
                                                                    UiAction::UpdateConfig(
                                                                        ConfigChange::ContainerPersistence {
                                                                            key: ks.clone(),
                                                                            persistence: LaunchPersistence::Saved,
                                                                        },
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                        let kt = k_temp.clone();
                                                        let s_b = Rc::clone(&s2);
                                                        DeChip(
                                                            String::from("Default: Temporary"),
                                                            def_temp,
                                                            accent_amber,
                                                            move || {
                                                                s_b.borrow_mut().actions.push(
                                                                    UiAction::UpdateConfig(
                                                                        ConfigChange::ContainerPersistence {
                                                                            key: kt.clone(),
                                                                            persistence: LaunchPersistence::Temporary,
                                                                        },
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                        if has_override {
                                                            let kc = k_clear.clone();
                                                            let s_c = Rc::clone(&s3);
                                                            DeBtn(
                                                                String::from("Reset"),
                                                                Color::from_rgb_u8(36, 46, 66),
                                                                text_muted,
                                                                move || {
                                                                    s_c.borrow_mut().actions.push(
                                                                        UiAction::UpdateConfig(
                                                                            ConfigChange::ClearContainerPersistence {
                                                                                key: kc.clone(),
                                                                            },
                                                                        ),
                                                                    );
                                                                },
                                                            );
                                                        }
                                                    },
                                                );
                                            } else {
                                                Text(
                                                    String::from("Temporary only"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.0),
                                                );
                                            }
                                        },
                                    );
                                }
                            }

                            let stale_prefs: alloc::vec::Vec<_> = cfg_s
                                .containers
                                .iter()
                                .filter(|p| !catalog.iter().any(|e| container_key(e) == p.key))
                                .cloned()
                                .collect();
                            if !stale_prefs.is_empty() {
                                Text(
                                    format!(
                                        "Saved Overrides for Unloaded Containers ({})",
                                        stale_prefs.len()
                                    ),
                                    Modifier::empty(),
                                    de_txt(accent_amber, 12.5),
                                );
                                for pref in stale_prefs {
                                    let pkey = pref.key.clone();
                                    let pmode = pref.persistence.as_str();
                                    let s_clr = Rc::clone(&sh_s);
                                    Row(
                                        Modifier::empty().fill_max_width(),
                                        RowSpec::default()
                                            .horizontal_arrangement(
                                                LinearArrangement::SpaceBetween,
                                            )
                                            .vertical_alignment(VerticalAlignment::CenterVertically),
                                        move || {
                                            Text(
                                                format!("{}  (override: {})", pkey, pmode),
                                                Modifier::empty(),
                                                de_txt(text_muted, 11.5),
                                            );
                                            let kc = pkey.clone();
                                            let sc = Rc::clone(&s_clr);
                                            DeBtn(
                                                String::from("Clear"),
                                                Color::from_rgb_u8(54, 28, 38),
                                                accent_rose,
                                                move || {
                                                    sc.borrow_mut().actions.push(
                                                        UiAction::UpdateConfig(
                                                            ConfigChange::ClearContainerPersistence {
                                                                key: kc.clone(),
                                                            },
                                                        ),
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                            }
                        },
                    );
                }
                SystemTab::Network => {
                    let ifaces_n = interfaces.clone();
                    let winfo = wifi_info.clone();
                    let wscans = wifi_scans.clone();
                    let wsaved = wifi_saved.clone();
                    let wui = wifi_ui.clone();
                    let sh_n = Rc::clone(&shared);
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                        move || {
                            let s_dhcp = Rc::clone(&sh_n);
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        "Network Interfaces",
                                        Modifier::empty(),
                                        de_txt(text_primary, 15.0),
                                    );
                                    let sd = Rc::clone(&s_dhcp);
                                    DeBtn(
                                        String::from("Refresh DHCP"),
                                        Color::from_rgb_u8(24, 34, 52),
                                        accent_cyan,
                                        move || {
                                            sd.borrow_mut()
                                                .actions
                                                .push(UiAction::NetworkDhcpRefresh);
                                        },
                                    );
                                },
                            );
                            if ifaces_n.is_empty() {
                                Text(
                                    "No active network interfaces registered.",
                                    Modifier::empty(),
                                    de_txt(text_muted, 12.0),
                                );
                            } else {
                                for iface in &ifaces_n {
                                    let line = format!(
                                        "{} [{}] {} | {} ({} Mbps) | IPv4 {} gw {} | MAC {}",
                                        iface.name,
                                        iface.kind,
                                        iface.driver,
                                        if iface.link_up { "UP" } else { "DOWN" },
                                        iface.speed_mbps,
                                        iface.ip,
                                        iface.gw,
                                        iface.mac
                                    );
                                    let col = if iface.link_up {
                                        accent_green
                                    } else {
                                        text_muted
                                    };
                                    Text(line, Modifier::empty(), de_txt(col, 12.0));
                                }
                            }

                            Text(
                                "Wi-Fi (Bare-Metal 802.11)",
                                Modifier::empty(),
                                de_txt(text_primary, 15.0),
                            );
                            if winfo.airgap_blocked {
                                Text(
                                    "Air-gap mode active: wireless hardware probe is disabled.",
                                    Modifier::empty(),
                                    de_txt(accent_amber, 12.5),
                                );
                            } else if !winfo.available {
                                let msg = winfo.last_error.as_deref().unwrap_or(
                                    "No supported Intel AX200 wireless adapter detected.",
                                );
                                Text(
                                    format!("Unavailable: {msg}"),
                                    Modifier::empty(),
                                    de_txt(text_muted, 12.0),
                                );
                            } else {
                                let mac_s = format!(
                                    "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
                                    winfo.mac[0],
                                    winfo.mac[1],
                                    winfo.mac[2],
                                    winfo.mac[3],
                                    winfo.mac[4],
                                    winfo.mac[5]
                                );
                                let link_desc = match winfo.ssid.as_deref() {
                                    Some(ssid) if winfo.data_port_open => format!(
                                        "Connected to '{}' | ch {} ({} MHz) | {} dBm | {}",
                                        ssid,
                                        winfo.channel,
                                        winfo.freq_mhz,
                                        winfo.rssi_dbm,
                                        winfo.security.unwrap_or("unknown")
                                    ),
                                    Some(ssid) => format!("State: {} (target '{}')", winfo.state, ssid),
                                    None => format!("State: {}", winfo.state),
                                };
                                Text(
                                    link_desc,
                                    Modifier::empty(),
                                    de_txt(
                                        if winfo.data_port_open {
                                            accent_green
                                        } else {
                                            accent_cyan
                                        },
                                        12.5,
                                    ),
                                );
                                Text(
                                    format!(
                                        "MAC {} | FW {} | TX {} RX {} (err {} ccmp {} replay {})",
                                        mac_s,
                                        winfo.fw_version,
                                        winfo.tx_packets,
                                        winfo.rx_packets,
                                        winfo.tx_errors,
                                        winfo.rx_ccmp_errors,
                                        winfo.rx_replays
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                                if let Some(err) = winfo.last_error.as_deref() {
                                    Text(
                                        format!("Last status: {err}"),
                                        Modifier::empty(),
                                        de_txt(accent_amber, 11.5),
                                    );
                                }
                                if !wui.status_msg.is_empty() {
                                    Text(
                                        wui.status_msg.clone(),
                                        Modifier::empty(),
                                        de_txt(accent_cyan, 11.5),
                                    );
                                }

                                let s_btn = Rc::clone(&sh_n);
                                let can_disc = winfo.state != "idle";
                                Row(
                                    Modifier::empty(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                                    move || {
                                        let sc = Rc::clone(&s_btn);
                                        DeBtn(
                                            String::from("Scan Networks"),
                                            Color::from_rgb_u8(20, 56, 82),
                                            accent_cyan,
                                            move || {
                                                sc.borrow_mut().actions.push(UiAction::WifiScan);
                                            },
                                        );
                                        if can_disc {
                                            let sd = Rc::clone(&s_btn);
                                            DeBtn(
                                                String::from("Disconnect"),
                                                Color::from_rgb_u8(74, 26, 36),
                                                accent_rose,
                                                move || {
                                                    sd.borrow_mut()
                                                        .actions
                                                        .push(UiAction::WifiDisconnect);
                                                },
                                            );
                                        }
                                    },
                                );

                                // Connect form (snapshot carries only passphrase_len, never plaintext)
                                let s_form = Rc::clone(&sh_n);
                                let ssid_val = wui.ssid_input.clone();
                                let pass_masked: String = "*".repeat(wui.passphrase_len);
                                let ssid_foc = active_input == InputTarget::WifiSsid;
                                let pass_foc = active_input == InputTarget::WifiPassphrase;
                                let is_open = wui.open_network;
                                let save_on = wui.save_profile;
                                let auto_on = wui.auto_connect;

                                Row(
                                    Modifier::empty().fill_max_width(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let s1 = Rc::clone(&s_form);
                                        let ssid_label = if ssid_val.is_empty() {
                                            if ssid_foc {
                                                String::from("SSID: _")
                                            } else {
                                                String::from("SSID: <click or pick below>")
                                            }
                                        } else if ssid_foc {
                                            format!("SSID: {ssid_val}_")
                                        } else {
                                            format!("SSID: {ssid_val}")
                                        };
                                        DeChip(ssid_label, ssid_foc, accent_cyan, move || {
                                            let mut sh = s1.borrow_mut();
                                            sh.desktop.active_input = InputTarget::WifiSsid;
                                            sh.notify();
                                        });
                                        if !is_open {
                                            let s2 = Rc::clone(&s_form);
                                            let pass_label = if pass_masked.is_empty() {
                                                if pass_foc {
                                                    String::from("Passphrase: _")
                                                } else {
                                                    String::from("Passphrase: <click to type>")
                                                }
                                            } else if pass_foc {
                                                format!("Passphrase: {pass_masked}_")
                                            } else {
                                                format!("Passphrase: {pass_masked}")
                                            };
                                            DeChip(pass_label, pass_foc, accent_amber, move || {
                                                let mut sh = s2.borrow_mut();
                                                sh.desktop.active_input =
                                                    InputTarget::WifiPassphrase;
                                                sh.notify();
                                            });
                                        }
                                    },
                                );

                                let s_opt = Rc::clone(&sh_n);
                                Row(
                                    Modifier::empty(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let so = Rc::clone(&s_opt);
                                        DeChip(
                                            if is_open {
                                                String::from("Security: Open")
                                            } else {
                                                String::from("Security: WPA2-PSK")
                                            },
                                            is_open,
                                            accent_cyan,
                                            move || {
                                                let mut sh = so.borrow_mut();
                                                sh.wifi.open_network = !sh.wifi.open_network;
                                                sh.wifi.clear_passphrase();
                                                if sh.wifi.open_network
                                                    && sh.desktop.active_input
                                                        == InputTarget::WifiPassphrase
                                                {
                                                    sh.desktop.active_input = InputTarget::WifiSsid;
                                                }
                                                sh.notify();
                                            },
                                        );
                                        let ss = Rc::clone(&s_opt);
                                        DeChip(
                                            if save_on {
                                                String::from("Save: Private Store")
                                            } else {
                                                String::from("Save: RAM Only")
                                            },
                                            save_on,
                                            accent_green,
                                            move || {
                                                let mut sh = ss.borrow_mut();
                                                sh.wifi.save_profile = !sh.wifi.save_profile;
                                                if !sh.wifi.save_profile {
                                                    sh.wifi.auto_connect = false;
                                                }
                                                sh.notify();
                                            },
                                        );
                                        if save_on {
                                            let sa = Rc::clone(&s_opt);
                                            DeChip(
                                                String::from("Auto-connect"),
                                                auto_on,
                                                accent_green,
                                                move || {
                                                    let mut sh = sa.borrow_mut();
                                                    sh.wifi.auto_connect = !sh.wifi.auto_connect;
                                                    sh.notify();
                                                },
                                            );
                                        }
                                        let sc = Rc::clone(&s_opt);
                                        DeBtn(
                                            String::from("Connect"),
                                            Color::from_rgb_u8(16, 78, 52),
                                            accent_green,
                                            move || {
                                                sc.borrow_mut().actions.push(UiAction::WifiConnect);
                                            },
                                        );
                                    },
                                );

                                Text(
                                    format!("Scanned Networks ({})", wscans.len()),
                                    Modifier::empty(),
                                    de_txt(accent_cyan, 12.5),
                                );
                                for entry in &wscans {
                                    let band = if entry.freq_mhz >= 5000 { "5 GHz" } else { "2.4 GHz" };
                                    let name = if entry.ssid.is_empty() {
                                        String::from("<hidden>")
                                    } else {
                                        entry.ssid.clone()
                                    };
                                    let row_txt = format!(
                                        "{} | ch {} ({}) | {} dBm | {}",
                                        name, entry.channel, band, entry.rssi_dbm, entry.security
                                    );
                                    let sel_ssid = entry.ssid.clone();
                                    let sel_open = entry.security == "open";
                                    let joinable = entry.joinable && !entry.ssid.is_empty();
                                    let s_pick = Rc::clone(&sh_n);
                                    Row(
                                        Modifier::empty().fill_max_width(),
                                        RowSpec::default()
                                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                            .vertical_alignment(VerticalAlignment::CenterVertically),
                                        move || {
                                            Text(
                                                row_txt.clone(),
                                                Modifier::empty(),
                                                de_txt(
                                                    if joinable { text_primary } else { text_muted },
                                                    12.0,
                                                ),
                                            );
                                            if joinable {
                                                let sp = Rc::clone(&s_pick);
                                                let ss = sel_ssid.clone();
                                                DeBtn(
                                                    String::from("Select"),
                                                    Color::from_rgb_u8(24, 34, 52),
                                                    accent_cyan,
                                                    move || {
                                                        let mut sh = sp.borrow_mut();
                                                        sh.wifi.ssid_input = ss.clone();
                                                        sh.wifi.clear_passphrase();
                                                        sh.wifi.open_network = sel_open;
                                                        sh.desktop.active_input = if sel_open {
                                                            InputTarget::WifiSsid
                                                        } else {
                                                            InputTarget::WifiPassphrase
                                                        };
                                                        sh.notify();
                                                    },
                                                );
                                            }
                                        },
                                    );
                                }

                                if !wsaved.is_empty() {
                                    Text(
                                        format!("Saved Profiles ({})", wsaved.len()),
                                        Modifier::empty(),
                                        de_txt(accent_green, 12.5),
                                    );
                                    for prof in &wsaved {
                                        let label = format!(
                                            "{} ({}{})",
                                            prof.ssid,
                                            prof.security,
                                            if prof.auto_connect { ", auto" } else { "" }
                                        );
                                        let p_ssid = prof.ssid.clone();
                                        let s_prof = Rc::clone(&sh_n);
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(
                                                    LinearArrangement::SpaceBetween,
                                                )
                                                .vertical_alignment(
                                                    VerticalAlignment::CenterVertically,
                                                ),
                                            move || {
                                                Text(
                                                    label.clone(),
                                                    Modifier::empty(),
                                                    de_txt(text_primary, 12.0),
                                                );
                                                let sp2 = Rc::clone(&s_prof);
                                                let ps2 = p_ssid.clone();
                                                Row(
                                                    Modifier::empty(),
                                                    RowSpec::default().horizontal_arrangement(
                                                        LinearArrangement::spaced_by(6.0),
                                                    ),
                                                    move || {
                                                        let sc = Rc::clone(&sp2);
                                                        let ss1 = ps2.clone();
                                                        DeBtn(
                                                            String::from("Connect"),
                                                            Color::from_rgb_u8(16, 78, 52),
                                                            accent_green,
                                                            move || {
                                                                sc.borrow_mut().actions.push(
                                                                    UiAction::WifiConnectSaved(
                                                                        ss1.clone(),
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                        let sf = Rc::clone(&sp2);
                                                        let ss2 = ps2.clone();
                                                        DeBtn(
                                                            String::from("Forget"),
                                                            Color::from_rgb_u8(74, 26, 36),
                                                            accent_rose,
                                                            move || {
                                                                sf.borrow_mut().actions.push(
                                                                    UiAction::WifiForget(
                                                                        ss2.clone(),
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    }
                                }
                            }
                        },
                    );
                }
                SystemTab::Vr => {
                    let vr = cfg.vr;
                    let sh_v = Rc::clone(&shared);
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                        move || {
                            Text(
                                if vr_connected {
                                    String::from("CranVR Headset: Connected (changes apply live and persist on ESP)")
                                } else {
                                    String::from("CranVR Headset: Waiting for Quest 3 (settings persist on ESP)")
                                },
                                Modifier::empty(),
                                de_txt(if vr_connected { accent_green } else { text_muted }, 12.0),
                            );

                            Text(
                                String::from("Preferred OpenVR Runtime"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            let sh_rt = Rc::clone(&sh_v);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    for rt in [VrRuntimePref::OpenXrDirect, VrRuntimePref::SteamVr] {
                                        let s = Rc::clone(&sh_rt);
                                        DeChip(
                                            String::from(rt.label()),
                                            vr.runtime == rt,
                                            accent_green,
                                            move || {
                                                s.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                    ConfigChange::VrRuntime(rt),
                                                ));
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                String::from("Refresh Rate"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            let sh_fps = Rc::clone(&sh_v);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    for hz in REFRESH_PRESETS {
                                        let s = Rc::clone(&sh_fps);
                                        DeChip(
                                            format!("{hz} Hz"),
                                            vr.stream.refresh_hz == hz,
                                            accent_cyan,
                                            move || {
                                                s.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                    ConfigChange::VrFps(hz),
                                                ));
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                String::from("Eye Render Scale"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            let sh_sc = Rc::clone(&sh_v);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    for pct in SCALE_PRESETS {
                                        let s = Rc::clone(&sh_sc);
                                        DeChip(
                                            format!("{pct}%"),
                                            vr.stream.scale_pct == pct,
                                            accent_cyan,
                                            move || {
                                                s.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                    ConfigChange::VrScale(pct),
                                                ));
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                String::from("Stream Bitrate & Codec"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            let sh_br = Rc::clone(&sh_v);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    let s_auto = Rc::clone(&sh_br);
                                    DeChip(
                                        String::from("Auto"),
                                        vr.stream.bitrate_mbps.is_none(),
                                        accent_cyan,
                                        move || {
                                            s_auto.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                ConfigChange::VrBitrate(None),
                                            ));
                                        },
                                    );
                                    for mbps in BITRATE_PRESETS_MBPS {
                                        let s = Rc::clone(&sh_br);
                                        DeChip(
                                            format!("{mbps}M"),
                                            vr.stream.bitrate_mbps == Some(mbps),
                                            accent_cyan,
                                            move || {
                                                s.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                    ConfigChange::VrBitrate(Some(mbps)),
                                                ));
                                            },
                                        );
                                    }
                                },
                            );

                            let sh_cc = Rc::clone(&sh_v);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    for (codec, label) in
                                        [(Codec::Hevc, "HEVC"), (Codec::H264, "H.264")]
                                    {
                                        let s = Rc::clone(&sh_cc);
                                        DeChip(
                                            String::from(label),
                                            vr.stream.preferred_codec == codec,
                                            accent_cyan,
                                            move || {
                                                s.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                    ConfigChange::VrCodec(codec),
                                                ));
                                            },
                                        );
                                    }
                                    let s_p = Rc::clone(&sh_cc);
                                    DeChip(
                                        if vr.stream.predict_poses {
                                            String::from("Pose Prediction: ON")
                                        } else {
                                            String::from("Pose Prediction: OFF")
                                        },
                                        vr.stream.predict_poses,
                                        accent_amber,
                                        move || {
                                            s_p.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                ConfigChange::VrPredictPoses(
                                                    !vr.stream.predict_poses,
                                                ),
                                            ));
                                        },
                                    );
                                },
                            );

                            Text(
                                format!(
                                    "Standing Floor Height Offset: {:+} mm ({:+.2} m)",
                                    vr.floor_offset_mm,
                                    vr.floor_offset_meters()
                                ),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            let sh_fl = Rc::clone(&sh_v);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    for (delta, lbl) in [
                                        (-100i16, "-10 cm"),
                                        (-20i16, "-2 cm"),
                                        (20i16, "+2 cm"),
                                        (100i16, "+10 cm"),
                                    ] {
                                        let next = vr
                                            .floor_offset_mm
                                            .saturating_add(delta)
                                            .clamp(MIN_FLOOR_OFFSET_MM, MAX_FLOOR_OFFSET_MM);
                                        let s = Rc::clone(&sh_fl);
                                        DeBtn(
                                            String::from(lbl),
                                            Color::from_rgb_u8(24, 34, 52),
                                            text_primary,
                                            move || {
                                                s.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                    ConfigChange::VrFloorOffsetMm(next),
                                                ));
                                            },
                                        );
                                    }
                                    let s0 = Rc::clone(&sh_fl);
                                    DeBtn(
                                        String::from("Reset 0"),
                                        Color::from_rgb_u8(36, 46, 66),
                                        accent_amber,
                                        move || {
                                            s0.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                ConfigChange::VrFloorOffsetMm(0),
                                            ));
                                        },
                                    );
                                },
                            );
                        },
                    );
                }
                SystemTab::Triage => {
                    let rep = report.clone();
                    let sh_t = Rc::clone(&shared);
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                        move || {
                            let s_act = Rc::clone(&sh_t);
                            Row(
                                Modifier::empty(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    let sr = Rc::clone(&s_act);
                                    DeBtn(
                                        String::from("Refresh Audit"),
                                        Color::from_rgb_u8(24, 34, 52),
                                        accent_cyan,
                                        move || {
                                            sr.borrow_mut().actions.push(UiAction::RefreshTriage);
                                        },
                                    );
                                    if has_model {
                                        let sa = Rc::clone(&s_act);
                                        DeBtn(
                                            String::from("Diagnose with AI"),
                                            Color::from_rgb_u8(16, 66, 42),
                                            accent_green,
                                            move || {
                                                sa.borrow_mut()
                                                    .actions
                                                    .push(UiAction::DiagnoseTriageWithLlm);
                                            },
                                        );
                                    }
                                },
                            );
                            for line in rep.lines() {
                                let trimmed = line.trim_start();
                                if trimmed.is_empty() {
                                    continue;
                                }
                                let color = if trimmed.starts_with("[CRITICAL]") {
                                    accent_rose
                                } else if trimmed.starts_with("[WARN]") {
                                    accent_amber
                                } else if trimmed.starts_with("[OK]") {
                                    accent_green
                                } else if trimmed.ends_with(':') && !line.starts_with(' ') {
                                    accent_cyan
                                } else if trimmed.starts_with("sata") {
                                    text_primary
                                } else {
                                    text_muted
                                };
                                let sz = if trimmed.starts_with('[')
                                    || (trimmed.ends_with(':') && !line.starts_with(' '))
                                {
                                    13.0
                                } else {
                                    11.5
                                };
                                Text(String::from(line), Modifier::empty(), de_txt(color, sz));
                            }
                        },
                    );
                }
            }
        },
    );
}
