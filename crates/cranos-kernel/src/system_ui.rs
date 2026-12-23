//! Structured System Configuration, Storage/Container Persistence, Network, Displays & Hardware Triage view.
//!
//! Keeps system-wide hardware storage, per-container persistence defaults, network/Wi-Fi,
//! connected physical & virtual displays, and bare-metal hardware triage in one clean surface.
//! CranVR headset streaming, runtime, playspace, and capture controls live in the standalone
//! `CranVR` app (`AppId::CranVr`) sharing `cranvr-menu-ui` with macOS.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::prelude::*;
use cranos_runtime::app_model::{AppBackend, AppSource, ContainerTarget};
use cranos_runtime::audio::{MicSource, OutputSink};
use cranos_runtime::block_volume::Id;
use cranos_runtime::gpu_protocol::displays::DisplayInventory;
use cranos_runtime::hotkeys::HotkeyAction;
use cranos_runtime::linux_app::OpenVrRuntime;
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::{
    BootApp, LaunchPersistence, STORE_PATH, SystemConfig, container_key,
};
use cranos_runtime::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};

use crate::desktop::{AppId, InputTarget};
use crate::desktop_apps::{DeBtn, DeCheckbox, DeChip, de_txt};
use crate::net::InterfaceUiSummary;
use crate::system_config::{ConfigChange, StorageSnapshot};
use crate::ui::{ContainerEditorDraft, UiAction, UiShared, WifiUiSnapshot};
use crate::vr_host::VirtualDisplaySummary;
use crate::wifi::{WifiInterfaceInfo, WifiSavedProfileSummary, WifiScanEntry};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SystemTab {
    #[default]
    Apps,
    Storage,
    Shortcuts,
    Installer,
    Audio,
    Network,
    Displays,
    Triage,
}

impl SystemTab {
    /// Name of the page in System Settings and in the launcher.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Apps => "Applications",
            Self::Storage => "Containers & Storage",
            Self::Shortcuts => "Keyboard Shortcuts",
            Self::Installer => "App Installer",
            Self::Audio => "Sound",
            Self::Network => "Network",
            Self::Displays => "Displays",
            Self::Triage => "Diagnostics",
        }
    }
}

#[derive(Clone)]
pub struct SystemViewProps {
    pub tab: SystemTab,
    pub cfg: SystemConfig,
    pub storage: StorageSnapshot,
    pub container_editor: Option<ContainerEditorDraft>,
    pub installer_query: String,
    pub installer: Rc<crate::app_installer::InstallerSnapshot>,
    pub report: String,
    pub has_model: bool,
    pub power_label: String,
    pub ring0_unlocked: bool,
    pub vr_connected: bool,
    pub display_outputs: Option<Rc<DisplayInventory>>,
    pub virtual_displays: Rc<Vec<VirtualDisplaySummary>>,
    pub interfaces: Vec<InterfaceUiSummary>,
    pub wifi_info: WifiInterfaceInfo,
    pub wifi_scans: Vec<WifiScanEntry>,
    pub wifi_saved: Vec<WifiSavedProfileSummary>,
    pub wifi_ui: WifiUiSnapshot,
    pub audio: crate::audio::AudioUiSnapshot,
    pub active_input: InputTarget,
    pub hotkey_recording_id: Option<String>,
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
        container_editor,
        installer_query,
        installer,
        report,
        has_model,
        power_label,
        ring0_unlocked,
        vr_connected,
        display_outputs,
        virtual_displays,
        interfaces,
        wifi_info,
        wifi_scans,
        wifi_saved,
        wifi_ui,
        audio,
        active_input,
        hotkey_recording_id,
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
                                (SystemTab::Apps, "Apps"),
                                (SystemTab::Storage, "Containers & Storage"),
                                (SystemTab::Shortcuts, "Shortcuts"),
                                (SystemTab::Installer, "Install Apps"),
                                (SystemTab::Audio, "Audio"),
                                (SystemTab::Network, "Network"),
                                (SystemTab::Displays, "Displays"),
                                (SystemTab::Triage, "Triage"),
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
                                    if t != SystemTab::Storage
                                        && sh.desktop.active_input == InputTarget::ContainerLabel
                                    {
                                        sh.desktop.active_input = InputTarget::None;
                                    }
                                    if t != SystemTab::Installer
                                        && sh.desktop.active_input == InputTarget::InstallerQuery
                                    {
                                        sh.desktop.active_input = InputTarget::None;
                                    }
                                    if t == SystemTab::Storage {
                                        sh.actions.push(UiAction::RefreshStorage);
                                    } else if t == SystemTab::Apps {
                                        sh.actions.push(UiAction::RefreshApps);
                                    } else if t == SystemTab::Displays {
                                        sh.actions.push(UiAction::RefreshDisplays);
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
                .background(Color::from_rgb_u8(18, 26, 44).with_alpha(0.52))
                .rounded_corners(12.0)
                .border(
                    1.0,
                    Color::from_rgb_u8(255, 255, 255).with_alpha(0.12),
                    RoundedCornerShape::uniform(12.0),
                )
                .vertical_scroll(scroll, false)
                .padding(12.0);

            match tab {
                SystemTab::Apps => {
                    let sh_a = Rc::clone(&shared);
                    let cfg_a = cfg.clone();
                    let (profiles, all_apps, win11_avail) = crate::app_registry::snapshot();
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            let s_hdr = Rc::clone(&sh_a);
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from("Applications — Native, Linux / AUR & Windows (Auto-Discovered)"),
                                        Modifier::empty(),
                                        de_txt(accent_cyan, 13.0),
                                    );
                                    let sr = Rc::clone(&s_hdr);
                                    DeBtn(
                                        String::from("Rescan Apps"),
                                        Color::from_rgb_u8(24, 34, 52),
                                        accent_cyan,
                                        move || {
                                            sr.borrow_mut().actions.push(UiAction::RefreshApps);
                                        },
                                    );
                                },
                            );
                            Text(
                                String::from(
                                    "Each app is registered independently (never combo \"x+y\" entries). Assign Linux apps to a specific container or Any Shared; choose Linux + Wine or Windows 11 VM for Windows apps.",
                                ),
                                Modifier::empty(),
                                de_txt(text_muted, 11.0),
                            );

                            // Linux / AUR apps
                            let linux_apps: Vec<_> = all_apps
                                .iter()
                                .filter(|a| a.source == AppSource::Linux)
                                .cloned()
                                .collect();
                            Text(
                                format!("Linux / AUR Applications ({})", linux_apps.len()),
                                Modifier::empty(),
                                de_txt(accent_green, 12.5),
                            );
                            for app in &linux_apps {
                                let app_c = app.clone();
                                let profs_c = profiles.clone();
                                let sh_row = Rc::clone(&sh_a);
                                let boot_checked = cfg_a.boot_on_start(&BootApp::App(app.id.clone()));
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 27, 44).with_alpha(0.88))
                                        .rounded_corners(8.0)
                                        .padding_symmetric(10.0, 6.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let lbl = app_c.label.clone();
                                        let sub = format!(
                                            "{}  ·  {}",
                                            app_c.command,
                                            app_c.container_target.label()
                                        );
                                        Column(Modifier::empty(), ColumnSpec::default(), move || {
                                            Text(lbl.clone(), Modifier::empty(), de_txt(text_primary, 12.0));
                                            Text(sub.clone(), Modifier::empty(), de_txt(text_muted, 10.0));
                                        });
                                        let sh_r = Rc::clone(&sh_row);
                                        let a_run = app_c.clone();
                                        let a_cyc = app_c.clone();
                                        let a_boot = app_c.id.clone();
                                        let ps = profs_c.clone();
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                let s1 = Rc::clone(&sh_r);
                                                let aid = a_run.id.clone();
                                                DeBtn(
                                                    String::from("Launch"),
                                                    Color::from_rgb_u8(16, 78, 52),
                                                    accent_green,
                                                    move || {
                                                        s1.borrow_mut().actions.push(UiAction::LaunchAppRecord(aid.clone()));
                                                    },
                                                );
                                                let s2 = Rc::clone(&sh_r);
                                                let mut next_app = a_cyc.clone();
                                                let target_lbl = match &a_cyc.container_target {
                                                    ContainerTarget::Assigned(pid) => format!("Target: {pid}"),
                                                    ContainerTarget::AnyShared => String::from("Target: Any Shared"),
                                                    ContainerTarget::Dedicated => String::from("Target: Dedicated"),
                                                };
                                                let first_prof = ps
                                                    .iter()
                                                    .find(|p| {
                                                        !cranos_runtime::app_model::is_windows_vm_profile(p)
                                                    })
                                                    .map(|p| p.id.clone());
                                                DeBtn(
                                                    target_lbl,
                                                    Color::from_rgb_u8(24, 34, 52),
                                                    accent_cyan,
                                                    move || {
                                                        next_app.container_target = match &next_app.container_target {
                                                            ContainerTarget::Assigned(_) => ContainerTarget::AnyShared,
                                                            ContainerTarget::AnyShared => ContainerTarget::Dedicated,
                                                            ContainerTarget::Dedicated => match first_prof.clone() {
                                                                Some(pid) => ContainerTarget::Assigned(pid),
                                                                None => ContainerTarget::AnyShared,
                                                            },
                                                        };
                                                        s2.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                            ConfigChange::UpsertApp(next_app.clone()),
                                                        ));
                                                    },
                                                );
                                                let s3 = Rc::clone(&sh_r);
                                                let bid = a_boot.clone();
                                                DeCheckbox(
                                                    String::from("Boot"),
                                                    boot_checked,
                                                    accent_cyan,
                                                    move || {
                                                        s3.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                            ConfigChange::SetBootOnStart {
                                                                app: BootApp::App(bid.clone()),
                                                                enabled: !boot_checked,
                                                            },
                                                        ));
                                                    },
                                                );
                                            },
                                        );
                                    },
                                );
                            }

                            // Windows apps & Steam games (managed Windows 11 VM entries first)
                            let mut win_apps: Vec<_> = all_apps
                                .iter()
                                .filter(|a| a.source == AppSource::Windows)
                                .cloned()
                                .collect();
                            win_apps.sort_by_key(|a| u8::from(a.backend != AppBackend::Windows11Vm));
                            let win_agent_vm_running = crate::svm_uefi::is_running()
                                && crate::svm_uefi::is_agent_mode_enabled();
                            let win_recovery_open =
                                crate::win_agent_host::recovery_desktop_active();
                            let sh_win_hdr = Rc::clone(&sh_a);
                            let win_hdr_lbl = format!(
                                "Windows Apps & Steam Games ({})  ·  Win11 VM: {}",
                                win_apps.len(),
                                if win11_avail {
                                    "Managed image ready"
                                } else {
                                    "OVMF or managed win11.img missing"
                                }
                            );
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        win_hdr_lbl.clone(),
                                        Modifier::empty(),
                                        de_txt(accent_amber, 12.5),
                                    );
                                    if win_agent_vm_running {
                                        let s_rec = Rc::clone(&sh_win_hdr);
                                        let next_open = !win_recovery_open;
                                        DeBtn(
                                            if win_recovery_open {
                                                String::from("Return to App Windows")
                                            } else {
                                                String::from("Open Recovery Desktop")
                                            },
                                            if win_recovery_open {
                                                Color::from_rgb_u8(16, 78, 52)
                                            } else {
                                                Color::from_rgb_u8(78, 56, 16)
                                            },
                                            if win_recovery_open {
                                                accent_green
                                            } else {
                                                accent_amber
                                            },
                                            move || {
                                                s_rec.borrow_mut().actions.push(
                                                    UiAction::SetWinRecoveryDesktop(next_open),
                                                );
                                            },
                                        );
                                    }
                                },
                            );
                            if let Some((td_container, td_usage)) =
                                crate::svm_uefi::active_temp_disk_usage()
                                && td_usage.cap_pages > 0
                            {
                                let td_low = td_usage.is_low_space();
                                let td_kind = if td_container.shared {
                                    "Shared temporary disk"
                                } else {
                                    "Dedicated temporary disk"
                                };
                                let td_text = format!(
                                    "{} ({}): {}",
                                    td_container.container_name,
                                    td_kind,
                                    td_usage.format_apps_usage(),
                                );
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(if td_low {
                                            Color::from_rgb_u8(54, 38, 16).with_alpha(0.92)
                                        } else {
                                            Color::from_rgb_u8(16, 26, 44).with_alpha(0.88)
                                        })
                                        .rounded_corners(8.0)
                                        .border(
                                            1.0,
                                            if td_low {
                                                accent_amber.with_alpha(0.65)
                                            } else {
                                                Color::from_rgb_u8(255, 255, 255).with_alpha(0.10)
                                            },
                                            RoundedCornerShape::uniform(8.0),
                                        )
                                        .padding_symmetric(10.0, 6.0),
                                    RowSpec::default()
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(
                                            td_text.clone(),
                                            Modifier::empty(),
                                            de_txt(
                                                if td_low { accent_amber } else { text_muted },
                                                11.5,
                                            ),
                                        );
                                    },
                                );
                            }
                            if win_apps.is_empty() {
                                Text(
                                    String::from("No Windows apps found on mounted NTFS volumes."),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.0),
                                );
                            }
                            for app in win_apps.iter().take(32) {
                                let app_c = app.clone();
                                let sh_row = Rc::clone(&sh_a);
                                let profs_win = profiles.clone();
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 27, 44).with_alpha(0.88))
                                        .rounded_corners(8.0)
                                        .padding_symmetric(10.0, 6.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let lbl = app_c.label.clone();
                                        let sub = format!(
                                            "{}  ·  {}  ·  {}",
                                            app_c.backend.label(),
                                            app_c.container_target.label(),
                                            app_c.steam_app_id.as_deref().unwrap_or(&app_c.command)
                                        );
                                        Column(Modifier::empty(), ColumnSpec::default(), move || {
                                            Text(lbl.clone(), Modifier::empty(), de_txt(text_primary, 12.0));
                                            Text(sub.clone(), Modifier::empty(), de_txt(text_muted, 10.0));
                                        });
                                        let sh_r = Rc::clone(&sh_row);
                                        let a_run = app_c.clone();
                                        let a_tog = app_c.clone();
                                        let a_cyc = app_c.clone();
                                        let ps_w = profs_win.clone();
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                            move || {
                                                let s1 = Rc::clone(&sh_r);
                                                let aid = a_run.id.clone();
                                                DeBtn(
                                                    String::from("Launch"),
                                                    Color::from_rgb_u8(16, 78, 52),
                                                    accent_green,
                                                    move || {
                                                        s1.borrow_mut().actions.push(UiAction::LaunchAppRecord(aid.clone()));
                                                    },
                                                );
                                                if a_cyc.backend == AppBackend::Windows11Vm {
                                                    let s_tgt = Rc::clone(&sh_r);
                                                    let mut next_tgt_app = a_cyc.clone();
                                                    let target_lbl = match &a_cyc.container_target {
                                                        ContainerTarget::Assigned(pid) => {
                                                            format!("Target: {pid}")
                                                        }
                                                        ContainerTarget::AnyShared => {
                                                            String::from("Target: Any Shared")
                                                        }
                                                        ContainerTarget::Dedicated => {
                                                            String::from("Target: Dedicated")
                                                        }
                                                    };
                                                    let compat_win_prof = ps_w
                                                        .iter()
                                                        .find(|p| {
                                                            cranos_runtime::app_model::is_windows_vm_profile(p)
                                                        })
                                                        .map(|p| p.id.clone());
                                                    DeBtn(
                                                        target_lbl,
                                                        Color::from_rgb_u8(24, 34, 52),
                                                        accent_cyan,
                                                        move || {
                                                            next_tgt_app.container_target =
                                                                match &next_tgt_app.container_target {
                                                                    ContainerTarget::Assigned(_) => {
                                                                        ContainerTarget::AnyShared
                                                                    }
                                                                    ContainerTarget::AnyShared => {
                                                                        ContainerTarget::Dedicated
                                                                    }
                                                                    ContainerTarget::Dedicated => {
                                                                        match compat_win_prof.clone() {
                                                                            Some(pid) => {
                                                                                ContainerTarget::Assigned(pid)
                                                                            }
                                                                            None => {
                                                                                ContainerTarget::AnyShared
                                                                            }
                                                                        }
                                                                    }
                                                                };
                                                            s_tgt.borrow_mut().actions.push(
                                                                UiAction::UpdateConfig(
                                                                    ConfigChange::UpsertApp(
                                                                        next_tgt_app.clone(),
                                                                    ),
                                                                ),
                                                            );
                                                        },
                                                    );
                                                }
                                                let ps_tog = ps_w.clone();
                                                let can_use_wine = a_tog.steam_app_id.is_some()
                                                    || a_tog.uses_host_path()
                                                    || a_tog
                                                        .library_root
                                                        .as_deref()
                                                        .is_some_and(|r| r.trim().starts_with('/'));
                                                let show_recovery_toggle =
                                                    (can_use_wine && a_tog.backend == AppBackend::Windows11Vm)
                                                        || (!can_use_wine
                                                            && a_tog.backend != AppBackend::Windows11Vm);
                                                if show_recovery_toggle {
                                                    let s2 = Rc::clone(&sh_r);
                                                    let mut next_app = a_tog.clone();
                                                    let next_lbl = if a_tog.backend == AppBackend::Windows11Vm {
                                                        String::from("Use Linux + Wine")
                                                    } else {
                                                        String::from("Use Windows 11 VM")
                                                    };
                                                    DeBtn(
                                                        next_lbl,
                                                        Color::from_rgb_u8(34, 42, 68),
                                                        accent_amber,
                                                        move || {
                                                            if next_app.backend == AppBackend::Windows11Vm {
                                                                next_app.backend = AppBackend::LinuxWine;
                                                                if let ContainerTarget::Assigned(ref pid) = next_app.container_target
                                                                    && !ps_tog.iter().any(|p| {
                                                                        p.id == *pid
                                                                            && !cranos_runtime::app_model::is_windows_vm_profile(p)
                                                                    })
                                                                {
                                                                    next_app.container_target = ContainerTarget::AnyShared;
                                                                }
                                                            } else {
                                                                next_app.backend = AppBackend::Windows11Vm;
                                                                if let ContainerTarget::Assigned(ref pid) = next_app.container_target
                                                                    && !ps_tog.iter().any(|p| {
                                                                        p.id == *pid
                                                                            && cranos_runtime::app_model::is_windows_vm_profile(p)
                                                                    })
                                                                {
                                                                    next_app.container_target = ps_tog
                                                                        .iter()
                                                                        .find(|p| {
                                                                            p.shared
                                                                                && cranos_runtime::app_model::is_windows_vm_profile(p)
                                                                        })
                                                                        .map(|p| ContainerTarget::Assigned(p.id.clone()))
                                                                        .unwrap_or(ContainerTarget::AnyShared);
                                                                }
                                                            }
                                                            s2.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                                ConfigChange::UpsertApp(next_app.clone()),
                                                            ));
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    },
                                );
                            }
                        },
                    );
                }
                SystemTab::Shortcuts => {
                    let sh_hk = Rc::clone(&shared);
                    let hotkeys = cfg.effective_hotkeys();
                    let rec_id = hotkey_recording_id.clone();
                    let (_, all_apps, _) = crate::app_registry::snapshot();
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            let s_top = Rc::clone(&sh_hk);
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from("Global System Hotkeys (Persisted in /esp/CRANCFG.DAT)"),
                                        Modifier::empty(),
                                        de_txt(accent_cyan, 13.0),
                                    );
                                    let s_rst = Rc::clone(&s_top);
                                    DeBtn(
                                        String::from("Reset Defaults"),
                                        Color::from_rgb_u8(54, 34, 42),
                                        accent_amber,
                                        move || {
                                            s_rst.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                ConfigChange::ResetHotkeys,
                                            ));
                                        },
                                    );
                                },
                            );
                            Text(
                                String::from(
                                    "Click Record Key and press any key combo (e.g. PrintScreen, Ctrl+Shift+2, F11). Screenshot captures a PNG and opens Cranshot when installed.",
                                ),
                                Modifier::empty(),
                                de_txt(text_muted, 11.0),
                            );
                            if let Some(ref rid) = rec_id {
                                let s_can = Rc::clone(&sh_hk);
                                let msg = format!("Recording shortcut for '{rid}' — press any key combination now...");
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(64, 46, 14))
                                        .rounded_corners(8.0)
                                        .padding_symmetric(10.0, 6.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(msg.clone(), Modifier::empty(), de_txt(accent_amber, 12.0));
                                        let sc = Rc::clone(&s_can);
                                        DeBtn(
                                            String::from("Cancel"),
                                            Color::from_rgb_u8(74, 26, 36),
                                            accent_rose,
                                            move || {
                                                sc.borrow_mut().actions.push(UiAction::HotkeyCancelRecord);
                                            },
                                        );
                                    },
                                );
                            }
                            for hk in &hotkeys {
                                let hk_c = hk.clone();
                                let is_rec = rec_id.as_deref() == Some(hk.id.as_str());
                                let s_row = Rc::clone(&sh_hk);
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 27, 44).with_alpha(0.88))
                                        .rounded_corners(8.0)
                                        .padding_symmetric(10.0, 6.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let act_lbl = hk_c.action.label();
                                        let key_lbl = hk_c.chord.display_label();
                                        Column(Modifier::empty(), ColumnSpec::default(), move || {
                                            Text(act_lbl.clone(), Modifier::empty(), de_txt(text_primary, 12.0));
                                            Text(
                                                format!("Shortcut: {key_lbl}"),
                                                Modifier::empty(),
                                                de_txt(accent_cyan, 11.0),
                                            );
                                        });
                                        let sr = Rc::clone(&s_row);
                                        let id1 = hk_c.id.clone();
                                        let id2 = hk_c.id.clone();
                                        let id3 = hk_c.id.clone();
                                        let ig = hk_c.intercept_in_guest;
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                            move || {
                                                let s1 = Rc::clone(&sr);
                                                let rid = id1.clone();
                                                DeBtn(
                                                    if is_rec { String::from("Press key...") } else { String::from("Record Key") },
                                                    if is_rec { Color::from_rgb_u8(96, 68, 16) } else { Color::from_rgb_u8(20, 56, 78) },
                                                    accent_cyan,
                                                    move || {
                                                        s1.borrow_mut().actions.push(UiAction::HotkeyStartRecord(rid.clone()));
                                                    },
                                                );
                                                let s2 = Rc::clone(&sr);
                                                let tid = id2.clone();
                                                DeChip(
                                                    if ig { String::from("Global (Guests)") } else { String::from("Desktop Only") },
                                                    ig,
                                                    accent_green,
                                                    move || {
                                                        s2.borrow_mut().actions.push(UiAction::HotkeyToggleGuest(tid.clone()));
                                                    },
                                                );
                                                let s3 = Rc::clone(&sr);
                                                let did = id3.clone();
                                                DeBtn(
                                                    String::from("Remove"),
                                                    Color::from_rgb_u8(74, 26, 36),
                                                    accent_rose,
                                                    move || {
                                                        s3.borrow_mut().actions.push(UiAction::UpdateConfig(
                                                            ConfigChange::RemoveHotkey(did.clone()),
                                                        ));
                                                    },
                                                );
                                            },
                                        );
                                    },
                                );
                            }
                            Text(
                                String::from("Bind Any Application to a Shortcut"),
                                Modifier::empty(),
                                de_txt(accent_green, 12.5),
                            );
                            for app in all_apps.iter().filter(|a| {
                                !hotkeys.iter().any(|h| h.action == HotkeyAction::LaunchApp(a.id.clone()))
                            }).take(16) {
                                let aid = app.id.clone();
                                let albl = format!("+ Bind {} ({})", app.label, app.source.label());
                                let sa = Rc::clone(&sh_hk);
                                DeBtn(
                                    albl,
                                    Color::from_rgb_u8(22, 34, 54),
                                    text_primary,
                                    move || {
                                        sa.borrow_mut().actions.push(UiAction::HotkeyAddApp(aid.clone()));
                                    },
                                );
                            }
                        },
                    );
                }
                SystemTab::Storage => {
                    let cfg_s = cfg.clone();
                    let stor_s = storage.clone();
                    let ed_s = container_editor.clone();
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
                                        format!(
                                            "Configs: {} + /esp/EFI/cranos/LINUX.CFG (atomic CoW)",
                                            STORE_PATH
                                        ),
                                        Modifier::empty(),
                                        de_txt(text_muted, 11.5),
                                    );
                                    let sref = Rc::clone(&sr);
                                    DeBtn(
                                        String::from("Rescan Volumes & Images"),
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

                            let stor_svc = crate::storage_bridge::snapshot_status();
                            let sh_svc = Rc::clone(&sh_s);
                            let svc_running = stor_svc.state != "stopped";
                            if crate::svm_uefi::is_running() && crate::svm_uefi::is_agent_mode_enabled() {
                                let win_rec_open = crate::win_agent_host::recovery_desktop_active();
                                let sh_wrec = Rc::clone(&sh_s);
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(20, 30, 48).with_alpha(0.9))
                                        .rounded_corners(8.0)
                                        .padding_symmetric(10.0, 6.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(
                                            if win_rec_open {
                                                String::from("Windows 11 VM: Recovery Desktop active")
                                            } else {
                                                String::from("Windows 11 VM: Multi-window agent mode active")
                                            },
                                            Modifier::empty(),
                                            de_txt(accent_cyan, 11.5),
                                        );
                                        let s_rec = Rc::clone(&sh_wrec);
                                        let next_open = !win_rec_open;
                                        DeBtn(
                                            if win_rec_open {
                                                String::from("Return to App Windows")
                                            } else {
                                                String::from("Open Recovery Desktop")
                                            },
                                            if win_rec_open {
                                                Color::from_rgb_u8(16, 78, 52)
                                            } else {
                                                Color::from_rgb_u8(78, 56, 16)
                                            },
                                            if win_rec_open {
                                                accent_green
                                            } else {
                                                accent_amber
                                            },
                                            move || {
                                                s_rec.borrow_mut().actions.push(
                                                    UiAction::SetWinRecoveryDesktop(next_open),
                                                );
                                            },
                                        );
                                    },
                                );
                            }
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        format!(
                                            "Multi-FS Storage Service (state={}, {} partition(s))",
                                            stor_svc.state,
                                            stor_svc.partitions.len()
                                        ),
                                        Modifier::empty(),
                                        de_txt(accent_cyan, 13.0),
                                    );
                                    let sh_btn = Rc::clone(&sh_svc);
                                    if svc_running {
                                        DeBtn(
                                            String::from("Sync & Unmount"),
                                            Color::from_rgb_u8(74, 34, 24),
                                            accent_amber,
                                            move || {
                                                sh_btn.borrow_mut().actions.push(UiAction::StopStorageService);
                                            },
                                        );
                                    } else {
                                        DeBtn(
                                            String::from("Start Multi-FS Service"),
                                            Color::from_rgb_u8(20, 78, 56),
                                            accent_green,
                                            move || {
                                                sh_btn.borrow_mut().actions.push(UiAction::StartStorageService);
                                            },
                                        );
                                    }
                                },
                            );
                            for p in &crate::storage_bridge::snapshot_status().partitions {
                                let mode_lbl = if p.rw { "RW" } else { "RO" };
                                let col = if p.owner == "storage_service" && p.rw {
                                    accent_green
                                } else if p.owner == "legacy_cranvol" {
                                    accent_amber
                                } else {
                                    text_primary
                                };
                                Text(
                                    format!(
                                        "/{}  ({})  |  {} MiB  |  owner={} [{}]",
                                        p.vol, p.fs, p.mib, p.owner, mode_lbl
                                    ),
                                    Modifier::empty(),
                                    de_txt(col, 11.5),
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
                                        "No verified GPT, raw, or vol0:/cranos/homes/*.img CRANVOL1 home volumes detected.",
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for v in &stor_s.volumes {
                                    let bound = if v.bound_apps.is_empty() {
                                        String::from("unbound")
                                    } else {
                                        v.bound_apps.join(", ")
                                    };
                                    let warn = if v.duplicate { " [DUPLICATE UUID]" } else { "" };
                                    Text(
                                        format!(
                                            "{}  |  {} MiB  |  uuid={}  |  bound: {}{}",
                                            v.location, v.size_mib, v.id_hex, bound, warn
                                        ),
                                        Modifier::empty(),
                                        de_txt(
                                            if v.duplicate { accent_rose } else { accent_green },
                                            11.5,
                                        ),
                                    );
                                }
                            }

                            // Inline Container Configuration Editor (when Configure or + Add is active)
                            if let Some(draft) = ed_s.clone() {
                                let sh_ed = Rc::clone(&sh_s);
                                let vols_ed = stor_s.volumes.clone();
                                let lbl_foc = active_input == InputTarget::ContainerLabel;
                                Column(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 28, 46))
                                        .rounded_corners(8.0)
                                        .border(
                                            1.0,
                                            accent_cyan,
                                            RoundedCornerShape::uniform(8.0),
                                        )
                                        .padding(10.0),
                                    ColumnSpec::default()
                                        .vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                                    move || {
                                        let hdr = match draft.index {
                                            Some(idx) => format!(
                                                "Configure Container #{}  ({}.img  /  {})",
                                                idx + 1,
                                                draft.image,
                                                draft.program
                                            ),
                                            None => format!(
                                                "Add Container  ({}.img  /  {})",
                                                draft.image, draft.program
                                            ),
                                        };
                                        Text(hdr, Modifier::empty(), de_txt(accent_cyan, 13.0));

                                        // Label editable chip
                                        let s_lbl = Rc::clone(&sh_ed);
                                        let cur_lbl = draft.label.clone();
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                Text(
                                                    String::from("Display label:"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.5),
                                                );
                                                let shown = if lbl_foc {
                                                    format!("{cur_lbl}_")
                                                } else if cur_lbl.is_empty() {
                                                    String::from("(click to type label)")
                                                } else {
                                                    cur_lbl.clone()
                                                };
                                                let sl = Rc::clone(&s_lbl);
                                                DeChip(shown, lbl_foc, accent_cyan, move || {
                                                    let mut sh = sl.borrow_mut();
                                                    sh.desktop.active_input =
                                                        InputTarget::ContainerLabel;
                                                    sh.notify();
                                                });
                                            },
                                        );

                                        // RAM selector
                                        let s_ram = Rc::clone(&sh_ed);
                                        let cur_ram = draft.memory_mib;
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                Text(
                                                    String::from("RAM:"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.5),
                                                );
                                                for mib in [0usize, 512, 1344, 2048, 4096, 6144, 8192] {
                                                    let sr = Rc::clone(&s_ram);
                                                    let lbl = if mib == 0 {
                                                        String::from("Auto")
                                                    } else {
                                                        format!("{mib} MiB")
                                                    };
                                                    DeChip(
                                                        lbl,
                                                        cur_ram == mib,
                                                        accent_cyan,
                                                        move || {
                                                            let mut sh = sr.borrow_mut();
                                                            if let Some(d) = sh.container_editor.as_mut() {
                                                                d.memory_mib = mib;
                                                                sh.notify();
                                                            }
                                                        },
                                                    );
                                                }
                                            },
                                        );

                                        // vCPU & GPU selector
                                        let s_cpu = Rc::clone(&sh_ed);
                                        let cur_vcpus = draft.vcpus;
                                        let cur_render = draft.render;
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                Text(
                                                    String::from("vCPUs:"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.5),
                                                );
                                                for n in [0usize, 1, 2, 4, 6, 8] {
                                                    let sc = Rc::clone(&s_cpu);
                                                    let lbl = if n == 0 {
                                                        String::from("Auto")
                                                    } else {
                                                        format!("{n}")
                                                    };
                                                    DeChip(
                                                        lbl,
                                                        cur_vcpus == n,
                                                        accent_cyan,
                                                        move || {
                                                            let mut sh = sc.borrow_mut();
                                                            if let Some(d) = sh.container_editor.as_mut() {
                                                                d.vcpus = n;
                                                                sh.notify();
                                                            }
                                                        },
                                                    );
                                                }
                                                Text(
                                                    String::from("  GPU:"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.5),
                                                );
                                                for (label, backend) in [
                                                    ("CPU", None),
                                                    ("Venus GPU", Some(Backend::Venus)),
                                                    ("Direct GPU", Some(Backend::DirectGpu)),
                                                ] {
                                                    let sg = Rc::clone(&s_cpu);
                                                    DeChip(
                                                        String::from(label),
                                                        cur_render == backend,
                                                        accent_green,
                                                        move || {
                                                            let mut sh = sg.borrow_mut();
                                                            if let Some(d) = sh.container_editor.as_mut() {
                                                                d.render = backend;
                                                                if backend != Some(Backend::Venus) {
                                                                    d.nvenc = false;
                                                                    d.vrbus = false;
                                                                    if d.vr_grant.is_none() {
                                                                        d.openvr = None;
                                                                    }
                                                                }
                                                                sh.notify();
                                                            }
                                                        },
                                                    );
                                                }
                                            },
                                        );

                                        // Capability checkboxes
                                        let s_cap = Rc::clone(&sh_ed);
                                        let d_web = draft.web;
                                        let d_audio = draft.audio;
                                        let d_vfs = draft.vfs_ro;
                                        let d_grants = draft.allow_grants;
                                        let d_clip_auto = draft.clipboard_policy
                                            == cranos_runtime::clipboard::ClipboardPolicy::Auto;
                                        let d_shared = draft.share_group.is_some();
                                        let d_nvenc = draft.nvenc;
                                        let d_vrbus = draft.vrbus;
                                        let d_openvr = draft.openvr;
                                        let is_venus = draft.render == Some(Backend::Venus);
                                        let has_vr_transport = draft.vrbus || draft.vr_grant.is_some();
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                let sw = Rc::clone(&s_cap);
                                                DeCheckbox(
                                                    String::from("Web"),
                                                    d_web,
                                                    accent_cyan,
                                                    move || {
                                                        let mut sh = sw.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.web = !d.web;
                                                            if !d.web {
                                                                d.extra = None;
                                                            }
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                let sa = Rc::clone(&s_cap);
                                                DeCheckbox(
                                                    String::from("Audio"),
                                                    d_audio,
                                                    accent_cyan,
                                                    move || {
                                                        let mut sh = sa.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.audio = !d.audio;
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                let sv = Rc::clone(&s_cap);
                                                DeCheckbox(
                                                    String::from("Host Files (ro)"),
                                                    d_vfs,
                                                    accent_cyan,
                                                    move || {
                                                        let mut sh = sv.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.vfs_ro = !d.vfs_ro;
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                let sg_grant = Rc::clone(&s_cap);
                                                DeCheckbox(
                                                    String::from("Files Grants"),
                                                    d_grants,
                                                    accent_green,
                                                    move || {
                                                        let mut sh = sg_grant.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.allow_grants = !d.allow_grants;
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                let s_clip = Rc::clone(&s_cap);
                                                DeCheckbox(
                                                    String::from("Auto Clipboard"),
                                                    d_clip_auto,
                                                    accent_amber,
                                                    move || {
                                                        let mut sh = s_clip.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.clipboard_policy = if d.clipboard_policy
                                                                == cranos_runtime::clipboard::ClipboardPolicy::Auto
                                                            {
                                                                cranos_runtime::clipboard::ClipboardPolicy::Manual
                                                            } else {
                                                                cranos_runtime::clipboard::ClipboardPolicy::Auto
                                                            };
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                let s_shr = Rc::clone(&s_cap);
                                                DeCheckbox(
                                                    String::from("Allow Shared"),
                                                    d_shared,
                                                    accent_amber,
                                                    move || {
                                                        let mut sh = s_shr.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.share_group = if d.share_group.is_some() {
                                                                None
                                                            } else {
                                                                Some(String::from("desktop"))
                                                            };
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                if is_venus {
                                                    let sn = Rc::clone(&s_cap);
                                                    DeCheckbox(
                                                        String::from("NVENC"),
                                                        d_nvenc,
                                                        accent_amber,
                                                        move || {
                                                            let mut sh = sn.borrow_mut();
                                                            if let Some(d) = sh.container_editor.as_mut() {
                                                                d.nvenc = !d.nvenc;
                                                                if !d.nvenc {
                                                                    d.vrbus = false;
                                                                    d.openvr = None;
                                                                }
                                                                sh.notify();
                                                            }
                                                        },
                                                    );
                                                    let sb = Rc::clone(&s_cap);
                                                    DeCheckbox(
                                                        String::from("VR Bus"),
                                                        d_vrbus,
                                                        accent_amber,
                                                        move || {
                                                            let mut sh = sb.borrow_mut();
                                                            if let Some(d) = sh.container_editor.as_mut() {
                                                                d.vrbus = !d.vrbus;
                                                                if d.vrbus {
                                                                    d.nvenc = true;
                                                                    d.audio = true;
                                                                    d.vr_grant = None;
                                                                } else if d.vr_grant.is_none() {
                                                                    d.openvr = None;
                                                                }
                                                                sh.notify();
                                                            }
                                                        },
                                                    );
                                                }
                                            },
                                        );

                                        if has_vr_transport {
                                            let s_ovr = Rc::clone(&sh_ed);
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                                move || {
                                                    Text(
                                                        String::from("OpenVR:"),
                                                        Modifier::empty(),
                                                        de_txt(text_muted, 11.5),
                                                    );
                                                    for (lbl, rt) in [
                                                        ("None", None),
                                                        ("OpenComposite (Direct)", Some(OpenVrRuntime::OpenComposite)),
                                                        ("SteamVR", Some(OpenVrRuntime::SteamVr)),
                                                    ] {
                                                        let so = Rc::clone(&s_ovr);
                                                        DeChip(
                                                            String::from(lbl),
                                                            d_openvr == rt,
                                                            accent_amber,
                                                            move || {
                                                                let mut sh = so.borrow_mut();
                                                                if let Some(d) = sh.container_editor.as_mut() {
                                                                    d.openvr = rt;
                                                                    sh.notify();
                                                                }
                                                            },
                                                        );
                                                    }
                                                },
                                            );
                                        }

                                        // Filesystem Visibility & Scoped Host Mounts (+mount=<alias>=<host_path>:<ro|cow|rw>)
                                        let s_mnt = Rc::clone(&sh_ed);
                                        let cur_mounts = draft.mounts.clone();
                                        let fs_summary = if d_vfs {
                                            "Container sees: /tmp/home, /cranos (Host RO), and ~/Host/<alias> (/host/<alias>) below"
                                        } else if cur_mounts.is_empty() {
                                            "Container sees: /tmp/home only (add host folders below or enable Host Files RO)"
                                        } else {
                                            "Container sees: /tmp/home and ~/Host/<alias> (/host/<alias>) in GTK/Qt file dialogs"
                                        };
                                        Text(
                                            format!(
                                                "Filesystem Access ({}/{} mounts) — {}",
                                                cur_mounts.len(),
                                                MAX_CONTAINER_MOUNTS,
                                                fs_summary
                                            ),
                                            Modifier::empty(),
                                            de_txt(accent_cyan, 11.5),
                                        );
                                        for (mi, m) in cur_mounts.iter().enumerate() {
                                            let sm_row = Rc::clone(&s_mnt);
                                            let next_mode = match m.mode {
                                                MountMode::ReadOnly => MountMode::CopyOnWrite,
                                                MountMode::CopyOnWrite => MountMode::ReadWrite,
                                                MountMode::ReadWrite => MountMode::ReadOnly,
                                            };
                                            let mode_col = match m.mode {
                                                MountMode::ReadWrite => accent_amber,
                                                MountMode::CopyOnWrite => accent_green,
                                                MountMode::ReadOnly => accent_cyan,
                                            };
                                            let mapping = format!(
                                                "{}  ->  /host/{}  (~/Host/{})",
                                                m.host_path, m.alias, m.alias
                                            );
                                            let mode_lbl = format!("[{}]", m.mode.as_str().to_ascii_uppercase());
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                                move || {
                                                    Text(mapping.clone(), Modifier::empty().weight(1.0), de_txt(text_primary, 11.0));
                                                    let sm_mode = Rc::clone(&sm_row);
                                                    DeChip(mode_lbl.clone(), true, mode_col, move || {
                                                        let mut sh = sm_mode.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut()
                                                            && mi < d.mounts.len()
                                                        {
                                                            d.mounts[mi].mode = next_mode;
                                                            sh.notify();
                                                        }
                                                    });
                                                    let sm_rm = Rc::clone(&sm_row);
                                                    DeChip(String::from("Remove"), false, accent_rose, move || {
                                                        let mut sh = sm_rm.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut()
                                                            && mi < d.mounts.len()
                                                        {
                                                            d.mounts.remove(mi);
                                                            sh.notify();
                                                        }
                                                    });
                                                },
                                            );
                                        }
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                Text(
                                                    String::from("Quick-add:"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.0),
                                                );
                                                let presets: [(&str, &str, MountMode); 5] = [
                                                    ("home", "/vol0/home/s", MountMode::ReadOnly),
                                                    ("vol0", "/vol0", MountMode::ReadOnly),
                                                    ("ntfs0", "/ntfs0", MountMode::ReadOnly),
                                                    ("ntfs2", "/ntfs2", MountMode::CopyOnWrite),
                                                    ("esp", "/esp", MountMode::ReadOnly),
                                                ];
                                                for (alias, path, mode) in presets {
                                                    if cur_mounts.iter().any(|m| m.alias == alias)
                                                        || cur_mounts.len() >= MAX_CONTAINER_MOUNTS
                                                    {
                                                        continue;
                                                    }
                                                    let sa = Rc::clone(&s_mnt);
                                                    let lbl = format!("+ {path}");
                                                    DeChip(lbl, false, accent_cyan, move || {
                                                        let mut sh = sa.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut()
                                                            && d.mounts.len() < MAX_CONTAINER_MOUNTS
                                                            && !d.mounts.iter().any(|m| m.alias == alias)
                                                        {
                                                            d.mounts.push(ContainerMount {
                                                                alias: String::from(alias),
                                                                host_path: String::from(path),
                                                                mode,
                                                            });
                                                            sh.notify();
                                                        }
                                                    });
                                                }
                                            },
                                        );

                                        // Persistent Home Backing picker (Native Directory or Legacy CRANVOL1)
                                        let s_home = Rc::clone(&sh_ed);
                                        let cur_home = draft.home;
                                        let cur_home_dir = draft.home_dir.clone();
                                        let home_slug = draft.program.clone();
                                        let v_pick = vols_ed.clone();
                                        let dir_candidates: Vec<String> = crate::storage_bridge::snapshot_status()
                                            .partitions
                                            .into_iter()
                                            .filter(|p| {
                                                !p.esp
                                                    && p.mib >= 2048
                                                    && (p.fs == "ext4"
                                                        || p.fs == "ntfs3"
                                                        || p.fs == "btrfs"
                                                        || p.fs == "xfs")
                                            })
                                            .take(3)
                                            .map(|p| format!("/{}/cranos/homes/{}", p.vol, home_slug))
                                            .collect();
                                        Text(
                                            String::from("Persistent Home Storage (Native Directory or Legacy .img):"),
                                            Modifier::empty(),
                                            de_txt(text_muted, 11.5),
                                        );
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                let s0 = Rc::clone(&s_home);
                                                DeChip(
                                                    String::from("Temporary (no disk)"),
                                                    cur_home.is_none() && cur_home_dir.is_none(),
                                                    accent_amber,
                                                    move || {
                                                        let mut sh = s0.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.home = None;
                                                            d.home_dir = None;
                                                            sh.notify();
                                                        }
                                                    },
                                                );
                                                for dir_path in &dir_candidates {
                                                    let sd = Rc::clone(&s_home);
                                                    let dp = dir_path.clone();
                                                    let selected = cur_home_dir.as_deref() == Some(dir_path.as_str());
                                                    let chip_lbl = format!("Dir: {dir_path}");
                                                    DeChip(chip_lbl, selected, accent_cyan, move || {
                                                        let mut sh = sd.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.home = None;
                                                            d.home_dir = Some(dp.clone());
                                                            sh.notify();
                                                        }
                                                    });
                                                }
                                                for v in &v_pick {
                                                    if v.duplicate {
                                                        continue;
                                                    }
                                                    let Some(vid) = Id::parse(&v.id_hex) else {
                                                        continue;
                                                    };
                                                    let sv = Rc::clone(&s_home);
                                                    let selected = cur_home == Some(vid) && cur_home_dir.is_none();
                                                    let chip_lbl = format!(
                                                        "{} ({} MiB, {})",
                                                        v.short_name, v.size_mib, v.kind
                                                    );
                                                    DeChip(chip_lbl, selected, accent_green, move || {
                                                        let mut sh = sv.borrow_mut();
                                                        if let Some(d) = sh.container_editor.as_mut() {
                                                            d.home = Some(vid);
                                                            d.home_dir = None;
                                                            sh.notify();
                                                        }
                                                    });
                                                }
                                            },
                                        );

                                        // Save / Cancel / Remove actions
                                        let s_act = Rc::clone(&sh_ed);
                                        let edit_idx = draft.index;
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                let ss = Rc::clone(&s_act);
                                                DeBtn(
                                                    String::from("Save Container"),
                                                    Color::from_rgb_u8(20, 78, 56),
                                                    accent_green,
                                                    move || {
                                                        ss.borrow_mut()
                                                            .actions
                                                            .push(UiAction::SaveContainerDraft);
                                                    },
                                                );
                                                let sc = Rc::clone(&s_act);
                                                DeBtn(
                                                    String::from("Cancel"),
                                                    Color::from_rgb_u8(34, 44, 62),
                                                    text_primary,
                                                    move || {
                                                        sc.borrow_mut()
                                                            .actions
                                                            .push(UiAction::CancelContainerEditor);
                                                    },
                                                );
                                                if let Some(rm_idx) = edit_idx {
                                                    let srm = Rc::clone(&s_act);
                                                    DeBtn(
                                                        String::from("Remove Container"),
                                                        Color::from_rgb_u8(74, 24, 34),
                                                        accent_rose,
                                                        move || {
                                                            srm.borrow_mut()
                                                                .actions
                                                                .push(UiAction::RemoveContainer(rm_idx));
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                    },
                                );
                            }

                            let catalog = crate::live_window::catalog();
                            let visible_catalog: alloc::vec::Vec<(usize, _)> = catalog
                                .iter()
                                .enumerate()
                                .filter(|(_, e)| !cranos_runtime::app_model::is_demo_or_combo_entry(e))
                                .collect();
                            Text(
                                format!("Configured Containers ({} app(s))", visible_catalog.len()),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            if visible_catalog.is_empty() {
                                Text(
                                    String::from(
                                        "No Linux containers configured in LINUX.CFG yet. Add one below from /cranos/*.img.",
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for (idx, entry) in visible_catalog {
                                    let key = container_key(entry);
                                    let label = entry.label.clone();
                                    let has_home = entry.has_persistent_home();
                                    let home_tag = if let Some(ref dir) = entry.home_dir {
                                        format!(", dir={dir}")
                                    } else {
                                        match entry.home {
                                            Some(hid) => {
                                                let hhex = hid.to_hex();
                                                stor_s
                                                    .volumes
                                                    .iter()
                                                    .find(|v| v.id_hex == hhex)
                                                    .map(|v| format!(", home={}", v.short_name))
                                                    .unwrap_or_else(|| String::from(", CRANVOL1 (missing)"))
                                            }
                                            None => String::from(", no disk"),
                                        }
                                    };
                                    let def_temp = cfg_s.default_temporary(entry);
                                    let has_override = cfg_s.container_persistence(&key).is_some();
                                    let boot_checked =
                                        cfg_s.boot_on_start(&BootApp::Container(key.clone()));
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
                                            let mem_str = if mem == 0 {
                                                String::from("Auto RAM")
                                            } else {
                                                format!("{mem} MiB")
                                            };
                                            let cpu_str = if vcpus == 0 {
                                                String::from("Auto vCPU")
                                            } else {
                                                format!("{vcpus} vCPU")
                                            };
                                            Text(
                                                format!(
                                                    "{}  ({}, {}{})",
                                                    label, mem_str, cpu_str, home_tag
                                                ),
                                                Modifier::empty(),
                                                de_txt(text_primary, 11.5),
                                            );
                                            let k_boot = key.clone();
                                            let s_boot = Rc::clone(&sh_row);
                                            let k_saved = key.clone();
                                            let k_temp = key.clone();
                                            let k_clear = key.clone();
                                            let s1 = Rc::clone(&sh_row);
                                            let s2 = Rc::clone(&sh_row);
                                            let s3 = Rc::clone(&sh_row);
                                            let s_cfg = Rc::clone(&sh_row);
                                            Row(
                                                Modifier::empty(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(
                                                        LinearArrangement::spaced_by(6.0),
                                                    )
                                                    .vertical_alignment(
                                                        VerticalAlignment::CenterVertically,
                                                    ),
                                                move || {
                                                    let kb = k_boot.clone();
                                                    let sb = Rc::clone(&s_boot);
                                                    DeCheckbox(
                                                        String::from("Boot on start"),
                                                        boot_checked,
                                                        accent_cyan,
                                                        move || {
                                                            sb.borrow_mut().actions.push(
                                                                UiAction::UpdateConfig(
                                                                    ConfigChange::SetBootOnStart {
                                                                        app: BootApp::Container(
                                                                            kb.clone(),
                                                                        ),
                                                                        enabled: !boot_checked,
                                                                    },
                                                                ),
                                                            );
                                                        },
                                                    );
                                                    if has_home {
                                                        let ks = k_saved.clone();
                                                        let s_a = Rc::clone(&s1);
                                                        DeChip(
                                                            String::from("Saved"),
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
                                                            String::from("Temporary"),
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
                                                    } else {
                                                        Text(
                                                            String::from("Temporary only"),
                                                            Modifier::empty(),
                                                            de_txt(text_muted, 11.0),
                                                        );
                                                    }
                                                    let scfg = Rc::clone(&s_cfg);
                                                    DeBtn(
                                                        String::from("Configure"),
                                                        Color::from_rgb_u8(28, 42, 66),
                                                        accent_cyan,
                                                        move || {
                                                            scfg.borrow_mut().actions.push(
                                                                UiAction::OpenContainerEditor(Some(idx)),
                                                            );
                                                        },
                                                    );
                                                },
                                            );
                                        },
                                    );
                                }
                            }

                            // Discovered /cranos/*.img container images for one-click adding
                            Text(
                                format!(
                                    "Installed Container Images (/cranos/*.img: {})",
                                    stor_s.discovered_images.len()
                                ),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            if stor_s.discovered_images.is_empty() {
                                Text(
                                    String::from(
                                        "No container ext4 images found in vol0:/cranos/*.img.",
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for img in &stor_s.discovered_images {
                                    let img_name = img.image.clone();
                                    let img_mb = img.size_mib;
                                    let progs: alloc::vec::Vec<String> = img
                                        .programs
                                        .iter()
                                        .filter(|p| {
                                            !cranos_runtime::app_model::is_demo_or_combo_program(p)
                                        })
                                        .cloned()
                                        .collect();
                                    let pool_warm = crate::vm_snapshot_host::has_base_snapshot(&img_name);
                                    let has_venus = img.has_venus_core;
                                    let has_audio = img.has_audio;
                                    let has_vfs = img.has_vfs_ro;
                                    let mut caps = Vec::new();
                                    if img.has_venus_core {
                                        caps.push("venus");
                                    }
                                    if img.has_home {
                                        caps.push("home");
                                    }
                                    if img.has_audio {
                                        caps.push("audio");
                                    }
                                    if img.has_vfs_ro {
                                        caps.push("vfs-ro");
                                    }
                                    let cap_str = if caps.is_empty() {
                                        String::from("basic")
                                    } else {
                                        caps.join(", ")
                                    };
                                    let sh_img = Rc::clone(&sh_s);
                                    Row(
                                        Modifier::empty().fill_max_width(),
                                        RowSpec::default()
                                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                            .vertical_alignment(VerticalAlignment::CenterVertically),
                                        move || {
                                            Text(
                                                format!(
                                                    "{}.img  ({} MiB | {} | Base Pool: {})",
                                                    img_name,
                                                    img_mb,
                                                    cap_str,
                                                    if pool_warm { "Warm" } else { "Cold" }
                                                ),
                                                Modifier::empty(),
                                                de_txt(
                                                    if pool_warm { accent_green } else { text_primary },
                                                    11.5,
                                                ),
                                            );
                                            let iname = img_name.clone();
                                            let plist = progs.clone();
                                            let sim = Rc::clone(&sh_img);
                                            Row(
                                                Modifier::empty(),
                                                RowSpec::default()
                                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                                move || {
                                                    let sw = Rc::clone(&sim);
                                                    let iw = iname.clone();
                                                    DeBtn(
                                                        String::from(if pool_warm {
                                                            "Re-warm Pool"
                                                        } else {
                                                            "Warm Base Pool"
                                                        }),
                                                        Color::from_rgb_u8(20, 66, 52),
                                                        accent_green,
                                                        move || {
                                                            sw.borrow_mut().actions.push(
                                                                UiAction::WarmBaseContainer(iw.clone()),
                                                            );
                                                        },
                                                    );
                                                    for prog in &plist {
                                                        let sp = Rc::clone(&sim);
                                                        let i_c = iname.clone();
                                                        let p_c = prog.clone();
                                                        DeBtn(
                                                            format!("+ Add {prog}"),
                                                            Color::from_rgb_u8(20, 56, 82),
                                                            accent_cyan,
                                                            move || {
                                                                sp.borrow_mut().actions.push(
                                                                    UiAction::StartAddContainer {
                                                                        image: i_c.clone(),
                                                                        program: p_c.clone(),
                                                                        has_venus,
                                                                        has_audio,
                                                                        has_vfs_ro: has_vfs,
                                                                    },
                                                                );
                                                            },
                                                        );
                                                    }
                                                },
                                            );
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

                            let stale_boot: alloc::vec::Vec<String> = cfg_s
                                .boot_apps
                                .iter()
                                .filter_map(|app| match app {
                                    BootApp::Container(k)
                                        if !catalog.iter().any(|e| container_key(e) == *k) =>
                                    {
                                        Some(k.clone())
                                    }
                                    _ => None,
                                })
                                .collect();
                            if !stale_boot.is_empty() {
                                Text(
                                    format!(
                                        "Boot-on-Start Entries for Unloaded Containers ({})",
                                        stale_boot.len()
                                    ),
                                    Modifier::empty(),
                                    de_txt(accent_amber, 12.5),
                                );
                                for pkey in stale_boot {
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
                                                format!("{}  (boot on start)", pkey),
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
                                                            ConfigChange::SetBootOnStart {
                                                                app: BootApp::Container(kc.clone()),
                                                                enabled: false,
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
                SystemTab::Audio => {
                    let aud = audio.clone();
                    let sh_a = Rc::clone(&shared);
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                        move || {
                            Text(
                                String::from("CranOS Unified Audio Subsystem"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 14.0),
                            );
                            Text(
                                format!(
                                    "Intel HDA: {}  |  CranVR Headset: {}  |  Active Route: {}{}",
                                    if aud.hda_ready { &aud.hda_summary } else { "unavailable" },
                                    if aud.headset_connected { "connected" } else { "disconnected" },
                                    if aud.speakers_active { "Speakers " } else { "" },
                                    if aud.headset_active { "Headset" } else if !aud.speakers_active { "Silent" } else { "" },
                                ),
                                Modifier::empty(),
                                de_txt(text_muted, 11.5),
                            );

                            // Output Sink selector
                            let s_sink = Rc::clone(&sh_a);
                            let cur_cfg = aud.cfg;
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from("Output Sink:"),
                                        Modifier::empty(),
                                        de_txt(text_primary, 12.0),
                                    );
                                    for sink in [
                                        OutputSink::Auto,
                                        OutputSink::Speakers,
                                        OutputSink::Headset,
                                        OutputSink::Both,
                                    ] {
                                        let sc = Rc::clone(&s_sink);
                                        DeChip(
                                            String::from(sink.label()),
                                            cur_cfg.output_sink == sink,
                                            accent_cyan,
                                            move || {
                                                let mut next = cur_cfg;
                                                next.output_sink = sink;
                                                next.muted = false;
                                                sc.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SetAudioConfig(next));
                                            },
                                        );
                                    }
                                },
                            );

                            // Master Volume + Mute + Test Chime
                            let s_vol = Rc::clone(&sh_a);
                            let cur_cfg = aud.cfg;
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        format!(
                                            "Master Volume: {}%{}",
                                            cur_cfg.volume_pct,
                                            if cur_cfg.muted { " (Muted)" } else { "" }
                                        ),
                                        Modifier::empty(),
                                        de_txt(text_primary, 12.0),
                                    );
                                    let sm = Rc::clone(&s_vol);
                                    DeChip(
                                        String::from(if cur_cfg.muted { "Unmute" } else { "Mute" }),
                                        cur_cfg.muted,
                                        accent_amber,
                                        move || {
                                            let mut next = cur_cfg;
                                            next.muted = !next.muted;
                                            sm.borrow_mut()
                                                .actions
                                                .push(UiAction::SetAudioConfig(next));
                                        },
                                    );
                                    for pct in [0u8, 25, 50, 75, 100] {
                                        let sv = Rc::clone(&s_vol);
                                        DeChip(
                                            format!("{pct}%"),
                                            !cur_cfg.muted && cur_cfg.volume_pct == pct,
                                            accent_green,
                                            move || {
                                                let mut next = cur_cfg;
                                                next.volume_pct = pct;
                                                next.muted = pct == 0;
                                                sv.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SetAudioConfig(next));
                                            },
                                        );
                                    }
                                    let st = Rc::clone(&s_vol);
                                    DeBtn(
                                        String::from("Test Chime"),
                                        Color::from_rgb_u8(20, 48, 72),
                                        accent_cyan,
                                        move || {
                                            st.borrow_mut()
                                                .actions
                                                .push(UiAction::PlayAudioTestChime);
                                        },
                                    );
                                },
                            );

                            // Microphone controls
                            let s_mic = Rc::clone(&sh_a);
                            let cur_cfg = aud.cfg;
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from("Microphone:"),
                                        Modifier::empty(),
                                        de_txt(text_primary, 12.0),
                                    );
                                    let sm = Rc::clone(&s_mic);
                                    DeChip(
                                        String::from(if cur_cfg.mic_enabled {
                                            "Mic On"
                                        } else {
                                            "Mic Muted"
                                        }),
                                        cur_cfg.mic_enabled,
                                        if cur_cfg.mic_enabled {
                                            accent_green
                                        } else {
                                            accent_amber
                                        },
                                        move || {
                                            let mut next = cur_cfg;
                                            next.mic_enabled = !next.mic_enabled;
                                            sm.borrow_mut()
                                                .actions
                                                .push(UiAction::SetAudioConfig(next));
                                        },
                                    );
                                    for src in [MicSource::Auto, MicSource::Headset, MicSource::Off]
                                    {
                                        let ss = Rc::clone(&s_mic);
                                        DeChip(
                                            String::from(src.label()),
                                            cur_cfg.mic_source == src,
                                            accent_cyan,
                                            move || {
                                                let mut next = cur_cfg;
                                                next.mic_source = src;
                                                if src != MicSource::Off {
                                                    next.mic_enabled = true;
                                                }
                                                ss.borrow_mut()
                                                    .actions
                                                    .push(UiAction::SetAudioConfig(next));
                                            },
                                        );
                                    }
                                },
                            );

                            Text(
                                format!(
                                    "Output Peak: {}%  |  Mic Peak: {}% ({} packets, {} B buffered)  |  Underruns: {}",
                                    aud.out_peak_pct,
                                    aud.mic_peak_pct,
                                    aud.mic_packets,
                                    aud.mic_buffered_bytes,
                                    aud.underruns,
                                ),
                                Modifier::empty(),
                                de_txt(text_muted, 11.5),
                            );

                            Text(
                                format!("Active Mixed Streams ({}):", aud.active_streams.len()),
                                Modifier::empty(),
                                de_txt(text_primary, 12.0),
                            );
                            if aud.active_streams.is_empty() {
                                Text(
                                    String::from(
                                        "No active playback streams. Native apps, Linux containers, and VR games mix automatically into this hub.",
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.0),
                                );
                            } else {
                                for s in &aud.active_streams {
                                    Text(
                                        format!(
                                            "  • {} #{} — gain {}%{} ({} frames queued)",
                                            s.kind,
                                            s.id,
                                            s.gain_pct,
                                            if s.muted { " [muted]" } else { "" },
                                            s.queued_frames
                                        ),
                                        Modifier::empty(),
                                        de_txt(text_primary, 11.5),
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
                                if let Some(notice_text) =
                                    wui.notice.display_text(winfo.as_live_status())
                                {
                                    Text(
                                        notice_text,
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
                            }
                        },
                    );
                }
                SystemTab::Installer => {
                    let sh_i = Rc::clone(&shared);
                    let q_text = installer_query.clone();
                    let inst = Rc::clone(&installer);
                    let q_focused = active_input == InputTarget::InstallerQuery;
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(8.0)),
                        move || {
                            Text(
                                String::from("Install Arch Linux & AUR Applications as Isolated Containers"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 13.0),
                            );
                            Text(
                                String::from(
                                    "Search official Arch repos and AUR directly from CranOS. Install into a new isolated container or choose any existing container.",
                                ),
                                Modifier::empty(),
                                de_txt(text_muted, 11.0),
                            );
                            let s_bar = Rc::clone(&sh_i);
                            let q_disp = q_text.clone();
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    let s_in = Rc::clone(&s_bar);
                                    let q_show = if q_disp.is_empty() {
                                        String::from("Search Arch & AUR (e.g. keepassxc, firefox, gimp)...")
                                    } else if q_focused {
                                        format!("{q_disp}|")
                                    } else {
                                        q_disp.clone()
                                    };
                                    let q_col = if q_disp.is_empty() { text_muted } else { text_primary };
                                    Button(
                                        Modifier::empty()
                                            .weight(1.0)
                                            .background(Color::from_rgb_u8(10, 16, 28))
                                            .rounded_corners(6.0)
                                            .border(
                                                1.0,
                                                if q_focused {
                                                    accent_cyan
                                                } else {
                                                    Color::from_rgb_u8(44, 62, 92)
                                                },
                                                RoundedCornerShape::uniform(6.0),
                                            )
                                            .padding_symmetric(10.0, 6.0),
                                        ButtonSpec::default(),
                                        move || {
                                            let mut sh = s_in.borrow_mut();
                                            sh.desktop.active_input = InputTarget::InstallerQuery;
                                            sh.notify();
                                        },
                                        move || {
                                            Text(q_show.clone(), Modifier::empty(), de_txt(q_col, 12.0));
                                        },
                                    );
                                    let s_go = Rc::clone(&s_bar);
                                    DeBtn(
                                        String::from("Search"),
                                        Color::from_rgb_u8(16, 68, 92),
                                        accent_cyan,
                                        move || {
                                            s_go.borrow_mut().actions.push(UiAction::InstallerSearch);
                                        },
                                    );
                                },
                            );
                            let s_qp = Rc::clone(&sh_i);
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(6.0)),
                                move || {
                                    for quick in ["keepassxc", "firefox", "vlc", "gimp", "obsidian"] {
                                        let sq = Rc::clone(&s_qp);
                                        let qname = String::from(quick);
                                        DeChip(String::from(quick), false, accent_cyan, move || {
                                            let mut sh = sq.borrow_mut();
                                            sh.installer_query = qname.clone();
                                            sh.actions.push(UiAction::InstallerSearch);
                                            sh.notify();
                                        });
                                    }
                                },
                            );
                            if !inst.status.is_empty() {
                                Text(inst.status.clone(), Modifier::empty(), de_txt(accent_green, 11.5));
                            }
                            if let Some(ref err) = inst.error {
                                Text(err.clone(), Modifier::empty(), de_txt(accent_amber, 11.0));
                            }
                            if let Some(ref sel) = inst.selected_pkg {
                                let s_opt = Rc::clone(&sh_i);
                                let sel_name = sel.clone();
                                let target_cid = inst.target_container.clone();
                                // The installer can only add to an image that it built.
                                let mut profiles_inst = crate::app_registry::snapshot().0;
                                profiles_inst.retain(|p| cranos_runtime::linux_app::is_package_image(&p.image));
                                let opt_web = inst.web;
                                let opt_gpu = inst.gpu;
                                let opt_aud = inst.audio;
                                let opt_home = inst.persistent_home;
                                let opt_clip = inst.auto_clipboard;
                                let busy = inst.installing.is_some();
                                Column(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 28, 46))
                                        .rounded_corners(8.0)
                                        .border(
                                            1.0,
                                            accent_cyan.with_alpha(0.55),
                                            RoundedCornerShape::uniform(8.0),
                                        )
                                        .padding(10.0),
                                    ColumnSpec::default()
                                        .vertical_arrangement(LinearArrangement::spaced_by(6.0)),
                                    move || {
                                        Text(
                                            format!("Selected Package: {sel_name}"),
                                            Modifier::empty(),
                                            de_txt(text_primary, 12.5),
                                        );
                                        let s_tgt = Rc::clone(&s_opt);
                                        let t_cur = target_cid.clone();
                                        let profs = profiles_inst.clone();
                                        Row(
                                            Modifier::empty().fill_max_width(),
                                            RowSpec::default()
                                                .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                                .vertical_alignment(VerticalAlignment::CenterVertically),
                                            move || {
                                                Text(
                                                    String::from("Target Container:"),
                                                    Modifier::empty(),
                                                    de_txt(text_muted, 11.0),
                                                );
                                                let sn = Rc::clone(&s_tgt);
                                                DeChip(
                                                    String::from("New isolated container"),
                                                    t_cur.is_none(),
                                                    accent_cyan,
                                                    move || {
                                                        sn.borrow_mut().actions.push(
                                                            UiAction::InstallerSetTargetContainer(None),
                                                        );
                                                    },
                                                );
                                                for prof in profs.iter().take(4) {
                                                    let sp = Rc::clone(&s_tgt);
                                                    let pid = prof.id.clone();
                                                    let active = t_cur.as_deref() == Some(pid.as_str());
                                                    DeChip(
                                                        prof.label.clone(),
                                                        active,
                                                        accent_green,
                                                        move || {
                                                            sp.borrow_mut().actions.push(
                                                                UiAction::InstallerSetTargetContainer(
                                                                    Some(pid.clone()),
                                                                ),
                                                            );
                                                        },
                                                    );
                                                }
                                            },
                                        );
                                        let joined = target_cid
                                            .as_ref()
                                            .and_then(|id| profiles_inst.iter().find(|p| p.id == *id));
                                        let joins = joined.is_some();
                                        if let Some(target) = joined {
                                            Text(
                                                crate::app_installer::target_note(target, &profiles_inst),
                                                Modifier::empty(),
                                                de_txt(text_muted, 11.0),
                                            );
                                        } else {
                                            let s1 = Rc::clone(&s_opt);
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default().horizontal_arrangement(
                                                    LinearArrangement::spaced_by(8.0),
                                                ),
                                                move || {
                                                    let sb = Rc::clone(&s1);
                                                    DeCheckbox(
                                                        String::from("Network"),
                                                        opt_web,
                                                        accent_cyan,
                                                        move || {
                                                            sb.borrow_mut().actions.push(
                                                                UiAction::InstallerToggleOption("web"),
                                                            );
                                                        },
                                                    );
                                                    let sc = Rc::clone(&s1);
                                                    DeCheckbox(
                                                        String::from("GPU"),
                                                        opt_gpu,
                                                        accent_green,
                                                        move || {
                                                            sc.borrow_mut().actions.push(
                                                                UiAction::InstallerToggleOption("gpu"),
                                                            );
                                                        },
                                                    );
                                                    let sd = Rc::clone(&s1);
                                                    DeCheckbox(
                                                        String::from("Audio"),
                                                        opt_aud,
                                                        accent_cyan,
                                                        move || {
                                                            sd.borrow_mut().actions.push(
                                                                UiAction::InstallerToggleOption(
                                                                    "audio",
                                                                ),
                                                            );
                                                        },
                                                    );
                                                },
                                            );
                                        }
                                        let s2 = Rc::clone(&s_opt);
                                        let t_lbl = target_cid.clone();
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
                                                let sl = Rc::clone(&s2);
                                                Row(
                                                    Modifier::empty(),
                                                    RowSpec::default().horizontal_arrangement(
                                                        LinearArrangement::spaced_by(8.0),
                                                    ),
                                                    move || {
                                                        if joins {
                                                            return;
                                                        }
                                                        let sh1 = Rc::clone(&sl);
                                                        DeCheckbox(
                                                            String::from("Persistent Home"),
                                                            opt_home,
                                                            accent_cyan,
                                                            move || {
                                                                sh1.borrow_mut().actions.push(
                                                                    UiAction::InstallerToggleOption(
                                                                        "home",
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                        let sh2 = Rc::clone(&sl);
                                                        DeCheckbox(
                                                            String::from("Auto Clipboard"),
                                                            opt_clip,
                                                            accent_amber,
                                                            move || {
                                                                sh2.borrow_mut().actions.push(
                                                                    UiAction::InstallerToggleOption(
                                                                        "clipboard",
                                                                    ),
                                                                );
                                                            },
                                                        );
                                                    },
                                                );
                                                let si = Rc::clone(&s2);
                                                DeBtn(
                                                    if busy {
                                                        String::from("Installing...")
                                                    } else if t_lbl.is_some() {
                                                        String::from("Install Into Container")
                                                    } else {
                                                        String::from("Install Container")
                                                    },
                                                    Color::from_rgb_u8(16, 78, 52),
                                                    accent_green,
                                                    move || {
                                                        si.borrow_mut()
                                                            .actions
                                                            .push(UiAction::InstallerInstall);
                                                    },
                                                );
                                            },
                                        );
                                    },
                                );
                            }
                            for hit in inst.results.iter().take(12) {
                                let s_row = Rc::clone(&sh_i);
                                let hname = hit.name.clone();
                                let hsrc = hit.source;
                                let hbadge = hit.source.label();
                                let hver = hit.version.clone();
                                let hdesc = hit.description.clone();
                                let is_sel = inst.selected_pkg.as_deref() == Some(hit.name.as_str());
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(if is_sel {
                                            Color::from_rgb_u8(20, 42, 66)
                                        } else {
                                            Color::from_rgb_u8(14, 22, 38)
                                        })
                                        .rounded_corners(6.0)
                                        .padding_symmetric(8.0, 6.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let nm = hname.clone();
                                        let ver = hver.clone();
                                        let desc = hdesc.clone();
                                        Column(
                                            Modifier::empty().weight(1.0),
                                            ColumnSpec::default(),
                                            move || {
                                                Text(
                                                    format!("[{hbadge}] {nm}  {ver}"),
                                                    Modifier::empty(),
                                                    de_txt(
                                                        if hsrc == crate::app_installer::PackageSource::Aur {
                                                            accent_amber
                                                        } else {
                                                            accent_cyan
                                                        },
                                                        12.0,
                                                    ),
                                                );
                                                if !desc.is_empty() {
                                                    Text(desc.clone(), Modifier::empty(), de_txt(text_muted, 10.5));
                                                }
                                            },
                                        );
                                        let s_sel = Rc::clone(&s_row);
                                        let nm_btn = hname.clone();
                                        DeBtn(
                                            if is_sel {
                                                String::from("Selected")
                                            } else {
                                                String::from("Select")
                                            },
                                            Color::from_rgb_u8(24, 38, 60),
                                            if is_sel { accent_green } else { accent_cyan },
                                            move || {
                                                s_sel.borrow_mut().actions.push(
                                                    UiAction::InstallerSelect(nm_btn.clone(), hsrc),
                                                );
                                            },
                                        );
                                    },
                                );
                            }
                        },
                    );
                }
                SystemTab::Displays => {
                    let sh_d = Rc::clone(&shared);
                    let outputs = display_outputs.clone();
                    let vdisps = Rc::clone(&virtual_displays);
                    let cfg_d = cfg.clone();
                    let (gop_w, gop_h) = crate::fb::screen_dims();
                    Column(
                        body_card,
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(10.0)),
                        move || {
                            let sr = Rc::clone(&sh_d);
                            Row(
                                Modifier::empty().fill_max_width(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    Text(
                                        String::from("Connected Hardware & Virtual Displays"),
                                        Modifier::empty(),
                                        de_txt(accent_cyan, 13.0),
                                    );
                                    let s_btns = Rc::clone(&sr);
                                    Row(
                                        Modifier::empty(),
                                        RowSpec::default().horizontal_arrangement(
                                            LinearArrangement::spaced_by(6.0),
                                        ),
                                        move || {
                                            let s_ref = Rc::clone(&s_btns);
                                            DeBtn(
                                                String::from("Refresh Displays"),
                                                Color::from_rgb_u8(24, 34, 52),
                                                accent_cyan,
                                                move || {
                                                    s_ref
                                                        .borrow_mut()
                                                        .actions
                                                        .push(UiAction::RefreshDisplays);
                                                },
                                            );
                                            let s_vr = Rc::clone(&s_btns);
                                            DeBtn(
                                                String::from("Open CranVR"),
                                                Color::from_rgb_u8(16, 78, 52),
                                                accent_green,
                                                move || {
                                                    s_vr.borrow_mut()
                                                        .actions
                                                        .push(UiAction::WinOpen(AppId::CranVr));
                                                },
                                            );
                                        },
                                    );
                                },
                            );

                            Text(
                                String::from("Primary Boot Framebuffer (UEFI GOP)"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            Text(
                                format!(
                                    "GOP-0  |  {}x{}  |  32-bit linear framebuffer  |  Active Desktop",
                                    gop_w, gop_h
                                ),
                                Modifier::empty(),
                                de_txt(text_primary, 12.0),
                            );

                            Text(
                                String::from("Physical GPU Connectors (DRM/KMS)"),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            if let Some(ref inv) = outputs {
                                if inv.items.is_empty() {
                                    Text(
                                        String::from("GPU service reported zero DRM display connectors."),
                                        Modifier::empty(),
                                        de_txt(text_muted, 11.5),
                                    );
                                } else {
                                    Text(
                                        format!(
                                            "{} connector(s) discovered on active render card:",
                                            inv.total
                                        ),
                                        Modifier::empty(),
                                        de_txt(text_muted, 11.5),
                                    );
                                    for conn in &inv.items {
                                        let conn_name = conn.name();
                                        let status_str = match conn.connected {
                                            Some(true) => "Connected",
                                            Some(false) => "Disconnected",
                                            None => "Unknown",
                                        };
                                        let saved_pref = cfg_d.display_pref(&conn_name).cloned();
                                        let mode_str = if let Some(ref m) = conn.current {
                                            format!(
                                                "active {}x{} @ {} Hz (CRTC {})",
                                                m.width,
                                                m.height,
                                                m.hz_rounded(),
                                                conn.crtc
                                            )
                                        } else if let Some(m) = conn.preferred_mode() {
                                            format!(
                                                "preferred {}x{} @ {} Hz ({} modes)",
                                                m.width,
                                                m.height,
                                                m.hz_rounded(),
                                                conn.mode_count
                                            )
                                        } else {
                                            format!("{} mode(s)", conn.mode_count)
                                        };
                                        let color = match conn.connected {
                                            Some(true) => accent_green,
                                            Some(false) => text_muted,
                                            None => accent_amber,
                                        };
                                        Text(
                                            format!(
                                                "{} (id={})  |  {}  |  {}",
                                                conn_name,
                                                conn.id,
                                                status_str,
                                                mode_str
                                            ),
                                            Modifier::empty(),
                                            de_txt(color, 12.0),
                                        );
                                        if conn.connected == Some(true) && !conn.modes.is_empty() {
                                            let active_layout = saved_pref
                                                .as_ref()
                                                .map_or(
                                                    cranos_runtime::system_config::DisplayLayout::Mirror,
                                                    |p| p.layout,
                                                );
                                            let active_w = conn
                                                .current
                                                .as_ref()
                                                .map(|m| m.width)
                                                .or_else(|| saved_pref.as_ref().map(|p| p.width))
                                                .or_else(|| conn.preferred_mode().map(|m| m.width))
                                                .unwrap_or(1920);
                                            let active_h = conn
                                                .current
                                                .as_ref()
                                                .map(|m| m.height)
                                                .or_else(|| saved_pref.as_ref().map(|p| p.height))
                                                .or_else(|| conn.preferred_mode().map(|m| m.height))
                                                .unwrap_or(1080);
                                            let active_mhz = conn
                                                .current
                                                .as_ref()
                                                .map(|m| m.millihz)
                                                .or_else(|| saved_pref.as_ref().map(|p| p.millihz))
                                                .or_else(|| conn.preferred_mode().map(|m| m.millihz))
                                                .unwrap_or(60000);
                                            let modes_slice: Vec<_> =
                                                conn.modes.iter().take(6).cloned().collect();
                                            let s_m = Rc::clone(&sh_d);
                                            let cname_m = conn_name.clone();
                                            Row(
                                                Modifier::empty().fill_max_width(),
                                                RowSpec::default().horizontal_arrangement(
                                                    LinearArrangement::spaced_by(6.0),
                                                ),
                                                move || {
                                                    for m in &modes_slice {
                                                        let sm = Rc::clone(&s_m);
                                                        let nm = cname_m.clone();
                                                        let mw = m.width;
                                                        let mh = m.height;
                                                        let mmhz = m.millihz;
                                                        let is_cur = mw == active_w
                                                            && mh == active_h
                                                            && m.hz_rounded()
                                                                == (active_mhz + 500) / 1000;
                                                        let lbl = if m.is_preferred() {
                                                            format!("{}x{} {}Hz*", mw, mh, m.hz_rounded())
                                                        } else {
                                                            format!("{}x{} {}Hz", mw, mh, m.hz_rounded())
                                                        };
                                                        DeChip(lbl, is_cur, accent_cyan, move || {
                                                            sm.borrow_mut().actions.push(
                                                                UiAction::ApplyDisplayMode {
                                                                    name: nm.clone(),
                                                                    enabled: true,
                                                                    width: mw,
                                                                    height: mh,
                                                                    millihz: mmhz,
                                                                    layout: active_layout,
                                                                },
                                                            );
                                                        });
                                                    }
                                                },
                                            );
                                            if !conn_name.starts_with("eDP-") {
                                                let s_l = Rc::clone(&sh_d);
                                                let cname_l = conn_name.clone();
                                                Row(
                                                    Modifier::empty().fill_max_width(),
                                                    RowSpec::default().horizontal_arrangement(
                                                        LinearArrangement::spaced_by(6.0),
                                                    ),
                                                    move || {
                                                        use cranos_runtime::system_config::DisplayLayout;
                                                        for lay in [
                                                            DisplayLayout::Mirror,
                                                            DisplayLayout::ExtendRight,
                                                            DisplayLayout::ExtendLeft,
                                                            DisplayLayout::Off,
                                                        ] {
                                                            let sl = Rc::clone(&s_l);
                                                            let nm = cname_l.clone();
                                                            let is_cur = active_layout == lay;
                                                            DeChip(
                                                                String::from(lay.label()),
                                                                is_cur,
                                                                if lay == DisplayLayout::Off {
                                                                    accent_rose
                                                                } else {
                                                                    accent_green
                                                                },
                                                                move || {
                                                                    sl.borrow_mut().actions.push(
                                                                        UiAction::ApplyDisplayMode {
                                                                            name: nm.clone(),
                                                                            enabled: lay != DisplayLayout::Off,
                                                                            width: active_w,
                                                                            height: active_h,
                                                                            millihz: active_mhz,
                                                                            layout: lay,
                                                                        },
                                                                    );
                                                                },
                                                            );
                                                        }
                                                    },
                                                );
                                            }
                                        }
                                    }
                                }
                            } else {
                                Text(
                                    String::from(
                                        "GPU service is idle — launch a GPU container or CranVR stream, then click Refresh Displays to enumerate physical HDMI / DisplayPort / eDP outputs.",
                                    ),
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            }

                            Text(
                                format!("Virtual & Headset Displays ({})", vdisps.len()),
                                Modifier::empty(),
                                de_txt(accent_cyan, 12.5),
                            );
                            if vdisps.is_empty() {
                                Text(
                                    if vr_connected {
                                        String::from(
                                            "CranVR headset is connected with no active virtual desktop panels.",
                                        )
                                    } else {
                                        String::from(
                                            "No virtual displays active. Open the standalone CranVR app to pair Quest 3, configure OpenXR Direct / floor height, and manage captures.",
                                        )
                                    },
                                    Modifier::empty(),
                                    de_txt(text_muted, 11.5),
                                );
                            } else {
                                for vd in vdisps.iter() {
                                    Text(
                                        format!(
                                            "{}  |  {}x{} @ {} Hz  |  stream #{} ({})",
                                            vd.label,
                                            vd.width,
                                            vd.height,
                                            vd.fps,
                                            vd.stream_id,
                                            vd.transport
                                        ),
                                        Modifier::empty(),
                                        de_txt(accent_green, 12.0),
                                    );
                                }
                            }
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
