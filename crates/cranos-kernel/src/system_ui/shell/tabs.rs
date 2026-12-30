use super::super::general::{DIAGNOSTICS, INSTALLER, TIME_ZONE, zone_choices};
use crate::desktop::{AppId, InputTarget};
use crate::ui::{UiAction, UiShared};
use crate::ui_kit::{Shared, open_choices};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SystemTab {
    #[default]
    General,
    Appearance,
    Apps,
    Storage,
    Shortcuts,
    Installer,
    Audio,
    Network,
    Displays,
    Keyboard,
    LockScreen,
    Triage,
}

impl SystemTab {
    /// Name of the page in System Settings and in the launcher.
    pub const fn name(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Appearance => "Appearance",
            Self::Apps => "Applications",
            Self::Storage => "Containers & Storage",
            Self::Keyboard => "Keyboard",
            Self::Shortcuts => "Keyboard Shortcuts",
            Self::Installer => "App Installer",
            Self::Audio => "Sound",
            Self::Network => "Network",
            Self::Displays => "Displays",
            Self::LockScreen => "Lock Screen",
            Self::Triage => "Diagnostics",
        }
    }

    /// Sidebar control tag of this page.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::General => "settings:general",
            Self::Appearance => "settings:appearance",
            Self::Apps => "settings:apps",
            Self::Storage => "settings:storage",
            Self::Keyboard => "settings:keyboard",
            Self::Shortcuts => "settings:shortcuts",
            Self::Installer => "settings:installer",
            Self::Audio => "settings:audio",
            Self::Network => "settings:network",
            Self::Displays => "settings:displays",
            Self::LockScreen => "settings:lock",
            Self::Triage => "settings:triage",
        }
    }
}

/// Shows one page of System Settings and starts the reads that the page needs.
pub fn select_tab(s: &mut UiShared, tab: SystemTab) {
    s.system_tab = tab;
    let page_of_input = match s.desktop.active_input {
        InputTarget::WifiSsid | InputTarget::WifiPassphrase => Some(SystemTab::Network),
        InputTarget::ContainerLabel => Some(SystemTab::Storage),
        InputTarget::InstallerQuery => Some(SystemTab::Installer),
        _ => None,
    };
    if page_of_input.is_some_and(|page| page != tab) {
        s.desktop.active_input = InputTarget::None;
    }
    match tab {
        SystemTab::Storage => s.actions.push(UiAction::RefreshStorage),
        SystemTab::Apps => s.actions.push(UiAction::RefreshApps(false)),
        SystemTab::Displays => s.actions.push(UiAction::RefreshDisplays),
        SystemTab::Triage if s.triage_report.is_empty() => s.actions.push(UiAction::RefreshTriage),
        _ => {}
    }
}

/// Shows the page with a setting and then its choice. `tag` is the tag of its control.
pub fn show_setting(s: &mut UiShared, tag: &'static str) {
    let page = match tag {
        TIME_ZONE => SystemTab::General,
        INSTALLER => SystemTab::Installer,
        DIAGNOSTICS => SystemTab::Triage,
        _ => return,
    };
    select_tab(s, page);
    // A window that opens closes the menus, so the choice comes after it.
    s.actions
        .extend([UiAction::WinOpen(AppId::Triage), UiAction::OpenSetting(tag)]);
}

/// Opens the choice of a setting at the pointer.
pub fn open_choice_of(shared: &Shared, tag: &str) {
    if tag == TIME_ZONE {
        open_choices(shared, zone_choices(shared));
    }
}
