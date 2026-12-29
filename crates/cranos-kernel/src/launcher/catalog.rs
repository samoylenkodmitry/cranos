use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::write_container_launcher_detail_into;
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::Action;
use cranos_shell::icons::AppIcon;
use cranos_shell::launcher::LaunchItem;

use crate::desktop::{AppId, SYSTEM_APPS, TOOL_APPS};
use crate::shell_ui::{Shared, act, app_icon, named_programs, open_settings, program_icon};
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiShared};

const APPLICATIONS: &str = "Applications";
const SYSTEM: &str = "CranOS";
pub(super) const INSTALLER: &str = "launcher:installer";

const fn builtin_launcher_tag(id: AppId) -> &'static str {
    match id {
        AppId::Guest => "launcher:containers",
        AppId::Files => "launcher:app:files",
        AppId::Chat => "launcher:app:chat",
        AppId::Models => "launcher:app:models",
        AppId::Triage => "launcher:app:system",
        AppId::Terminal => "launcher:app:term",
        AppId::Editor => "launcher:app:code",
        AppId::Kiwix => "launcher:app:kiwix",
        AppId::Web => "launcher:app:web",
        AppId::ComposeApp => "launcher:app:apps",
        AppId::CranVr => "launcher:app:cranvr",
    }
}

pub(super) fn matches_builtin_tag(id: AppId, tag: &str) -> bool {
    tag.strip_prefix("launcher:app:") == Some(id.dock_label_lower())
}

const fn settings_launcher_tag(tab: SystemTab) -> &'static str {
    match tab {
        SystemTab::General => "launcher:settings:general",
        SystemTab::Appearance => "launcher:settings:appearance",
        SystemTab::Apps => "launcher:settings:applications",
        SystemTab::Storage => "launcher:settings:containers & storage",
        SystemTab::Keyboard => "launcher:settings:keyboard",
        SystemTab::Shortcuts => "launcher:settings:keyboard shortcuts",
        SystemTab::Installer => "launcher:settings:app installer",
        SystemTab::Audio => "launcher:settings:sound",
        SystemTab::Network => "launcher:settings:network",
        SystemTab::Displays => "launcher:settings:displays",
        SystemTab::LockScreen => "launcher:settings:lock screen",
        SystemTab::Triage => "launcher:settings:diagnostics",
    }
}

fn builtin(shared: &Shared, open_mask: u16, id: AppId) -> LaunchItem {
    let words = match id {
        AppId::Guest => "linux container virtual machine",
        AppId::Files => "folder disk documents search",
        AppId::Chat => "assistant llm ask",
        AppId::Models => "models gpu gguf llm ai artificial intelligence",
        AppId::Triage => "preferences system triage configuration",
        AppId::Terminal => "shell console command",
        AppId::Editor => "text code editor script assembly programming",
        AppId::Kiwix => "kiwix wikipedia zim library offline",
        AppId::Web => "web reader browser internet",
        AppId::ComposeApp => "cranscript compose studio cranpose apps",
        AppId::CranVr => "quest headset virtual reality",
    };
    LaunchItem {
        tag: String::from(builtin_launcher_tag(id)),
        name: String::from(id.name()),
        detail: String::from("CranOS app"),
        icon: app_icon(id),
        running: (open_mask & (1u16 << (id as u8))) != 0,
        section: Some(SYSTEM),
        words,
        open: Action::new(act(shared, UiAction::open(id))),
    }
}

// Applications, built-in apps and, when searching, the pages of System Settings.
// Returns `(items, sectioned_len)` so grid height can be computed without rescanning.
pub(super) fn all_items(
    shared: &Shared,
    s: &UiShared,
    include_settings: bool,
) -> (Vec<LaunchItem>, usize) {
    let pinned = named_programs(|entry| entry.pinned);
    let catalog = crate::live_window::catalog();
    let settings_cap = if include_settings { 12 } else { 0 };
    let mut items = Vec::with_capacity(pinned.len() + catalog.len() + 13 + settings_cap);
    for (entry, name) in pinned {
        let mut tag = String::with_capacity(28);
        write_prefixed_u64_into(&mut tag, "launcher:run:", entry.status.handle);
        items.push(LaunchItem {
            tag,
            icon: program_icon(&entry),
            detail: String::from(entry.kind),
            running: entry.status.run.is_some(),
            section: Some(APPLICATIONS),
            words: "",
            open: Action::new(act(shared, UiAction::OpenApplication(entry.status.handle))),
            name,
        });
    }
    for (index, entry) in catalog.iter().enumerate() {
        if cranos_runtime::app_model::is_own_tool(entry.program()) {
            continue;
        }
        let running = crate::live_window::is_program_running(index);
        let saved = entry.has_persistent_home() && !crate::system_config::default_temporary(entry);
        let gpu = match entry.render {
            Some(cranos_runtime::render::Backend::Venus) => "Venus GPU",
            Some(cranos_runtime::render::Backend::DirectGpu) => "Direct GPU",
            Some(cranos_runtime::render::Backend::Hardware) => "GPU",
            _ => "CPU",
        };
        let state = match (running, saved) {
            (true, _) => "Running",
            (false, true) => "Saved",
            (false, false) => "Temporary",
        };
        let mut tag = String::with_capacity(28);
        write_prefixed_u64_into(&mut tag, "launcher:container:", index as u64);
        let mut detail = String::with_capacity(13 + gpu.len() + state.len());
        write_container_launcher_detail_into(&mut detail, gpu, state);
        items.push(LaunchItem {
            tag,
            name: entry.label.clone(),
            detail,
            icon: crate::program_icons::icon(Some(index), &entry.label),
            running,
            section: Some(APPLICATIONS),
            words: "linux",
            open: Action::new(act(shared, UiAction::OpenOrResumeContainer(index))),
        });
    }
    items.push(LaunchItem {
        tag: INSTALLER.into(),
        name: BuiltinBootApp::Installer.name().into(),
        detail: "Arch and AUR packages".into(),
        icon: AppIcon::Installer,
        running: false,
        section: Some(APPLICATIONS),
        words: "install arch aur package linux software",
        open: Action::new(act(shared, UiAction::OpenAppInstaller)),
    });
    let mut open_mask = 0u16;
    for open in crate::dock_ui::open_apps(&s.desktop) {
        open_mask |= 1u16 << (open as u8);
    }
    for id in SYSTEM_APPS
        .into_iter()
        .chain(TOOL_APPS)
        .chain([AppId::Guest])
    {
        items.push(builtin(shared, open_mask, id));
    }
    let sectioned_len = items.len();
    if include_settings {
        for (tab, words) in [
            (
                SystemTab::General,
                "about computer startup boot performance memory",
            ),
            (
                SystemTab::Appearance,
                "dark light mode theme accent color wallpaper",
            ),
            (SystemTab::Apps, "linux windows programs steam"),
            (SystemTab::Storage, "containers disk share folder"),
            (
                SystemTab::Keyboard,
                "layout language input german french spanish polish russian ukrainian",
            ),
            (SystemTab::Shortcuts, "keyboard hotkey keys"),
            (SystemTab::Audio, "audio volume speaker microphone"),
            (SystemTab::Network, "wifi wlan ethernet internet address"),
            (SystemTab::Displays, "screen monitor resolution"),
            (SystemTab::LockScreen, "password lock security"),
            (SystemTab::Triage, "hardware report diagnostics about"),
        ] {
            items.push(LaunchItem {
                tag: String::from(settings_launcher_tag(tab)),
                name: String::from(tab.name()),
                detail: String::from("System Settings"),
                icon: AppIcon::Settings,
                running: false,
                section: None,
                words,
                open: Action::new(open_settings(shared, tab)),
            });
        }
    }
    (items, sectioned_len)
}

pub(super) fn empty_query_section_counts() -> [usize; 2] {
    let pinned_count = crate::applications::entries()
        .into_iter()
        .filter(|entry| entry.pinned)
        .count();
    let catalog = crate::live_window::catalog();
    let container_count = catalog
        .iter()
        .filter(|entry| !cranos_runtime::app_model::is_own_tool(entry.program()))
        .count();
    let apps_count = pinned_count + container_count + 1;
    let sys_count = SYSTEM_APPS.len() + TOOL_APPS.len() + 1;
    [apps_count, sys_count]
}
