use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::Cell;

use cranos_runtime::gpu_protocol::displays::DisplayInventory;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::ui_value_wraps_below;
use cranos_runtime::system_config::SystemConfig;
use cranos_runtime::text_edit::TextEdit;
use cranos_shell::controls::{
    ButtonKind, GroupRow, PageTitle, PushButton, Separator, Sidebar, SidebarRow, Switch,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{metric, palette, size, space, text};
use cranpose::prelude::*;

use crate::desktop::{AppId, InputTarget};
use crate::net::InterfaceUiSummary;
use crate::system_config::StorageSnapshot;
use crate::ui::{ContainerEditorDraft, SystemSummary, UiAction, UiShared, WifiUiSnapshot};
use crate::ui_kit::{Shared, act, edit, open_choices};
use crate::vr_host::VirtualDisplaySummary;
use crate::wifi::{WifiInterfaceInfo, WifiSavedProfileSummary, WifiScanEntry};

use super::apps::apps_page;
use super::general::{
    DIAGNOSTICS, INSTALLER, TIME_ZONE, appearance_page, general_page, lock_page, zone_choices,
};
use super::hardware::{diagnostics_page, displays_page, network_page, sound_page};
use super::input::{keyboard_page, shortcuts_page};
use super::installer::installer_page;
use super::storage::{container_page, storage_page};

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

#[derive(Clone)]
pub struct SystemViewProps {
    pub tab: SystemTab,
    pub cfg: Rc<SystemConfig>,
    pub storage: Rc<StorageSnapshot>,
    pub container_editor: Option<Rc<ContainerEditorDraft>>,
    pub installer_query: Rc<str>,
    pub installer: Rc<crate::app_installer::InstallerSnapshot>,
    pub report: Rc<str>,
    pub memory: cranos_runtime::memory_check::Report,
    pub has_model: bool,
    pub sys: Rc<SystemSummary>,
    pub power_label: Rc<str>,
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
    /// Field that gets the keys, and its text cursor.
    pub input: (InputTarget, TextEdit),
    pub hotkey_recording_id: Option<Rc<str>>,
}

impl SystemViewProps {
    pub(super) fn cursor_in(&self, field: InputTarget) -> Option<TextEdit> {
        (self.input.0 == field).then_some(self.input.1)
    }
}

pub(super) fn draft(
    shared: &Shared,
    change: impl Fn(&mut ContainerEditorDraft) + 'static,
) -> impl Fn() + 'static {
    edit(shared, move |s| {
        if let Some(draft) = s.container_editor.as_mut() {
            change(draft);
        }
    })
}

#[derive(Default)]
pub(super) struct Rows(Cell<bool>);

impl Rows {
    pub(super) fn next(&self) {
        if self.0.replace(true) {
            Separator(0.0);
        }
    }

    pub(super) fn row(
        &self,
        title: impl Into<String>,
        detail: impl Into<String>,
        trailing: impl Fn() + 'static,
    ) {
        self.next();
        GroupRow(title.into(), detail.into(), trailing);
    }

    pub(super) fn switch(
        &self,
        tag: &str,
        title: &'static str,
        detail: &str,
        on: bool,
        toggle: impl Fn() + 'static,
    ) {
        let (tag, toggle): (Rc<str>, Rc<dyn Fn()>) = (Rc::from(tag), Rc::new(toggle));
        self.row(title, detail, move || {
            let toggle = Rc::clone(&toggle);
            Switch(String::from(&*tag), String::from(title), on, move || {
                toggle()
            });
        });
    }

    pub(super) fn switch_static(
        &self,
        tag: &'static str,
        title: &'static str,
        detail: &str,
        on: bool,
        toggle: impl Fn() + 'static,
    ) {
        let toggle = Rc::new(toggle);
        self.row(title, detail, move || {
            let toggle = Rc::clone(&toggle);
            Switch(String::from(tag), String::from(title), on, move || toggle());
        });
    }

    pub(super) fn value(&self, title: impl Into<String>, value: impl Into<String>) {
        let (title, value) = (title.into(), value.into());
        if ui_value_wraps_below(&title, &value, is_narrow()) {
            return self.row(title, value, || {});
        }
        self.row(title, "", move || {
            Text(
                value.clone(),
                Modifier::empty(),
                text(palette().label_secondary, size::BODY),
            );
        });
    }

    pub(super) fn note(&self, value: impl Into<String>) {
        self.next();
        Text(
            value.into(),
            Modifier::empty()
                .fill_max_width()
                .padding_symmetric(0.0, space::S),
            text(palette().label_secondary, size::CAPTION),
        );
    }

    pub(super) fn warning_note(&self, value: impl Into<String>) {
        self.next();
        Text(
            value.into(),
            Modifier::empty()
                .fill_max_width()
                .padding_symmetric(0.0, space::S),
            text(palette().orange, size::CAPTION),
        );
    }
}

pub(super) fn is_narrow() -> bool {
    crate::fb::screen_dims().0 < 1000
}

pub(super) fn button(
    shared: &Shared,
    tag: impl Into<String>,
    label: &str,
    kind: ButtonKind,
    action: UiAction,
) {
    PushButton(tag.into(), label.into(), kind, true, act(shared, action));
}

const PAGES: [&[(SystemTab, Symbol)]; 3] = [
    &[
        (SystemTab::General, Symbol::Gear),
        (SystemTab::Appearance, Symbol::Moon),
        (SystemTab::Network, Symbol::Globe),
        (SystemTab::Audio, Symbol::Speaker),
        (SystemTab::Displays, Symbol::Display),
        (SystemTab::LockScreen, Symbol::Lock),
    ],
    &[
        (SystemTab::Apps, Symbol::Grid),
        (SystemTab::Installer, Symbol::Download),
        (SystemTab::Storage, Symbol::Drive),
    ],
    &[
        (SystemTab::Keyboard, Symbol::Keyboard),
        (SystemTab::Shortcuts, Symbol::Grid),
        (SystemTab::Triage, Symbol::Pulse),
    ],
];

fn tint(tab: SystemTab) -> Color {
    let p = palette();
    match tab {
        SystemTab::General
        | SystemTab::Storage
        | SystemTab::Keyboard
        | SystemTab::Shortcuts
        | SystemTab::LockScreen => p.gray,
        SystemTab::Network | SystemTab::Installer => p.blue,
        SystemTab::Audio => p.pink,
        SystemTab::Displays => p.teal,
        SystemTab::Appearance => p.orange,
        SystemTab::Apps => p.purple,
        SystemTab::Triage => p.green,
    }
}

/// System Settings: the pages on the left, one page on the right.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn SystemWindowView(props: Rc<SystemViewProps>, scroll: ScrollState, shared: Shared) {
    Row(
        Modifier::empty().fill_max_size(),
        RowSpec::default(),
        move || {
            let (tab, nav) = (props.tab, Rc::clone(&shared));
            Sidebar(metric::SIDEBAR_WIDE_W, move || {
                for (index, pages) in PAGES.iter().enumerate() {
                    if index > 0 {
                        Spacer(Modifier::empty().height(space::M));
                    }
                    for &(page, symbol) in *pages {
                        SidebarRow(
                            String::from(page.tag()),
                            symbol,
                            Some(tint(page)),
                            page.name().into(),
                            page == tab,
                            edit(&nav, move |s| {
                                scroll.scroll_to(0.0);
                                select_tab(s, page);
                            }),
                        );
                    }
                }
            });
            let (props, shared) = (Rc::clone(&props), Rc::clone(&shared));
            Column(
                Modifier::empty()
                    .weight(1.0)
                    .fill_max_height()
                    .vertical_scroll(scroll, false)
                    .padding(space::L),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::XS)),
                move || match props.tab {
                    SystemTab::General => general_page(&props, &shared),
                    SystemTab::Appearance => appearance_page(&props, &shared),
                    SystemTab::Apps => apps_page(&props, &shared),
                    SystemTab::Storage => match &props.container_editor {
                        Some(draft) => container_page(draft, &props, &shared),
                        None => storage_page(&props, &shared),
                    },
                    SystemTab::Keyboard => keyboard_page(&props, &shared),
                    SystemTab::Shortcuts => shortcuts_page(&props, &shared),
                    SystemTab::Installer => installer_page(&props, &shared),
                    SystemTab::Audio => sound_page(&props, &shared),
                    SystemTab::Network => network_page(&props, &shared),
                    SystemTab::Displays => displays_page(&props, &shared),
                    SystemTab::LockScreen => lock_page(&shared),
                    SystemTab::Triage => diagnostics_page(&props, &shared),
                },
            );
        },
    );
}

pub(super) fn title(tab: SystemTab, trailing: impl Fn() + 'static) {
    PageTitle(tab.name().into(), trailing);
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

pub(super) fn hint(label: &str) {
    Text(
        String::from(label),
        Modifier::empty(),
        text(palette().label_secondary, size::CAPTION),
    );
}
