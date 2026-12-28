use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_services_hotpath::push_guest_tag_into;
use cranos_runtime::dock::catalog_index;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::collect_sorted_guest_indices;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::matches_guest_tag;
use cranos_runtime::system_config::{BootApp, BuiltinBootApp, container_key};

use crate::desktop::{ALL_APPS, AppId, DesktopState};
use crate::live_window::{self, CommonGuest};
use crate::ui::UiAction;

#[derive(Clone, PartialEq)]
pub(super) enum Program {
    Builtin(AppId),
    Installer,
    Linux {
        index: usize,
        key: String,
        label: String,
    },
    Guest(CommonGuest),
}

impl Program {
    pub(super) fn find(
        app: &BootApp,
        catalog: &[cranos_runtime::linux_app::Entry],
    ) -> Option<Self> {
        match app {
            BootApp::Builtin(app) => {
                Some(AppId::from_builtin_boot_app(*app).map_or(Self::Installer, Self::Builtin))
            }
            BootApp::Container(key) => Self::of_entry(catalog, catalog_index(catalog, key)?),
            BootApp::App(_) => None,
        }
    }

    pub(super) fn of_entry(
        catalog: &[cranos_runtime::linux_app::Entry],
        index: usize,
    ) -> Option<Self> {
        let entry = catalog.get(index)?;
        Some(Self::Linux {
            index,
            key: container_key(entry),
            label: entry.label.clone(),
        })
    }

    pub(super) fn app(&self) -> Option<BootApp> {
        match self {
            Self::Builtin(id) => id.to_builtin_boot_app().map(BootApp::Builtin),
            Self::Installer => Some(BootApp::Builtin(BuiltinBootApp::Installer)),
            Self::Linux { key, .. } => Some(BootApp::Container(key.clone())),
            Self::Guest(guest) => {
                let catalog = live_window::catalog();
                Some(BootApp::Container(container_key(
                    catalog.get(guest.entry?)?,
                )))
            }
        }
    }

    fn push_name_into(&self, out: &mut String) {
        match self {
            Self::Builtin(id) => out.push_str(id.dock_label_lower()),
            Self::Installer => out.push_str(BuiltinBootApp::Installer.id()),
            Self::Linux { key, .. } => {
                out.push_str("container:");
                out.push_str(key);
            }
            Self::Guest(guest) => {
                push_guest_tag_into(out, guest.binding.surface, guest.launch.map(u64::from))
            }
        }
    }

    fn name_len_hint(&self) -> usize {
        match self {
            Self::Builtin(id) => id.dock_label_lower().len(),
            Self::Installer => BuiltinBootApp::Installer.id().len(),
            Self::Linux { key, .. } => 10 + key.len(),
            Self::Guest(_) => 32,
        }
    }

    pub(super) fn name(&self) -> String {
        let mut out = String::with_capacity(self.name_len_hint());
        self.push_name_into(&mut out);
        out
    }

    pub(super) fn prefixed_tag(&self, prefix: &str) -> String {
        let mut out = String::with_capacity(prefix.len() + self.name_len_hint());
        out.push_str(prefix);
        self.push_name_into(&mut out);
        out
    }

    pub(super) fn matches_name(&self, name: &str) -> bool {
        match self {
            Self::Builtin(id) => name == id.dock_label_lower(),
            Self::Installer => name == BuiltinBootApp::Installer.id(),
            Self::Linux { key, .. } => name.strip_prefix("container:") == Some(key.as_str()),
            Self::Guest(guest) => matches_guest_tag(name, guest.binding.surface, guest.launch),
        }
    }

    pub(super) fn matches_boot_app(&self, app: &BootApp) -> bool {
        match (self, app) {
            (Self::Builtin(id), BootApp::Builtin(b)) => id.to_builtin_boot_app() == Some(*b),
            (Self::Installer, BootApp::Builtin(BuiltinBootApp::Installer)) => true,
            (Self::Linux { key, .. }, BootApp::Container(other)) => key == other,
            (Self::Guest(guest), BootApp::Container(other)) => {
                let Some(idx) = guest.entry else {
                    return false;
                };
                let catalog = live_window::catalog();
                catalog.get(idx).is_some_and(|e| container_key(e) == *other)
            }
            _ => false,
        }
    }

    pub(super) fn is_entry(&self, entry: usize) -> bool {
        matches!(self, Self::Linux { index, .. } if *index == entry)
    }

    pub(super) fn open(&self) -> UiAction {
        match self {
            Self::Builtin(id) => UiAction::open(*id),
            Self::Installer => UiAction::OpenAppInstaller,
            Self::Linux { index, .. } => UiAction::OpenOrResumeContainer(*index),
            Self::Guest(guest) => UiAction::ShowGuest {
                binding: guest.binding,
                launch: guest.launch,
                dock: false,
            },
        }
    }
}

pub(super) fn kept_programs() -> Vec<Program> {
    let catalog = live_window::catalog();
    let dock = crate::system_config::dock();
    let apps = dock.programs();
    let mut out = Vec::with_capacity(apps.len());
    for app in &apps {
        if let Some(program) = Program::find(app, &catalog) {
            out.push(program);
        }
    }
    out
}

/// Built-in apps with a window on a desktop or in the dock. The common window of the guests counts
/// while it shows the page with all containers. Each guest counts for itself.
pub fn open_apps(d: &DesktopState) -> impl Iterator<Item = AppId> + '_ {
    let guest = live_window::common_window_name().is_some();
    ALL_APPS
        .into_iter()
        .filter(move |&id| d.windows[id.index()].open && !(id == AppId::Guest && guest))
}

pub(super) fn other_apps(
    d: &DesktopState,
    kept: &[Program],
    guests: &[CommonGuest],
) -> Vec<Program> {
    let mut out = Vec::with_capacity(ALL_APPS.len().min(4) + guests.len());
    for id in open_apps(d) {
        let app = Program::Builtin(id);
        if !kept.contains(&app) {
            out.push(app);
        }
    }
    if !guests.is_empty() {
        let is_kept = |entry| kept.iter().any(|program| program.is_entry(entry));
        // A guest keeps its place when another one comes to the front.
        let sorted = collect_sorted_guest_indices(guests.len(), |idx| {
            let guest = &guests[idx];
            (!guest.entry.is_some_and(is_kept)).then_some((guest.binding.surface, guest.launch))
        });
        out.extend(
            sorted
                .iter()
                .map(|&idx| Program::Guest(guests[idx].clone())),
        );
    }
    out
}

/// Names of the kept programs and of the other open programs without windows of their own. The tag
/// of an icon is `dock:` with this name.
pub fn program_names(d: &DesktopState) -> Vec<String> {
    let kept = kept_programs();
    let others = other_apps(d, &kept, &live_window::common_guests());
    let mut out = Vec::with_capacity(kept.len() + others.len());
    for program in kept.iter().chain(&others) {
        out.push(program.name());
    }
    out
}
