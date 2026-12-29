use alloc::vec::Vec;

use cranos_runtime::system_config::{BootApp, BuiltinBootApp, container_key};
use cranos_shell::launcher::LaunchItem;
use cranos_shell::menu::{Command, MenuItem};

use crate::desktop::{ALL_APPS, AppId};
use crate::shell_ui::{Shared, act};
use crate::ui::UiAction;

use super::catalog::{INSTALLER, matches_builtin_tag};

// Menu of one item: open it, open it in another way, keep it in the dock, open it at startup.
pub(super) fn item_menu(shared: &Shared, tag: &str, items: &[LaunchItem]) -> Vec<MenuItem> {
    let Some(item) = items.iter().find(|item| item.tag == tag) else {
        return Vec::new();
    };
    let open = item.open.clone();
    let mut menu: Vec<MenuItem> = Vec::with_capacity(6);
    menu.push(
        Command::new("Open", move || open.run())
            .tag("item:open")
            .into(),
    );
    let container = tag
        .strip_prefix("launcher:container:")
        .and_then(|index| index.parse::<usize>().ok());
    let boot = if let Some(index) = container {
        let catalog = crate::live_window::catalog();
        let Some(entry) = catalog.get(index) else {
            return menu;
        };
        if entry.has_persistent_home() {
            for (label, tag, temporary) in [
                ("Open Saved Session", "item:saved", false),
                ("Open Temporary Session", "item:temporary", true),
            ] {
                let run = act(shared, UiAction::StartGuest(Some(index), temporary));
                menu.push(Command::new(label, run).tag(tag).into());
            }
        }
        let edit = act(shared, UiAction::OpenContainerEditor(Some(index)));
        menu.push(
            Command::new("Folders and Settings…", edit)
                .tag("item:settings")
                .into(),
        );
        Some(BootApp::Container(container_key(entry)))
    } else if tag == INSTALLER {
        Some(BootApp::Builtin(BuiltinBootApp::Installer))
    } else {
        ALL_APPS
            .into_iter()
            .find(|&id| matches_builtin_tag(id, tag))
            .and_then(AppId::to_builtin_boot_app)
            .map(BootApp::Builtin)
    };
    if let Some(app) = boot {
        menu.extend(crate::dock_ui::program_options(shared, app));
    }
    menu
}
