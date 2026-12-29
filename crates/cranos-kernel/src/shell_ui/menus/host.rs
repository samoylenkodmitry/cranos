use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_shortcut_modifiers_into;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::ShellMenuPathBuf;
use cranos_shell::menu::{Command, MenuItem};

use super::super::chrome::Shared;
use crate::desktop::DesktopState;

#[derive(Clone, Copy)]
pub(super) enum HostMenu {
    Tray(u64),
    Bar {
        owner: u64,
        index: usize,
        focus: u64,
        revision: u64,
    },
}

impl HostMenu {
    fn invoke(self, shared: &Shared, path: &[usize]) {
        match self {
            Self::Tray(owner) => {
                let _ = cranpose::menu_host::invoke_tray_entry(owner, path);
            }
            Self::Bar {
                owner,
                index,
                focus,
                revision,
            } => {
                let current = shared.borrow().desktop.focus_gen == focus
                    && cranpose::menu_host::revision() == revision;
                if current {
                    let _ = cranpose::menu_host::invoke_menu_bar_entry(owner, index, path);
                }
            }
        }
    }
}

pub(super) fn host_menu(
    shared: &Shared,
    d: &DesktopState,
    owner: u64,
    index: usize,
) -> Vec<MenuItem> {
    let revision = cranpose::menu_host::revision();
    let current = d
        .open_menubar_menu
        .is_some_and(|(.., menu_revision)| menu_revision == revision);
    let menu = cranpose::menu_host::menu_bars()
        .into_iter()
        .find(|b| b.owner == owner)
        .and_then(|b| b.menus.into_iter().nth(index));
    let (true, Some(menu)) = (current, menu) else {
        return Vec::new();
    };
    let target = HostMenu::Bar {
        owner,
        index,
        focus: d.focus_gen,
        revision,
    };
    let mut items = Vec::with_capacity(menu.entries.len());
    let mut path = ShellMenuPathBuf::new();
    host_entries(shared, &menu.entries, &mut path, target, &mut items);
    items
}

pub(super) fn host_entries(
    shared: &Shared,
    entries: &[cranpose::menu_host::MenuEntry],
    path: &mut ShellMenuPathBuf,
    target: HostMenu,
    items: &mut Vec<MenuItem>,
) {
    use cranpose::menu_host::MenuEntry;
    let make_run = |shared: &Shared, path: &ShellMenuPathBuf| {
        let (shared, owned_path) = (Rc::clone(shared), path.to_vec_snapshot());
        move || {
            target.invoke(&shared, &owned_path);
            let mut s = shared.borrow_mut();
            s.desktop.close_popovers();
            s.notify();
        }
    };
    for (index, entry) in entries.iter().enumerate() {
        path.push(index);
        match entry {
            MenuEntry::Separator => items.push(MenuItem::Separator),
            MenuEntry::Item(item) => {
                let run = make_run(shared, path);
                let hint = item.shortcut.map(shortcut_hint).unwrap_or_default();
                let command = Command::new(item.label.clone(), run)
                    .hint(hint)
                    .enabled(item.enabled);
                items.push(command.into());
            }
            MenuEntry::Check(item) => {
                let run = make_run(shared, path);
                let command = Command::new(item.label.clone(), run)
                    .checked(item.checked)
                    .enabled(item.enabled);
                items.push(command.into());
            }
            MenuEntry::Submenu(sub) => {
                items.push(MenuItem::Title(sub.title.clone()));
                host_entries(shared, &sub.entries, path, target, items);
            }
        }
        path.pop();
    }
}

fn shortcut_hint(shortcut: cranpose::menu_host::KeyShortcut) -> String {
    let m = shortcut.modifiers;
    let mut out = String::with_capacity(24);
    write_shortcut_modifiers_into(&mut out, m.ctrl, m.alt, m.shift, m.meta);
    let _ = write!(out, "{:?}", shortcut.key);
    out
}
