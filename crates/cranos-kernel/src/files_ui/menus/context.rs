use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_item_count_command_into, write_search_index_title_into,
};
use cranos_runtime::file_ops::Way;
use cranos_shell::menu::{Command, MenuItem};

use crate::file_ops;
use crate::files_ui::state::{FilesUiState, Level};
use crate::ui::{UiAction, UiHandle};

use super::commands::{
    ask_empty, duplicate, keep, move_to_trash, new_folder, paste, put_back, select_all,
    start_rename,
};
use super::wiring::{command, with_count, with_reason};

/// The commands of the window. The menus of a click and the menu bar show the same ones.
struct Commands {
    new: Command,
    open: Command,
    rename: Command,
    duplicate: Command,
    trash: Command,
    back: Command,
    empty: Command,
    cut: Command,
    copy: Command,
    paste: Command,
    all: Command,
    /// Why nobody can change the selected items, or copy them.
    items_closed: Option<String>,
    /// Why this folder takes no new item.
    folder_closed: Option<String>,
}

/// Without a selected item the commands for items are gray. The page of a file and the results of
/// a search are no `list`, so all commands except the ones for the disks are gray there.
fn commands(shared: &UiHandle, state: &FilesUiState, list: bool) -> Commands {
    let count = if list {
        state.selection.names().len()
    } else {
        0
    };
    let (some, in_folder) = (count > 0, state.level == Level::Folder);
    // A place that is no disk of the service has no items for a change. The window knows the reason.
    let folder = state.place();
    let mut places = Vec::with_capacity(if folder.is_some() { count } else { 0 });
    if let Some(folder) = folder.as_ref().filter(|_| some) {
        for entry in state.visible() {
            if state.selection.has(&entry.name) {
                places.push(folder.child(&entry.name));
            }
        }
    }
    let reason = |of: fn(&str) -> Option<String>| {
        places
            .first()
            .map_or_else(|| state.closed.clone(), |place| of(place.vol()))
    };
    let (closed, source) = (reason(file_ops::closed), reason(file_ops::closed_source));
    let folder_closed = match &folder {
        Some(folder) => file_ops::closed(folder.vol()).or_else(|| file_ops::refuses_new(folder)),
        None => state.closed.clone(),
    };
    let mut fixed = closed.clone();
    if in_folder {
        fixed = fixed.or_else(|| file_ops::refusal(&places));
    }
    let change = in_folder && some && fixed.is_none();
    let take = in_folder && some && source.is_none();
    let add = list && in_folder && folder_closed.is_none();

    let open = state.open_selected().filter(|_| count == 1);
    let clip = state.clip.as_ref();
    let mut trash = String::with_capacity(28);
    write_item_count_command_into("Move", count, " to Trash", &mut trash);
    let can_empty = list
        && state.level == Level::Trash
        && state.closed.is_none()
        && !state.entries.is_empty();
    Commands {
        new: command(shared, "files:menu:new", "New Folder", new_folder)
            .hint("Ctrl+Shift+N")
            .enabled(add),
        rename: command(shared, "files:menu:rename", "Rename", start_rename)
            .hint("F2")
            .enabled(change && count == 1),
        duplicate: command(
            shared,
            "files:menu:duplicate",
            with_count("Duplicate", count),
            duplicate,
        )
        .hint("Ctrl+D")
        .enabled(take && add),
        trash: command(shared, "files:menu:trash", trash, move_to_trash)
            .hint("Del")
            .enabled(change),
        back: command(
            shared,
            "files:menu:back",
            with_count("Put Back", count),
            put_back,
        )
        .enabled(state.level == Level::Trash && some && closed.is_none()),
        empty: command(shared, "files:menu:empty", "Empty Trash...", ask_empty).enabled(can_empty),
        cut: command(shared, "files:menu:cut", with_count("Cut", count), |s| {
            keep(s, Way::Move)
        })
        .hint("Ctrl+X")
        .enabled(change && take),
        copy: command(shared, "files:menu:copy", with_count("Copy", count), |s| {
            keep(s, Way::Copy)
        })
        .hint("Ctrl+C")
        .enabled(take),
        paste: command(
            shared,
            "files:menu:paste",
            with_count("Paste", clip.map_or(0, |(_, items)| items.len())),
            paste,
        )
        .hint("Ctrl+V")
        .enabled(add && clip.is_some()),
        all: command(shared, "files:menu:all", "Select All", select_all)
            .hint("Ctrl+A")
            .enabled(list),
        open: command(shared, "files:menu:open", "Open", {
            let open = open.clone();
            move |s| s.actions.extend(open.clone())
        })
        .enabled(open.is_some()),
        items_closed: fixed.or(source),
        folder_closed,
    }
}

/// Menu of a click on a row.
pub(in crate::files_ui) fn item_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let c = commands(shared, state, true);
    let mut items = Vec::with_capacity(12);
    if state.selection.names().len() == 1 && state.open_selected().is_some() {
        items.extend([c.open.into(), MenuItem::Separator]);
    }
    match state.level {
        Level::Folder => {
            items.extend([c.rename, c.copy, c.cut, c.duplicate].map(MenuItem::from));
            items.extend([MenuItem::Separator, c.trash.into()]);
            with_reason(items, c.items_closed)
        }
        Level::Trash => {
            items.extend([c.back, c.empty].map(MenuItem::from));
            with_reason(items, c.items_closed)
        }
        Level::InTrash => with_reason(
            items,
            Some("Put back the whole folder from the Trash to change its files.".into()),
        ),
    }
}

/// Commands for the folder, above the settings of the list.
pub(in crate::files_ui) fn space_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let c = commands(shared, state, true);
    let mut items = match state.level {
        Level::Folder => with_reason(vec![c.new.into(), c.paste.into()], c.folder_closed),
        Level::Trash => with_reason(vec![c.empty.into()], state.closed.clone()),
        Level::InTrash => Vec::new(),
    };
    if !items.is_empty() {
        items.push(MenuItem::Separator);
    }
    items.push(c.all.into());
    items.extend(folder_menu(shared, state));
    items
}

/// Menu File of the menu bar.
pub fn file_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let list = !state.reading && state.search.is_none();
    let c = commands(shared, state, list);
    let why = if !list {
        None
    } else if state.selection.names().is_empty() {
        c.folder_closed
    } else {
        c.items_closed
    };
    let mut items = Vec::with_capacity(12);
    items.extend([c.new, c.open, c.rename, c.duplicate].map(MenuItem::from));
    items.push(MenuItem::Separator);
    match state.level {
        Level::Folder => items.push(c.trash.into()),
        Level::Trash | Level::InTrash => items.extend([c.back, c.empty].map(MenuItem::from)),
    }
    let eject = command(shared, "files:menu:eject", "Eject All Disks", |s| {
        s.actions.push(UiAction::StopStorageService)
    });
    items.push(MenuItem::Separator);
    items.push(
        eject
            .enabled(crate::storage_bridge::is_service_ready())
            .into(),
    );
    with_reason(items, why)
}

/// Menu Edit of the menu bar while no text field has the keyboard.
pub fn edit_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let c = commands(shared, state, !state.reading && state.search.is_none());
    [c.cut, c.copy, c.paste, c.all].map(MenuItem::from).into()
}

fn folder_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let index = match crate::search_index::stats() {
        Some(stats) => {
            let mut title = String::with_capacity(32 + stats.root.len());
            write_search_index_title_into(stats.docs, &stats.root, &mut title);
            title
        }
        None => String::from("No Search Index Yet"),
    };
    let mode = |tag: &str, label: &str, mode: &'static str| -> MenuItem {
        command(shared, tag, label, move |s| {
            s.files.search_mode.clear();
            s.files.search_mode.push_str(mode);
            if s.files.search.is_some() {
                s.actions.push(UiAction::FilesQuery);
            }
        })
        .checked(state.search_mode == mode)
        .into()
    };
    vec![
        command(shared, "files:hidden", "Show Hidden Files", |s| {
            s.actions.push(UiAction::FilesToggleHidden)
        })
        .checked(state.show_hidden)
        .into(),
        MenuItem::Separator,
        MenuItem::Title(index),
        command(shared, "files:index", "Index This Folder", |s| {
            let folder = s.files.current_path.clone();
            s.actions.push(UiAction::FilesBuildIndex(folder));
        })
        .into(),
        mode("files:words", "Search for Words", "bm25"),
        mode("files:letters", "Search for a Part of a Word", "substr"),
    ]
}
