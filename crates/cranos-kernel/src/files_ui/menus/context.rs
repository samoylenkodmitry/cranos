use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_item_count_command_into, write_search_index_title_into,
};
use cranos_runtime::file_ops::Way;
use cranos_shell::menu::MenuItem;

use crate::file_ops;
use crate::files_ui::state::{FilesUiState, Level};
use crate::ui::{UiAction, UiHandle};

use super::commands::{
    ask_empty, duplicate, keep, move_to_trash, new_folder, paste, put_back, select_all,
    start_rename,
};
use super::wiring::{command, with_count, with_reason};

pub(in crate::files_ui) fn item_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let count = state.selection.names().len();
    // A place that is no disk of the service has no items for a change. The window knows the reason.
    let folder = state.place();
    let mut places = Vec::with_capacity(if folder.is_some() { count } else { 0 });
    if let Some(ref folder) = folder {
        for entry in state.visible() {
            if state.selection.has(&entry.name) {
                places.push(folder.child(&entry.name));
            }
        }
    }
    let closed = places.first().map_or_else(
        || state.closed.clone(),
        |place| file_ops::closed(place.vol()),
    );
    let mut items = Vec::with_capacity(12);
    if let Some(open) = state.open_selected().filter(|_| count == 1) {
        items.push(
            command(shared, "files:menu:open", "Open", move |s| {
                s.actions.push(open.clone())
            })
            .into(),
        );
        items.push(MenuItem::Separator);
    }
    match state.level {
        Level::Folder => {
            let closed_here_none =
                closed.is_none() && folder.as_ref().and_then(file_ops::refuses_new).is_none();
            let why = closed.or_else(|| file_ops::refusal(&places));
            items.push(
                command(shared, "files:menu:rename", "Rename", start_rename)
                    .hint("F2")
                    .enabled(why.is_none() && count == 1)
                    .into(),
            );
            let source = places.first().map_or_else(
                || state.closed.clone(),
                |place| file_ops::closed_source(place.vol()),
            );
            let copy = command(shared, "files:menu:copy", with_count("Copy", count), |s| {
                keep(s, Way::Copy)
            });
            items.push(copy.hint("Ctrl+C").enabled(source.is_none()).into());
            let cut = command(shared, "files:menu:cut", with_count("Cut", count), |s| {
                keep(s, Way::Move)
            });
            items.push(
                cut.hint("Ctrl+X")
                    .enabled(why.is_none() && source.is_none())
                    .into(),
            );
            let double = command(
                shared,
                "files:menu:duplicate",
                with_count("Duplicate", count),
                duplicate,
            );
            items.push(
                double
                    .hint("Ctrl+D")
                    .enabled(closed_here_none && source.is_none())
                    .into(),
            );
            items.push(MenuItem::Separator);
            let mut label = String::with_capacity(28);
            write_item_count_command_into("Move", count, " to Trash", &mut label);
            items.push(
                command(shared, "files:menu:trash", label, move_to_trash)
                    .hint("Del")
                    .enabled(why.is_none())
                    .into(),
            );
            with_reason(items, why.or(source))
        }
        Level::Trash => {
            let label = with_count("Put Back", count);
            items.push(
                command(shared, "files:menu:back", label, put_back)
                    .enabled(closed.is_none())
                    .into(),
            );
            items.push(empty_command(shared, closed.is_none()));
            with_reason(items, closed)
        }
        Level::InTrash => with_reason(
            items,
            Some("Put back the whole folder from the Trash to change its files.".into()),
        ),
    }
}

fn empty_command(shared: &UiHandle, enabled: bool) -> MenuItem {
    command(shared, "files:menu:empty", "Empty Trash...", ask_empty)
        .enabled(enabled)
        .into()
}

pub(in crate::files_ui) fn space_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let mut items = Vec::with_capacity(12);
    match state.level {
        Level::Folder => {
            let folder = state.place();
            let why = match &folder {
                Some(folder) => {
                    file_ops::closed(folder.vol()).or_else(|| file_ops::refuses_new(folder))
                }
                None => state.closed.clone(),
            };
            let new = command(shared, "files:menu:new", "New Folder", new_folder)
                .hint("Ctrl+Shift+N")
                .enabled(why.is_none());
            let clip = state.clip.as_ref();
            let label = with_count("Paste", clip.map_or(0, |(_, items)| items.len()));
            let paste = command(shared, "files:menu:paste", label, paste)
                .hint("Ctrl+V")
                .enabled(why.is_none() && clip.is_some());
            items.push(new.into());
            items.push(paste.into());
            items = with_reason(items, why);
        }
        Level::Trash => {
            items.push(empty_command(
                shared,
                state.closed.is_none() && !state.entries.is_empty(),
            ));
            items = with_reason(items, state.closed.clone());
        }
        Level::InTrash => {}
    }
    if !items.is_empty() {
        items.push(MenuItem::Separator);
    }
    items.push(
        command(shared, "files:menu:all", "Select All", select_all)
            .hint("Ctrl+A")
            .into(),
    );
    items.extend(folder_menu(shared, state));
    items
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
