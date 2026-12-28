use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_clipboard_kept_status_into, write_item_count_command_into, write_quoted_field_error_into,
    write_search_index_title_into,
};
use cranos_runtime::file_ops::select::Selection;
use cranos_runtime::file_ops::{Change, Clash, Place as DiskPlace, Seen, Way, names};
use cranos_runtime::intent::{IntentResolution, IntentTarget, NativeHandler};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{Action, ButtonKind};
use cranos_shell::menu::{Command, MenuItem};

use crate::desktop::InputTarget;
use crate::file_ops;
use crate::ui::{UiAction, UiHandle, UiShared};
use crate::ui_kit;

use super::state::{Bar, FilesUiState, Level};

pub(super) fn edit(shared: &UiHandle, change: impl Fn(&mut UiShared) + 'static) -> Action {
    Action::new(ui_kit::edit(&shared.0, change))
}

pub(super) fn act(shared: &UiHandle, action: UiAction) -> Action {
    Action::new(ui_kit::act(&shared.0, action))
}

pub(super) fn open_menu(
    shared: &UiHandle,
    items: impl Fn(&UiHandle) -> Vec<MenuItem> + 'static,
) -> Action {
    let shared = shared.clone();
    Action::new(move || ui_kit::open_menu(&shared.0, items(&shared)))
}

fn command(
    shared: &UiHandle,
    tag: &str,
    label: impl Into<String>,
    change: impl Fn(&mut UiShared) + 'static,
) -> Command {
    let run = edit(shared, move |s| {
        s.desktop.close_popovers();
        change(s);
    });
    Command::new(label, move || run.run()).tag(tag)
}

pub(super) fn open_with(
    shared: &UiHandle,
    path: &str,
    found: &IntentResolution,
    has_model: bool,
) -> Vec<MenuItem> {
    let mut items = Vec::with_capacity(found.candidates.len() * 2 + 5);
    items.push(MenuItem::Title(String::from("Open With")));
    let mut tag = String::with_capacity(24);
    for (index, app) in found.candidates.iter().enumerate() {
        let action = UiAction::FilesOpenWith {
            path: String::from(path),
            target: app.target.clone(),
        };
        let usable = has_model || app.target != IntentTarget::Native(NativeHandler::AiChat);
        write_prefixed_u64_into(&mut tag, "files:with:", index as u64);
        items.push(
            command(shared, &tag, app.label.clone(), move |s| {
                s.actions.push(action.clone())
            })
            .enabled(usable)
            .into(),
        );
    }
    items.push(MenuItem::Separator);
    let mut always_title = String::with_capacity(28 + found.media.category().len());
    write_quoted_field_error_into(
        "Always Open ",
        found.media.category(),
        " Files With",
        &mut always_title,
    );
    items.push(MenuItem::Title(always_title));
    let (media, verb) = (found.media, found.verb);
    for (index, app) in found.candidates.iter().enumerate() {
        let action = UiAction::FilesSetDefault {
            media,
            verb,
            target: app.target.clone(),
        };
        write_prefixed_u64_into(&mut tag, "files:always:", index as u64);
        items.push(
            command(shared, &tag, app.label.clone(), move |s| {
                s.actions.push(action.clone())
            })
            .checked(app.is_default)
            .into(),
        );
    }
    if found.is_user_override {
        items.push(MenuItem::Separator);
        items.push(
            command(shared, "files:default", "Use the Standard App", move |s| {
                s.actions.push(UiAction::FilesClearDefault { media, verb });
            })
            .into(),
        );
    }
    items
}

fn with_count(command: &str, count: usize) -> String {
    let mut out = String::with_capacity(command.len() + 16);
    write_item_count_command_into(command, count, "", &mut out);
    out
}

fn with_reason(mut items: Vec<MenuItem>, why: Option<String>) -> Vec<MenuItem> {
    if let Some(why) = why {
        items.push(MenuItem::Separator);
        items.push(MenuItem::Note(why));
    }
    items
}

pub(super) fn item_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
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

pub(super) fn space_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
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

pub(super) fn new_folder(s: &mut UiShared) {
    match s.files.place() {
        Some(folder) => s.files.begin(Change::NewFolder { folder, name: None }),
        None => s.files.bar = s.files.closed.clone().map(Bar::Said),
    }
}

fn take_chosen(s: &mut UiShared) -> Vec<Seen> {
    let items = s.files.chosen();
    if items.is_empty() && !s.files.selection.names().is_empty() {
        s.files.bar = s.files.closed.clone().map(Bar::Said);
    }
    items
}

pub(super) fn start_rename(s: &mut UiShared) {
    let chosen = take_chosen(s);
    let [item] = chosen.as_slice() else { return };
    let why = file_ops::closed(item.place.vol())
        .or_else(|| file_ops::refusal(core::slice::from_ref(&item.place)));
    if let Some(why) = why {
        s.files.bar = Some(Bar::Said(why));
        return;
    }
    let name = item.place.name();
    s.files.rename = Some((name.into(), name.into()));
    s.desktop.active_input = InputTarget::FilesName;
    s.field = (
        InputTarget::FilesName,
        names::selected(name, item.is_dir == Some(true)),
    );
    s.caret_visible = true;
}

pub(super) fn move_to_trash(s: &mut UiShared) {
    let items = take_chosen(s);
    if !items.is_empty() {
        s.files.begin(Change::Trash {
            items,
            date: file_ops::date(),
        });
    }
}

pub(super) fn keep(s: &mut UiShared, way: Way) {
    let items = take_chosen(s);
    let Some(first) = items.first() else { return };
    let mut why = file_ops::closed_source(first.place.vol());
    if way == Way::Move {
        let places: Vec<DiskPlace> = items.iter().map(|item| item.place.clone()).collect();
        why = why
            .or_else(|| file_ops::closed(first.place.vol()))
            .or_else(|| file_ops::refusal(&places));
    }
    if let Some(why) = why {
        s.files.bar = Some(Bar::Said(why));
        return;
    }
    write_clipboard_kept_status_into(items.len(), way == Way::Copy, &mut s.files.status);
    s.files.clip = Some((way, items));
}

pub(super) fn paste(s: &mut UiShared) {
    let Some(to) = s.files.place() else { return };
    let Some((way, items)) = s.files.clip.clone() else {
        return;
    };
    s.files.begin(Change::Transfer {
        items,
        to,
        way,
        clash: None,
        date: file_ops::date(),
    });
}

pub(super) fn duplicate(s: &mut UiShared) {
    let (items, Some(to)) = (take_chosen(s), s.files.place()) else {
        return;
    };
    if !items.is_empty() {
        s.files.begin(Change::Transfer {
            items,
            to,
            way: Way::Copy,
            clash: None,
            date: file_ops::date(),
        });
    }
}

pub(super) fn answers(
    change: &Change,
    shared: &UiHandle,
) -> Vec<(&'static str, String, ButtonKind, Action)> {
    let Change::Transfer { items, .. } = change else {
        return Vec::new();
    };
    let answer = |answer: Clash| {
        let mut change = change.clone();
        if let Change::Transfer { clash, .. } = &mut change {
            *clash = Some(answer);
        }
        edit(shared, move |s| s.files.begin(change.clone()))
    };
    let mut buttons = Vec::with_capacity(4);
    buttons.push((
        "files:cancel",
        "Cancel".into(),
        ButtonKind::Normal,
        edit(shared, |s| s.files.bar = None),
    ));
    // Without the only item nothing is left to do. Cancel does the same.
    if items.len() > 1 {
        buttons.push((
            "files:skip",
            "Skip".into(),
            ButtonKind::Normal,
            answer(Clash::Skip),
        ));
    }
    buttons.push((
        "files:replace",
        "Replace".into(),
        ButtonKind::Normal,
        answer(Clash::Replace),
    ));
    buttons.push((
        "files:both",
        "Keep Both".into(),
        ButtonKind::Primary,
        answer(Clash::KeepBoth),
    ));
    buttons
}

pub(super) fn put_back(s: &mut UiShared) {
    let items = s.files.chosen();
    if !items.is_empty() {
        s.files.begin(Change::PutBack { items });
    }
}

pub(super) fn ask_empty(s: &mut UiShared) {
    s.files.bar = Some(Bar::Delete(s.files.entries.len()));
}

pub(super) fn select_all(s: &mut UiShared) {
    s.files.change_selection(|selection, rows| {
        *selection = Selection::many(rows.iter().map(|name| String::from(*name)))
    });
    let action = s.files.follow_selection();
    s.actions.extend(action);
}

pub(super) fn folder_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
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
