use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_clipboard_kept_status_into;
use cranos_runtime::file_ops::select::Selection;
use cranos_runtime::file_ops::{Change, Clash, Place as DiskPlace, Seen, Way, names};
use cranos_shell::controls::{Action, ButtonKind};

use crate::desktop::InputTarget;
use crate::file_ops;
use crate::files_ui::state::Bar;
use crate::ui::{UiHandle, UiShared};

use super::wiring::edit;

pub(in crate::files_ui) fn new_folder(s: &mut UiShared) {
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

pub(in crate::files_ui) fn start_rename(s: &mut UiShared) {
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

pub(in crate::files_ui) fn move_to_trash(s: &mut UiShared) {
    let items = take_chosen(s);
    if !items.is_empty() {
        s.files.begin(Change::Trash {
            items,
            date: file_ops::date(),
        });
    }
}

pub(in crate::files_ui) fn keep(s: &mut UiShared, way: Way) {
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

pub(in crate::files_ui) fn paste(s: &mut UiShared) {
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

pub(in crate::files_ui) fn duplicate(s: &mut UiShared) {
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

pub(in crate::files_ui) fn answers(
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

pub(in crate::files_ui) fn ask_empty(s: &mut UiShared) {
    s.files.bar = Some(Bar::Delete(s.files.entries.len()));
}

pub(in crate::files_ui) fn select_all(s: &mut UiShared) {
    s.files.change_selection(|selection, rows| {
        *selection = Selection::many(rows.iter().map(|name| String::from(*name)))
    });
    let action = s.files.follow_selection();
    s.actions.extend(action);
}
