use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    write_delete_confirm_into, write_preview_detail_into, write_suffixed_str_into,
    write_work_progress_detail_into,
};
use cranos_runtime::file_ops::Change;
use cranos_runtime::intent::MediaType;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    files_ui_can_preview_selection, files_ui_progress_fraction,
};
use cranos_runtime::ui_frame_hotpath::path_matches_entry;
use cranos_shell::controls::{Action, ButtonKind};
use cranos_shell::files::{Notice, Preview};

use crate::file_ops;
use crate::ui::UiHandle;

use super::super::menus::{act, answers, ask_empty, edit, open_menu, open_with};
use super::super::state::{Bar, FilesUiState, Level, kind_of, last_name, open_action};

pub(super) fn preview(state: &FilesUiState, has_model: bool, shared: &UiHandle) -> Option<Preview> {
    let found = state.intent_resolution.as_ref()?;
    if !files_ui_can_preview_selection(&state.selected_path, state.selection.names().len()) {
        return None;
    }
    let path = state.selected_path.as_str();
    let entry = state
        .entries
        .iter()
        .find(|e| path_matches_entry(&state.current_path, &e.name, path));
    let is_dir = found.media == MediaType::Directory;
    let category = if is_dir {
        "Folder"
    } else {
        found.media.category()
    };
    let mut detail = String::with_capacity(category.len() + 24);
    write_preview_detail_into(
        category,
        entry.filter(|_| !is_dir).map(|e| e.size),
        &mut detail,
    );
    Some(Preview {
        name: String::from(last_name(path)),
        kind: kind_of(found.media),
        detail,
        text: if state.preview_path == path {
            state.preview_text.clone()
        } else {
            String::new()
        },
        app: found
            .candidates
            .iter()
            .find(|c| c.is_default)
            .map_or_else(|| String::from("Choose"), |c| c.label.clone()),
        open: act(shared, open_action(String::from(path), is_dir)),
        other_apps: open_menu(shared, move |shared| {
            let (menu_path, menu_found) = {
                let s = shared.0.borrow();
                let Some(found) = s.files.intent_resolution.clone() else {
                    return Vec::new();
                };
                (s.files.selected_path.clone(), found)
            };
            open_with(shared, &menu_path, &menu_found, has_model)
        }),
    })
}

pub(super) fn notice(state: &FilesUiState, shared: &UiHandle) -> Option<Notice> {
    let dismiss = || edit(shared, |s| s.files.bar = None);
    if let Some(work) = &state.work {
        let progress = &work.progress;
        let mut detail = String::with_capacity(40 + progress.name.len());
        write_work_progress_detail_into(
            progress.bytes,
            progress.all,
            progress.done,
            &progress.name,
            &mut detail,
        );
        return Some(Notice {
            text: work.doing.into(),
            detail,
            part: files_ui_progress_fraction(progress.bytes, progress.all),
            buttons: vec![(
                "files:stop",
                "Stop".into(),
                ButtonKind::Normal,
                Action::new(file_ops::stop),
            )],
        });
    }
    match &state.bar {
        Some(Bar::Delete(count)) => {
            state.place()?;
            let empty = edit(shared, |s| {
                if let Some(place) = s.files.place() {
                    let vol = String::from(place.vol());
                    s.files.begin(Change::EmptyTrash { vol });
                }
            });
            let mut text = String::with_capacity(64);
            write_delete_confirm_into(*count, &mut text);
            Some(Notice {
                text,
                detail: String::new(),
                part: None,
                buttons: vec![
                    ("files:keep", "Cancel".into(), ButtonKind::Normal, dismiss()),
                    (
                        "files:delete",
                        "Delete".into(),
                        ButtonKind::Destructive,
                        empty,
                    ),
                ],
            })
        }
        Some(Bar::Taken(change, text)) => {
            let mut line = String::with_capacity(text.len() + 1);
            write_suffixed_str_into(text, ".", &mut line);
            Some(Notice {
                text: line,
                detail: "Replace moves the old item to the Trash.".into(),
                part: None,
                buttons: answers(change, shared),
            })
        }
        Some(Bar::Said(text)) => Some(Notice {
            text: text.clone(),
            detail: String::new(),
            part: None,
            buttons: vec![("files:dismiss", "OK".into(), ButtonKind::Normal, dismiss())],
        }),
        None if state.level == Level::Trash
            && !state.entries.is_empty()
            && state.closed.is_none() =>
        {
            Some(Notice {
                text: "Items stay here until you empty the Trash.".into(),
                detail: String::new(),
                part: None,
                buttons: vec![(
                    "files:empty",
                    "Empty Trash...".into(),
                    ButtonKind::Normal,
                    edit(shared, ask_empty),
                )],
            })
        }
        None => None,
    }
}
