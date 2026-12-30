use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_search_hit_place_into;
use cranos_runtime::file_ops::is_unfinished;
use cranos_runtime::file_ops::select::{Pick, Selection};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_files_place_tag_into;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    files_ui_item_kind_name, files_ui_parent_crumb_index,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::files_ui_hidden_count;
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_frame_hotpath::path_matches_entry;
use cranos_shell::controls::Action;
use cranos_shell::files::{Browser, BrowserView, Hit, Item, OnRow, Place, Press, Search, footer};
use cranos_shell::icons::Symbol;
use cranos_shell::menu::MenuItem;
use cranpose::prelude::*;

use crate::desktop::InputTarget;
use crate::sticks;
use crate::ui::{UiAction, UiHandle};
use crate::ui_kit;

use super::super::menus::{act, edit, item_menu, open_menu, space_menu};
use super::super::state::{
    Disks, FilesSearch, FilesUiState, Level, Step, kind_of, last_name, media_of, open_action,
    volumes,
};
use super::panels::{notice, preview};
use super::places::{download_places, steps, trash_place, volume_index_of};

fn browser(
    state: &FilesUiState,
    disks: Disks,
    cursors: Cursors,
    has_model: bool,
    shared: &UiHandle,
) -> Browser {
    let volumes = volumes(disks, sticks::rows());
    let selected_vol_idx = volume_index_of(&volumes, &state.current_path);
    let path: Vec<(String, Action)> = steps(state, selected_vol_idx.map(|i| &volumes[i]))
        .into_iter()
        .map(|(name, full)| (name, act(shared, UiAction::FilesNavigate(full))))
        .collect();
    let place = state.place();
    let downloads = download_places(state, place.as_ref(), shared);
    let in_downloads = downloads.iter().any(|place| place.selected);
    let mut places: Vec<Place> = Vec::with_capacity(volumes.len() + 1);
    for (idx, v) in volumes.into_iter().enumerate() {
        let mut tag = String::with_capacity(12 + v.root.len());
        write_files_place_tag_into(&mut tag, &v.root);
        places.push(Place {
            tag,
            name: v.name,
            symbol: v.symbol,
            selected: state.level == Level::Folder
                && !in_downloads
                && selected_vol_idx == Some(idx),
            open: act(shared, UiAction::FilesNavigate(v.root)),
            eject: v
                .eject
                .map(|vol| edit(shared, move |_| sticks::start_eject(&vol))),
        });
    }
    if let Some(trash) = trash_place(state, place.as_ref(), disks) {
        places.push(Place {
            tag: "files:trash".into(),
            name: "Trash".into(),
            symbol: Symbol::Trash,
            selected: state.level != Level::Folder,
            open: act(shared, UiAction::FilesNavigate(trash.shown())),
            eject: None,
        });
    }

    let empty_sel = state.selection.names().is_empty();
    let mut items: Vec<Item> = Vec::with_capacity(state.entries.len());
    for entry in state.visible() {
        let media = media_of(entry);
        items.push(Item {
            name: entry.name.clone(),
            kind: kind_of(media),
            kind_name: files_ui_item_kind_name(is_unfinished(&entry.name), media.category()),
            bytes: (!entry.is_dir).then_some(entry.size),
            selected: state.selection.has(&entry.name)
                || (empty_sel
                    && path_matches_entry(&state.current_path, &entry.name, &state.selected_path)),
            edit: state
                .rename
                .as_ref()
                .filter(|(name, _)| *name == entry.name)
                .map(|(_, text)| {
                    (
                        text.clone(),
                        cursors.name,
                        ui_kit::type_into(&shared.0, InputTarget::FilesName),
                    )
                }),
        });
    }
    let hidden = files_ui_hidden_count(state.entries.len(), items.len());
    let chosen = state.selection.names().len();
    let matches = match &state.search {
        Some(FilesSearch::Hits(hits)) => Some(hits.len()),
        _ => None,
    };
    let status = if state.status.is_empty() {
        footer(items.len(), hidden, chosen, matches)
    } else {
        state.status.clone()
    };

    let search = state.search.as_ref().map(|search| match search {
        FilesSearch::Hits(hits) => Search::Hits(
            hits.iter()
                .map(|hit| {
                    let mut place = String::with_capacity(hit.path.len() + 12);
                    write_search_hit_place_into(&hit.path, hit.line, &mut place);
                    Hit {
                        name: String::from(last_name(&hit.path)),
                        place,
                        text: hit.snippet.clone(),
                        open: act(shared, UiAction::FilesOpen(hit.path.clone())),
                    }
                })
                .collect(),
        ),
        FilesSearch::NoIndex => Search::NoIndex(edit(shared, |s| {
            let folder = s.files.current_path.clone();
            s.actions.push(UiAction::FilesBuildIndex(folder));
            s.actions.push(UiAction::FilesQuery);
        })),
    });

    let clicked = shared.clone();
    let step = |step: Step| {
        state
            .step_target(step)
            .map(|_| act(shared, UiAction::FilesStep(step)))
    };
    Browser {
        places: vec![("Locations", places), ("Program Downloads", downloads)],
        title: path
            .last()
            .map_or_else(String::new, |(name, _)| name.clone()),
        back: step(Step::Back),
        forward: step(Step::Forward),
        up: files_ui_parent_crumb_index(path.len()).map(|above| path[above].1.clone()),
        query: state.search_query.clone(),
        cursor: cursors.search,
        edit_query: ui_kit::type_into(&shared.0, InputTarget::FilesSearch),
        more: menu_now(shared, space_menu),
        on_space: {
            let shared = shared.clone();
            let menu = menu_now(&shared, space_menu);
            Action::new(move || {
                let action = {
                    let mut s = shared.0.borrow_mut();
                    s.files.finish_name();
                    s.files.selection = Selection::default();
                    s.files.follow_selection()
                };
                shared.0.borrow_mut().actions.extend(action);
                menu.run();
            })
        },
        items: items.into(),
        on_row: OnRow::new(move |name, press| press_row(&clicked, name, press)),
        notice: notice(state, shared),
        preview: preview(state, has_model, shared),
        reading: state.reading,
        stop_reading: edit(shared, |s| s.files.reading = false),
        search,
        stop_search: edit(shared, |s| {
            s.files.search = None;
            s.files.search_query.clear();
            s.files.status.clear();
        }),
        path,
        status,
    }
}

fn menu_now(shared: &UiHandle, items: fn(&UiHandle, &FilesUiState) -> Vec<MenuItem>) -> Action {
    open_menu(shared, move |shared| {
        let borrow = shared.0.borrow();
        items(shared, &borrow.files)
    })
}

fn press_row(shared: &UiHandle, name: &str, press: Press) {
    let mut s = shared.0.borrow_mut();
    let Some((path, is_dir)) = s
        .files
        .visible()
        .find(|entry| entry.name == name)
        .map(|entry| (s.files.path_of(entry), entry.is_dir))
    else {
        return;
    };
    if press == Press::Pick(Pick::One)
        && s.files.rename.as_ref().is_some_and(|(row, _)| row == name)
    {
        return;
    }
    s.files.finish_name();
    s.desktop.active_input = InputTarget::None;
    match press {
        Press::Pick(how) => {
            let second = s.files.second_click(&path, crate::cpu::now_nanos());
            s.files
                .change_selection(|selection, rows| selection.pick(rows, name, how));
            let action = if how == Pick::One && second {
                Some(open_action(path, is_dir))
            } else {
                s.files.follow_selection()
            };
            s.actions.extend(action);
        }
        Press::Menu => {
            if !s.files.selection.has(name) {
                s.files.selection = Selection::one(name);
                let action = s.files.follow_selection();
                s.actions.extend(action);
            }
        }
    }
    s.notify();
    drop(s);
    if press == Press::Menu {
        menu_now(shared, item_menu).run();
    }
}

/// Text cursors of the window. Only the field that gets the keys has one.
#[derive(Clone, Copy, PartialEq)]
pub struct Cursors {
    pub search: Option<TextEdit>,
    pub name: Option<TextEdit>,
}

/// Content of the Files window. `width` is the width of the window.
#[composable]
pub fn FilesView(
    state: FilesUiState,
    disks: Disks,
    cursors: Cursors,
    has_model: bool,
    width: f32,
    preview_scroll: ScrollState,
    shared: UiHandle,
) {
    let list_scroll = rememberLazyListState();
    shared.0.borrow_mut().files_list_scroll = Some(list_scroll);
    BrowserView(
        browser(&state, disks, cursors, has_model, &shared),
        width,
        list_scroll,
        preview_scroll,
    );
}
