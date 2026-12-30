use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    match_sidebar_volume_for_path_into, write_files_title_into,
};
use cranos_runtime::file_ops::downloads::{DOWNLOADS, Target};
use cranos_runtime::file_ops::{Place as DiskPlace, trash_files};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    files_ui_normalize_crumbs_in_place, write_files_download_tag_into,
};
use cranos_runtime::sticks::is_stick;
use cranos_runtime::ui_frame_hotpath::normalized_path_starts_with_root;
use cranos_shell::files::{Place, crumbs};
use cranos_shell::icons::Symbol;

use crate::sticks;
use crate::ui::{UiAction, UiHandle};

use super::super::menus::{act, edit};
use super::super::state::{Bar, Disks, FilesUiState, Level, Volume, full_path};

pub(super) fn download_places(
    state: &FilesUiState,
    here: Option<&DiskPlace>,
    shared: &UiHandle,
) -> Vec<Place> {
    let mut out = Vec::with_capacity(state.downloads.len());
    for (index, row) in state.downloads.iter().enumerate() {
        let (selected, open) = match &row.target {
            Target::Folder(home) => {
                let folder = home.child(DOWNLOADS);
                (
                    here.is_some_and(|here| folder.holds(here)),
                    act(shared, UiAction::FilesNavigate(folder.shown())),
                )
            }
            Target::Hidden(why) => {
                let why = why.clone();
                (
                    false,
                    edit(shared, move |s| s.files.bar = Some(Bar::Said(why.clone()))),
                )
            }
        };
        let mut tag = String::with_capacity(24);
        write_files_download_tag_into(&mut tag, index);
        out.push(Place {
            tag,
            name: row.label.clone(),
            symbol: Symbol::Download,
            selected,
            open,
            eject: None,
        });
    }
    out
}

pub(super) fn volume_index_of(volumes: &[Volume], path: &str) -> Option<usize> {
    volumes
        .iter()
        .position(|volume| normalized_path_starts_with_root(path, &volume.root, is_stick))
}

pub(super) fn steps(state: &FilesUiState, volume: Option<&Volume>) -> Vec<(String, String)> {
    let (root, name) = volume.map_or(("/", "Files"), |v| (v.root.as_str(), v.name.as_str()));
    let mut steps = crumbs(&full_path(&state.current_path), root);
    files_ui_normalize_crumbs_in_place(&mut steps, name, state.level != Level::Folder);
    steps
}

/// Text in the title bar, like `PHOTOS/pictures`.
pub fn title(state: &FilesUiState, disks: Disks) -> String {
    let sticks = sticks::rows();
    let mut root = String::with_capacity(16);
    let mut name = String::with_capacity(24);
    match_sidebar_volume_for_path_into(
        disks.inside,
        &sticks,
        &state.current_path,
        &mut root,
        &mut name,
    );
    let mut out = String::with_capacity(name.len() + state.current_path.len() + 8);
    write_files_title_into(
        &full_path(&state.current_path),
        &root,
        &name,
        state.level != Level::Folder,
        &mut out,
    );
    out
}

pub(super) fn trash_place(
    state: &FilesUiState,
    here: Option<&DiskPlace>,
    disks: Disks,
) -> Option<DiskPlace> {
    match here {
        Some(here) if state.closed.is_none() || state.level != Level::Folder => {
            Some(trash_files(here.vol()))
        }
        _ => (disks.inside[0] > 0).then(|| trash_files("vol0")),
    }
}
