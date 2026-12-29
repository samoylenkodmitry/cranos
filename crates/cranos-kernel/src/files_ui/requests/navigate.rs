use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::compose_shell_files_hotpath::write_prefixed_str_into;
use cranos_runtime::file_ops::downloads::DOWNLOADS;
use cranos_runtime::file_ops::{Place as DiskPlace, trash_files};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::first_sidebar_volume_root;
use cranos_runtime::sticks::is_stick;
use cranos_runtime::ui_frame_hotpath::path_matches_entry;

use crate::desktop::AppId;
use crate::ext4::FsDirEntry;
use crate::read_later::read_later;
use crate::sticks;
use crate::ui::{UiAction, UiHandle, UiShared};

use super::super::state::{Bar, Step, disks, full_path, is_missing};
use super::async_read::{Found, ask};

async fn open_stick(path: &str) -> Result<(), Bar> {
    match DiskPlace::parse(&full_path(path)) {
        Ok(place) if is_stick(place.vol()) => sticks::open(place.vol()).await.map_err(Bar::Said),
        _ => Ok(()),
    }
}

/// Leaves a stick that is gone or ejected. Its files are not there any more.
pub fn sticks_changed(shared: &UiHandle) {
    let mut s = shared.0.borrow_mut();
    s.notify();
    let rows = sticks::rows();
    let gone = |vol: &str| is_stick(vol) && !rows.iter().any(|row| row.vol == vol);
    if s.files
        .clip
        .as_ref()
        .is_some_and(|(_, items)| items.first().is_some_and(|item| gone(item.place.vol())))
    {
        s.files.clip = None;
    }
    if !DiskPlace::parse(&full_path(&s.files.current_path)).is_ok_and(|place| gone(place.vol())) {
        return;
    }
    let first_root = first_sidebar_volume_root(disks(&s).inside);
    s.files.bar = None;
    s.files.search = None;
    s.files.reading = false;
    s.files.enter(String::from(first_root), Vec::new());
    s.files.status.clear();
    s.files
        .status
        .push_str("The USB stick is not there any more.");
    s.actions
        .push(UiAction::FilesNavigate(String::from(first_root)));
}

fn read_folder(path: &str) -> Result<Vec<FsDirEntry>, Bar> {
    crate::desktop::list_any_dir(path).or_else(|error| {
        let place = DiskPlace::parse(&full_path(path)).ok();
        match place {
            Some(place) if trash_files(place.vol()) == place && is_missing(path) => Ok(Vec::new()),
            Some(place) if place.name() == DOWNLOADS && is_missing(path) => {
                Err(Bar::Said("This program has saved no downloads yet.".into()))
            }
            _ => {
                let mut msg = String::with_capacity(25 + error.len());
                write_prefixed_str_into("The folder did not open: ", &error, &mut msg);
                Err(Bar::Said(msg))
            }
        }
    })
}

/// Shows a folder.
pub fn navigate(shared: &Rc<RefCell<UiShared>>, path: String) {
    ask(&mut shared.borrow_mut(), async move {
        let listing = match open_stick(&path).await {
            Ok(()) => read_later(|| read_folder(&path)).await,
            Err(why) => Err(why),
        };
        Found::Folder {
            path,
            step: None,
            listing,
        }
    });
}

/// Runs a step of the history. The folder can be gone, then the window stays where it is.
pub fn step(shared: &UiHandle, step: Step) {
    let mut s = shared.0.borrow_mut();
    let Some(path) = s.files.step_target(step).cloned() else {
        return;
    };
    ask(&mut s, async move {
        let listing = match open_stick(&path).await {
            Ok(()) => read_later(|| read_folder(&path)).await,
            Err(why) => Err(why),
        };
        Found::Folder {
            path,
            step: Some(step),
            listing,
        }
    });
}

/// Selects a row. A file shows its first lines beside the list.
pub fn select(path: &str, shared: &Rc<RefCell<UiShared>>) {
    let mut s = shared.borrow_mut();
    // This closes menus, but not the one of this row.
    let menu = s.desktop.choices.take();
    s.desktop.open_or_focus(AppId::Files);
    s.desktop.choices = menu;
    let is_dir = s
        .files
        .entries
        .iter()
        .any(|e| e.is_dir && path_matches_entry(&s.files.current_path, &e.name, path));
    s.files.forget_preview();
    s.files.selected_path.push_str(path);
    s.files.reading = false;
    s.files.status.clear();
    if is_dir {
        s.files.intent_resolution = Some(crate::intents::resolve_folder(path));
        s.notify();
        return;
    }
    let path = String::from(path);
    ask(&mut s, async move {
        let preview = read_later(|| crate::intents::read_preview(&path)).await;
        Found::File { path, preview }
    });
    s.notify();
}
