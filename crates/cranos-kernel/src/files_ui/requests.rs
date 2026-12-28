use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::future::Future;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::compose_shell_files_hotpath::write_prefixed_str_into;
use cranos_runtime::file_ops::downloads::{self, DOWNLOADS};
use cranos_runtime::file_ops::select::Pick;
use cranos_runtime::file_ops::{Change, Place as DiskPlace, Way, trash_files};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::first_sidebar_volume_root;
use cranos_runtime::sticks::is_stick;
use cranos_runtime::ui_frame_hotpath::path_matches_entry;

use crate::desktop::{AppId, InputTarget};
use crate::ext4::FsDirEntry;
use crate::file_ops;
use crate::input::KeyCode;
use crate::intents::Preview as FilePreview;
use crate::read_later::{Look, read_later};
use crate::sticks;
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiHandle, UiShared};

use super::menus::{duplicate, keep, move_to_trash, new_folder, paste, select_all, start_rename};
use super::state::{
    Bar, DOWNLOADS_CACHE, Level, SETTLE_NS, SHOW_WORK_NS, Step, disks, full_path, is_missing,
    programs_from_catalog,
};

pub(super) enum Found {
    Folder {
        path: String,
        step: Option<Step>,
        listing: Result<Vec<FsDirEntry>, Bar>,
    },
    First(Option<(String, Vec<FsDirEntry>)>),
    File {
        path: String,
        preview: Result<FilePreview, String>,
    },
}

pub(super) struct Request {
    pub(super) look: Look<Found>,
    since: u64,
    shown: bool,
}

pub(super) static REQUEST: SpinMutex<Request> = SpinMutex::new(Request {
    look: Look::new(),
    since: 0,
    shown: false,
});
const SHOW_WAIT_NS: u64 = 300_000_000;
const WAITS: &str = "Reading the disk...";

pub(super) fn ask(s: &mut UiShared, work: impl Future<Output = Found> + Send + 'static) {
    {
        let mut request = REQUEST.lock();
        request.look.start(work);
        request.since = crate::cpu::now_nanos();
        if core::mem::take(&mut request.shown) && s.files.status == WAITS {
            s.files.status.clear();
        }
    }
    poll_request(s);
}

fn poll_request(s: &mut UiShared) -> bool {
    let found = {
        let mut request = REQUEST.lock();
        let found = request.look.poll();
        let late = crate::cpu::now_nanos().saturating_sub(request.since) >= SHOW_WAIT_NS;
        if found.is_some() {
            if core::mem::take(&mut request.shown) && s.files.status == WAITS {
                s.files.status.clear();
            }
        } else if request.look.is_running() && late && !request.shown {
            request.shown = true;
            s.files.status.clear();
            s.files.status.push_str(WAITS);
            s.notify();
        }
        if found.is_none() {
            return request.look.is_running();
        }
        found
    };
    match found {
        Some(Found::Folder {
            path,
            step: None,
            listing: Ok(entries),
        }) => {
            s.files.enter(path, entries);
            s.scroll_app_to_top(AppId::Files);
        }
        Some(Found::Folder {
            path,
            step: Some(step),
            listing: Ok(entries),
        }) => {
            if s.files.step_target(step) == Some(&path) {
                s.files.step(step, entries);
                s.scroll_app_to_top(AppId::Files);
            }
        }
        Some(Found::Folder {
            listing: Err(bar), ..
        }) => s.files.bar = Some(bar),
        Some(Found::First(Some((path, entries)))) if s.files.is_new() => {
            s.files.show(path, entries)
        }
        // Another row or no row can have the selection now.
        Some(Found::File { path, preview }) if s.files.selected_path == path => match preview {
            Ok(FilePreview { resolution, text }) => {
                s.files.intent_resolution = Some(resolution);
                match text {
                    Ok(text) => (s.files.preview_path, s.files.preview_text) = (path, text),
                    Err(e) => write_prefixed_str_into("Error: ", &e, &mut s.files.status),
                }
                if let Some(scroll) = s.files_preview_scroll {
                    scroll.scroll_to(0.0);
                }
            }
            Err(e) => write_prefixed_str_into("Error: ", &e, &mut s.files.status),
        },
        _ => {}
    }
    s.notify();
    false
}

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

fn arrow(s: &mut UiShared, down: bool, shift: bool) {
    let how = Pick::of(false, shift);
    if let Some(row) = s
        .files
        .change_selection(|selection, rows| selection.step(rows, down, how))
    {
        s.desktop.active_input = InputTarget::None;
        reveal(s, row);
        let action = s.files.follow_selection();
        s.actions.extend(action);
    }
}

fn reveal(s: &UiShared, row: usize) {
    let Some(list) = s.files_list_scroll else {
        return;
    };
    let shown = list.with_layout_info(|info| {
        let last = info.visible_items_info.len().saturating_sub(2);
        info.visible_items_info
            .first()
            .is_some_and(|first| first.index < row || (first.index == row && first.offset >= 0.0))
            && info
                .visible_items_info
                .get(last)
                .is_some_and(|item| item.index >= row)
    });
    if shown != Some(true) {
        list.scroll_to_item(row, 0.0);
    }
}

/// Key for the list or for the name of a row. Returns false when the window does not use it.
pub fn key(
    shared: &Rc<RefCell<UiShared>>,
    key: KeyCode,
    ctrl: bool,
    alt: bool,
    shift: bool,
) -> bool {
    let mut s = shared.borrow_mut();
    if !s.desktop.is_focused(AppId::Files) || s.desktop.has_popover() {
        return false;
    }
    if s.desktop.active_input == InputTarget::FilesName {
        match key {
            KeyCode::Enter => s.files.finish_name(),
            KeyCode::Escape => s.files.rename = None,
            KeyCode::Up | KeyCode::Down => {}
            // The other keys are for the text.
            _ => return false,
        }
        if s.files.rename.is_none() {
            s.desktop.active_input = InputTarget::None;
        }
        s.notify();
        return true;
    }
    // An arrow key goes from the search field to the list.
    let typing = match s.desktop.active_input {
        InputTarget::None => false,
        InputTarget::FilesSearch => !matches!(key, KeyCode::Up | KeyCode::Down),
        _ => true,
    };
    if typing || s.files.reading || s.files.search.is_some() || alt {
        return false;
    }
    match key {
        KeyCode::Up | KeyCode::Down if !ctrl => arrow(&mut s, key == KeyCode::Down, shift),
        KeyCode::F2 => start_rename(&mut s),
        KeyCode::Delete if s.files.level == Level::Folder => move_to_trash(&mut s),
        KeyCode::Char('n' | 'N') if ctrl && shift && s.files.level == Level::Folder => {
            new_folder(&mut s)
        }
        KeyCode::Char('a' | 'A') if ctrl => select_all(&mut s),
        KeyCode::Char('c' | 'C') if ctrl && s.files.level == Level::Folder => {
            keep(&mut s, Way::Copy)
        }
        KeyCode::Char('x' | 'X') if ctrl && s.files.level == Level::Folder => {
            keep(&mut s, Way::Move)
        }
        KeyCode::Char('v' | 'V') if ctrl && s.files.level == Level::Folder => paste(&mut s),
        KeyCode::Char('d' | 'D') if ctrl && s.files.level == Level::Folder => duplicate(&mut s),
        KeyCode::Escape if s.files.bar.is_some() => s.files.bar = None,
        // No key answers these questions. One answer deletes files for good.
        KeyCode::Enter | KeyCode::Char(' ')
            if matches!(s.files.bar, Some(Bar::Delete(_) | Bar::Taken(..))) => {}
        _ => return false,
    }
    s.notify();
    true
}

/// Runs the changes of files and shows what they did. Returns true while a change runs.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let step = file_ops::poll();
    let now = crate::cpu::now_nanos();
    let mut s = shared.borrow_mut();
    if let Some(report) = step.ended {
        let mine = s.files.waits == Some(report.id);
        let shown = s.desktop.is_visible(AppId::Files);
        let here = s.files.place();
        // The cut items are at their new place, so nobody can paste them again.
        if let (
            Ok(done),
            Change::Transfer {
                way: Way::Move,
                items,
                ..
            },
        ) = (&report.result, &report.change)
            && done.asks.is_empty()
            && s.files
                .clip
                .as_ref()
                .is_some_and(|(way, clip)| *way == Way::Move && clip == items)
        {
            s.files.clip = None;
        }
        let touches_here = here
            .as_ref()
            .is_some_and(|here| report.change.touches(here.vol()));
        if mine {
            s.files.waits = None;
            if let (Ok(done), Some(here)) = (&report.result, &here) {
                let names = done
                    .places
                    .iter()
                    .filter(|place| place.parent() == *here)
                    .map(|place| String::from(place.name()))
                    .collect();
                s.files.next = Some((
                    names,
                    matches!(report.change, Change::NewFolder { name: None, .. }),
                ));
            }
        }
        let toast = match report.result {
            Ok(done) => {
                if mine {
                    let toast = (!shown).then(|| done.message.clone());
                    if !done.asks.is_empty() {
                        s.files.bar = Some(Bar::Taken(Box::new(report.change), done.message));
                    } else {
                        s.files.status = done.message;
                    }
                    toast
                } else {
                    None
                }
            }
            Err(why) => {
                if mine {
                    let toast = (!shown).then(|| why.clone());
                    s.files.bar = Some(Bar::Said(why));
                    toast
                } else {
                    None
                }
            }
        };
        if let Some(text) = toast {
            s.desktop.show_toast(text, now);
        }
        if touches_here && let Some(here) = here {
            file_ops::ask_look(here, true);
        }
        s.notify();
    }
    if let Some(look) = step.look {
        take_look(&mut s, look);
    }
    let reads = poll_request(&mut s);
    show_work(&mut s, now);
    // Another window has the keyboard now, so the name is ready.
    if s.files.rename.is_some() && s.desktop.active_input != InputTarget::FilesName {
        s.files.finish_name();
        s.notify();
    }
    if s.desktop.is_visible(AppId::Files)
        && now.saturating_sub(SETTLED.load(Ordering::Relaxed)) >= SETTLE_NS
    {
        SETTLED.store(now, Ordering::Relaxed);
        settle(&mut s);
    }
    step.busy || reads
}

static SETTLED: AtomicU64 = AtomicU64::new(0);

fn settle(s: &mut UiShared) {
    let before_level = s.files.level;
    let before_live = s.files.live;
    let before_closed = core::mem::take(&mut s.files.closed);
    let live = s.files.live;
    s.files.locate();
    // The list on the screen does not change here, so its reader stays the same.
    s.files.live = live;
    let mut downloads_changed = false;
    let catalog = crate::live_window::catalog();
    {
        let mut cache = DOWNLOADS_CACHE.lock();
        let same_catalog = cache
            .catalog
            .as_ref()
            .is_some_and(|cached| Arc::ptr_eq(cached, &catalog));
        if !same_catalog {
            let progs = programs_from_catalog(&catalog);
            downloads::rows_into(&progs, &mut cache.rows);
            cache.catalog = Some(catalog);
            cache.generation = cache.generation.wrapping_add(1).max(1);
        }
        if s.files.downloads_gen != cache.generation {
            s.files.downloads_gen = cache.generation;
            if s.files.downloads != cache.rows {
                s.files.downloads.clone_from(&cache.rows);
                downloads_changed = true;
            }
        }
    }
    if before_level != s.files.level
        || before_live != live
        || before_closed != s.files.closed
        || downloads_changed
    {
        s.notify();
    }
    if let Some(here) = s
        .files
        .place()
        .filter(|here| file_ops::wants_look(here.vol()))
    {
        // The first list can come from the reader of CranOS. The service knows more.
        file_ops::ask_look(here, !live);
    }
}

fn take_look(s: &mut UiShared, look: file_ops::Look) {
    if s.files.place().as_ref() != Some(&look.folder) {
        return;
    }
    s.files.locate();
    match look.entries {
        Some(Ok(entries)) => {
            if let Some((row, rename)) = s.files.refresh(entries) {
                reveal(s, row);
                let front = s.desktop.is_focused(AppId::Files) && !s.desktop.has_popover();
                if rename && front {
                    start_rename(s);
                } else {
                    let action = s.files.follow_selection();
                    s.actions.extend(action.filter(|_| front));
                }
            }
        }
        // The folder is gone, or the service is. The old list stays on the screen.
        Some(Err(why)) => s.files.status = why,
        None => {}
    }
    s.notify();
}

fn show_work(s: &mut UiShared, now: u64) {
    let running = file_ops::running().filter(|running| {
        if s.files.work_since.0 != running.id {
            s.files.work_since = (running.id, now);
        }
        now.saturating_sub(s.files.work_since.1) >= SHOW_WORK_NS
    });
    if running != s.files.work {
        s.files.work = running;
        s.notify();
    }
}

/// Escape leaves the file or the search result. Returns false when there is nothing to leave.
pub fn leave(shared: &Rc<RefCell<UiShared>>) -> bool {
    let mut s = shared.borrow_mut();
    let files = &s.files;
    if !s.desktop.is_focused(AppId::Files)
        || !(files.reading || files.search.is_some() || !files.search_query.is_empty())
    {
        return false;
    }
    if !core::mem::take(&mut s.files.reading) {
        s.files.search = None;
        s.files.search_query.clear();
    }
    s.files.status.clear();
    s.notify();
    true
}
