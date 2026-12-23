//! Files window: state, history and menus. `cranos_shell::files` draws it.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::intent::{IntentResolution, IntentTarget, MediaType, NativeHandler};
use cranos_runtime::text_edit::TextEdit;
use cranos_shell::controls::Action;
use cranos_shell::files::{Browser, BrowserView, Hit, Item, Pick, Place, Preview, Search, crumbs};
use cranos_shell::icons::{FileKind, Symbol};
use cranos_shell::menu::{Command, MenuItem};
use cranpose::prelude::*;

use crate::desktop::{AppId, InputTarget};
use crate::ext4::FsDirEntry;
use crate::search_index::IndexHit;
use crate::ui::{UiAction, UiHandle, UiShared};
use crate::ui_kit;

/// Two clicks on one row within this time open it.
const DOUBLE_CLICK_NS: u64 = 500_000_000;
const HISTORY: usize = 64;

/// Shared list that compares by its place in memory. A new listing is a new list.
pub struct Listing<T>(Rc<Vec<T>>);

impl<T> Clone for Listing<T> {
    fn clone(&self) -> Self {
        Self(Rc::clone(&self.0))
    }
}

impl<T> PartialEq for Listing<T> {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl<T> From<Vec<T>> for Listing<T> {
    fn from(items: Vec<T>) -> Self {
        Self(Rc::new(items))
    }
}

impl<T> core::ops::Deref for Listing<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.0
    }
}

#[derive(Clone, PartialEq)]
pub enum FilesSearch {
    Hits(Listing<IndexHit>),
    /// The search found no index.
    NoIndex,
}

#[derive(Clone, PartialEq)]
pub struct FilesUiState {
    pub current_path: String,
    pub entries: Listing<FsDirEntry>,
    pub show_hidden: bool,
    pub selected_path: String,
    pub intent_resolution: Option<IntentResolution>,
    pub preview_path: String,
    pub preview_text: String,
    /// The preview fills the window.
    pub reading: bool,
    pub search_query: String,
    /// `bm25` or `substr`.
    pub search_mode: String,
    pub search: Option<FilesSearch>,
    /// Last message. Empty while the window only counts its items.
    pub status: String,
    back: Vec<String>,
    forward: Vec<String>,
    /// Row and time of the last click.
    last_click: Option<(String, u64)>,
}

impl Default for FilesUiState {
    fn default() -> Self {
        Self {
            current_path: String::from("vol0:/"),
            entries: Vec::new().into(),
            show_hidden: false,
            selected_path: String::new(),
            intent_resolution: None,
            preview_path: String::new(),
            preview_text: String::new(),
            reading: false,
            search_query: String::new(),
            search_mode: String::from("bm25"),
            search: None,
            status: String::new(),
            back: Vec::new(),
            forward: Vec::new(),
            last_click: None,
        }
    }
}

/// Direction in the history of folders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Back,
    Forward,
}

impl FilesUiState {
    /// Shows a folder and remembers the last one.
    pub fn enter(&mut self, path: String, entries: Vec<FsDirEntry>) {
        if path != self.current_path {
            self.back.push(self.current_path.clone());
            if self.back.len() > HISTORY {
                self.back.remove(0);
            }
            self.forward.clear();
        }
        self.show(path, entries);
    }

    fn show(&mut self, path: String, entries: Vec<FsDirEntry>) {
        self.current_path = path;
        self.entries = entries.into();
        self.selected_path.clear();
        self.intent_resolution = None;
        self.preview_path.clear();
        self.preview_text.clear();
        self.reading = false;
        self.search = None;
        self.status.clear();
        self.last_click = None;
    }

    /// Folder that a step shows.
    pub fn step_target(&self, step: Step) -> Option<&String> {
        match step {
            Step::Back => self.back.last(),
            Step::Forward => self.forward.last(),
        }
    }

    /// Moves through the history after the folder at `step_target` was read.
    pub fn step(&mut self, step: Step, entries: Vec<FsDirEntry>) {
        let here = self.current_path.clone();
        let (from, to) = match step {
            Step::Back => (&mut self.back, &mut self.forward),
            Step::Forward => (&mut self.forward, &mut self.back),
        };
        if let Some(path) = from.pop() {
            to.push(here);
            self.show(path, entries);
        }
    }

    fn path_of(&self, entry: &FsDirEntry) -> String {
        format!("{}/{}", self.current_path.trim_end_matches('/'), entry.name)
    }

    fn visible(&self) -> impl Iterator<Item = &FsDirEntry> {
        self.entries.iter().filter(|e| self.show_hidden || !e.name.starts_with('.'))
    }

    /// Selects a neighbor of the selected row. Returns its place in the list.
    pub fn move_selection(&self, down: bool) -> Option<(usize, String)> {
        let rows: Vec<String> = self.visible().map(|e| self.path_of(e)).collect();
        let last = rows.len().checked_sub(1)?;
        let next = match rows.iter().position(|path| *path == self.selected_path) {
            Some(at) if down => (at + 1).min(last),
            Some(at) => at.saturating_sub(1),
            None if down => 0,
            None => last,
        };
        rows.into_iter().nth(next).map(|path| (next, path))
    }

    /// Action that opens the selected row.
    pub fn open_selected(&self) -> Option<UiAction> {
        let entry = self.visible().find(|e| self.path_of(e) == self.selected_path)?;
        Some(open_action(self.selected_path.clone(), entry.is_dir))
    }

    /// True when this click is the second one on the row.
    fn second_click(&mut self, path: &str, now: u64) -> bool {
        let second = self.last_click.as_ref().is_some_and(|(last, at)| last == path && now.saturating_sub(*at) < DOUBLE_CLICK_NS);
        self.last_click = (!second).then(|| (String::from(path), now));
        second
    }
}

fn open_action(path: String, is_dir: bool) -> UiAction {
    if is_dir { UiAction::FilesNavigate(path) } else { UiAction::FilesOpen(path) }
}

/// Number of disks of each kind: Linux, Windows, CranOS storage, boot volume.
pub type Disks = [usize; 4];

/// Disks that CranOS has found.
pub fn disks(s: &UiShared) -> Disks {
    [s.ext4_count, s.ntfs_count, crate::fat32::data_count(), s.esp_count.min(1)]
}

/// Disk in the sidebar.
struct Volume {
    root: String,
    name: String,
    symbol: Symbol,
}

/// Name of the volume `root`, like `vol0` or `esp0`. A volume without a known kind has the name "Disk".
pub fn volume_name(root: &str) -> &'static str {
    match root.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "vol" => "Linux Disk",
        "ntfs" => "Windows Disk",
        "data" => "CranOS Storage",
        "esp" => "Boot Volume",
        _ => "Disk",
    }
}

/// Disks in the order of the sidebar.
fn volumes([linux, windows, data, boot]: Disks) -> Vec<Volume> {
    let mut out = Vec::new();
    let mut add = |count: usize, kind: &str, symbol, root: &dyn Fn(usize) -> String| {
        let name = volume_name(kind);
        for index in 0..count {
            let name = if count > 1 { format!("{name} {}", index + 1) } else { String::from(name) };
            out.push(Volume { root: root(index), name, symbol });
        }
    };
    add(linux, "vol", Symbol::Drive, &|i| format!("vol{i}:/"));
    add(windows, "ntfs", Symbol::Windows, &|i| format!("/ntfs{i}/"));
    add(data, "data", Symbol::Box, &|i| format!("/data{i}/"));
    add(boot, "esp", Symbol::Bolt, &|_| String::from("/esp0/"));
    out.push(Volume { root: "/ram".into(), name: "Memory".into(), symbol: Symbol::Chip });
    out
}

/// Shows the first disk that has a readable folder. The window opens there after the start.
pub fn load_first(s: &mut UiShared) {
    if !s.files.entries.is_empty() || s.files.current_path != FilesUiState::default().current_path {
        return;
    }
    for volume in volumes(disks(s)) {
        if let Ok(entries) = crate::desktop::list_any_dir(&volume.root) {
            s.files.show(volume.root, entries);
            return;
        }
    }
}

/// Full form of the short names `/data` and `/esp`.
fn full_path(path: &str) -> String {
    for (short, full) in [("/data", "/data0"), ("/esp", "/esp0")] {
        if let Some(rest) = path.strip_prefix(short)
            && (rest.is_empty() || rest.starts_with('/'))
        {
            return format!("{full}{rest}");
        }
    }
    String::from(path)
}

fn kind_of(media: MediaType) -> FileKind {
    match media {
        MediaType::Directory => FileKind::Folder,
        MediaType::PlainText | MediaType::Markdown => FileKind::Text,
        MediaType::SourceCode => FileKind::Code,
        MediaType::Html => FileKind::Web,
        MediaType::KiwixZim => FileKind::Book,
        MediaType::GgufModel => FileKind::Model,
        MediaType::Pdf => FileKind::Document,
        MediaType::DiskImage => FileKind::Disk,
        MediaType::ElfBinary => FileKind::Program,
        MediaType::Binary => FileKind::Other,
        media if media.is_image() => FileKind::Image,
        media if media.is_video() => FileKind::Video,
        media if media.is_audio() => FileKind::Audio,
        _ => FileKind::Other,
    }
}

fn media_of(entry: &FsDirEntry) -> MediaType {
    if entry.is_dir { MediaType::Directory } else { MediaType::detect(&entry.name, None) }
}

fn last_name(path: &str) -> &str {
    path.rsplit(['/', ':']).find(|part| !part.is_empty()).unwrap_or(path)
}

/// Callback that changes the state of the window.
fn edit(shared: &UiHandle, change: impl Fn(&mut UiShared) + 'static) -> Action {
    Action::new(ui_kit::edit(&shared.0, change))
}

fn act(shared: &UiHandle, action: UiAction) -> Action {
    Action::new(ui_kit::act(&shared.0, action))
}

/// Opens a menu at the pointer.
fn open_menu(shared: &UiHandle, items: impl Fn(&UiHandle) -> Vec<MenuItem> + 'static) -> Action {
    let shared = shared.clone();
    Action::new(move || ui_kit::open_menu(&shared.0, items(&shared)))
}

/// Menu line that closes the menu first.
fn command(shared: &UiHandle, tag: &str, label: impl Into<String>, change: impl Fn(&mut UiShared) + 'static) -> Command {
    let run = edit(shared, move |s| {
        s.desktop.close_popovers();
        change(s);
    });
    Command::new(label, move || run.run()).tag(tag)
}

/// Apps that can open the selected file, and the choice of the app that always opens this kind. The
/// first menu has the apps that fit. One line in it opens the menu with the others.
fn open_with(shared: &UiHandle, path: &str, found: &IntentResolution, has_model: bool, fits: bool) -> Vec<MenuItem> {
    let apps = || found.candidates.iter().enumerate().filter(|(_, app)| app.fits == fits);
    let mut items = vec![MenuItem::Title(String::from(if fits { "Open With" } else { "Open With Another Program" }))];
    for (index, app) in apps() {
        let action = UiAction::FilesOpenWith { path: String::from(path), target: app.target.clone() };
        let usable = has_model || app.target != IntentTarget::Native(NativeHandler::AiChat);
        items.push(
            command(shared, &format!("files:with:{index}"), app.label.clone(), move |s| s.actions.push(action.clone()))
                .enabled(usable)
                .into(),
        );
    }
    if fits && found.candidates.iter().any(|app| !app.fits) {
        let (path, found) = (String::from(path), found.clone());
        let others = open_menu(shared, move |shared| open_with(shared, &path, &found, has_model, false));
        items.push(Command::new("Other Programs...", move || others.run()).tag("files:with:others").into());
    }
    items.push(MenuItem::Separator);
    items.push(MenuItem::Title(format!("Always Open {} Files With", found.media.category())));
    let (media, verb) = (found.media, found.verb);
    for (index, app) in apps() {
        let action = UiAction::FilesSetDefault { media, verb, target: app.target.clone() };
        items.push(
            command(shared, &format!("files:always:{index}"), app.label.clone(), move |s| s.actions.push(action.clone()))
                .checked(app.is_default)
                .into(),
        );
    }
    if fits && found.is_user_override {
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

fn folder_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let index = match crate::search_index::stats() {
        Some(stats) => format!("Index: {} files of {}", stats.docs, stats.root),
        None => String::from("No Search Index Yet"),
    };
    let folder = state.current_path.clone();
    let mode = |tag: &str, label: &str, mode: &'static str| -> MenuItem {
        command(shared, tag, label, move |s| {
            s.files.search_mode = String::from(mode);
            if s.files.search.is_some() {
                s.actions.push(UiAction::FilesQuery);
            }
        })
        .checked(state.search_mode == mode)
        .into()
    };
    vec![
        command(shared, "files:hidden", "Show Hidden Files", |s| s.actions.push(UiAction::FilesToggleHidden))
            .checked(state.show_hidden)
            .into(),
        MenuItem::Separator,
        MenuItem::Title(index),
        command(shared, "files:index", "Index This Folder", move |s| {
            s.actions.push(UiAction::FilesBuildIndex(folder.clone()));
        })
        .into(),
        mode("files:words", "Search for Words", "bm25"),
        mode("files:letters", "Search for a Part of a Word", "substr"),
    ]
}

fn preview(state: &FilesUiState, has_model: bool, shared: &UiHandle) -> Option<Preview> {
    let found = state.intent_resolution.as_ref()?;
    if state.selected_path.is_empty() {
        return None;
    }
    let path = state.selected_path.clone();
    let entry = state.entries.iter().find(|e| state.path_of(e) == path);
    let is_dir = found.media == MediaType::Directory;
    let mut detail = String::from(if is_dir { "Folder" } else { found.media.category() });
    if let Some(entry) = entry.filter(|_| !is_dir) {
        detail = format!("{detail}, {}", cranos_shell::files::bytes_text(entry.size));
    }
    let (menu_path, menu_found) = (path.clone(), found.clone());
    Some(Preview {
        name: String::from(last_name(&path)),
        kind: kind_of(found.media),
        detail,
        text: if state.preview_path == path { state.preview_text.clone() } else { String::new() },
        app: found.candidates.iter().find(|c| c.is_default).map_or_else(|| String::from("Choose"), |c| c.label.clone()),
        open: act(shared, open_action(path, is_dir)),
        other_apps: open_menu(shared, move |shared| open_with(shared, &menu_path, &menu_found, has_model, true)),
    })
}

fn browser(state: &FilesUiState, disks: Disks, cursor: Option<TextEdit>, has_model: bool, shared: &UiHandle) -> Browser {
    let here = full_path(&state.current_path);
    let volumes = volumes(disks);
    let volume = volumes.iter().find(|v| format!("{}/", here.trim_end_matches('/')).starts_with(&format!("{}/", v.root.trim_end_matches('/'))));
    let places = volumes
        .iter()
        .map(|v| Place {
            tag: format!("files:place:{}", v.root.trim_matches(['/', ':'])),
            name: v.name.clone(),
            symbol: v.symbol,
            selected: volume.is_some_and(|here| here.root == v.root),
            open: act(shared, UiAction::FilesNavigate(v.root.clone())),
        })
        .collect();

    let (root, root_name) = volume.map_or(("/", "Files"), |v| (v.root.as_str(), v.name.as_str()));
    let path: Vec<(String, Action)> = crumbs(&here, root)
        .into_iter()
        .map(|(name, full)| {
            let name = if name.is_empty() { String::from(root_name) } else { name };
            (name, act(shared, UiAction::FilesNavigate(full)))
        })
        .collect();

    let rows: Vec<(String, bool)> = state.visible().map(|e| (state.path_of(e), e.is_dir)).collect();
    let items: Vec<Item> = state
        .visible()
        .zip(&rows)
        .map(|(entry, (path, _))| {
            let media = media_of(entry);
            Item {
                name: entry.name.clone(),
                kind: kind_of(media),
                kind_name: media.category(),
                bytes: (!entry.is_dir).then_some(entry.size),
                selected: *path == state.selected_path,
            }
        })
        .collect();
    let hidden = state.entries.len() - items.len();
    let status = if state.status.is_empty() {
        let count = ui_kit::counted(items.len(), "item", "items");
        if hidden > 0 { format!("{count}, {hidden} hidden") } else { count }
    } else {
        state.status.clone()
    };

    let search = state.search.as_ref().map(|search| match search {
        FilesSearch::Hits(hits) => Search::Hits(
            hits.iter()
                .map(|hit| Hit {
                    name: String::from(last_name(&hit.path)),
                    place: format!("{}, line {}", hit.path, hit.line),
                    text: hit.snippet.clone(),
                    open: act(shared, UiAction::FilesOpen(hit.path.clone())),
                })
                .collect(),
        ),
        FilesSearch::NoIndex => {
            let folder = state.current_path.clone();
            Search::NoIndex(edit(shared, move |s| {
                s.actions.push(UiAction::FilesBuildIndex(folder.clone()));
                s.actions.push(UiAction::FilesQuery);
            }))
        }
    });

    let clicked = shared.clone();
    let menu_state = state.clone();
    let step = |step: Step| state.step_target(step).map(|_| act(shared, UiAction::FilesStep(step)));
    Browser {
        places: vec![("Locations", places)],
        title: path.last().map_or_else(String::new, |(name, _)| name.clone()),
        back: step(Step::Back),
        forward: step(Step::Forward),
        up: (path.len() > 1).then(|| act(shared, UiAction::FilesUp)),
        query: state.search_query.clone(),
        cursor,
        focus_query: edit(shared, |s| s.desktop.active_input = InputTarget::FilesSearch),
        more: open_menu(shared, move |shared| folder_menu(shared, &menu_state)),
        items: items.into(),
        pick: Pick::new(move |index| {
            let Some((path, is_dir)) = rows.get(index).cloned() else { return };
            let mut s = clicked.0.borrow_mut();
            s.desktop.active_input = InputTarget::None;
            let action = if s.files.second_click(&path, crate::cpu::now_nanos()) {
                open_action(path, is_dir)
            } else {
                UiAction::FilesSelect(path)
            };
            s.actions.push(action);
            s.notify();
        }),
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

/// Content of the Files window. `width` is the width of the window.
#[composable]
pub fn FilesView(
    state: FilesUiState,
    disks: Disks,
    cursor: Option<TextEdit>,
    has_model: bool,
    width: f32,
    preview_scroll: ScrollState,
    shared: UiHandle,
) {
    let list_scroll = rememberLazyListState();
    shared.0.borrow_mut().files_list_scroll = Some(list_scroll);
    BrowserView(browser(&state, disks, cursor, has_model, &shared), width, list_scroll, preview_scroll);
}

/// Runs a step of the history. The folder can be gone, then the window stays where it is.
pub fn step(shared: &UiHandle, step: Step) {
    let Some(path) = shared.0.borrow().files.step_target(step).cloned() else { return };
    let listing = crate::desktop::list_any_dir(&path);
    let mut s = shared.0.borrow_mut();
    match listing {
        Ok(entries) => {
            s.files.step(step, entries);
            s.scroll_app_to_top(AppId::Files);
        }
        Err(e) => s.files.status = format!("Error: {e}"),
    }
    s.notify();
}

/// Selects a row. A file shows its first lines beside the list.
pub fn select(path: &str, shared: &Rc<RefCell<UiShared>>) {
    let is_dir = {
        let s = shared.borrow();
        s.files.entries.iter().any(|e| e.is_dir && s.files.path_of(e) == path)
    };
    if is_dir {
        let mut s = shared.borrow_mut();
        s.files.selected_path = String::from(path);
        s.files.intent_resolution = Some(crate::intents::resolve_for_path(path, None));
        s.files.status.clear();
        s.notify();
        return;
    }
    let show = IntentTarget::Native(NativeHandler::FilesPreview);
    let shown = crate::intents::dispatch_open(path, None, Some(show), shared);
    let mut s = shared.borrow_mut();
    s.files.reading = false;
    match shown {
        Ok(_) => s.files.status.clear(),
        Err(e) => {
            s.files.preview_text.clear();
            s.files.status = format!("Error: {e}");
        }
    }
    s.notify();
}

/// Moves the selection with an arrow key. Returns false when the list is not in front.
pub fn arrow(shared: &Rc<RefCell<UiShared>>, down: bool) -> bool {
    let mut s = shared.borrow_mut();
    if !s.desktop.is_focused(AppId::Files) || s.files.reading || s.files.search.is_some() {
        return false;
    }
    if let Some((row, path)) = s.files.move_selection(down) {
        s.desktop.active_input = InputTarget::None;
        if let Some(list) = s.files_list_scroll {
            let shown = list.with_layout_info(|info| {
                let last = info.visible_items_info.len().saturating_sub(2);
                info.visible_items_info.first().is_some_and(|first| first.index < row || (first.index == row && first.offset >= 0.0))
                    && info.visible_items_info.get(last).is_some_and(|item| item.index >= row)
            });
            if shown != Some(true) {
                list.scroll_to_item(row, 0.0);
            }
        }
        s.actions.push(UiAction::FilesSelect(path));
        s.notify();
    }
    true
}

/// Escape leaves the file or the search result. Returns false when there is nothing to leave.
pub fn leave(shared: &Rc<RefCell<UiShared>>) -> bool {
    let mut s = shared.borrow_mut();
    let files = &s.files;
    if !s.desktop.is_focused(AppId::Files) || !(files.reading || files.search.is_some() || !files.search_query.is_empty()) {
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
