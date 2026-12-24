//! Files window: state, history, selection and menus. `cranos_shell::files` draws it and
//! `crate::file_ops` changes the disks.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::future::Future;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::file_ops::downloads::{self, DOWNLOADS, Home, Program, Row as DownloadsRow, Target};
use cranos_runtime::file_ops::select::{Pick, Selection};
use cranos_runtime::file_ops::user::Part;
use cranos_runtime::file_ops::{Change, Clash, Place as DiskPlace, Seen, Way, is_unfinished, names, trash_files};
use cranos_runtime::intent::{IntentResolution, IntentTarget, MediaType, NativeHandler};
use cranos_runtime::sticks::{Row as StickRow, is_stick};
use cranos_runtime::text_edit::TextEdit;
use cranos_shell::controls::{Action, ButtonKind};
use cranos_shell::files::{Browser, BrowserView, Hit, Item, Notice, OnRow, Place, Press, Preview, Search, crumbs, footer};
use cranos_shell::icons::{FileKind, Symbol};
use cranos_shell::menu::{Command, MenuItem};
use cranpose::prelude::*;

use crate::desktop::{AppId, InputTarget};
use crate::ext4::FsDirEntry;
use crate::file_ops::{self, Running};
use crate::input::KeyCode;
use crate::intents::Preview as FilePreview;
use crate::read_later::{Look, read_later};
use crate::search_index::IndexHit;
use crate::sticks;
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiHandle, UiShared};
use crate::ui_kit;
use crate::user_folder::{self, Absent};

/// The Home folder of the person, before CranOS knows its disk. `home:/Documents` is a part of it.
const HOME: &str = "home:/";
/// Two clicks on one row within this time open it.
const DOUBLE_CLICK_NS: u64 = 500_000_000;
const HISTORY: usize = 64;
/// A shorter change shows no bar.
const SHOW_WORK_NS: u64 = 400_000_000;
/// Time between two looks at the facts that change without the window.
const SETTLE_NS: u64 = 500_000_000;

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

/// Text above the list that waits for the person.
#[derive(Clone, PartialEq)]
enum Bar {
    /// The Trash loses this number of items for good.
    Delete(usize),
    /// The target folder has some of the names already. The text says which.
    Taken(Change, String),
    /// The first change on this stick can damage files of a sleeping system. The text asks for it.
    Allow(Change, String, String),
    Said(String),
}

/// Place of the folder on the screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Level {
    #[default]
    Folder,
    /// The items of the Trash.
    Trash,
    /// A folder that lies in the Trash.
    InTrash,
}

#[derive(Clone, PartialEq)]
pub struct FilesUiState {
    pub current_path: String,
    pub entries: Listing<FsDirEntry>,
    pub show_hidden: bool,
    /// Row of the last click. The preview shows it when it is the only selected row.
    pub selected_path: String,
    selection: Selection,
    /// Name of the row that the person renames, and the new text.
    rename: Option<(String, String)>,
    level: Level,
    bar: Option<Bar>,
    /// Items that wait for Paste. A cut item stays in its folder until then.
    clip: Option<(Way, Vec<Seen>)>,
    /// The change that runs for some time already.
    work: Option<Running>,
    /// Change that runs, and the time when the window saw it first.
    work_since: (u64, u64),
    /// Reason why nobody can change files on this disk.
    closed: Option<String>,
    /// Why the person has no Home folder.
    absent: Option<Absent>,
    /// The window opens the Home folder when the person looks at it for the first time.
    opens_home: bool,
    /// The sidebar shows the disks that CranOS needs for itself.
    show_system: bool,
    downloads: Vec<DownloadsRow>,
    /// `storage-service` made the list.
    live: bool,
    /// Last change that this window started.
    waits: Option<u64>,
    /// Rows that the next list selects. The person names the first one when the flag is set.
    next: Option<(Vec<String>, bool)>,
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
            current_path: String::from(HOME),
            entries: Vec::new().into(),
            show_hidden: false,
            selected_path: String::new(),
            selection: Selection::default(),
            rename: None,
            level: Level::Folder,
            bar: None,
            clip: None,
            work: None,
            work_since: (0, 0),
            closed: None,
            absent: None,
            opens_home: false,
            show_system: false,
            downloads: Vec::new(),
            live: false,
            waits: None,
            next: None,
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
    /// The window showed no folder yet.
    fn is_new(&self) -> bool {
        self.entries.is_empty() && self.current_path == HOME && self.absent.is_none()
    }

    /// Shows a folder and remembers the last one.
    pub fn enter(&mut self, path: String, entries: Vec<FsDirEntry>) {
        if path != self.current_path && self.current_path != HOME {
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
        self.absent = None;
        self.opens_home = false;
        self.entries = entries.into();
        self.selection = Selection::default();
        self.rename = None;
        self.bar = None;
        self.next = None;
        if let Some(place) = self.place() {
            file_ops::look_again(place.vol());
        }
        self.locate();
        self.forget_preview();
        self.reading = false;
        self.search = None;
        self.status.clear();
        self.last_click = None;
    }

    fn forget_preview(&mut self) {
        self.selected_path.clear();
        self.intent_resolution = None;
        self.preview_path.clear();
        self.preview_text.clear();
    }

    /// Finds out what the person can do in this folder.
    fn locate(&mut self) {
        let place = self.place();
        self.level = place.as_ref().map_or(Level::Folder, |place| {
            let trash = trash_files(place.vol());
            match trash.holds(place) {
                true if trash == *place => Level::Trash,
                true => Level::InTrash,
                false => Level::Folder,
            }
        });
        self.live = place.as_ref().is_some_and(|place| crate::storage_bridge::active_service_vol(place.vol()).is_some());
        self.closed = match DiskPlace::parse(&full_path(&self.current_path)) {
            Ok(place) => file_ops::closed(place.vol()),
            Err(why) => Some(why),
        };
    }

    /// Folder of the window on its disk.
    fn place(&self) -> Option<DiskPlace> {
        DiskPlace::parse(&full_path(&self.current_path)).ok()
    }

    /// Shows a new list of the same folder. The selected rows stay selected.
    fn refresh(&mut self, entries: Vec<FsDirEntry>) {
        self.entries = entries.into();
        self.live = true;
        if let Some((names, _)) = self.next.as_ref().filter(|(names, _)| !names.is_empty()) {
            self.selection = Selection::many(names.clone());
        }
        self.change_selection(|selection, rows| selection.keep(rows));
        let there = |name: &str| self.entries.iter().any(|entry| entry.name == name);
        if self.rename.as_ref().is_some_and(|(name, _)| !there(name)) {
            self.rename = None;
        }
        if !self.selection.has(last_name(&self.selected_path)) {
            self.forget_preview();
        }
    }

    fn change_selection<T>(&mut self, change: impl FnOnce(&mut Selection, &[&str]) -> T) -> T {
        let mut selection = core::mem::take(&mut self.selection);
        let rows: Vec<&str> = self.visible().map(|entry| entry.name.as_str()).collect();
        let result = change(&mut selection, &rows);
        self.selection = selection;
        result
    }

    /// Follows a new selection. One row gets a preview. Returns the action that loads it.
    fn follow_selection(&mut self) -> Option<UiAction> {
        let folder = String::from(self.current_path.trim_end_matches('/'));
        let path = self.selection.lead().map(|lead| format!("{folder}/{lead}"));
        self.reading = false;
        match path {
            Some(path) if self.selection.names().len() == 1 => return Some(UiAction::FilesSelect(path)),
            path => {
                self.forget_preview();
                self.selected_path = path.unwrap_or_default();
            }
        }
        None
    }

    /// The selected items in the form that a change checks again.
    fn chosen(&self) -> Vec<Seen> {
        let Some(folder) = self.place() else { return Vec::new() };
        self.visible()
            .filter(|entry| self.selection.has(&entry.name))
            .map(|entry| Seen {
                place: folder.child(&entry.name),
                is_dir: Some(entry.is_dir),
                size: (!entry.is_dir && !self.live).then_some(entry.size),
            })
            .collect()
    }

    /// Hands a change to the disk.
    fn begin(&mut self, change: Change) {
        self.status.clear();
        self.bar = None;
        match file_ops::start(change) {
            Ok(id) => self.waits = Some(id),
            Err(why) => self.bar = Some(Bar::Said(why)),
        }
    }

    /// Text of the row that the person renames.
    pub fn new_name(&mut self) -> Option<&mut String> {
        self.rename.as_mut().map(|(_, text)| text)
    }

    /// Ends the typing. The row gets its new name.
    fn finish_name(&mut self) {
        let Some((name, new)) = self.rename.take() else { return };
        let item = self.place().zip(self.entries.iter().find(|entry| entry.name == name)).map(|(folder, entry)| Seen {
            place: folder.child(&name),
            is_dir: Some(entry.is_dir),
            size: (!entry.is_dir && !self.live).then_some(entry.size),
        });
        if let Some(item) = item.filter(|_| new != name && !new.trim().is_empty()) {
            self.begin(Change::Rename { item, name: new });
        }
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
        // Empty Trash deletes hidden files too, so the Trash shows them. The rest of a copy takes space.
        let all = self.show_hidden || self.level == Level::Trash;
        self.entries.iter().filter(move |e| all || !e.name.starts_with('.') || is_unfinished(&e.name))
    }

    /// Action that opens the selected row.
    pub fn open_selected(&self) -> Option<UiAction> {
        // The preview and its path follow the selection one step later.
        let one = self.selection.names().len() == 1;
        let entry = self.visible().find(|e| if one { self.selection.has(&e.name) } else { self.path_of(e) == self.selected_path })?;
        Some(open_action(self.path_of(entry), entry.is_dir))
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

/// The disks of the sidebar.
#[derive(Clone, Copy, PartialEq)]
pub struct Disks {
    /// Number of disks of each kind: Linux, Windows, CranOS storage, boot volume.
    inside: [usize; 4],
    /// Changes with the rows of [`sticks::rows`].
    sticks: u32,
}

/// Disks that CranOS has found.
pub fn disks(s: &UiShared) -> Disks {
    Disks { inside: [s.ext4_count, s.ntfs_count, crate::fat32::data_count(), s.esp_count.min(1)], sticks: sticks::revision() }
}

/// Disk in the sidebar.
struct Volume {
    root: String,
    name: String,
    symbol: Symbol,
    /// The volume of a stick that a person can eject.
    eject: Option<String>,
}

impl Volume {
    /// CranOS needs this place for itself. A person has nothing to do there.
    fn is_system(&self) -> bool {
        matches!(self.symbol, Symbol::Bolt | Symbol::Chip)
    }
}

/// Name of the volume `root`, like `vol0` or `esp0`. A volume without a known kind has the name "Disk".
pub fn volume_name(root: &str) -> &'static str {
    match root.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "vol" => "Linux Disk",
        "ntfs" => "Windows Disk",
        "data" => "CranOS Storage",
        "esp" => "Boot Volume",
        "usb" => "USB Stick",
        _ => "Disk",
    }
}

/// Disks in the order of the sidebar.
fn volumes(disks: Disks, sticks: Vec<StickRow>) -> Vec<Volume> {
    let [linux, windows, data, boot] = disks.inside;
    let mut out = Vec::new();
    let mut add = |count: usize, kind: &str, symbol, root: &dyn Fn(usize) -> String| {
        let name = volume_name(kind);
        for index in 0..count {
            let name = if count > 1 { format!("{name} {}", index + 1) } else { String::from(name) };
            out.push(Volume { root: root(index), name, symbol, eject: None });
        }
    };
    add(linux, "vol", Symbol::Drive, &|i| format!("vol{i}:/"));
    add(windows, "ntfs", Symbol::Windows, &|i| format!("/ntfs{i}/"));
    add(data, "data", Symbol::Box, &|i| format!("/data{i}/"));
    add(boot, "esp", Symbol::Bolt, &|_| String::from("/esp0/"));
    out.extend(sticks.into_iter().map(|row| Volume {
        root: format!("/{}/", row.vol),
        name: row.title,
        symbol: Symbol::Stick,
        eject: (!row.ends).then_some(row.vol),
    }));
    out.push(Volume { root: "/ram".into(), name: "Memory".into(), symbol: Symbol::Chip, eject: None });
    out
}

/// Shows the Home folder from the last time. CranOS looks for another one, or makes one, only when the
/// person opens the window.
pub fn load_first(s: &mut UiShared) {
    // The person can open a folder before this.
    if !s.files.is_new() || REQUEST.lock().look.is_running() {
        return;
    }
    s.files.opens_home = true;
    ask(s, async move {
        let Some(home) = user_folder::look().await else { return Found::First(None) };
        let path = home.shown();
        let listing = read_later(|| crate::desktop::list_any_dir(&path)).await;
        Found::First(listing.ok().map(|entries| (path, entries)))
    });
}

/// The part of the Home folder that a path names before CranOS knows the disk.
fn part_of(path: &str) -> Option<Part> {
    let name = path.strip_prefix(HOME)?;
    [Part::Home, Part::Documents, Part::Downloads, Part::Pictures].into_iter().find(|part| part.name() == name || name.is_empty())
}

/// The path for the sidebar.
fn path_to(part: Part) -> String {
    if part == Part::Home { HOME.into() } else { format!("{HOME}{}", part.name()) }
}

/// Finds a part of the Home folder on its disk. Another path stays as it is.
async fn resolve(path: String, make_new: bool) -> Result<String, Absent> {
    match part_of(&path) {
        Some(part) => user_folder::find(part, make_new).await.map(|place| place.shown()),
        None => Ok(path),
    }
}

/// Full form of the short names `/data` and `/esp`, and one form for the two names of a stick.
fn full_path(path: &str) -> String {
    if let Some((vol, rest)) = path.split_once(":/")
        && is_stick(vol)
    {
        return format!("/{vol}/{rest}");
    }
    for (short, full) in [("/data", "/data0"), ("/esp", "/esp0")] {
        if let Some(rest) = path.strip_prefix(short)
            && (rest.is_empty() || rest.starts_with('/'))
        {
            return format!("{full}{rest}");
        }
    }
    String::from(path)
}

/// True when the folder above `path` can be read and has no entry with this name.
fn is_missing(path: &str) -> bool {
    let parent = crate::desktop::parent_dir(path);
    if parent.trim_end_matches('/') == path.trim_end_matches('/') {
        return false;
    }
    match crate::desktop::list_any_dir(&parent) {
        Ok(entries) => !entries.iter().any(|entry| entry.name == last_name(path)),
        Err(_) => is_missing(&parent),
    }
}

/// Programs that keep their files, for the places with their downloads.
fn programs() -> Vec<Program> {
    crate::live_window::catalog()
        .iter()
        .filter_map(|entry| {
            let home = match (&entry.home_dir, &entry.home) {
                (Some(path), _) => Home::Folder(path.clone()),
                (None, Some(id)) => Home::Volume(format!("{id:?}")),
                (None, None) => return None,
            };
            Some(Program { label: entry.label.clone(), home })
        })
        .collect()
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

/// Apps that can open the selected file, and the choice of the app that always opens this kind.
fn open_with(shared: &UiHandle, path: &str, found: &IntentResolution, has_model: bool) -> Vec<MenuItem> {
    let mut items = vec![MenuItem::Title(String::from("Open With"))];
    for (index, app) in found.candidates.iter().enumerate() {
        let action = UiAction::FilesOpenWith { path: String::from(path), target: app.target.clone() };
        let usable = has_model || app.target != IntentTarget::Native(NativeHandler::AiChat);
        items.push(
            command(shared, &format!("files:with:{index}"), app.label.clone(), move |s| s.actions.push(action.clone()))
                .enabled(usable)
                .into(),
        );
    }
    items.push(MenuItem::Separator);
    items.push(MenuItem::Title(format!("Always Open {} Files With", found.media.category())));
    let (media, verb) = (found.media, found.verb);
    for (index, app) in found.candidates.iter().enumerate() {
        let action = UiAction::FilesSetDefault { media, verb, target: app.target.clone() };
        items.push(
            command(shared, &format!("files:always:{index}"), app.label.clone(), move |s| s.actions.push(action.clone()))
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

/// Text for a number of items in a command.
fn these(count: usize) -> String {
    if count > 1 { format!("{count} Items") } else { String::new() }
}

/// Command with the number of its items, like "Copy 3 Items".
fn with_count(command: &str, count: usize) -> String {
    if count > 1 { format!("{command} {}", these(count)) } else { command.into() }
}

/// Adds the reason to a block of commands that nobody can use.
fn with_reason(mut items: Vec<MenuItem>, why: Option<String>) -> Vec<MenuItem> {
    if let Some(why) = why {
        items.push(MenuItem::Separator);
        items.push(MenuItem::Note(why));
    }
    items
}

/// Commands for the selected rows.
fn item_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let count = state.selection.names().len();
    // A place that is no disk of the service has no items for a change. The window knows the reason.
    let places: Vec<DiskPlace> = state.chosen().into_iter().map(|item| item.place).collect();
    let closed = places.first().map_or_else(|| state.closed.clone(), |place| file_ops::closed(place.vol()));
    let mut items = Vec::new();
    if let Some(open) = state.open_selected().filter(|_| count == 1) {
        items.push(command(shared, "files:menu:open", "Open", move |s| s.actions.push(open.clone())).into());
        items.push(MenuItem::Separator);
    }
    match state.level {
        Level::Folder => {
            let closed_here = closed.clone().or_else(|| state.place().and_then(|folder| file_ops::refuses_new(&folder)));
            let why = closed.or_else(|| file_ops::refusal(&places));
            items.push(
                command(shared, "files:menu:rename", "Rename", start_rename).hint("F2").enabled(why.is_none() && count == 1).into(),
            );
            let source = places.first().map_or_else(|| state.closed.clone(), |place| file_ops::closed_source(place.vol()));
            let copy = command(shared, "files:menu:copy", with_count("Copy", count), |s| keep(s, Way::Copy));
            items.push(copy.hint("Ctrl+C").enabled(source.is_none()).into());
            let cut = command(shared, "files:menu:cut", with_count("Cut", count), |s| keep(s, Way::Move));
            items.push(cut.hint("Ctrl+X").enabled(why.is_none() && source.is_none()).into());
            let double = command(shared, "files:menu:duplicate", with_count("Duplicate", count), duplicate);
            items.push(double.hint("Ctrl+D").enabled(closed_here.is_none() && source.is_none()).into());
            items.push(MenuItem::Separator);
            let label = if count > 1 { format!("Move {} to Trash", these(count)) } else { "Move to Trash".into() };
            items.push(command(shared, "files:menu:trash", label, move_to_trash).hint("Del").enabled(why.is_none()).into());
            with_reason(items, why.or(source))
        }
        Level::Trash => {
            let label = if count > 1 { format!("Put Back {}", these(count)) } else { "Put Back".into() };
            items.push(command(shared, "files:menu:back", label, put_back).enabled(closed.is_none()).into());
            items.push(empty_command(shared, closed.is_none()));
            with_reason(items, closed)
        }
        Level::InTrash => with_reason(items, Some("Put back the whole folder from the Trash to change its files.".into())),
    }
}

fn empty_command(shared: &UiHandle, enabled: bool) -> MenuItem {
    command(shared, "files:menu:empty", "Empty Trash...", ask_empty).enabled(enabled).into()
}

/// Commands for the folder, above the settings of the list.
fn space_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
    let mut items = match state.level {
        Level::Folder => {
            let folder = state.place();
            let why = match &folder {
                Some(folder) => file_ops::closed(folder.vol()).or_else(|| file_ops::refuses_new(folder)),
                None => state.closed.clone(),
            };
            let new = command(shared, "files:menu:new", "New Folder", new_folder).hint("Ctrl+Shift+N").enabled(why.is_none());
            let clip = state.clip.as_ref();
            let label = with_count("Paste", clip.map_or(0, |(_, items)| items.len()));
            let paste = command(shared, "files:menu:paste", label, paste).hint("Ctrl+V").enabled(why.is_none() && clip.is_some());
            with_reason(vec![new.into(), paste.into()], why)
        }
        Level::Trash => with_reason(vec![empty_command(shared, state.closed.is_none() && !state.entries.is_empty())], state.closed.clone()),
        Level::InTrash => Vec::new(),
    };
    if !items.is_empty() {
        items.push(MenuItem::Separator);
    }
    items.push(command(shared, "files:menu:all", "Select All", select_all).hint("Ctrl+A").into());
    items.extend(folder_menu(shared, state));
    items
}

fn new_folder(s: &mut UiShared) {
    match s.files.place() {
        Some(folder) => s.files.begin(Change::NewFolder { folder, name: None }),
        None => s.files.bar = s.files.closed.clone().map(Bar::Said),
    }
}

/// The selected items. In a folder that no disk of the service holds, the bar says why there are none.
fn take_chosen(s: &mut UiShared) -> Vec<Seen> {
    let items = s.files.chosen();
    if items.is_empty() && !s.files.selection.names().is_empty() {
        s.files.bar = s.files.closed.clone().map(Bar::Said);
    }
    items
}

/// Lets the person type a new name in the selected row.
fn start_rename(s: &mut UiShared) {
    let chosen = take_chosen(s);
    let [item] = chosen.as_slice() else { return };
    let why = file_ops::closed(item.place.vol()).or_else(|| file_ops::refusal(core::slice::from_ref(&item.place)));
    if let Some(why) = why {
        s.files.bar = Some(Bar::Said(why));
        return;
    }
    let name = item.place.name();
    s.files.rename = Some((name.into(), name.into()));
    s.desktop.active_input = InputTarget::FilesName;
    s.field = (InputTarget::FilesName, names::selected(name, item.is_dir == Some(true)));
    s.caret_visible = true;
}

fn move_to_trash(s: &mut UiShared) {
    let items = take_chosen(s);
    if !items.is_empty() {
        s.files.begin(Change::Trash { items, date: file_ops::date() });
    }
}

/// Keeps the selected items for Paste. The disk does not change yet.
fn keep(s: &mut UiShared, way: Way) {
    let items = take_chosen(s);
    let Some(first) = items.first() else { return };
    let mut why = file_ops::closed_source(first.place.vol());
    if way == Way::Move {
        let places: Vec<DiskPlace> = items.iter().map(|item| item.place.clone()).collect();
        why = why.or_else(|| file_ops::closed(first.place.vol())).or_else(|| file_ops::refusal(&places));
    }
    if let Some(why) = why {
        s.files.bar = Some(Bar::Said(why));
        return;
    }
    let names = ui_kit::counted(items.len(), "item", "items");
    let done = if way == Way::Copy { "copied" } else { "cut" };
    s.files.status = format!("{names} {done}. Open a folder and paste.");
    s.files.clip = Some((way, items));
}

/// Puts the copied or cut items into the folder of the window.
fn paste(s: &mut UiShared) {
    let (Some((way, items)), Some(to)) = (s.files.clip.clone(), s.files.place()) else { return };
    s.files.begin(Change::Transfer { items, to, way, clash: None, date: file_ops::date() });
}

/// Makes a second item beside each selected one.
fn duplicate(s: &mut UiShared) {
    let (items, Some(to)) = (take_chosen(s), s.files.place()) else { return };
    if !items.is_empty() {
        s.files.begin(Change::Transfer { items, to, way: Way::Copy, clash: None, date: file_ops::date() });
    }
}

/// Buttons for a folder that has some of the names already.
fn answers(change: &Change, shared: &UiHandle) -> Vec<(&'static str, String, ButtonKind, Action)> {
    let Change::Transfer { items, .. } = change else { return Vec::new() };
    let answer = |answer: Clash| {
        let mut change = change.clone();
        if let Change::Transfer { clash, .. } = &mut change {
            *clash = Some(answer);
        }
        edit(shared, move |s| s.files.begin(change.clone()))
    };
    let mut buttons = vec![("files:cancel", "Cancel".into(), ButtonKind::Normal, edit(shared, |s| s.files.bar = None))];
    // Without the only item nothing is left to do. Cancel does the same.
    if items.len() > 1 {
        buttons.push(("files:skip", "Skip".into(), ButtonKind::Normal, answer(Clash::Skip)));
    }
    buttons.push(("files:replace", "Replace".into(), ButtonKind::Normal, answer(Clash::Replace)));
    buttons.push(("files:both", "Keep Both".into(), ButtonKind::Primary, answer(Clash::KeepBoth)));
    buttons
}

fn put_back(s: &mut UiShared) {
    let items = s.files.chosen();
    if !items.is_empty() {
        s.files.begin(Change::PutBack { items });
    }
}

/// Asks before the items are gone.
fn ask_empty(s: &mut UiShared) {
    s.files.bar = Some(Bar::Delete(s.files.entries.len()));
}

fn select_all(s: &mut UiShared) {
    s.files.change_selection(|selection, rows| *selection = Selection::many(rows.iter().map(|name| String::from(*name))));
    let action = s.files.follow_selection();
    s.actions.extend(action);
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
        command(shared, "files:system", "Show System Disks", |s| s.files.show_system = !s.files.show_system)
            .checked(state.show_system)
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
    if state.selection.names().len() > 1 {
        return None;
    }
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
        other_apps: open_menu(shared, move |shared| open_with(shared, &menu_path, &menu_found, has_model)),
    })
}

/// Bar above the list.
fn notice(state: &FilesUiState, shared: &UiHandle) -> Option<Notice> {
    let dismiss = || edit(shared, |s| s.files.bar = None);
    if let Some(work) = &state.work {
        let progress = &work.progress;
        let size = cranos_shell::files::bytes_text;
        let done = match (progress.all, progress.done) {
            (0, 0) => String::new(),
            (0, done) => format!("{done} done. "),
            // A file can grow during its copy.
            (all, _) => format!("{} of {}. ", size(progress.bytes), size(all.max(progress.bytes))),
        };
        return Some(Notice {
            text: work.doing.into(),
            detail: format!("{done}{}", progress.name),
            part: (progress.all > 0).then(|| progress.bytes as f32 / progress.all as f32),
            buttons: vec![("files:stop", "Stop".into(), ButtonKind::Normal, Action::new(file_ops::stop))],
        });
    }
    match &state.bar {
        Some(Bar::Delete(count)) => {
            let vol = state.place()?.vol().to_string();
            let empty = edit(shared, move |s| s.files.begin(Change::EmptyTrash { vol: vol.clone() }));
            let one = *count == 1;
            Some(Notice {
                text: format!("Delete {} for good? You cannot bring {} back.", ui_kit::counted(*count, "item", "items"), if one { "it" } else { "them" }),
                detail: String::new(),
                part: None,
                buttons: vec![
                    ("files:keep", "Cancel".into(), ButtonKind::Normal, dismiss()),
                    ("files:delete", "Delete".into(), ButtonKind::Destructive, empty),
                ],
            })
        }
        Some(Bar::Taken(change, text)) => Some(Notice {
            text: format!("{text}."),
            detail: "Replace moves the old item to the Trash.".into(),
            part: None,
            buttons: answers(change, shared),
        }),
        Some(Bar::Allow(change, vol, text)) => {
            let (change, vol) = (change.clone(), vol.clone());
            let allow = edit(shared, move |s| match sticks::allow(&vol) {
                Ok(()) => s.files.begin(change.clone()),
                Err(why) => s.files.bar = Some(Bar::Said(why)),
            });
            Some(Notice {
                text: text.clone(),
                detail: String::new(),
                part: None,
                buttons: vec![
                    ("files:refuse", "Cancel".into(), ButtonKind::Normal, dismiss()),
                    ("files:allow", "Allow".into(), ButtonKind::Normal, allow),
                ],
            })
        }
        Some(Bar::Said(text)) => Some(Notice {
            text: text.clone(),
            detail: String::new(),
            part: None,
            buttons: vec![("files:dismiss", "OK".into(), ButtonKind::Normal, dismiss())],
        }),
        None if state.absent.is_some() => {
            let absent = state.absent.clone()?;
            let make = edit(shared, |s| show_folder(s, HOME.into(), true));
            let button = absent.can_make.then(|| ("files:own:make", "Make New Folder".into(), ButtonKind::Normal, make));
            Some(Notice { text: absent.text, detail: absent.detail, part: None, buttons: button.into_iter().collect() })
        }
        None if state.level == Level::Trash && !state.entries.is_empty() && state.closed.is_none() => Some(Notice {
            text: "Items stay here until you empty the Trash.".into(),
            detail: String::new(),
            part: None,
            buttons: vec![("files:empty", "Empty Trash...".into(), ButtonKind::Normal, edit(shared, ask_empty))],
        }),
        None => None,
    }
}

/// Places with the downloads of the programs.
fn download_places(state: &FilesUiState, here: Option<&DiskPlace>, shared: &UiHandle) -> Vec<Place> {
    state
        .downloads
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let (selected, open) = match &row.target {
                Target::Folder(home) => {
                    let folder = home.child(DOWNLOADS);
                    (here.is_some_and(|here| folder.holds(here)), act(shared, UiAction::FilesNavigate(folder.shown())))
                }
                Target::Hidden(why) => {
                    let why = why.clone();
                    (false, edit(shared, move |s| s.files.bar = Some(Bar::Said(why.clone()))))
                }
            };
            Place { tag: format!("files:downloads:{index}"), name: row.label.clone(), symbol: Symbol::Download, selected, open, eject: None }
        })
        .collect()
}

/// The disk of a path.
fn volume_of<'a>(volumes: &'a [Volume], path: &str) -> Option<&'a Volume> {
    let here = format!("{}/", full_path(path).trim_end_matches('/'));
    volumes.iter().find(|volume| here.starts_with(&format!("{}/", volume.root.trim_end_matches('/'))))
}

/// The disk and the folders down to the folder of the window, each with its path.
fn steps(state: &FilesUiState, volume: Option<&Volume>) -> Vec<(String, String)> {
    let (root, name) = volume.map_or(("/", "Files"), |v| (v.root.as_str(), v.name.as_str()));
    let mut steps = crumbs(&full_path(&state.current_path), root);
    if state.level != Level::Folder && steps.len() > 2 {
        // The person sees one folder in place of the two folders of the Trash.
        steps.remove(1);
        steps[1].0 = "Trash".into();
    }
    steps[0].0 = name.into();
    steps
}

/// The disks with the Home folder in front of them. A path in the Home folder starts there and not at
/// its disk.
fn roots(disks: Disks) -> Vec<Volume> {
    let root = user_folder::known().map_or_else(|| HOME.into(), |home| home.shown());
    let home = Volume { root, name: Part::Home.name().into(), symbol: Symbol::Home, eject: None };
    let mut roots = volumes(disks, sticks::rows());
    roots.insert(0, home);
    roots
}

/// The rows of the sidebar for the files of the person.
fn home_places(state: &FilesUiState, here: Option<&DiskPlace>, shared: &UiHandle) -> Vec<Place> {
    let home = user_folder::known();
    let is_in = |part: Part| {
        let Some(home) = &home else { return part == Part::Home && state.current_path == HOME };
        state.level == Level::Folder && here.is_some_and(|here| part.place(home.vol()).holds(here))
    };
    let rows = [(Part::Documents, Symbol::Document), (Part::Downloads, Symbol::Download)];
    let in_row = rows.iter().any(|(part, _)| is_in(*part));
    core::iter::once((Part::Home, Symbol::Home))
        .chain(rows)
        .map(|(part, symbol)| Place {
            tag: format!("files:own:{}", part.name().to_ascii_lowercase()),
            name: part.name().into(),
            symbol,
            selected: is_in(part) && !(part == Part::Home && in_row),
            open: act(shared, UiAction::FilesNavigate(path_to(part))),
            eject: None,
        })
        .collect()
}

/// Text in the title bar, like `PHOTOS/pictures`.
pub fn title(state: &FilesUiState, disks: Disks) -> String {
    let volumes = roots(disks);
    let names: Vec<String> = steps(state, volume_of(&volumes, &state.current_path)).into_iter().map(|(name, _)| name).collect();
    names.join("/")
}

/// The Trash behind the last row of the sidebar: the one of this disk, or else the one of the first
/// Linux disk. So the row stays in its place when a person looks at a disk without a Trash.
fn trash_place(state: &FilesUiState, here: Option<&DiskPlace>, disks: Disks) -> Option<DiskPlace> {
    match here {
        Some(here) if state.closed.is_none() || state.level != Level::Folder => Some(trash_files(here.vol())),
        _ => user_folder::known().map(|home| trash_files(home.vol())).or_else(|| (disks.inside[0] > 0).then(|| trash_files("vol0"))),
    }
}

fn browser(state: &FilesUiState, disks: Disks, cursors: Cursors, has_model: bool, shared: &UiHandle) -> Browser {
    let volumes = roots(disks);
    let volume = volume_of(&volumes, &state.current_path);
    let place = state.place();
    let downloads = download_places(state, place.as_ref(), shared);
    let in_downloads = downloads.iter().any(|place| place.selected);
    let is_here = |v: &Volume| volume.is_some_and(|here| here.root == v.root);
    let mut places = home_places(state, place.as_ref(), shared);
    let rows = volumes[1..].iter().filter(|v| !v.is_system() || state.show_system || is_here(v));
    places.extend(rows.map(|v| Place {
            tag: format!("files:place:{}", v.root.trim_matches(['/', ':'])),
            name: v.name.clone(),
            symbol: v.symbol,
            selected: state.level == Level::Folder && !in_downloads && is_here(v),
            open: act(shared, UiAction::FilesNavigate(v.root.clone())),
            eject: v.eject.clone().map(|vol| edit(shared, move |_| sticks::start_eject(&vol))),
        }));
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

    let path: Vec<(String, Action)> =
        steps(state, volume).into_iter().map(|(name, full)| (name, act(shared, UiAction::FilesNavigate(full)))).collect();

    let items: Vec<Item> = state
        .visible()
        .map(|entry| {
            let media = media_of(entry);
            Item {
                name: entry.name.clone(),
                kind: kind_of(media),
                kind_name: if is_unfinished(&entry.name) { "Unfinished copy" } else { media.category() },
                bytes: (!entry.is_dir).then_some(entry.size),
                selected: state.selection.has(&entry.name) || (state.selection.names().is_empty() && state.path_of(entry) == state.selected_path),
                edit: state.rename.as_ref().filter(|(name, _)| *name == entry.name).map(|(_, text)| (text.clone(), cursors.name, ui_kit::type_into(&shared.0, InputTarget::FilesName))),
            }
        })
        .collect();
    let hidden = state.entries.len() - items.len();
    let chosen = state.selection.names().len();
    let matches = match &state.search {
        Some(FilesSearch::Hits(hits)) => Some(hits.len()),
        _ => None,
    };
    let status = if state.status.is_empty() { footer(items.len(), hidden, chosen, matches) } else { state.status.clone() };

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
    let step = |step: Step| state.step_target(step).map(|_| act(shared, UiAction::FilesStep(step)));
    Browser {
        places: vec![("Locations", places), ("Program Downloads", downloads)],
        title: path.last().map_or_else(String::new, |(name, _)| name.clone()),
        back: step(Step::Back),
        forward: step(Step::Forward),
        up: path.len().checked_sub(2).map(|above| path[above].1.clone()),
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

/// Opens a menu for the state of the window at the time of the click.
fn menu_now(shared: &UiHandle, items: fn(&UiHandle, &FilesUiState) -> Vec<MenuItem>) -> Action {
    open_menu(shared, move |shared| {
        let state = shared.0.borrow().files.clone();
        items(shared, &state)
    })
}

fn press_row(shared: &UiHandle, name: &str, press: Press) {
    let mut s = shared.0.borrow_mut();
    let Some((path, is_dir)) = s.files.visible().find(|entry| entry.name == name).map(|entry| (s.files.path_of(entry), entry.is_dir)) else {
        return;
    };
    if press == Press::Pick(Pick::One) && s.files.rename.as_ref().is_some_and(|(row, _)| row == name) {
        return;
    }
    s.files.finish_name();
    s.desktop.active_input = InputTarget::None;
    match press {
        Press::Pick(how) => {
            let second = s.files.second_click(&path, crate::cpu::now_nanos());
            s.files.change_selection(|selection, rows| selection.pick(rows, name, how));
            let action = if how == Pick::One && second { Some(open_action(path, is_dir)) } else { s.files.follow_selection() };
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
    BrowserView(browser(&state, disks, cursors, has_model, &shared), width, list_scroll, preview_scroll);
}

/// What the window waits for.
enum Found {
    Folder { path: String, step: Option<Step>, listing: Result<Vec<FsDirEntry>, Bar> },
    /// The Home folder from the last time.
    First(Option<(String, Vec<FsDirEntry>)>),
    /// The person has no Home folder.
    NoHome(Absent),
    File { path: String, preview: Result<FilePreview, String> },
}

/// The last request of the person. A new one replaces it.
struct Request {
    look: Look<Found>,
    since: u64,
    /// The window says that it waits.
    shown: bool,
}

static REQUEST: SpinMutex<Request> = SpinMutex::new(Request { look: Look::new(), since: 0, shown: false });
/// The window says that it waits after this time.
const SHOW_WAIT_NS: u64 = 300_000_000;
const WAITS: &str = "Reading the disk...";

/// Reads a disk beside the desktop. A fast disk answers at once.
fn ask(s: &mut UiShared, work: impl Future<Output = Found> + Send + 'static) {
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
            s.files.status = WAITS.into();
            s.notify();
        }
        if found.is_none() {
            return request.look.is_running();
        }
        found
    };
    match found {
        Some(Found::Folder { path, step: None, listing: Ok(entries) }) => {
            s.files.enter(path, entries);
            s.scroll_app_to_top(AppId::Files);
        }
        Some(Found::Folder { path, step: Some(step), listing: Ok(entries) }) => {
            if s.files.step_target(step) == Some(&path) {
                s.files.step(step, entries);
                s.scroll_app_to_top(AppId::Files);
            }
        }
        Some(Found::Folder { listing: Err(bar), .. }) => s.files.bar = Some(bar),
        Some(Found::First(Some((path, entries)))) if s.files.is_new() => s.files.show(path, entries),
        Some(Found::NoHome(absent)) => {
            s.files.enter(HOME.into(), Vec::new());
            s.files.closed = Some(absent.text.clone());
            s.files.absent = Some(absent);
        }
        // Another row or no row can have the selection now.
        Some(Found::File { path, preview }) if s.files.selected_path == path => match preview {
            Ok(FilePreview { resolution, text }) => {
                s.files.intent_resolution = Some(resolution);
                match text {
                    Ok(text) => (s.files.preview_path, s.files.preview_text) = (path, text),
                    Err(e) => s.files.status = format!("Error: {e}"),
                }
                if let Some(scroll) = s.files_preview_scroll {
                    scroll.scroll_to(0.0);
                }
            }
            Err(e) => s.files.status = format!("Error: {e}"),
        },
        _ => {}
    }
    s.notify();
    false
}

/// The storage service of a stick starts when somebody looks into the stick.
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
    if s.files.clip.as_ref().is_some_and(|(_, items)| items.first().is_some_and(|item| gone(item.place.vol()))) {
        s.files.clip = None;
    }
    if !DiskPlace::parse(&full_path(&s.files.current_path)).is_ok_and(|place| gone(place.vol())) {
        return;
    }
    s.files.bar = None;
    s.files.search = None;
    s.files.reading = false;
    s.files.enter(HOME.into(), Vec::new());
    s.files.status = "The USB stick is not there any more.".into();
    s.actions.push(UiAction::FilesNavigate(HOME.into()));
}

/// Reads a folder. The Trash is empty before its first item, and a program without a download has no
/// folder for them.
fn read_folder(path: &str) -> Result<Vec<FsDirEntry>, Bar> {
    crate::desktop::list_any_dir(path).or_else(|error| {
        let place = DiskPlace::parse(&full_path(path)).ok();
        match place {
            Some(place) if trash_files(place.vol()) == place && is_missing(path) => Ok(Vec::new()),
            Some(place) if place.name() == DOWNLOADS && is_missing(path) => Err(Bar::Said("This program has saved no downloads yet.".into())),
            _ => Err(Bar::Said(format!("The folder did not open: {error}"))),
        }
    })
}

/// Shows a folder.
pub fn navigate(shared: &Rc<RefCell<UiShared>>, path: String) {
    show_folder(&mut shared.borrow_mut(), path, false);
}

/// With `make_new` the person wants a new Home folder, although the disk with the old one is away.
fn show_folder(s: &mut UiShared, path: String, make_new: bool) {
    ask(s, async move {
        let path = match resolve(path, make_new).await {
            Ok(path) => path,
            Err(absent) => return Found::NoHome(absent),
        };
        let listing = match open_stick(&path).await {
            Ok(()) => read_later(|| read_folder(&path)).await,
            Err(why) => Err(why),
        };
        Found::Folder { path, step: None, listing }
    });
}

/// Runs a step of the history. The folder can be gone, then the window stays where it is.
pub fn step(shared: &UiHandle, step: Step) {
    let mut s = shared.0.borrow_mut();
    let Some(path) = s.files.step_target(step).cloned() else { return };
    ask(&mut s, async move {
        let listing = match open_stick(&path).await {
            Ok(()) => read_later(|| read_folder(&path)).await,
            Err(why) => Err(why),
        };
        Found::Folder { path, step: Some(step), listing }
    });
}

/// Selects a row. A file shows its first lines beside the list.
pub fn select(path: &str, shared: &Rc<RefCell<UiShared>>) {
    let mut s = shared.borrow_mut();
    // This closes menus, but not the one of this row.
    let menu = s.desktop.choices.take();
    s.desktop.open_or_focus(AppId::Files);
    s.desktop.choices = menu;
    let is_dir = s.files.entries.iter().any(|e| e.is_dir && s.files.path_of(e) == path);
    s.files.forget_preview();
    s.files.selected_path = String::from(path);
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

/// Moves the selection with an arrow key.
fn arrow(s: &mut UiShared, down: bool, shift: bool) {
    let how = Pick::of(false, shift);
    if let Some(row) = s.files.change_selection(|selection, rows| selection.step(rows, down, how)) {
        s.desktop.active_input = InputTarget::None;
        reveal(s, row);
        let action = s.files.follow_selection();
        s.actions.extend(action);
    }
}

/// Scrolls the list until it shows a row.
fn reveal(s: &UiShared, row: usize) {
    let Some(list) = s.files_list_scroll else { return };
    let shown = list.with_layout_info(|info| {
        let last = info.visible_items_info.len().saturating_sub(2);
        info.visible_items_info.first().is_some_and(|first| first.index < row || (first.index == row && first.offset >= 0.0))
            && info.visible_items_info.get(last).is_some_and(|item| item.index >= row)
    });
    if shown != Some(true) {
        list.scroll_to_item(row, 0.0);
    }
}

/// Key for the list or for the name of a row. Returns false when the window does not use it.
pub fn key(shared: &Rc<RefCell<UiShared>>, key: KeyCode, ctrl: bool, alt: bool, shift: bool) -> bool {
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
        KeyCode::Char('n' | 'N') if ctrl && shift && s.files.level == Level::Folder => new_folder(&mut s),
        KeyCode::Char('a' | 'A') if ctrl => select_all(&mut s),
        KeyCode::Char('c' | 'C') if ctrl && s.files.level == Level::Folder => keep(&mut s, Way::Copy),
        KeyCode::Char('x' | 'X') if ctrl && s.files.level == Level::Folder => keep(&mut s, Way::Move),
        KeyCode::Char('v' | 'V') if ctrl && s.files.level == Level::Folder => paste(&mut s),
        KeyCode::Char('d' | 'D') if ctrl && s.files.level == Level::Folder => duplicate(&mut s),
        KeyCode::Escape if s.files.bar.is_some() => s.files.bar = None,
        // No key answers these questions. One answer deletes files for good.
        KeyCode::Enter | KeyCode::Char(' ') if matches!(s.files.bar, Some(Bar::Delete(_) | Bar::Taken(..) | Bar::Allow(..))) => {}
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
        if let (Ok(done), Change::Transfer { way: Way::Move, items, .. }) = (&report.result, &report.change)
            && done.asks.is_empty()
            && done.allow.is_none()
            && s.files.clip.as_ref().is_some_and(|(way, clip)| *way == Way::Move && clip == items)
        {
            s.files.clip = None;
        }
        if mine {
            s.files.waits = None;
            if let (Ok(done), Some(here)) = (&report.result, &here) {
                let names = done.places.iter().filter(|place| place.parent() == *here).map(|place| String::from(place.name())).collect();
                s.files.next = Some((names, matches!(report.change, Change::NewFolder { name: None, .. })));
            }
        }
        let text = match report.result {
            Ok(done) => {
                if let (true, Some(vol)) = (mine, &done.allow) {
                    s.files.bar = Some(Bar::Allow(report.change.clone(), vol.clone(), done.message.clone()));
                } else if mine && !done.asks.is_empty() {
                    s.files.bar = Some(Bar::Taken(report.change.clone(), done.message.clone()));
                } else if mine {
                    s.files.status = done.message.clone();
                }
                done.message
            }
            Err(why) => {
                if mine {
                    s.files.bar = Some(Bar::Said(why.clone()));
                }
                why
            }
        };
        if mine && !shown {
            s.desktop.show_toast(text, now);
        }
        if let Some(here) = here.filter(|here| report.change.touches(here.vol())) {
            file_ops::ask_look(here, true);
        }
        s.notify();
    }
    if let Some(look) = step.look {
        take_look(&mut s, look);
    }
    let reads = poll_request(&mut s);
    // The first look at the window. CranOS starts the file service and makes the folder now.
    if s.files.opens_home && !reads && s.files.is_new() && s.desktop.is_visible(AppId::Files) {
        s.files.opens_home = false;
        show_folder(&mut s, HOME.into(), false);
    }
    show_work(&mut s, now);
    // Another window has the keyboard now, so the name is ready.
    if s.files.rename.is_some() && s.desktop.active_input != InputTarget::FilesName {
        s.files.finish_name();
        s.notify();
    }
    if s.desktop.is_visible(AppId::Files) && now.saturating_sub(SETTLED.load(Ordering::Relaxed)) >= SETTLE_NS {
        SETTLED.store(now, Ordering::Relaxed);
        settle(&mut s);
    }
    step.busy || reads
}

/// Time of the last call of [`settle`].
static SETTLED: AtomicU64 = AtomicU64::new(0);

/// Reads the facts that change without the window: the state of the disk and the programs.
fn settle(s: &mut UiShared) {
    let before = (s.files.level, s.files.live, s.files.closed.clone());
    let live = s.files.live;
    s.files.locate();
    // The list on the screen does not change here, so its reader stays the same.
    s.files.live = live;
    let downloads = downloads::rows(&programs());
    if before != (s.files.level, live, s.files.closed.clone()) || downloads != s.files.downloads {
        s.files.downloads = downloads;
        s.notify();
    }
    if let Some(here) = s.files.place().filter(|here| file_ops::wants_look(here.vol())) {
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
            s.files.refresh(entries);
            let (names, rename) = s.files.next.take().unwrap_or_default();
            if let Some(row) = names.first().and_then(|name| s.files.visible().position(|entry| entry.name == *name)) {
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

/// Shows the state of a change that runs for some time.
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
