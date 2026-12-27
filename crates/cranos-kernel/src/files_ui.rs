//! Files window: state, history, selection and menus. `cranos_shell::files` draws it and
//! `crate::file_ops` changes the disks.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::future::Future;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::compose_shell_files_hotpath::{
    match_sidebar_volume_for_path_into, resolve_disk_label_and_root_into, volume_display_name,
    write_clipboard_kept_status_into, write_delete_confirm_into, write_files_title_into,
    write_item_count_command_into, write_joined_path_into, write_prefixed_str_into,
    write_preview_detail_into, write_quoted_field_error_into, write_search_hit_place_into,
    write_search_index_title_into, write_suffixed_str_into, write_volume_numbered_name_into,
    write_volume_root_into, write_work_progress_detail_into,
};
use cranos_runtime::file_ops::downloads::{
    self, DOWNLOADS, Home, Program, Row as DownloadsRow, Target,
};
use cranos_runtime::file_ops::select::{Pick, Selection};
use cranos_runtime::file_ops::{
    Change, Clash, Place as DiskPlace, Seen, Way, is_unfinished, names, trash_files,
};
use cranos_runtime::intent::{IntentResolution, IntentTarget, MediaType, NativeHandler};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    SidebarRootsCursor, files_last_name, first_sidebar_volume_root,
    write_block_volume_id_debug_into, write_files_place_tag_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    FilesRowRefBuf, files_ui_is_double_click, files_ui_item_kind_name, files_ui_parent_crumb_index,
    files_ui_total_volume_slots,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    files_ui_can_preview_selection, files_ui_hidden_count, files_ui_normalize_crumbs_in_place,
    files_ui_progress_fraction, write_files_download_tag_into,
};
use cranos_runtime::sticks::{Row as StickRow, is_stick};
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_frame_hotpath::{
    full_path_cow, normalized_path_starts_with_root, path_matches_entry, write_prefixed_u64_into,
};
use cranos_shell::controls::{Action, ButtonKind};
use cranos_shell::files::{
    Browser, BrowserView, Hit, Item, Notice, OnRow, Place, Press, Preview, Search, crumbs, footer,
};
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

const DOUBLE_CLICK_NS: u64 = 500_000_000;
const HISTORY: usize = 64;
const SHOW_WORK_NS: u64 = 400_000_000;
const SETTLE_NS: u64 = 500_000_000;
const DEFAULT_PATH: &str = "vol0:/";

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
enum Bar {
    Delete(usize),
    Taken(Box<Change>, String),
    Said(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Level {
    #[default]
    Folder,
    Trash,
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
    rename: Option<(String, String)>,
    level: Level,
    bar: Option<Bar>,
    clip: Option<(Way, Vec<Seen>)>,
    work: Option<Running>,
    work_since: (u64, u64),
    closed: Option<String>,
    downloads: Vec<DownloadsRow>,
    downloads_gen: u64,
    live: bool,
    waits: Option<u64>,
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
    last_click: Option<(String, u64)>,
}

impl Default for FilesUiState {
    fn default() -> Self {
        Self {
            current_path: String::from(DEFAULT_PATH),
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
            downloads: Vec::new(),
            downloads_gen: 0,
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
    fn is_new(&self) -> bool {
        self.entries.is_empty() && self.current_path == DEFAULT_PATH
    }

    /// Shows a folder and remembers the last one.
    pub fn enter(&mut self, path: String, entries: Vec<FsDirEntry>) {
        if path != self.current_path {
            let prev = core::mem::replace(&mut self.current_path, path);
            self.back.push(prev);
            if self.back.len() > HISTORY {
                self.back.remove(0);
            }
            self.forward.clear();
            let current = core::mem::take(&mut self.current_path);
            self.show(current, entries);
        } else {
            self.show(path, entries);
        }
    }

    fn show(&mut self, path: String, entries: Vec<FsDirEntry>) {
        self.current_path = path;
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

    fn locate(&mut self) {
        let parsed = DiskPlace::parse(&full_path(&self.current_path));
        match parsed {
            Ok(place) => {
                let trash = trash_files(place.vol());
                self.level = if trash.holds(&place) {
                    if trash == place {
                        Level::Trash
                    } else {
                        Level::InTrash
                    }
                } else {
                    Level::Folder
                };
                self.live = crate::storage_bridge::active_service_vol(place.vol()).is_some();
                self.closed = file_ops::closed(place.vol());
            }
            Err(why) => {
                self.level = Level::Folder;
                self.live = false;
                self.closed = Some(why);
            }
        }
    }

    fn place(&self) -> Option<DiskPlace> {
        DiskPlace::parse(&full_path(&self.current_path)).ok()
    }

    // Shows a new list of the same folder. The selected rows stay selected.
    // Returns the visible row of the first newly-selected name and whether to enter inline rename.
    fn refresh(&mut self, entries: Vec<FsDirEntry>) -> Option<(usize, bool)> {
        self.entries = entries.into();
        self.live = true;
        let next_focus = self.next.take().and_then(|(names, rename)| {
            let first_row = names
                .first()
                .and_then(|first| self.visible().position(|entry| entry.name == *first));
            if !names.is_empty() {
                self.selection = Selection::many(names);
            }
            first_row.map(|row| (row, rename))
        });
        self.change_selection(|selection, rows| selection.keep(rows));
        let there = |name: &str| self.entries.iter().any(|entry| entry.name == name);
        if self.rename.as_ref().is_some_and(|(name, _)| !there(name)) {
            self.rename = None;
        }
        if !self.selection.has(last_name(&self.selected_path)) {
            self.forget_preview();
        }
        next_focus
    }

    fn change_selection<T>(&mut self, change: impl FnOnce(&mut Selection, &[&str]) -> T) -> T {
        let mut selection = core::mem::take(&mut self.selection);
        let mut rows = FilesRowRefBuf::new();
        for entry in self.visible() {
            rows.push(entry.name.as_str());
        }
        let result = change(&mut selection, rows.as_slice());
        self.selection = selection;
        result
    }

    fn follow_selection(&mut self) -> Option<UiAction> {
        let path = self.selection.lead().map(|lead| {
            let mut out = String::with_capacity(self.current_path.len() + 1 + lead.len());
            write_joined_path_into(&self.current_path, lead, &mut out);
            out
        });
        self.reading = false;
        match path {
            Some(path) if self.selection.names().len() == 1 => {
                return Some(UiAction::FilesSelect(path));
            }
            path => {
                self.forget_preview();
                self.selected_path = path.unwrap_or_default();
            }
        }
        None
    }

    fn chosen(&self) -> Vec<Seen> {
        let count = self.selection.names().len();
        if count == 0 {
            return Vec::new();
        }
        let Some(folder) = self.place() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(count);
        for entry in self.visible() {
            if self.selection.has(&entry.name) {
                out.push(Seen {
                    place: folder.child(&entry.name),
                    is_dir: Some(entry.is_dir),
                    size: (!entry.is_dir && !self.live).then_some(entry.size),
                });
            }
        }
        out
    }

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

    fn finish_name(&mut self) {
        let Some((name, new)) = self.rename.take() else {
            return;
        };
        let item = self
            .place()
            .zip(self.entries.iter().find(|entry| entry.name == name))
            .map(|(folder, entry)| Seen {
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
        let (from, to) = match step {
            Step::Back => (&mut self.back, &mut self.forward),
            Step::Forward => (&mut self.forward, &mut self.back),
        };
        if let Some(path) = from.pop() {
            let here = core::mem::take(&mut self.current_path);
            to.push(here);
            self.show(path, entries);
        }
    }

    fn path_of(&self, entry: &FsDirEntry) -> String {
        let mut out = String::with_capacity(self.current_path.len() + 1 + entry.name.len());
        write_joined_path_into(&self.current_path, &entry.name, &mut out);
        out
    }

    fn visible(&self) -> impl Iterator<Item = &FsDirEntry> {
        // Empty Trash deletes hidden files too, so the Trash shows them. The rest of a copy takes space.
        let all = self.show_hidden || self.level == Level::Trash;
        self.entries
            .iter()
            .filter(move |e| all || !e.name.starts_with('.') || is_unfinished(&e.name))
    }

    /// Action that opens the selected row.
    pub fn open_selected(&self) -> Option<UiAction> {
        // The preview and its path follow the selection one step later.
        let one = self.selection.names().len() == 1;
        let entry = self.visible().find(|e| {
            if one {
                self.selection.has(&e.name)
            } else {
                path_matches_entry(&self.current_path, &e.name, &self.selected_path)
            }
        })?;
        Some(open_action(self.path_of(entry), entry.is_dir))
    }

    fn second_click(&mut self, path: &str, now: u64) -> bool {
        let second = self.last_click.as_ref().is_some_and(|(last, at)| {
            files_ui_is_double_click(last, path, *at, now, DOUBLE_CLICK_NS)
        });
        if second {
            self.last_click = None;
        } else if let Some((buf, at)) = self.last_click.as_mut() {
            buf.clear();
            buf.push_str(path);
            *at = now;
        } else {
            self.last_click = Some((String::from(path), now));
        }
        second
    }
}

fn open_action(path: String, is_dir: bool) -> UiAction {
    if is_dir {
        UiAction::FilesNavigate(path)
    } else {
        UiAction::FilesOpen(path)
    }
}

/// The disks of the sidebar.
#[derive(Clone, Copy, PartialEq)]
pub struct Disks {
    inside: [usize; 4],
    exfat: usize,
    iso: usize,
    sticks: u32,
}

/// Disks that CranOS has found.
pub fn disks(s: &UiShared) -> Disks {
    Disks {
        inside: [
            s.ext4_count,
            s.ntfs_count,
            crate::fat32::data_count(),
            s.esp_count.min(1),
        ],
        exfat: crate::exfat::volume_count(),
        iso: crate::iso9660::volume_count(),
        sticks: sticks::revision(),
    }
}

struct Volume {
    root: String,
    name: String,
    symbol: Symbol,
    eject: Option<String>,
}

/// Name of the volume `root`, like `vol0` or `esp0`. A volume without a known kind has the name "Disk".
pub fn volume_name(root: &str) -> &'static str {
    volume_display_name(root)
}

fn volumes(disks: Disks, sticks: Vec<StickRow>) -> Vec<Volume> {
    let [linux, windows, data, boot] = disks.inside;
    let mut out = Vec::with_capacity(
        files_ui_total_volume_slots(disks.inside, sticks.len())
            .saturating_add(disks.exfat)
            .saturating_add(disks.iso),
    );
    for (count, kind, symbol) in [
        (linux, "vol", Symbol::Drive),
        (windows, "ntfs", Symbol::Windows),
        (data, "data", Symbol::Box),
        (disks.exfat, "exfat", Symbol::Drive),
        (disks.iso, "iso", Symbol::Box),
        (boot, "esp", Symbol::Bolt),
    ] {
        let base = volume_name(kind);
        for index in 0..count {
            let mut name = String::with_capacity(base.len() + 8);
            write_volume_numbered_name_into(base, count, index, &mut name);
            let mut root = String::with_capacity(kind.len() + 8);
            write_volume_root_into(kind, index, &mut root);
            out.push(Volume {
                root,
                name,
                symbol,
                eject: None,
            });
        }
    }
    for row in sticks {
        let mut root = String::with_capacity(row.vol.len() + 4);
        write_volume_root_into(&row.vol, 0, &mut root);
        out.push(Volume {
            root,
            name: row.title,
            symbol: Symbol::Stick,
            eject: (!row.ends).then_some(row.vol),
        });
    }
    out.push(Volume {
        root: String::from("/ram"),
        name: String::from("Memory"),
        symbol: Symbol::Chip,
        eject: None,
    });
    out
}

/// The name and the folder of the volume `vol`, as the sidebar shows them.
pub fn disk_of(disks: Disks, vol: &str) -> (String, String) {
    let sticks = sticks::rows();
    let mut name = String::with_capacity(24);
    let mut root = String::with_capacity(vol.len() + 4);
    resolve_disk_label_and_root_into(disks.inside, &sticks, vol, &mut name, &mut root);
    (name, root)
}

/// Shows the first disk that has a readable folder. The window opens there after the start.
pub fn load_first(s: &mut UiShared) {
    // The person can open a folder before this.
    if !s.files.is_new() || REQUEST.lock().look.is_running() {
        return;
    }
    // A stick opens only for a person who asks for it.
    let inside = disks(s).inside;
    ask(s, async move {
        let first = || {
            let mut cursor = SidebarRootsCursor::new(inside);
            let mut buf = [0u8; 24];
            while let Some(root) = cursor.next_into(&mut buf) {
                if let Ok(entries) = crate::desktop::list_any_dir(root) {
                    return Some((String::from(root), entries));
                }
            }
            None
        };
        Found::First(read_later(first).await)
    });
}

fn full_path(path: &str) -> Cow<'_, str> {
    full_path_cow(path, is_stick)
}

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

fn programs_from_catalog(catalog: &[cranos_runtime::linux_app::Entry]) -> Vec<Program> {
    let mut out = Vec::with_capacity(catalog.len());
    for entry in catalog {
        let home = match (&entry.home_dir, &entry.home) {
            (Some(path), _) => Home::Folder(path.clone()),
            (None, Some(id)) => {
                let mut text = String::with_capacity(72);
                write_block_volume_id_debug_into(*id, &mut text);
                Home::Volume(text)
            }
            (None, None) => continue,
        };
        out.push(Program {
            label: entry.label.clone(),
            home,
        });
    }
    out
}

struct DownloadsCache {
    catalog: Option<Arc<[cranos_runtime::linux_app::Entry]>>,
    rows: Vec<DownloadsRow>,
    generation: u64,
}

static DOWNLOADS_CACHE: SpinMutex<DownloadsCache> = SpinMutex::new(DownloadsCache {
    catalog: None,
    rows: Vec::new(),
    generation: 0,
});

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
    if entry.is_dir {
        MediaType::Directory
    } else {
        MediaType::detect(&entry.name, None)
    }
}

fn last_name(path: &str) -> &str {
    files_last_name(path)
}

fn edit(shared: &UiHandle, change: impl Fn(&mut UiShared) + 'static) -> Action {
    Action::new(ui_kit::edit(&shared.0, change))
}

fn act(shared: &UiHandle, action: UiAction) -> Action {
    Action::new(ui_kit::act(&shared.0, action))
}

fn open_menu(shared: &UiHandle, items: impl Fn(&UiHandle) -> Vec<MenuItem> + 'static) -> Action {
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

fn open_with(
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

fn item_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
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

fn space_menu(shared: &UiHandle, state: &FilesUiState) -> Vec<MenuItem> {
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

fn new_folder(s: &mut UiShared) {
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

fn start_rename(s: &mut UiShared) {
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

fn move_to_trash(s: &mut UiShared) {
    let items = take_chosen(s);
    if !items.is_empty() {
        s.files.begin(Change::Trash {
            items,
            date: file_ops::date(),
        });
    }
}

fn keep(s: &mut UiShared, way: Way) {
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

fn paste(s: &mut UiShared) {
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

fn duplicate(s: &mut UiShared) {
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

fn answers(change: &Change, shared: &UiHandle) -> Vec<(&'static str, String, ButtonKind, Action)> {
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

fn put_back(s: &mut UiShared) {
    let items = s.files.chosen();
    if !items.is_empty() {
        s.files.begin(Change::PutBack { items });
    }
}

fn ask_empty(s: &mut UiShared) {
    s.files.bar = Some(Bar::Delete(s.files.entries.len()));
}

fn select_all(s: &mut UiShared) {
    s.files.change_selection(|selection, rows| {
        *selection = Selection::many(rows.iter().map(|name| String::from(*name)))
    });
    let action = s.files.follow_selection();
    s.actions.extend(action);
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

fn preview(state: &FilesUiState, has_model: bool, shared: &UiHandle) -> Option<Preview> {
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

fn notice(state: &FilesUiState, shared: &UiHandle) -> Option<Notice> {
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

fn download_places(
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

fn volume_index_of(volumes: &[Volume], path: &str) -> Option<usize> {
    volumes
        .iter()
        .position(|volume| normalized_path_starts_with_root(path, &volume.root, is_stick))
}

fn steps(state: &FilesUiState, volume: Option<&Volume>) -> Vec<(String, String)> {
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

fn trash_place(state: &FilesUiState, here: Option<&DiskPlace>, disks: Disks) -> Option<DiskPlace> {
    match here {
        Some(here) if state.closed.is_none() || state.level != Level::Folder => {
            Some(trash_files(here.vol()))
        }
        _ => (disks.inside[0] > 0).then(|| trash_files("vol0")),
    }
}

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

enum Found {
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

struct Request {
    look: Look<Found>,
    since: u64,
    shown: bool,
}

static REQUEST: SpinMutex<Request> = SpinMutex::new(Request {
    look: Look::new(),
    since: 0,
    shown: false,
});
const SHOW_WAIT_NS: u64 = 300_000_000;
const WAITS: &str = "Reading the disk...";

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
