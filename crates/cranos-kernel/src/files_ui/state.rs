use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::{
    resolve_disk_label_and_root_into, volume_display_name, write_joined_path_into,
    write_volume_numbered_name_into, write_volume_root_into,
};
use cranos_runtime::file_ops::downloads::{Home, Program, Row as DownloadsRow};
use cranos_runtime::file_ops::select::Selection;
use cranos_runtime::file_ops::{Change, Place as DiskPlace, Seen, Way, is_unfinished, trash_files};
use cranos_runtime::intent::{IntentResolution, MediaType};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    SidebarRootsCursor, files_last_name, write_block_volume_id_debug_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    FilesRowRefBuf, files_ui_is_double_click, files_ui_total_volume_slots,
};
use cranos_runtime::sticks::{Row as StickRow, is_stick};
use cranos_runtime::ui_frame_hotpath::{full_path_cow, path_matches_entry};
use cranos_shell::icons::{FileKind, Symbol};

use crate::ext4::FsDirEntry;
use crate::file_ops::{self, Running};
use crate::read_later::read_later;
use crate::search_index::IndexHit;
use crate::sticks;
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiShared};

use super::requests::{Found, REQUEST, ask};

pub(super) const DOUBLE_CLICK_NS: u64 = 500_000_000;
pub(super) const HISTORY: usize = 64;
pub(super) const SHOW_WORK_NS: u64 = 400_000_000;
pub(super) const SETTLE_NS: u64 = 500_000_000;
pub(super) const DEFAULT_PATH: &str = "vol0:/";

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
pub(super) enum Bar {
    Delete(usize),
    Taken(Box<Change>, String),
    Said(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Level {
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
    pub(super) selection: Selection,
    pub(super) rename: Option<(String, String)>,
    pub(super) level: Level,
    pub(super) bar: Option<Bar>,
    pub(super) clip: Option<(Way, Vec<Seen>)>,
    pub(super) work: Option<Running>,
    pub(super) work_since: (u64, u64),
    pub(super) closed: Option<String>,
    pub(super) downloads: Vec<DownloadsRow>,
    pub(super) downloads_gen: u64,
    pub(super) live: bool,
    pub(super) waits: Option<u64>,
    pub(super) next: Option<(Vec<String>, bool)>,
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
    pub(super) back: Vec<String>,
    pub(super) forward: Vec<String>,
    pub(super) last_click: Option<(String, u64)>,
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
    pub(super) fn is_new(&self) -> bool {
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

    pub(super) fn show(&mut self, path: String, entries: Vec<FsDirEntry>) {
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

    pub(super) fn forget_preview(&mut self) {
        self.selected_path.clear();
        self.intent_resolution = None;
        self.preview_path.clear();
        self.preview_text.clear();
    }

    pub(super) fn locate(&mut self) {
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

    pub(super) fn place(&self) -> Option<DiskPlace> {
        DiskPlace::parse(&full_path(&self.current_path)).ok()
    }

    // Shows a new list of the same folder. The selected rows stay selected.
    // Returns the visible row of the first newly-selected name and whether to enter inline rename.
    pub(super) fn refresh(&mut self, entries: Vec<FsDirEntry>) -> Option<(usize, bool)> {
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

    pub(super) fn change_selection<T>(
        &mut self,
        change: impl FnOnce(&mut Selection, &[&str]) -> T,
    ) -> T {
        let mut selection = core::mem::take(&mut self.selection);
        let mut rows = FilesRowRefBuf::new();
        for entry in self.visible() {
            rows.push(entry.name.as_str());
        }
        let result = change(&mut selection, rows.as_slice());
        self.selection = selection;
        result
    }

    pub(super) fn follow_selection(&mut self) -> Option<UiAction> {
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

    pub(super) fn chosen(&self) -> Vec<Seen> {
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

    pub(super) fn begin(&mut self, change: Change) {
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

    pub(super) fn finish_name(&mut self) {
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

    pub(super) fn path_of(&self, entry: &FsDirEntry) -> String {
        let mut out = String::with_capacity(self.current_path.len() + 1 + entry.name.len());
        write_joined_path_into(&self.current_path, &entry.name, &mut out);
        out
    }

    pub(super) fn visible(&self) -> impl Iterator<Item = &FsDirEntry> {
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

    pub(super) fn second_click(&mut self, path: &str, now: u64) -> bool {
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

pub(super) fn open_action(path: String, is_dir: bool) -> UiAction {
    if is_dir {
        UiAction::FilesNavigate(path)
    } else {
        UiAction::FilesOpen(path)
    }
}

/// The disks of the sidebar.
#[derive(Clone, Copy, PartialEq)]
pub struct Disks {
    pub(super) inside: [usize; 4],
    pub(super) exfat: usize,
    pub(super) iso: usize,
    pub(super) sticks: u32,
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

pub(super) struct Volume {
    pub(super) root: String,
    pub(super) name: String,
    pub(super) symbol: Symbol,
    pub(super) eject: Option<String>,
}

/// Name of the volume `root`, like `vol0` or `esp0`. A volume without a known kind has the name "Disk".
pub fn volume_name(root: &str) -> &'static str {
    volume_display_name(root)
}

pub(super) fn volumes(disks: Disks, sticks: Vec<StickRow>) -> Vec<Volume> {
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

pub(super) fn full_path(path: &str) -> Cow<'_, str> {
    full_path_cow(path, is_stick)
}

pub(super) fn is_missing(path: &str) -> bool {
    let parent = crate::desktop::parent_dir(path);
    if parent.trim_end_matches('/') == path.trim_end_matches('/') {
        return false;
    }
    match crate::desktop::list_any_dir(&parent) {
        Ok(entries) => !entries.iter().any(|entry| entry.name == last_name(path)),
        Err(_) => is_missing(&parent),
    }
}

pub(super) fn programs_from_catalog(catalog: &[cranos_runtime::linux_app::Entry]) -> Vec<Program> {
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

pub(super) struct DownloadsCache {
    pub(super) catalog: Option<Arc<[cranos_runtime::linux_app::Entry]>>,
    pub(super) rows: Vec<DownloadsRow>,
    pub(super) generation: u64,
}

pub(super) static DOWNLOADS_CACHE: SpinMutex<DownloadsCache> = SpinMutex::new(DownloadsCache {
    catalog: None,
    rows: Vec::new(),
    generation: 0,
});

pub(super) fn kind_of(media: MediaType) -> FileKind {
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

pub(super) fn media_of(entry: &FsDirEntry) -> MediaType {
    if entry.is_dir {
        MediaType::Directory
    } else {
        MediaType::detect(&entry.name, None)
    }
}

pub(super) fn last_name(path: &str) -> &str {
    files_last_name(path)
}
