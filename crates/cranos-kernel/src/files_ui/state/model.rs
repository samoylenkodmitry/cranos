use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::file_ops::downloads::Row as DownloadsRow;
use cranos_runtime::file_ops::select::Selection;
use cranos_runtime::file_ops::{Change, Seen, Way};
use cranos_runtime::intent::IntentResolution;

use crate::ext4::FsDirEntry;
use crate::file_ops::Running;
use crate::search_index::IndexHit;

pub(super) const DOUBLE_CLICK_NS: u64 = 500_000_000;
pub(super) const HISTORY: usize = 64;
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
pub(in super::super) enum Bar {
    Delete(usize),
    Taken(Box<Change>, String),
    Said(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in super::super) enum Level {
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
    pub(in super::super) selection: Selection,
    pub(in super::super) rename: Option<(String, String)>,
    pub(in super::super) level: Level,
    pub(in super::super) bar: Option<Bar>,
    pub(in super::super) clip: Option<(Way, Vec<Seen>)>,
    pub(in super::super) work: Option<Running>,
    pub(in super::super) work_since: (u64, u64),
    pub(in super::super) closed: Option<String>,
    pub(in super::super) downloads: Vec<DownloadsRow>,
    pub(in super::super) downloads_gen: u64,
    pub(in super::super) live: bool,
    pub(in super::super) waits: Option<u64>,
    pub(in super::super) next: Option<(Vec<String>, bool)>,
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
    pub(in super::super) back: Vec<String>,
    pub(in super::super) forward: Vec<String>,
    pub(in super::super) last_click: Option<(String, u64)>,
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
