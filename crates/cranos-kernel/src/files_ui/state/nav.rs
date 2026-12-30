use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_joined_path_into;
use cranos_runtime::file_ops::select::Selection;
use cranos_runtime::file_ops::{Change, Place as DiskPlace, Seen, is_unfinished, trash_files};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    FilesRowRefBuf, files_ui_is_double_click,
};
use cranos_runtime::ui_frame_hotpath::path_matches_entry;

use crate::ext4::FsDirEntry;
use crate::file_ops;
use crate::ui::UiAction;

use super::helpers::{full_path, last_name, open_action};
use super::model::{Bar, DEFAULT_PATH, DOUBLE_CLICK_NS, FilesUiState, HISTORY, Level, Step};

impl FilesUiState {
    pub(in super::super) fn is_new(&self) -> bool {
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

    pub(in super::super) fn show(&mut self, path: String, entries: Vec<FsDirEntry>) {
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

    pub(in super::super) fn forget_preview(&mut self) {
        self.selected_path.clear();
        self.intent_resolution = None;
        self.preview_path.clear();
        self.preview_text.clear();
    }

    pub(in super::super) fn locate(&mut self) {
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

    pub(in super::super) fn place(&self) -> Option<DiskPlace> {
        DiskPlace::parse(&full_path(&self.current_path)).ok()
    }

    // Shows a new list of the same folder. The selected rows stay selected.
    // Returns the visible row of the first newly-selected name and whether to enter inline rename.
    pub(in super::super) fn refresh(&mut self, entries: Vec<FsDirEntry>) -> Option<(usize, bool)> {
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

    pub(in super::super) fn change_selection<T>(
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

    pub(in super::super) fn follow_selection(&mut self) -> Option<UiAction> {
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

    pub(in super::super) fn chosen(&self) -> Vec<Seen> {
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

    pub(in super::super) fn begin(&mut self, change: Change) {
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

    /// The same text for reading.
    pub fn typed_name(&self) -> Option<&str> {
        self.rename.as_ref().map(|(_, text)| text.as_str())
    }

    pub(in super::super) fn finish_name(&mut self) {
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

    pub(in super::super) fn path_of(&self, entry: &FsDirEntry) -> String {
        let mut out = String::with_capacity(self.current_path.len() + 1 + entry.name.len());
        write_joined_path_into(&self.current_path, &entry.name, &mut out);
        out
    }

    pub(in super::super) fn visible(&self) -> impl Iterator<Item = &FsDirEntry> {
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

    pub(in super::super) fn second_click(&mut self, path: &str, now: u64) -> bool {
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
