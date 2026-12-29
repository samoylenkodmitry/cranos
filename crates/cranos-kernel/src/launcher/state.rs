use alloc::string::String;

use cranos_runtime::text_edit::{History, TextEdit};

/// Query and selection of the open launcher.
#[derive(Clone, Debug, Default)]
pub struct LauncherState {
    pub query: String,
    pub edit: TextEdit,
    pub history: History,
    /// Place in the visible items.
    pub selected: Option<usize>,
    /// Tag of the item with an open menu and the place of the pointer on the screen.
    pub menu: Option<(String, f32, f32)>,
}

impl LauncherState {
    pub(super) fn clear_query(&mut self) {
        self.query.clear();
        self.selected = None;
        self.menu = None;
    }

    pub(super) fn on_query_changed(&mut self) {
        self.selected = (!self.query.trim().is_empty()).then_some(0);
        self.menu = None;
    }
}
