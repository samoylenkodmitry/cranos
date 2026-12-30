use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::file_ops::Way;
use cranos_runtime::file_ops::select::Pick;

use crate::desktop::{AppId, InputTarget};
use crate::input::KeyCode;
use crate::ui::UiShared;

use super::super::menus::{
    duplicate, keep, move_to_trash, new_folder, paste, select_all, start_rename,
};
use super::super::state::{Bar, Level};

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

pub(super) fn reveal(s: &UiShared, row: usize) {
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
