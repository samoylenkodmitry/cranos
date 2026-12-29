use alloc::rc::Rc;

use cranos_shell::launcher::{Launcher, LauncherPanel, MenuSink, WIDTH};
use cranos_shell::text_mouse::OnEdit;
use cranpose::prelude::*;

use crate::desktop::{DOCK_AREA_H, TOP_BAR_H};
use crate::shell_ui::{GAP, MenuPopover, Popover};

use super::menu::item_menu;
use super::visible::{visible, visible_with_grid_height};

/// Panel with the search field and the applications.
#[composable]
pub fn LauncherWindow(rev: u64, shared: crate::ui::UiHandle) {
    let _ = rev;
    let shared = shared.0;
    let s = shared.borrow();
    let Some(state) = s.desktop.launcher.as_ref() else {
        return;
    };
    let edit = state.edit;
    let selected = state.selected;
    let screen = Size::new(s.desktop.screen_w, s.desktop.screen_h);
    let (items, board, grid_height) = visible_with_grid_height(&shared, &s, &state.query);
    let query = state.query.clone();
    let limit = screen.height - TOP_BAR_H - DOCK_AREA_H - 4.0 * GAP;
    // The search field keeps its place while the list below it changes.
    let grid = grid_height.min(limit);
    let height = board.height().min(limit);
    let place = Rect {
        x: libm::roundf((screen.width - WIDTH) * 0.5).max(0.0),
        y: libm::roundf(TOP_BAR_H + 2.0 * GAP + (limit - grid) * 0.36),
        width: WIDTH,
        height,
    };
    let menu = state
        .menu
        .as_ref()
        .map(|(tag, x, y)| (item_menu(&shared, tag, &items), *x, *y));
    let sink = {
        let shared = Rc::clone(&shared);
        MenuSink::new(move |index, at| {
            let tag = {
                let s = shared.borrow();
                s.desktop.launcher.as_ref().and_then(|st| {
                    let (mut items, _) = visible(&shared, &s, &st.query);
                    (index < items.len()).then(|| items.swap_remove(index).tag)
                })
            };
            if let Some(tag) = tag {
                let mut s = shared.borrow_mut();
                if let Some(state) = s.desktop.launcher.as_mut() {
                    state.selected = Some(index);
                    state.menu = Some((tag, place.x + at.x, place.y + at.y));
                    s.notify();
                }
            }
        })
    };
    let owner = Rc::clone(&shared);
    let on_edit = OnEdit::new(move |edit| {
        let mut s = owner.borrow_mut();
        if let (Some(state), Some(edit)) = (&mut s.desktop.launcher, edit) {
            state.edit = edit;
            s.notify();
        }
    });
    let panel = Launcher {
        query,
        edit,
        items,
        board,
        selected,
        keys: crate::shell_ui::shortcut(&cranos_runtime::hotkeys::HotkeyAction::OpenLauncher),
        height,
        on_menu: sink,
        on_edit,
    };
    drop(s);
    Popover("__launcher", place, move || LauncherPanel(panel.clone()));
    if let Some((commands, x, y)) = menu
        && !commands.is_empty()
    {
        MenuPopover("__launcher_menu", x, y, screen, commands);
    }
}
