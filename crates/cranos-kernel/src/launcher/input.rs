use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    LauncherStep, fnv1a_64_bytes, step_launcher_grid,
};
use cranos_runtime::text_edit::EditKey;
use cranos_shell::launcher::{COLUMNS, Step};

use crate::input::KeyCode;
use crate::shell_ui::Shared;

use super::catalog::empty_query_section_counts;
use super::visible::visible;

/// Gives a key to the open launcher. Returns false when the key belongs to somebody else.
pub fn key(shared: &Shared, key: KeyCode, shift: bool, ctrl: bool, alt: bool) -> bool {
    if alt {
        return false;
    }
    // The arrow keys go to the applications. With Shift they select a part of the text.
    let edit_key = crate::fields::edit_key(key).filter(|key| match key {
        EditKey::Left | EditKey::Right => shift,
        EditKey::Backspace => !ctrl,
        EditKey::Enter | EditKey::Up | EditKey::Down => false,
        _ => true,
    });
    if edit_key.is_none()
        && !matches!(
            key,
            KeyCode::Escape
                | KeyCode::Enter
                | KeyCode::Backspace
                | KeyCode::Left
                | KeyCode::Right
                | KeyCode::Up
                | KeyCode::Down
                | KeyCode::Tab
                | KeyCode::PageUp
                | KeyCode::PageDown
        )
    {
        return false;
    }
    let open = {
        let mut s = shared.borrow_mut();
        if s.desktop.launcher.is_none() {
            return false;
        }
        let mut open = None;
        let mut close = false;
        match key {
            _ if let Some(edit_k) = edit_key => {
                if let Some(state) = s.desktop.launcher.as_mut() {
                    let prev_len = state.query.len();
                    let prev_hash = fnv1a_64_bytes(state.query.as_bytes());
                    crate::fields::press(
                        (&mut state.query, &mut state.edit, &mut state.history),
                        edit_k,
                        shift,
                        ctrl,
                        crate::fields::LINE,
                    );
                    if state.query.len() != prev_len
                        || fnv1a_64_bytes(state.query.as_bytes()) != prev_hash
                    {
                        state.on_query_changed();
                    }
                }
            }
            KeyCode::Escape => {
                if let Some(state) = s.desktop.launcher.as_mut() {
                    if state.menu.is_some() {
                        state.menu = None;
                    } else if !state.query.is_empty() {
                        state.clear_query();
                    } else {
                        close = true;
                    }
                }
            }
            KeyCode::Enter => {
                if let Some(state) = s.desktop.launcher.as_ref() {
                    let selected = state.selected;
                    let (mut items, _) = visible(shared, &s, &state.query);
                    open = selected
                        .filter(|&at| at < items.len())
                        .map(|at| items.swap_remove(at).open);
                }
            }
            KeyCode::Backspace => {
                if let Some(state) = s.desktop.launcher.as_mut() {
                    state.clear_query();
                }
            }
            KeyCode::Left | KeyCode::Right | KeyCode::Up | KeyCode::Down | KeyCode::Tab => {
                let (step, lstep) = match key {
                    KeyCode::Left => (Step::Left, LauncherStep::Left),
                    KeyCode::Up => (Step::Up, LauncherStep::Up),
                    KeyCode::Down => (Step::Down, LauncherStep::Down),
                    _ => (Step::Right, LauncherStep::Right),
                };
                let query_empty = s
                    .desktop
                    .launcher
                    .as_ref()
                    .is_some_and(|st| st.query.trim().is_empty());
                let next_selected = if query_empty {
                    let selected = s.desktop.launcher.as_ref().and_then(|st| st.selected);
                    let counts = empty_query_section_counts();
                    step_launcher_grid(&counts, COLUMNS, selected, lstep)
                } else {
                    s.desktop.launcher.as_ref().and_then(|st| {
                        let (_, board) = visible(shared, &s, &st.query);
                        board.step(st.selected, step)
                    })
                };
                if let Some(state) = s.desktop.launcher.as_mut() {
                    state.selected = next_selected;
                    state.menu = None;
                }
            }
            KeyCode::PageUp | KeyCode::PageDown => {}
            _ => return false,
        }
        if open.is_none() {
            if close {
                s.desktop.close_popovers();
            }
            s.notify();
        }
        open
    };
    if let Some(open) = open {
        open.run();
    }
    true
}
