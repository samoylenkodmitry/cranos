//! Menus File and Edit of the built-in windows.

use alloc::rc::Rc;
use alloc::vec;
use alloc::vec::Vec;

use cranos_shell::menu::{Command, MenuItem};

use super::super::chrome::{Front, Shared, act};
use crate::desktop::{AppId, InputTarget};
use crate::ui::{UiAction, UiHandle, UiShared};

pub(super) fn file_menu(shared: &Shared, s: &UiShared, front: &Front<'_>) -> Vec<MenuItem> {
    if matches!(front, Front::Builtin(AppId::Files)) {
        return crate::files_ui::file_menu(&UiHandle(Rc::clone(shared)), &s.files);
    }
    vec![
        Command::new("New File", act(shared, UiAction::EditorNew))
            .tag("menu:new")
            .into(),
        Command::new("Save", act(shared, UiAction::EditorSave))
            .tag("menu:save")
            .hint("Ctrl+S")
            .enabled(s.editor.dirty)
            .into(),
        MenuItem::Separator,
        Command::new("Run", act(shared, UiAction::EditorRun))
            .tag("menu:run")
            .into(),
    ]
}

/// Commands for the text field with the keyboard. In Files they are for the items when no field
/// has it.
pub(super) fn edit_menu(shared: &Shared, s: &UiShared) -> Vec<MenuItem> {
    if s.desktop.is_focused(AppId::Files) && s.desktop.active_input == InputTarget::None {
        return crate::files_ui::edit_menu(&UiHandle(Rc::clone(shared)), &s.files);
    }
    crate::fields::edit_menu(shared, s)
}
