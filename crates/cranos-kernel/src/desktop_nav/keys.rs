use crate::cranpose_host::CranposeHost;
use crate::input::KeyCode;
use crate::{desktop, desktop_apps, ui};

#[derive(PartialEq)]
pub(crate) enum KeyReader {
    Window,
    Cranpose,
    Nobody,
}

pub(crate) fn takes_repeat(s: &ui::UiShared, key: KeyCode) -> bool {
    match key {
        KeyCode::Enter => s.desktop.active_input == desktop::InputTarget::EditorBody,
        KeyCode::Char(' ') => !cranpose_ui::keyboard_focus_visible(),
        _ => true,
    }
}

pub(crate) fn key_reader(ui: &CranposeHost, s: &ui::UiShared, key: KeyCode) -> KeyReader {
    if cranpose_ui::keyboard_focus_visible() {
        return KeyReader::Cranpose;
    }
    let input = s.desktop.active_input;
    let typing = input != desktop::InputTarget::None;
    let presses = matches!(key, KeyCode::Enter | KeyCode::Char(' '));
    if s.desktop.has_popover() {
        return match (presses, typing) {
            (false, _) => KeyReader::Cranpose,
            (true, true) => KeyReader::Window,
            (true, false) => KeyReader::Nobody,
        };
    }
    // Programs of the person draw in this window. They read their own keys.
    if s.desktop.is_focused(desktop::AppId::ComposeApp) {
        return KeyReader::Cranpose;
    }
    let in_front = |id| {
        ui.active_window_state()
            .is_some_and(|state| desktop_apps::is_builtin_window_state(id, state))
    };
    let reads = match key {
        KeyCode::Tab => input == desktop::InputTarget::EditorBody,
        KeyCode::Up | KeyCode::Down if s.desktop.is_focused(desktop::AppId::Files) => true,
        _ => presses || typing,
    };
    if reads && s.desktop.focused().is_some_and(in_front) {
        KeyReader::Window
    } else {
        KeyReader::Cranpose
    }
}
