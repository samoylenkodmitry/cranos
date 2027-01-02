use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::assign_opt_string_reusing_capacity;
use cranpose::{TextFieldState, prelude::WindowState};

use crate::interactive::storage::{apps, dirty, sync_visible};

pub(super) enum Control {
    Button(usize, Option<TextFieldState>),
    Hide,
    Save,
    Undo,
}

pub(super) fn draft_changed(surface: u64, text: &str) {
    let mut list = apps();
    let Some(app) = list
        .iter_mut()
        .find(|app| app.life.status().surface == Some(surface))
    else {
        return;
    };
    if app.session.input() == Some(text) {
        app.draft = None;
    } else {
        assign_opt_string_reusing_capacity(&mut app.draft, text);
    }
    app.fault = false;
    dirty();
}

pub(super) fn click(surface: u64, control: Control) {
    let mut list = apps();
    let Some(app) = list
        .iter_mut()
        .find(|a| a.life.status().surface == Some(surface))
    else {
        return;
    };
    let mut replace = None;
    let result = match control {
        Control::Button(i, editor) => {
            let input = editor.as_ref().map(|e| e.text());
            let result = app.press(i, input.as_deref());
            if result.is_ok()
                && let Some(editor) = editor
                && let Some(value) = app.session.input()
                && Some(value) != input.as_deref()
            {
                replace = Some((editor, String::from(value)));
            }
            result
        }
        Control::Hide => app.hide(),
        Control::Save => app.save(),
        Control::Undo => app.undo(),
    };
    app.fault = result.is_err();
    if let Err(e) = result {
        crate::kprintln!("[rust_app] {}: {}", app.name, e);
    }
    sync_visible(&list);
    // Updating the editor triggers its listener synchronously.
    drop(list);
    if let Some((editor, value)) = replace {
        editor.set_text(value);
    }
    dirty();
}

pub fn window_state(handle: u64) -> Option<WindowState> {
    apps()
        .iter()
        .find(|a| a.life.status().handle == handle && a.life.status().surface.is_some())
        .and_then(|a| a.window)
}

/// Surface ID of the app window with this state.
pub fn surface_of(state: WindowState) -> Option<u64> {
    apps()
        .iter()
        .filter(|a| a.window == Some(state))
        .find_map(|a| a.life.status().surface)
}

pub(super) fn bind_window(surface: u64, window: WindowState) {
    if let Some(app) = apps()
        .iter_mut()
        .find(|a| a.life.status().surface == Some(surface))
        && app.window != Some(window)
    {
        app.window = Some(window);
    }
}
