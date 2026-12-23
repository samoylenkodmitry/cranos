//! Keys for the text field that has the focus.

use alloc::string::String;

use cranos_runtime::text_edit::{EditKey, Reply, Rules, TextEdit};

use crate::desktop::InputTarget;
use crate::input::KeyCode;
use crate::ui::UiShared;
use crate::ui_kit::Shared;

/// Text of a field with one line.
pub const LINE: Rules = Rules { lines: 1, max: 512, secret: false };
const FILE_NAME: Rules = Rules { max: 255, ..LINE };
const COMMAND: Rules = Rules { max: 2048, ..LINE };
/// Text of the editor.
pub const PAGE: Rules = Rules { lines: 240, max: 240 * 160, secret: false };

impl UiShared {
    fn field_text(&mut self) -> Option<(&mut String, Rules)> {
        Some(match self.desktop.active_input {
            InputTarget::ChatDraft => (&mut self.draft, LINE),
            InputTarget::KiwixQuery => (&mut self.kiwix.query, LINE),
            InputTarget::FilesSearch => (&mut self.files.search_query, LINE),
            InputTarget::FilesName => (self.files.new_name()?, FILE_NAME),
            InputTarget::EditorName => (&mut self.editor.filename, LINE),
            InputTarget::EditorBody => (&mut self.editor.source, PAGE),
            InputTarget::WebQuery => (&mut self.web.query, LINE),
            InputTarget::TerminalCmd => (&mut self.terminal.input, COMMAND),
            InputTarget::WifiSsid => (&mut self.wifi.ssid_input, LINE),
            InputTarget::WifiPassphrase => (&mut self.wifi.passphrase_input, Rules { secret: true, ..LINE }),
            InputTarget::ContainerLabel => (&mut self.container_editor.as_mut()?.label, LINE),
            InputTarget::InstallerQuery => (&mut self.installer_query, LINE),
            InputTarget::None => return None,
        })
    }

    /// Cursor of the field that gets the keys. A field without a key before has its cursor at the end.
    pub fn cursor(&self) -> TextEdit {
        let (field, edit) = self.field;
        let edit = if field == self.desktop.active_input { edit } else { TextEdit::default() };
        match self.desktop.active_input {
            // The screen shows dots.
            InputTarget::WifiPassphrase => edit.hidden(&self.wifi.passphrase_input).1,
            _ => edit,
        }
    }

    /// Puts the cursor of the editor at a byte of its text.
    pub fn place_editor_cursor(&mut self, byte: usize) {
        self.desktop.active_input = InputTarget::EditorBody;
        self.field = (InputTarget::EditorBody, TextEdit::at(&self.editor.source, byte));
        self.caret_visible = true;
    }
}

/// The key as a field knows it.
pub fn edit_key(key: KeyCode) -> Option<EditKey> {
    Some(match key {
        KeyCode::Char(c) => EditKey::Char(c),
        KeyCode::Enter => EditKey::Enter,
        KeyCode::Backspace => EditKey::Backspace,
        KeyCode::Delete => EditKey::Delete,
        KeyCode::Left => EditKey::Left,
        KeyCode::Right => EditKey::Right,
        KeyCode::Up => EditKey::Up,
        KeyCode::Down => EditKey::Down,
        KeyCode::Home => EditKey::Home,
        KeyCode::End => EditKey::End,
        _ => return None,
    })
}

/// Gives a key to a text and moves its selected part to or from the clipboard.
pub fn press(text: &mut String, edit: &mut TextEdit, key: EditKey, shift: bool, ctrl: bool, rules: Rules) -> Reply {
    match edit.key(text, key, shift, ctrl, rules) {
        Reply::Paste => edit.paste(text, &crate::clipboard::current_text().unwrap_or_default(), rules),
        reply => {
            if let Reply::Copy(part) | Reply::Cut(part) = &reply {
                // A text that is too long for the clipboard leaves the older one there.
                let _ = crate::clipboard::set_host_text("CranOS", part);
            }
            reply
        }
    }
}

/// Gives a key to the field that has the focus. Returns false when the field does not use it.
pub fn key(shared: &Shared, key: KeyCode, shift: bool, ctrl: bool, alt: bool) -> bool {
    if alt {
        return false;
    }
    let mut guard = shared.borrow_mut();
    let s = &mut *guard;
    let target = s.desktop.active_input;
    let tab = key == KeyCode::Tab && target == InputTarget::EditorBody;
    let mut edit = if s.field.0 == target { s.field.1 } else { TextEdit::default() };
    let Some((text, rules)) = s.field_text() else {
        return false;
    };
    let reply = match edit_key(key) {
        Some(key) => press(text, &mut edit, key, shift, ctrl, rules),
        None if tab => edit.paste(text, "  ", rules),
        None => return false,
    };
    let empty = text.is_empty();
    let changed = matches!(reply, Reply::Changed | Reply::Cut(_) | Reply::Full);
    match target {
        _ if reply == Reply::Ignored => return false,
        InputTarget::EditorBody => s.editor.dirty |= changed,
        // The terminal runs no command that lost its end.
        InputTarget::TerminalCmd => s.terminal.input_overflow = !empty && (s.terminal.input_overflow || reply == Reply::Full),
        _ => {}
    }
    s.field = (target, edit);
    s.caret_visible = true;
    s.notify();
    true
}
