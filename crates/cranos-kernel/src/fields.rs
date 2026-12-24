//! Keys for the text field that has the focus.

use alloc::string::String;

use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::text_edit::{EditKey, History, Reply, Rules, TextEdit};
use cranos_shell::menu::{Command, MenuItem};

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

    /// Text of the field that gets the keys, for reading.
    fn typed_text(&self) -> Option<&str> {
        Some(match self.desktop.active_input {
            InputTarget::ChatDraft => &self.draft,
            InputTarget::KiwixQuery => &self.kiwix.query,
            InputTarget::FilesSearch => &self.files.search_query,
            InputTarget::FilesName => &self.files.rename.as_ref()?.1,
            InputTarget::EditorName => &self.editor.filename,
            InputTarget::EditorBody => &self.editor.source,
            InputTarget::WebQuery => &self.web.query,
            InputTarget::TerminalCmd => &self.terminal.input,
            InputTarget::WifiSsid => &self.wifi.ssid_input,
            InputTarget::WifiPassphrase => &self.wifi.passphrase_input,
            InputTarget::ContainerLabel => &self.container_editor.as_ref()?.label,
            InputTarget::InstallerQuery => &self.installer_query,
            InputTarget::None => return None,
        })
    }

    /// Whether Undo and Redo have a step for the field that gets the keys.
    fn steps(&self) -> (bool, bool) {
        let known = self.histories.iter().find(|(field, _)| *field == self.desktop.active_input);
        known.zip(self.typed_text()).map_or((false, false), |((_, history), text)| history.has_steps(text))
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

    /// Gives the keyboard to a field. The mouse also brings the places of its cursor and its selection.
    pub fn edit_field(&mut self, field: InputTarget, edit: Option<TextEdit>) {
        // The press ends at the text, so the window behind it does not see it.
        if let Some(app) = field.app() {
            self.desktop.focus_and_dismiss_popovers(app);
        }
        self.desktop.active_input = field;
        if let Some(edit) = edit {
            // The mouse selects between the dots of a password.
            let secret = field == InputTarget::WifiPassphrase;
            self.field = (field, if secret { edit.revealed(&self.wifi.passphrase_input) } else { edit });
            self.caret_visible = true;
        }
    }

    /// Opens a text in the editor. The cursor stands at its start, where the page also starts.
    pub fn open_in_editor(&mut self, name: &str, source: &str, is_asm: bool) {
        self.editor.load_source(name, source, is_asm);
        self.field = (InputTarget::EditorBody, TextEdit::at(&self.editor.source, 0));
    }

    /// Changes of the text in a field for Ctrl+Z.
    fn history(&mut self, field: InputTarget) -> &mut History {
        let known = self.histories.iter().position(|(of, _)| *of == field);
        let at = known.unwrap_or_else(|| {
            self.histories.push((field, History::default()));
            self.histories.len() - 1
        });
        &mut self.histories[at].1
    }
}

/// Menu Edit for the field that has the keyboard. Without a field each command is gray.
pub fn edit_menu(shared: &Shared, s: &UiShared) -> Vec<MenuItem> {
    let field = s.desktop.active_input;
    let typing = field != InputTarget::None;
    let secret = field == InputTarget::WifiPassphrase;
    let selected = s.field.0 == field && !s.field.1.selection().is_empty();
    let (undo, redo) = s.steps();
    let paste = typing && crate::clipboard::current_text().is_some();
    let command = |tag: &str, label: &str, hint: &str, (letter, shift): (char, bool), enabled: bool| -> MenuItem {
        let shared = Rc::clone(shared);
        let run = move || {
            shared.borrow_mut().desktop.close_popovers();
            key(&shared, KeyCode::Char(letter), shift, true, false);
        };
        Command::new(label, run).tag(tag).hint(hint).enabled(typing && enabled).into()
    };
    alloc::vec![
        command("edit:undo", "Undo", "Ctrl+Z", ('z', false), undo),
        command("edit:redo", "Redo", "Ctrl+Shift+Z", ('z', true), redo),
        MenuItem::Separator,
        command("edit:cut", "Cut", "Ctrl+X", ('x', false), selected && !secret),
        command("edit:copy", "Copy", "Ctrl+C", ('c', false), selected && !secret),
        command("edit:paste", "Paste", "Ctrl+V", ('v', false), paste),
        command("edit:all", "Select All", "Ctrl+A", ('a', false), true),
    ]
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
pub fn press(
    (text, edit, history): (&mut String, &mut TextEdit, &mut History),
    key: EditKey,
    shift: bool,
    ctrl: bool,
    rules: Rules,
) -> Reply {
    match history.key(edit, text, key, shift, ctrl, rules) {
        Reply::Paste => history.paste(edit, text, &crate::clipboard::current_text().unwrap_or_default(), rules),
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
    let edit_key = edit_key(key);
    if edit_key.is_none() && !tab {
        return false;
    }
    let mut history = core::mem::take(s.history(target));
    let Some((text, rules)) = s.field_text() else {
        return false;
    };
    let reply = match edit_key {
        Some(key) => press((text, &mut edit, &mut history), key, shift, ctrl, rules),
        None => history.paste(&mut edit, text, "  ", rules),
    };
    let empty = text.is_empty();
    *s.history(target) = history;
    let changed = matches!(reply, Reply::Changed | Reply::Cut(_) | Reply::Full);
    match target {
        _ if reply == Reply::Ignored => return false,
        InputTarget::EditorBody => {
            if changed {
                s.editor.dirty = true;
                crate::work_state::editor_edit();
            }
        }
        // The terminal runs no command that lost its end.
        InputTarget::TerminalCmd => s.terminal.input_overflow = !empty && (s.terminal.input_overflow || reply == Reply::Full),
        _ => {}
    }
    s.field = (target, edit);
    s.caret_visible = true;
    s.notify();
    true
}
