//! The text cursor of a field and the text that a person selected.
//!
//! The owner of a field keeps its text as a string. [`TextEdit`] has only two places in it, so each field
//! and the editor use the same rules for the keys.

use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

/// What a field accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Largest number of lines. A field has one, an editor has more.
    pub lines: usize,
    /// Largest length in bytes.
    pub max: usize,
    /// The screen hides the text, so nobody can copy it.
    pub secret: bool,
}

/// A key that a field knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditKey {
    Char(char),
    Enter,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
}

/// What the owner of the field does after a key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reply {
    /// The key is not for this field.
    Ignored,
    /// The field used the key. The text is the same.
    Used,
    /// The text changed.
    Changed,
    /// The new text did not fit. The field took the part that had room, perhaps nothing.
    Full,
    /// The clipboard gets this text. The text of the field is the same.
    Copy(String),
    /// The clipboard gets this text, and the field lost it.
    Cut(String),
    /// The owner reads the clipboard and calls [`TextEdit::paste`].
    Paste,
}

const DOT: char = '\u{2022}';

/// Place of the cursor and the other end of the selection. Both are bytes in the text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextEdit {
    cursor: usize,
    mark: usize,
    /// Length of the text after the last key.
    len: usize,
    /// Characters before the cursor in its line, while Up and Down cross shorter lines.
    column: Option<usize>,
}

impl TextEdit {
    /// The cursor stands after the last character.
    pub fn at_end(text: &str) -> Self {
        Self::at(text, text.len())
    }

    /// The cursor stands at a byte, or at the start of the character there.
    pub fn at(text: &str, byte: usize) -> Self {
        let cursor = start_of_character(text, byte);
        Self { cursor, mark: cursor, len: text.len(), column: None }
    }

    /// The range is selected, and the cursor stands at its end. The end can come before the start.
    pub fn selecting(text: &str, range: Range<usize>) -> Self {
        Self { mark: start_of_character(text, range.start), ..Self::at(text, range.end) }
    }

    /// The same places, or the end of a text that changed somewhere else.
    pub fn within(self, text: &str) -> Self {
        let same = self.len == text.len() && text.is_char_boundary(self.cursor) && text.is_char_boundary(self.mark);
        if same { self } else { Self::at_end(text) }
    }

    /// Dots in the place of the characters, and the same cursor between them.
    pub fn hidden(self, text: &str) -> (String, Self) {
        let dots = |end| text[..end].chars().count() * DOT.len_utf8();
        let own = self.within(text);
        let hidden = Self { cursor: dots(own.cursor), mark: dots(own.mark), len: dots(text.len()), column: None };
        (text.chars().map(|_| DOT).collect(), hidden)
    }

    /// The places in `text` for the ones between its dots.
    pub fn revealed(self, text: &str) -> Self {
        let place = |dots: usize| text.char_indices().nth(dots / DOT.len_utf8()).map_or(text.len(), |(at, _)| at);
        Self::selecting(text, place(self.mark)..place(self.cursor))
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The end of the selection that stays while the cursor moves.
    pub fn mark(&self) -> usize {
        self.mark
    }

    /// The selected bytes. The range is empty without a selection.
    pub fn selection(&self) -> Range<usize> {
        self.cursor.min(self.mark)..self.cursor.max(self.mark)
    }

    /// Handles a key. A letter of a shortcut comes as the Latin letter.
    pub fn key(&mut self, text: &mut String, key: EditKey, shift: bool, ctrl: bool, rules: Rules) -> Reply {
        *self = self.within(text);
        let column = self.column.take();
        match key {
            EditKey::Char(c) if ctrl => return self.shortcut(text, c.to_ascii_lowercase(), rules),
            EditKey::Char(c) => return self.insert(text, c.encode_utf8(&mut [0; 4]), rules),
            EditKey::Enter if rules.lines > 1 && !ctrl => return self.insert(text, "\n", rules),
            EditKey::Enter => return Reply::Ignored,
            EditKey::Backspace | EditKey::Delete => {
                let mut range = self.selection();
                if range.is_empty() && key == EditKey::Backspace {
                    range.start = before(text, self.cursor);
                } else if range.is_empty() {
                    range.end = after(text, self.cursor);
                }
                if range.is_empty() {
                    return Reply::Used;
                }
                self.replace(text, range, "");
                return Reply::Changed;
            }
            EditKey::Up | EditKey::Down if rules.lines < 2 => return Reply::Ignored,
            _ => {}
        }
        let selected = self.selection();
        let line = line_of(text, self.cursor);
        self.cursor = match key {
            // Without Shift an arrow key goes to the end of the selection first.
            EditKey::Left if !shift && !selected.is_empty() => selected.start,
            EditKey::Right if !shift && !selected.is_empty() => selected.end,
            EditKey::Left => before(text, self.cursor),
            EditKey::Right => after(text, self.cursor),
            EditKey::Home if ctrl => 0,
            EditKey::End if ctrl => text.len(),
            EditKey::Home => line.start,
            EditKey::End => line.end,
            _ => {
                let wanted = column.unwrap_or_else(|| text[line.start..self.cursor].chars().count());
                self.column = Some(wanted);
                let other = match key {
                    EditKey::Up if line.start > 0 => Some(line_of(text, line.start - 1)),
                    EditKey::Down if line.end < text.len() => Some(line_of(text, line.end + 1)),
                    _ => None,
                };
                match other {
                    Some(line) => {
                        let found = text[line.clone()].char_indices().nth(wanted);
                        found.map_or(line.end, |(at, _)| line.start + at)
                    }
                    None if key == EditKey::Up => 0,
                    None => text.len(),
                }
            }
        };
        if !shift {
            self.mark = self.cursor;
        }
        Reply::Used
    }

    /// Puts text from the clipboard in the place of the selection.
    pub fn paste(&mut self, text: &mut String, new: &str, rules: Rules) -> Reply {
        *self = self.within(text);
        self.column = None;
        let page = rules.lines > 1;
        let new = if page { new } else { new.trim_end_matches(['\r', '\n']) };
        let mut clean = String::new();
        for c in new.replace("\r\n", "\n").chars() {
            match c {
                '\n' if page => clean.push(c),
                '\n' | '\r' | '\t' => clean.push(' '),
                c if c.is_control() => {}
                c => clean.push(c),
            }
        }
        self.insert(text, &clean, rules)
    }

    fn shortcut(&mut self, text: &mut String, letter: char, rules: Rules) -> Reply {
        let range = self.selection();
        match letter {
            'a' => {
                (self.mark, self.cursor) = (0, text.len());
                Reply::Used
            }
            'v' => Reply::Paste,
            // Without a selection Ctrl+C keeps its other meaning, for example to stop an answer.
            'c' if range.is_empty() => Reply::Ignored,
            'c' | 'x' if rules.secret || range.is_empty() => Reply::Used,
            'c' => Reply::Copy(text[range].into()),
            'x' => {
                let cut = String::from(&text[range.clone()]);
                self.replace(text, range, "");
                Reply::Cut(cut)
            }
            _ => Reply::Ignored,
        }
    }

    /// Puts the part of `new` that has room in the place of the selection.
    fn insert(&mut self, text: &mut String, new: &str, rules: Rules) -> Reply {
        let range = self.selection();
        let room = rules.max.saturating_sub(text.len() - range.len());
        let mut part = &new[..start_of_character(new, room)];
        let ends = |text: &str| text.matches('\n').count();
        let more = rules.lines.saturating_sub(1 + ends(text) - ends(&text[range.clone()]));
        if let Some((end, _)) = part.match_indices('\n').nth(more) {
            part = &part[..end];
        }
        if !part.is_empty() {
            self.replace(text, range, part);
        }
        match (part.len() == new.len(), new.is_empty()) {
            (false, _) => Reply::Full,
            (true, true) => Reply::Used,
            (true, false) => Reply::Changed,
        }
    }

    fn replace(&mut self, text: &mut String, range: Range<usize>, new: &str) {
        self.cursor = range.start + new.len();
        self.mark = self.cursor;
        text.replace_range(range, new);
        self.len = text.len();
    }
}

/// One step for Ctrl+Z: `new` took the place of `old`.
#[derive(Clone, Debug)]
struct Change {
    at: usize,
    old: String,
    new: String,
    before: TextEdit,
    after: TextEdit,
    /// Single keys made it, so the next key can join it.
    typed: bool,
}

impl Change {
    /// Takes the next key into this step. A step has one word with the spaces after it, or a row of
    /// deleted characters.
    fn join(&mut self, next: &Self) -> bool {
        if !(self.typed && next.typed && next.before == self.after) {
            return false;
        }
        let word = next.old.is_empty()
            && !self.new.is_empty()
            && !next.new.contains('\n')
            && (!self.new.ends_with(char::is_whitespace) || next.new.starts_with(char::is_whitespace));
        let deletes = self.new.is_empty() && next.new.is_empty();
        if word {
            self.new.push_str(&next.new);
        } else if deletes && next.at == self.at {
            self.old.push_str(&next.old);
        } else if deletes {
            self.old.insert_str(0, &next.old);
            self.at = next.at;
        } else {
            return false;
        }
        self.after = next.after;
        true
    }
}

/// The changes of one text for Ctrl+Z, and the ones that Ctrl+Z took back.
#[derive(Clone, Debug, Default)]
pub struct History {
    /// The text after the last change. Another text here means that somebody else wrote it.
    text: String,
    past: Vec<Change>,
    next: Vec<Change>,
}

impl History {
    const STEPS: usize = 200;

    /// Handles a key like [`TextEdit::key`]. It also knows Ctrl+Z, Ctrl+Shift+Z and Ctrl+Y.
    pub fn key(&mut self, edit: &mut TextEdit, text: &mut String, key: EditKey, shift: bool, ctrl: bool, rules: Rules) -> Reply {
        match key {
            // The memory keeps no second copy of a password.
            EditKey::Char('z' | 'Z' | 'y' | 'Y') if ctrl && rules.secret => Reply::Used,
            EditKey::Char('z' | 'Z') if ctrl => self.step(edit, text, shift),
            EditKey::Char('y' | 'Y') if ctrl => self.step(edit, text, true),
            _ => self.record(edit, text, true, rules, |edit, text| edit.key(text, key, shift, ctrl, rules)),
        }
    }

    /// Puts text from the clipboard in the place of the selection.
    pub fn paste(&mut self, edit: &mut TextEdit, text: &mut String, new: &str, rules: Rules) -> Reply {
        self.record(edit, text, false, rules, |edit, text| edit.paste(text, new, rules))
    }

    /// Whether Ctrl+Z and Ctrl+Shift+Z have a step in this text.
    pub fn has_steps(&self, text: &str) -> (bool, bool) {
        let known = self.text == text;
        (known && !self.past.is_empty(), known && !self.next.is_empty())
    }

    fn follow(&mut self, text: &str) {
        if self.text != text {
            *self = Self { text: text.into(), ..Self::default() };
        }
    }

    fn record(
        &mut self,
        edit: &mut TextEdit,
        text: &mut String,
        typed: bool,
        rules: Rules,
        run: impl FnOnce(&mut TextEdit, &mut String) -> Reply,
    ) -> Reply {
        if rules.secret {
            return run(edit, text);
        }
        self.follow(text);
        *edit = edit.within(text);
        let before = TextEdit { column: None, ..*edit };
        let reply = run(edit, text);
        if self.text == *text {
            return reply;
        }
        let at = before.selection().start.min(edit.cursor);
        let old_end = self.text.len() + edit.cursor - text.len();
        let change = Change {
            at,
            old: self.text[at..old_end].into(),
            new: text[at..edit.cursor].into(),
            before,
            after: TextEdit { column: None, ..*edit },
            typed,
        };
        self.next.clear();
        self.text.clone_from(text);
        if !self.past.last_mut().is_some_and(|last| last.join(&change)) {
            if self.past.len() == Self::STEPS {
                self.past.remove(0);
            }
            self.past.push(change);
        }
        reply
    }

    /// Takes the last change back, or makes it again.
    fn step(&mut self, edit: &mut TextEdit, text: &mut String, again: bool) -> Reply {
        self.follow(text);
        *edit = edit.within(text);
        let (from, to) = if again { (&mut self.next, &mut self.past) } else { (&mut self.past, &mut self.next) };
        let Some(mut change) = from.pop() else {
            return Reply::Used;
        };
        // No key joins a step that came back.
        change.typed = false;
        let (gone, new, place) = if again { (&change.old, &change.new, change.after) } else { (&change.new, &change.old, change.before) };
        text.replace_range(change.at..change.at + gone.len(), new);
        *edit = place;
        self.text.clone_from(text);
        to.push(change);
        Reply::Changed
    }
}

/// Largest start of a character that is not after `byte`.
fn start_of_character(text: &str, byte: usize) -> usize {
    let mut at = byte.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

fn before(text: &str, at: usize) -> usize {
    text[..at].char_indices().next_back().map_or(0, |(start, _)| start)
}

fn after(text: &str, at: usize) -> usize {
    text[at..].chars().next().map_or(at, |c| at + c.len_utf8())
}

/// Bytes of the line around `at`, without its line end.
fn line_of(text: &str, at: usize) -> Range<usize> {
    let start = text[..at].rfind('\n').map_or(0, |end| end + 1);
    let end = text[at..].find('\n').map_or(text.len(), |end| at + end);
    start..end
}
