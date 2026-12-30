//! The text cursor of a field and the text that a person selected.
//!
//! The owner of a field keeps its text as a string. [`TextEdit`] has only two places in it, so each field
//! and the editor use the same rules for the keys.

use alloc::collections::VecDeque;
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
    // Length of the text after the last key.
    len: usize,
    // Characters before the cursor in its line, while Up and Down cross shorter lines.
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
        Self {
            cursor,
            mark: cursor,
            len: text.len(),
            column: None,
        }
    }

    /// The range is selected, and the cursor stands at its end. The end can come before the start.
    pub fn selecting(text: &str, range: Range<usize>) -> Self {
        Self {
            mark: start_of_character(text, range.start),
            ..Self::at(text, range.end)
        }
    }

    /// The same places, or the end of a text that changed somewhere else.
    pub fn within(self, text: &str) -> Self {
        let same = self.len == text.len()
            && text.is_char_boundary(self.cursor)
            && text.is_char_boundary(self.mark);
        if same { self } else { Self::at_end(text) }
    }

    /// Dots in the place of the characters written directly into `out`, reusing its capacity
    /// with zero heap allocations once sized.
    pub fn hidden_into(self, text: &str, out: &mut String) -> Self {
        let dot_len = DOT.len_utf8();
        let own = self.within(text);
        let (total_chars, cursor_chars, mark_chars) = if text.is_ascii() {
            (text.len(), own.cursor, own.mark)
        } else {
            let mut total = 0usize;
            let mut cursor = 0usize;
            let mut mark = 0usize;
            for (byte_idx, _) in text.char_indices() {
                if byte_idx < own.cursor {
                    cursor += 1;
                }
                if byte_idx < own.mark {
                    mark += 1;
                }
                total += 1;
            }
            (total, cursor, mark)
        };
        let hidden_len = total_chars * dot_len;
        let hidden = Self {
            cursor: cursor_chars * dot_len,
            mark: mark_chars * dot_len,
            len: hidden_len,
            column: None,
        };
        out.clear();
        out.reserve(hidden_len);
        const DOTS32: &str = "\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\
                              \u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\
                              \u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\
                              \u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}\u{2022}";
        let mut rem = total_chars;
        while rem >= 32 {
            out.push_str(DOTS32);
            rem -= 32;
        }
        if rem > 0 {
            out.push_str(&DOTS32[..rem * dot_len]);
        }
        hidden
    }

    /// Dots in the place of the characters, and the same cursor between them.
    pub fn hidden(self, text: &str) -> (String, Self) {
        let mut out = String::new();
        let hidden = self.hidden_into(text, &mut out);
        (out, hidden)
    }

    /// The places in `text` for the ones between its dots.
    pub fn revealed(self, text: &str) -> Self {
        let place = |dots: usize| {
            text.char_indices()
                .nth(dots / DOT.len_utf8())
                .map_or(text.len(), |(at, _)| at)
        };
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
    pub fn key(
        &mut self,
        text: &mut String,
        key: EditKey,
        shift: bool,
        ctrl: bool,
        rules: Rules,
    ) -> Reply {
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
                let wanted =
                    column.unwrap_or_else(|| text[line.start..self.cursor].chars().count());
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

    /// Puts text from the clipboard in the place of the selection, reusing `scratch` when
    /// control-character normalization is required (`0` allocations on clean or repeated pastes).
    pub fn paste_with_scratch(
        &mut self,
        text: &mut String,
        new: &str,
        rules: Rules,
        scratch: &mut String,
    ) -> Reply {
        *self = self.within(text);
        self.column = None;
        let page = rules.lines > 1;
        let new = if page {
            new
        } else {
            new.trim_end_matches(['\r', '\n'])
        };
        let is_ascii = new.is_ascii();
        let needs_clean = if is_ascii {
            new.bytes().any(|b| {
                if b == b'\n' {
                    !page
                } else {
                    b < 0x20 || b == 0x7F
                }
            })
        } else {
            new.chars().any(|c| match c {
                '\n' => !page,
                '\r' | '\t' => true,
                c => c.is_control(),
            })
        };
        if !needs_clean {
            return self.insert(text, new, rules);
        }
        scratch.clear();
        scratch.reserve(new.len());
        if is_ascii {
            let bytes = new.as_bytes();
            let mut i = 0usize;
            let mut clean_start = 0usize;
            while i < bytes.len() {
                let b = bytes[i];
                let keep = if b == b'\n' {
                    page
                } else {
                    b >= 0x20 && b != 0x7F
                };
                if keep {
                    i += 1;
                    continue;
                }
                if clean_start < i {
                    scratch.push_str(&new[clean_start..i]);
                }
                if b == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    scratch.push(if page { '\n' } else { ' ' });
                    i += 2;
                } else if b == b'\n' || b == b'\r' || b == b'\t' {
                    scratch.push(' ');
                    i += 1;
                } else {
                    i += 1;
                }
                clean_start = i;
            }
            if clean_start < bytes.len() {
                scratch.push_str(&new[clean_start..]);
            }
        } else {
            let mut chars = new.chars().peekable();
            while let Some(c) = chars.next() {
                let mapped = if c == '\r' && chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                    '\n'
                } else {
                    c
                };
                match mapped {
                    '\n' if page => scratch.push('\n'),
                    '\n' | '\r' | '\t' => scratch.push(' '),
                    c if c.is_control() => {}
                    c => scratch.push(c),
                }
            }
        }
        self.insert(text, scratch, rules)
    }

    /// Puts text from the clipboard in the place of the selection.
    pub fn paste(&mut self, text: &mut String, new: &str, rules: Rules) -> Reply {
        let mut scratch = String::new();
        self.paste_with_scratch(text, new, rules, &mut scratch)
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

    // Puts the part of `new` that has room in the place of the selection.
    fn insert(&mut self, text: &mut String, new: &str, rules: Rules) -> Reply {
        let range = self.selection();
        let room = rules.max.saturating_sub(text.len() - range.len());
        let mut part = &new[..start_of_character(new, room)];
        let ends = |text: &str| text.matches('\n').count();
        let more = rules
            .lines
            .saturating_sub(1 + ends(text) - ends(&text[range.clone()]));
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

// One step for Ctrl+Z: `new` took the place of `old`.
#[derive(Clone, Debug)]
struct Change {
    at: usize,
    old: String,
    new: String,
    before: TextEdit,
    after: TextEdit,
    // Single keys made it, so the next key can join it.
    typed: bool,
}

impl Change {
    // Takes the next key into this step in place without allocating a temporary `Change`. A step
    // holds one word with trailing spaces, or a sequence of deleted characters.
    fn join_parts(
        &mut self,
        typed: bool,
        at: usize,
        old_slice: &str,
        new_slice: &str,
        before: TextEdit,
        after: TextEdit,
    ) -> bool {
        if !(self.typed && typed && before == self.after) {
            return false;
        }
        let word = old_slice.is_empty()
            && !self.new.is_empty()
            && !new_slice.contains('\n')
            && (!self.new.ends_with(char::is_whitespace)
                || new_slice.starts_with(char::is_whitespace));
        let deletes = self.new.is_empty() && new_slice.is_empty();
        if word {
            self.new.push_str(new_slice);
        } else if deletes && at == self.at {
            self.old.push_str(old_slice);
        } else if deletes {
            self.old.insert_str(0, old_slice);
            self.at = at;
        } else {
            return false;
        }
        self.after = after;
        true
    }
}

/// The changes of one text for Ctrl+Z, and the ones that Ctrl+Z took back.
#[derive(Clone, Debug, Default)]
pub struct History {
    // The text after the last change. Another text here means that somebody else wrote it.
    text: String,
    past: VecDeque<Change>,
    next: Vec<Change>,
}

impl History {
    const STEPS: usize = 200;

    /// Handles a key like [`TextEdit::key`]. It also knows Ctrl+Z, Ctrl+Shift+Z and Ctrl+Y.
    pub fn key(
        &mut self,
        edit: &mut TextEdit,
        text: &mut String,
        key: EditKey,
        shift: bool,
        ctrl: bool,
        rules: Rules,
    ) -> Reply {
        match key {
            // The memory keeps no second copy of a password.
            EditKey::Char('z' | 'Z' | 'y' | 'Y') if ctrl && rules.secret => Reply::Used,
            EditKey::Char('z' | 'Z') if ctrl => self.step(edit, text, shift),
            EditKey::Char('y' | 'Y') if ctrl => self.step(edit, text, true),
            _ => self.record(edit, text, true, rules, |edit, text| {
                edit.key(text, key, shift, ctrl, rules)
            }),
        }
    }

    /// Puts text from the clipboard in the place of the selection.
    pub fn paste(
        &mut self,
        edit: &mut TextEdit,
        text: &mut String,
        new: &str,
        rules: Rules,
    ) -> Reply {
        self.record(edit, text, false, rules, |edit, text| {
            edit.paste(text, new, rules)
        })
    }

    /// Puts text from the clipboard in the place of the selection while reusing caller-provided
    /// `paste_scratch` for control-character normalization.
    pub fn paste_with_scratch(
        &mut self,
        edit: &mut TextEdit,
        text: &mut String,
        new: &str,
        rules: Rules,
        paste_scratch: &mut String,
    ) -> Reply {
        self.record(edit, text, false, rules, |edit, text| {
            edit.paste_with_scratch(text, new, rules, paste_scratch)
        })
    }

    /// Whether Undo and Redo have a step in this text.
    pub fn has_steps(&self, text: &str) -> (bool, bool) {
        let known = self.text == text;
        (
            known && !self.past.is_empty(),
            known && !self.next.is_empty(),
        )
    }

    fn follow(&mut self, text: &str) {
        if self.text != text {
            self.text.clear();
            self.text.push_str(text);
            self.past.clear();
            self.next.clear();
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
        let before = TextEdit {
            column: None,
            ..*edit
        };
        let reply = run(edit, text);
        if self.text == *text {
            return reply;
        }
        let at = before.selection().start.min(edit.cursor);
        let old_end = self.text.len() + edit.cursor - text.len();
        let old_slice = &self.text[at..old_end];
        let new_slice = &text[at..edit.cursor];
        let after = TextEdit {
            column: None,
            ..*edit
        };
        self.next.clear();
        let joined = self
            .past
            .back_mut()
            .is_some_and(|last| last.join_parts(typed, at, old_slice, new_slice, before, after));
        if !joined {
            let change = Change {
                at,
                old: old_slice.into(),
                new: new_slice.into(),
                before,
                after,
                typed,
            };
            if self.past.len() == Self::STEPS {
                let _ = self.past.pop_front();
            }
            self.past.push_back(change);
        }
        self.text.clear();
        self.text.push_str(text);
        reply
    }

    // Takes the last change back, or makes it again.
    fn step(&mut self, edit: &mut TextEdit, text: &mut String, again: bool) -> Reply {
        self.follow(text);
        *edit = edit.within(text);
        let change = if again {
            self.next.pop()
        } else {
            self.past.pop_back()
        };
        let Some(mut change) = change else {
            return Reply::Used;
        };
        // No key joins a step that came back.
        change.typed = false;
        let (gone, new, place) = if again {
            (&change.old, &change.new, change.after)
        } else {
            (&change.new, &change.old, change.before)
        };
        text.replace_range(change.at..change.at + gone.len(), new);
        *edit = place;
        self.text.clear();
        self.text.push_str(text);
        if again {
            self.past.push_back(change);
        } else {
            self.next.push(change);
        }
        Reply::Changed
    }
}

// Largest start of a character that is not after `byte`.
fn start_of_character(text: &str, byte: usize) -> usize {
    let mut at = byte.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

fn before(text: &str, at: usize) -> usize {
    text[..at]
        .char_indices()
        .next_back()
        .map_or(0, |(start, _)| start)
}

fn after(text: &str, at: usize) -> usize {
    text[at..].chars().next().map_or(at, |c| at + c.len_utf8())
}

// Bytes of the line around `at`, without its line end.
fn line_of(text: &str, at: usize) -> Range<usize> {
    let start = text[..at].rfind('\n').map_or(0, |end| end + 1);
    let end = text[at..].find('\n').map_or(text.len(), |end| at + end);
    start..end
}
