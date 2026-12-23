//! Text of a name while the person types it.

use alloc::string::String;

use super::names;

/// A name and the caret in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameEdit {
    /// Text before the caret.
    pub before: String,
    /// Text after the caret.
    pub after: String,
    /// The text before the caret has a mark. The next letter replaces it.
    pub marked: bool,
}

impl NameEdit {
    /// Starts with a mark on the name without its extension. A folder has no extension.
    pub fn new(name: &str, is_dir: bool) -> Self {
        let (stem, extension) = if is_dir { (name, "") } else { names::split(name) };
        Self { before: stem.into(), after: extension.into(), marked: true }
    }

    pub fn text(&self) -> String {
        [self.before.as_str(), self.after.as_str()].concat()
    }

    pub fn insert(&mut self, c: char) {
        if core::mem::take(&mut self.marked) {
            self.before.clear();
        }
        if !c.is_control() && self.before.len() + self.after.len() < 255 {
            self.before.push(c);
        }
    }

    /// Deletes the mark or the letter before the caret.
    pub fn backspace(&mut self) {
        if core::mem::take(&mut self.marked) {
            self.before.clear();
        } else {
            self.before.pop();
        }
    }

    /// Deletes the mark or the letter after the caret.
    pub fn delete(&mut self) {
        if core::mem::take(&mut self.marked) {
            self.before.clear();
        } else if !self.after.is_empty() {
            self.after.remove(0);
        }
    }

    /// Moves the caret by one letter, or to the end of the text.
    pub fn go(&mut self, forward: bool, all: bool) {
        let marked = core::mem::take(&mut self.marked);
        match (forward, all) {
            (true, true) => self.before.push_str(&core::mem::take(&mut self.after)),
            (false, true) => self.after.insert_str(0, &core::mem::take(&mut self.before)),
            // The caret stands at the end of the mark. The first step back goes to its start.
            (false, false) if marked => self.after.insert_str(0, &core::mem::take(&mut self.before)),
            (true, false) if marked => {}
            (true, false) if !self.after.is_empty() => self.before.push(self.after.remove(0)),
            (false, false) => {
                if let Some(c) = self.before.pop() {
                    self.after.insert(0, c);
                }
            }
            _ => {}
        }
    }
}
