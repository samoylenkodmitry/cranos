//! Selected rows of a list of files.

use alloc::{string::String, vec::Vec};

/// How a click changes the selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pick {
    /// Selects one row.
    #[default]
    One,
    /// Adds a row or takes it away.
    Toggle,
    /// Selects all rows from the last single click to this one.
    Range,
}

impl Pick {
    pub const fn of(ctrl: bool, shift: bool) -> Self {
        match (ctrl, shift) {
            (_, true) => Self::Range,
            (true, false) => Self::Toggle,
            (false, false) => Self::One,
        }
    }
}

/// Names of the selected rows. A name exists once in a folder, so a new list keeps the selection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    names: Vec<String>,
    anchor: Option<String>,
    lead: Option<String>,
}

impl Selection {
    pub fn one(name: &str) -> Self {
        Self {
            names: [name.into()].into(),
            anchor: Some(name.into()),
            lead: Some(name.into()),
        }
    }

    pub fn many(names: impl IntoIterator<Item = String>) -> Self {
        let iter = names.into_iter();
        let mut out = Vec::with_capacity(iter.size_hint().0);
        for name in iter {
            out.push(name);
        }
        Self {
            anchor: out.first().cloned(),
            lead: out.last().cloned(),
            names: out,
        }
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn has(&self, name: &str) -> bool {
        self.names.iter().any(|known| known == name)
    }

    pub fn lead(&self) -> Option<&str> {
        self.lead.as_deref()
    }

    /// Click on the row `name` of the list `rows`.
    pub fn pick(&mut self, rows: &[&str], name: &str, how: Pick) {
        let place = |name: &str| rows.iter().position(|row| *row == name);
        let range = (how == Pick::Range)
            .then(|| Some((place(self.anchor.as_deref()?)?, place(name)?)))
            .flatten();
        match (how, range) {
            (Pick::Range, Some((from, to))) => {
                let slice = &rows[from.min(to)..=from.max(to)];
                self.names.clear();
                self.names.reserve(slice.len());
                for &row in slice {
                    self.names.push(String::from(row));
                }
            }
            (Pick::Toggle, _) if self.has(name) => {
                self.names.retain(|known| known != name);
                self.anchor = Some(name.into());
            }
            (Pick::Toggle, _) => {
                self.names.push(name.into());
                self.anchor = Some(name.into());
            }
            _ => {
                *self = Self::one(name);
                return;
            }
        }
        self.lead = Some(name.into());
    }

    /// Moves from the last row to its neighbor. Returns the place of the new row.
    pub fn step(&mut self, rows: &[&str], down: bool, how: Pick) -> Option<usize> {
        let last = rows.len().checked_sub(1)?;
        let next = match self
            .lead()
            .and_then(|lead| rows.iter().position(|row| *row == lead))
        {
            Some(at) if down => (at + 1).min(last),
            Some(at) => at.saturating_sub(1),
            None if down => 0,
            None => last,
        };
        self.pick(
            rows,
            rows[next],
            if how == Pick::Range {
                Pick::Range
            } else {
                Pick::One
            },
        );
        Some(next)
    }

    /// Forgets the rows that a new list does not have.
    pub fn keep(&mut self, rows: &[&str]) {
        let there = |name: &String| rows.contains(&name.as_str());
        self.names.retain(there);
        self.anchor.take_if(|name| !there(name));
        self.lead.take_if(|name| !there(name));
    }
}
