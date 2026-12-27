//! The switch "Keep programs after a close" of a container.
//!
//! CranOS keeps the memory of a closed program in the RAM and on the disk, so the next start continues
//! it. The person can switch this off for a container. The switch is on for each new one.

#![forbid(unsafe_code)]

use alloc::{string::String, vec::Vec};
use sha2::{Digest, Sha256};

/// The name of the stored Windows in the store.
pub const WINDOWS: &str = "base:@windows";
/// The pages that a container of the stored Windows changes at its start, see [`crate::page_copies::StartPages`].
pub const WINDOWS_PAGES: &str = "base:@windows-pages";

fn program_of(copy: &str) -> &str {
    copy.split(['+', '~']).next().unwrap_or(copy)
}

/// What the catalog says about the copies of closed programs. A copy has the name from
/// [`crate::vm_snapshot::app_slot`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rules {
    rows: Vec<(String, bool)>,
    refused: Vec<String>,
    more: Option<u64>,
}

impl Rules {
    /// Without a catalog each copy stays.
    pub const fn unknown() -> Self {
        Self {
            rows: Vec::new(),
            refused: Vec::new(),
            more: None,
        }
    }

    /// Takes the names of the copies and the switch of each program in the catalog. Programs with one guest
    /// have one name for it.
    pub fn new(rows: Vec<(String, bool)>) -> Self {
        Self {
            rows,
            refused: Vec::new(),
            more: None,
        }
    }

    /// Refuses the copy of a started system, for example of a Windows with the sign-in of a person.
    pub fn without_system(mut self, copy: &str) -> Self {
        self.refused.push(copy.into());
        self
    }

    /// The free blocks can have old memory until the index has this mark too.
    pub fn with_mark(mut self, mark: Option<u64>) -> Self {
        self.more = mark;
        self
    }

    /// The names from [`Self::without_system`].
    pub fn refused_systems(&self) -> &[String] {
        &self.refused
    }

    /// Returns false for a copy that CranOS must neither make nor use. CranOS overwrites it on the disk.
    pub fn allows(&self, copy: &str) -> bool {
        // A template has no home and no data of a program.
        if copy.starts_with("base:") {
            return !self.refused.iter().any(|refused| refused == copy);
        }
        if self.rows.iter().any(|(name, _)| name == copy) {
            return self
                .rows
                .iter()
                .filter(|(name, _)| name == copy)
                .all(|(_, keeps)| *keeps);
        }
        // The program had this copy with other graphics or another home.
        let program = program_of(copy);
        self.rows
            .iter()
            .filter(|(name, _)| program_of(name) == program)
            .all(|(_, keeps)| *keeps)
    }

    /// The marks of the programs with the switch off, behind the mark from [`Self::with_mark`].
    pub fn off(&self) -> Vec<u64> {
        let mut out = Vec::with_capacity(self.rows.len() + usize::from(self.more.is_some()));
        if let Some(m) = self.more {
            out.push(m);
        }
        let start = out.len();
        for (name, keeps) in &self.rows {
            if !keeps {
                out.push(mark(name));
            }
        }
        out[start..].sort_unstable();
        if start == 0 {
            out.dedup();
        } else {
            let mut write = start;
            for read in start..out.len() {
                if write == start || out[read] != out[write - 1] {
                    out[write] = out[read];
                    write += 1;
                }
            }
            out.truncate(write);
        }
        out
    }
}

/// The index of the store has a short mark for each program without copies.
pub fn mark(copy: &str) -> u64 {
    let hash = Sha256::digest(copy.as_bytes());
    hash.first_chunk()
        .map_or(0, |bytes| u64::from_le_bytes(*bytes))
}

#[cfg(test)]
#[path = "tests/kept_memory_tests.rs"]
mod tests;
