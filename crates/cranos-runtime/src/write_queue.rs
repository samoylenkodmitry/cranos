//! The order of the file changes that go to a slow disk in the background.
//!
//! A change waits here with its contents until it is on the disk. A reader asks here first, so it gets
//! the newest contents. The changes keep their order, because a later file can name an earlier one. Two
//! changes of the same file in a row become one write.
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

pub type Error = &'static str;

pub const FULL: Error = "the boot disk is too slow for more changes";
const MAX_CHANGES: usize = 64;
const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_NEW_BYTES: usize = 128 * 1024 * 1024;
const MAX_FAILURES: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// The whole path. Upper and lower case are the same.
    pub path: String,
    pub data: Arc<Vec<u8>>,
    /// `None`: a small file that replaces an older one. Otherwise a new file, for example a picture. The
    /// volume keeps this many bytes free after it.
    pub new_with_free: Option<u64>,
}

impl Change {
    fn is_for(&self, path: &str) -> bool {
        self.path.eq_ignore_ascii_case(path)
    }
}

#[derive(Debug, Default)]
pub struct WriteQueue {
    /// Each change with the number of its last [`Self::push`]. The first one is on its way to the disk
    /// when `writes` is true.
    changes: VecDeque<(u64, Change)>,
    writes: bool,
    pushed: u64,
    /// The number of the newest change that is no new large file.
    small: u64,
    ended: u64,
    /// The first and the last number of a change that did not reach the disk.
    failures: VecDeque<(u64, u64, Error)>,
}

impl WriteQueue {
    pub const fn new() -> Self {
        Self {
            changes: VecDeque::new(),
            writes: false,
            pushed: 0,
            small: 0,
            ended: 0,
            failures: VecDeque::new(),
        }
    }

    /// Takes a change. A full queue refuses it and keeps the others.
    pub fn push(&mut self, change: Change) -> Result<(), Error> {
        let first = usize::from(self.writes);
        let same = self.changes.len() > first && self.changes.back().is_some_and(|(_, last)| last.is_for(&change.path));
        let others = self.changes.len() - usize::from(same);
        // A large picture leaves the settings their place, and the other way round.
        let is_new = change.new_with_free.is_some();
        let kind = self.changes.iter().take(others).filter(|(_, other)| other.new_with_free.is_some() == is_new);
        let bytes: usize = kind.map(|(_, other)| other.data.len()).sum();
        let limit = if is_new { MAX_NEW_BYTES } else { MAX_BYTES };
        if others == MAX_CHANGES || bytes + change.data.len() > limit {
            return Err(FULL);
        }
        self.changes.truncate(others);
        self.pushed += 1;
        if !is_new {
            self.small = self.pushed;
        }
        self.changes.push_back((self.pushed, change));
        Ok(())
    }

    /// The next change for the disk. It stays readable here until [`Self::end`].
    pub fn begin(&mut self) -> Option<Change> {
        if self.writes {
            return None;
        }
        let (_, change) = self.changes.front()?;
        self.writes = true;
        Some(change.clone())
    }

    /// The change of the last [`Self::begin`] is on the disk, or the disk did not take it.
    pub fn end(&mut self, result: Result<(), Error>) -> Option<Change> {
        if !core::mem::take(&mut self.writes) {
            return None;
        }
        let (number, change) = self.changes.pop_front()?;
        if let Err(error) = result {
            if self.failures.len() == MAX_FAILURES {
                self.failures.pop_front();
            }
            self.failures.push_back((self.ended + 1, number, error));
        }
        self.ended = number;
        Some(change)
    }

    /// Forgets all changes. The disk keeps the older files.
    pub fn clear(&mut self) {
        self.changes.clear();
        (self.writes, self.ended) = (false, self.pushed);
    }

    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }

    /// The contents that the file gets. `None`: the disk has the newest ones.
    pub fn newest(&self, path: &str) -> Option<&Arc<Vec<u8>>> {
        self.changes.iter().rev().find(|(_, change)| change.is_for(path)).map(|(_, change)| &change.data)
    }

    /// The files that wait. A file can be in the list more than one time. The newest one is the last.
    pub fn files(&self) -> impl Iterator<Item = &Change> {
        self.changes.iter().map(|(_, change)| change)
    }

    /// The number of the newest change. See [`Self::result`].
    pub fn number(&self) -> u64 {
        self.pushed
    }

    /// The number of the newest change of a small file. A picture has its own caller, so nobody else waits
    /// for it.
    pub fn number_of_small(&self) -> u64 {
        self.small
    }

    /// The result of a change. `None`: it still waits.
    pub fn result(&self, number: u64) -> Option<Result<(), Error>> {
        if number > self.ended {
            return None;
        }
        let failure = self.failures.iter().find(|(first, last, _)| (*first..=*last).contains(&number));
        Some(failure.map_or(Ok(()), |(.., error)| Err(error)))
    }
}
