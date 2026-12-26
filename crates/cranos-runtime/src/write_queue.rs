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

/// How a queued FAT32 file change is written and tracked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    /// Small file replacement (settings/configs, `.BAK` backup, retried once, desktop failure toast).
    SmallReplace,
    /// Large new file (captures/recordings); fails if target exists and keeps `free` bytes free.
    New { free: u64 },
    /// Verified copy-on-write replacement (system updates, up to 128 MiB); no blind retry, caller tracks result.
    VerifiedReplace,
    /// Small verified replacement without a `.BAK` copy; the caller has a second file and tracks the result.
    OnlyReplace,
    /// Removes a small file on disk (e.g. clearing a transient crash mark); caller tracks result.
    Remove,
}

/// Latest queued visibility of a file path before it reaches the disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueuedFile<'a> {
    Data(&'a Arc<Vec<u8>>),
    Removed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// The whole path. Upper and lower case are the same.
    pub path: String,
    pub data: Arc<Vec<u8>>,
    pub kind: ChangeKind,
}

impl Change {
    fn is_for(&self, path: &str) -> bool {
        self.path.eq_ignore_ascii_case(path)
    }
}

#[derive(Debug, Default)]
pub struct WriteQueue {
    // Each change with the number of its last `Self::push`. The first one is on its way to the disk
    // when `writes` is true.
    changes: VecDeque<(u64, Change)>,
    writes: bool,
    pushed: u64,
    // The number of the newest change that is no new large file.
    small: u64,
    ended: u64,
    // The first and the last number of a change that did not reach the disk.
    failures: VecDeque<(u64, u64, Error)>,
    // Cached queued byte total per `ChangeKind` bucket for O(1) budget checks.
    bucket_bytes: [usize; 5],
}

#[inline]
const fn bucket_index(kind: ChangeKind) -> usize {
    match kind {
        ChangeKind::SmallReplace => 0,
        ChangeKind::New { .. } => 1,
        ChangeKind::VerifiedReplace => 2,
        ChangeKind::OnlyReplace => 3,
        ChangeKind::Remove => 4,
    }
}

#[inline]
const fn bucket_limit(kind: ChangeKind) -> usize {
    match kind {
        ChangeKind::SmallReplace | ChangeKind::OnlyReplace | ChangeKind::Remove => MAX_BYTES,
        ChangeKind::New { .. } | ChangeKind::VerifiedReplace => MAX_NEW_BYTES,
    }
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
            bucket_bytes: [0; 5],
        }
    }

    /// Takes a change. A full queue refuses it and keeps the others.
    pub fn push(&mut self, change: Change) -> Result<(), Error> {
        let first = usize::from(self.writes);
        let is_small = change.kind == ChangeKind::SmallReplace;
        let same = is_small
            && self.changes.len() > first
            && self.changes.back().is_some_and(|(_, last)| {
                last.kind == ChangeKind::SmallReplace && last.is_for(&change.path)
            });
        let others = self.changes.len() - usize::from(same);
        // Each write class keeps its own byte budget so captures and kernel updates leave settings their place.
        let bucket = bucket_index(change.kind);
        let replaced_bytes = if same {
            self.changes.back().map_or(0, |(_, last)| last.data.len())
        } else {
            0
        };
        let bytes = self.bucket_bytes[bucket] - replaced_bytes;
        let limit = bucket_limit(change.kind);
        if others == MAX_CHANGES || bytes.saturating_add(change.data.len()) > limit {
            return Err(FULL);
        }
        if same && let Some((_, evicted)) = self.changes.pop_back() {
            self.bucket_bytes[bucket] -= evicted.data.len();
        }
        self.pushed += 1;
        if is_small {
            self.small = self.pushed;
        }
        self.bucket_bytes[bucket] += change.data.len();
        self.changes.push_back((self.pushed, change));
        Ok(())
    }

    /// Borrows the next queued change and marks it active without cloning its path or handle.
    pub fn begin_ref(&mut self) -> Option<&Change> {
        if self.writes {
            return None;
        }
        let (_, change) = self.changes.front()?;
        self.writes = true;
        Some(change)
    }

    /// The next change for the disk. It stays readable here until [`Self::end`].
    pub fn begin(&mut self) -> Option<Change> {
        self.begin_ref().cloned()
    }

    /// The change of the last [`Self::begin`] is on the disk, or the disk did not take it.
    pub fn end(&mut self, result: Result<(), Error>) -> Option<Change> {
        if !core::mem::take(&mut self.writes) {
            return None;
        }
        let (number, change) = self.changes.pop_front()?;
        self.bucket_bytes[bucket_index(change.kind)] -= change.data.len();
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
        self.bucket_bytes = [0; 5];
        (self.writes, self.ended) = (false, self.pushed);
    }

    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }

    /// Latest queued state of `path`. `None`: the disk has the newest state.
    pub fn newest_state(&self, path: &str) -> Option<QueuedFile<'_>> {
        self.changes
            .iter()
            .rev()
            .find(|(_, change)| change.is_for(path))
            .map(|(_, change)| {
                if change.kind == ChangeKind::Remove {
                    QueuedFile::Removed
                } else {
                    QueuedFile::Data(&change.data)
                }
            })
    }

    /// The contents that the file gets. `None`: the disk has the newest ones (or a removal is queued).
    pub fn newest(&self, path: &str) -> Option<&Arc<Vec<u8>>> {
        match self.newest_state(path) {
            Some(QueuedFile::Data(data)) => Some(data),
            Some(QueuedFile::Removed) | None => None,
        }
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
        let failure = self
            .failures
            .iter()
            .rev()
            .find(|(first, last, _)| (*first..=*last).contains(&number));
        Some(failure.map_or(Ok(()), |(.., error)| Err(error)))
    }
}
