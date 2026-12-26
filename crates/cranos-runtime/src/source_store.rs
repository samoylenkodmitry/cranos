//! Pinned, immutable source snapshots. The caller provides a trusted root ID.
//! The same object reader serves offline extraction and scoped process inputs.
pub mod frozen;

use crate::{
    toolchain::{Id, digest},
    worker::{Workspace, is_valid_rel_path},
};
use alloc::{string::String, vec::Vec};
use core::cmp::Ordering;
use core::future::Future;
use sha2::{Digest, Sha256};

pub const INDEX_LIMIT: usize = 16 << 20;
const MAX_FILES: usize = 65_536;
const BATCH_FILES: usize = 64;
const HASH_CHUNK: usize = 128 * 1024;
type Result<T> = core::result::Result<T, &'static str>;

/// Reusable scratch workspace for zero-allocation steady-state [`Index::grant_with_scratch`]
/// validation and batched file indexing.
#[derive(Clone, Debug, Default)]
pub struct GrantScratch {
    selected: Vec<usize>,
    seen_words: Vec<u64>,
    touched_words: Vec<usize>,
}

impl GrantScratch {
    /// Creates empty reusable scratch buffers for [`Index::grant_with_scratch`].
    pub const fn new() -> Self {
        Self {
            selected: Vec::new(),
            seen_words: Vec::new(),
            touched_words: Vec::new(),
        }
    }

    fn reset(&mut self, file_count: usize) {
        self.selected.clear();
        for &w in &self.touched_words {
            if let Some(slot) = self.seen_words.get_mut(w) {
                *slot = 0;
            }
        }
        self.touched_words.clear();
        let needed_words = file_count.div_ceil(64);
        if self.seen_words.len() < needed_words {
            self.seen_words.resize(needed_words, 0);
        }
    }

    #[inline]
    fn mark_selected(&mut self, file_idx: usize) -> bool {
        let word = file_idx >> 6;
        let bit = 1u64 << (file_idx & 63);
        let cur = self.seen_words[word];
        if (cur & bit) != 0 {
            return false;
        }
        if cur == 0 {
            self.touched_words.push(word);
        }
        self.seen_words[word] = cur | bit;
        true
    }
}

#[inline]
fn cmp_str_to_pair(s: &str, left: &str, right: &str) -> Ordering {
    let sb = s.as_bytes();
    let lb = left.as_bytes();
    let rb = right.as_bytes();
    let n1 = sb.len().min(lb.len());
    let ord1 = sb[..n1].cmp(&lb[..n1]);
    if ord1 != Ordering::Equal {
        return ord1;
    }
    if sb.len() < lb.len() {
        return Ordering::Less;
    }
    let rest = &sb[lb.len()..];
    let n2 = rest.len().min(rb.len());
    let ord2 = rest[..n2].cmp(&rb[..n2]);
    if ord2 != Ordering::Equal {
        return ord2;
    }
    rest.len().cmp(&rb.len())
}

#[inline]
fn starts_with_pair(s: &str, left: &str, right: &str) -> bool {
    let sb = s.as_bytes();
    let lb = left.as_bytes();
    let rb = right.as_bytes();
    sb.len() >= lb.len() + rb.len()
        && &sb[..lb.len()] == lb
        && &sb[lb.len()..lb.len() + rb.len()] == rb
}

/// The backend must reject oversized objects before allocating their data.
/// The reader also checks the bytes returned by the backend on every load.
pub trait Objects: Send {
    fn read(&mut self, id: Id, limit: usize) -> impl Future<Output = Result<Vec<u8>>> + Send;
}

async fn checked(store: &mut impl Objects, id: Id, limit: usize) -> Result<Vec<u8>> {
    let bytes = store.read(id, limit).await?;
    if bytes.len() > limit {
        return Err("oversized source object");
    }
    let mut hash = Sha256::new();
    let mut pos = 0;
    while pos < bytes.len() {
        if pos > 0 {
            crate::checkpoint().await;
        }
        let end = (pos + HASH_CHUNK).min(bytes.len());
        hash.update(&bytes[pos..end]);
        pos = end;
    }
    if Id::from(hash.finalize()) != id {
        return Err("invalid source object");
    }
    Ok(bytes)
}

#[derive(Debug)]
pub struct File {
    path: String,
    id: Id,
    size: usize,
    executable: bool,
}

impl File {
    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn id(&self) -> Id {
        self.id
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn executable(&self) -> bool {
        self.executable
    }

    pub async fn load(&self, store: &mut impl Objects, budget: usize) -> Result<Vec<u8>> {
        if self.size > budget {
            return Err("source file exceeds budget");
        }
        let bytes = checked(store, self.id, self.size).await?;
        if bytes.len() != self.size {
            return Err("source file length mismatch");
        }
        Ok(bytes)
    }
}

/// The index uses UTF-8 relative paths sorted by byte order. Parent paths are
/// implicit directories. A file cannot also be a parent, even if another
/// record sorts between the file and its descendant.
#[derive(Debug)]
pub struct Index {
    files: Vec<File>,
    total: usize,
}

impl Index {
    pub async fn open(store: &mut impl Objects, pin: Id) -> Result<Self> {
        let bytes = checked(store, pin, INDEX_LIMIT).await?;
        Self::parse(&bytes).await
    }

    async fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.is_empty() || bytes.len() > INDEX_LIMIT || !bytes.ends_with(b"\n") {
            return Err("invalid source index length");
        }
        let text = core::str::from_utf8(bytes).map_err(|_| "invalid source index encoding")?;
        let line_count = bytes
            .iter()
            .filter(|&&b| b == b'\n')
            .take(MAX_FILES)
            .count();
        let mut index = Self {
            files: Vec::with_capacity(line_count),
            total: 0,
        };
        for (i, row) in text.split_terminator('\n').enumerate() {
            if i > 0 && i % BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            let mut fields = row.splitn(4, ' ');
            let key = fields.next().unwrap_or_default();
            let id = digest(key)?;
            let executable = match fields.next() {
                Some("644") => false,
                Some("755") => true,
                _ => return Err("invalid source mode"),
            };
            let length = fields.next().ok_or("missing source file size")?;
            if key.bytes().any(|c| c.is_ascii_uppercase())
                || !length.bytes().all(|c| c.is_ascii_digit())
                || (length.len() > 1 && length.starts_with('0'))
            {
                return Err("noncanonical source record");
            }
            let size = length.parse().map_err(|_| "invalid source file size")?;
            let path = fields.next().ok_or("missing source path")?;
            let prev_path = index.files.last().map(|f| f.path.as_str());
            if !is_valid_rel_path(path)
                || path.contains(['\\', ':'])
                || index.files.len() >= MAX_FILES
                || prev_path.is_some_and(|prev| prev >= path)
                || path.match_indices('/').any(|(n, _)| {
                    // Since paths are inserted in strict ascending byte order and no previous file
                    // is an ancestor of an earlier file, any prefix shared with `prev` (before '/')
                    // cannot exist in `index` (while exact `prev.len() == n` still runs binary search).
                    let covered_by_prev = prev_path.is_some_and(|prev| {
                        prev.len() > n
                            && prev.as_bytes()[n] == b'/'
                            && prev.as_bytes()[..n] == path.as_bytes()[..n]
                    });
                    !covered_by_prev && index.find(&path[..n]).is_some()
                })
            {
                return Err("invalid or conflicting source path");
            }
            index.total = index
                .total
                .checked_add(size)
                .ok_or("snapshot size overflow")?;
            index.files.push(File {
                path: path.into(),
                id,
                size,
                executable,
            });
        }
        Ok(index)
    }

    pub fn files(&self) -> &[File] {
        &self.files
    }

    pub fn total_bytes(&self) -> usize {
        self.total
    }

    pub fn find_index(&self, path: &str) -> Option<usize> {
        self.files
            .binary_search_by_key(&path, |f| f.path.as_str())
            .ok()
    }

    pub fn find(&self, path: &str) -> Option<&File> {
        self.find_index(path).map(|i| &self.files[i])
    }

    /// Binary-searches `self` for `"{left}{right}"` with zero heap allocations.
    pub fn find_index_joined(&self, left: &str, right: &str) -> Option<usize> {
        self.files
            .binary_search_by(|f| cmp_str_to_pair(&f.path, left, right))
            .ok()
    }

    /// Returns the file entry matching `"{left}{right}"` with zero heap allocations.
    pub fn find_joined(&self, left: &str, right: &str) -> Option<&File> {
        self.find_index_joined(left, right).map(|i| &self.files[i])
    }

    /// Returns the contiguous sorted slice of files whose paths begin with `"{prefix}{tail}"`
    /// in `O(log N)` using zero heap allocations.
    pub fn dir_files_joined(&self, prefix: &str, tail: &str) -> &[File] {
        let start = self
            .files
            .partition_point(|f| cmp_str_to_pair(&f.path, prefix, tail) == Ordering::Less);
        let len = self.files[start..].partition_point(|f| starts_with_pair(&f.path, prefix, tail));
        &self.files[start..start + len]
    }

    /// Returns the contiguous sorted slice of files whose paths begin with `prefix` in `O(log N)`
    /// using zero heap allocations.
    pub fn dir_files(&self, prefix: &str) -> &[File] {
        self.dir_files_joined(prefix, "")
    }

    /// Validate the whole selection before any reads. Dropping the future
    /// discards the owned workspace, including any partial input grants.
    pub async fn grant(
        &self,
        store: &mut impl Objects,
        workspace: Workspace,
        paths: &[&str],
    ) -> Result<Workspace> {
        let mut scratch = GrantScratch::new();
        self.grant_with_scratch(store, workspace, paths, &mut scratch)
            .await
    }

    /// Validates and grants `paths` into `workspace` using caller-reusable `scratch` storage so
    /// repeated validation performs zero `BTreeSet` or auxiliary heap allocations in steady state.
    pub async fn grant_with_scratch(
        &self,
        store: &mut impl Objects,
        workspace: Workspace,
        paths: &[&str],
        scratch: &mut GrantScratch,
    ) -> Result<Workspace> {
        if paths.is_empty() || paths.len() > self.files.len() {
            return Err("invalid source selection");
        }
        if paths.len() > workspace.remaining_files() {
            return Err("source file count exceeds quota");
        }
        scratch.reset(self.files.len());
        let mut remaining = workspace.remaining_bytes();
        let mut already_sorted = true;
        let mut prev_idx: Option<usize> = None;
        for (idx, &path) in paths.iter().enumerate() {
            if idx > 0 && idx % BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            let file_idx = self.find_index(path).ok_or("unknown source path")?;
            remaining = self.preflight_grant_slot(
                &workspace,
                scratch,
                file_idx,
                remaining,
                &mut prev_idx,
                &mut already_sorted,
            )?;
        }
        if !already_sorted {
            scratch.selected.sort_unstable();
        }
        self.load_granted_slots(store, workspace, scratch).await
    }

    pub(crate) async fn grant_indices_with_scratch(
        &self,
        store: &mut impl Objects,
        workspace: Workspace,
        indices: &[usize],
        scratch: &mut GrantScratch,
    ) -> Result<Workspace> {
        if indices.is_empty() || indices.len() > self.files.len() {
            return Err("invalid source selection");
        }
        if indices.len() > workspace.remaining_files() {
            return Err("source file count exceeds quota");
        }
        scratch.reset(self.files.len());
        let mut remaining = workspace.remaining_bytes();
        let mut already_sorted = true;
        let mut prev_idx: Option<usize> = None;
        for (idx, &file_idx) in indices.iter().enumerate() {
            if idx > 0 && idx % BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            if file_idx >= self.files.len() {
                return Err("unknown source path");
            }
            remaining = self.preflight_grant_slot(
                &workspace,
                scratch,
                file_idx,
                remaining,
                &mut prev_idx,
                &mut already_sorted,
            )?;
        }
        if !already_sorted {
            scratch.selected.sort_unstable();
        }
        self.load_granted_slots(store, workspace, scratch).await
    }

    fn preflight_grant_slot(
        &self,
        workspace: &Workspace,
        scratch: &mut GrantScratch,
        file_idx: usize,
        remaining: usize,
        prev_idx: &mut Option<usize>,
        already_sorted: &mut bool,
    ) -> Result<usize> {
        let file = &self.files[file_idx];
        let path = file.path();
        if !scratch.mark_selected(file_idx) || workspace.get(path).is_some() {
            return Err("duplicate source selection");
        }
        if workspace.is_dir(path)
            || path
                .match_indices('/')
                .any(|(n, _)| workspace.get(&path[..n]).is_some())
        {
            return Err("source path conflicts with workspace");
        }
        let next_remaining = remaining
            .checked_sub(file.size)
            .ok_or("source inputs exceed quota")?;
        if let Some(prev) = *prev_idx
            && prev > file_idx
        {
            *already_sorted = false;
        }
        *prev_idx = Some(file_idx);
        scratch.selected.push(file_idx);
        Ok(next_remaining)
    }

    async fn load_granted_slots(
        &self,
        store: &mut impl Objects,
        mut workspace: Workspace,
        scratch: &GrantScratch,
    ) -> Result<Workspace> {
        // Cached reads can complete without yielding, including empty files.
        // Bound both the work on paths and the bytes hashed between polls.
        let mut bytes_since_yield = 0;
        for (i, &file_idx) in scratch.selected.iter().enumerate() {
            let size = self.files[file_idx].size;
            if i > 0 && (i % BATCH_FILES == 0 || size > HASH_CHUNK - bytes_since_yield) {
                crate::checkpoint().await;
                bytes_since_yield = 0;
            }
            let bytes = self.files[file_idx]
                .load(store, workspace.remaining_bytes())
                .await?;
            bytes_since_yield += bytes.len().min(HASH_CHUNK);
            workspace
                .insert_input(self.files[file_idx].path(), bytes)
                .map_err(|_| "source grant failed")?;
        }
        Ok(workspace)
    }
}
