//! Pinned, immutable source snapshots. The caller provides a trusted root ID.
//! The same object reader serves offline extraction and scoped process inputs.
pub mod frozen;

use crate::{
    toolchain::{Id, digest},
    worker::{Workspace, is_valid_rel_path},
};
use alloc::{collections::BTreeSet, string::String, vec::Vec};
use core::future::Future;
use sha2::{Digest, Sha256};

pub const INDEX_LIMIT: usize = 16 << 20;
const MAX_FILES: usize = 65_536;
const BATCH_FILES: usize = 64;
const HASH_CHUNK: usize = 128 * 1024;
type Result<T> = core::result::Result<T, &'static str>;

/// The backend must reject oversized objects before allocating their data.
/// The reader also checks the bytes returned by the backend on every load.
pub trait Objects {
    fn read(&mut self, id: Id, limit: usize) -> impl Future<Output = Result<Vec<u8>>> + Send;
}

async fn checked(store: &mut impl Objects, id: Id, limit: usize) -> Result<Vec<u8>> {
    let bytes = store.read(id, limit).await?;
    if bytes.len() > limit {
        return Err("oversized source object");
    }
    let mut hash = Sha256::new();
    for (i, chunk) in bytes.chunks(HASH_CHUNK).enumerate() {
        if i > 0 {
            crate::checkpoint().await;
        }
        hash.update(chunk);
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
        let mut index = Self {
            files: Vec::new(),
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
            if !is_valid_rel_path(path)
                || path.contains(['\\', ':'])
                || index.files.len() >= MAX_FILES
                || index
                    .files
                    .last()
                    .is_some_and(|prev| prev.path.as_str() >= path)
                || path
                    .match_indices('/')
                    .any(|(n, _)| index.find(&path[..n]).is_some())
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

    pub fn find(&self, path: &str) -> Option<&File> {
        self.files
            .binary_search_by_key(&path, |f| f.path.as_str())
            .ok()
            .map(|i| &self.files[i])
    }

    /// Validate the whole selection before any reads. Dropping the future
    /// discards the owned workspace, including any partial input grants.
    pub async fn grant(
        &self,
        store: &mut impl Objects,
        mut workspace: Workspace,
        paths: &[&str],
    ) -> Result<Workspace> {
        if paths.is_empty() || paths.len() > self.files.len() {
            return Err("invalid source selection");
        }
        if paths.len() > workspace.remaining_files() {
            return Err("source file count exceeds quota");
        }
        let mut selected = BTreeSet::new();
        let mut remaining = workspace.remaining_bytes();
        for (i, &path) in paths.iter().enumerate() {
            if i > 0 && i % BATCH_FILES == 0 {
                crate::checkpoint().await;
            }
            let file = self.find(path).ok_or("unknown source path")?;
            if !selected.insert(path) || workspace.get(path).is_some() {
                return Err("duplicate source selection");
            }
            if workspace.is_dir(path)
                || path
                    .match_indices('/')
                    .any(|(n, _)| workspace.get(&path[..n]).is_some())
            {
                return Err("source path conflicts with workspace");
            }
            remaining = remaining
                .checked_sub(file.size)
                .ok_or("source inputs exceed quota")?;
        }
        // Cached reads can complete without yielding, including empty files.
        // Bound both the work on paths and the bytes hashed between polls.
        let mut bytes_since_yield = 0;
        for (i, path) in selected.into_iter().enumerate() {
            let file = self.find(path).unwrap();
            if i > 0 && (i % BATCH_FILES == 0 || file.size > HASH_CHUNK - bytes_since_yield) {
                crate::checkpoint().await;
                bytes_since_yield = 0;
            }
            let bytes = file.load(store, workspace.remaining_bytes()).await?;
            bytes_since_yield += bytes.len().min(HASH_CHUNK);
            workspace
                .insert_input(path, bytes)
                .map_err(|_| "source grant failed")?;
        }
        Ok(workspace)
    }
}
