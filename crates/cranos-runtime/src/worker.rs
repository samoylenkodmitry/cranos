//! Headless Ring-3 native worker ABI, memory bounds, and scoped workspace VFS (Track F Stage 1).
//!
//! Pure `no_std` contract shared between the CranOS kernel process host and hosted Ring-3
//! user programs (`x86_64-unknown-cranos`). All paths stay strictly scoped to an owned
//! workspace with zero ambient host filesystem access.

use alloc::{
    collections::{BTreeMap, BTreeSet},
    string::{String, ToString},
    vec::Vec,
};

use crate::elf;
use crate::process::BASE;

#[path = "spawn_client.rs"]
mod spawn_client;
pub use spawn_client::*;

/// ABI version passed in `rdi` to headless worker `_start(version)`.
pub const WORKER_ABI_VERSION: u64 = 0x4352_574B_0001_0001; // "CRWK" v1.1

/// Virtual address layout inside private `PML4[1]` (`0x80_0000_0000 .. 0x100_0000_0000`).
pub const WORKER_PAGE: usize = 4096;
pub const WORKER_IMAGE_START: u64 = BASE + (2 << 20);
pub const WORKER_IMAGE_END: u64 = BASE + (512 << 20);
pub const WORKER_IMAGE_LIMIT: usize = 448 << 20;
pub const WORKER_STACK_LEN: usize = 8 << 20;
pub const WORKER_STACK_MAX_LEN: usize = 64 << 20;
pub const WORKER_STACK_TOP: u64 =
    BASE + (512 << 20) + (8 << 20) + (WORKER_STACK_MAX_LEN as u64);
pub const WORKER_STACK_BASE: u64 = WORKER_STACK_TOP - WORKER_STACK_LEN as u64;
pub const WORKER_MMAP_BASE: u64 = BASE + (640 << 20);
pub const WORKER_MMAP_END: u64 = BASE + (64 << 30);
pub const WORKER_USER_END: u64 = BASE + (512u64 << 30);

/// Default per-process dynamic memory cap (256 MiB) and spawn nesting ceiling.
pub const DEFAULT_MEMORY_LIMIT: usize = 256 << 20;
pub const DEFAULT_WORKSPACE_FILES: usize = 1024;
pub const DEFAULT_WORKSPACE_BYTES: usize = 128 << 20;
pub const MAX_OPEN_FDS: usize = 64;
pub const MAX_SPAWN_DEPTH: u8 = 4;

/// `INT 0x81` syscall numbers (`rax`).
pub const SYS_EXIT: u64 = 1;
pub const SYS_WRITE: u64 = 2;
pub const SYS_READ: u64 = 3;
pub const SYS_OPEN: u64 = 4;
pub const SYS_CLOSE: u64 = 5;
pub const SYS_SEEK: u64 = 6;
pub const SYS_STAT: u64 = 7;
pub const SYS_REMOVE: u64 = 8;
pub const SYS_LIST: u64 = 9;
pub const SYS_ARGC: u64 = 10;
pub const SYS_ARGV: u64 = 11;
pub const SYS_GETENV: u64 = 12;
pub const SYS_CLOCK_NANOS: u64 = 13;
pub const SYS_MMAP: u64 = 14;
pub const SYS_MUNMAP: u64 = 15;
pub const SYS_SET_TLS: u64 = 16;
pub const SYS_SPAWN_WAIT: u64 = 17;
pub const SYS_DRV_OP: u64 = 18;
pub const SYS_FSTAT: u64 = 19;
pub const SYS_METADATA: u64 = 20;
pub const SYS_MKDIR: u64 = 21;
pub const SYS_RMDIR: u64 = 22;
pub const SYS_RENAME: u64 = 23;
pub const SYS_GETCWD: u64 = 24;
pub const SYS_CHDIR: u64 = 25;
pub const SYS_ENVIRON: u64 = 26;
pub const SYS_RANDOM: u64 = 27;
pub const SYS_READDIR: u64 = 28;
pub const SYS_SERVICE_IPC: u64 = 29;

/// Open flags (`SYS_OPEN` `rdx`).
pub const O_RDONLY: u64 = 0;
pub const O_WRONLY: u64 = 1;
pub const O_RDWR: u64 = 2;
pub const O_ACCMODE: u64 = 3;
pub const O_CREAT: u64 = 0x40;
pub const O_EXCL: u64 = 0x80;
pub const O_TRUNC: u64 = 0x200;
pub const O_APPEND: u64 = 0x400;

/// Seek origins (`SYS_SEEK` `rdx`).
pub const SEEK_SET: u64 = 0;
pub const SEEK_CUR: u64 = 1;
pub const SEEK_END: u64 = 2;

/// Reserved stdio descriptors.
pub const FD_STDIN: u64 = 0;
pub const FD_STDOUT: u64 = 1;
pub const FD_STDERR: u64 = 2;
pub const FD_FIRST_FILE: u64 = 3;

/// Negative errno replies returned in `rax`.
pub const EPERM: i64 = -1;
pub const ENOENT: i64 = -2;
pub const EIO: i64 = -5;
pub const EBADF: i64 = -9;
pub const EAGAIN: i64 = -11;
pub const ENOMEM: i64 = -12;
pub const EACCES: i64 = -13;
pub const EFAULT: i64 = -14;
pub const EEXIST: i64 = -17;
pub const ENODEV: i64 = -19;
pub const ENOTDIR: i64 = -20;
pub const EISDIR: i64 = -21;
pub const EINVAL: i64 = -22;
pub const EMFILE: i64 = -24;
pub const ENOSPC: i64 = -28;
pub const ENAMETOOLONG: i64 = -36;
pub const ENOSYS: i64 = -38;
pub const ENOTEMPTY: i64 = -39;
pub const ELOOP: i64 = -40;

/// Metadata flags returned by `SYS_FSTAT` and `SYS_METADATA`.
pub const STAT_FLAG_DIR: u32 = 1 << 0;
pub const STAT_FLAG_READONLY: u32 = 1 << 1;

/// Fixed 16-byte metadata reply written by `SYS_FSTAT` / `SYS_METADATA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatInfo {
    pub size: u64,
    pub flags: u32,
}

impl StatInfo {
    pub const WIRE_LEN: usize = 16;

    pub fn encode(self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        out[0..8].copy_from_slice(&self.size.to_le_bytes());
        out[8..12].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn decode(raw: &[u8]) -> Option<Self> {
        if raw.len() < Self::WIRE_LEN {
            return None;
        }
        let size = u64::from_le_bytes(raw[0..8].try_into().ok()?);
        let flags = u32::from_le_bytes(raw[8..12].try_into().ok()?);
        Some(Self { size, flags })
    }
}

/// Validates a statically linked Ring-3 worker ELF64 image with strict W^X enforcement.
pub fn worker_image(bytes: &[u8]) -> Result<elf::Image, String> {
    if bytes.len() > WORKER_IMAGE_LIMIT {
        return Err(String::from("worker image exceeds 448 MiB"));
    }
    let image = elf::parse(bytes)?;
    if image.dynamic {
        return Err(String::from("expected a statically linked worker executable"));
    }
    let mut next = WORKER_IMAGE_START;
    let mut found_entry = false;
    for segment in &image.segments {
        if segment.writable && segment.executable {
            return Err(String::from("worker segment violates W^X"));
        }
        let end = segment
            .start
            .checked_add(segment.len as u64)
            .ok_or("worker address overflow")?;
        if segment.start % (WORKER_PAGE as u64) != 0
            || segment.start < next
            || end > WORKER_IMAGE_END
        {
            return Err(String::from("overlapping, unaligned or out-of-range worker segment"));
        }
        if segment.executable
            && (segment.start..segment.start + segment.file_len as u64).contains(&image.entry)
        {
            found_entry = true;
        }
        next = end.next_multiple_of(WORKER_PAGE as u64);
    }
    if !found_entry {
        return Err(String::from("worker entry must point into executable file bytes"));
    }
    Ok(image)
}

/// Computes the exact checked minimum physical bytes required to load `image` with the default
/// stack size before allocating any pages.
pub fn worker_image_min_bytes(image: &elf::Image) -> Option<usize> {
    worker_image_min_bytes_with_stack(image, WORKER_STACK_LEN)
}

/// Computes the exact checked minimum physical bytes required to load `image` (base page tables,
/// distinct 2 MiB leaf page tables + PDs, exit trampoline, all ELF segments, and `stack_len`
/// worker stack) before allocating any pages.
pub fn worker_image_min_bytes_with_stack(image: &elf::Image, stack_len: usize) -> Option<usize> {
    if !(WORKER_STACK_LEN..=WORKER_STACK_MAX_LEN).contains(&stack_len)
        || stack_len % WORKER_PAGE != 0
    {
        return None;
    }
    let stack_base = WORKER_STACK_TOP.checked_sub(stack_len as u64)?;
    let mut pds = BTreeSet::new();
    let mut pts = BTreeSet::new();
    pds.insert(0u64);
    let mut region_bytes = 0usize;

    let mut account_range = |va: u64, len: usize| -> Option<()> {
        let aligned = len.checked_next_multiple_of(WORKER_PAGE)?;
        if aligned == 0 {
            return None;
        }
        let end = va.checked_add(aligned as u64)?;
        let rel_start = va.checked_sub(BASE)?;
        let rel_end = end.checked_sub(BASE)?.checked_sub(1)?;
        let first_pd = rel_start >> 30;
        let last_pd = rel_end >> 30;
        for pd in first_pd..=last_pd {
            pds.insert(pd);
        }
        let first_pt = rel_start >> 21;
        let last_pt = rel_end >> 21;
        for pt in first_pt..=last_pt {
            pts.insert(pt);
        }
        region_bytes = region_bytes.checked_add(aligned)?;
        Some(())
    };

    account_range(BASE + WORKER_PAGE as u64, WORKER_PAGE)?;
    for seg in &image.segments {
        account_range(seg.start, seg.len)?;
    }
    account_range(stack_base, stack_len)?;

    let table_pages = pds.len().checked_add(pts.len())?.checked_add(2)?;
    let table_bytes = table_pages.checked_mul(WORKER_PAGE)?;
    region_bytes.checked_add(table_bytes)
}

/// Validates a canonical user-space address allowed for TLS (`FS_BASE`).
pub const fn is_valid_tls_base(va: u64) -> bool {
    va == 0 || (va >= BASE && va < WORKER_USER_END)
}

/// Validates a relative scoped workspace path (no traversal, leading `/`, or control characters).
pub fn is_valid_rel_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 240
        && !path.chars().any(char::is_control)
        && !path.split('/').any(|seg| matches!(seg, "" | "." | ".."))
}

/// Normalizes a path relative to `cwd` (or workspace root when starting with `/`), rejecting
/// traversal above workspace root, control characters, and lengths above 240 bytes.
/// Returns `""` for the workspace root directory.
pub fn resolve_scoped_path(cwd: &str, raw: &str) -> Result<String, i64> {
    if raw.len() > 240 {
        return Err(ENAMETOOLONG);
    }
    if raw.chars().any(char::is_control) {
        return Err(EINVAL);
    }
    let mut parts: Vec<&str> = Vec::new();
    if !raw.starts_with('/') && !cwd.is_empty() {
        for seg in cwd.split('/').filter(|s| !s.is_empty()) {
            parts.push(seg);
        }
    }
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(EINVAL);
                }
            }
            other => parts.push(other),
        }
    }
    let normalized = parts.join("/");
    if normalized.len() > 240 {
        return Err(ENAMETOOLONG);
    }
    Ok(normalized)
}

fn paths_collide(a: &str, b: &str) -> bool {
    a == b
        || a.strip_prefix(b).is_some_and(|rest| rest.starts_with('/'))
        || b.strip_prefix(a).is_some_and(|rest| rest.starts_with('/'))
}

/// Byte and file breakdown of a [`Workspace`] across compilation and link stages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceUsage {
    pub total_files: usize,
    pub total_bytes: usize,
    pub source_files: usize,
    pub source_bytes: usize,
    pub macro_worker_files: usize,
    pub macro_worker_bytes: usize,
    pub archive_files: usize,
    pub archive_bytes: usize,
    pub sysroot_files: usize,
    pub sysroot_bytes: usize,
}

/// Owned, quota-enforced workspace file store shared only with the active worker tree.
#[derive(Clone, Debug)]
pub struct Workspace {
    files: BTreeMap<String, Vec<u8>>,
    inputs: BTreeSet<String>,
    mounted: BTreeSet<String>,
    step_inputs: Vec<String>,
    dirs: BTreeSet<String>,
    total_bytes: usize,
    mounted_bytes: usize,
    max_files: usize,
    max_bytes: usize,
    has_mount: bool,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new(DEFAULT_WORKSPACE_FILES, DEFAULT_WORKSPACE_BYTES)
    }
}

impl Workspace {
    pub fn new(max_files: usize, max_bytes: usize) -> Self {
        Self {
            files: BTreeMap::new(),
            inputs: BTreeSet::new(),
            mounted: BTreeSet::new(),
            step_inputs: Vec::new(),
            dirs: BTreeSet::new(),
            total_bytes: 0,
            mounted_bytes: 0,
            max_files,
            max_bytes,
            has_mount: false,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn remaining_bytes(&self) -> usize {
        self.max_bytes - self.total_bytes
    }

    pub fn remaining_files(&self) -> usize {
        self.max_files - self.files.len()
    }

    /// Writable byte budget excluding bytes permanently held by an attached read-only mount.
    pub fn writable_budget_bytes(&self) -> usize {
        self.max_bytes.saturating_sub(self.mounted_bytes)
    }

    /// Computes a deterministic breakdown of workspace files and bytes by role.
    pub fn usage(&self) -> WorkspaceUsage {
        let mut usage = WorkspaceUsage {
            total_files: self.files.len(),
            total_bytes: self.total_bytes,
            ..WorkspaceUsage::default()
        };
        for (path, data) in &self.files {
            let len = data.len();
            if path.starts_with("macros/") {
                usage.macro_worker_files += 1;
                usage.macro_worker_bytes += len;
            } else if path.starts_with("tmp/") {
                usage.archive_files += 1;
                usage.archive_bytes += len;
            } else if path.starts_with("lib/")
                || (!path.contains('/') && path.ends_with(".json"))
            {
                usage.sysroot_files += 1;
                usage.sysroot_bytes += len;
            } else if path.starts_with("cranos/")
                || path.starts_with("vendor/")
                || path.starts_with("gen/")
            {
                usage.source_files += 1;
                usage.source_bytes += len;
            }
        }
        usage
    }

    /// Raises workspace file and writable byte budgets monotonically for large self-hosted builds.
    pub fn raise_limits(&mut self, max_files: usize, max_bytes: usize) {
        if max_files > self.max_files {
            self.max_files = max_files;
        }
        let target = max_bytes.saturating_add(self.mounted_bytes);
        if target > self.max_bytes {
            self.max_bytes = target;
        }
    }

    /// Reclaims intermediate compiler archives, mounted sysroot metadata, and macro workers
    /// outside `keep` before launching the static linker, preserving user workspace files
    /// and returning the total bytes reclaimed.
    pub fn prune_for_link(&mut self, keep: &[&str]) -> usize {
        let before_bytes = self.total_bytes;
        let mut dropped_mounted_bytes = 0usize;
        let should_drop = |name: &str| {
            (name.starts_with("tmp/")
                || name.starts_with("lib/")
                || name.starts_with("macros/"))
                && !keep.contains(&name)
        };
        self.files.retain(|name, data| {
            if should_drop(name) {
                if self.mounted.remove(name) {
                    dropped_mounted_bytes += data.len();
                }
                false
            } else {
                true
            }
        });
        self.inputs.retain(|name| self.files.contains_key(name));
        self.step_inputs.retain(|name| self.files.contains_key(name));
        self.mounted_bytes = self.mounted_bytes.saturating_sub(dropped_mounted_bytes);
        self.max_bytes = self.max_bytes.saturating_sub(dropped_mounted_bytes);
        self.total_bytes = self.files.values().map(Vec::len).sum();
        before_bytes.saturating_sub(self.total_bytes)
    }

    /// Attach one independently bounded set of read-only files. The two
    /// sets share the file count limit. Only bytes permanently held by the
    /// mount increase the combined limit. The writable budget stays fixed.
    /// A failed attachment drops both workspaces, including partial grants.
    pub fn mount_inputs(mut self, inputs: Self) -> Result<Self, i64> {
        if self.has_mount
            || inputs.has_mount
            || !inputs.step_inputs.is_empty()
            || !inputs.dirs.is_empty()
            || inputs.files.len() != inputs.inputs.len()
        {
            return Err(EINVAL);
        }
        if inputs.total_bytes > self.max_bytes || inputs.file_count() > self.remaining_files() {
            return Err(ENOSPC);
        }
        let added_bytes = inputs.total_bytes;
        self.max_bytes = self
            .max_bytes
            .checked_add(added_bytes)
            .ok_or(ENOSPC)?;
        self.mounted_bytes = added_bytes;
        for (name, bytes) in inputs.files {
            self.insert_input(&name, bytes)?;
            self.mounted.insert(name);
        }
        self.has_mount = true;
        Ok(self)
    }

    /// Immutable inputs count against the same quota as writable files. They
    /// cannot replace a path that might already have a writable descriptor.
    pub fn insert_input(&mut self, path: &str, data: Vec<u8>) -> Result<(), i64> {
        if self.files.contains_key(path) {
            return Err(EEXIST);
        }
        self.insert(path, data)?;
        self.inputs.insert(path.to_string());
        Ok(())
    }

    /// Reserve new paths for a single compiler step. Existing inputs,
    /// including mounted files, must never expire with the step.
    pub(crate) fn scope_inputs(&mut self, paths: &[&str]) -> Result<(), i64> {
        if !self.step_inputs.is_empty() || paths.iter().any(|p| self.inputs.contains(*p)) {
            return Err(EINVAL);
        }
        self.step_inputs = paths.iter().map(|p| String::from(*p)).collect();
        Ok(())
    }

    /// After a worker exits, carry only its declared output into the next
    /// process. No writable scratch files or directories cross this boundary.
    pub fn seal_output(mut self, path: &str) -> Result<Self, i64> {
        if self.inputs.contains(path) || self.get(path).is_none_or(|data| data.is_empty()) {
            return Err(EINVAL);
        }
        for name in self.step_inputs.drain(..) {
            self.inputs.remove(&name);
        }
        self.inputs.insert(path.to_string());
        self.files.retain(|name, _| self.inputs.contains(name));
        self.dirs.clear();
        self.total_bytes = self.files.values().map(Vec::len).sum();
        Ok(self)
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn get(&self, path: &str) -> Option<&[u8]> {
        self.files.get(path).map(Vec::as_slice)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.files.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }

    pub fn into_files(self) -> Vec<(String, Vec<u8>)> {
        self.files.into_iter().collect()
    }

    /// Inserts or replaces a file while enforcing path safety, directory collision checks, and
    /// file-count / byte quotas.
    pub fn insert(&mut self, path: &str, data: Vec<u8>) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(if path.len() > 240 { ENAMETOOLONG } else { EINVAL });
        }
        if self.inputs.contains(path) {
            return Err(EACCES);
        }
        if self.is_dir(path) {
            return Err(EEXIST);
        }
        let existing_len = if let Some(prev) = self.files.get(path) {
            prev.len()
        } else {
            if self.files.len() >= self.max_files {
                return Err(ENOSPC);
            }
            if self.files.keys().any(|k| paths_collide(k, path)) {
                return Err(EEXIST);
            }
            0
        };
        let next_total = self
            .total_bytes
            .saturating_sub(existing_len)
            .checked_add(data.len())
            .ok_or(ENOSPC)?;
        if next_total > self.max_bytes {
            return Err(ENOSPC);
        }
        self.total_bytes = next_total;
        self.files.insert(path.to_string(), data);
        Ok(())
    }

    pub fn remove(&mut self, path: &str) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(EINVAL);
        }
        if self.inputs.contains(path) {
            return Err(EACCES);
        }
        if self.is_dir(path) {
            return Err(EISDIR);
        }
        let Some(removed) = self.files.remove(path) else {
            return Err(ENOENT);
        };
        self.total_bytes = self.total_bytes.saturating_sub(removed.len());
        Ok(())
    }

    pub fn is_dir(&self, path: &str) -> bool {
        if path.is_empty() {
            return true;
        }
        if self.dirs.contains(path) {
            return true;
        }
        self.files
            .keys()
            .chain(self.dirs.iter())
            .any(|k| k.strip_prefix(path).is_some_and(|rest| rest.starts_with('/')))
    }

    pub fn metadata(&self, path: &str) -> Result<StatInfo, i64> {
        if path.is_empty() {
            return Ok(StatInfo {
                size: 0,
                flags: STAT_FLAG_DIR,
            });
        }
        if !is_valid_rel_path(path) {
            return Err(EINVAL);
        }
        if let Some(data) = self.files.get(path) {
            let flags = if self.inputs.contains(path) {
                STAT_FLAG_READONLY
            } else {
                0
            };
            return Ok(StatInfo {
                size: data.len() as u64,
                flags,
            });
        }
        if self.is_dir(path) {
            return Ok(StatInfo {
                size: 0,
                flags: STAT_FLAG_DIR,
            });
        }
        Err(ENOENT)
    }

    pub fn mkdir(&mut self, path: &str) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(if path.len() > 240 { ENAMETOOLONG } else { EINVAL });
        }
        if self.files.contains_key(path) || self.is_dir(path) {
            return Err(EEXIST);
        }
        // Reject if any prefix is an existing regular file.
        let mut prefix = path;
        while let Some((parent, _)) = prefix.rsplit_once('/') {
            if self.files.contains_key(parent) {
                return Err(ENOTDIR);
            }
            prefix = parent;
        }
        if self.dirs.len() >= self.max_files {
            return Err(ENOSPC);
        }
        self.dirs.insert(path.to_string());
        Ok(())
    }

    pub fn rmdir(&mut self, path: &str) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(EINVAL);
        }
        if self.files.contains_key(path) {
            return Err(ENOTDIR);
        }
        if !self.is_dir(path) {
            return Err(ENOENT);
        }
        let has_children = self
            .files
            .keys()
            .chain(self.dirs.iter())
            .any(|k| k.strip_prefix(path).is_some_and(|rest| rest.starts_with('/')));
        if has_children {
            return Err(ENOTEMPTY);
        }
        self.dirs.remove(path);
        Ok(())
    }

    pub fn rename(&mut self, from: &str, to: &str) -> Result<(), i64> {
        if !is_valid_rel_path(from) || !is_valid_rel_path(to) {
            return Err(EINVAL);
        }
        if self.inputs.contains(from) || self.inputs.contains(to) {
            return Err(EACCES);
        }
        if from == to {
            return if self.files.contains_key(from) || self.is_dir(from) {
                Ok(())
            } else {
                Err(ENOENT)
            };
        }
        if self.is_dir(to) {
            return Err(EISDIR);
        }
        if !self.files.contains_key(from) {
            return Err(ENOENT);
        }
        if to.strip_prefix(from).is_some_and(|r| r.starts_with('/')) {
            return Err(ENOTDIR);
        }
        if !self.files.contains_key(to)
            && self.files.keys().any(|k| k != from && paths_collide(k, to))
        {
            return Err(EEXIST);
        }
        let data = self.files.remove(from).expect("checked present");
        let existing_to_len = self.files.get(to).map_or(0, Vec::len);
        self.total_bytes = self.total_bytes.saturating_sub(existing_to_len);
        self.files.insert(to.to_string(), data);
        Ok(())
    }

    /// Formats immediate children of `dir` (`""` for root) as `F<name>\0` or `D<name>\0`.
    pub fn readdir(&self, dir: &str) -> Result<Vec<u8>, i64> {
        if !dir.is_empty() && !is_valid_rel_path(dir) {
            return Err(EINVAL);
        }
        if !dir.is_empty() && self.files.contains_key(dir) {
            return Err(ENOTDIR);
        }
        if !self.is_dir(dir) {
            return Err(ENOENT);
        }
        let mut entries: BTreeMap<&str, bool> = BTreeMap::new();
        for key in self.files.keys() {
            let rest = if dir.is_empty() {
                Some(key.as_str())
            } else {
                key.strip_prefix(dir).and_then(|r| r.strip_prefix('/'))
            };
            if let Some(rest) = rest {
                match rest.split_once('/') {
                    Some((child_dir, _)) => {
                        entries.insert(child_dir, true);
                    }
                    None => {
                        entries.entry(rest).or_insert(false);
                    }
                }
            }
        }
        for d in &self.dirs {
            let rest = if dir.is_empty() {
                Some(d.as_str())
            } else {
                d.strip_prefix(dir).and_then(|r| r.strip_prefix('/'))
            };
            if let Some(rest) = rest {
                let child = rest.split_once('/').map_or(rest, |(c, _)| c);
                entries.insert(child, true);
            }
        }
        let mut out = Vec::new();
        for (name, is_dir) in entries {
            out.push(if is_dir { b'D' } else { b'F' });
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        Ok(out)
    }

    /// Formats a deterministic sorted newline-separated list of files matching `prefix`.
    pub fn list_matching(&self, prefix: &str) -> Result<Vec<u8>, i64> {
        let prefix = prefix.trim_end_matches('/');
        if !prefix.is_empty() && !is_valid_rel_path(prefix) {
            return Err(EINVAL);
        }
        let mut out = Vec::new();
        for key in self.files.keys() {
            let matches = prefix.is_empty()
                || key == prefix
                || key
                    .strip_prefix(prefix)
                    .is_some_and(|rest| rest.starts_with('/'));
            if matches {
                out.extend_from_slice(key.as_bytes());
                out.push(b'\n');
            }
        }
        Ok(out)
    }

    fn write_at(&mut self, path: &str, offset: usize, data: &[u8]) -> Result<usize, i64> {
        if self.inputs.contains(path) {
            return Err(EACCES);
        }
        let Some(existing) = self.files.get_mut(path) else {
            return Err(ENOENT);
        };
        let end = offset.checked_add(data.len()).ok_or(ENOSPC)?;
        let growth = end.saturating_sub(existing.len());
        let next_total = self.total_bytes.checked_add(growth).ok_or(ENOSPC)?;
        if next_total > self.max_bytes {
            return Err(ENOSPC);
        }
        if end > existing.len() {
            if end > existing.capacity() {
                let target = if end <= (16 << 20) {
                    existing.capacity().saturating_mul(2).max(end)
                } else {
                    end.next_multiple_of(8 << 20).min(self.max_bytes.max(end))
                };
                if existing
                    .try_reserve_exact(target.saturating_sub(existing.len()))
                    .is_err()
                {
                    existing
                        .try_reserve_exact(end.saturating_sub(existing.len()))
                        .map_err(|_| ENOMEM)?;
                }
            }
            existing.resize(end, 0);
            self.total_bytes = next_total;
        }
        existing[offset..end].copy_from_slice(data);
        Ok(data.len())
    }

    fn truncate(&mut self, path: &str) -> Result<(), i64> {
        if self.inputs.contains(path) {
            return Err(EACCES);
        }
        let Some(existing) = self.files.get_mut(path) else {
            return Err(ENOENT);
        };
        self.total_bytes = self.total_bytes.saturating_sub(existing.len());
        existing.clear();
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct OpenEntry {
    path: String,
    cursor: usize,
    readable: bool,
    writable: bool,
    append: bool,
}

/// Per-process descriptor table strictly scoped to an attached [`Workspace`].
#[derive(Clone, Debug)]
pub struct FdTable {
    slots: [Option<OpenEntry>; MAX_OPEN_FDS],
}

impl Default for FdTable {
    fn default() -> Self {
        Self {
            slots: [const { None }; MAX_OPEN_FDS],
        }
    }
}

impl FdTable {
    pub fn open(&mut self, ws: &mut Workspace, path: &str, flags: u64) -> Result<u64, i64> {
        if !is_valid_rel_path(path) {
            return Err(if path.len() > 240 { ENAMETOOLONG } else { EINVAL });
        }
        let known_mask = O_ACCMODE | O_CREAT | O_EXCL | O_TRUNC | O_APPEND;
        if flags & !known_mask != 0 {
            return Err(EINVAL);
        }
        let acc = flags & O_ACCMODE;
        let (readable, writable) = match acc {
            O_RDONLY => (true, false),
            O_WRONLY => (false, true),
            O_RDWR => (true, true),
            _ => return Err(EINVAL),
        };
        let create = flags & O_CREAT != 0;
        let excl = flags & O_EXCL != 0;
        let trunc = flags & O_TRUNC != 0;
        let append = flags & O_APPEND != 0;
        if ((create || excl || trunc || append) && !writable) || (writable && ws.inputs.contains(path))
        {
            return Err(EACCES);
        }
        if ws.is_dir(path) {
            return Err(EISDIR);
        }
        let Some(slot_idx) = self.slots.iter().position(Option::is_none) else {
            return Err(EMFILE);
        };
        if ws.get(path).is_none() {
            if !create {
                return Err(ENOENT);
            }
            ws.insert(path, Vec::new())?;
        } else if create && excl {
            return Err(EEXIST);
        } else if trunc {
            ws.truncate(path)?;
        }
        let cursor = if append {
            ws.get(path).map_or(0, <[u8]>::len)
        } else {
            0
        };
        self.slots[slot_idx] = Some(OpenEntry {
            path: path.to_string(),
            cursor,
            readable,
            writable,
            append,
        });
        Ok(FD_FIRST_FILE + slot_idx as u64)
    }

    fn slot_mut(&mut self, fd: u64) -> Result<&mut OpenEntry, i64> {
        if fd < FD_FIRST_FILE {
            return Err(EBADF);
        }
        let idx = (fd - FD_FIRST_FILE) as usize;
        self.slots.get_mut(idx).and_then(Option::as_mut).ok_or(EBADF)
    }

    pub fn close(&mut self, fd: u64) -> Result<(), i64> {
        if fd < FD_FIRST_FILE {
            return Err(EBADF);
        }
        let idx = (fd - FD_FIRST_FILE) as usize;
        let slot = self.slots.get_mut(idx).ok_or(EBADF)?;
        if slot.is_none() {
            return Err(EBADF);
        }
        *slot = None;
        Ok(())
    }

    pub fn read(&mut self, ws: &Workspace, fd: u64, out: &mut [u8]) -> Result<usize, i64> {
        let entry = self.slot_mut(fd)?;
        if !entry.readable {
            return Err(EACCES);
        }
        let data = ws.get(&entry.path).ok_or(ENOENT)?;
        if entry.cursor >= data.len() {
            return Ok(0);
        }
        let avail = &data[entry.cursor..];
        let take = avail.len().min(out.len());
        out[..take].copy_from_slice(&avail[..take]);
        entry.cursor += take;
        Ok(take)
    }

    pub fn write(&mut self, ws: &mut Workspace, fd: u64, data: &[u8]) -> Result<usize, i64> {
        let entry = self.slot_mut(fd)?;
        if !entry.writable {
            return Err(EACCES);
        }
        if entry.append {
            entry.cursor = ws.get(&entry.path).ok_or(ENOENT)?.len();
        }
        let written = ws.write_at(&entry.path, entry.cursor, data)?;
        entry.cursor += written;
        Ok(written)
    }

    pub fn seek(&mut self, ws: &Workspace, fd: u64, offset: i64, whence: u64) -> Result<u64, i64> {
        let entry = self.slot_mut(fd)?;
        let len = ws.get(&entry.path).ok_or(ENOENT)?.len() as i64;
        let base = match whence {
            SEEK_SET => 0i64,
            SEEK_CUR => entry.cursor as i64,
            SEEK_END => len,
            _ => return Err(EINVAL),
        };
        let next = base.checked_add(offset).ok_or(EINVAL)?;
        if next < 0 {
            return Err(EINVAL);
        }
        entry.cursor = usize::try_from(next).map_err(|_| EINVAL)?;
        Ok(next as u64)
    }

    pub fn fstat(&self, ws: &Workspace, fd: u64) -> Result<StatInfo, i64> {
        if fd < FD_FIRST_FILE {
            return Err(EBADF);
        }
        let idx = (fd - FD_FIRST_FILE) as usize;
        let entry = self.slots.get(idx).and_then(Option::as_ref).ok_or(EBADF)?;
        ws.metadata(&entry.path)
    }

    pub fn open_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

/// Decoded request passed via `SYS_SPAWN_WAIT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnRequest {
    pub elf_path: String,
    pub args: Vec<String>,
    pub envs: Vec<(String, String)>,
}

/// Decodes and validates a `SYS_SPAWN_WAIT` wire payload.
pub fn decode_spawn_request(mut raw: &[u8]) -> Result<SpawnRequest, i64> {
    fn take<'a>(raw: &mut &'a [u8], len: usize) -> Result<&'a [u8], i64> {
        let (head, tail) = raw.split_at_checked(len).ok_or(EINVAL)?;
        *raw = tail;
        Ok(head)
    }
    fn take_u32(raw: &mut &[u8]) -> Result<usize, i64> {
        let b = take(raw, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }
    let path_len = take_u32(&mut raw)?;
    let argc = take_u32(&mut raw)?;
    let envc = take_u32(&mut raw)?;
    if argc > MAX_SPAWN_ARGS || envc > MAX_SPAWN_ENVS {
        return Err(EINVAL);
    }
    let elf_path = core::str::from_utf8(take(&mut raw, path_len)?)
        .map_err(|_| EINVAL)?
        .to_string();
    if !is_valid_rel_path(&elf_path) {
        return Err(EINVAL);
    }
    let mut args = Vec::with_capacity(argc);
    for _ in 0..argc {
        let len = take_u32(&mut raw)?;
        let s = core::str::from_utf8(take(&mut raw, len)?).map_err(|_| EINVAL)?;
        args.push(s.to_string());
    }
    let mut envs = Vec::with_capacity(envc);
    for _ in 0..envc {
        let len = take_u32(&mut raw)?;
        let s = core::str::from_utf8(take(&mut raw, len)?).map_err(|_| EINVAL)?;
        let Some((k, v)) = s.split_once('=') else {
            return Err(EINVAL);
        };
        if k.is_empty() {
            return Err(EINVAL);
        }
        envs.push((k.to_string(), v.to_string()));
    }
    if !raw.is_empty() {
        return Err(EINVAL);
    }
    Ok(SpawnRequest {
        elf_path,
        args,
        envs,
    })
}

/// Serializes a child worker's status + captured stdout/stderr into `out` (bounded to `out.len()`).
pub fn encode_spawn_reply(
    exit_code: i32,
    fault_vector: u32,
    stdout: &[u8],
    stderr: &[u8],
    out: &mut [u8],
) -> Result<usize, i64> {
    if out.len() < SPAWN_REPLY_HEADER {
        return Err(ENOSPC);
    }
    let body_cap = out.len() - SPAWN_REPLY_HEADER;
    let out_take = stdout.len().min(body_cap);
    let err_take = stderr.len().min(body_cap - out_take);
    out[0..4].copy_from_slice(&exit_code.to_le_bytes());
    out[4..8].copy_from_slice(&fault_vector.to_le_bytes());
    out[8..12].copy_from_slice(&(out_take as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(err_take as u32).to_le_bytes());
    out[16..16 + out_take].copy_from_slice(&stdout[..out_take]);
    out[16 + out_take..16 + out_take + err_take].copy_from_slice(&stderr[..err_take]);
    Ok(SPAWN_REPLY_HEADER + out_take + err_take)
}

/// Appends `data` to a bounded stdio capture buffer without exceeding `limit`.
pub fn append_bounded_stdio(buf: &mut Vec<u8>, data: &[u8], limit: usize) -> usize {
    let remaining = limit.saturating_sub(buf.len());
    let keep = data.len().min(remaining);
    buf.extend_from_slice(&data[..keep]);
    // Report full byte count written so verbose workers never spin retrying truncated stdout writes.
    data.len()
}
