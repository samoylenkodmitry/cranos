//! Headless Ring-3 native worker ABI, memory bounds, and scoped workspace VFS (Track F Stage 1).
//!
//! Pure `no_std` contract shared between the CranOS kernel process host and hosted Ring-3
//! user programs (`x86_64-unknown-cranos`). All paths stay strictly scoped to an owned
//! workspace with zero ambient host filesystem access.

#![forbid(unsafe_code)]

use alloc::{
    collections::{BTreeMap, BTreeSet},
    string::String,
    sync::Arc,
    vec::Vec,
};
use core::ops::Bound;

use crate::elf;
use crate::notices::push_u64_dec;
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
/// Compact stack size (16 KiB) for isolated Ring-3 core system services (`http`, `xapian`, `qwen`).
pub const COMPACT_SERVICE_STACK_LEN: usize = 4 * WORKER_PAGE;
pub const WORKER_STACK_TOP: u64 = BASE + (512 << 20) + (8 << 20) + (WORKER_STACK_MAX_LEN as u64);
pub const WORKER_STACK_BASE: u64 = WORKER_STACK_TOP - WORKER_STACK_LEN as u64;
pub const WORKER_MMAP_BASE: u64 = BASE + (640 << 20);
pub const WORKER_MMAP_END: u64 = BASE + (64 << 30);
pub const WORKER_USER_END: u64 = BASE + (512u64 << 30);

/// Default per-process dynamic memory cap (256 MiB), writable workspace budget (128 MiB),
/// read-only mounted `CRANBLD1` sysroot budget (384 MiB), and spawn nesting ceiling.
pub const DEFAULT_MEMORY_LIMIT: usize = 256 << 20;
pub const DEFAULT_WORKSPACE_FILES: usize = 1024;
pub const DEFAULT_WORKSPACE_BYTES: usize = 128 << 20;
pub const DEFAULT_SYSROOT_BYTES: usize = 384 << 20;
pub const MAX_OPEN_FDS: usize = 64;
pub const MAX_SPAWN_DEPTH: u8 = 4;
const MAX_REL_PATH_BYTES: usize = 240;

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
pub const SYS_UI_IPC: u64 = 30;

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

    /// Writes the 16-byte `StatInfo` wire record into `dst`.
    pub fn encode_into(self, dst: &mut [u8]) -> Option<usize> {
        if dst.len() < Self::WIRE_LEN {
            return None;
        }
        dst[0..8].copy_from_slice(&self.size.to_le_bytes());
        dst[8..12].copy_from_slice(&self.flags.to_le_bytes());
        dst[12..16].fill(0);
        Some(Self::WIRE_LEN)
    }

    pub fn encode(self) -> [u8; Self::WIRE_LEN] {
        let mut out = [0u8; Self::WIRE_LEN];
        let _ = self.encode_into(&mut out);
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
        return Err(String::from(
            "expected a statically linked worker executable",
        ));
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
            return Err(String::from(
                "overlapping, unaligned or out-of-range worker segment",
            ));
        }
        if segment.executable
            && (segment.start..segment.start + segment.file_len as u64).contains(&image.entry)
        {
            found_entry = true;
        }
        next = end.next_multiple_of(WORKER_PAGE as u64);
    }
    if !found_entry {
        return Err(String::from(
            "worker entry must point into executable file bytes",
        ));
    }
    Ok(image)
}

/// Computes the exact checked minimum physical bytes required to load `image` with the default
/// stack size before allocating any pages.
pub fn worker_image_min_bytes(image: &elf::Image) -> Option<usize> {
    worker_image_min_bytes_with_stack(image, WORKER_STACK_LEN)
}

struct RangeCounter<const N: usize> {
    stack: [(u64, u64); N],
    len: usize,
    overflow: Vec<(u64, u64)>,
}

impl<const N: usize> RangeCounter<N> {
    const fn new() -> Self {
        Self {
            stack: [(0, 0); N],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, first: u64, last: u64) {
        if !self.overflow.is_empty() {
            self.overflow.push((first, last));
        } else if self.len < N {
            self.stack[self.len] = (first, last);
            self.len += 1;
        } else {
            self.overflow.reserve(N * 2);
            self.overflow.extend_from_slice(&self.stack);
            self.overflow.push((first, last));
        }
    }

    fn count_unique(mut self) -> Option<usize> {
        let slice = if self.overflow.is_empty() {
            &mut self.stack[..self.len]
        } else {
            self.overflow.as_mut_slice()
        };
        if slice.is_empty() {
            return Some(0);
        }
        slice.sort_unstable_by_key(|&(first, _)| first);
        let mut total = 0usize;
        let (mut cur_first, mut cur_last) = slice[0];
        for &(first, last) in &slice[1..] {
            if first <= cur_last.saturating_add(1) {
                cur_last = cur_last.max(last);
            } else {
                let span =
                    usize::try_from(cur_last.checked_sub(cur_first)?.checked_add(1)?).ok()?;
                total = total.checked_add(span)?;
                cur_first = first;
                cur_last = last;
            }
        }
        let span = usize::try_from(cur_last.checked_sub(cur_first)?.checked_add(1)?).ok()?;
        total.checked_add(span)
    }
}

/// Computes the exact checked minimum physical bytes required to load `image` (base page tables,
/// distinct 2 MiB leaf page tables + PDs, exit trampoline, all ELF segments, and `stack_len`
/// worker stack) before allocating any pages.
pub fn worker_image_min_bytes_with_stack(image: &elf::Image, stack_len: usize) -> Option<usize> {
    if !(WORKER_STACK_LEN..=WORKER_STACK_MAX_LEN).contains(&stack_len)
        || !stack_len.is_multiple_of(WORKER_PAGE)
    {
        return None;
    }
    image_min_bytes_inner(image, stack_len)
}

/// Computes the exact checked minimum physical bytes required to load a compact Ring-3 core
/// service ELF with stack size in `COMPACT_SERVICE_STACK_LEN..=WORKER_STACK_MAX_LEN`.
pub fn compact_service_image_min_bytes(image: &elf::Image, stack_len: usize) -> Option<usize> {
    if !(COMPACT_SERVICE_STACK_LEN..=WORKER_STACK_MAX_LEN).contains(&stack_len)
        || !stack_len.is_multiple_of(WORKER_PAGE)
    {
        return None;
    }
    image_min_bytes_inner(image, stack_len)
}

fn image_min_bytes_inner(image: &elf::Image, stack_len: usize) -> Option<usize> {
    let stack_base = WORKER_STACK_TOP.checked_sub(stack_len as u64)?;
    let mut pds = RangeCounter::<32>::new();
    let mut pts = RangeCounter::<32>::new();
    pds.push(0, 0);
    let mut region_bytes = 0usize;

    let mut account_range = |va: u64, len: usize| -> Option<()> {
        let aligned = len.checked_next_multiple_of(WORKER_PAGE)?;
        if aligned == 0 {
            return None;
        }
        let end = va.checked_add(aligned as u64)?;
        let rel_start = va.checked_sub(BASE)?;
        let rel_end = end.checked_sub(BASE)?.checked_sub(1)?;
        pds.push(rel_start >> 30, rel_end >> 30);
        pts.push(rel_start >> 21, rel_end >> 21);
        region_bytes = region_bytes.checked_add(aligned)?;
        Some(())
    };

    account_range(BASE + WORKER_PAGE as u64, WORKER_PAGE)?;
    for seg in &image.segments {
        account_range(seg.start, seg.len)?;
    }
    account_range(stack_base, stack_len)?;

    let table_pages = pds
        .count_unique()?
        .checked_add(pts.count_unique()?)?
        .checked_add(2)?;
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
        && path.len() <= MAX_REL_PATH_BYTES
        && !path.chars().any(char::is_control)
        && !path.split('/').any(|seg| matches!(seg, "" | "." | ".."))
}

/// Normalizes a path relative to `cwd` directly into `out` with zero intermediate heap
/// allocations and zero output allocations when `out` has capacity.
pub fn resolve_scoped_path_into(cwd: &str, raw: &str, out: &mut String) -> Result<(), i64> {
    if raw.len() > MAX_REL_PATH_BYTES {
        return Err(ENAMETOOLONG);
    }
    if raw.chars().any(char::is_control) {
        return Err(EINVAL);
    }
    out.clear();
    if !raw.starts_with('/') && !cwd.is_empty() {
        for seg in cwd.split('/').filter(|s| !s.is_empty()) {
            if !out.is_empty() {
                out.push('/');
            }
            out.push_str(seg);
        }
    }
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if out.is_empty() {
                    return Err(EINVAL);
                }
                match out.rfind('/') {
                    Some(pos) => out.truncate(pos),
                    None => out.clear(),
                }
            }
            other => {
                let extra = if out.is_empty() {
                    other.len()
                } else {
                    1 + other.len()
                };
                if out.len() + extra > MAX_REL_PATH_BYTES {
                    return Err(ENAMETOOLONG);
                }
                if !out.is_empty() {
                    out.push('/');
                }
                out.push_str(other);
            }
        }
    }
    Ok(())
}

/// Normalizes a path relative to `cwd` (or workspace root when starting with `/`), rejecting
/// traversal above workspace root, control characters, and lengths above 240 bytes.
/// Returns `""` for the workspace root directory.
pub fn resolve_scoped_path(cwd: &str, raw: &str) -> Result<String, i64> {
    let cap = if raw.starts_with('/') {
        raw.len().min(MAX_REL_PATH_BYTES)
    } else {
        cwd.len()
            .saturating_add(raw.len())
            .saturating_add(1)
            .min(MAX_REL_PATH_BYTES)
    };
    let mut out = String::with_capacity(cap);
    resolve_scoped_path_into(cwd, raw, &mut out)?;
    Ok(out)
}

struct SlashPrefix {
    buf: [u8; MAX_REL_PATH_BYTES + 1],
    len: usize,
}

impl SlashPrefix {
    fn from_path(path: &str) -> Option<Self> {
        if path.len() > MAX_REL_PATH_BYTES {
            return None;
        }
        let mut buf = [0u8; MAX_REL_PATH_BYTES + 1];
        buf[..path.len()].copy_from_slice(path.as_bytes());
        buf[path.len()] = b'/';
        Some(Self {
            buf,
            len: path.len() + 1,
        })
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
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

const FILE_FLAG_INPUT: u8 = 1 << 0;
const FILE_FLAG_MOUNTED: u8 = 1 << 1;

#[derive(Clone, Debug)]
enum WorkspaceBytes {
    Owned(Vec<u8>),
    Shared(Arc<[u8]>),
}

impl WorkspaceBytes {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Shared(s) => s,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    #[inline]
    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Owned(v) => v,
            Self::Shared(s) => s.to_vec(),
        }
    }

    #[inline]
    fn as_mut_vec(&mut self) -> &mut Vec<u8> {
        if let Self::Shared(s) = self {
            *self = Self::Owned(s.to_vec());
        }
        match self {
            Self::Owned(v) => v,
            Self::Shared(_) => unreachable!(),
        }
    }
}

#[derive(Clone, Debug)]
struct WorkspaceFile {
    data: WorkspaceBytes,
    flags: u8,
}

impl WorkspaceFile {
    #[inline]
    const fn new(data: Vec<u8>, flags: u8) -> Self {
        Self {
            data: WorkspaceBytes::Owned(data),
            flags,
        }
    }

    #[inline]
    const fn new_shared(data: Arc<[u8]>, flags: u8) -> Self {
        Self {
            data: WorkspaceBytes::Shared(data),
            flags,
        }
    }

    #[inline]
    const fn is_input(&self) -> bool {
        (self.flags & FILE_FLAG_INPUT) != 0
    }

    #[inline]
    const fn is_mounted(&self) -> bool {
        (self.flags & FILE_FLAG_MOUNTED) != 0
    }
}

/// Owned, quota-enforced workspace file store shared only with the active worker tree.
#[derive(Clone, Debug)]
pub struct Workspace {
    files: BTreeMap<String, WorkspaceFile>,
    step_inputs: Vec<String>,
    dirs: BTreeSet<String>,
    input_count: usize,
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
            step_inputs: Vec::new(),
            dirs: BTreeSet::new(),
            input_count: 0,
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
        for (path, entry) in &self.files {
            let len = entry.data.len();
            if path.starts_with("macros/") {
                usage.macro_worker_files += 1;
                usage.macro_worker_bytes += len;
            } else if path.starts_with("tmp/") {
                usage.archive_files += 1;
                usage.archive_bytes += len;
            } else if path.starts_with("lib/") || (!path.contains('/') && path.ends_with(".json")) {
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

    /// Appends the workspace usage breakdown as compact JSON directly into `out` without clearing
    /// existing content or invoking `core::fmt` (0 heap allocations when `out` has capacity).
    pub fn append_usage_json_into(&self, out: &mut String) {
        let u = self.usage();
        out.push_str("{\"total_files\":");
        push_u64_dec(out, u.total_files as u64);
        out.push_str(",\"total_bytes\":");
        push_u64_dec(out, u.total_bytes as u64);
        out.push_str(",\"source_files\":");
        push_u64_dec(out, u.source_files as u64);
        out.push_str(",\"source_bytes\":");
        push_u64_dec(out, u.source_bytes as u64);
        out.push_str(",\"macro_worker_files\":");
        push_u64_dec(out, u.macro_worker_files as u64);
        out.push_str(",\"macro_worker_bytes\":");
        push_u64_dec(out, u.macro_worker_bytes as u64);
        out.push_str(",\"archive_files\":");
        push_u64_dec(out, u.archive_files as u64);
        out.push_str(",\"archive_bytes\":");
        push_u64_dec(out, u.archive_bytes as u64);
        out.push_str(",\"sysroot_files\":");
        push_u64_dec(out, u.sysroot_files as u64);
        out.push_str(",\"sysroot_bytes\":");
        push_u64_dec(out, u.sysroot_bytes as u64);
        out.push('}');
    }

    /// Formats the workspace usage breakdown as compact JSON directly into `out`.
    pub fn write_usage_json_into(&self, out: &mut String) {
        out.clear();
        self.append_usage_json_into(out);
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
        let mut new_total_bytes = 0usize;
        let mut new_input_count = 0usize;
        let should_drop = |name: &str| {
            (name.starts_with("tmp/") || name.starts_with("lib/") || name.starts_with("macros/"))
                && !keep.contains(&name)
        };
        self.files.retain(|name, entry| {
            if should_drop(name) {
                if entry.is_mounted() {
                    dropped_mounted_bytes += entry.data.len();
                }
                false
            } else {
                new_total_bytes += entry.data.len();
                if entry.is_input() {
                    new_input_count += 1;
                }
                true
            }
        });
        if !self.step_inputs.is_empty() {
            self.step_inputs
                .retain(|name| self.files.contains_key(name));
        }
        self.input_count = new_input_count;
        self.mounted_bytes = self.mounted_bytes.saturating_sub(dropped_mounted_bytes);
        self.max_bytes = self.max_bytes.saturating_sub(dropped_mounted_bytes);
        self.total_bytes = new_total_bytes;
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
            || inputs.files.len() != inputs.input_count
        {
            return Err(EINVAL);
        }
        let mount_cap = if self.max_bytes >= DEFAULT_WORKSPACE_BYTES {
            self.max_bytes.max(DEFAULT_SYSROOT_BYTES)
        } else {
            self.max_bytes
        };
        if inputs.total_bytes > mount_cap || inputs.file_count() > self.remaining_files() {
            return Err(ENOSPC);
        }
        let added_bytes = inputs.total_bytes;
        self.max_bytes = self.max_bytes.checked_add(added_bytes).ok_or(ENOSPC)?;
        self.mounted_bytes = added_bytes;
        for (name, mut entry) in inputs.files {
            if !is_valid_rel_path(&name) {
                return Err(if name.len() > MAX_REL_PATH_BYTES {
                    ENAMETOOLONG
                } else {
                    EINVAL
                });
            }
            if self.files.contains_key(&name)
                || self.is_dir(&name)
                || self.has_ancestor_file_excluding(&name, None)
            {
                return Err(EEXIST);
            }
            if self.files.len() >= self.max_files {
                return Err(ENOSPC);
            }
            let next_total = self
                .total_bytes
                .checked_add(entry.data.len())
                .ok_or(ENOSPC)?;
            if next_total > self.max_bytes {
                return Err(ENOSPC);
            }
            entry.flags = FILE_FLAG_INPUT | FILE_FLAG_MOUNTED;
            self.total_bytes = next_total;
            self.input_count += 1;
            self.files.insert(name, entry);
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
        self.insert_with_flags(path, WorkspaceBytes::Owned(data), FILE_FLAG_INPUT)?;
        self.input_count += 1;
        Ok(())
    }

    /// Inserts an immutable read-only input backed by shared `Arc<[u8]>` storage with zero
    /// payload copies, enforcing the exact same path, collision, and byte quotas as
    /// [`Workspace::insert_input`].
    pub fn insert_shared_input(&mut self, path: &str, data: Arc<[u8]>) -> Result<(), i64> {
        if self.files.contains_key(path) {
            return Err(EEXIST);
        }
        self.insert_with_flags(path, WorkspaceBytes::Shared(data), FILE_FLAG_INPUT)?;
        self.input_count += 1;
        Ok(())
    }

    pub(crate) fn insert_scoped_input(&mut self, path: &str, data: Vec<u8>) -> Result<(), i64> {
        self.insert_input(path, data)?;
        self.step_inputs.push(String::from(path));
        Ok(())
    }

    // Reserve new paths for a single compiler step. Existing inputs,
    // including mounted files, must never expire with the step.
    pub(crate) fn scope_inputs(&mut self, paths: &[&str]) -> Result<(), i64> {
        if !self.step_inputs.is_empty()
            || paths
                .iter()
                .any(|p| self.files.get(*p).is_some_and(WorkspaceFile::is_input))
        {
            return Err(EINVAL);
        }
        self.step_inputs.reserve(paths.len());
        for &p in paths {
            self.step_inputs.push(String::from(p));
        }
        Ok(())
    }

    /// After a worker exits, carry only its declared output into the next
    /// process. No writable scratch files or directories cross this boundary.
    pub fn seal_output(mut self, path: &str) -> Result<Self, i64> {
        match self.files.get(path) {
            Some(entry) if !entry.is_input() && !entry.data.is_empty() => {}
            _ => return Err(EINVAL),
        }
        for name in self.step_inputs.drain(..) {
            if let Some(entry) = self.files.get_mut(&name)
                && entry.is_input()
            {
                entry.flags &= !FILE_FLAG_INPUT;
                self.input_count = self.input_count.saturating_sub(1);
            }
        }
        if let Some(entry) = self.files.get_mut(path) {
            entry.flags |= FILE_FLAG_INPUT;
        }
        let mut new_total_bytes = 0usize;
        let mut new_input_count = 0usize;
        self.files.retain(|_, entry| {
            if entry.is_input() {
                new_total_bytes += entry.data.len();
                new_input_count += 1;
                true
            } else {
                false
            }
        });
        self.dirs.clear();
        self.total_bytes = new_total_bytes;
        self.input_count = new_input_count;
        Ok(self)
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    pub fn get(&self, path: &str) -> Option<&[u8]> {
        self.files.get(path).map(|e| e.data.as_slice())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &[u8])> {
        self.files
            .iter()
            .map(|(k, e)| (k.as_str(), e.data.as_slice()))
    }

    pub fn into_files(self) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::with_capacity(self.files.len());
        for (k, e) in self.files {
            out.push((k, e.data.into_vec()));
        }
        out
    }

    fn has_file_descendant_excluding(&self, dir: &str, skip: Option<&str>) -> bool {
        if self.files.is_empty() {
            return false;
        }
        let Some(prefix) = SlashPrefix::from_path(dir) else {
            return false;
        };
        let p = prefix.as_str();
        self.files
            .range::<str, _>((Bound::Included(p), Bound::Unbounded))
            .take_while(|(k, _)| k.starts_with(p))
            .any(|(k, _)| skip != Some(k.as_str()))
    }

    fn has_dir_descendant(&self, dir: &str) -> bool {
        if self.dirs.is_empty() {
            return false;
        }
        let Some(prefix) = SlashPrefix::from_path(dir) else {
            return false;
        };
        let p = prefix.as_str();
        self.dirs
            .range::<str, _>((Bound::Included(p), Bound::Unbounded))
            .next()
            .is_some_and(|k| k.starts_with(p))
    }

    fn has_ancestor_file_excluding(&self, path: &str, skip: Option<&str>) -> bool {
        let mut cur = path;
        while let Some((parent, _)) = cur.rsplit_once('/') {
            if skip != Some(parent) && self.files.contains_key(parent) {
                return true;
            }
            cur = parent;
        }
        false
    }

    fn insert_with_flags(
        &mut self,
        path: &str,
        data: WorkspaceBytes,
        flags: u8,
    ) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(if path.len() > MAX_REL_PATH_BYTES {
                ENAMETOOLONG
            } else {
                EINVAL
            });
        }
        if let Some(prev) = self.files.get_mut(path) {
            if prev.is_input() {
                return Err(EACCES);
            }
            let next_total = self
                .total_bytes
                .saturating_sub(prev.data.len())
                .checked_add(data.len())
                .ok_or(ENOSPC)?;
            if next_total > self.max_bytes {
                return Err(ENOSPC);
            }
            self.total_bytes = next_total;
            prev.data = data;
            return Ok(());
        }
        if self.is_dir(path) {
            return Err(EEXIST);
        }
        if self.files.len() >= self.max_files {
            return Err(ENOSPC);
        }
        if self.has_ancestor_file_excluding(path, None) {
            return Err(EEXIST);
        }
        let next_total = self.total_bytes.checked_add(data.len()).ok_or(ENOSPC)?;
        if next_total > self.max_bytes {
            return Err(ENOSPC);
        }
        self.total_bytes = next_total;
        let file = match data {
            WorkspaceBytes::Owned(v) => WorkspaceFile::new(v, flags),
            WorkspaceBytes::Shared(s) => WorkspaceFile::new_shared(s, flags),
        };
        self.files.insert(String::from(path), file);
        Ok(())
    }

    /// Inserts or replaces a file while enforcing path safety, directory collision checks, and
    /// file-count / byte quotas.
    pub fn insert(&mut self, path: &str, data: Vec<u8>) -> Result<(), i64> {
        self.insert_with_flags(path, WorkspaceBytes::Owned(data), 0)
    }

    /// Inserts or replaces a file from borrowed `data`, reusing existing `Vec<u8>` storage with
    /// zero heap allocations when overwriting an existing writable path.
    pub fn insert_bytes(&mut self, path: &str, data: &[u8]) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(if path.len() > MAX_REL_PATH_BYTES {
                ENAMETOOLONG
            } else {
                EINVAL
            });
        }
        if let Some(prev) = self.files.get_mut(path) {
            if prev.is_input() {
                return Err(EACCES);
            }
            let next_total = self
                .total_bytes
                .saturating_sub(prev.data.len())
                .checked_add(data.len())
                .ok_or(ENOSPC)?;
            if next_total > self.max_bytes {
                return Err(ENOSPC);
            }
            self.total_bytes = next_total;
            let buf = prev.data.as_mut_vec();
            buf.clear();
            buf.extend_from_slice(data);
            return Ok(());
        }
        if self.is_dir(path) {
            return Err(EEXIST);
        }
        if self.files.len() >= self.max_files {
            return Err(ENOSPC);
        }
        if self.has_ancestor_file_excluding(path, None) {
            return Err(EEXIST);
        }
        let next_total = self.total_bytes.checked_add(data.len()).ok_or(ENOSPC)?;
        if next_total > self.max_bytes {
            return Err(ENOSPC);
        }
        self.total_bytes = next_total;
        self.files
            .insert(String::from(path), WorkspaceFile::new(data.to_vec(), 0));
        Ok(())
    }

    pub fn remove(&mut self, path: &str) -> Result<(), i64> {
        if !is_valid_rel_path(path) {
            return Err(EINVAL);
        }
        if let Some(entry) = self.files.get(path) {
            if entry.is_input() {
                return Err(EACCES);
            }
            let removed = self.files.remove(path).expect("checked present");
            self.total_bytes = self.total_bytes.saturating_sub(removed.data.len());
            return Ok(());
        }
        if self.is_dir(path) {
            return Err(EISDIR);
        }
        Err(ENOENT)
    }

    pub fn is_dir(&self, path: &str) -> bool {
        if path.is_empty() || (!self.dirs.is_empty() && self.dirs.contains(path)) {
            return true;
        }
        self.has_file_descendant_excluding(path, None) || self.has_dir_descendant(path)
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
        if let Some(entry) = self.files.get(path) {
            let flags = if entry.is_input() {
                STAT_FLAG_READONLY
            } else {
                0
            };
            return Ok(StatInfo {
                size: entry.data.len() as u64,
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
            return Err(if path.len() > MAX_REL_PATH_BYTES {
                ENAMETOOLONG
            } else {
                EINVAL
            });
        }
        if self.files.contains_key(path) || self.is_dir(path) {
            return Err(EEXIST);
        }
        if self.has_ancestor_file_excluding(path, None) {
            return Err(ENOTDIR);
        }
        if self.dirs.len() >= self.max_files {
            return Err(ENOSPC);
        }
        self.dirs.insert(String::from(path));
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
        if self.has_file_descendant_excluding(path, None) || self.has_dir_descendant(path) {
            return Err(ENOTEMPTY);
        }
        self.dirs.remove(path);
        Ok(())
    }

    pub fn rename(&mut self, from: &str, to: &str) -> Result<(), i64> {
        if !is_valid_rel_path(from) || !is_valid_rel_path(to) {
            return Err(EINVAL);
        }
        let from_entry = self.files.get(from);
        if from_entry.is_some_and(WorkspaceFile::is_input)
            || self.files.get(to).is_some_and(WorkspaceFile::is_input)
        {
            return Err(EACCES);
        }
        if from == to {
            return if from_entry.is_some() || self.is_dir(from) {
                Ok(())
            } else {
                Err(ENOENT)
            };
        }
        if self.is_dir(to) {
            return Err(EISDIR);
        }
        if from_entry.is_none() {
            return Err(ENOENT);
        }
        if to.strip_prefix(from).is_some_and(|r| r.starts_with('/')) {
            return Err(ENOTDIR);
        }
        if !self.files.contains_key(to) && self.has_ancestor_file_excluding(to, Some(from)) {
            return Err(EEXIST);
        }
        let entry = self.files.remove(from).expect("checked present");
        if let Some(slot) = self.files.get_mut(to) {
            self.total_bytes = self.total_bytes.saturating_sub(slot.data.len());
            *slot = entry;
        } else {
            self.files.insert(String::from(to), entry);
        }
        Ok(())
    }

    /// Formats immediate children of `dir` (`""` for root) into `out` as `F<name>\0` or `D<name>\0`,
    /// avoiding full-workspace scans and avoiding heap allocation for directories with <= 64
    /// entries.
    pub fn readdir_into(&self, dir: &str, out: &mut Vec<u8>) -> Result<(), i64> {
        if !dir.is_empty() && !is_valid_rel_path(dir) {
            return Err(EINVAL);
        }
        if !dir.is_empty() && self.files.contains_key(dir) {
            return Err(ENOTDIR);
        }
        let explicit_dir = dir.is_empty() || self.dirs.contains(dir);

        let prefix = if dir.is_empty() {
            None
        } else {
            SlashPrefix::from_path(dir)
        };
        const STACK_CAP: usize = 64;
        let mut stack_entries: [(&str, bool); STACK_CAP] = [("", false); STACK_CAP];
        let mut stack_len = 0usize;
        let mut overflow: Vec<(&str, bool)> = Vec::new();

        #[inline]
        fn push_entry<'a>(
            stack: &mut [(&'a str, bool)],
            stack_len: &mut usize,
            overflow: &mut Vec<(&'a str, bool)>,
            name: &'a str,
            is_dir: bool,
        ) {
            if !overflow.is_empty() {
                overflow.push((name, is_dir));
            } else if *stack_len < stack.len() {
                stack[*stack_len] = (name, is_dir);
                *stack_len += 1;
            } else {
                overflow.reserve(stack.len() * 2);
                overflow.extend_from_slice(stack);
                overflow.push((name, is_dir));
            }
        }

        let p_str = prefix.as_ref().map_or("", SlashPrefix::as_str);
        let mut last_dir: Option<&str> = None;
        for (key, _) in self
            .files
            .range::<str, _>((Bound::Included(p_str), Bound::Unbounded))
            .take_while(|(k, _)| k.starts_with(p_str))
        {
            let rest = &key.as_str()[p_str.len()..];
            match rest.split_once('/') {
                Some((child_dir, _)) => {
                    if last_dir != Some(child_dir) {
                        last_dir = Some(child_dir);
                        push_entry(
                            &mut stack_entries,
                            &mut stack_len,
                            &mut overflow,
                            child_dir,
                            true,
                        );
                    }
                }
                None => push_entry(
                    &mut stack_entries,
                    &mut stack_len,
                    &mut overflow,
                    rest,
                    false,
                ),
            }
        }
        let mut last_explicit_dir: Option<&str> = None;
        for d in self
            .dirs
            .range::<str, _>((Bound::Included(p_str), Bound::Unbounded))
            .take_while(|d| d.starts_with(p_str))
        {
            let rest = &d.as_str()[p_str.len()..];
            let child = rest.split_once('/').map_or(rest, |(c, _)| c);
            if last_explicit_dir != Some(child) {
                last_explicit_dir = Some(child);
                push_entry(
                    &mut stack_entries,
                    &mut stack_len,
                    &mut overflow,
                    child,
                    true,
                );
            }
        }

        if !explicit_dir && stack_len == 0 && overflow.is_empty() {
            return Err(ENOENT);
        }
        out.clear();

        let entries = if overflow.is_empty() {
            &mut stack_entries[..stack_len]
        } else {
            overflow.as_mut_slice()
        };
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| b.1.cmp(&a.1)));
        let mut prev_name: Option<&str> = None;
        for &(name, is_dir) in entries.iter() {
            if prev_name == Some(name) {
                continue;
            }
            prev_name = Some(name);
            out.push(if is_dir { b'D' } else { b'F' });
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        Ok(())
    }

    /// Formats immediate children of `dir` (`""` for root) as `F<name>\0` or `D<name>\0`.
    pub fn readdir(&self, dir: &str) -> Result<Vec<u8>, i64> {
        let mut out = Vec::new();
        self.readdir_into(dir, &mut out)?;
        Ok(out)
    }

    /// Formats a deterministic sorted newline-separated list of files matching `prefix` directly
    /// into `out`, using $O(\log N + K)$ B-tree range lookup with zero allocations when `out` has
    /// capacity.
    pub fn list_matching_into(&self, prefix: &str, out: &mut Vec<u8>) -> Result<(), i64> {
        let prefix = prefix.trim_end_matches('/');
        if !prefix.is_empty() && !is_valid_rel_path(prefix) {
            return Err(EINVAL);
        }
        out.clear();
        if prefix.is_empty() {
            for key in self.files.keys() {
                out.extend_from_slice(key.as_bytes());
                out.push(b'\n');
            }
            return Ok(());
        }
        if let Some((k, _)) = self.files.get_key_value(prefix) {
            out.extend_from_slice(k.as_bytes());
            out.push(b'\n');
        }
        if let Some(p) = SlashPrefix::from_path(prefix) {
            let p_str = p.as_str();
            for (k, _) in self
                .files
                .range::<str, _>((Bound::Included(p_str), Bound::Unbounded))
                .take_while(|(k, _)| k.starts_with(p_str))
            {
                out.extend_from_slice(k.as_bytes());
                out.push(b'\n');
            }
        }
        Ok(())
    }

    /// Formats a deterministic sorted newline-separated list of files matching `prefix`.
    pub fn list_matching(&self, prefix: &str) -> Result<Vec<u8>, i64> {
        let mut out = Vec::new();
        self.list_matching_into(prefix, &mut out)?;
        Ok(out)
    }

    fn write_at(&mut self, path: &str, offset: usize, data: &[u8]) -> Result<usize, i64> {
        let Some(entry) = self.files.get_mut(path) else {
            return Err(ENOENT);
        };
        if entry.is_input() {
            return Err(EACCES);
        }
        let existing = entry.data.as_mut_vec();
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
}

#[derive(Clone, Debug)]
struct OpenEntry {
    open: bool,
    path: String,
    cursor: usize,
    readable: bool,
    writable: bool,
    append: bool,
}

impl OpenEntry {
    const fn empty() -> Self {
        Self {
            open: false,
            path: String::new(),
            cursor: 0,
            readable: false,
            writable: false,
            append: false,
        }
    }
}

/// Per-process descriptor table strictly scoped to an attached [`Workspace`].
#[derive(Clone, Debug)]
pub struct FdTable {
    slots: [OpenEntry; MAX_OPEN_FDS],
}

impl Default for FdTable {
    fn default() -> Self {
        Self {
            slots: [const { OpenEntry::empty() }; MAX_OPEN_FDS],
        }
    }
}

impl FdTable {
    pub fn open(&mut self, ws: &mut Workspace, path: &str, flags: u64) -> Result<u64, i64> {
        if !is_valid_rel_path(path) {
            return Err(if path.len() > MAX_REL_PATH_BYTES {
                ENAMETOOLONG
            } else {
                EINVAL
            });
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
        if (create || excl || trunc || append) && !writable {
            return Err(EACCES);
        }
        let (slot_idx, cursor) = if let Some(entry) = ws.files.get_mut(path) {
            if writable && entry.is_input() {
                return Err(EACCES);
            }
            let Some(slot_idx) = self.slots.iter().position(|s| !s.open) else {
                return Err(EMFILE);
            };
            if create && excl {
                return Err(EEXIST);
            }
            if trunc {
                ws.total_bytes = ws.total_bytes.saturating_sub(entry.data.len());
                entry.data.as_mut_vec().clear();
            }
            let cursor = if append { entry.data.len() } else { 0 };
            (slot_idx, cursor)
        } else {
            if ws.is_dir(path) {
                return Err(EISDIR);
            }
            let Some(slot_idx) = self.slots.iter().position(|s| !s.open) else {
                return Err(EMFILE);
            };
            if !create {
                return Err(ENOENT);
            }
            ws.insert(path, Vec::new())?;
            (slot_idx, 0)
        };
        let slot = &mut self.slots[slot_idx];
        slot.path.clear();
        slot.path.push_str(path);
        slot.cursor = cursor;
        slot.readable = readable;
        slot.writable = writable;
        slot.append = append;
        slot.open = true;
        Ok(FD_FIRST_FILE + slot_idx as u64)
    }

    fn slot_mut(&mut self, fd: u64) -> Result<&mut OpenEntry, i64> {
        if fd < FD_FIRST_FILE {
            return Err(EBADF);
        }
        let idx = (fd - FD_FIRST_FILE) as usize;
        self.slots.get_mut(idx).filter(|s| s.open).ok_or(EBADF)
    }

    pub fn close(&mut self, fd: u64) -> Result<(), i64> {
        if fd < FD_FIRST_FILE {
            return Err(EBADF);
        }
        let idx = (fd - FD_FIRST_FILE) as usize;
        let slot = self.slots.get_mut(idx).ok_or(EBADF)?;
        if !slot.open {
            return Err(EBADF);
        }
        slot.open = false;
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
        let entry = self.slots.get(idx).filter(|s| s.open).ok_or(EBADF)?;
        ws.metadata(&entry.path)
    }

    pub fn open_count(&self) -> usize {
        self.slots.iter().filter(|s| s.open).count()
    }
}

/// Decoded request passed via `SYS_SPAWN_WAIT`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnRequest {
    pub elf_path: String,
    pub args: Vec<String>,
    pub envs: Vec<(String, String)>,
}

/// Zero-copy validated view over a `SYS_SPAWN_WAIT` wire payload with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpawnRequestRef<'a> {
    pub elf_path: &'a str,
    args_blob: &'a [u8],
    args_count: usize,
    envs_blob: &'a [u8],
    envs_count: usize,
}

impl<'a> SpawnRequestRef<'a> {
    pub const fn args_len(&self) -> usize {
        self.args_count
    }

    pub const fn envs_len(&self) -> usize {
        self.envs_count
    }

    /// Iterates decoded UTF-8 argument slices without allocating.
    pub fn iter_args(&self) -> impl Iterator<Item = &'a str> + '_ {
        let mut rem = self.args_blob;
        let mut left = self.args_count;
        core::iter::from_fn(move || {
            if left == 0 || rem.len() < 4 {
                return None;
            }
            left -= 1;
            let len = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]) as usize;
            let s_bytes = &rem[4..4 + len];
            rem = &rem[4 + len..];
            core::str::from_utf8(s_bytes).ok()
        })
    }

    /// Iterates decoded `(key, value)` environment pairs without allocating.
    pub fn iter_envs(&self) -> impl Iterator<Item = (&'a str, &'a str)> + '_ {
        let mut rem = self.envs_blob;
        let mut left = self.envs_count;
        core::iter::from_fn(move || {
            if left == 0 || rem.len() < 4 {
                return None;
            }
            left -= 1;
            let len = u32::from_le_bytes([rem[0], rem[1], rem[2], rem[3]]) as usize;
            let s_bytes = &rem[4..4 + len];
            rem = &rem[4 + len..];
            core::str::from_utf8(s_bytes).ok()?.split_once('=')
        })
    }

    /// Materializes an owned [`SpawnRequest`].
    pub fn to_owned(&self) -> SpawnRequest {
        let mut args = Vec::with_capacity(self.args_count);
        for arg in self.iter_args() {
            args.push(String::from(arg));
        }
        let mut envs = Vec::with_capacity(self.envs_count);
        for (k, v) in self.iter_envs() {
            envs.push((String::from(k), String::from(v)));
        }
        SpawnRequest {
            elf_path: String::from(self.elf_path),
            args,
            envs,
        }
    }
}

/// Validates and decodes a `SYS_SPAWN_WAIT` wire payload into a zero-copy [`SpawnRequestRef`].
pub fn decode_spawn_request_ref(mut raw: &[u8]) -> Result<SpawnRequestRef<'_>, i64> {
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
    let elf_path = core::str::from_utf8(take(&mut raw, path_len)?).map_err(|_| EINVAL)?;
    if !is_valid_rel_path(elf_path) {
        return Err(EINVAL);
    }
    let args_blob = raw;
    for _ in 0..argc {
        let len = take_u32(&mut raw)?;
        let s = take(&mut raw, len)?;
        let _ = core::str::from_utf8(s).map_err(|_| EINVAL)?;
    }
    let args_byte_len = args_blob.len() - raw.len();
    let args_blob = &args_blob[..args_byte_len];
    let envs_blob = raw;
    for _ in 0..envc {
        let len = take_u32(&mut raw)?;
        let s = core::str::from_utf8(take(&mut raw, len)?).map_err(|_| EINVAL)?;
        let Some((k, _)) = s.split_once('=') else {
            return Err(EINVAL);
        };
        if k.is_empty() {
            return Err(EINVAL);
        }
    }
    if !raw.is_empty() {
        return Err(EINVAL);
    }
    Ok(SpawnRequestRef {
        elf_path,
        args_blob,
        args_count: argc,
        envs_blob,
        envs_count: envc,
    })
}

/// Decodes and validates a `SYS_SPAWN_WAIT` wire payload.
pub fn decode_spawn_request(raw: &[u8]) -> Result<SpawnRequest, i64> {
    decode_spawn_request_ref(raw).map(|req| req.to_owned())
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
