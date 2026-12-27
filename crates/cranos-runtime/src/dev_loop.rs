#![forbid(unsafe_code)]
//! Track F Stage 5 structured autonomous LLM development API, user-authorized autonomy policy,
//! immutable source snapshot store, and tamper-evident hash-chained two-bank kernel receipt ledger
//! (`CRNDEV01`, `/esp/CRANDEV0.DAT` & `/esp/CRANDEV1.DAT`).
//!
//! The model can request structured operations and read receipts, but can never mutate the
//! user-authorized autonomy policy, forge a passing trial/health receipt, or bypass installation
//! gates.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;

pub const DEV_STORE_MAGIC: &[u8; 8] = b"CRNDEV01";
pub const DEV_STORE_VERSION: u32 = 1;
pub const DEV_STORE_BANKS: [&str; 2] = ["/esp/CRANDEV0.DAT", "/esp/CRANDEV1.DAT"];
pub const MAX_DEV_STORE_BYTES: usize = 128 * 1024;
pub const MAX_DEV_RECEIPTS: usize = 128;
pub const MAX_SOURCE_SNAPSHOTS: usize = 32;
pub const MAX_SNAPSHOT_FILES: usize = 16;
pub const MAX_SNAPSHOT_FILE_BYTES: usize = 128 * 1024;
pub const MAX_SNAPSHOT_TOTAL_BYTES: usize = 256 * 1024;
pub const MAX_RECEIPT_SUBJECT_BYTES: usize = 96;
pub const MAX_RECEIPT_DETAIL_BYTES: usize = 256;

/// Structured 11-operation autonomous development API (Track F Stage 5, `#173`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DevOp {
    HardwareInspect = 1,
    SourceSearch = 2,
    SourcePatch = 3,
    BuildSubmit = 4,
    BuildStatus = 5,
    TestRun = 6,
    DriverTrial = 7,
    DriverInstall = 8,
    KernelTrial = 9,
    KernelPromote = 10,
    Rollback = 11,
}

impl DevOp {
    pub const ALL: [Self; 11] = [
        Self::HardwareInspect,
        Self::SourceSearch,
        Self::SourcePatch,
        Self::BuildSubmit,
        Self::BuildStatus,
        Self::TestRun,
        Self::DriverTrial,
        Self::DriverInstall,
        Self::KernelTrial,
        Self::KernelPromote,
        Self::Rollback,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HardwareInspect => "hardware.inspect",
            Self::SourceSearch => "source.search",
            Self::SourcePatch => "source.patch",
            Self::BuildSubmit => "build.submit",
            Self::BuildStatus => "build.status",
            Self::TestRun => "test.run",
            Self::DriverTrial => "driver.trial",
            Self::DriverInstall => "driver.install",
            Self::KernelTrial => "kernel.trial",
            Self::KernelPromote => "kernel.promote",
            Self::Rollback => "rollback",
        }
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim() {
            "hardware.inspect" => Some(Self::HardwareInspect),
            "source.search" => Some(Self::SourceSearch),
            "source.patch" => Some(Self::SourcePatch),
            "build.submit" => Some(Self::BuildSubmit),
            "build.status" => Some(Self::BuildStatus),
            "test.run" => Some(Self::TestRun),
            "driver.trial" => Some(Self::DriverTrial),
            "driver.install" => Some(Self::DriverInstall),
            "kernel.trial" => Some(Self::KernelTrial),
            "kernel.promote" => Some(Self::KernelPromote),
            "rollback" => Some(Self::Rollback),
            _ => None,
        }
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::HardwareInspect),
            2 => Some(Self::SourceSearch),
            3 => Some(Self::SourcePatch),
            4 => Some(Self::BuildSubmit),
            5 => Some(Self::BuildStatus),
            6 => Some(Self::TestRun),
            7 => Some(Self::DriverTrial),
            8 => Some(Self::DriverInstall),
            9 => Some(Self::KernelTrial),
            10 => Some(Self::KernelPromote),
            11 => Some(Self::Rollback),
            _ => None,
        }
    }
}

/// Trust domain of the requester. The LLM tool surface always pins `DevCaller::Llm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DevCaller {
    User = 1,
    Llm = 2,
}

impl DevCaller {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Llm => "llm",
        }
    }

    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::User),
            2 => Some(Self::Llm),
            _ => None,
        }
    }
}

/// User-authorized autonomy policy persisted alongside the receipt ledger.
///
/// Defaults fail closed for every persistent or boot-critical mutation (`driver.install`,
/// `kernel.trial`, `kernel.promote`, and PCI driver installs) until explicitly enabled by the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutonomyPolicy {
    pub allow_llm_build_and_test: bool,
    pub allow_llm_driver_trial: bool,
    pub allow_llm_driver_install: bool,
    pub allow_llm_pci_driver_install: bool,
    pub allow_llm_kernel_trial: bool,
    pub allow_llm_kernel_promote: bool,
    pub allow_llm_rollback: bool,
    pub revision: u64,
}

impl Default for AutonomyPolicy {
    fn default() -> Self {
        Self {
            allow_llm_build_and_test: true,
            allow_llm_driver_trial: true,
            allow_llm_driver_install: false,
            allow_llm_pci_driver_install: false,
            allow_llm_kernel_trial: false,
            allow_llm_kernel_promote: false,
            allow_llm_rollback: true,
            revision: 0,
        }
    }
}

/// Partial update applied exclusively by a trusted `DevCaller::User`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AutonomyPolicyPatch {
    pub allow_llm_build_and_test: Option<bool>,
    pub allow_llm_driver_trial: Option<bool>,
    pub allow_llm_driver_install: Option<bool>,
    pub allow_llm_pci_driver_install: Option<bool>,
    pub allow_llm_kernel_trial: Option<bool>,
    pub allow_llm_kernel_promote: Option<bool>,
    pub allow_llm_rollback: Option<bool>,
}

impl AutonomyPolicy {
    /// Checks whether `caller` is permitted by user-authorized autonomy policy to invoke `op`.
    /// Technical invariants (passing trial receipt, mandatory IOMMU, healthy booted candidate hash)
    /// are always enforced independently even when policy authorizes the caller.
    pub const fn authorize(
        &self,
        caller: DevCaller,
        op: DevOp,
        is_pci_driver: bool,
    ) -> Result<(), &'static str> {
        if matches!(caller, DevCaller::User) {
            return Ok(());
        }
        match op {
            DevOp::HardwareInspect | DevOp::SourceSearch | DevOp::BuildStatus => Ok(()),
            DevOp::SourcePatch | DevOp::BuildSubmit | DevOp::TestRun => {
                if self.allow_llm_build_and_test {
                    Ok(())
                } else {
                    Err("autonomy policy forbids LLM source/build/test operations")
                }
            }
            DevOp::DriverTrial => {
                if self.allow_llm_driver_trial {
                    Ok(())
                } else {
                    Err("autonomy policy forbids LLM driver trials")
                }
            }
            DevOp::DriverInstall => {
                if !self.allow_llm_driver_install {
                    Err("autonomy policy requires user authorization for LLM driver installation")
                } else if is_pci_driver && !self.allow_llm_pci_driver_install {
                    Err(
                        "autonomy policy forbids LLM PCI driver installation without explicit PCI grant",
                    )
                } else {
                    Ok(())
                }
            }
            DevOp::KernelTrial => {
                if self.allow_llm_kernel_trial {
                    Ok(())
                } else {
                    Err("autonomy policy forbids LLM boot-critical kernel trial staging")
                }
            }
            DevOp::KernelPromote => {
                if self.allow_llm_kernel_promote {
                    Ok(())
                } else {
                    Err("autonomy policy forbids LLM boot-critical kernel promotion")
                }
            }
            DevOp::Rollback => {
                if self.allow_llm_rollback {
                    Ok(())
                } else {
                    Err("autonomy policy forbids LLM rollback")
                }
            }
        }
    }

    pub fn apply_patch(&mut self, patch: AutonomyPolicyPatch) {
        if let Some(v) = patch.allow_llm_build_and_test {
            self.allow_llm_build_and_test = v;
        }
        if let Some(v) = patch.allow_llm_driver_trial {
            self.allow_llm_driver_trial = v;
        }
        if let Some(v) = patch.allow_llm_driver_install {
            self.allow_llm_driver_install = v;
        }
        if let Some(v) = patch.allow_llm_pci_driver_install {
            self.allow_llm_pci_driver_install = v;
        }
        if let Some(v) = patch.allow_llm_kernel_trial {
            self.allow_llm_kernel_trial = v;
        }
        if let Some(v) = patch.allow_llm_kernel_promote {
            self.allow_llm_kernel_promote = v;
        }
        if let Some(v) = patch.allow_llm_rollback {
            self.allow_llm_rollback = v;
        }
        self.revision = self.revision.saturating_add(1);
    }

    fn flag_bits(self) -> u8 {
        (u8::from(self.allow_llm_build_and_test))
            | (u8::from(self.allow_llm_driver_trial) << 1)
            | (u8::from(self.allow_llm_driver_install) << 2)
            | (u8::from(self.allow_llm_pci_driver_install) << 3)
            | (u8::from(self.allow_llm_kernel_trial) << 4)
            | (u8::from(self.allow_llm_kernel_promote) << 5)
            | (u8::from(self.allow_llm_rollback) << 6)
    }

    fn from_bits(bits: u8, revision: u64) -> Option<Self> {
        if (bits & 0x80) != 0 {
            return None;
        }
        Some(Self {
            allow_llm_build_and_test: (bits & (1 << 0)) != 0,
            allow_llm_driver_trial: (bits & (1 << 1)) != 0,
            allow_llm_driver_install: (bits & (1 << 2)) != 0,
            allow_llm_pci_driver_install: (bits & (1 << 3)) != 0,
            allow_llm_kernel_trial: (bits & (1 << 4)) != 0,
            allow_llm_kernel_promote: (bits & (1 << 5)) != 0,
            allow_llm_rollback: (bits & (1 << 6)) != 0,
            revision,
        })
    }

    /// Appends compact JSON representation of this policy directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        crate::tool_json_hotpath::write_autonomy_policy_json_into(out, *self);
    }

    /// Formats this policy as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json_into(&mut out);
        out
    }
}

/// Validates a relative POSIX file path inside an immutable `source.patch` snapshot.
pub fn validate_snapshot_path(path: &str) -> Result<(), &'static str> {
    if path.is_empty() || path.len() > 128 {
        return Err("snapshot path must be 1..=128 bytes");
    }
    if path.starts_with('/') || path.ends_with('/') || path.contains('\\') || path.contains("//") {
        return Err("snapshot path must be a normalized relative POSIX path");
    }
    if !path
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-'))
    {
        return Err("snapshot path contains unsupported characters");
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err("snapshot path cannot contain '.' or '..' segments");
        }
    }
    if crate::builder::NativeBuildSpec::is_reserved_input_path(path)
        || path == ".cmd.sh"
        || path.starts_with("out/")
        || path.starts_with("target/")
    {
        return Err("snapshot path targets a reserved build path");
    }
    Ok(())
}

/// Computes a deterministic canonical SHA-256 over a sorted `(path, content)` file map.
pub fn compute_snapshot_sha256(files: &BTreeMap<String, Vec<u8>>) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"CRNDEV_SNAP1");
    hasher.update((files.len() as u32).to_le_bytes());
    for (path, data) in files {
        hasher.update((path.len() as u32).to_le_bytes());
        hasher.update(path.as_bytes());
        hasher.update((data.len() as u64).to_le_bytes());
        hasher.update(data);
    }
    hasher.finalize().into()
}

/// Immutable source revision produced by `source.patch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSnapshot {
    pub id: u64,
    pub parent_id: Option<u64>,
    pub sha256: [u8; 32],
    pub files: BTreeMap<String, Vec<u8>>,
}

/// Single search hit returned by `SourceSnapshotStore::search`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSearchHit {
    pub snapshot_id: u64,
    pub path: String,
    pub line: usize,
    pub excerpt: String,
}

/// Reusable scratch buffer for [`SourceSnapshotStore::search_buffered`] that retains hit
/// string capacities across zero-hit searches for guaranteed zero steady-state allocations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SourceSearchBuffer {
    active: usize,
    slots: Vec<SourceSearchHit>,
}

impl SourceSearchBuffer {
    pub const fn new() -> Self {
        Self {
            active: 0,
            slots: Vec::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            active: 0,
            slots: Vec::with_capacity(cap),
        }
    }

    pub fn as_slice(&self) -> &[SourceSearchHit] {
        &self.slots[..self.active]
    }

    pub fn is_empty(&self) -> bool {
        self.active == 0
    }

    pub fn len(&self) -> usize {
        self.active
    }

    pub fn clear(&mut self) {
        self.active = 0;
    }
}

/// Bounded in-memory store of immutable SHA-256-addressed source snapshots.
#[derive(Clone, Debug, Default)]
pub struct SourceSnapshotStore {
    next_id: u64,
    snapshots: Vec<SourceSnapshot>,
}

impl SourceSnapshotStore {
    pub const fn new() -> Self {
        Self {
            next_id: 1,
            snapshots: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.snapshots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.snapshots.is_empty()
    }

    #[inline]
    pub fn get(&self, id: u64) -> Option<&SourceSnapshot> {
        self.snapshots
            .binary_search_by_key(&id, |s| s.id)
            .ok()
            .map(|idx| &self.snapshots[idx])
    }

    pub fn get_by_sha256(&self, sha256: [u8; 32]) -> Option<&SourceSnapshot> {
        self.snapshots.iter().rev().find(|s| s.sha256 == sha256)
    }

    pub fn latest(&self) -> Option<&SourceSnapshot> {
        self.snapshots.last()
    }

    /// Creates a new immutable snapshot by applying `patches` (`Some(bytes)` = upsert,
    /// `None` = delete) onto an optional `parent_id`.
    pub fn create_snapshot(
        &mut self,
        parent_id: Option<u64>,
        patches: &[(String, Option<Vec<u8>>)],
    ) -> Result<SourceSnapshot, String> {
        let iter = patches.iter().map(|(p, b)| (p.as_str(), b.as_deref()));
        let idx = self.create_snapshot_iter(parent_id, iter)?;
        Ok(self.snapshots[idx].clone())
    }

    /// Creates a new immutable snapshot and returns its `(id, sha256)` without cloning the file map.
    pub fn create_snapshot_id(
        &mut self,
        parent_id: Option<u64>,
        patches: &[(String, Option<Vec<u8>>)],
    ) -> Result<(u64, [u8; 32]), String> {
        let iter = patches.iter().map(|(p, b)| (p.as_str(), b.as_deref()));
        let idx = self.create_snapshot_iter(parent_id, iter)?;
        let snap = &self.snapshots[idx];
        Ok((snap.id, snap.sha256))
    }

    /// Creates a new immutable snapshot from borrowed `(&str, Option<&[u8]>)` slices, avoiding
    /// temporary caller `String`/`Vec` allocations for patch entries.
    pub fn create_snapshot_borrowed_id(
        &mut self,
        parent_id: Option<u64>,
        patches: &[(&str, Option<&[u8]>)],
    ) -> Result<(u64, [u8; 32]), String> {
        let idx = self.create_snapshot_iter(parent_id, patches.iter().copied())?;
        let snap = &self.snapshots[idx];
        Ok((snap.id, snap.sha256))
    }

    fn create_snapshot_iter<'a, I>(
        &mut self,
        parent_id: Option<u64>,
        patches: I,
    ) -> Result<usize, String>
    where
        I: Iterator<Item = (&'a str, Option<&'a [u8]>)> + Clone,
    {
        let mut patch_count = 0usize;
        for (path, content) in patches.clone() {
            patch_count += 1;
            validate_snapshot_path(path).map_err(|e| {
                let mut s = String::with_capacity(path.len() + 2 + e.len());
                s.push_str(path);
                s.push_str(": ");
                s.push_str(e);
                s
            })?;
            if let Some(bytes) = content
                && bytes.len() > MAX_SNAPSHOT_FILE_BYTES
            {
                let mut s = String::with_capacity(path.len() + 48);
                s.push_str("file '");
                s.push_str(path);
                s.push_str("' (");
                crate::notices::push_u64_dec(&mut s, bytes.len() as u64);
                s.push_str(" B) exceeds ");
                crate::notices::push_u64_dec(&mut s, MAX_SNAPSHOT_FILE_BYTES as u64);
                s.push_str(" B limit");
                return Err(s);
            }
        }
        if patch_count == 0 {
            return Err(String::from(
                "source.patch requires at least one file entry",
            ));
        }
        let mut files = match parent_id {
            Some(pid) => self
                .get(pid)
                .ok_or_else(|| {
                    let mut s = String::with_capacity(48);
                    s.push_str("unknown parent source snapshot id=");
                    crate::notices::push_u64_dec(&mut s, pid);
                    s
                })?
                .files
                .clone(),
            None => BTreeMap::new(),
        };
        for (path, content) in patches {
            match content {
                Some(bytes) => {
                    if let Some(existing) = files.get_mut(path) {
                        existing.clear();
                        existing.extend_from_slice(bytes);
                    } else {
                        files.insert(String::from(path), bytes.to_vec());
                    }
                }
                None => {
                    files.remove(path);
                }
            }
        }
        if files.is_empty() {
            return Err(String::from("resulting source snapshot cannot be empty"));
        }
        if files.len() > MAX_SNAPSHOT_FILES {
            let mut s = String::with_capacity(64);
            s.push_str("source snapshot file count ");
            crate::notices::push_u64_dec(&mut s, files.len() as u64);
            s.push_str(" exceeds limit ");
            crate::notices::push_u64_dec(&mut s, MAX_SNAPSHOT_FILES as u64);
            return Err(s);
        }
        let total: usize = files.values().map(Vec::len).sum();
        if total > MAX_SNAPSHOT_TOTAL_BYTES {
            let mut s = String::with_capacity(72);
            s.push_str("source snapshot total size ");
            crate::notices::push_u64_dec(&mut s, total as u64);
            s.push_str(" B exceeds limit ");
            crate::notices::push_u64_dec(&mut s, MAX_SNAPSHOT_TOTAL_BYTES as u64);
            s.push_str(" B");
            return Err(s);
        }
        // Validate the final tree for file/directory ancestor collisions after all upserts and
        // deletions (permits atomic file-to-directory replacement and catches non-adjacent keys
        // such as `code`, `code-extra.rs`, `code/lib.rs`).
        for path in files.keys() {
            if !path.as_bytes().contains(&b'/') {
                continue;
            }
            let mut prefix = path.as_str();
            while let Some((dir, _)) = prefix.rsplit_once('/') {
                if files.contains_key(dir) {
                    let mut s = String::with_capacity(48 + path.len() + dir.len());
                    s.push_str("snapshot path collision: '");
                    s.push_str(path);
                    s.push_str("' conflicts with file '");
                    s.push_str(dir);
                    s.push('\'');
                    return Err(s);
                }
                prefix = dir;
            }
        }
        let sha256 = compute_snapshot_sha256(&files);
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        if self.snapshots.len() >= MAX_SOURCE_SNAPSHOTS {
            let excess = self.snapshots.len() - MAX_SOURCE_SNAPSHOTS;
            if excess > 0 {
                self.snapshots.drain(0..excess);
            }
            self.snapshots.rotate_left(1);
            let slot = self.snapshots.last_mut().expect("non-empty snapshots");
            slot.id = id;
            slot.parent_id = parent_id;
            slot.sha256 = sha256;
            slot.files = files;
        } else {
            self.snapshots.push(SourceSnapshot {
                id,
                parent_id,
                sha256,
                files,
            });
        }
        Ok(self.snapshots.len() - 1)
    }

    /// Appends deterministic JSON summary of stored snapshots into `out` without clearing `out`.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"count\":");
        crate::notices::push_u64_dec(out, self.snapshots.len() as u64);
        out.push_str(",\"capacity\":");
        crate::notices::push_u64_dec(out, MAX_SOURCE_SNAPSHOTS as u64);
        out.push_str(",\"next_id\":");
        crate::notices::push_u64_dec(out, self.next_id);
        out.push_str(",\"latest\":");
        match self.latest() {
            None => out.push_str("null"),
            Some(snap) => {
                out.push_str("{\"id\":");
                crate::notices::push_u64_dec(out, snap.id);
                out.push_str(",\"file_count\":");
                crate::notices::push_u64_dec(out, snap.files.len() as u64);
                out.push_str(",\"sha256\":\"");
                crate::tool_json_hotpath::write_hex32_lower_into(out, &snap.sha256);
                out.push_str("\"}");
            }
        }
        out.push('}');
    }

    /// Appends deterministic JSON summary of stored snapshots into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        self.append_status_json_into(out);
    }

    /// Formats deterministic JSON summary of stored snapshots.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_status_json_into(&mut out);
        out
    }

    /// Searches UTF-8 files in the latest snapshot (or specified `snapshot_id`) case-insensitively.
    pub fn search(
        &self,
        query: &str,
        snapshot_id: Option<u64>,
        max_hits: usize,
    ) -> Vec<SourceSearchHit> {
        let mut hits = Vec::new();
        self.search_into(query, snapshot_id, max_hits, &mut hits);
        hits
    }

    /// Zero-allocation steady-state search writing matching hits into `out`.
    pub fn search_into(
        &self,
        query: &str,
        snapshot_id: Option<u64>,
        max_hits: usize,
        out: &mut Vec<SourceSearchHit>,
    ) {
        let count = self.search_slots_impl(query, snapshot_id, max_hits, out);
        out.truncate(count);
    }

    /// Zero-allocation steady-state search writing into [`SourceSearchBuffer`], preserving slot
    /// capacities even across zero-hit searches.
    pub fn search_buffered(
        &self,
        query: &str,
        snapshot_id: Option<u64>,
        max_hits: usize,
        buf: &mut SourceSearchBuffer,
    ) {
        buf.active = self.search_slots_impl(query, snapshot_id, max_hits, &mut buf.slots);
    }

    fn search_slots_impl(
        &self,
        query: &str,
        snapshot_id: Option<u64>,
        max_hits: usize,
        slots: &mut Vec<SourceSearchHit>,
    ) -> usize {
        let needle = query.trim();
        let needle_bytes = needle.as_bytes();
        if needle_bytes.is_empty() || max_hits == 0 || needle_bytes.contains(&b'\n') {
            return 0;
        }
        let snap = match snapshot_id {
            Some(id) => self.get(id),
            None => self.latest(),
        };
        let Some(snap) = snap else {
            return 0;
        };
        let matcher = AsciiCaseMatcher::new(needle_bytes);
        let use_whole_file = !needle_bytes.contains(&b'\r');
        let mut hit_count = 0usize;
        for (path, bytes) in &snap.files {
            let Ok(text) = core::str::from_utf8(bytes) else {
                continue;
            };
            if use_whole_file {
                let raw = text.as_bytes();
                let mut pos = 0usize;
                let mut line_num = 1usize;
                let mut counted_pos = 0usize;
                while let Some(m) = matcher.find_pos(raw, pos) {
                    let line_start = raw[..m]
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |nl| nl + 1);
                    let raw_line_end = raw[m..]
                        .iter()
                        .position(|&b| b == b'\n')
                        .map_or(raw.len(), |off| m + off);
                    let line_end = if raw_line_end > line_start && raw[raw_line_end - 1] == b'\r' {
                        raw_line_end - 1
                    } else {
                        raw_line_end
                    };
                    if line_start > counted_pos {
                        line_num += raw[counted_pos..line_start]
                            .iter()
                            .filter(|&&b| b == b'\n')
                            .count();
                        counted_pos = line_start;
                    }
                    let line = &text[line_start..line_end];
                    push_search_hit_slot(slots, hit_count, snap.id, path, line_num, line.trim());
                    hit_count += 1;
                    if hit_count >= max_hits {
                        return hit_count;
                    }
                    if raw_line_end >= raw.len() {
                        break;
                    }
                    pos = raw_line_end + 1;
                }
            } else {
                for (idx, line) in text.lines().enumerate() {
                    if matcher.contains(line.as_bytes()) {
                        push_search_hit_slot(slots, hit_count, snap.id, path, idx + 1, line.trim());
                        hit_count += 1;
                        if hit_count >= max_hits {
                            return hit_count;
                        }
                    }
                }
            }
        }
        hit_count
    }
}

fn push_search_hit_slot(
    slots: &mut Vec<SourceSearchHit>,
    hit_count: usize,
    snapshot_id: u64,
    path: &str,
    line: usize,
    trimmed_line: &str,
) {
    if hit_count < slots.len() {
        let slot = &mut slots[hit_count];
        slot.snapshot_id = snapshot_id;
        slot.path.clear();
        slot.path.push_str(path);
        slot.line = line;
        sanitize_bounded_utf8_into(trimmed_line, 160, &mut slot.excerpt);
    } else {
        slots.push(SourceSearchHit {
            snapshot_id,
            path: String::from(path),
            line,
            excerpt: sanitize_bounded_utf8(trimmed_line, 160),
        });
    }
}

struct AsciiCaseMatcher<'a> {
    prefix: &'a [u8],
    last_lo: u8,
    last_up: u8,
    first_only: bool,
    skip: [u8; 256],
}

impl<'a> AsciiCaseMatcher<'a> {
    fn new(needle: &'a [u8]) -> Self {
        let m = needle.len();
        debug_assert!(m > 0);
        let last = needle[m - 1];
        let last_lo = last.to_ascii_lowercase();
        let last_up = last.to_ascii_uppercase();
        if m == 1 {
            return Self {
                prefix: &[],
                last_lo,
                last_up,
                first_only: true,
                skip: [1; 256],
            };
        }
        let default_shift = m.min(u8::MAX as usize) as u8;
        let mut skip = [default_shift; 256];
        let mut idx = 0usize;
        while idx < m - 1 {
            let d = (m - 1 - idx).min(u8::MAX as usize) as u8;
            let b = needle[idx];
            skip[b.to_ascii_lowercase() as usize] = d;
            skip[b.to_ascii_uppercase() as usize] = d;
            idx += 1;
        }
        Self {
            prefix: &needle[..m - 1],
            last_lo,
            last_up,
            first_only: false,
            skip,
        }
    }

    fn contains(&self, haystack: &[u8]) -> bool {
        self.find_pos(haystack, 0).is_some()
    }

    fn find_pos(&self, haystack: &[u8], start: usize) -> Option<usize> {
        if self.first_only {
            let lo = self.last_lo;
            let up = self.last_up;
            return haystack
                .get(start..)?
                .iter()
                .position(|&b| b == lo || b == up)
                .map(|off| start + off);
        }
        let m = self.prefix.len() + 1;
        if start.checked_add(m).is_none_or(|end| end > haystack.len()) {
            return None;
        }
        let last_idx = self.prefix.len();
        let lo = self.last_lo;
        let up = self.last_up;
        let mut i = start;
        while i + m <= haystack.len() {
            let tail = haystack[i + last_idx];
            if (tail == lo || tail == up)
                && haystack[i..i + last_idx].eq_ignore_ascii_case(self.prefix)
            {
                return Some(i);
            }
            i += self.skip[tail as usize] as usize;
        }
        None
    }
}

/// One kernel-issued tamper-evident receipt in the hash-chained development ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevReceipt {
    pub id: u64,
    pub timestamp_ns: u64,
    pub op: DevOp,
    pub caller: DevCaller,
    pub ok: bool,
    pub policy_denied: bool,
    pub subject: String,
    pub input_sha256: Option<[u8; 32]>,
    pub artifact_sha256: Option<[u8; 32]>,
    pub parent_receipt_id: Option<u64>,
    pub detail: String,
    pub prev_hash: [u8; 32],
    pub entry_hash: [u8; 32],
}

/// Inputs supplied by the kernel when issuing a new chained receipt.
#[derive(Clone, Debug)]
pub struct NewReceipt<'a> {
    pub timestamp_ns: u64,
    pub op: DevOp,
    pub caller: DevCaller,
    pub ok: bool,
    pub policy_denied: bool,
    pub subject: &'a str,
    pub input_sha256: Option<[u8; 32]>,
    pub artifact_sha256: Option<[u8; 32]>,
    pub parent_receipt_id: Option<u64>,
    pub detail: &'a str,
}

/// Parameters for [`DevLedger::verify_install_provenance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstallProvenanceQuery<'a> {
    pub name: &'a str,
    pub elf_sha256: [u8; 32],
    pub source_sha256: Option<[u8; 32]>,
    pub require_test_run: bool,
    pub expected_trial_receipt_id: Option<u64>,
    pub expected_test_receipt_id: Option<u64>,
}

/// Cryptographically verified receipt IDs authorizing a driver installation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstallProvenance {
    pub trial_receipt_id: u64,
    pub test_receipt_id: Option<u64>,
    pub build_receipt_id: Option<u64>,
    pub source_patch_receipt_id: Option<u64>,
}

fn sanitize_bounded_utf8_into(raw: &str, max_bytes: usize, out: &mut String) {
    out.clear();
    if raw.len() <= max_bytes && raw.bytes().all(|b| (0x20..0x7F).contains(&b)) {
        out.push_str(raw);
        return;
    }
    out.reserve(raw.len().min(max_bytes));
    for ch in raw.chars() {
        let mapped = match ch {
            '\r' | '\n' | '\t' => ' ',
            c if c.is_control() => ' ',
            c => c,
        };
        if out.len() + mapped.len_utf8() > max_bytes {
            break;
        }
        out.push(mapped);
    }
}

fn sanitize_bounded_utf8(raw: &str, max_bytes: usize) -> String {
    let mut clean = String::new();
    sanitize_bounded_utf8_into(raw, max_bytes, &mut clean);
    clean
}

struct ReceiptHashFields<'a> {
    id: u64,
    timestamp_ns: u64,
    op: u8,
    caller: u8,
    ok: bool,
    policy_denied: bool,
    prev_hash: [u8; 32],
    input_sha256: Option<[u8; 32]>,
    artifact_sha256: Option<[u8; 32]>,
    parent_receipt_id: Option<u64>,
    subject: &'a [u8],
    detail: &'a [u8],
}

fn compute_receipt_hash_fields(f: &ReceiptHashFields<'_>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"CRNDEV_R1");
    h.update(f.id.to_le_bytes());
    h.update(f.timestamp_ns.to_le_bytes());
    h.update([f.op, f.caller, u8::from(f.ok), u8::from(f.policy_denied)]);
    h.update(f.prev_hash);
    match f.input_sha256 {
        Some(dig) => {
            h.update([1]);
            h.update(dig);
        }
        None => h.update([0]),
    }
    match f.artifact_sha256 {
        Some(dig) => {
            h.update([1]);
            h.update(dig);
        }
        None => h.update([0]),
    }
    match f.parent_receipt_id {
        Some(pid) => {
            h.update([1]);
            h.update(pid.to_le_bytes());
        }
        None => h.update([0]),
    }
    h.update((f.subject.len() as u32).to_le_bytes());
    h.update(f.subject);
    h.update((f.detail.len() as u32).to_le_bytes());
    h.update(f.detail);
    h.finalize().into()
}

/// Computes the deterministic SHA-256 hash binding every field of `r` and `r.prev_hash`.
pub fn compute_receipt_hash(r: &DevReceipt) -> [u8; 32] {
    compute_receipt_hash_fields(&ReceiptHashFields {
        id: r.id,
        timestamp_ns: r.timestamp_ns,
        op: r.op as u8,
        caller: r.caller as u8,
        ok: r.ok,
        policy_denied: r.policy_denied,
        prev_hash: r.prev_hash,
        input_sha256: r.input_sha256,
        artifact_sha256: r.artifact_sha256,
        parent_receipt_id: r.parent_receipt_id,
        subject: r.subject.as_bytes(),
        detail: r.detail.as_bytes(),
    })
}

/// Durable hash-chained development receipt ledger and user-authorized autonomy policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevLedger {
    generation: u64,
    next_receipt_id: u64,
    chain_anchor_id: u64,
    chain_anchor_hash: [u8; 32],
    policy: AutonomyPolicy,
    receipts: Vec<DevReceipt>,
}

impl Default for DevLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl DevLedger {
    pub const fn new() -> Self {
        Self {
            generation: 0,
            next_receipt_id: 1,
            chain_anchor_id: 0,
            chain_anchor_hash: [0; 32],
            policy: AutonomyPolicy {
                allow_llm_build_and_test: true,
                allow_llm_driver_trial: true,
                allow_llm_driver_install: false,
                allow_llm_pci_driver_install: false,
                allow_llm_kernel_trial: false,
                allow_llm_kernel_promote: false,
                allow_llm_rollback: true,
                revision: 0,
            },
            receipts: Vec::new(),
        }
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn set_generation(&mut self, generation: u64) {
        self.generation = generation;
    }

    pub const fn policy(&self) -> AutonomyPolicy {
        self.policy
    }

    pub fn receipts(&self) -> &[DevReceipt] {
        &self.receipts
    }

    pub fn chain_head_hash(&self) -> [u8; 32] {
        self.receipts
            .last()
            .map_or(self.chain_anchor_hash, |r| r.entry_hash)
    }

    pub const fn chain_anchor_id(&self) -> u64 {
        self.chain_anchor_id
    }

    pub const fn chain_anchor_hash(&self) -> [u8; 32] {
        self.chain_anchor_hash
    }

    /// Updates user-authorized autonomy policy. Strictly refuses `DevCaller::Llm`.
    pub fn set_policy(
        &mut self,
        caller: DevCaller,
        patch: AutonomyPolicyPatch,
    ) -> Result<AutonomyPolicy, &'static str> {
        if !matches!(caller, DevCaller::User) {
            return Err("LLM caller cannot modify user-authorized autonomy policy");
        }
        self.policy.apply_patch(patch);
        Ok(self.policy)
    }

    fn record_receipt_inner(&mut self, input: NewReceipt<'_>) -> usize {
        let prev_hash = self.chain_head_hash();
        let id = self.next_receipt_id;
        self.next_receipt_id = self.next_receipt_id.saturating_add(1);
        if self.receipts.len() >= MAX_DEV_RECEIPTS {
            while self.receipts.len() > MAX_DEV_RECEIPTS {
                let evicted = self.receipts.remove(0);
                self.chain_anchor_id = evicted.id;
                self.chain_anchor_hash = evicted.entry_hash;
            }
            self.receipts.rotate_left(1);
            let reused = self.receipts.last_mut().expect("non-empty receipts");
            self.chain_anchor_id = reused.id;
            self.chain_anchor_hash = reused.entry_hash;
            reused.id = id;
            reused.timestamp_ns = input.timestamp_ns;
            reused.op = input.op;
            reused.caller = input.caller;
            reused.ok = input.ok;
            reused.policy_denied = input.policy_denied;
            sanitize_bounded_utf8_into(
                input.subject,
                MAX_RECEIPT_SUBJECT_BYTES,
                &mut reused.subject,
            );
            reused.input_sha256 = input.input_sha256;
            reused.artifact_sha256 = input.artifact_sha256;
            reused.parent_receipt_id = input.parent_receipt_id;
            sanitize_bounded_utf8_into(input.detail, MAX_RECEIPT_DETAIL_BYTES, &mut reused.detail);
            reused.prev_hash = prev_hash;
            reused.entry_hash = compute_receipt_hash(reused);
        } else {
            let mut receipt = DevReceipt {
                id,
                timestamp_ns: input.timestamp_ns,
                op: input.op,
                caller: input.caller,
                ok: input.ok,
                policy_denied: input.policy_denied,
                subject: sanitize_bounded_utf8(input.subject, MAX_RECEIPT_SUBJECT_BYTES),
                input_sha256: input.input_sha256,
                artifact_sha256: input.artifact_sha256,
                parent_receipt_id: input.parent_receipt_id,
                detail: sanitize_bounded_utf8(input.detail, MAX_RECEIPT_DETAIL_BYTES),
                prev_hash,
                entry_hash: [0; 32],
            };
            receipt.entry_hash = compute_receipt_hash(&receipt);
            self.receipts.push(receipt);
        }
        self.receipts.len() - 1
    }

    /// Appends a kernel-issued tamper-evident receipt to the hash chain.
    pub fn record_receipt(&mut self, input: NewReceipt<'_>) -> DevReceipt {
        let idx = self.record_receipt_inner(input);
        self.receipts[idx].clone()
    }

    /// Appends a tamper-evident receipt and returns its assigned ID with zero steady-state heap allocations.
    pub fn record_receipt_id(&mut self, input: NewReceipt<'_>) -> u64 {
        let idx = self.record_receipt_inner(input);
        self.receipts[idx].id
    }

    /// Appends a tamper-evident receipt and copies it into `out`, reusing `out`'s string buffers.
    pub fn record_receipt_into(&mut self, input: NewReceipt<'_>, out: &mut DevReceipt) {
        let idx = self.record_receipt_inner(input);
        let src = &self.receipts[idx];
        out.id = src.id;
        out.timestamp_ns = src.timestamp_ns;
        out.op = src.op;
        out.caller = src.caller;
        out.ok = src.ok;
        out.policy_denied = src.policy_denied;
        out.subject.clone_from(&src.subject);
        out.input_sha256 = src.input_sha256;
        out.artifact_sha256 = src.artifact_sha256;
        out.parent_receipt_id = src.parent_receipt_id;
        out.detail.clone_from(&src.detail);
        out.prev_hash = src.prev_hash;
        out.entry_hash = src.entry_hash;
    }

    /// Verifies cryptographic hash-chain integrity and strict consecutive ID continuity from the
    /// anchor through `next_receipt_id`.
    pub fn verify_chain(&self) -> Result<(), String> {
        if self.next_receipt_id == 0 {
            return Err(String::from("dev ledger next_receipt_id cannot be zero"));
        }
        if self.chain_anchor_id == 0 && self.chain_anchor_hash != [0; 32] {
            return Err(String::from(
                "dev ledger anchor hash must be zero when chain_anchor_id is zero",
            ));
        }
        let mut expected_prev = self.chain_anchor_hash;
        let mut expected_id = self
            .chain_anchor_id
            .checked_add(1)
            .ok_or_else(|| String::from("dev ledger chain_anchor_id overflow"))?;
        for r in &self.receipts {
            if r.id != expected_id {
                return Err(err_receipt_id_gap(r.id, expected_id));
            }
            if r.prev_hash != expected_prev {
                return Err(err_receipt_id_tag(r.id, " prev_hash chain break"));
            }
            let computed = compute_receipt_hash(r);
            if r.entry_hash != computed {
                return Err(err_receipt_id_tag(r.id, " entry_hash mismatch"));
            }
            expected_prev = r.entry_hash;
            expected_id =
                r.id.checked_add(1)
                    .ok_or_else(|| String::from("dev receipt id overflow"))?;
        }
        if expected_id != self.next_receipt_id {
            return Err(err_next_receipt_id_mismatch(
                self.next_receipt_id,
                expected_id,
            ));
        }
        Ok(())
    }

    /// Looks up a retained receipt by its strictly consecutive ID in O(log n) time.
    pub fn receipt_by_id(&self, id: u64) -> Option<&DevReceipt> {
        self.receipts
            .binary_search_by_key(&id, |r| r.id)
            .ok()
            .map(|idx| &self.receipts[idx])
    }

    /// Returns the latest passing kernel-issued `driver.trial` receipt ID matching
    /// `(name, elf_sha256, source_sha256)`.
    pub fn latest_passing_driver_trial(
        &self,
        name: &str,
        elf_sha256: [u8; 32],
        source_sha256: Option<[u8; 32]>,
    ) -> Option<u64> {
        self.receipts
            .iter()
            .rev()
            .find(|r| {
                r.op == DevOp::DriverTrial
                    && r.ok
                    && !r.policy_denied
                    && r.subject == name
                    && r.artifact_sha256 == Some(elf_sha256)
                    && r.input_sha256 == source_sha256
            })
            .map(|r| r.id)
    }

    /// Returns the latest passing kernel-issued `test.run` receipt ID matching `artifact_sha256`.
    pub fn latest_passing_test(&self, artifact_sha256: [u8; 32]) -> Option<u64> {
        self.receipts
            .iter()
            .rev()
            .find(|r| {
                r.op == DevOp::TestRun
                    && r.ok
                    && !r.policy_denied
                    && r.artifact_sha256 == Some(artifact_sha256)
            })
            .map(|r| r.id)
    }

    /// Returns `true` only when `id` is a retained, kernel-issued passing `test.run` receipt
    /// bound to `artifact_sha256`.
    pub fn passing_test_receipt(&self, id: u64, artifact_sha256: [u8; 32]) -> bool {
        self.receipt_by_id(id).is_some_and(|r| {
            r.op == DevOp::TestRun
                && r.ok
                && !r.policy_denied
                && r.artifact_sha256 == Some(artifact_sha256)
        })
    }

    /// Verifies complete cryptographic install provenance for a driver candidate against the
    /// retained kernel receipt chain (`CRNDEV01`), failing closed on forged, missing, failed,
    /// wrong-subject, or mismatched-digest trial, build, source-patch, or test receipts.
    pub fn verify_install_provenance(
        &self,
        query: &InstallProvenanceQuery<'_>,
    ) -> Result<InstallProvenance, &'static str> {
        self.verify_chain()
            .map_err(|_| "dev receipt chain integrity verification failed")?;
        let trial = match query.expected_trial_receipt_id {
            Some(want_id) => {
                let rec = self
                    .receipt_by_id(want_id)
                    .ok_or("declared trial_receipt_id does not exist in kernel receipt ledger")?;
                if rec.op != DevOp::DriverTrial || !rec.ok || rec.policy_denied {
                    return Err("declared trial_receipt_id is not a passing driver.trial receipt");
                }
                if rec.subject != query.name
                    || rec.artifact_sha256 != Some(query.elf_sha256)
                    || rec.input_sha256 != query.source_sha256
                {
                    return Err(
                        "declared trial_receipt_id does not match driver name, source, or ELF digest",
                    );
                }
                rec
            }
            None => {
                let id = self
                    .latest_passing_driver_trial(query.name, query.elf_sha256, query.source_sha256)
                    .ok_or("missing passing kernel driver.trial receipt for driver identity")?;
                self.receipt_by_id(id)
                    .ok_or("missing passing kernel driver.trial receipt for driver identity")?
            }
        };

        let (build_receipt_id, source_patch_receipt_id) = match query.source_sha256 {
            Some(src_sha) => {
                let build_id = trial.parent_receipt_id.ok_or(
                    "driver.trial receipt with source_sha256 is missing build parent_receipt_id",
                )?;
                let build_rec = self
                    .receipt_by_id(build_id)
                    .ok_or("parent build.submit receipt missing from ledger")?;
                if build_rec.op != DevOp::BuildSubmit
                    || !build_rec.ok
                    || build_rec.policy_denied
                    || build_rec.input_sha256 != Some(src_sha)
                    || build_rec.artifact_sha256 != Some(query.elf_sha256)
                {
                    return Err(
                        "parent build.submit receipt does not match source_sha256 and elf_sha256",
                    );
                }
                let patch_id = build_rec
                    .parent_receipt_id
                    .ok_or("build.submit receipt is missing source.patch parent_receipt_id")?;
                let patch_rec = self
                    .receipt_by_id(patch_id)
                    .ok_or("parent source.patch receipt missing from ledger")?;
                if patch_rec.op != DevOp::SourcePatch
                    || !patch_rec.ok
                    || patch_rec.policy_denied
                    || patch_rec.artifact_sha256 != Some(src_sha)
                {
                    return Err("parent source.patch receipt does not match source_sha256");
                }
                (Some(build_id), Some(patch_id))
            }
            None => (None, None),
        };

        let test_receipt_id = match query.expected_test_receipt_id {
            Some(want_tid) => {
                if !self.passing_test_receipt(want_tid, query.elf_sha256) {
                    return Err(
                        "declared test_receipt_id does not match a passing kernel test.run receipt for this driver ELF",
                    );
                }
                Some(want_tid)
            }
            None if query.require_test_run => {
                let tid = self.latest_passing_test(query.elf_sha256).ok_or(
                    "driver.install requires a passing kernel test.run receipt for this driver ELF",
                )?;
                Some(tid)
            }
            None => self.latest_passing_test(query.elf_sha256),
        };

        Ok(InstallProvenance {
            trial_receipt_id: trial.id,
            test_receipt_id,
            build_receipt_id,
            source_patch_receipt_id,
        })
    }

    /// Exact encoded byte length of this ledger as a `CRNDEV01` binary envelope.
    pub fn encoded_byte_len(&self) -> usize {
        let mut len = 8 + 4 + 8 + 8 + 8 + 32 + 1 + 3 + 8 + 4 + 4;
        for r in &self.receipts {
            len += 8 + 8 + 4;
            len += if r.input_sha256.is_some() { 33 } else { 1 };
            len += if r.artifact_sha256.is_some() { 33 } else { 1 };
            len += if r.parent_receipt_id.is_some() { 9 } else { 1 };
            len += 2 + r.subject.len();
            len += 2 + r.detail.len();
            len += 64;
        }
        len
    }

    /// Encodes the ledger + policy into a CRC32-verified `CRNDEV01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(self.encoded_byte_len());
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Encodes the ledger + policy into `out` without reallocating when `out` has sufficient capacity.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), String> {
        self.encode_with_generation_into(self.generation, out)
    }

    fn encode_with_generation_into(
        &self,
        generation: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        self.verify_chain()?;
        let exact_len = self.encoded_byte_len();
        if exact_len > MAX_DEV_STORE_BYTES {
            return Err(err_encoded_len_exceeded(exact_len));
        }
        out.clear();
        out.reserve(exact_len);
        out.extend_from_slice(DEV_STORE_MAGIC);
        out.extend_from_slice(&DEV_STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&generation.to_le_bytes());
        out.extend_from_slice(&self.next_receipt_id.to_le_bytes());
        out.extend_from_slice(&self.chain_anchor_id.to_le_bytes());
        out.extend_from_slice(&self.chain_anchor_hash);
        out.push(self.policy.flag_bits());
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&self.policy.revision.to_le_bytes());
        out.extend_from_slice(&(self.receipts.len() as u32).to_le_bytes());
        for r in &self.receipts {
            out.extend_from_slice(&r.id.to_le_bytes());
            out.extend_from_slice(&r.timestamp_ns.to_le_bytes());
            out.push(r.op as u8);
            out.push(r.caller as u8);
            out.push(u8::from(r.ok));
            out.push(u8::from(r.policy_denied));
            write_opt_hash(out, r.input_sha256);
            write_opt_hash(out, r.artifact_sha256);
            match r.parent_receipt_id {
                Some(pid) => {
                    out.push(1);
                    out.extend_from_slice(&pid.to_le_bytes());
                }
                None => out.push(0),
            }
            write_str(out, &r.subject);
            write_str(out, &r.detail);
            out.extend_from_slice(&r.prev_hash);
            out.extend_from_slice(&r.entry_hash);
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    fn reset_empty(&mut self) {
        self.generation = 0;
        self.next_receipt_id = 1;
        self.chain_anchor_id = 0;
        self.chain_anchor_hash = [0; 32];
        self.policy = AutonomyPolicy::default();
        self.receipts.clear();
    }

    /// Decodes and verifies a `CRNDEV01` binary envelope into `self`, reusing receipt buffers.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), String> {
        let res = self.decode_inner(raw, true);
        if res.is_err() {
            self.reset_empty();
        }
        res
    }

    fn decode_verified_into(&mut self, raw: &[u8]) -> Result<(), String> {
        let res = self.decode_inner(raw, false);
        if res.is_err() {
            self.reset_empty();
        }
        res
    }

    fn decode_inner(&mut self, raw: &[u8], verify_integrity: bool) -> Result<(), String> {
        if raw.len() < 8 + 4 + 8 + 8 + 8 + 32 + 4 + 8 + 4 + 4 || raw.len() > MAX_DEV_STORE_BYTES {
            return Err(String::from("dev ledger blob length out of bounds"));
        }
        let body = &raw[..raw.len() - 4];
        if verify_integrity {
            let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
            if crc32_ieee(body) != expected_crc {
                return Err(String::from("dev ledger CRC32 mismatch"));
            }
        }
        let mut cur = Cursor::new(body);
        if cur.take(8)? != DEV_STORE_MAGIC {
            return Err(String::from("dev ledger magic mismatch"));
        }
        let version = cur.u32()?;
        if version != DEV_STORE_VERSION {
            return Err(err_unsupported_version(version));
        }
        let generation = cur.u64()?;
        let next_receipt_id = cur.u64()?;
        let chain_anchor_id = cur.u64()?;
        let chain_anchor_hash = cur.hash32()?;
        let policy_bits = cur.u8()?;
        let pad = cur.take(3)?;
        if pad != [0, 0, 0] {
            return Err(String::from("non-zero reserved policy padding bytes"));
        }
        let policy_rev = cur.u64()?;
        let policy = AutonomyPolicy::from_bits(policy_bits, policy_rev)
            .ok_or_else(|| String::from("invalid reserved autonomy policy flag bit"))?;
        let count = cur.u32()? as usize;
        if count > MAX_DEV_RECEIPTS {
            return Err(err_receipt_count_exceeded(count));
        }
        self.generation = generation;
        self.next_receipt_id = next_receipt_id;
        self.chain_anchor_id = chain_anchor_id;
        self.chain_anchor_hash = chain_anchor_hash;
        self.policy = policy;
        self.receipts.truncate(count);
        if self.receipts.capacity() < count {
            self.receipts.reserve(count - self.receipts.len());
        }
        for idx in 0..count {
            let id = cur.u64()?;
            let timestamp_ns = cur.u64()?;
            let op = DevOp::from_u8(cur.u8()?)
                .ok_or_else(|| String::from("invalid DevOp discriminant in ledger"))?;
            let caller = DevCaller::from_u8(cur.u8()?)
                .ok_or_else(|| String::from("invalid DevCaller discriminant in ledger"))?;
            let ok = cur.bool()?;
            let policy_denied = cur.bool()?;
            let input_sha256 = cur.opt_hash32()?;
            let artifact_sha256 = cur.opt_hash32()?;
            let parent_receipt_id = match cur.u8()? {
                0 => None,
                1 => Some(cur.u64()?),
                _ => return Err(String::from("invalid parent_receipt_id tag")),
            };
            let subject_slice = cur.str_slice(MAX_RECEIPT_SUBJECT_BYTES)?;
            let detail_slice = cur.str_slice(MAX_RECEIPT_DETAIL_BYTES)?;
            let prev_hash = cur.hash32()?;
            let entry_hash = cur.hash32()?;
            if let Some(slot) = self.receipts.get_mut(idx) {
                slot.id = id;
                slot.timestamp_ns = timestamp_ns;
                slot.op = op;
                slot.caller = caller;
                slot.ok = ok;
                slot.policy_denied = policy_denied;
                slot.subject.clear();
                slot.subject.push_str(subject_slice);
                slot.input_sha256 = input_sha256;
                slot.artifact_sha256 = artifact_sha256;
                slot.parent_receipt_id = parent_receipt_id;
                slot.detail.clear();
                slot.detail.push_str(detail_slice);
                slot.prev_hash = prev_hash;
                slot.entry_hash = entry_hash;
            } else {
                self.receipts.push(DevReceipt {
                    id,
                    timestamp_ns,
                    op,
                    caller,
                    ok,
                    policy_denied,
                    subject: String::from(subject_slice),
                    input_sha256,
                    artifact_sha256,
                    parent_receipt_id,
                    detail: String::from(detail_slice),
                    prev_hash,
                    entry_hash,
                });
            }
        }
        if cur.remaining() != 0 {
            return Err(String::from("trailing bytes in dev ledger envelope"));
        }
        if verify_integrity {
            self.verify_chain()
        } else {
            Ok(())
        }
    }

    fn matches_with_generation(&self, other: &Self, expected_gen: u64) -> bool {
        self.generation == expected_gen
            && self.next_receipt_id == other.next_receipt_id
            && self.chain_anchor_id == other.chain_anchor_id
            && self.chain_anchor_hash == other.chain_anchor_hash
            && self.policy == other.policy
            && self.receipts == other.receipts
    }

    /// Validates a `CRNDEV01` binary envelope (length, CRC32, magic, version, policy bits,
    /// UTF-8 bounds, and complete SHA-256 hash chain) without allocating any heap buffers,
    /// returning `(generation, receipt_count)`.
    pub fn verify_encoded_bytes(raw: &[u8]) -> Result<(u64, usize), String> {
        if raw.len() < 8 + 4 + 8 + 8 + 8 + 32 + 4 + 8 + 4 + 4 || raw.len() > MAX_DEV_STORE_BYTES {
            return Err(String::from("dev ledger blob length out of bounds"));
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(String::from("dev ledger CRC32 mismatch"));
        }
        let mut cur = Cursor::new(body);
        if cur.take(8)? != DEV_STORE_MAGIC {
            return Err(String::from("dev ledger magic mismatch"));
        }
        let version = cur.u32()?;
        if version != DEV_STORE_VERSION {
            return Err(err_unsupported_version(version));
        }
        let generation = cur.u64()?;
        let next_receipt_id = cur.u64()?;
        let chain_anchor_id = cur.u64()?;
        let chain_anchor_hash = cur.hash32()?;
        let policy_bits = cur.u8()?;
        let pad = cur.take(3)?;
        if pad != [0, 0, 0] {
            return Err(String::from("non-zero reserved policy padding bytes"));
        }
        let policy_rev = cur.u64()?;
        let _policy = AutonomyPolicy::from_bits(policy_bits, policy_rev)
            .ok_or_else(|| String::from("invalid reserved autonomy policy flag bit"))?;
        let count = cur.u32()? as usize;
        if count > MAX_DEV_RECEIPTS {
            return Err(err_receipt_count_exceeded(count));
        }
        if next_receipt_id == 0 {
            return Err(String::from("dev ledger next_receipt_id cannot be zero"));
        }
        if chain_anchor_id == 0 && chain_anchor_hash != [0; 32] {
            return Err(String::from(
                "dev ledger anchor hash must be zero when chain_anchor_id is zero",
            ));
        }
        let mut expected_prev = chain_anchor_hash;
        let mut expected_id = chain_anchor_id
            .checked_add(1)
            .ok_or_else(|| String::from("dev ledger chain_anchor_id overflow"))?;
        for _ in 0..count {
            let id = cur.u64()?;
            let timestamp_ns = cur.u64()?;
            let op = DevOp::from_u8(cur.u8()?)
                .ok_or_else(|| String::from("invalid DevOp discriminant in ledger"))?;
            let caller = DevCaller::from_u8(cur.u8()?)
                .ok_or_else(|| String::from("invalid DevCaller discriminant in ledger"))?;
            let ok = cur.bool()?;
            let policy_denied = cur.bool()?;
            let input_sha256 = cur.opt_hash32()?;
            let artifact_sha256 = cur.opt_hash32()?;
            let parent_receipt_id = match cur.u8()? {
                0 => None,
                1 => Some(cur.u64()?),
                _ => return Err(String::from("invalid parent_receipt_id tag")),
            };
            let subject_slice = cur.str_slice(MAX_RECEIPT_SUBJECT_BYTES)?;
            let detail_slice = cur.str_slice(MAX_RECEIPT_DETAIL_BYTES)?;
            let prev_hash = cur.hash32()?;
            let entry_hash = cur.hash32()?;
            if id != expected_id {
                return Err(err_receipt_id_gap(id, expected_id));
            }
            if prev_hash != expected_prev {
                return Err(err_receipt_id_tag(id, " prev_hash chain break"));
            }
            let computed = compute_receipt_hash_fields(&ReceiptHashFields {
                id,
                timestamp_ns,
                op: op as u8,
                caller: caller as u8,
                ok,
                policy_denied,
                prev_hash,
                input_sha256,
                artifact_sha256,
                parent_receipt_id,
                subject: subject_slice.as_bytes(),
                detail: detail_slice.as_bytes(),
            });
            if entry_hash != computed {
                return Err(err_receipt_id_tag(id, " entry_hash mismatch"));
            }
            expected_prev = entry_hash;
            expected_id = id
                .checked_add(1)
                .ok_or_else(|| String::from("dev receipt id overflow"))?;
        }
        if cur.remaining() != 0 {
            return Err(String::from("trailing bytes in dev ledger envelope"));
        }
        if expected_id != next_receipt_id {
            return Err(err_next_receipt_id_mismatch(next_receipt_id, expected_id));
        }
        Ok((generation, count))
    }

    /// Decodes and verifies a `CRNDEV01` binary envelope (magic, version, CRC32, AND full SHA-256 chain).
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        let mut ledger = Self::new();
        ledger.decode_into(raw)?;
        Ok(ledger)
    }

    /// Appends deterministic compact status JSON for this ledger directly into `out` without
    /// clearing `out`.
    pub fn append_status_json_into(&self, out: &mut String) {
        let head_hash = self.chain_head_hash();
        out.push_str("{\"generation\":");
        crate::notices::push_u64_dec(out, self.generation);
        out.push_str(",\"next_receipt_id\":");
        crate::notices::push_u64_dec(out, self.next_receipt_id);
        out.push_str(",\"chain_anchor_id\":");
        crate::notices::push_u64_dec(out, self.chain_anchor_id);
        out.push_str(",\"chain_anchor_hash\":\"");
        crate::tool_json_hotpath::write_hex32_lower_into(out, &self.chain_anchor_hash);
        out.push_str("\",\"chain_head_hash\":\"");
        crate::tool_json_hotpath::write_hex32_lower_into(out, &head_hash);
        out.push_str("\",\"receipts_len\":");
        crate::notices::push_u64_dec(out, self.receipts.len() as u64);
        out.push_str(",\"receipts_capacity\":");
        crate::notices::push_u64_dec(out, MAX_DEV_RECEIPTS as u64);
        out.push_str(",\"policy\":");
        crate::tool_json_hotpath::write_autonomy_policy_json_into(out, self.policy);
        out.push_str(",\"last_receipt\":");
        match self.receipts.last() {
            None => out.push_str("null"),
            Some(r) => crate::tool_json_hotpath::write_dev_receipt_json_into(out, r),
        }
        out.push('}');
    }

    /// Appends deterministic compact status JSON for this ledger directly into `out`.
    pub fn write_status_json_into(&self, out: &mut String) {
        self.append_status_json_into(out);
    }

    /// Formats deterministic compact status JSON for this ledger.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(512);
        self.write_status_json_into(&mut out);
        out
    }
}

impl DevReceipt {
    /// Appends compact JSON representation of this receipt directly into `out` without clearing
    /// `out`.
    pub fn append_json_into(&self, out: &mut String) {
        crate::tool_json_hotpath::write_dev_receipt_json_into(out, self);
    }

    /// Appends compact JSON representation of this receipt directly into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        self.append_json_into(out);
    }

    /// Formats this receipt as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(384);
        self.write_json_into(&mut out);
        out
    }
}

fn write_opt_hash(out: &mut Vec<u8>, h: Option<[u8; 32]>) {
    match h {
        Some(bytes) => {
            out.push(1);
            out.extend_from_slice(&bytes);
        }
        None => out.push(0),
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| String::from("truncated dev ledger"))?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(String::from("invalid boolean byte in dev ledger")),
        }
    }

    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn hash32(&mut self) -> Result<[u8; 32], String> {
        Ok(self.take(32)?.try_into().unwrap())
    }

    fn opt_hash32(&mut self) -> Result<Option<[u8; 32]>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.hash32()?)),
            _ => Err(String::from("invalid optional hash tag in dev ledger")),
        }
    }

    fn str_slice(&mut self, max_len: usize) -> Result<&'a str, String> {
        let len = usize::from(self.u16()?);
        if len > max_len {
            let mut s = String::with_capacity(48);
            s.push_str("dev ledger string len ");
            crate::notices::push_u64_dec(&mut s, len as u64);
            s.push_str(" > ");
            crate::notices::push_u64_dec(&mut s, max_len as u64);
            return Err(s);
        }
        let bytes = self.take(len)?;
        core::str::from_utf8(bytes).map_err(|_| String::from("non-UTF-8 string in dev ledger"))
    }
}

/// Abstract ESP storage backend for crash-safe two-bank persistence of [`DevLedger`].
pub trait DevStoreIo {
    fn read_bank(&self, name: &str) -> Result<Option<Vec<u8>>, String>;
    fn write_bank(&self, name: &str, data: &[u8]) -> Result<(), String>;
}

/// Outcome of restoring [`DevLedger`] from the two-bank ESP store.
#[derive(Clone, Debug)]
pub struct RestoredDevLedger {
    pub ledger: DevLedger,
    pub active_bank: Option<usize>,
    pub unreadable_banks: usize,
    pub corrupt_banks: usize,
    pub warnings: Vec<String>,
}

impl RestoredDevLedger {
    /// Returns `true` when boot recovery must suspend policy/dev mutations fail-closed:
    /// - Any bank had an unresolved I/O read error (e.g., gen-1 grant readable while gen-2
    ///   revocation bank failed to read).
    /// - No valid bank was found, yet at least one bank existed and was corrupt (never silently
    ///   reset an existing corrupted store to default policy).
    ///
    /// Fresh empty media (`active_bank == None, unreadable == 0, corrupt == 0`) and one valid
    /// bank alongside a single torn/corrupt bank (`active_bank == Some(_), unreadable == 0`)
    /// remain healthy.
    pub const fn should_suspend_store(&self) -> bool {
        self.unreadable_banks > 0 || (self.active_bank.is_none() && self.corrupt_banks > 0)
    }
}

/// Failure classification returned by [`commit_ledger_to`] so callers distinguish clean aborts
/// (media verified still at prior generation) from ambiguous outcomes (store must be marked
/// unavailable until reconciled/rebooted).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DevPersistError {
    /// Preflight or write failed without committing a newer generation; prior bank verified intact.
    AbortedClean(String),
    /// Media state after write could not be verified as either committed or cleanly aborted.
    Ambiguous(String),
}

impl DevPersistError {
    pub fn message(&self) -> &str {
        match self {
            Self::AbortedClean(m) | Self::Ambiguous(m) => m.as_str(),
        }
    }
}

/// Validates two borrowed `CRNDEV01` bank slices with zero intermediate `DevLedger` allocation,
/// decoding only the highest-generation valid bank into caller-owned `out`.
///
/// Returns `(active_bank, corrupt_banks)`.
pub fn restore_ledger_from_slices_into(
    bank0: Option<&[u8]>,
    bank1: Option<&[u8]>,
    out: &mut DevLedger,
) -> (Option<usize>, usize) {
    let banks = [bank0, bank1];
    let mut best: Option<(usize, u64, &[u8])> = None;
    let mut corrupt_banks = 0usize;
    for (bank, slot) in banks.into_iter().enumerate() {
        let Some(raw) = slot else { continue };
        match DevLedger::verify_encoded_bytes(raw) {
            Ok((gen_id, _)) => {
                if best.is_none_or(|(_, cur_gen, _)| gen_id > cur_gen) {
                    best = Some((bank, gen_id, raw));
                }
            }
            Err(_) => {
                corrupt_banks += 1;
            }
        }
    }
    if let Some((bank, _, raw)) = best
        && out.decode_verified_into(raw).is_ok()
    {
        return (Some(bank), corrupt_banks);
    }
    out.generation = 0;
    out.next_receipt_id = 1;
    out.chain_anchor_id = 0;
    out.chain_anchor_hash = [0u8; 32];
    out.receipts.clear();
    (None, corrupt_banks)
}

/// Loads both `CRANDEV0.DAT` and `CRANDEV1.DAT`, verifies CRC32 + SHA-256 hash chains, and
/// returns the highest-generation valid bank (falling back safely if one bank was torn by power loss).
pub fn restore_ledger_from<IO: DevStoreIo>(io: &IO) -> RestoredDevLedger {
    let mut best: Option<(usize, u64, Vec<u8>)> = None;
    let mut unreadable_banks = 0usize;
    let mut corrupt_banks = 0usize;
    let mut warnings = Vec::new();
    for (bank, name) in DEV_STORE_BANKS.iter().enumerate() {
        match io.read_bank(name) {
            Ok(Some(raw)) => match DevLedger::verify_encoded_bytes(&raw) {
                Ok((gen_id, _)) => {
                    if best
                        .as_ref()
                        .is_none_or(|(_, cur_gen, _)| gen_id > *cur_gen)
                    {
                        best = Some((bank, gen_id, raw));
                    }
                }
                Err(err) => {
                    corrupt_banks += 1;
                    warnings.push(err_bank_warning(bank, name, ") invalid: ", &err));
                }
            },
            Ok(None) => {}
            Err(err) => {
                unreadable_banks += 1;
                warnings.push(err_bank_warning(bank, name, ") read failed: ", &err));
            }
        }
    }
    match best {
        Some((bank, _, raw)) => {
            let mut ledger = DevLedger::new();
            match ledger.decode_verified_into(&raw) {
                Ok(()) => RestoredDevLedger {
                    ledger,
                    active_bank: Some(bank),
                    unreadable_banks,
                    corrupt_banks,
                    warnings,
                },
                Err(err) => {
                    corrupt_banks += 1;
                    warnings.push(err_bank_warning(
                        bank,
                        DEV_STORE_BANKS[bank],
                        ") invalid: ",
                        &err,
                    ));
                    RestoredDevLedger {
                        ledger: DevLedger::new(),
                        active_bank: None,
                        unreadable_banks,
                        corrupt_banks,
                        warnings,
                    }
                }
            }
        }
        None => RestoredDevLedger {
            ledger: DevLedger::new(),
            active_bank: None,
            unreadable_banks,
            corrupt_banks,
            warnings,
        },
    }
}

struct DevReconcileCtx<'a> {
    target_bank: usize,
    active_bank: Option<usize>,
    expected_prev_gen: u64,
    staged: &'a DevLedger,
    expected_next_gen: u64,
    expected_encoded: &'a [u8],
}

// Reconciles an uncertain write or readback on `target_bank` by re-reading validated banks.
// - Exact match of `staged` with `expected_next_gen` on `target_bank` -> committed (`Ok`).
// - Confirmed prior generation intact without any newer valid generation -> `AbortedClean`.
// - Otherwise (unreadable banks or unexpected newer generation) -> `Ambiguous`.
fn reconcile_after_write<IO: DevStoreIo>(
    io: &IO,
    ctx: &DevReconcileCtx<'_>,
    cause: String,
) -> Result<(usize, u64), DevPersistError> {
    let target_bank = ctx.target_bank;
    let active_bank = ctx.active_bank;
    let expected_prev_gen = ctx.expected_prev_gen;
    let expected_next_gen = ctx.expected_next_gen;
    let target_name = DEV_STORE_BANKS[target_bank];
    let target_read = io.read_bank(target_name);
    if let Ok(Some(bytes)) = &target_read {
        if bytes.as_slice() == ctx.expected_encoded {
            return Ok((target_bank, expected_next_gen));
        }
        if let Ok(parsed) = DevLedger::decode(bytes) {
            if parsed.matches_with_generation(ctx.staged, expected_next_gen) {
                return Ok((target_bank, expected_next_gen));
            }
            if parsed.generation > expected_prev_gen {
                let mut s = String::with_capacity(cause.len() + 80);
                s.push_str(&cause);
                s.push_str("; reconciliation found unexpected bank ");
                crate::notices::push_u64_dec(&mut s, target_bank as u64);
                s.push_str(" generation ");
                crate::notices::push_u64_dec(&mut s, parsed.generation);
                s.push_str(" != ");
                crate::notices::push_u64_dec(&mut s, expected_next_gen);
                return Err(DevPersistError::Ambiguous(s));
            }
        }
    }
    // Check whether target_bank could be read cleanly (absent, corrupt/torn, or <= expected_prev_gen).
    let target_cleanly_not_committed = match target_read {
        Ok(None) => true,
        Ok(Some(bytes)) => match DevLedger::verify_encoded_bytes(&bytes) {
            Err(_) => true,
            Ok((bank_gen, _)) => bank_gen <= expected_prev_gen,
        },
        Err(_) => false,
    };
    if !target_cleanly_not_committed {
        let mut s = String::with_capacity(cause.len() + 64);
        s.push_str(&cause);
        s.push_str("; reconciliation could not verify target bank ");
        crate::notices::push_u64_dec(&mut s, target_bank as u64);
        return Err(DevPersistError::Ambiguous(s));
    }
    // Verify the prior committed bank (if any) is still intact at expected_prev_gen.
    match active_bank {
        Some(prev_bank) => {
            let prev_name = DEV_STORE_BANKS[prev_bank];
            match io.read_bank(prev_name) {
                Ok(Some(bytes)) => match DevLedger::verify_encoded_bytes(&bytes) {
                    Ok((bank_gen, _)) if bank_gen == expected_prev_gen => {
                        Err(DevPersistError::AbortedClean(cause))
                    }
                    Ok((bank_gen, _)) => {
                        let mut s = String::with_capacity(cause.len() + 80);
                        s.push_str(&cause);
                        s.push_str("; prior bank ");
                        crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                        s.push_str(" generation ");
                        crate::notices::push_u64_dec(&mut s, bank_gen);
                        s.push_str(" != expected ");
                        crate::notices::push_u64_dec(&mut s, expected_prev_gen);
                        Err(DevPersistError::Ambiguous(s))
                    }
                    Err(e) => Err(DevPersistError::Ambiguous(err_reconcile_bank(
                        &cause,
                        "; prior bank ",
                        prev_bank,
                        " no longer valid: ",
                        &e,
                    ))),
                },
                Ok(None) => Err(DevPersistError::Ambiguous(err_reconcile_bank(
                    &cause,
                    "; prior bank ",
                    prev_bank,
                    " missing during reconciliation",
                    "",
                ))),
                Err(e) => Err(DevPersistError::Ambiguous(err_reconcile_bank(
                    &cause,
                    "; prior bank ",
                    prev_bank,
                    " unreadable during reconciliation: ",
                    &e,
                ))),
            }
        }
        None => {
            // No prior bank existed; verify the inactive bank wasn't mysteriously populated newer.
            let other_bank = 1 - target_bank;
            match io.read_bank(DEV_STORE_BANKS[other_bank]) {
                Ok(None) => Err(DevPersistError::AbortedClean(cause)),
                Ok(Some(bytes)) => match DevLedger::verify_encoded_bytes(&bytes) {
                    Err(_) => Err(DevPersistError::AbortedClean(cause)),
                    Ok((bank_gen, _)) if bank_gen <= expected_prev_gen => {
                        Err(DevPersistError::AbortedClean(cause))
                    }
                    Ok((bank_gen, _)) => {
                        let mut s = String::with_capacity(cause.len() + 72);
                        s.push_str(&cause);
                        s.push_str("; sibling bank ");
                        crate::notices::push_u64_dec(&mut s, other_bank as u64);
                        s.push_str(" holds unexpected generation ");
                        crate::notices::push_u64_dec(&mut s, bank_gen);
                        Err(DevPersistError::Ambiguous(s))
                    }
                },
                Err(e) => Err(DevPersistError::Ambiguous(err_reconcile_bank(
                    &cause,
                    "; sibling bank ",
                    other_bank,
                    " unreadable during reconciliation: ",
                    &e,
                ))),
            }
        }
    }
}

/// Crash-safely commits a staged `ledger` to the inactive bank (`1 - active_bank`) without
/// exposing unverified state in memory or cloning the entire receipt vector.
pub fn commit_ledger_to<IO: DevStoreIo>(
    io: &IO,
    staged: &DevLedger,
    expected_prev_gen: u64,
    active_bank: Option<usize>,
) -> Result<(usize, u64), DevPersistError> {
    let mut scratch = Vec::with_capacity(staged.encoded_byte_len());
    commit_ledger_into(io, staged, expected_prev_gen, active_bank, &mut scratch)
}

/// Zero-scratch-allocation variant of [`commit_ledger_to`] reusing `encoded_buf`.
pub fn commit_ledger_into<IO: DevStoreIo>(
    io: &IO,
    staged: &DevLedger,
    expected_prev_gen: u64,
    active_bank: Option<usize>,
    encoded_buf: &mut Vec<u8>,
) -> Result<(usize, u64), DevPersistError> {
    let target_bank = match active_bank {
        Some(cur) => 1 - cur,
        None => 0,
    };
    let target_name = DEV_STORE_BANKS[target_bank];
    // Preflight destination bank with zero heap allocations: fail closed cleanly BEFORE writing
    // if unreadable or newer.
    match io.read_bank(target_name) {
        Ok(Some(existing)) => {
            if let Ok((existing_gen, _)) = DevLedger::verify_encoded_bytes(&existing)
                && existing_gen > expected_prev_gen
            {
                let mut s = String::with_capacity(80);
                s.push_str("destination bank ");
                crate::notices::push_u64_dec(&mut s, target_bank as u64);
                s.push_str(" holds newer generation ");
                crate::notices::push_u64_dec(&mut s, existing_gen);
                s.push_str(" > ");
                crate::notices::push_u64_dec(&mut s, expected_prev_gen);
                return Err(DevPersistError::AbortedClean(s));
            }
        }
        Ok(None) => {}
        Err(err) => {
            let mut s = String::with_capacity(56 + err.len());
            s.push_str("destination bank ");
            crate::notices::push_u64_dec(&mut s, target_bank as u64);
            s.push_str(" preflight read failed: ");
            s.push_str(&err);
            return Err(DevPersistError::AbortedClean(s));
        }
    }

    let next_gen = expected_prev_gen.checked_add(1).ok_or_else(|| {
        DevPersistError::AbortedClean(String::from("dev ledger generation overflow"))
    })?;
    staged
        .encode_with_generation_into(next_gen, encoded_buf)
        .map_err(DevPersistError::AbortedClean)?;

    let ctx = DevReconcileCtx {
        target_bank,
        active_bank,
        expected_prev_gen,
        staged,
        expected_next_gen: next_gen,
        expected_encoded: encoded_buf,
    };

    if let Err(write_err) = io.write_bank(target_name, encoded_buf) {
        let mut cause = String::with_capacity(24 + target_name.len() + write_err.len());
        cause.push_str("write to ");
        cause.push_str(target_name);
        cause.push_str(" failed: ");
        cause.push_str(&write_err);
        return reconcile_after_write(io, &ctx, cause);
    }

    match io.read_bank(target_name) {
        Ok(Some(read_back)) if read_back == *encoded_buf => Ok((target_bank, next_gen)),
        Ok(Some(_)) => {
            let mut cause = String::with_capacity(40 + target_name.len());
            cause.push_str("destination bank ");
            cause.push_str(target_name);
            cause.push_str(" readback mismatch");
            reconcile_after_write(io, &ctx, cause)
        }
        Ok(None) => {
            let mut cause = String::with_capacity(44 + target_name.len());
            cause.push_str("destination bank ");
            cause.push_str(target_name);
            cause.push_str(" missing on readback");
            reconcile_after_write(io, &ctx, cause)
        }
        Err(read_err) => {
            let mut cause = String::with_capacity(40 + target_name.len() + read_err.len());
            cause.push_str("destination bank ");
            cause.push_str(target_name);
            cause.push_str(" readback failed: ");
            cause.push_str(&read_err);
            reconcile_after_write(io, &ctx, cause)
        }
    }
}

/// Convenience wrapper over [`commit_ledger_to`] that updates `ledger.generation` and `active_bank`
/// only after durable commit succeeds (or is reconciled as committed).
pub fn persist_ledger_to<IO: DevStoreIo>(
    io: &IO,
    ledger: &mut DevLedger,
    active_bank: &mut Option<usize>,
) -> Result<usize, DevPersistError> {
    let (bank, new_gen) = commit_ledger_to(io, ledger, ledger.generation, *active_bank)?;
    ledger.generation = new_gen;
    *active_bank = Some(bank);
    Ok(bank)
}

/// Selects the authoritative published ELF artifact (and computes its SHA-256) from `Builds`
/// after `publish_with_backend`. Text/log-only outputs dropped by `publish_with_backend` fail
/// closed instead of fabricating a build artifact.
pub fn select_published_artifact<'a>(
    builds: &'a crate::builder::Builds,
    build_id: u64,
    kernel_output: Option<&str>,
) -> Result<(&'a str, [u8; 32]), &'static str> {
    let (name, bytes) = builds.select(Some(build_id), kernel_output, kernel_output.is_some())?;
    if !bytes.starts_with(b"\x7fELF") {
        return Err("published artifact is not an ELF binary");
    }
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    Ok((name.as_str(), digest))
}

/// Formats a 32-byte digest into a fixed 64-byte ASCII hex array with zero heap allocations.
pub const fn hex_encode_32_to_array(bytes: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    let mut i = 0usize;
    while i < 32 {
        let b = bytes[i];
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0F) as usize];
        i += 1;
    }
    out
}

/// Appends a 32-byte digest as 64 lowercase ASCII hex characters into `out` without clearing `out`.
pub fn append_hex_32_into(bytes: &[u8; 32], out: &mut String) {
    let arr = hex_encode_32_to_array(bytes);
    out.push_str(core::str::from_utf8(&arr).unwrap());
}

/// Clears `out` and formats a 32-byte digest into `out`, reusing its existing allocation.
pub fn hex_encode_32_into(bytes: &[u8; 32], out: &mut String) {
    out.clear();
    append_hex_32_into(bytes, out);
}

#[cold]
#[inline(never)]
fn err_receipt_id_gap(id: u64, expected_id: u64) -> String {
    let mut s = String::with_capacity(80);
    s.push_str("dev receipt id=");
    crate::notices::push_u64_dec(&mut s, id);
    s.push_str(" violates strict consecutive chain (expected ");
    crate::notices::push_u64_dec(&mut s, expected_id);
    s.push(')');
    s
}

#[cold]
#[inline(never)]
fn err_receipt_id_tag(id: u64, suffix: &str) -> String {
    let mut s = String::with_capacity(32 + suffix.len());
    s.push_str("dev receipt id=");
    crate::notices::push_u64_dec(&mut s, id);
    s.push_str(suffix);
    s
}

#[cold]
#[inline(never)]
fn err_next_receipt_id_mismatch(next_receipt_id: u64, expected_id: u64) -> String {
    let mut s = String::with_capacity(80);
    s.push_str("dev ledger next_receipt_id=");
    crate::notices::push_u64_dec(&mut s, next_receipt_id);
    s.push_str(" does not match chain end ");
    crate::notices::push_u64_dec(&mut s, expected_id);
    s
}

#[cold]
#[inline(never)]
fn err_encoded_len_exceeded(exact_len: usize) -> String {
    let mut s = String::with_capacity(64);
    s.push_str("encoded dev ledger (");
    crate::notices::push_u64_dec(&mut s, exact_len as u64);
    s.push_str(" B) exceeds ");
    crate::notices::push_u64_dec(&mut s, MAX_DEV_STORE_BYTES as u64);
    s.push_str(" B limit");
    s
}

#[cold]
#[inline(never)]
fn err_unsupported_version(version: u32) -> String {
    let mut s = String::with_capacity(48);
    s.push_str("unsupported dev ledger version ");
    crate::notices::push_u64_dec(&mut s, u64::from(version));
    s
}

#[cold]
#[inline(never)]
fn err_receipt_count_exceeded(count: usize) -> String {
    let mut s = String::with_capacity(56);
    s.push_str("dev receipt count ");
    crate::notices::push_u64_dec(&mut s, count as u64);
    s.push_str(" exceeds ");
    crate::notices::push_u64_dec(&mut s, MAX_DEV_RECEIPTS as u64);
    s
}

#[cold]
#[inline(never)]
fn err_bank_warning(bank: usize, name: &str, mid: &str, err: &str) -> String {
    let mut s = String::with_capacity(16 + name.len() + mid.len() + err.len());
    s.push_str("bank ");
    crate::notices::push_u64_dec(&mut s, bank as u64);
    s.push_str(" (");
    s.push_str(name);
    s.push_str(mid);
    s.push_str(err);
    s
}

#[cold]
#[inline(never)]
fn err_reconcile_bank(
    cause: &str,
    bank_label: &str,
    bank: usize,
    suffix: &str,
    err: &str,
) -> String {
    let mut s =
        String::with_capacity(cause.len() + bank_label.len() + 16 + suffix.len() + err.len());
    s.push_str(cause);
    s.push_str(bank_label);
    crate::notices::push_u64_dec(&mut s, bank as u64);
    s.push_str(suffix);
    s.push_str(err);
    s
}

/// Formats a 32-byte digest as lowercase hex.
pub fn hex_encode_32(bytes: &[u8; 32]) -> String {
    let arr = hex_encode_32_to_array(bytes);
    String::from(core::str::from_utf8(&arr).unwrap())
}

/// Decodes a 64-character hex string into a 32-byte SHA-256 digest.
pub fn hex_decode_32(s: &str) -> Result<[u8; 32], &'static str> {
    let raw = s.trim().as_bytes();
    if raw.len() != 64 {
        return Err("expected 64-character hex SHA-256 digest");
    }
    let mut out = [0u8; 32];
    for (i, pair) in raw.as_chunks::<2>().0.iter().enumerate() {
        let hi = hex_nibble(pair[0]).ok_or("invalid hex character in SHA-256 digest")?;
        let lo = hex_nibble(pair[1]).ok_or("invalid hex character in SHA-256 digest")?;
        out[i] = (hi << 4) | lo;
    }
    Ok(out)
}

pub(crate) fn escape_json_control_space_into(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x20 || b == b'"' || b == b'\\' || b == 0x7F {
            if i > start {
                out.push_str(&s[start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => out.push(' '),
            }
            start = i + 1;
            i += 1;
        } else if b >= 0x80 {
            let ch = s[i..].chars().next().unwrap();
            let ch_len = ch.len_utf8();
            if ch.is_control() {
                if i > start {
                    out.push_str(&s[start..i]);
                }
                out.push(' ');
                start = i + ch_len;
            }
            i += ch_len;
        } else {
            i += 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
