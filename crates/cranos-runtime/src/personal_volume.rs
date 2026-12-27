#![forbid(unsafe_code)]
//! Separate personal-data volume routing, strict private per-namespace isolation, and atomic
//! per-namespace + whole-volume quota enforcement with crash-safe reboot persistence (`#7`).
//!
//! Pure `#![no_std]` + `alloc` with zero `unsafe`. Guarantees:
//! - Personal data NEVER falls back to the boot EFI System Partition (`/esp*`).
//! - Each private namespace is strictly isolated behind a kernel-minted [`NamespaceHandle`]
//!   capability token; cross-namespace reads, writes, lists, renames, deletes, and path-traversal
//!   attempts fail closed with zero disk mutations.
//! - Per-namespace byte quotas, per-namespace file-count limits, whole-volume byte quotas, and
//!   physical free-space headroom are preflighted atomically before any backend write so quota
//!   exhaustion never truncates or corrupts existing committed files and never starves sibling
//!   namespaces.

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::capture_storage::{DATA_VOLUME_HEADROOM_BYTES, WritableVolumeInfo};
use crate::notices::push_u64_dec;
use crate::vram_layout::push_json_escaped;

/// Root directory name for personal namespaces on a dedicated writable personal volume.
pub const PERSONAL_DIR_NAME: &str = "Personal";

/// Relative subdirectory containing one isolated directory per private namespace.
pub const NAMESPACES_SUBDIR: &str = "Personal/ns";

/// Relative path of the SHA-256 verified quota & namespace manifest on the personal volume.
pub const QUOTA_MANIFEST_REL: &str = "Personal/QUOTA.CFG";

/// Relative path of the crash-safe backup quota manifest written before updating `QUOTA.CFG`.
pub const QUOTA_BACKUP_REL: &str = "Personal/QUOTA.BAK";

/// Relative path of persisted `/ram/` user state when a dedicated personal volume is mounted.
pub const PERSONAL_STATE_REL: &str = "Personal/CRANOS.DAT";

/// Maximum concurrent private namespaces tracked on one personal volume.
pub const MAX_NAMESPACES: usize = 64;

/// Maximum length in bytes of a private namespace identifier.
pub const MAX_NAMESPACE_LEN: usize = 32;

/// Maximum length in bytes of a relative file path inside a private namespace.
pub const MAX_REL_PATH_LEN: usize = 160;

/// Maximum path segment length inside a private namespace.
pub const MAX_SEGMENT_LEN: usize = 64;

/// Maximum directory nesting depth inside a private namespace.
pub const MAX_PATH_DEPTH: usize = 8;

/// Maximum allowed size of a single file written through the personal-volume store (32 MiB).
pub const MAX_SINGLE_PERSONAL_FILE_BYTES: usize = 32 * 1024 * 1024;

/// Default per-namespace byte quota when none is specified explicitly (16 MiB).
pub const DEFAULT_NAMESPACE_QUOTA_BYTES: u64 = 16 * 1024 * 1024;

/// Default per-namespace file count limit when none is specified explicitly.
pub const DEFAULT_NAMESPACE_MAX_FILES: usize = 256;

/// Default whole-volume personal quota across all private namespaces (128 MiB).
pub const DEFAULT_VOLUME_QUOTA_BYTES: u64 = 128 * 1024 * 1024;

/// Default physical free-space headroom reserved on the personal volume (8 MiB).
pub const DEFAULT_VOLUME_RESERVE_BYTES: u64 = DATA_VOLUME_HEADROOM_BYTES;

const MANIFEST_MAGIC: &str = "CRPV001";
const MANIFEST_MAX_BYTES: usize = 64 * 1024;

/// Structured error returned by personal-volume routing, isolation, and quota checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PersonalVolumeError {
    /// No dedicated non-ESP personal volume is mounted (boot ESP fallback is strictly forbidden).
    NoSeparatePersonalVolume,
    /// Namespace identifier violates strict ASCII lowercase / reserved-name rules.
    InvalidNamespace,
    /// Relative path is empty, absolute, contains traversal (`..`), escapes, or invalid bytes.
    InvalidPath,
    /// Capability handle does not belong to the requested volume, namespace, or active generation.
    CrossNamespaceDenied,
    /// Write exceeds this namespace's configured byte quota (existing files untouched).
    NamespaceQuotaExceeded {
        namespace: String,
        used_bytes: u64,
        quota_bytes: u64,
        requested_bytes: u64,
        existing_file_bytes: u64,
    },
    /// Creating a new file exceeds this namespace's file-count quota.
    NamespaceFileLimitExceeded {
        namespace: String,
        used_files: usize,
        max_files: usize,
    },
    /// Write exceeds the whole-volume personal quota or underlying physical headroom reserve.
    VolumeQuotaExceeded {
        volume_used_bytes: u64,
        volume_quota_bytes: u64,
        requested_delta_bytes: u64,
        volume_free_bytes: u64,
    },
    /// Maximum namespace table capacity reached.
    TooManyNamespaces,
    /// Target namespace has not been provisioned.
    NamespaceNotFound,
    /// Target file does not exist inside the caller's namespace.
    FileNotFound,
    /// Destination file already exists (for non-overwriting rename).
    AlreadyExists,
    /// Requested quota configuration is invalid (e.g. zero or exceeds maximum limits).
    InvalidQuota,
    /// Persisted `QUOTA.CFG` and `QUOTA.BAK` both failed integrity verification.
    CorruptMetadata,
    /// Underlying storage backend reported a read/write/flush error.
    IoError(&'static str),
}

impl PersonalVolumeError {
    /// Machine-readable snake_case error code for JSON API replies and audit logs.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::NoSeparatePersonalVolume => "no_personal_volume",
            Self::InvalidNamespace => "invalid_namespace",
            Self::InvalidPath => "invalid_path",
            Self::CrossNamespaceDenied => "cross_namespace_denied",
            Self::NamespaceQuotaExceeded { .. } => "namespace_quota_exceeded",
            Self::NamespaceFileLimitExceeded { .. } => "namespace_file_limit_exceeded",
            Self::VolumeQuotaExceeded { .. } => "volume_quota_exceeded",
            Self::TooManyNamespaces => "too_many_namespaces",
            Self::NamespaceNotFound => "namespace_not_found",
            Self::FileNotFound => "file_not_found",
            Self::AlreadyExists => "already_exists",
            Self::InvalidQuota => "invalid_quota",
            Self::CorruptMetadata => "corrupt_metadata",
            Self::IoError(_) => "io_error",
        }
    }

    /// HTTP status line suitable for kernel control endpoints.
    pub const fn http_status(&self) -> &'static str {
        match self {
            Self::NoSeparatePersonalVolume => "503 Service Unavailable",
            Self::InvalidNamespace | Self::InvalidPath | Self::InvalidQuota => "400 Bad Request",
            Self::CrossNamespaceDenied => "403 Forbidden",
            Self::NamespaceNotFound | Self::FileNotFound => "404 Not Found",
            Self::AlreadyExists => "409 Conflict",
            Self::NamespaceQuotaExceeded { .. }
            | Self::NamespaceFileLimitExceeded { .. }
            | Self::VolumeQuotaExceeded { .. }
            | Self::TooManyNamespaces => "507 Insufficient Storage",
            Self::CorruptMetadata | Self::IoError(_) => "500 Internal Server Error",
        }
    }

    /// Writes a structured JSON error payload into `out` without `core::fmt` overhead.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(192);
        out.push_str("{\"ok\":false,\"code\":\"");
        out.push_str(self.code());
        out.push_str("\",\"error\":\"");
        match self {
            Self::NoSeparatePersonalVolume => {
                out.push_str("no separate personal data volume mounted (boot ESP is not used)");
            }
            Self::InvalidNamespace => out.push_str("invalid private namespace identifier"),
            Self::InvalidPath => out.push_str("invalid or escaping path inside private namespace"),
            Self::CrossNamespaceDenied => {
                out.push_str("cross-namespace access denied for capability handle");
            }
            Self::NamespaceQuotaExceeded {
                namespace,
                used_bytes,
                quota_bytes,
                requested_bytes,
                existing_file_bytes,
            } => {
                out.push_str("private namespace quota exceeded\",\"namespace\":\"");
                push_json_escaped(out, namespace);
                out.push_str("\",\"used_bytes\":");
                push_u64_dec(out, *used_bytes);
                out.push_str(",\"quota_bytes\":");
                push_u64_dec(out, *quota_bytes);
                out.push_str(",\"requested_bytes\":");
                push_u64_dec(out, *requested_bytes);
                out.push_str(",\"existing_file_bytes\":");
                push_u64_dec(out, *existing_file_bytes);
                out.push_str("}\n");
                return;
            }
            Self::NamespaceFileLimitExceeded {
                namespace,
                used_files,
                max_files,
            } => {
                out.push_str("private namespace file limit exceeded\",\"namespace\":\"");
                push_json_escaped(out, namespace);
                out.push_str("\",\"used_files\":");
                push_u64_dec(out, *used_files as u64);
                out.push_str(",\"max_files\":");
                push_u64_dec(out, *max_files as u64);
                out.push_str("}\n");
                return;
            }
            Self::VolumeQuotaExceeded {
                volume_used_bytes,
                volume_quota_bytes,
                requested_delta_bytes,
                volume_free_bytes,
            } => {
                out.push_str("personal volume quota exceeded\",\"volume_used_bytes\":");
                push_u64_dec(out, *volume_used_bytes);
                out.push_str(",\"volume_quota_bytes\":");
                push_u64_dec(out, *volume_quota_bytes);
                out.push_str(",\"requested_delta_bytes\":");
                push_u64_dec(out, *requested_delta_bytes);
                out.push_str(",\"volume_free_bytes\":");
                push_u64_dec(out, *volume_free_bytes);
                out.push_str("}\n");
                return;
            }
            Self::TooManyNamespaces => out.push_str("maximum private namespace count reached"),
            Self::NamespaceNotFound => out.push_str("private namespace not found"),
            Self::FileNotFound => out.push_str("file not found in private namespace"),
            Self::AlreadyExists => out.push_str("destination file already exists"),
            Self::InvalidQuota => out.push_str("invalid quota limit"),
            Self::CorruptMetadata => out.push_str("personal volume quota metadata failed checksum"),
            Self::IoError(msg) => push_json_escaped(out, msg),
        }
        out.push_str("\"}\n");
    }
}

/// Capability token binding a caller exclusively to one private namespace on one personal volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamespaceHandle {
    pub volume_root: String,
    pub namespace: String,
    pub token: u64,
    pub generation: u64,
}

/// Committed file metadata tracked inside one private namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamespaceFileEntry {
    pub path: String,
    pub size_bytes: u64,
}

/// Public snapshot of one private namespace's quota budget and live byte/file usage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamespaceSummary {
    pub namespace: String,
    pub quota_bytes: u64,
    pub used_bytes: u64,
    pub max_files: usize,
    pub file_count: usize,
    pub generation: u64,
}

/// Receipt returned after an atomic, readback-verified write inside a private namespace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteReceipt {
    pub volume_root: String,
    pub namespace: String,
    pub rel_path: String,
    pub full_path: String,
    pub bytes_written: u64,
    pub namespace_used_bytes: u64,
    pub namespace_quota_bytes: u64,
    pub volume_used_bytes: u64,
    pub volume_quota_bytes: u64,
}

/// Receipt returned after deleting a file inside a private namespace and reclaiming quota.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeleteReceipt {
    pub namespace: String,
    pub rel_path: String,
    pub freed_bytes: u64,
    pub namespace_used_bytes: u64,
    pub volume_used_bytes: u64,
}

/// Storage backend abstraction implemented by bare-metal FAT32 (`/data0`) and host fault tests.
pub trait PersonalVolumeBackend {
    /// Creates `abs_path` and any missing parent directories on the dedicated personal volume.
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str>;

    /// Atomically writes `data` to `abs_path`, flushes, and verifies byte-for-byte readback.
    /// A failure must leave any previously committed file at `abs_path` intact.
    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str>;

    /// Reads the complete file at `abs_path` up to `max_bytes`.
    fn read_file(&mut self, abs_path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str>;

    /// Removes the file at `abs_path`, freeing its clusters immediately.
    fn remove_file(&mut self, abs_path: &str) -> Result<(), &'static str>;

    /// Lists entries `(name, is_dir, size_bytes)` directly inside `abs_path`.
    fn list_dir(&mut self, abs_path: &str) -> Result<Vec<(String, bool, u32)>, &'static str>;

    /// Returns currently available physical free bytes on the dedicated personal volume.
    fn volume_free_bytes(&mut self) -> Result<u64, &'static str>;
}

/// Returns `true` iff `root` names a dedicated non-ESP writable data volume (`/data` or `/dataN`).
pub fn is_separate_personal_root(root: &str) -> bool {
    let trimmed = root.trim();
    if trimmed.len() != root.len() {
        return false;
    }
    let Some(suffix) = trimmed.strip_prefix("/data") else {
        return false;
    };
    suffix.is_empty() || suffix.bytes().all(|b| b.is_ascii_digit())
}

/// Selects the preferred dedicated non-ESP personal volume, NEVER falling back to the boot ESP.
pub fn select_personal_volume(volumes: &[WritableVolumeInfo]) -> Option<&WritableVolumeInfo> {
    let mut best: Option<&WritableVolumeInfo> = None;
    for vol in volumes {
        if vol.is_esp || !is_separate_personal_root(&vol.mount) {
            continue;
        }
        let replace = match best {
            None => true,
            Some(cur) => {
                let rank_new = personal_label_rank(&vol.label);
                let rank_cur = personal_label_rank(&cur.label);
                rank_new > rank_cur || (rank_new == rank_cur && vol.free_bytes > cur.free_bytes)
            }
        };
        if replace {
            best = Some(vol);
        }
    }
    best
}

fn personal_label_rank(label: &str) -> u8 {
    if label.eq_ignore_ascii_case("CRANOS_PERSONAL") || label.eq_ignore_ascii_case("CRANOS_PERS") {
        3
    } else if label.eq_ignore_ascii_case("CRANOS_DATA") {
        2
    } else if label.starts_with("CRANOS") {
        1
    } else {
        0
    }
}

/// Validates a private namespace identifier (lowercase ASCII `[a-z0-9][a-z0-9_-]{0,31}`,
/// rejecting OS/boot reserved names and all path separators).
pub fn validate_namespace_name(name: &str) -> Result<(), PersonalVolumeError> {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_NAMESPACE_LEN {
        return Err(PersonalVolumeError::InvalidNamespace);
    }
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return Err(PersonalVolumeError::InvalidNamespace);
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
    {
        return Err(PersonalVolumeError::InvalidNamespace);
    }
    if matches!(
        name,
        "esp"
            | "esp0"
            | "efi"
            | "boot"
            | "system"
            | "ram"
            | "root"
            | "quota"
            | "personal"
            | "ns"
            | "vol0"
            | "ntfs0"
    ) {
        return Err(PersonalVolumeError::InvalidNamespace);
    }
    Ok(())
}

/// Validates a relative path inside a private namespace, rejecting absolute paths, traversal
/// (`..`/`.`), backslashes, drive/scheme colons, NUL/control bytes, leading/trailing dots,
/// hidden segments, excessive nesting, and mount/symlink escape tokens.
pub fn validate_relative_path(path: &str) -> Result<(), PersonalVolumeError> {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_REL_PATH_LEN {
        return Err(PersonalVolumeError::InvalidPath);
    }
    if bytes[0] == b'/' || bytes[bytes.len() - 1] == b'/' {
        return Err(PersonalVolumeError::InvalidPath);
    }
    for &b in bytes {
        if b < 0x20
            || b == 0x7f
            || matches!(
                b,
                b'\\' | b':' | b'~' | b'*' | b'?' | b'"' | b'<' | b'>' | b'|'
            )
        {
            return Err(PersonalVolumeError::InvalidPath);
        }
    }
    let mut depth = 0usize;
    for seg in path.split('/') {
        depth += 1;
        if depth > MAX_PATH_DEPTH || seg.is_empty() || seg.len() > MAX_SEGMENT_LEN {
            return Err(PersonalVolumeError::InvalidPath);
        }
        let sb = seg.as_bytes();
        if seg == "."
            || seg == ".."
            || sb[0] == b'.'
            || sb[sb.len() - 1] == b'.'
            || sb[0] == b' '
            || sb[sb.len() - 1] == b' '
        {
            return Err(PersonalVolumeError::InvalidPath);
        }
        if !sb
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'.' | b'_' | b'-'))
        {
            return Err(PersonalVolumeError::InvalidPath);
        }
    }
    Ok(())
}

struct NamespaceRecord {
    name: String,
    quota_bytes: u64,
    max_files: usize,
    used_bytes: u64,
    token: u64,
    generation: u64,
    files: Vec<NamespaceFileEntry>,
}

impl NamespaceRecord {
    fn find_file_idx(&self, rel_path: &str) -> Option<usize> {
        self.files
            .iter()
            .position(|f| f.path.eq_ignore_ascii_case(rel_path))
    }

    fn summary(&self) -> NamespaceSummary {
        NamespaceSummary {
            namespace: self.name.clone(),
            quota_bytes: self.quota_bytes,
            used_bytes: self.used_bytes,
            max_files: self.max_files,
            file_count: self.files.len(),
            generation: self.generation,
        }
    }
}

/// Stateful controller owning all private namespaces and quota accounting on one personal volume.
pub struct PersonalVolumeStore {
    volume_root: String,
    volume_quota_bytes: u64,
    volume_reserve_bytes: u64,
    total_used_bytes: u64,
    session_nonce: u64,
    namespaces: Vec<NamespaceRecord>,
}

impl PersonalVolumeStore {
    /// Creates an empty controller bound to a dedicated non-ESP `volume_root`.
    pub fn new(
        volume_root: &str,
        volume_quota_bytes: u64,
        volume_reserve_bytes: u64,
        session_nonce: u64,
    ) -> Result<Self, PersonalVolumeError> {
        if !is_separate_personal_root(volume_root) {
            return Err(PersonalVolumeError::NoSeparatePersonalVolume);
        }
        if volume_quota_bytes == 0 {
            return Err(PersonalVolumeError::InvalidQuota);
        }
        Ok(Self {
            volume_root: String::from(volume_root),
            volume_quota_bytes,
            volume_reserve_bytes,
            total_used_bytes: 0,
            session_nonce: session_nonce.max(1),
            namespaces: Vec::new(),
        })
    }

    /// Hydrates quota policy (`QUOTA.CFG` / `QUOTA.BAK`) and live file accounting from disk across
    /// cold reboots, failing closed if both manifests are corrupted.
    pub fn hydrate(
        backend: &mut impl PersonalVolumeBackend,
        volume_root: &str,
        volume_reserve_bytes: u64,
        session_nonce: u64,
    ) -> Result<Self, PersonalVolumeError> {
        let mut store = Self::new(
            volume_root,
            DEFAULT_VOLUME_QUOTA_BYTES,
            volume_reserve_bytes,
            session_nonce,
        )?;
        let cfg_path = join_abs(volume_root, QUOTA_MANIFEST_REL);
        let bak_path = join_abs(volume_root, QUOTA_BACKUP_REL);
        let cfg_raw = backend.read_file(&cfg_path, MANIFEST_MAX_BYTES).ok();
        let bak_raw = backend.read_file(&bak_path, MANIFEST_MAX_BYTES).ok();
        let parsed = match (cfg_raw.as_deref(), bak_raw.as_deref()) {
            (Some(raw), Some(bak)) => parse_manifest(raw)
                .or_else(|_| parse_manifest(bak))
                .map_err(|_| PersonalVolumeError::CorruptMetadata)?,
            (Some(raw), None) => parse_manifest(raw)?,
            (None, Some(bak)) => parse_manifest(bak)?,
            (None, None) => ParsedManifest {
                volume_quota_bytes: DEFAULT_VOLUME_QUOTA_BYTES,
                namespaces: Vec::new(),
            },
        };
        store.volume_quota_bytes = parsed.volume_quota_bytes;
        for (name, quota_bytes, max_files) in parsed.namespaces {
            let token = derive_token(store.session_nonce, &store.volume_root, &name, 1);
            store.namespaces.push(NamespaceRecord {
                name,
                quota_bytes,
                max_files,
                used_bytes: 0,
                token,
                generation: 1,
                files: Vec::new(),
            });
        }
        let ns_root = join_abs(volume_root, NAMESPACES_SUBDIR);
        if let Ok(dirs) = backend.list_dir(&ns_root) {
            for (entry_name, is_dir, _) in dirs {
                if !is_dir {
                    continue;
                }
                let lower = entry_name.to_ascii_lowercase();
                if validate_namespace_name(&lower).is_err() {
                    continue;
                }
                if !store.namespaces.iter().any(|n| n.name == lower)
                    && store.namespaces.len() < MAX_NAMESPACES
                {
                    let token = derive_token(store.session_nonce, &store.volume_root, &lower, 1);
                    store.namespaces.push(NamespaceRecord {
                        name: lower,
                        quota_bytes: DEFAULT_NAMESPACE_QUOTA_BYTES,
                        max_files: DEFAULT_NAMESPACE_MAX_FILES,
                        used_bytes: 0,
                        token,
                        generation: 1,
                        files: Vec::new(),
                    });
                }
            }
        }
        let mut total = 0u64;
        for ns in &mut store.namespaces {
            let mut ns_dir = String::with_capacity(
                volume_root.len() + NAMESPACES_SUBDIR.len() + ns.name.len() + 4,
            );
            ns_dir.push_str(volume_root);
            ns_dir.push('/');
            ns_dir.push_str(NAMESPACES_SUBDIR);
            ns_dir.push('/');
            ns_dir.push_str(&ns.name);
            let mut prefix = String::new();
            scan_namespace_dir(backend, &ns_dir, &mut prefix, 0, &mut ns.files);
            ns.used_bytes = ns
                .files
                .iter()
                .fold(0u64, |acc, f| acc.saturating_add(f.size_bytes));
            total = total.saturating_add(ns.used_bytes);
        }
        store.total_used_bytes = total;
        Ok(store)
    }

    /// Returns the mounted dedicated personal volume root (never `/esp*`).
    pub fn volume_root(&self) -> &str {
        &self.volume_root
    }

    /// Returns the configured whole-volume quota across all private namespaces.
    pub fn volume_quota_bytes(&self) -> u64 {
        self.volume_quota_bytes
    }

    /// Returns total committed bytes across all private namespaces.
    pub fn total_used_bytes(&self) -> u64 {
        self.total_used_bytes
    }

    /// Returns the physical free-space reserve enforced below writes.
    pub fn volume_reserve_bytes(&self) -> u64 {
        self.volume_reserve_bytes
    }

    /// Returns public usage summaries for all provisioned private namespaces.
    pub fn namespace_summaries(&self) -> Vec<NamespaceSummary> {
        let mut out = Vec::with_capacity(self.namespaces.len());
        for ns in &self.namespaces {
            out.push(ns.summary());
        }
        out
    }

    /// Creates a new private namespace or opens an existing one, returning a capability handle.
    pub fn open_or_create_namespace(
        &mut self,
        backend: &mut impl PersonalVolumeBackend,
        name: &str,
        quota_bytes: Option<u64>,
        max_files: Option<usize>,
    ) -> Result<NamespaceHandle, PersonalVolumeError> {
        validate_namespace_name(name)?;
        if let Some(q) = quota_bytes
            && q == 0
        {
            return Err(PersonalVolumeError::InvalidQuota);
        }
        if let Some(m) = max_files
            && m == 0
        {
            return Err(PersonalVolumeError::InvalidQuota);
        }
        if let Some(idx) = self.namespaces.iter().position(|n| n.name == name) {
            let mut dirty = false;
            if let Some(q) = quota_bytes
                && self.namespaces[idx].quota_bytes != q
            {
                self.namespaces[idx].quota_bytes = q;
                dirty = true;
            }
            if let Some(m) = max_files
                && self.namespaces[idx].max_files != m
            {
                self.namespaces[idx].max_files = m;
                dirty = true;
            }
            if dirty {
                self.persist_manifest(backend)?;
            }
            let ns = &self.namespaces[idx];
            return Ok(NamespaceHandle {
                volume_root: self.volume_root.clone(),
                namespace: ns.name.clone(),
                token: ns.token,
                generation: ns.generation,
            });
        }
        if self.namespaces.len() >= MAX_NAMESPACES {
            return Err(PersonalVolumeError::TooManyNamespaces);
        }
        let ns_dir = self.namespace_abs_dir(name);
        backend
            .ensure_dir(&ns_dir)
            .map_err(PersonalVolumeError::IoError)?;
        let token = derive_token(self.session_nonce, &self.volume_root, name, 1);
        self.namespaces.push(NamespaceRecord {
            name: String::from(name),
            quota_bytes: quota_bytes.unwrap_or(DEFAULT_NAMESPACE_QUOTA_BYTES),
            max_files: max_files.unwrap_or(DEFAULT_NAMESPACE_MAX_FILES),
            used_bytes: 0,
            token,
            generation: 1,
            files: Vec::new(),
        });
        if let Err(err) = self.persist_manifest(backend) {
            self.namespaces.pop();
            return Err(err);
        }
        Ok(NamespaceHandle {
            volume_root: self.volume_root.clone(),
            namespace: String::from(name),
            token,
            generation: 1,
        })
    }

    /// Updates a namespace's byte quota and/or file-count limit and persists `QUOTA.CFG` durably.
    pub fn set_namespace_quota(
        &mut self,
        backend: &mut impl PersonalVolumeBackend,
        name: &str,
        quota_bytes: Option<u64>,
        max_files: Option<usize>,
    ) -> Result<NamespaceSummary, PersonalVolumeError> {
        validate_namespace_name(name)?;
        if quota_bytes == Some(0) || max_files == Some(0) {
            return Err(PersonalVolumeError::InvalidQuota);
        }
        let idx = self
            .namespaces
            .iter()
            .position(|n| n.name == name)
            .ok_or(PersonalVolumeError::NamespaceNotFound)?;
        let prev_quota = self.namespaces[idx].quota_bytes;
        let prev_max = self.namespaces[idx].max_files;
        if let Some(q) = quota_bytes {
            self.namespaces[idx].quota_bytes = q;
        }
        if let Some(m) = max_files {
            self.namespaces[idx].max_files = m;
        }
        if let Err(err) = self.persist_manifest(backend) {
            self.namespaces[idx].quota_bytes = prev_quota;
            self.namespaces[idx].max_files = prev_max;
            return Err(err);
        }
        Ok(self.namespaces[idx].summary())
    }

    /// Updates the whole-volume byte quota and persists `QUOTA.CFG` durably.
    pub fn set_volume_quota(
        &mut self,
        backend: &mut impl PersonalVolumeBackend,
        volume_quota_bytes: u64,
    ) -> Result<(), PersonalVolumeError> {
        if volume_quota_bytes == 0 {
            return Err(PersonalVolumeError::InvalidQuota);
        }
        let prev = self.volume_quota_bytes;
        self.volume_quota_bytes = volume_quota_bytes;
        if let Err(err) = self.persist_manifest(backend) {
            self.volume_quota_bytes = prev;
            return Err(err);
        }
        Ok(())
    }

    /// Rotates a namespace's capability generation, immediately revoking all prior handles.
    pub fn revoke_namespace_handles(
        &mut self,
        name: &str,
    ) -> Result<NamespaceHandle, PersonalVolumeError> {
        validate_namespace_name(name)?;
        let ns = self
            .namespaces
            .iter_mut()
            .find(|n| n.name == name)
            .ok_or(PersonalVolumeError::NamespaceNotFound)?;
        ns.generation = ns.generation.saturating_add(1);
        ns.token = derive_token(
            self.session_nonce,
            &self.volume_root,
            &ns.name,
            ns.generation,
        );
        Ok(NamespaceHandle {
            volume_root: self.volume_root.clone(),
            namespace: ns.name.clone(),
            token: ns.token,
            generation: ns.generation,
        })
    }

    /// Writes `data` atomically to `rel_path` inside `target_namespace` after verifying capability
    /// isolation, path containment, per-namespace quota, file-count limit, whole-volume quota, and
    /// physical volume headroom. Fails with zero disk writes or mutations on any violation.
    pub fn write_file(
        &mut self,
        backend: &mut impl PersonalVolumeBackend,
        handle: &NamespaceHandle,
        target_namespace: &str,
        rel_path: &str,
        data: &[u8],
    ) -> Result<WriteReceipt, PersonalVolumeError> {
        let idx = self.verify_handle_for(handle, target_namespace)?;
        validate_relative_path(rel_path)?;
        if data.len() > MAX_SINGLE_PERSONAL_FILE_BYTES {
            return Err(PersonalVolumeError::NamespaceQuotaExceeded {
                namespace: self.namespaces[idx].name.clone(),
                used_bytes: self.namespaces[idx].used_bytes,
                quota_bytes: self.namespaces[idx].quota_bytes,
                requested_bytes: data.len() as u64,
                existing_file_bytes: 0,
            });
        }
        let existing_idx = self.namespaces[idx].find_file_idx(rel_path);
        let existing_bytes = existing_idx.map_or(0, |i| self.namespaces[idx].files[i].size_bytes);
        let new_len = data.len() as u64;

        if existing_idx.is_none()
            && self.namespaces[idx].files.len() >= self.namespaces[idx].max_files
        {
            return Err(PersonalVolumeError::NamespaceFileLimitExceeded {
                namespace: self.namespaces[idx].name.clone(),
                used_files: self.namespaces[idx].files.len(),
                max_files: self.namespaces[idx].max_files,
            });
        }
        let next_ns_used = self.namespaces[idx]
            .used_bytes
            .saturating_sub(existing_bytes)
            .saturating_add(new_len);
        if next_ns_used > self.namespaces[idx].quota_bytes {
            return Err(PersonalVolumeError::NamespaceQuotaExceeded {
                namespace: self.namespaces[idx].name.clone(),
                used_bytes: self.namespaces[idx].used_bytes,
                quota_bytes: self.namespaces[idx].quota_bytes,
                requested_bytes: new_len,
                existing_file_bytes: existing_bytes,
            });
        }
        let next_vol_used = self
            .total_used_bytes
            .saturating_sub(existing_bytes)
            .saturating_add(new_len);
        let growth_bytes = new_len.saturating_sub(existing_bytes);
        let free_bytes = backend
            .volume_free_bytes()
            .map_err(PersonalVolumeError::IoError)?;
        if next_vol_used > self.volume_quota_bytes
            || free_bytes < growth_bytes.saturating_add(self.volume_reserve_bytes)
        {
            return Err(PersonalVolumeError::VolumeQuotaExceeded {
                volume_used_bytes: self.total_used_bytes,
                volume_quota_bytes: self.volume_quota_bytes,
                requested_delta_bytes: growth_bytes,
                volume_free_bytes: free_bytes,
            });
        }

        let abs_path = self.file_abs_path(&self.namespaces[idx].name, rel_path);
        backend
            .write_verified(&abs_path, data)
            .map_err(PersonalVolumeError::IoError)?;

        if let Some(fidx) = existing_idx {
            self.namespaces[idx].files[fidx].size_bytes = new_len;
        } else {
            self.namespaces[idx].files.push(NamespaceFileEntry {
                path: String::from(rel_path),
                size_bytes: new_len,
            });
        }
        self.namespaces[idx].used_bytes = next_ns_used;
        self.total_used_bytes = next_vol_used;

        Ok(WriteReceipt {
            volume_root: self.volume_root.clone(),
            namespace: self.namespaces[idx].name.clone(),
            rel_path: String::from(rel_path),
            full_path: abs_path,
            bytes_written: new_len,
            namespace_used_bytes: next_ns_used,
            namespace_quota_bytes: self.namespaces[idx].quota_bytes,
            volume_used_bytes: next_vol_used,
            volume_quota_bytes: self.volume_quota_bytes,
        })
    }

    /// Reads `rel_path` strictly from `target_namespace` after verifying capability ownership.
    pub fn read_file(
        &self,
        backend: &mut impl PersonalVolumeBackend,
        handle: &NamespaceHandle,
        target_namespace: &str,
        rel_path: &str,
    ) -> Result<Vec<u8>, PersonalVolumeError> {
        let idx = self.verify_handle_for(handle, target_namespace)?;
        validate_relative_path(rel_path)?;
        let fidx = self.namespaces[idx]
            .find_file_idx(rel_path)
            .ok_or(PersonalVolumeError::FileNotFound)?;
        let canonical = &self.namespaces[idx].files[fidx].path;
        let abs_path = self.file_abs_path(&self.namespaces[idx].name, canonical);
        backend
            .read_file(&abs_path, MAX_SINGLE_PERSONAL_FILE_BYTES)
            .map_err(PersonalVolumeError::IoError)
    }

    /// Lists only the committed files belonging to `target_namespace`.
    pub fn list_files(
        &self,
        handle: &NamespaceHandle,
        target_namespace: &str,
    ) -> Result<Vec<NamespaceFileEntry>, PersonalVolumeError> {
        let idx = self.verify_handle_for(handle, target_namespace)?;
        Ok(self.namespaces[idx].files.clone())
    }

    /// Deletes `rel_path` inside `target_namespace` and immediately reclaims its quota.
    pub fn delete_file(
        &mut self,
        backend: &mut impl PersonalVolumeBackend,
        handle: &NamespaceHandle,
        target_namespace: &str,
        rel_path: &str,
    ) -> Result<DeleteReceipt, PersonalVolumeError> {
        let idx = self.verify_handle_for(handle, target_namespace)?;
        validate_relative_path(rel_path)?;
        let fidx = self.namespaces[idx]
            .find_file_idx(rel_path)
            .ok_or(PersonalVolumeError::FileNotFound)?;
        let canonical = self.namespaces[idx].files[fidx].path.clone();
        let abs_path = self.file_abs_path(&self.namespaces[idx].name, &canonical);
        backend
            .remove_file(&abs_path)
            .map_err(PersonalVolumeError::IoError)?;
        let removed = self.namespaces[idx].files.remove(fidx);
        self.namespaces[idx].used_bytes = self.namespaces[idx]
            .used_bytes
            .saturating_sub(removed.size_bytes);
        self.total_used_bytes = self.total_used_bytes.saturating_sub(removed.size_bytes);
        Ok(DeleteReceipt {
            namespace: self.namespaces[idx].name.clone(),
            rel_path: removed.path,
            freed_bytes: removed.size_bytes,
            namespace_used_bytes: self.namespaces[idx].used_bytes,
            volume_used_bytes: self.total_used_bytes,
        })
    }

    /// Renames a file strictly inside `target_namespace` (copy-verified before unlinking source).
    pub fn rename_file(
        &mut self,
        backend: &mut impl PersonalVolumeBackend,
        handle: &NamespaceHandle,
        target_namespace: &str,
        from_rel: &str,
        to_rel: &str,
    ) -> Result<(), PersonalVolumeError> {
        let idx = self.verify_handle_for(handle, target_namespace)?;
        validate_relative_path(from_rel)?;
        validate_relative_path(to_rel)?;
        let src_idx = self.namespaces[idx]
            .find_file_idx(from_rel)
            .ok_or(PersonalVolumeError::FileNotFound)?;
        if self.namespaces[idx].find_file_idx(to_rel).is_some() {
            return Err(PersonalVolumeError::AlreadyExists);
        }
        let src_canonical = self.namespaces[idx].files[src_idx].path.clone();
        let src_abs = self.file_abs_path(&self.namespaces[idx].name, &src_canonical);
        let dst_abs = self.file_abs_path(&self.namespaces[idx].name, to_rel);
        let bytes = backend
            .read_file(&src_abs, MAX_SINGLE_PERSONAL_FILE_BYTES)
            .map_err(PersonalVolumeError::IoError)?;
        backend
            .write_verified(&dst_abs, &bytes)
            .map_err(PersonalVolumeError::IoError)?;
        if let Err(err) = backend.remove_file(&src_abs) {
            let _ = backend.remove_file(&dst_abs);
            return Err(PersonalVolumeError::IoError(err));
        }
        self.namespaces[idx].files[src_idx].path = String::from(to_rel);
        Ok(())
    }

    /// Validates that `handle` matches `target_namespace` and its active capability token.
    pub fn verify_handle_for(
        &self,
        handle: &NamespaceHandle,
        target_namespace: &str,
    ) -> Result<usize, PersonalVolumeError> {
        validate_namespace_name(target_namespace)?;
        if handle.volume_root != self.volume_root || handle.namespace != target_namespace {
            return Err(PersonalVolumeError::CrossNamespaceDenied);
        }
        let idx = self
            .namespaces
            .iter()
            .position(|n| n.name == target_namespace)
            .ok_or(PersonalVolumeError::NamespaceNotFound)?;
        let ns = &self.namespaces[idx];
        if ns.token != handle.token || ns.generation != handle.generation {
            return Err(PersonalVolumeError::CrossNamespaceDenied);
        }
        Ok(idx)
    }

    /// Looks up the active handle for `name` (trusted host/kernel provisioning path only).
    pub fn handle_for(&self, name: &str) -> Result<NamespaceHandle, PersonalVolumeError> {
        validate_namespace_name(name)?;
        let ns = self
            .namespaces
            .iter()
            .find(|n| n.name == name)
            .ok_or(PersonalVolumeError::NamespaceNotFound)?;
        Ok(NamespaceHandle {
            volume_root: self.volume_root.clone(),
            namespace: ns.name.clone(),
            token: ns.token,
            generation: ns.generation,
        })
    }

    /// Streams full personal-volume status JSON into `out` without `core::fmt`.
    pub fn write_status_json_into(&self, out: &mut String, volume_free_bytes: u64) {
        out.clear();
        out.reserve(256 + self.namespaces.len().saturating_mul(128));
        out.push_str("{\"ok\":true,\"available\":true,\"esp_isolated\":true,\"root\":\"");
        push_json_escaped(out, &self.volume_root);
        out.push_str("\",\"volume_quota_bytes\":");
        push_u64_dec(out, self.volume_quota_bytes);
        out.push_str(",\"volume_used_bytes\":");
        push_u64_dec(out, self.total_used_bytes);
        out.push_str(",\"volume_free_bytes\":");
        push_u64_dec(out, volume_free_bytes);
        out.push_str(",\"volume_reserve_bytes\":");
        push_u64_dec(out, self.volume_reserve_bytes);
        out.push_str(",\"namespaces\":[");
        for (i, ns) in self.namespaces.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":\"");
            push_json_escaped(out, &ns.name);
            out.push_str("\",\"quota_bytes\":");
            push_u64_dec(out, ns.quota_bytes);
            out.push_str(",\"used_bytes\":");
            push_u64_dec(out, ns.used_bytes);
            out.push_str(",\"max_files\":");
            push_u64_dec(out, ns.max_files as u64);
            out.push_str(",\"file_count\":");
            push_u64_dec(out, ns.files.len() as u64);
            out.push_str(",\"generation\":");
            push_u64_dec(out, ns.generation);
            out.push('}');
        }
        out.push_str("]}\n");
    }

    fn namespace_abs_dir(&self, name: &str) -> String {
        let mut out = String::with_capacity(
            self.volume_root.len() + NAMESPACES_SUBDIR.len() + name.len() + 4,
        );
        out.push_str(&self.volume_root);
        out.push('/');
        out.push_str(NAMESPACES_SUBDIR);
        out.push('/');
        out.push_str(name);
        out
    }

    fn file_abs_path(&self, ns_name: &str, rel_path: &str) -> String {
        let mut out = String::with_capacity(
            self.volume_root.len() + NAMESPACES_SUBDIR.len() + ns_name.len() + rel_path.len() + 6,
        );
        out.push_str(&self.volume_root);
        out.push('/');
        out.push_str(NAMESPACES_SUBDIR);
        out.push('/');
        out.push_str(ns_name);
        out.push('/');
        out.push_str(rel_path);
        out
    }

    fn persist_manifest(
        &self,
        backend: &mut impl PersonalVolumeBackend,
    ) -> Result<(), PersonalVolumeError> {
        let payload = encode_manifest(self.volume_quota_bytes, &self.namespaces);
        let bak_path = join_abs(&self.volume_root, QUOTA_BACKUP_REL);
        let cfg_path = join_abs(&self.volume_root, QUOTA_MANIFEST_REL);
        backend
            .write_verified(&bak_path, payload.as_bytes())
            .map_err(PersonalVolumeError::IoError)?;
        backend
            .write_verified(&cfg_path, payload.as_bytes())
            .map_err(PersonalVolumeError::IoError)?;
        Ok(())
    }
}

/// Writes the unavailable status JSON when no separate personal volume is attached.
pub fn write_unavailable_status_json_into(out: &mut String) {
    out.clear();
    out.push_str(
        "{\"ok\":true,\"available\":false,\"esp_isolated\":true,\"root\":null,\"volume_quota_bytes\":0,\"volume_used_bytes\":0,\"volume_free_bytes\":0,\"volume_reserve_bytes\":",
    );
    push_u64_dec(out, DEFAULT_VOLUME_RESERVE_BYTES);
    out.push_str(",\"namespaces\":[]}\n");
}

/// Writes a namespace file-listing JSON response into `out`.
pub fn write_namespace_list_json_into(
    out: &mut String,
    namespace: &str,
    files: &[NamespaceFileEntry],
    used_bytes: u64,
    quota_bytes: u64,
) {
    out.clear();
    out.reserve(160 + files.len().saturating_mul(80));
    out.push_str("{\"ok\":true,\"namespace\":\"");
    push_json_escaped(out, namespace);
    out.push_str("\",\"used_bytes\":");
    push_u64_dec(out, used_bytes);
    out.push_str(",\"quota_bytes\":");
    push_u64_dec(out, quota_bytes);
    out.push_str(",\"files\":[");
    for (i, f) in files.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"path\":\"");
        push_json_escaped(out, &f.path);
        out.push_str("\",\"bytes\":");
        push_u64_dec(out, f.size_bytes);
        out.push('}');
    }
    out.push_str("]}\n");
}

struct ParsedManifest {
    volume_quota_bytes: u64,
    namespaces: Vec<(String, u64, usize)>,
}

fn encode_manifest(volume_quota_bytes: u64, namespaces: &[NamespaceRecord]) -> String {
    let mut body = String::with_capacity(64 + namespaces.len().saturating_mul(64));
    body.push_str(MANIFEST_MAGIC);
    body.push('\n');
    body.push_str("volume_quota=");
    push_u64_dec(&mut body, volume_quota_bytes);
    body.push('\n');
    for ns in namespaces {
        body.push_str("ns ");
        body.push_str(&ns.name);
        body.push(' ');
        push_u64_dec(&mut body, ns.quota_bytes);
        body.push(' ');
        push_u64_dec(&mut body, ns.max_files as u64);
        body.push('\n');
    }
    let digest = Sha256::digest(body.as_bytes());
    body.push_str("sha256=");
    push_hex_lower(&mut body, &digest);
    body.push('\n');
    body
}

fn parse_manifest(raw: &[u8]) -> Result<ParsedManifest, PersonalVolumeError> {
    let text = core::str::from_utf8(raw).map_err(|_| PersonalVolumeError::CorruptMetadata)?;
    let trimmed = text.trim_end_matches(['\r', '\n']);
    let (body_no_nl, hash_line) = trimmed
        .rsplit_once('\n')
        .ok_or(PersonalVolumeError::CorruptMetadata)?;
    let expected_hex = hash_line
        .strip_prefix("sha256=")
        .ok_or(PersonalVolumeError::CorruptMetadata)?;
    let mut hashed_body = String::with_capacity(body_no_nl.len() + 1);
    hashed_body.push_str(body_no_nl);
    hashed_body.push('\n');
    let actual = Sha256::digest(hashed_body.as_bytes());
    let mut actual_hex = String::with_capacity(64);
    push_hex_lower(&mut actual_hex, &actual);
    if !expected_hex.eq_ignore_ascii_case(&actual_hex) {
        return Err(PersonalVolumeError::CorruptMetadata);
    }

    let mut lines = body_no_nl.lines();
    if lines.next() != Some(MANIFEST_MAGIC) {
        return Err(PersonalVolumeError::CorruptMetadata);
    }
    let vq_line = lines.next().ok_or(PersonalVolumeError::CorruptMetadata)?;
    let volume_quota_bytes = vq_line
        .strip_prefix("volume_quota=")
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&q| q > 0)
        .ok_or(PersonalVolumeError::CorruptMetadata)?;

    let mut namespaces = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_ascii_whitespace();
        if parts.next() != Some("ns") {
            return Err(PersonalVolumeError::CorruptMetadata);
        }
        let name = parts.next().ok_or(PersonalVolumeError::CorruptMetadata)?;
        validate_namespace_name(name).map_err(|_| PersonalVolumeError::CorruptMetadata)?;
        let quota_bytes = parts
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&q| q > 0)
            .ok_or(PersonalVolumeError::CorruptMetadata)?;
        let max_files = parts
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&m| m > 0)
            .ok_or(PersonalVolumeError::CorruptMetadata)?;
        if parts.next().is_some()
            || namespaces.len() >= MAX_NAMESPACES
            || namespaces
                .iter()
                .any(|(n, _, _): &(String, u64, usize)| n == name)
        {
            return Err(PersonalVolumeError::CorruptMetadata);
        }
        namespaces.push((String::from(name), quota_bytes, max_files));
    }
    Ok(ParsedManifest {
        volume_quota_bytes,
        namespaces,
    })
}

fn scan_namespace_dir(
    backend: &mut impl PersonalVolumeBackend,
    abs_dir: &str,
    rel_prefix: &mut String,
    depth: usize,
    out: &mut Vec<NamespaceFileEntry>,
) {
    if depth >= MAX_PATH_DEPTH {
        return;
    }
    let Ok(entries) = backend.list_dir(abs_dir) else {
        return;
    };
    for (name, is_dir, size_bytes) in entries {
        if name == "." || name == ".." {
            continue;
        }
        let saved_len = rel_prefix.len();
        if !rel_prefix.is_empty() {
            rel_prefix.push('/');
        }
        rel_prefix.push_str(&name);
        if validate_relative_path(rel_prefix).is_ok() {
            if is_dir {
                let mut child_abs = String::with_capacity(abs_dir.len() + name.len() + 2);
                child_abs.push_str(abs_dir);
                child_abs.push('/');
                child_abs.push_str(&name);
                scan_namespace_dir(backend, &child_abs, rel_prefix, depth + 1, out);
            } else if !out.iter().any(|e| e.path.eq_ignore_ascii_case(rel_prefix)) {
                out.push(NamespaceFileEntry {
                    path: rel_prefix.clone(),
                    size_bytes: u64::from(size_bytes),
                });
            }
        }
        rel_prefix.truncate(saved_len);
    }
}

fn join_abs(root: &str, rel: &str) -> String {
    let mut out = String::with_capacity(root.len() + rel.len() + 2);
    out.push_str(root);
    out.push('/');
    out.push_str(rel);
    out
}

fn derive_token(nonce: u64, root: &str, namespace: &str, generation: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(b"CRPV-TOK-v1");
    h.update(nonce.to_le_bytes());
    h.update(root.as_bytes());
    h.update([0]);
    h.update(namespace.as_bytes());
    h.update([0]);
    h.update(generation.to_le_bytes());
    let digest = h.finalize();
    let raw = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    if raw == 0 { 1 } else { raw }
}

fn push_hex_lower(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}
