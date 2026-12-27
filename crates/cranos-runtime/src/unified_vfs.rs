#![forbid(unsafe_code)]
//! Unified CranOS Storage & VFS service with stable opaque `(VolumeId, HandleId, generation)`
//! handles, per-view revocable grants, explicit unified VFS mounts (for tools such as `ranger`),
//! in-flight operation cancellation, and fail-closed hot-removal invalidation across CranOS
//! storage (FAT32/Personal), NTFS, ext4, exFAT, and ISO 9660 volumes (`#7`).

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::notices::push_u64_dec;
use crate::vram_layout::push_json_escaped;
use crate::wifi::storage::is_restricted_secret_path;

/// Maximum concurrent mounted or recently removed volumes tracked in the unified catalog.
pub const MAX_UNIFIED_VOLUMES: usize = 64;

/// Maximum concurrent active or revoked grants tracked by one service instance.
pub const MAX_UNIFIED_GRANTS: usize = 128;

/// Maximum concurrent open opaque file/directory handles tracked by one service instance.
pub const MAX_UNIFIED_HANDLES: usize = 256;

/// Maximum concurrent in-flight cancellable operations tracked by one service instance.
pub const MAX_IN_FLIGHT_OPS: usize = 128;

/// Maximum length in bytes of a consumer identifier or normalized virtual path.
pub const MAX_UNIFIED_PATH_BYTES: usize = 512;

/// Stable opaque volume identifier derived deterministically from `(fs_kind, mount_root)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VolumeId(pub u64);

/// Stable opaque capability grant identifier scoped to a view or container consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GrantId(pub u64);

/// Stable opaque file or directory handle identifier bound to `(grant_id, volume_id, generations)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HandleId(pub u64);

/// Opaque identifier for a cancellable in-flight VFS operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OpId(pub u64);

/// Supported filesystem kinds unified under the CranOS Storage & VFS service.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VolumeFsKind {
    CranOsStorage,
    BootEsp,
    Ext4,
    Ntfs,
    Exfat,
    Iso9660,
    UsbStick,
    Ram,
}

impl VolumeFsKind {
    /// Stable lowercase identifier emitted in JSON APIs and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CranOsStorage => "cranos_storage",
            Self::BootEsp => "boot_esp",
            Self::Ext4 => "ext4",
            Self::Ntfs => "ntfs",
            Self::Exfat => "exfat",
            Self::Iso9660 => "iso9660",
            Self::UsbStick => "usb_stick",
            Self::Ram => "ram",
        }
    }

    /// Infers the filesystem kind from a canonical CranOS volume root (`/data0`, `/vol0`, etc.).
    pub fn from_mount_root(root: &str) -> Option<Self> {
        let trimmed = root.trim().trim_matches('/');
        if trimmed == "ram" {
            return Some(Self::Ram);
        }
        let prefix = trimmed.trim_end_matches(|c: char| c.is_ascii_digit());
        let suffix = &trimmed[prefix.len()..];
        if suffix.is_empty() {
            return None;
        }
        match prefix {
            "data" => Some(Self::CranOsStorage),
            "esp" => Some(Self::BootEsp),
            "vol" => Some(Self::Ext4),
            "ntfs" => Some(Self::Ntfs),
            "exfat" => Some(Self::Exfat),
            "iso" => Some(Self::Iso9660),
            "usb" => Some(Self::UsbStick),
            _ => None,
        }
    }
}

/// Live lifecycle state of a volume in the unified catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeState {
    Mounted,
    Removed,
}

impl VolumeState {
    /// Stable lowercase state string for JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mounted => "mounted",
            Self::Removed => "removed",
        }
    }
}

/// Unified volume catalog descriptor with generation tracking for hot-removal safety.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolumeDescriptor {
    pub id: VolumeId,
    pub generation: u64,
    pub mount_root: String,
    pub fs_kind: VolumeFsKind,
    pub label: String,
    pub writable: bool,
    pub state: VolumeState,
}

/// Access rights associated with a per-view grant or open file handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VfsAccessRights {
    ReadOnly,
    ReadWrite,
}

impl VfsAccessRights {
    /// Stable lowercase string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "ro",
            Self::ReadWrite => "rw",
        }
    }

    /// Parses `"ro"` or `"rw"`.
    pub fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("ro") || s.eq_ignore_ascii_case("readonly") {
            Some(Self::ReadOnly)
        } else if s.eq_ignore_ascii_case("rw") || s.eq_ignore_ascii_case("readwrite") {
            Some(Self::ReadWrite)
        } else {
            None
        }
    }
}

/// Capability boundary of a revocable [`VfsGrant`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VfsGrantScope {
    /// Narrow grant for a single file or directory subtree on one specific volume (Explorer / Intent).
    SinglePath {
        volume_id: VolumeId,
        rel_path: String,
        is_dir: bool,
    },
    /// Explicit user-granted unified VFS mount view across a specific set of volumes (e.g. `ranger`).
    UnifiedMount { allowed_volumes: Vec<VolumeId> },
}

/// Per-view or per-consumer revocable VFS capability grant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VfsGrant {
    pub id: GrantId,
    pub consumer: String,
    pub generation: u64,
    pub scope: VfsGrantScope,
    pub rights: VfsAccessRights,
    pub revoked: bool,
}

/// Stable opaque file or directory handle bound to exact grant and volume generations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenHandle {
    pub id: HandleId,
    pub grant_id: GrantId,
    pub grant_generation: u64,
    pub volume_id: VolumeId,
    pub volume_generation: u64,
    pub rel_path: String,
    pub is_dir: bool,
    pub rights: VfsAccessRights,
    pub closed: bool,
}

/// Directory entry returned across all unified filesystem types.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnifiedDirEntry {
    pub name: String,
    pub is_dir: bool,
    pub size: u64,
}

/// Summary returned when hot-removing a volume from the unified VFS catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HotRemovalReport {
    pub volume_id: VolumeId,
    pub new_generation: u64,
    pub invalidated_handles: usize,
    pub cancelled_ops: usize,
    pub affected_grants: usize,
}

/// Summary returned when revoking a per-view grant or unified VFS mount grant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevokeReport {
    pub grant_id: GrantId,
    pub new_generation: u64,
    pub invalidated_handles: usize,
    pub cancelled_ops: usize,
}

/// Structured fail-closed error returned by unified VFS service operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnifiedVfsError {
    VolumeNotFound,
    VolumeRemoved,
    GrantNotFound,
    GrantRevoked,
    HandleNotFound,
    HandleStale,
    ScopeDenied,
    SecretPathDenied,
    InvalidPath,
    InvalidConsumer,
    ReadOnlyVolume,
    OperationNotFound,
    OperationCancelled,
    NotDirectory,
    IsDirectory,
    EntryNotFound,
    CapacityExceeded,
    IoError(&'static str),
}

impl UnifiedVfsError {
    /// Machine-readable snake_case error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::VolumeNotFound => "volume_not_found",
            Self::VolumeRemoved => "volume_removed",
            Self::GrantNotFound => "grant_not_found",
            Self::GrantRevoked => "revoked",
            Self::HandleNotFound => "handle_not_found",
            Self::HandleStale => "handle_stale",
            Self::ScopeDenied => "scope_denied",
            Self::SecretPathDenied => "secret_path_denied",
            Self::InvalidPath => "invalid_path",
            Self::InvalidConsumer => "invalid_consumer",
            Self::ReadOnlyVolume => "read_only_volume",
            Self::OperationNotFound => "operation_not_found",
            Self::OperationCancelled => "cancelled",
            Self::NotDirectory => "not_directory",
            Self::IsDirectory => "is_directory",
            Self::EntryNotFound => "entry_not_found",
            Self::CapacityExceeded => "capacity_exceeded",
            Self::IoError(_) => "io_error",
        }
    }

    /// HTTP status line matching each failure class cleanly.
    pub const fn http_status(&self) -> &'static str {
        match self {
            Self::VolumeNotFound
            | Self::GrantNotFound
            | Self::HandleNotFound
            | Self::OperationNotFound
            | Self::EntryNotFound => "404 Not Found",
            Self::VolumeRemoved => "410 Gone",
            Self::GrantRevoked
            | Self::HandleStale
            | Self::ScopeDenied
            | Self::SecretPathDenied
            | Self::ReadOnlyVolume => "403 Forbidden",
            Self::InvalidPath | Self::InvalidConsumer | Self::NotDirectory | Self::IsDirectory => {
                "400 Bad Request"
            }
            Self::OperationCancelled => "499 Client Closed Request",
            Self::CapacityExceeded => "507 Insufficient Storage",
            Self::IoError(_) => "500 Internal Server Error",
        }
    }

    /// Streams structured error JSON into `out` without `core::fmt`.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(128);
        out.push_str("{\"ok\":false,\"code\":\"");
        out.push_str(self.code());
        out.push_str("\",\"error\":\"");
        match self {
            Self::VolumeNotFound => out.push_str("volume not found in unified catalog"),
            Self::VolumeRemoved => out.push_str("backing volume was removed"),
            Self::GrantNotFound => out.push_str("VFS grant not found"),
            Self::GrantRevoked => out.push_str("VFS grant has been revoked"),
            Self::HandleNotFound => out.push_str("VFS handle not found or closed"),
            Self::HandleStale => out.push_str("VFS handle is stale after generation change"),
            Self::ScopeDenied => out.push_str("access denied outside granted VFS scope"),
            Self::SecretPathDenied => out.push_str("access denied: reserved credential file"),
            Self::InvalidPath => out.push_str("invalid or escaping VFS path"),
            Self::InvalidConsumer => out.push_str("invalid VFS consumer identifier"),
            Self::ReadOnlyVolume => out.push_str("write access refused on read-only volume"),
            Self::OperationNotFound => out.push_str("in-flight VFS operation not found"),
            Self::OperationCancelled => out.push_str("VFS operation cancelled"),
            Self::NotDirectory => out.push_str("target handle is not a directory"),
            Self::IsDirectory => out.push_str("target handle is a directory"),
            Self::EntryNotFound => out.push_str("file or directory not found"),
            Self::CapacityExceeded => out.push_str("VFS service table capacity exceeded"),
            Self::IoError(msg) => push_json_escaped(out, msg),
        }
        out.push_str("\"}\n");
    }
}

/// Filesystem backend bridged by the kernel (live FAT32/ext4/NTFS/exFAT/ISO) or host test harness.
pub trait UnifiedVfsBackend {
    /// Lists directory entries at canonical host path (e.g. `"/vol0/docs"` or `"/iso0/"`).
    fn list_dir(&mut self, host_path: &str) -> Result<Vec<UnifiedDirEntry>, &'static str>;

    /// Returns `(is_dir, size_bytes)` for `host_path`.
    fn stat_path(&mut self, host_path: &str) -> Result<(bool, u64), &'static str>;

    /// Reads up to `max_bytes` starting at `offset`, returning `(bytes, total_file_size)`.
    fn read_range(
        &mut self,
        host_path: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), &'static str>;
}

struct InFlightOp {
    id: OpId,
    handle_id: HandleId,
    grant_id: GrantId,
    volume_id: VolumeId,
    consumer: String,
    cancelled: bool,
    cancel_reason: Option<UnifiedVfsError>,
}

/// Deterministic, `#![forbid(unsafe_code)]` unified storage & VFS broker.
pub struct UnifiedVfsService {
    volumes: Vec<VolumeDescriptor>,
    grants: Vec<VfsGrant>,
    handles: Vec<OpenHandle>,
    ops: Vec<InFlightOp>,
    next_grant_id: u64,
    next_handle_id: u64,
    next_op_id: u64,
}

impl Default for UnifiedVfsService {
    fn default() -> Self {
        Self::new()
    }
}

impl UnifiedVfsService {
    /// Creates an empty unified VFS service ready for volume registration.
    pub const fn new() -> Self {
        Self {
            volumes: Vec::new(),
            grants: Vec::new(),
            handles: Vec::new(),
            ops: Vec::new(),
            next_grant_id: 1,
            next_handle_id: 1,
            next_op_id: 1,
        }
    }

    /// Registers or refreshes one mounted volume in the unified catalog, returning its stable [`VolumeId`].
    pub fn register_volume(
        &mut self,
        mount_root: &str,
        fs_kind: VolumeFsKind,
        label: &str,
        writable: bool,
    ) -> Result<VolumeId, UnifiedVfsError> {
        let canonical = normalize_mount_root(mount_root)?;
        let id = stable_volume_id(fs_kind, &canonical);
        if let Some(existing) = self.volumes.iter_mut().find(|v| v.id == id) {
            if existing.state == VolumeState::Removed {
                return Ok(id);
            }
            existing.writable = writable;
            if existing.label != label {
                existing.label.clear();
                existing.label.push_str(label);
            }
            return Ok(id);
        }
        if self.volumes.len() >= MAX_UNIFIED_VOLUMES {
            return Err(UnifiedVfsError::CapacityExceeded);
        }
        self.volumes.push(VolumeDescriptor {
            id,
            generation: 1,
            mount_root: canonical,
            fs_kind,
            label: String::from(label),
            writable,
            state: VolumeState::Mounted,
        });
        Ok(id)
    }

    /// Returns all known volumes (mounted and recently removed).
    pub fn volumes(&self) -> &[VolumeDescriptor] {
        &self.volumes
    }

    /// Looks up a volume descriptor by stable [`VolumeId`].
    pub fn volume(&self, id: VolumeId) -> Option<&VolumeDescriptor> {
        self.volumes.iter().find(|v| v.id == id)
    }

    /// Looks up a volume descriptor by canonical mount root (e.g. `"/exfat0"` or `"exfat0"`).
    pub fn volume_by_root(&self, root: &str) -> Option<&VolumeDescriptor> {
        let norm = normalize_mount_root(root).ok()?;
        self.volumes.iter().find(|v| v.mount_root == norm)
    }

    /// Returns all tracked grants (active and revoked).
    pub fn grants(&self) -> &[VfsGrant] {
        &self.grants
    }

    /// Marks `vol_id` hot-removed, increments its generation, invalidates all active handles on it,
    /// and cancels every in-flight operation referencing it without disturbing sibling volumes.
    pub fn hot_remove_volume(
        &mut self,
        vol_id: VolumeId,
    ) -> Result<HotRemovalReport, UnifiedVfsError> {
        let vol = self
            .volumes
            .iter_mut()
            .find(|v| v.id == vol_id)
            .ok_or(UnifiedVfsError::VolumeNotFound)?;
        vol.state = VolumeState::Removed;
        vol.generation = vol.generation.saturating_add(1);
        let new_generation = vol.generation;

        let mut invalidated_handles = 0usize;
        for h in &mut self.handles {
            if h.volume_id == vol_id && !h.closed {
                h.closed = true;
                invalidated_handles += 1;
            }
        }
        let mut cancelled_ops = 0usize;
        for op in &mut self.ops {
            if op.volume_id == vol_id && !op.cancelled {
                op.cancelled = true;
                op.cancel_reason = Some(UnifiedVfsError::VolumeRemoved);
                cancelled_ops += 1;
            }
        }
        let affected_grants = self
            .grants
            .iter()
            .filter(|g| !g.revoked && grant_touches_volume(&g.scope, vol_id))
            .count();

        Ok(HotRemovalReport {
            volume_id: vol_id,
            new_generation,
            invalidated_handles,
            cancelled_ops,
            affected_grants,
        })
    }

    /// Re-mounts a previously removed volume with a bumped generation so old pre-removal handles
    /// stay permanently invalid (`HandleStale` / `HandleNotFound`).
    pub fn reattach_volume(&mut self, vol_id: VolumeId) -> Result<u64, UnifiedVfsError> {
        let vol = self
            .volumes
            .iter_mut()
            .find(|v| v.id == vol_id)
            .ok_or(UnifiedVfsError::VolumeNotFound)?;
        vol.state = VolumeState::Mounted;
        vol.generation = vol.generation.saturating_add(1);
        Ok(vol.generation)
    }

    /// Issues a narrow per-view revocable file or directory grant for `consumer` on `vol_id`.
    pub fn create_path_grant(
        &mut self,
        consumer: &str,
        vol_id: VolumeId,
        rel_path: &str,
        is_dir: bool,
        rights: VfsAccessRights,
    ) -> Result<VfsGrant, UnifiedVfsError> {
        validate_consumer(consumer)?;
        let vol = self
            .volumes
            .iter()
            .find(|v| v.id == vol_id)
            .ok_or(UnifiedVfsError::VolumeNotFound)?;
        if vol.state == VolumeState::Removed {
            return Err(UnifiedVfsError::VolumeRemoved);
        }
        if rights == VfsAccessRights::ReadWrite && !vol.writable {
            return Err(UnifiedVfsError::ReadOnlyVolume);
        }
        let norm_rel = normalize_rel_path(rel_path, true)?;
        let host_path = join_host_path(&vol.mount_root, &norm_rel);
        if is_denied_vfs_secret(&host_path) {
            return Err(UnifiedVfsError::SecretPathDenied);
        }
        if self.grants.len() >= MAX_UNIFIED_GRANTS {
            return Err(UnifiedVfsError::CapacityExceeded);
        }
        let id = GrantId(self.next_grant_id);
        self.next_grant_id = self.next_grant_id.saturating_add(1);
        let grant = VfsGrant {
            id,
            consumer: String::from(consumer),
            generation: 1,
            scope: VfsGrantScope::SinglePath {
                volume_id: vol_id,
                rel_path: norm_rel,
                is_dir,
            },
            rights,
            revoked: false,
        };
        self.grants.push(grant.clone());
        Ok(grant)
    }

    /// Issues an explicit user-granted unified VFS mount grant (for tools like `ranger`) spanning
    /// only the listed mounted volumes under a unified `/<volume_root>/...` tree.
    pub fn create_unified_mount_grant(
        &mut self,
        consumer: &str,
        allowed_volumes: &[VolumeId],
        rights: VfsAccessRights,
    ) -> Result<VfsGrant, UnifiedVfsError> {
        validate_consumer(consumer)?;
        if allowed_volumes.is_empty() {
            return Err(UnifiedVfsError::ScopeDenied);
        }
        let mut deduped = Vec::with_capacity(allowed_volumes.len());
        for &vid in allowed_volumes {
            let vol = self
                .volumes
                .iter()
                .find(|v| v.id == vid)
                .ok_or(UnifiedVfsError::VolumeNotFound)?;
            if vol.state == VolumeState::Removed {
                return Err(UnifiedVfsError::VolumeRemoved);
            }
            if rights == VfsAccessRights::ReadWrite && !vol.writable {
                return Err(UnifiedVfsError::ReadOnlyVolume);
            }
            if !deduped.contains(&vid) {
                deduped.push(vid);
            }
        }
        if self.grants.len() >= MAX_UNIFIED_GRANTS {
            return Err(UnifiedVfsError::CapacityExceeded);
        }
        let id = GrantId(self.next_grant_id);
        self.next_grant_id = self.next_grant_id.saturating_add(1);
        let grant = VfsGrant {
            id,
            consumer: String::from(consumer),
            generation: 1,
            scope: VfsGrantScope::UnifiedMount {
                allowed_volumes: deduped,
            },
            rights,
            revoked: false,
        };
        self.grants.push(grant.clone());
        Ok(grant)
    }

    /// Immediately revokes `grant_id`, invalidating every open handle and cancelling every
    /// in-flight operation derived from that grant.
    pub fn revoke_grant(&mut self, grant_id: GrantId) -> Result<RevokeReport, UnifiedVfsError> {
        let grant = self
            .grants
            .iter_mut()
            .find(|g| g.id == grant_id)
            .ok_or(UnifiedVfsError::GrantNotFound)?;
        grant.revoked = true;
        grant.generation = grant.generation.saturating_add(1);
        let new_generation = grant.generation;

        let mut invalidated_handles = 0usize;
        for h in &mut self.handles {
            if h.grant_id == grant_id && !h.closed {
                h.closed = true;
                invalidated_handles += 1;
            }
        }
        let mut cancelled_ops = 0usize;
        for op in &mut self.ops {
            if op.grant_id == grant_id && !op.cancelled {
                op.cancelled = true;
                op.cancel_reason = Some(UnifiedVfsError::GrantRevoked);
                cancelled_ops += 1;
            }
        }
        Ok(RevokeReport {
            grant_id,
            new_generation,
            invalidated_handles,
            cancelled_ops,
        })
    }

    /// Resolves `virtual_path` strictly inside `grant_id` for `consumer` and opens a stable opaque
    /// [`OpenHandle`] bound to exact grant and volume generations.
    pub fn open_handle(
        &mut self,
        backend: &mut impl UnifiedVfsBackend,
        grant_id: GrantId,
        consumer: &str,
        virtual_path: &str,
    ) -> Result<OpenHandle, UnifiedVfsError> {
        let (vol_id, vol_gen, grant_gen, rights, rel_path, host_path) =
            self.resolve_grant_path(grant_id, consumer, virtual_path)?;
        let (is_dir, _) = backend
            .stat_path(&host_path)
            .map_err(|_| UnifiedVfsError::EntryNotFound)?;
        if self.handles.len() >= MAX_UNIFIED_HANDLES {
            if let Some(pos) = self.handles.iter().position(|h| h.closed) {
                self.handles.remove(pos);
            } else {
                return Err(UnifiedVfsError::CapacityExceeded);
            }
        }
        let id = HandleId(self.next_handle_id);
        self.next_handle_id = self.next_handle_id.saturating_add(1);
        let handle = OpenHandle {
            id,
            grant_id,
            grant_generation: grant_gen,
            volume_id: vol_id,
            volume_generation: vol_gen,
            rel_path,
            is_dir,
            rights,
            closed: false,
        };
        self.handles.push(handle.clone());
        Ok(handle)
    }

    /// Explicitly closes `handle_id` for `consumer`.
    pub fn close_handle(
        &mut self,
        handle_id: HandleId,
        consumer: &str,
    ) -> Result<(), UnifiedVfsError> {
        let grant_id = self
            .handles
            .iter()
            .find(|h| h.id == handle_id)
            .ok_or(UnifiedVfsError::HandleNotFound)?
            .grant_id;
        let grant = self
            .grants
            .iter()
            .find(|g| g.id == grant_id)
            .ok_or(UnifiedVfsError::GrantNotFound)?;
        if grant.consumer != consumer {
            return Err(UnifiedVfsError::ScopeDenied);
        }
        if let Some(h) = self.handles.iter_mut().find(|h| h.id == handle_id) {
            h.closed = true;
        }
        Ok(())
    }

    /// Lists entries inside a directory [`OpenHandle`], stripping restricted secret paths.
    pub fn list_handle(
        &self,
        backend: &mut impl UnifiedVfsBackend,
        handle_id: HandleId,
        consumer: &str,
    ) -> Result<Vec<UnifiedDirEntry>, UnifiedVfsError> {
        let (host_path, is_dir) = self.validate_handle_access(handle_id, consumer)?;
        if !is_dir {
            return Err(UnifiedVfsError::NotDirectory);
        }
        let raw = backend
            .list_dir(&host_path)
            .map_err(UnifiedVfsError::IoError)?;
        Ok(filter_secret_entries(&host_path, raw))
    }

    /// Reads bytes through an open file [`OpenHandle`] after verifying live grant and volume state.
    pub fn read_handle(
        &self,
        backend: &mut impl UnifiedVfsBackend,
        handle_id: HandleId,
        consumer: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), UnifiedVfsError> {
        let (host_path, is_dir) = self.validate_handle_access(handle_id, consumer)?;
        if is_dir {
            return Err(UnifiedVfsError::IsDirectory);
        }
        backend
            .read_range(&host_path, offset, max_bytes)
            .map_err(UnifiedVfsError::IoError)
    }

    /// Begins a cancellable in-flight VFS operation on `handle_id` for `consumer`.
    pub fn begin_op(
        &mut self,
        handle_id: HandleId,
        consumer: &str,
    ) -> Result<OpId, UnifiedVfsError> {
        let _ = self.validate_handle_access(handle_id, consumer)?;
        let h = self
            .handles
            .iter()
            .find(|h| h.id == handle_id)
            .ok_or(UnifiedVfsError::HandleNotFound)?;
        let (grant_id, volume_id) = (h.grant_id, h.volume_id);
        if self.ops.len() >= MAX_IN_FLIGHT_OPS {
            if let Some(pos) = self.ops.iter().position(|o| o.cancelled) {
                self.ops.remove(pos);
            } else {
                return Err(UnifiedVfsError::CapacityExceeded);
            }
        }
        let id = OpId(self.next_op_id);
        self.next_op_id = self.next_op_id.saturating_add(1);
        self.ops.push(InFlightOp {
            id,
            handle_id,
            grant_id,
            volume_id,
            consumer: String::from(consumer),
            cancelled: false,
            cancel_reason: None,
        });
        Ok(id)
    }

    /// Cancels an active in-flight VFS operation so its completion fails closed with 0 bytes read.
    pub fn cancel_op(&mut self, op_id: OpId) -> Result<(), UnifiedVfsError> {
        let op = self
            .ops
            .iter_mut()
            .find(|o| o.id == op_id)
            .ok_or(UnifiedVfsError::OperationNotFound)?;
        op.cancelled = true;
        if op.cancel_reason.is_none() {
            op.cancel_reason = Some(UnifiedVfsError::OperationCancelled);
        }
        Ok(())
    }

    /// Completes an in-flight read operation, failing closed if cancelled, revoked, or hot-removed.
    pub fn finish_op_read(
        &mut self,
        backend: &mut impl UnifiedVfsBackend,
        op_id: OpId,
        consumer: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), UnifiedVfsError> {
        let pos = self
            .ops
            .iter()
            .position(|o| o.id == op_id)
            .ok_or(UnifiedVfsError::OperationNotFound)?;
        if self.ops[pos].consumer != consumer {
            return Err(UnifiedVfsError::ScopeDenied);
        }
        let op = self.ops.remove(pos);
        if op.cancelled {
            return Err(op
                .cancel_reason
                .unwrap_or(UnifiedVfsError::OperationCancelled));
        }
        self.read_handle(backend, op.handle_id, consumer, offset, max_bytes)
    }

    /// Lists entries in an explicitly granted unified VFS mount (`/` lists granted mounted volumes,
    /// `/<mount_name>[/...]` lists inside that granted volume).
    pub fn unified_mount_list(
        &self,
        backend: &mut impl UnifiedVfsBackend,
        grant_id: GrantId,
        consumer: &str,
        mount_path: &str,
    ) -> Result<Vec<UnifiedDirEntry>, UnifiedVfsError> {
        let grant = self.validate_live_grant(grant_id, consumer)?;
        let VfsGrantScope::UnifiedMount { allowed_volumes } = &grant.scope else {
            return Err(UnifiedVfsError::ScopeDenied);
        };
        let trimmed = mount_path.trim().trim_matches('/');
        if trimmed.is_empty() {
            let mut out = Vec::with_capacity(allowed_volumes.len());
            for &vid in allowed_volumes {
                if let Some(v) = self.volumes.iter().find(|v| v.id == vid)
                    && v.state == VolumeState::Mounted
                {
                    let name = v.mount_root.trim_start_matches('/');
                    out.push(UnifiedDirEntry {
                        name: String::from(name),
                        is_dir: true,
                        size: 0,
                    });
                }
            }
            return Ok(out);
        }
        let (_, _, _, _, _, host_path) = self.resolve_grant_path(grant_id, consumer, mount_path)?;
        let raw = backend
            .list_dir(&host_path)
            .map_err(UnifiedVfsError::IoError)?;
        Ok(filter_secret_entries(&host_path, raw))
    }

    /// Reads file bytes through an explicitly granted unified VFS mount path (`/<mount_name>/...`).
    pub fn unified_mount_read(
        &self,
        backend: &mut impl UnifiedVfsBackend,
        grant_id: GrantId,
        consumer: &str,
        mount_path: &str,
        offset: u64,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, u64), UnifiedVfsError> {
        let grant = self.validate_live_grant(grant_id, consumer)?;
        if !matches!(grant.scope, VfsGrantScope::UnifiedMount { .. }) {
            return Err(UnifiedVfsError::ScopeDenied);
        }
        let (_, _, _, _, _, host_path) = self.resolve_grant_path(grant_id, consumer, mount_path)?;
        let (is_dir, _) = backend
            .stat_path(&host_path)
            .map_err(|_| UnifiedVfsError::EntryNotFound)?;
        if is_dir {
            return Err(UnifiedVfsError::IsDirectory);
        }
        backend
            .read_range(&host_path, offset, max_bytes)
            .map_err(UnifiedVfsError::IoError)
    }

    /// Streams the full unified volume catalog JSON into `out`.
    pub fn write_volumes_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(64 + self.volumes.len().saturating_mul(160));
        out.push_str("{\"ok\":true,\"volumes\":[");
        for (i, v) in self.volumes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"volume_id\":\"");
            push_u64_dec(out, v.id.0);
            out.push_str("\",\"generation\":");
            push_u64_dec(out, v.generation);
            out.push_str(",\"mount_root\":\"");
            push_json_escaped(out, &v.mount_root);
            out.push_str("\",\"fs_kind\":\"");
            out.push_str(v.fs_kind.as_str());
            out.push_str("\",\"label\":\"");
            push_json_escaped(out, &v.label);
            out.push_str("\",\"writable\":");
            out.push_str(if v.writable { "true" } else { "false" });
            out.push_str(",\"state\":\"");
            out.push_str(v.state.as_str());
            out.push_str("\"}");
        }
        out.push_str("]}\n");
    }

    /// Streams all tracked VFS grants JSON into `out`.
    pub fn write_grants_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(64 + self.grants.len().saturating_mul(180));
        out.push_str("{\"ok\":true,\"grants\":[");
        for (i, g) in self.grants.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_single_grant_json_into(out, g);
        }
        out.push_str("]}\n");
    }

    fn validate_live_grant(
        &self,
        grant_id: GrantId,
        consumer: &str,
    ) -> Result<&VfsGrant, UnifiedVfsError> {
        let grant = self
            .grants
            .iter()
            .find(|g| g.id == grant_id)
            .ok_or(UnifiedVfsError::GrantNotFound)?;
        if grant.revoked {
            return Err(UnifiedVfsError::GrantRevoked);
        }
        if grant.consumer != consumer {
            return Err(UnifiedVfsError::ScopeDenied);
        }
        Ok(grant)
    }

    fn validate_handle_access(
        &self,
        handle_id: HandleId,
        consumer: &str,
    ) -> Result<(String, bool), UnifiedVfsError> {
        let handle = self
            .handles
            .iter()
            .find(|h| h.id == handle_id)
            .ok_or(UnifiedVfsError::HandleNotFound)?;
        let grant = self
            .grants
            .iter()
            .find(|g| g.id == handle.grant_id)
            .ok_or(UnifiedVfsError::GrantNotFound)?;
        if grant.revoked {
            return Err(UnifiedVfsError::GrantRevoked);
        }
        if grant.consumer != consumer {
            return Err(UnifiedVfsError::ScopeDenied);
        }
        let vol = self
            .volumes
            .iter()
            .find(|v| v.id == handle.volume_id)
            .ok_or(UnifiedVfsError::VolumeNotFound)?;
        if vol.state == VolumeState::Removed {
            return Err(UnifiedVfsError::VolumeRemoved);
        }
        if handle.closed
            || grant.generation != handle.grant_generation
            || vol.generation != handle.volume_generation
        {
            return Err(UnifiedVfsError::HandleStale);
        }
        let host_path = join_host_path(&vol.mount_root, &handle.rel_path);
        if is_denied_vfs_secret(&host_path) {
            return Err(UnifiedVfsError::SecretPathDenied);
        }
        Ok((host_path, handle.is_dir))
    }

    fn resolve_grant_path(
        &self,
        grant_id: GrantId,
        consumer: &str,
        virtual_path: &str,
    ) -> Result<(VolumeId, u64, u64, VfsAccessRights, String, String), UnifiedVfsError> {
        let grant = self.validate_live_grant(grant_id, consumer)?;
        match &grant.scope {
            VfsGrantScope::SinglePath {
                volume_id,
                rel_path,
                is_dir,
            } => {
                let vol = self
                    .volumes
                    .iter()
                    .find(|v| v.id == *volume_id)
                    .ok_or(UnifiedVfsError::VolumeNotFound)?;
                if vol.state == VolumeState::Removed {
                    return Err(UnifiedVfsError::VolumeRemoved);
                }
                let sub = normalize_rel_path(virtual_path, true)?;
                let final_rel = if !*is_dir {
                    if !sub.is_empty() && !sub.eq_ignore_ascii_case(rel_path) {
                        return Err(UnifiedVfsError::ScopeDenied);
                    }
                    rel_path.clone()
                } else if sub.is_empty() {
                    rel_path.clone()
                } else if rel_path.is_empty() {
                    sub
                } else {
                    let mut combined = String::with_capacity(rel_path.len() + 1 + sub.len());
                    combined.push_str(rel_path);
                    combined.push('/');
                    combined.push_str(&sub);
                    combined
                };
                let host_path = join_host_path(&vol.mount_root, &final_rel);
                if is_denied_vfs_secret(&host_path) {
                    return Err(UnifiedVfsError::SecretPathDenied);
                }
                Ok((
                    vol.id,
                    vol.generation,
                    grant.generation,
                    grant.rights,
                    final_rel,
                    host_path,
                ))
            }
            VfsGrantScope::UnifiedMount { allowed_volumes } => {
                let norm = normalize_rel_path(virtual_path, false)?;
                let (vol_seg, tail) = match norm.split_once('/') {
                    Some((v, rest)) => (v, rest),
                    None => (norm.as_str(), ""),
                };
                let mut root = String::with_capacity(1 + vol_seg.len());
                root.push('/');
                root.push_str(vol_seg);
                let vol = self
                    .volumes
                    .iter()
                    .find(|v| v.mount_root.eq_ignore_ascii_case(&root))
                    .ok_or(UnifiedVfsError::ScopeDenied)?;
                if !allowed_volumes.contains(&vol.id) {
                    return Err(UnifiedVfsError::ScopeDenied);
                }
                if vol.state == VolumeState::Removed {
                    return Err(UnifiedVfsError::VolumeRemoved);
                }
                let rel = String::from(tail);
                let host_path = join_host_path(&vol.mount_root, &rel);
                if is_denied_vfs_secret(&host_path) {
                    return Err(UnifiedVfsError::SecretPathDenied);
                }
                Ok((
                    vol.id,
                    vol.generation,
                    grant.generation,
                    grant.rights,
                    rel,
                    host_path,
                ))
            }
        }
    }
}

/// Writes one grant JSON object into `out` (appending without clearing `out`).
pub fn write_single_grant_json_into(out: &mut String, g: &VfsGrant) {
    out.push_str("{\"grant_id\":\"");
    push_u64_dec(out, g.id.0);
    out.push_str("\",\"consumer\":\"");
    push_json_escaped(out, &g.consumer);
    out.push_str("\",\"generation\":");
    push_u64_dec(out, g.generation);
    out.push_str(",\"rights\":\"");
    out.push_str(g.rights.as_str());
    out.push_str("\",\"revoked\":");
    out.push_str(if g.revoked { "true" } else { "false" });
    match &g.scope {
        VfsGrantScope::SinglePath {
            volume_id,
            rel_path,
            is_dir,
        } => {
            out.push_str(",\"mode\":\"path\",\"volume_id\":\"");
            push_u64_dec(out, volume_id.0);
            out.push_str("\",\"path\":\"");
            push_json_escaped(out, rel_path);
            out.push_str("\",\"is_dir\":");
            out.push_str(if *is_dir { "true" } else { "false" });
        }
        VfsGrantScope::UnifiedMount { allowed_volumes } => {
            out.push_str(",\"mode\":\"unified\",\"volumes\":[");
            for (i, vid) in allowed_volumes.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                push_u64_dec(out, vid.0);
                out.push('"');
            }
            out.push(']');
        }
    }
    out.push('}');
}

/// Streams an [`OpenHandle`] JSON response into `out`.
pub fn write_handle_json_into(out: &mut String, h: &OpenHandle) {
    out.clear();
    out.reserve(192);
    out.push_str("{\"ok\":true,\"handle_id\":\"");
    push_u64_dec(out, h.id.0);
    out.push_str("\",\"grant_id\":\"");
    push_u64_dec(out, h.grant_id.0);
    out.push_str("\",\"grant_generation\":");
    push_u64_dec(out, h.grant_generation);
    out.push_str(",\"volume_id\":\"");
    push_u64_dec(out, h.volume_id.0);
    out.push_str("\",\"volume_generation\":");
    push_u64_dec(out, h.volume_generation);
    out.push_str(",\"path\":\"");
    push_json_escaped(out, &h.rel_path);
    out.push_str("\",\"is_dir\":");
    out.push_str(if h.is_dir { "true" } else { "false" });
    out.push_str(",\"rights\":\"");
    out.push_str(h.rights.as_str());
    out.push_str("\"}\n");
}

/// Streams a directory entry list JSON response into `out`.
pub fn write_dir_entries_json_into(out: &mut String, entries: &[UnifiedDirEntry]) {
    out.clear();
    out.reserve(48 + entries.len().saturating_mul(64));
    out.push_str("{\"ok\":true,\"entries\":[");
    for (i, e) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":\"");
        push_json_escaped(out, &e.name);
        out.push_str("\",\"is_dir\":");
        out.push_str(if e.is_dir { "true" } else { "false" });
        out.push_str(",\"size\":");
        push_u64_dec(out, e.size);
        out.push('}');
    }
    out.push_str("]}\n");
}

fn grant_touches_volume(scope: &VfsGrantScope, vol_id: VolumeId) -> bool {
    match scope {
        VfsGrantScope::SinglePath { volume_id, .. } => *volume_id == vol_id,
        VfsGrantScope::UnifiedMount { allowed_volumes } => allowed_volumes.contains(&vol_id),
    }
}

fn validate_consumer(consumer: &str) -> Result<(), UnifiedVfsError> {
    let bytes = consumer.as_bytes();
    if bytes.is_empty()
        || bytes.len() > 64
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-' | b'.' | b':'))
    {
        return Err(UnifiedVfsError::InvalidConsumer);
    }
    Ok(())
}

fn normalize_mount_root(raw: &str) -> Result<String, UnifiedVfsError> {
    let trimmed = raw.trim().trim_end_matches('/');
    let stripped = trimmed.trim_start_matches('/');
    if stripped.is_empty()
        || stripped.len() > 32
        || stripped.contains('/')
        || !stripped
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(UnifiedVfsError::InvalidPath);
    }
    let mut out = String::with_capacity(1 + stripped.len());
    out.push('/');
    for b in stripped.bytes() {
        out.push(b.to_ascii_lowercase() as char);
    }
    Ok(out)
}

fn normalize_rel_path(raw: &str, allow_empty: bool) -> Result<String, UnifiedVfsError> {
    if raw.len() > MAX_UNIFIED_PATH_BYTES {
        return Err(UnifiedVfsError::InvalidPath);
    }
    if raw
        .bytes()
        .any(|b| b < 0x20 || b == 0x7f || b == b'\\' || b == b':')
    {
        return Err(UnifiedVfsError::InvalidPath);
    }
    let trimmed = raw.trim_matches('/');
    if trimmed.is_empty() {
        return if allow_empty {
            Ok(String::new())
        } else {
            Err(UnifiedVfsError::InvalidPath)
        };
    }
    let mut out = String::with_capacity(trimmed.len());
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(UnifiedVfsError::InvalidPath);
        }
        if !out.is_empty() {
            out.push('/');
        }
        out.push_str(seg);
    }
    Ok(out)
}

fn join_host_path(mount_root: &str, rel_path: &str) -> String {
    if rel_path.is_empty() {
        let mut out = String::with_capacity(mount_root.len() + 1);
        out.push_str(mount_root);
        out.push('/');
        return out;
    }
    let mut out = String::with_capacity(mount_root.len() + 1 + rel_path.len());
    out.push_str(mount_root);
    out.push('/');
    out.push_str(rel_path);
    out
}

fn is_denied_vfs_secret(path: &str) -> bool {
    if is_restricted_secret_path(path) {
        return true;
    }
    path.split('/').any(|seg| {
        seg.eq_ignore_ascii_case("WIFI.DAT")
            || seg.eq_ignore_ascii_case("WIFI.BAK")
            || seg.eq_ignore_ascii_case("STORE.KEY")
            || seg.eq_ignore_ascii_case("STORE.BAK")
            || seg.eq_ignore_ascii_case("LOCK.KEY")
            || seg.eq_ignore_ascii_case("LOCK.BAK")
            || seg.eq_ignore_ascii_case("LOCKTRY.DAT")
            || seg.eq_ignore_ascii_case("LOCKTRY.BAK")
            || seg.eq_ignore_ascii_case("CRANCFG.DAT")
            || seg.eq_ignore_ascii_case("VRHOST.KEY")
            || seg.eq_ignore_ascii_case("API.TOK")
            || seg.eq_ignore_ascii_case("TOKEN.DAT")
    })
}

fn filter_secret_entries(
    parent_host_path: &str,
    raw: Vec<UnifiedDirEntry>,
) -> Vec<UnifiedDirEntry> {
    let base = parent_host_path.trim_end_matches('/');
    let mut out = Vec::with_capacity(raw.len());
    let mut probe = String::with_capacity(base.len() + 64);
    for entry in raw {
        probe.clear();
        probe.push_str(base);
        probe.push('/');
        probe.push_str(&entry.name);
        if !is_denied_vfs_secret(&probe) {
            out.push(entry);
        }
    }
    out
}

fn stable_volume_id(fs_kind: VolumeFsKind, mount_root: &str) -> VolumeId {
    let mut h = Sha256::new();
    h.update(b"CRVFS-VOL-v1");
    h.update(fs_kind.as_str().as_bytes());
    h.update([0]);
    h.update(mount_root.as_bytes());
    let digest = h.finalize();
    let raw = u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    VolumeId(if raw == 0 { 1 } else { raw })
}
