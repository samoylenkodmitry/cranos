#![forbid(unsafe_code)]
//! Per-volume safe-trash retention, collision-safe undelete restore, protected system-path shield,
//! cross-container isolation, and `CRNTRH01` CRC32 policy persistence (`#7`, `#274`, `#1`).

use alloc::{string::String, vec::Vec};
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Magic header for serialized CranOS trash retention policy (`CRNTRH01`).
pub const TRASH_CODEC_MAGIC: &[u8; 8] = b"CRNTRH01";
/// Wire format version for [`TRASH_CODEC_MAGIC`].
pub const TRASH_CODEC_VERSION: u16 = 1;
/// Exact encoded byte length of one `CRNTRH01` frame.
pub const TRASH_CODEC_LEN: usize = 24;
/// Minimum allowed trash retention window in days (`1` day).
pub const MIN_RETENTION_DAYS: u16 = 1;
/// Maximum allowed trash retention window in days (`365` days).
pub const MAX_RETENTION_DAYS: u16 = 365;
/// Default trash retention window in days (`30` days).
pub const DEFAULT_RETENTION_DAYS: u16 = 30;
/// Default per-volume trash capacity cap in MiB (`1024` MiB = `1 GiB`).
pub const DEFAULT_MAX_TRASH_MIB_PER_VOLUME: u32 = 1_024;
/// Maximum configurable per-volume trash capacity cap in MiB (`1 TiB`).
pub const MAX_TRASH_MIB_PER_VOLUME: u32 = 1_048_576;
/// Maximum volumes registered concurrently inside [`TrashEngine`].
pub const MAX_TRASH_VOLUMES: usize = 16;
/// Maximum trashed entries retained inside [`TrashEngine`].
pub const MAX_TRASH_ENTRIES: usize = 256;
/// Maximum path length accepted for trash authorization and ledger tracking.
pub const MAX_TRASH_PATH_BYTES: usize = 256;

const SECS_PER_DAY: u64 = 86_400;

/// Stable non-zero volume identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VolumeId(pub u32);

/// Stable non-zero trash entry identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrashEntryId(pub u64);

/// Principal requesting a trash, undelete, or purge operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrashPrincipal {
    /// Privileged desktop owner (e.g., native File Manager confirmed action).
    HostOwner,
    /// Isolated native Ring-3 CranOS application.
    NativeApp(u32),
    /// Sandboxed Linux or Windows container guest.
    Container(u32),
}

/// Metadata descriptor for a mounted volume managed by [`TrashEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumePolicySpec {
    /// Stable non-zero volume ID.
    pub id: VolumeId,
    /// Optional per-volume trash quota override in bytes (`None` derives from policy MiB cap).
    pub max_trash_bytes_override: Option<u64>,
    /// True for immutable/read-only volumes where trash/restore mutations fail closed.
    pub read_only: bool,
}

impl VolumePolicySpec {
    /// Constructs a writable volume policy using the global per-volume MiB ceiling.
    pub const fn writable(id: VolumeId) -> Self {
        Self {
            id,
            max_trash_bytes_override: None,
            read_only: false,
        }
    }
}

/// Registered trash ledger item tied strictly to its origin volume and principal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrashEntry {
    /// Unique non-zero trash identifier.
    pub id: TrashEntryId,
    /// Origin volume where the file resides in `.Trash`.
    pub volume_id: VolumeId,
    /// Owning principal that deleted the item.
    pub owner: TrashPrincipal,
    /// Canonical normalized volume-relative original path.
    pub original_path: String,
    /// Original file byte size charged against the volume's trash quota.
    pub size_bytes: u64,
    /// Deletion timestamp (Unix seconds).
    pub deleted_at_secs: u64,
    /// Content integrity digest recorded at deletion time.
    pub content_sha256: [u8; 32],
}

/// Collision-safe target path chosen when restoring an entry onto its origin volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestoreDecision {
    /// Original path is vacant; restore directly to `original_path`.
    RestoreToOriginal {
        /// Origin volume ID (strictly equals `entry.volume_id`).
        volume_id: VolumeId,
        /// Target restore path.
        target_path: String,
    },
    /// Original path is occupied by a newer file; restore with collision-free suffix without clobbering.
    RestoreWithSuffix {
        /// Origin volume ID (strictly equals `entry.volume_id`).
        volume_id: VolumeId,
        /// Collision-free suffixed path.
        restored_path: String,
    },
}

/// Summary of entries removed during retention/quota auto-prune or `empty_all_trash`.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct PrunePlan {
    /// Entry IDs removed for exceeding retention window.
    pub expired_pruned: Vec<TrashEntryId>,
    /// Entry IDs removed oldest-first to stay within per-volume trash quota.
    pub quota_pruned: Vec<TrashEntryId>,
    /// Entry IDs purged explicitly (e.g., via confirmed `empty_all_trash`).
    pub explicit_purged: Vec<TrashEntryId>,
    /// Total bytes reclaimed across all pruned/purged entries.
    pub freed_bytes: u64,
}

impl PrunePlan {
    /// Clears all recorded IDs and counters while preserving vector heap capacities.
    pub fn clear_keep_capacity(&mut self) {
        self.expired_pruned.clear();
        self.quota_pruned.clear();
        self.explicit_purged.clear();
        self.freed_bytes = 0;
    }
}

/// Persistent policy configuration encoded as CRC32-authenticated `CRNTRH01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrashPolicyConfig {
    /// When `true`, safe trash is active; when `false`, trash operations bypass ledger storage.
    pub trash_enabled: bool,
    /// Maximum age in days (`1..=365`, default `30`) before expired entries are auto-pruned.
    pub retention_days: u16,
    /// Maximum trash bytes per volume in MiB (`1..=1_048_576`, default `1024`).
    pub max_trash_mib_per_volume: u32,
    /// Automatically evict oldest trashed items on a volume to admit new deletions within quota.
    pub auto_prune_on_quota: bool,
    /// Require explicit `confirmed == true` for `empty_all_trash`.
    pub require_confirm_empty: bool,
    /// Forbid `empty_all_trash` whenever the desktop lock screen is active.
    pub block_empty_while_locked: bool,
}

impl TrashPolicyConfig {
    /// Safe daily-driver defaults (enabled, 30-day retention, 1 GiB/volume, confirm + lock guard).
    pub const fn default_const() -> Self {
        Self {
            trash_enabled: true,
            retention_days: DEFAULT_RETENTION_DAYS,
            max_trash_mib_per_volume: DEFAULT_MAX_TRASH_MIB_PER_VOLUME,
            auto_prune_on_quota: true,
            require_confirm_empty: true,
            block_empty_while_locked: true,
        }
    }

    /// Validates all retention and quota bounds.
    pub const fn validate(&self) -> Result<(), TrashError> {
        if self.retention_days < MIN_RETENTION_DAYS || self.retention_days > MAX_RETENTION_DAYS {
            return Err(TrashError::InvalidConfig);
        }
        if self.max_trash_mib_per_volume == 0
            || self.max_trash_mib_per_volume > MAX_TRASH_MIB_PER_VOLUME
        {
            return Err(TrashError::InvalidConfig);
        }
        Ok(())
    }

    /// Encodes this policy into a fixed 24-byte `CRNTRH01` frame with trailing IEEE CRC32.
    pub fn encode(&self) -> Result<[u8; TRASH_CODEC_LEN], TrashError> {
        self.validate()?;
        let mut out = [0u8; TRASH_CODEC_LEN];
        out[..8].copy_from_slice(TRASH_CODEC_MAGIC);
        out[8..10].copy_from_slice(&TRASH_CODEC_VERSION.to_le_bytes());
        let flags: u8 = u8::from(self.trash_enabled)
            | (u8::from(self.auto_prune_on_quota) << 1)
            | (u8::from(self.require_confirm_empty) << 2)
            | (u8::from(self.block_empty_while_locked) << 3);
        out[10] = flags;
        out[12..14].copy_from_slice(&self.retention_days.to_le_bytes());
        out[16..20].copy_from_slice(&self.max_trash_mib_per_volume.to_le_bytes());
        let crc = crc32_ieee(&out[..20]);
        out[20..24].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Validates magic, version, length, reserved bytes/bits, ranges, and CRC32 fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, TrashError> {
        if bytes.len() != TRASH_CODEC_LEN {
            return Err(TrashError::InvalidCodecLength);
        }
        if &bytes[..8] != TRASH_CODEC_MAGIC {
            return Err(TrashError::BadMagic);
        }
        if u16::from_le_bytes([bytes[8], bytes[9]]) != TRASH_CODEC_VERSION {
            return Err(TrashError::UnsupportedVersion);
        }
        let expected_crc = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if crc32_ieee(&bytes[..20]) != expected_crc {
            return Err(TrashError::ChecksumMismatch);
        }
        let flags = bytes[10];
        if flags & !0b1111 != 0 || bytes[11] != 0 || bytes[14..16] != [0, 0] {
            return Err(TrashError::CorruptPayload);
        }
        let retention_days = u16::from_le_bytes([bytes[12], bytes[13]]);
        let max_trash_mib_per_volume =
            u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let cfg = Self {
            trash_enabled: (flags & 1) != 0,
            retention_days,
            max_trash_mib_per_volume,
            auto_prune_on_quota: (flags & (1 << 1)) != 0,
            require_confirm_empty: (flags & (1 << 2)) != 0,
            block_empty_while_locked: (flags & (1 << 3)) != 0,
        };
        cfg.validate().map_err(|_| TrashError::CorruptPayload)?;
        Ok(cfg)
    }

    /// Fail-closed decoder returning [`Self::default_const()`] on any invalid buffer.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_else(|_| Self::default_const())
    }
}

impl Default for TrashPolicyConfig {
    fn default() -> Self {
        Self::default_const()
    }
}

/// Errors returned by protected-path shield, trash/restore operations, and codec decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrashError {
    /// Zero volume or entry identifier rejected.
    InvalidId,
    /// Path is empty, too long, contains NUL/control/bidi characters, or attempts `..` traversal.
    InvalidPath,
    /// Target path is boot-critical or system-protected (root, `/esp/EFI/cranos/*`, `snapshots.img`, etc.).
    ProtectedSystemPath,
    /// Volume ID is not registered in [`TrashEngine`].
    VolumeNotFound,
    /// Volume ID already registered.
    VolumeAlreadyExists,
    /// Volume is mounted read-only.
    ReadOnlyVolume,
    /// Item exceeds per-volume trash capacity even after auto-prune.
    ExceedsTrashQuota,
    /// Fixed capacity reached.
    CapacityExceeded,
    /// Trash entry ID not found.
    EntryNotFound,
    /// Caller lacks authority to view, restore, or purge another principal's entry.
    CrossPrincipalAccessDenied,
    /// Attempted to restore a trashed item onto a different volume than its origin volume.
    CrossVolumeRestoreForbidden,
    /// `empty_all_trash` rejected because lock screen is engaged.
    LockedScreenBlocked,
    /// `empty_all_trash` requires explicit `HostOwner` confirmation.
    OwnerConfirmationRequired,
    /// Policy field outside valid retention/quota bounds.
    InvalidConfig,
    /// `CRNTRH01` frame length is not 24 bytes.
    InvalidCodecLength,
    /// Header does not start with `CRNTRH01`.
    BadMagic,
    /// Unsupported `CRNTRH01` version.
    UnsupportedVersion,
    /// `CRNTRH01` CRC32 mismatch.
    ChecksumMismatch,
    /// Reserved byte/bit non-zero or out-of-range value inside `CRNTRH01`.
    CorruptPayload,
}

impl fmt::Display for TrashError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId => f.write_str("invalid zero identifier"),
            Self::InvalidPath => f.write_str("invalid or unsafe file path"),
            Self::ProtectedSystemPath => {
                f.write_str("cannot trash or delete protected system path")
            }
            Self::VolumeNotFound => f.write_str("target volume not registered"),
            Self::VolumeAlreadyExists => f.write_str("volume already registered"),
            Self::ReadOnlyVolume => f.write_str("cannot modify read-only volume"),
            Self::ExceedsTrashQuota => f.write_str("file size exceeds volume trash quota"),
            Self::CapacityExceeded => f.write_str("trash engine capacity exceeded"),
            Self::EntryNotFound => f.write_str("trash entry not found"),
            Self::CrossPrincipalAccessDenied => f.write_str("cross-principal trash access denied"),
            Self::CrossVolumeRestoreForbidden => {
                f.write_str("cannot restore trash entry across different volumes")
            }
            Self::LockedScreenBlocked => f.write_str("cannot empty trash while screen is locked"),
            Self::OwnerConfirmationRequired => {
                f.write_str("empty_all_trash requires explicit host owner confirmation")
            }
            Self::InvalidConfig => f.write_str("invalid trash retention or quota configuration"),
            Self::InvalidCodecLength => f.write_str("invalid CRNTRH01 payload length"),
            Self::BadMagic => f.write_str("bad CRNTRH01 magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNTRH01 version"),
            Self::ChecksumMismatch => f.write_str("CRNTRH01 CRC32 checksum mismatch"),
            Self::CorruptPayload => f.write_str("corrupt CRNTRH01 payload"),
        }
    }
}

/// Summary snapshot of [`TrashEngine`] state for status surfaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrashEngineSnapshot {
    /// Registered volume count.
    pub registered_volumes: usize,
    /// Total active entries currently retained across all volumes.
    pub total_entries: usize,
    /// Combined trashed bytes retained across all volumes.
    pub total_bytes: u64,
    /// Live lock-screen flag blocking unauthenticated empty operations.
    pub lock_screen_active: bool,
    /// Active retention/quota configuration.
    pub policy: TrashPolicyConfig,
}

/// Zero-allocation protected-path check rejecting roots, `/esp/EFI/cranos/*`, `STORAGE.CPO`,
/// `cranos.efi`, `/cranos/snapshots.img`, `LOCK.KEY`, `STORE.KEY`, `LINUX.CFG`, traversal, and
/// malformed/control/bidi paths.
pub fn is_protected_system_path(raw: &str) -> bool {
    let Ok(trimmed) = validate_and_strip_scheme(raw) else {
        return true;
    };
    is_protected_normalized_slice(trimmed)
}

/// Unified safe-trash ledger, isolation enforcer, and collision-safe undelete engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrashEngine {
    volumes: Vec<VolumePolicySpec>,
    entries: Vec<TrashEntry>,
    policy: TrashPolicyConfig,
    lock_screen_active: bool,
    next_entry_id: u64,
}

impl TrashEngine {
    /// Creates an empty [`TrashEngine`] with conservative retention and isolation defaults.
    pub fn new() -> Self {
        Self {
            volumes: Vec::new(),
            entries: Vec::new(),
            policy: TrashPolicyConfig::default_const(),
            lock_screen_active: false,
            next_entry_id: 1,
        }
    }

    /// Creates a [`TrashEngine`] with a validated custom policy.
    pub fn with_policy(policy: TrashPolicyConfig) -> Result<Self, TrashError> {
        policy.validate()?;
        Ok(Self {
            policy,
            ..Self::new()
        })
    }

    /// Active [`TrashPolicyConfig`].
    pub const fn policy(&self) -> TrashPolicyConfig {
        self.policy
    }

    /// Updates policy settings after validating retention/quota bounds.
    pub fn set_policy(&mut self, policy: TrashPolicyConfig) -> Result<(), TrashError> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Atomically restores policy from a `CRNTRH01` frame.
    pub fn apply_codec(&mut self, bytes: &[u8]) -> Result<(), TrashError> {
        let cfg = TrashPolicyConfig::decode(bytes)?;
        self.policy = cfg;
        Ok(())
    }

    /// Updates whether the desktop lock screen is currently engaged.
    pub fn set_lock_screen_active(&mut self, locked: bool) {
        self.lock_screen_active = locked;
    }

    /// Registers a volume with [`TrashEngine`].
    pub fn register_volume(&mut self, spec: VolumePolicySpec) -> Result<(), TrashError> {
        if spec.id.0 == 0 {
            return Err(TrashError::InvalidId);
        }
        if self.volumes.iter().any(|v| v.id == spec.id) {
            return Err(TrashError::VolumeAlreadyExists);
        }
        if self.volumes.len() >= MAX_TRASH_VOLUMES {
            return Err(TrashError::CapacityExceeded);
        }
        self.volumes.push(spec);
        Ok(())
    }

    /// Zero-allocation authorization check verifying volume, path safety, system-path shield, and quota fit.
    pub fn authorize_trash_op(
        &self,
        _principal: TrashPrincipal,
        volume_id: VolumeId,
        raw_path: &str,
        size_bytes: u64,
    ) -> Result<(), TrashError> {
        if volume_id.0 == 0 {
            return Err(TrashError::InvalidId);
        }
        let vol = self
            .volumes
            .iter()
            .find(|v| v.id == volume_id)
            .ok_or(TrashError::VolumeNotFound)?;
        if vol.read_only {
            return Err(TrashError::ReadOnlyVolume);
        }
        let stripped = validate_and_strip_scheme(raw_path)?;
        if is_protected_normalized_slice(stripped) {
            return Err(TrashError::ProtectedSystemPath);
        }
        let max_bytes = self.volume_quota_bytes(vol);
        if size_bytes > max_bytes {
            return Err(TrashError::ExceedsTrashQuota);
        }
        if !self.policy.auto_prune_on_quota {
            let cur = self.volume_used_bytes(volume_id);
            if cur.saturating_add(size_bytes) > max_bytes {
                return Err(TrashError::ExceedsTrashQuota);
            }
        }
        Ok(())
    }

    /// Moves a file onto its origin volume's safe-trash ledger into a caller-reusable `plan`
    /// with zero plan-vector reallocations once `plan` has capacity.
    #[expect(clippy::too_many_arguments)]
    pub fn move_to_trash_into(
        &mut self,
        owner: TrashPrincipal,
        volume_id: VolumeId,
        raw_path: &str,
        size_bytes: u64,
        deleted_at_secs: u64,
        content_sha256: [u8; 32],
        plan: &mut PrunePlan,
    ) -> Result<TrashEntryId, TrashError> {
        self.authorize_trash_op(owner, volume_id, raw_path, size_bytes)?;
        self.prune_expired_into(deleted_at_secs, plan);
        let vol = self
            .volumes
            .iter()
            .find(|v| v.id == volume_id)
            .ok_or(TrashError::VolumeNotFound)?;
        let max_bytes = self.volume_quota_bytes(vol);

        let mut used = self.volume_used_bytes(volume_id);
        while used.saturating_add(size_bytes) > max_bytes {
            if !self.policy.auto_prune_on_quota {
                return Err(TrashError::ExceedsTrashQuota);
            }
            let Some(freed) = self.evict_oldest_on_volume(volume_id, plan) else {
                return Err(TrashError::ExceedsTrashQuota);
            };
            used -= freed;
        }
        if self.entries.len() >= MAX_TRASH_ENTRIES
            && (!self.policy.auto_prune_on_quota
                || self.evict_oldest_on_volume(volume_id, plan).is_none())
        {
            return Err(TrashError::CapacityExceeded);
        }

        let normalized = normalize_volume_path(raw_path)?;
        let id = TrashEntryId(self.next_entry_id);
        self.next_entry_id = self.next_entry_id.saturating_add(1);
        self.entries.push(TrashEntry {
            id,
            volume_id,
            owner,
            original_path: normalized,
            size_bytes,
            deleted_at_secs,
            content_sha256,
        });
        Ok(id)
    }

    /// Moves a file onto its origin volume's safe-trash ledger, applying retention/quota auto-prune
    /// when configured and enforcing protected-path and quota invariants.
    pub fn move_to_trash(
        &mut self,
        owner: TrashPrincipal,
        volume_id: VolumeId,
        raw_path: &str,
        size_bytes: u64,
        deleted_at_secs: u64,
        content_sha256: [u8; 32],
    ) -> Result<(TrashEntryId, PrunePlan), TrashError> {
        let mut plan = PrunePlan::default();
        let id = self.move_to_trash_into(
            owner,
            volume_id,
            raw_path,
            size_bytes,
            deleted_at_secs,
            content_sha256,
            &mut plan,
        )?;
        Ok((id, plan))
    }

    /// Visits visible entries for `caller` with zero heap allocations and without retaining any
    /// lifetime borrow across iterations.
    pub fn visit_entries(&self, caller: TrashPrincipal, mut on_entry: impl FnMut(&TrashEntry)) {
        for entry in &self.entries {
            if principal_can_access(caller, entry.owner) {
                on_entry(entry);
            }
        }
    }

    /// Appends visible entry IDs for `caller` directly into `out` with zero heap allocations once
    /// `out` has capacity.
    pub fn list_entry_ids_into(&self, caller: TrashPrincipal, out: &mut Vec<TrashEntryId>) {
        out.clear();
        for entry in &self.entries {
            if principal_can_access(caller, entry.owner) {
                out.push(entry.id);
            }
        }
    }

    /// Appends visible entries for `caller` directly into `out` with zero heap allocations once
    /// `out` has capacity.
    pub fn list_entries_into<'a>(&'a self, caller: TrashPrincipal, out: &mut Vec<&'a TrashEntry>) {
        out.clear();
        for entry in &self.entries {
            if principal_can_access(caller, entry.owner) {
                out.push(entry);
            }
        }
    }

    /// Lists trashed entries visible to `caller`, enforcing strict cross-principal isolation.
    pub fn list_entries(&self, caller: TrashPrincipal) -> Vec<&TrashEntry> {
        let mut out = Vec::with_capacity(self.entries.len());
        self.list_entries_into(caller, &mut out);
        out
    }

    /// Plans a collision-safe same-volume restore into `out_path` without allocating when
    /// `out_path` has capacity, returning `(volume_id, used_suffix)`.
    pub fn plan_restore_into(
        &self,
        caller: TrashPrincipal,
        entry_id: TrashEntryId,
        target_volume: VolumeId,
        original_path_exists: bool,
        out_path: &mut String,
    ) -> Result<(VolumeId, bool), TrashError> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.id == entry_id)
            .ok_or(TrashError::EntryNotFound)?;
        if !principal_can_access(caller, entry.owner) {
            return Err(TrashError::CrossPrincipalAccessDenied);
        }
        if target_volume != entry.volume_id {
            return Err(TrashError::CrossVolumeRestoreForbidden);
        }
        let vol = self
            .volumes
            .iter()
            .find(|v| v.id == target_volume)
            .ok_or(TrashError::VolumeNotFound)?;
        if vol.read_only {
            return Err(TrashError::ReadOnlyVolume);
        }
        out_path.clear();
        if original_path_exists {
            write_suffixed_restore_path_into(&entry.original_path, entry.id, out_path);
            Ok((entry.volume_id, true))
        } else {
            out_path.push_str(&entry.original_path);
            Ok((entry.volume_id, false))
        }
    }

    /// Plans a collision-safe same-volume restore without modifying the trash ledger.
    pub fn plan_restore(
        &self,
        caller: TrashPrincipal,
        entry_id: TrashEntryId,
        target_volume: VolumeId,
        original_path_exists: bool,
    ) -> Result<RestoreDecision, TrashError> {
        let mut path = String::new();
        let (volume_id, suffixed) = self.plan_restore_into(
            caller,
            entry_id,
            target_volume,
            original_path_exists,
            &mut path,
        )?;
        Ok(if suffixed {
            RestoreDecision::RestoreWithSuffix {
                volume_id,
                restored_path: path,
            }
        } else {
            RestoreDecision::RestoreToOriginal {
                volume_id,
                target_path: path,
            }
        })
    }

    /// Executes a verified restore and removes the entry from the trash ledger.
    pub fn commit_restore(
        &mut self,
        caller: TrashPrincipal,
        entry_id: TrashEntryId,
        target_volume: VolumeId,
        original_path_exists: bool,
    ) -> Result<RestoreDecision, TrashError> {
        let decision = self.plan_restore(caller, entry_id, target_volume, original_path_exists)?;
        if let Some(pos) = self.entries.iter().position(|e| e.id == entry_id) {
            self.entries.swap_remove(pos);
        }
        Ok(decision)
    }

    /// Permanently deletes a single entry as its owner (or `HostOwner`).
    pub fn delete_entry(
        &mut self,
        caller: TrashPrincipal,
        entry_id: TrashEntryId,
    ) -> Result<(), TrashError> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.id == entry_id)
            .ok_or(TrashError::EntryNotFound)?;
        if !principal_can_access(caller, self.entries[pos].owner) {
            return Err(TrashError::CrossPrincipalAccessDenied);
        }
        self.entries.swap_remove(pos);
        Ok(())
    }

    /// Runs retention-day expiry and per-volume quota pruning across all volumes into `plan` with
    /// zero heap allocations once `plan` has capacity.
    pub fn apply_retention_and_quota_prune_into(&mut self, now_secs: u64, plan: &mut PrunePlan) {
        self.prune_expired_into(now_secs, plan);
        let mut vols = [VolumePolicySpec::writable(VolumeId(1)); MAX_TRASH_VOLUMES];
        let vol_len = self.volumes.len().min(MAX_TRASH_VOLUMES);
        vols[..vol_len].copy_from_slice(&self.volumes[..vol_len]);
        for vol in &vols[..vol_len] {
            let max_bytes = self.volume_quota_bytes(vol);
            let mut used = self.volume_used_bytes(vol.id);
            while used > max_bytes {
                let Some(freed) = self.evict_oldest_on_volume(vol.id, plan) else {
                    break;
                };
                used -= freed;
            }
        }
    }

    /// Runs retention-day expiry and per-volume quota pruning across all volumes.
    pub fn apply_retention_and_quota_prune(&mut self, now_secs: u64) -> PrunePlan {
        let mut plan = PrunePlan::default();
        self.apply_retention_and_quota_prune_into(now_secs, &mut plan);
        plan
    }

    /// Permanently purges trash entries into `plan` with zero allocations once `plan` has capacity;
    /// strictly restricted to `HostOwner` with explicit confirmation and lock-screen guard.
    pub fn empty_all_trash_into(
        &mut self,
        caller: TrashPrincipal,
        volume_filter: Option<VolumeId>,
        confirmed: bool,
        plan: &mut PrunePlan,
    ) -> Result<(), TrashError> {
        if !matches!(caller, TrashPrincipal::HostOwner) {
            return Err(TrashError::CrossPrincipalAccessDenied);
        }
        if self.lock_screen_active && self.policy.block_empty_while_locked {
            return Err(TrashError::LockedScreenBlocked);
        }
        if self.policy.require_confirm_empty && !confirmed {
            return Err(TrashError::OwnerConfirmationRequired);
        }

        plan.clear_keep_capacity();
        let mut write_idx = 0usize;
        let len = self.entries.len();
        for read_idx in 0..len {
            let matches_vol = volume_filter.is_none_or(|v| v == self.entries[read_idx].volume_id);
            if matches_vol {
                plan.explicit_purged.push(self.entries[read_idx].id);
                plan.freed_bytes = plan
                    .freed_bytes
                    .saturating_add(self.entries[read_idx].size_bytes);
            } else {
                if write_idx != read_idx {
                    self.entries.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        self.entries.truncate(write_idx);
        Ok(())
    }

    /// Permanently purges trash entries; strictly restricted to `HostOwner` with explicit
    /// confirmation and blocked while desktop lock screen is active.
    pub fn empty_all_trash(
        &mut self,
        caller: TrashPrincipal,
        volume_filter: Option<VolumeId>,
        confirmed: bool,
    ) -> Result<PrunePlan, TrashError> {
        let mut plan = PrunePlan::default();
        self.empty_all_trash_into(caller, volume_filter, confirmed, &mut plan)?;
        Ok(plan)
    }

    /// Current trash bytes occupied on `volume_id`.
    pub fn volume_used_bytes(&self, volume_id: VolumeId) -> u64 {
        let mut acc = 0u64;
        for e in &self.entries {
            if e.volume_id == volume_id {
                acc = acc.saturating_add(e.size_bytes);
            }
        }
        acc
    }

    /// Point-in-time [`TrashEngineSnapshot`].
    pub fn snapshot(&self) -> TrashEngineSnapshot {
        let mut total_bytes = 0u64;
        for e in &self.entries {
            total_bytes = total_bytes.saturating_add(e.size_bytes);
        }
        TrashEngineSnapshot {
            registered_volumes: self.volumes.len(),
            total_entries: self.entries.len(),
            total_bytes,
            lock_screen_active: self.lock_screen_active,
            policy: self.policy,
        }
    }

    fn volume_quota_bytes(&self, vol: &VolumePolicySpec) -> u64 {
        vol.max_trash_bytes_override
            .unwrap_or_else(|| u64::from(self.policy.max_trash_mib_per_volume) * 1024 * 1024)
    }

    fn prune_expired_into(&mut self, now_secs: u64, plan: &mut PrunePlan) {
        plan.clear_keep_capacity();
        let ttl = u64::from(self.policy.retention_days).saturating_mul(SECS_PER_DAY);
        let mut write_idx = 0usize;
        let len = self.entries.len();
        for read_idx in 0..len {
            if now_secs.saturating_sub(self.entries[read_idx].deleted_at_secs) >= ttl {
                plan.expired_pruned.push(self.entries[read_idx].id);
                plan.freed_bytes = plan
                    .freed_bytes
                    .saturating_add(self.entries[read_idx].size_bytes);
            } else {
                if write_idx != read_idx {
                    self.entries.swap(write_idx, read_idx);
                }
                write_idx += 1;
            }
        }
        self.entries.truncate(write_idx);
    }

    fn evict_oldest_on_volume(&mut self, volume_id: VolumeId, plan: &mut PrunePlan) -> Option<u64> {
        let mut oldest: Option<(usize, u64, u64)> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            if e.volume_id == volume_id
                && oldest.is_none_or(|(_, t, id)| (e.deleted_at_secs, e.id.0) < (t, id))
            {
                oldest = Some((idx, e.deleted_at_secs, e.id.0));
            }
        }
        let (idx, _, _) = oldest?;
        let evicted = self.entries.swap_remove(idx);
        plan.quota_pruned.push(evicted.id);
        plan.freed_bytes = plan.freed_bytes.saturating_add(evicted.size_bytes);
        Some(evicted.size_bytes)
    }
}

impl Default for TrashEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary of the built-in kernel/runtime selftest (`trash_retention_policy::run_selftest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrashSelftestReport {
    /// Overall pass/fail verdict (`true` iff all subchecks passed).
    pub ok: bool,
    /// Verified case-insensitive and normalized protected system-path denials.
    pub system_shield_ok: bool,
    /// Verified same-volume trash and collision-safe suffix restore.
    pub collision_restore_ok: bool,
    /// Verified strict cross-container isolation and lock/confirmation guards on `empty_all_trash`.
    pub isolation_and_locks_ok: bool,
    /// Verified retention/quota auto-prune and `CRNTRH01` round-trip/tamper rejection.
    pub retention_and_codec_ok: bool,
}

impl TrashSelftestReport {
    /// Writes this report as compact JSON directly into caller buffer `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        let bstr = |v: bool| if v { "true" } else { "false" };
        out.clear();
        out.reserve(140);
        out.push_str("{\"ok\":");
        out.push_str(bstr(self.ok));
        out.push_str(",\"system_shield_ok\":");
        out.push_str(bstr(self.system_shield_ok));
        out.push_str(",\"collision_restore_ok\":");
        out.push_str(bstr(self.collision_restore_ok));
        out.push_str(",\"isolation_and_locks_ok\":");
        out.push_str(bstr(self.isolation_and_locks_ok));
        out.push_str(",\"retention_and_codec_ok\":");
        out.push_str(bstr(self.retention_and_codec_ok));
        out.push_str("}\n");
    }

    /// Serializes this report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(140);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs a deterministic verification suite over safe-trash protection, isolation, and codecs.
pub fn run_selftest() -> TrashSelftestReport {
    let system_shield_ok = is_protected_system_path("/")
        && is_protected_system_path("/esp/EFI/cranos/cranos.efi")
        && is_protected_system_path("/cranos/SNAPSHOTS.IMG/")
        && is_protected_system_path("/cranos//lock.key")
        && is_protected_system_path("/data/../etc/passwd")
        && !is_protected_system_path("/documents/notes.txt");

    let vol1 = VolumeId(1);
    let vol2 = VolumeId(2);
    let mut engine = TrashEngine::new();
    let setup_ok = engine
        .register_volume(VolumePolicySpec::writable(vol1))
        .is_ok()
        && engine
            .register_volume(VolumePolicySpec::writable(vol2))
            .is_ok();

    let moved = engine.move_to_trash(
        TrashPrincipal::Container(1),
        vol1,
        "/docs/report.txt",
        2_048,
        1_700_000_000,
        [0xAA; 32],
    );
    let collision_restore_ok = match moved {
        Ok((eid, _)) => {
            let cross_vol = engine.plan_restore(TrashPrincipal::Container(1), eid, vol2, false)
                == Err(TrashError::CrossVolumeRestoreForbidden);
            let suffix = engine.commit_restore(TrashPrincipal::Container(1), eid, vol1, true);
            setup_ok
                && cross_vol
                && matches!(
                    suffix,
                    Ok(RestoreDecision::RestoreWithSuffix { ref restored_path, .. })
                        if restored_path == "/docs/report.restored-1.txt"
                )
        }
        Err(_) => false,
    };

    let moved2 = engine.move_to_trash(
        TrashPrincipal::Container(1),
        vol1,
        "/docs/private.dat",
        1_024,
        1_700_000_100,
        [0xBB; 32],
    );
    let isolation_and_locks_ok = match moved2 {
        Ok((eid2, _)) => {
            let other_denied = engine.plan_restore(TrashPrincipal::Container(2), eid2, vol1, false)
                == Err(TrashError::CrossPrincipalAccessDenied);
            engine.set_lock_screen_active(true);
            let locked_empty = engine.empty_all_trash(TrashPrincipal::HostOwner, None, true)
                == Err(TrashError::LockedScreenBlocked);
            engine.set_lock_screen_active(false);
            let unconfirmed = engine.empty_all_trash(TrashPrincipal::HostOwner, None, false)
                == Err(TrashError::OwnerConfirmationRequired);
            other_denied && locked_empty && unconfirmed
        }
        Err(_) => false,
    };

    let pruned = engine.apply_retention_and_quota_prune(1_700_000_100 + 31 * SECS_PER_DAY);
    let enc = engine.policy().encode();
    let roundtrip = enc
        .as_ref()
        .ok()
        .and_then(|b| TrashPolicyConfig::decode(b).ok())
        == Some(engine.policy());
    let tamper = enc.ok().is_some_and(|mut b| {
        b[12] ^= 1;
        TrashPolicyConfig::decode(&b) == Err(TrashError::ChecksumMismatch)
    });
    let retention_and_codec_ok = !pruned.expired_pruned.is_empty() && roundtrip && tamper;

    TrashSelftestReport {
        ok: system_shield_ok
            && collision_restore_ok
            && isolation_and_locks_ok
            && retention_and_codec_ok,
        system_shield_ok,
        collision_restore_ok,
        isolation_and_locks_ok,
        retention_and_codec_ok,
    }
}

const fn principal_can_access(caller: TrashPrincipal, owner: TrashPrincipal) -> bool {
    match caller {
        TrashPrincipal::HostOwner => true,
        TrashPrincipal::NativeApp(a) => matches!(owner, TrashPrincipal::NativeApp(b) if a == b),
        TrashPrincipal::Container(a) => matches!(owner, TrashPrincipal::Container(b) if a == b),
    }
}

const fn is_bidi_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn validate_and_strip_scheme(raw: &str) -> Result<&str, TrashError> {
    if raw.is_empty() || raw.len() > MAX_TRASH_PATH_BYTES || raw.trim().is_empty() {
        return Err(TrashError::InvalidPath);
    }
    if raw.is_ascii() {
        for &b in raw.as_bytes() {
            if b < 0x20 || b == 0x7F || b == b'\\' {
                return Err(TrashError::InvalidPath);
            }
        }
    } else {
        for ch in raw.chars() {
            if ch == '\0' || ch.is_control() || is_bidi_format_char(ch) || ch == '\\' {
                return Err(TrashError::InvalidPath);
            }
        }
    }
    let after_scheme = match raw.find(':') {
        Some(colon_idx)
            if raw[..colon_idx]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                && colon_idx > 0 =>
        {
            &raw[colon_idx + 1..]
        }
        Some(_) => return Err(TrashError::InvalidPath),
        None => raw,
    };
    for seg in after_scheme.split('/').filter(|s| !s.is_empty()) {
        if seg == "." || seg == ".." {
            return Err(TrashError::InvalidPath);
        }
    }
    Ok(after_scheme)
}

fn is_protected_normalized_slice(stripped: &str) -> bool {
    let mut segs = stripped.split('/').filter(|s| !s.is_empty());
    let Some(s0) = segs.next() else {
        // Volume root (`/`, `///`, `vol0:/`).
        return true;
    };
    let s1 = segs.next();
    let s2 = segs.next();

    if s0.eq_ignore_ascii_case("esp") {
        if s1.is_none() {
            return true;
        }
        if let Some(a) = s1
            && a.eq_ignore_ascii_case("efi")
            && (s2.is_none()
                || s2.is_some_and(|b| {
                    b.eq_ignore_ascii_case("cranos") || b.eq_ignore_ascii_case("boot")
                }))
        {
            return true;
        }
    }
    if s0.eq_ignore_ascii_case("efi")
        && s1.is_some_and(|a| a.eq_ignore_ascii_case("cranos") || a.eq_ignore_ascii_case("boot"))
    {
        return true;
    }
    if s0.eq_ignore_ascii_case("cranos") && s1.is_none() {
        return true;
    }

    let mut last = s0;
    if let Some(x) = s1 {
        if is_trash_dir_segment(x) {
            return true;
        }
        last = x;
    }
    if let Some(x) = s2 {
        if is_trash_dir_segment(x) {
            return true;
        }
        last = x;
    }
    for x in segs {
        if is_trash_dir_segment(x) {
            return true;
        }
        last = x;
    }
    if is_trash_dir_segment(s0) {
        return true;
    }

    is_protected_filename(last)
}

fn is_trash_dir_segment(seg: &str) -> bool {
    seg.eq_ignore_ascii_case(".trash") || seg.eq_ignore_ascii_case(".cranos-trash")
}

fn is_protected_filename(name: &str) -> bool {
    match name.len() {
        8 => name.eq_ignore_ascii_case("lock.key") || name.eq_ignore_ascii_case("lock.bak"),
        9 => name.eq_ignore_ascii_case("store.key") || name.eq_ignore_ascii_case("linux.cfg"),
        10 => name.eq_ignore_ascii_case("cranos.efi"),
        11 => {
            name.eq_ignore_ascii_case("storage.cpo")
                || name.eq_ignore_ascii_case("bootx64.efi")
                || name.eq_ignore_ascii_case("locktry.dat")
                || name.eq_ignore_ascii_case("crancfg.dat")
                || name.eq_ignore_ascii_case("cranpkg.dat")
        }
        13 => name.eq_ignore_ascii_case("snapshots.img"),
        _ => false,
    }
}

fn normalize_volume_path(raw: &str) -> Result<String, TrashError> {
    let stripped = validate_and_strip_scheme(raw)?;
    let mut out = String::with_capacity(stripped.len() + 1);
    for seg in stripped.split('/').filter(|s| !s.is_empty()) {
        out.push('/');
        out.push_str(seg);
    }
    if out.is_empty() {
        return Err(TrashError::ProtectedSystemPath);
    }
    Ok(out)
}

fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    loop {
        digits[len] = b'0' + (v % 10) as u8;
        len += 1;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let mut ordered = [0u8; 20];
    for i in 0..len {
        ordered[i] = digits[len - 1 - i];
    }
    if let Ok(s) = core::str::from_utf8(&ordered[..len]) {
        out.push_str(s);
    }
}

fn write_suffixed_restore_path_into(orig: &str, entry_id: TrashEntryId, out: &mut String) {
    let slash_pos = orig.rfind('/').map_or(0, |p| p + 1);
    let (dir_prefix, file_name) = orig.split_at(slash_pos);
    out.reserve(orig.len() + 30);
    out.push_str(dir_prefix);
    match file_name.rfind('.') {
        Some(dot) if dot > 0 => {
            let (stem, ext) = file_name.split_at(dot);
            out.push_str(stem);
            out.push_str(".restored-");
            push_u64_dec(out, entry_id.0);
            out.push_str(ext);
        }
        _ => {
            out.push_str(file_name);
            out.push_str(".restored-");
            push_u64_dec(out, entry_id.0);
        }
    }
}
