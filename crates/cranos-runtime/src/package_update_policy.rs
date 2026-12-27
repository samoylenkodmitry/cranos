#![forbid(unsafe_code)]
//! Transactional package and container image update manager, offline-first content-addressed
//! artifact cache, container layer reference-count GC guard, and CRC32-authenticated `CRNPKG01`
//! rollback ledger (Issues #7, #274, #279).
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Enforces strict monotonic phase transitions (`Queued -> Resolving -> VerifiedDigest ->
//!   Staged -> HealthChecked -> Committed`) with atomic rollback from any pre-commit failure,
//!   preserving the active installed revision untouched on digest, signature, staging, power-loss,
//!   or smoke-test failures.
//! - Rejects silent version downgrades unless explicitly authorized by the owner, zero SHA-256
//!   digests, path-traversal package identifiers, and phase-skipping attempts.
//! - Serves verified artifacts from an offline-first content-addressed LRU cache with 0 network
//!   calls when airgapped/offline, failing closed on cache misses without evicting pinned entries.
//! - Prevents deleting any container image layer while referenced by a running/saved container or
//!   installed package revision, while reclaiming orphaned unreferenced staging layers cleanly.

use alloc::{string::String, vec::Vec};
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Transactional package update policy ABI version (`"CRPK"` v1.0).
pub const PACKAGE_UPDATE_POLICY_ABI_VERSION: u64 = 0x4352_504B_0001_0000;
/// Persistent package ledger magic header (`"CRNPKG01"`).
pub const PACKAGE_LEDGER_MAGIC: [u8; 8] = *b"CRNPKG01";
/// Persistent package ledger format version.
pub const PACKAGE_LEDGER_VERSION: u16 = 1;
/// Maximum canonical package identifier byte length.
pub const MAX_PACKAGE_NAME_BYTES: usize = 64;
/// Maximum simultaneously installed packages tracked in the ledger.
pub const MAX_INSTALLED_PACKAGES: usize = 128;
/// Maximum concurrent in-flight update transactions.
pub const MAX_CONCURRENT_TXS: usize = 16;
/// Maximum verified artifacts retained in [`OfflineArtifactCache`].
pub const MAX_OFFLINE_CACHE_ENTRIES: usize = 128;
/// Default offline artifact cache byte quota (2 GiB).
pub const DEFAULT_CACHE_QUOTA_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum tracked container layers in [`LayerRegistry`].
pub const MAX_LAYERS: usize = 256;
/// Maximum containers referencing one layer.
pub const MAX_CONTAINERS_PER_LAYER: usize = 64;

const LEDGER_HEADER_BYTES: usize = 24;
const LEDGER_CRC_BYTES: usize = 4;

/// Monotonic identifier for a transactional package install or upgrade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TxId(pub u64);

/// Unique identifier for a running or saved container referencing image layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerId(pub u64);

/// Content-addressed SHA-256 digest identifying an immutable container image layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerDigest(pub [u8; 32]);

impl LayerDigest {
    /// Returns `true` when the digest is non-zero.
    pub const fn is_valid(self) -> bool {
        let mut i = 0;
        while i < 32 {
            if self.0[i] != 0 {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// Package distribution source classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackageSource {
    /// Native CranOS / Cranpose application package.
    NativeCranOs,
    /// Official Linux distribution repository package.
    LinuxOfficialRepo,
    /// Linux AUR source build package.
    LinuxAurBuild,
    /// Windows compatibility container manifest.
    WindowsManifest,
    /// Local offline bundle / airgapped media package.
    LocalOfflineBundle,
}

impl PackageSource {
    /// Stable lowercase identifier for diagnostics and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeCranOs => "native_cranos",
            Self::LinuxOfficialRepo => "linux_official_repo",
            Self::LinuxAurBuild => "linux_aur_build",
            Self::WindowsManifest => "windows_manifest",
            Self::LocalOfflineBundle => "local_offline_bundle",
        }
    }

    const fn to_u8(self) -> u8 {
        match self {
            Self::NativeCranOs => 1,
            Self::LinuxOfficialRepo => 2,
            Self::LinuxAurBuild => 3,
            Self::WindowsManifest => 4,
            Self::LocalOfflineBundle => 5,
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::NativeCranOs),
            2 => Some(Self::LinuxOfficialRepo),
            3 => Some(Self::LinuxAurBuild),
            4 => Some(Self::WindowsManifest),
            5 => Some(Self::LocalOfflineBundle),
            _ => None,
        }
    }
}

/// Semantic version tuple ordered monotonically (`major`, `minor`, `patch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    /// Major version number.
    pub major: u32,
    /// Minor version number.
    pub minor: u32,
    /// Patch version number.
    pub patch: u32,
}

impl SemVer {
    /// Construct a semantic version tuple.
    pub const fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }
}

/// Reason a pre-commit transaction rolled back atomically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RollbackReason {
    /// Actual artifact SHA-256 did not match expected manifest digest.
    DigestMismatch,
    /// Cryptographic signature verification failed.
    SignatureInvalid,
    /// Staging storage I/O failed before commit.
    StagingIoError,
    /// Post-staging health / smoke check failed.
    HealthCheckFailed,
    /// Power loss or abrupt reboot interrupted an uncommitted transaction.
    PowerLossRecovery,
    /// Owner explicitly requested rollback.
    OwnerRequestedRollback,
    /// Artifact missing from offline cache while airgapped/offline.
    OfflineCacheMiss,
    /// Transaction cancelled before commit.
    Cancelled,
}

/// Strict monotonic lifecycle state of a package update transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageTxState {
    /// Transaction validated and queued.
    Queued,
    /// Artifact resolved from offline cache or fetched from upstream source.
    Resolving,
    /// SHA-256 digest and cryptographic signature verified.
    VerifiedDigest,
    /// Artifact staged into isolated slot without touching active revision.
    Staged,
    /// Staged image/binary passed smoke and health checks.
    HealthChecked,
    /// New revision atomically swapped into active slot.
    Committed,
    /// Transaction aborted cleanly before commit; active revision untouched.
    RolledBack {
        /// Cause of rollback.
        reason: RollbackReason,
    },
}

/// Resolution source returned by [`PackageTxManager::resolve_artifact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveOutcome {
    /// Artifact satisfied directly from [`OfflineArtifactCache`] with 0 network calls.
    OfflineCacheHit,
    /// Artifact fetched over network while online.
    NetworkFetched,
}

/// Parameters required to start a transactional install or upgrade.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BeginTxRequest {
    /// Validated canonical package identifier (no path separators or traversal).
    pub canonical_id: String,
    /// Target semantic version.
    pub target_version: SemVer,
    /// Package distribution source.
    pub source: PackageSource,
    /// Expected non-zero SHA-256 digest of the package artifact.
    pub expected_sha256: [u8; 32],
    /// Optional container image layer digest associated with this revision.
    pub target_layer: Option<LayerDigest>,
    /// Explicit owner override permitting an intentional version downgrade.
    pub allow_owner_downgrade: bool,
}

/// Borrowed parameters for starting a transactional install or upgrade with zero heap allocations
/// once [`PackageTxManager`]'s internal transaction-name pool is warmed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeginTxRequestRef<'a> {
    /// Validated canonical package identifier (no path separators or traversal).
    pub canonical_id: &'a str,
    /// Target semantic version.
    pub target_version: SemVer,
    /// Package distribution source.
    pub source: PackageSource,
    /// Expected non-zero SHA-256 digest of the package artifact.
    pub expected_sha256: [u8; 32],
    /// Optional container image layer digest associated with this revision.
    pub target_layer: Option<LayerDigest>,
    /// Explicit owner override permitting an intentional version downgrade.
    pub allow_owner_downgrade: bool,
}

/// Immutable record of one committed package revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstalledRevision {
    /// Committed semantic version.
    pub version: SemVer,
    /// Origin source of this revision.
    pub source: PackageSource,
    /// Verified SHA-256 artifact digest.
    pub artifact_sha256: [u8; 32],
    /// Optional container image layer pinned by this revision.
    pub layer_digest: Option<LayerDigest>,
    /// Commit timestamp in milliseconds.
    pub installed_at_ms: u64,
    /// Artifact size in bytes.
    pub size_bytes: u64,
}

/// Installed package entry holding its active revision and optional last-known-good rollback slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstalledPackage {
    /// Canonical package identifier.
    pub canonical_id: String,
    /// Currently active revision.
    pub active: InstalledRevision,
    /// Last-known-good revision retained for atomic owner rollback.
    pub previous_good: Option<InstalledRevision>,
}

/// Verified artifact metadata held inside [`OfflineArtifactCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedArtifact {
    /// Canonical package identifier.
    pub canonical_id: String,
    /// Artifact semantic version.
    pub version: SemVer,
    /// Content-addressed SHA-256 digest.
    pub sha256: [u8; 32],
    /// Original package source.
    pub source: PackageSource,
    /// Artifact size in bytes.
    pub size_bytes: u64,
    /// When `true`, LRU eviction will never drop this entry.
    pub pinned: bool,
    /// Most recent access timestamp in milliseconds for LRU eviction.
    pub last_used_ms: u64,
}

/// Reference-counted container image layer entry inside [`LayerRegistry`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerRecord {
    /// Content-addressed SHA-256 layer digest.
    pub digest: LayerDigest,
    /// Layer footprint in bytes.
    pub size_bytes: u64,
    /// Active or saved containers currently pinning this layer.
    pub pinned_containers: Vec<ContainerId>,
}

impl LayerRecord {
    /// Current number of containers referencing this layer.
    pub fn ref_count(&self) -> usize {
        self.pinned_containers.len()
    }
}

/// Summary returned by [`PackageTxManager::gc_unreferenced_layers`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcReport {
    /// Count of unreferenced layers reclaimed.
    pub reclaimed_layers: usize,
    /// Total bytes freed across reclaimed layers.
    pub reclaimed_bytes: u64,
}

/// Fail-closed errors returned by [`PackageTxManager`], [`OfflineArtifactCache`], and
/// [`LayerRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageError {
    /// Package identifier is empty, too long, or contains path traversal / control characters.
    InvalidPackageName,
    /// Expected or actual SHA-256 digest is all zeros.
    InvalidDigest,
    /// Zero artifact or layer byte size supplied.
    InvalidSize,
    /// Silent version downgrade rejected because `allow_owner_downgrade` was false.
    DowngradeDenied,
    /// Transaction state transition attempted out of monotonic order.
    InvalidPhaseTransition,
    /// Another transaction is already active for the same package.
    TransactionAlreadyActive,
    /// Referenced transaction ID does not exist.
    TransactionNotFound,
    /// Referenced installed package does not exist.
    PackageNotFound,
    /// Bounded table capacity reached.
    CapacityExceeded,
    /// Airgapped / offline resolution missed the verified local cache.
    OfflineCacheMiss,
    /// Artifact SHA-256 did not match expected manifest digest (transaction rolled back).
    DigestMismatch,
    /// Artifact cryptographic signature verification failed (transaction rolled back).
    SignatureVerificationFailed,
    /// Staging storage I/O failed (transaction rolled back).
    StagingFailed,
    /// Post-staging health check failed (transaction rolled back).
    HealthCheckFailed,
    /// Cache byte quota cannot accommodate artifact without evicting pinned/referenced items.
    CacheQuotaExceeded,
    /// Layer cannot be deleted because active or saved containers still reference it.
    LayerInUseByContainer {
        /// Number of containers pinning this layer.
        ref_count: usize,
    },
    /// Layer cannot be deleted because an installed package's active or rollback slot references it.
    LayerReferencedByInstalledPackage,
    /// Referenced layer does not exist.
    LayerNotFound,
    /// Rollback requires explicit owner authorization.
    OwnerApprovalRequired,
    /// Package has no previous known-good revision to roll back to.
    NoRollbackRevisionAvailable,
}

impl fmt::Display for PackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPackageName => f.write_str("invalid or unsafe package identifier"),
            Self::InvalidDigest => f.write_str("zero or invalid SHA-256 digest"),
            Self::InvalidSize => f.write_str("zero artifact or layer byte size"),
            Self::DowngradeDenied => f.write_str("silent version downgrade denied"),
            Self::InvalidPhaseTransition => f.write_str("invalid transaction phase transition"),
            Self::TransactionAlreadyActive => f.write_str("transaction already active for package"),
            Self::TransactionNotFound => f.write_str("package transaction not found"),
            Self::PackageNotFound => f.write_str("installed package not found"),
            Self::CapacityExceeded => f.write_str("package manager capacity exceeded"),
            Self::OfflineCacheMiss => f.write_str("offline artifact cache miss"),
            Self::DigestMismatch => f.write_str("artifact SHA-256 digest mismatch"),
            Self::SignatureVerificationFailed => {
                f.write_str("artifact signature verification failed")
            }
            Self::StagingFailed => f.write_str("package staging I/O failed"),
            Self::HealthCheckFailed => f.write_str("staged package health check failed"),
            Self::CacheQuotaExceeded => {
                f.write_str("offline cache quota exceeded with pinned entries")
            }
            Self::LayerInUseByContainer { ref_count } => {
                write!(f, "layer is still referenced by {ref_count} container(s)")
            }
            Self::LayerReferencedByInstalledPackage => {
                f.write_str("layer is referenced by an installed package revision")
            }
            Self::LayerNotFound => f.write_str("container layer not found"),
            Self::OwnerApprovalRequired => f.write_str("explicit owner approval required"),
            Self::NoRollbackRevisionAvailable => {
                f.write_str("no previous known-good revision available for rollback")
            }
        }
    }
}

impl core::error::Error for PackageError {}

/// Errors returned when decoding a `CRNPKG01` persistent package ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageLedgerError {
    /// Input buffer is shorter than header + CRC32 footer or declared records.
    Truncated,
    /// Header magic does not match [`PACKAGE_LEDGER_MAGIC`].
    InvalidMagic,
    /// Format version is unsupported.
    UnsupportedVersion,
    /// Trailing IEEE CRC32 checksum failed.
    CrcMismatch,
    /// Record counts exceed bounded limits or trailing garbage remains.
    MalformedLayout,
    /// Invalid source or boolean discriminant byte.
    InvalidDiscriminant,
    /// Package identifier is not valid UTF-8.
    InvalidUtf8,
    /// Decoded package, cache, or layer violates policy invariants.
    PolicyViolation(PackageError),
}

impl fmt::Display for PackageLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated CRNPKG01 ledger"),
            Self::InvalidMagic => f.write_str("invalid CRNPKG01 magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNPKG01 version"),
            Self::CrcMismatch => f.write_str("CRNPKG01 CRC32 mismatch"),
            Self::MalformedLayout => f.write_str("malformed CRNPKG01 record layout"),
            Self::InvalidDiscriminant => f.write_str("invalid CRNPKG01 discriminant"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in CRNPKG01 identifier"),
            Self::PolicyViolation(err) => write!(f, "CRNPKG01 policy violation: {err}"),
        }
    }
}

impl core::error::Error for PackageLedgerError {}

/// Validate a canonical package identifier against path traversal, whitespace, and control bytes.
pub fn validate_package_name(name: &str) -> Result<(), PackageError> {
    let bytes = name.as_bytes();
    if bytes.is_empty()
        || bytes.len() > MAX_PACKAGE_NAME_BYTES
        || bytes[0] == b'.'
        || bytes[0] == b'-'
    {
        return Err(PackageError::InvalidPackageName);
    }
    let mut prev = 0u8;
    for &b in bytes {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-')) {
            return Err(PackageError::InvalidPackageName);
        }
        if prev == b'.' && b == b'.' {
            return Err(PackageError::InvalidPackageName);
        }
        prev = b;
    }
    Ok(())
}

/// Offline-first content-addressed artifact cache with quota-bounded LRU eviction that never
/// drops pinned or referenced artifacts.
pub struct OfflineArtifactCache {
    quota_bytes: u64,
    used_bytes: u64,
    entries: Vec<CachedArtifact>,
    sha_index: Vec<(u64, u16)>,
    evictions: u64,
}

struct BorrowedCachedArtifact<'a> {
    canonical_id: &'a str,
    version: SemVer,
    sha256: [u8; 32],
    source: PackageSource,
    size_bytes: u64,
    pinned: bool,
    last_used_ms: u64,
}

impl OfflineArtifactCache {
    /// Create a cache enforcing `quota_bytes`.
    pub fn new(quota_bytes: u64) -> Self {
        Self {
            quota_bytes: quota_bytes.max(1),
            used_bytes: 0,
            entries: Vec::new(),
            sha_index: Vec::new(),
            evictions: 0,
        }
    }

    /// Configured maximum cache quota in bytes.
    pub const fn quota_bytes(&self) -> u64 {
        self.quota_bytes
    }

    /// Current bytes occupied by cached artifacts.
    pub const fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Total LRU evictions performed.
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Return all cached artifact records.
    pub fn entries(&self) -> &[CachedArtifact] {
        &self.entries
    }

    fn find_slot(&self, canonical_id: &str, version: SemVer, sha256: [u8; 32]) -> Option<usize> {
        let key = digest_key(&sha256);
        let mut pos = self.sha_index.partition_point(|&(k, _)| k < key);
        while let Some(&(k, slot)) = self.sha_index.get(pos) {
            if k != key {
                break;
            }
            let idx = usize::from(slot);
            let e = &self.entries[idx];
            if e.version == version && e.sha256 == sha256 && e.canonical_id == canonical_id {
                return Some(idx);
            }
            pos += 1;
        }
        None
    }

    /// Look up a verified artifact by `(canonical_id, version, sha256)`, updating LRU timestamp.
    pub fn lookup_and_touch(
        &mut self,
        canonical_id: &str,
        version: SemVer,
        sha256: [u8; 32],
        now_ms: u64,
    ) -> Option<&CachedArtifact> {
        let idx = self.find_slot(canonical_id, version, sha256)?;
        self.entries[idx].last_used_ms = now_ms;
        Some(&self.entries[idx])
    }

    /// Insert or refresh a verified artifact, evicting only unpinned LRU entries not in
    /// `protected_digests` to stay within `quota_bytes`.
    pub fn insert(
        &mut self,
        entry: CachedArtifact,
        protected_digests: &[[u8; 32]],
    ) -> Result<(), PackageError> {
        self.insert_with_guard(entry, |d| protected_digests.contains(d))
    }

    fn insert_borrowed_with_guard(
        &mut self,
        entry: BorrowedCachedArtifact<'_>,
        mut is_protected: impl FnMut(&[u8; 32]) -> bool,
    ) -> Result<(), PackageError> {
        let canonical_id = entry.canonical_id;
        let version = entry.version;
        let sha256 = entry.sha256;
        let source = entry.source;
        let size_bytes = entry.size_bytes;
        let pinned = entry.pinned;
        let last_used_ms = entry.last_used_ms;
        validate_package_name(canonical_id)?;
        if is_zero_digest(&sha256) {
            return Err(PackageError::InvalidDigest);
        }
        if size_bytes == 0 || size_bytes > self.quota_bytes {
            return Err(if size_bytes == 0 {
                PackageError::InvalidSize
            } else {
                PackageError::CacheQuotaExceeded
            });
        }
        if let Some(idx) = self.find_slot(canonical_id, version, sha256) {
            let existing = &mut self.entries[idx];
            existing.last_used_ms = last_used_ms;
            existing.pinned |= pinned;
            return Ok(());
        }

        let mut recycled_name: Option<String> = None;
        while self.used_bytes.saturating_add(size_bytes) > self.quota_bytes
            || self.entries.len() >= MAX_OFFLINE_CACHE_ENTRIES
        {
            let mut victim_idx: Option<usize> = None;
            let mut victim_ts = u64::MAX;
            for (idx, cand) in self.entries.iter().enumerate() {
                if !cand.pinned
                    && (victim_idx.is_none() || cand.last_used_ms < victim_ts)
                    && !is_protected(&cand.sha256)
                {
                    victim_ts = cand.last_used_ms;
                    victim_idx = Some(idx);
                }
            }
            match victim_idx {
                Some(idx) => {
                    let removed = self.entries.remove(idx);
                    index_remove_slot(&mut self.sha_index, digest_key(&removed.sha256), idx);
                    self.used_bytes = self.used_bytes.saturating_sub(removed.size_bytes);
                    self.evictions = self.evictions.saturating_add(1);
                    if recycled_name
                        .as_ref()
                        .is_none_or(|cur| removed.canonical_id.capacity() > cur.capacity())
                    {
                        recycled_name = Some(removed.canonical_id);
                    }
                }
                None => return Err(PackageError::CacheQuotaExceeded),
            }
        }

        let slot = self.entries.len();
        let key = digest_key(&sha256);
        let name = match recycled_name {
            Some(mut buf) => {
                buf.clear();
                buf.push_str(canonical_id);
                buf
            }
            None => String::from(canonical_id),
        };
        self.used_bytes = self.used_bytes.saturating_add(size_bytes);
        self.entries.push(CachedArtifact {
            canonical_id: name,
            version,
            sha256,
            source,
            size_bytes,
            pinned,
            last_used_ms,
        });
        index_insert_sorted(&mut self.sha_index, key, slot as u16);
        Ok(())
    }

    fn insert_with_guard(
        &mut self,
        entry: CachedArtifact,
        mut is_protected: impl FnMut(&[u8; 32]) -> bool,
    ) -> Result<(), PackageError> {
        validate_package_name(&entry.canonical_id)?;
        if is_zero_digest(&entry.sha256) {
            return Err(PackageError::InvalidDigest);
        }
        if entry.size_bytes == 0 || entry.size_bytes > self.quota_bytes {
            return Err(if entry.size_bytes == 0 {
                PackageError::InvalidSize
            } else {
                PackageError::CacheQuotaExceeded
            });
        }
        if let Some(idx) = self.find_slot(&entry.canonical_id, entry.version, entry.sha256) {
            let existing = &mut self.entries[idx];
            existing.last_used_ms = entry.last_used_ms;
            existing.pinned |= entry.pinned;
            return Ok(());
        }

        while self.used_bytes.saturating_add(entry.size_bytes) > self.quota_bytes
            || self.entries.len() >= MAX_OFFLINE_CACHE_ENTRIES
        {
            let mut victim_idx: Option<usize> = None;
            let mut victim_ts = u64::MAX;
            for (idx, cand) in self.entries.iter().enumerate() {
                if !cand.pinned
                    && (victim_idx.is_none() || cand.last_used_ms < victim_ts)
                    && !is_protected(&cand.sha256)
                {
                    victim_ts = cand.last_used_ms;
                    victim_idx = Some(idx);
                }
            }
            match victim_idx {
                Some(idx) => {
                    let removed = self.entries.remove(idx);
                    index_remove_slot(&mut self.sha_index, digest_key(&removed.sha256), idx);
                    self.used_bytes = self.used_bytes.saturating_sub(removed.size_bytes);
                    self.evictions = self.evictions.saturating_add(1);
                }
                None => return Err(PackageError::CacheQuotaExceeded),
            }
        }

        let slot = self.entries.len();
        let key = digest_key(&entry.sha256);
        self.used_bytes = self.used_bytes.saturating_add(entry.size_bytes);
        self.entries.push(entry);
        index_insert_sorted(&mut self.sha_index, key, slot as u16);
        Ok(())
    }

    /// Pin or unpin an existing cached artifact so LRU eviction will never drop it.
    pub fn set_pinned(
        &mut self,
        canonical_id: &str,
        version: SemVer,
        sha256: [u8; 32],
        pinned: bool,
    ) -> bool {
        if let Some(idx) = self.find_slot(canonical_id, version, sha256) {
            self.entries[idx].pinned = pinned;
            true
        } else {
            false
        }
    }
}

/// Container image layer reference-counting registry preventing deletion of in-use layers.
#[derive(Default)]
pub struct LayerRegistry {
    layers: Vec<LayerRecord>,
    layer_index: Vec<(u64, u16)>,
}

impl LayerRegistry {
    /// Create an empty container layer registry.
    pub const fn new() -> Self {
        Self {
            layers: Vec::new(),
            layer_index: Vec::new(),
        }
    }

    /// Return all tracked container image layers.
    pub fn layers(&self) -> &[LayerRecord] {
        &self.layers
    }

    fn find_slot(&self, digest: LayerDigest) -> Option<usize> {
        let key = digest_key(&digest.0);
        let mut pos = self.layer_index.partition_point(|&(k, _)| k < key);
        while let Some(&(k, slot)) = self.layer_index.get(pos) {
            if k != key {
                break;
            }
            let idx = usize::from(slot);
            if self.layers[idx].digest == digest {
                return Some(idx);
            }
            pos += 1;
        }
        None
    }

    fn rebuild_index(&mut self) {
        self.layer_index.clear();
        self.layer_index.reserve(self.layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            self.layer_index
                .push((digest_key(&layer.digest.0), idx as u16));
        }
        self.layer_index.sort_unstable();
    }

    /// Look up one layer record by digest.
    pub fn get(&self, digest: LayerDigest) -> Option<&LayerRecord> {
        self.find_slot(digest).map(|idx| &self.layers[idx])
    }

    /// Register a content-addressed container layer (idempotent for identical digest).
    pub fn register_layer(
        &mut self,
        digest: LayerDigest,
        size_bytes: u64,
    ) -> Result<(), PackageError> {
        if !digest.is_valid() {
            return Err(PackageError::InvalidDigest);
        }
        if size_bytes == 0 {
            return Err(PackageError::InvalidSize);
        }
        if self.find_slot(digest).is_some() {
            return Ok(());
        }
        if self.layers.len() >= MAX_LAYERS {
            return Err(PackageError::CapacityExceeded);
        }
        let slot = self.layers.len();
        self.layers.push(LayerRecord {
            digest,
            size_bytes,
            pinned_containers: Vec::new(),
        });
        index_insert_sorted(&mut self.layer_index, digest_key(&digest.0), slot as u16);
        Ok(())
    }

    /// Pin `digest` as in-use by `container_id`.
    pub fn attach_container(
        &mut self,
        digest: LayerDigest,
        container_id: ContainerId,
    ) -> Result<(), PackageError> {
        let idx = self.find_slot(digest).ok_or(PackageError::LayerNotFound)?;
        let layer = &mut self.layers[idx];
        if !layer.pinned_containers.contains(&container_id) {
            if layer.pinned_containers.len() >= MAX_CONTAINERS_PER_LAYER {
                return Err(PackageError::CapacityExceeded);
            }
            layer.pinned_containers.push(container_id);
        }
        Ok(())
    }

    /// Release `container_id`'s reference to `digest`.
    pub fn detach_container(
        &mut self,
        digest: LayerDigest,
        container_id: ContainerId,
    ) -> Result<(), PackageError> {
        let idx = self.find_slot(digest).ok_or(PackageError::LayerNotFound)?;
        self.layers[idx]
            .pinned_containers
            .retain(|&c| c != container_id);
        Ok(())
    }

    /// Delete `digest` strictly if `ref_count == 0` and not referenced by `protected_layers`.
    pub fn delete_layer(
        &mut self,
        digest: LayerDigest,
        protected_layers: &[LayerDigest],
    ) -> Result<u64, PackageError> {
        self.delete_layer_with_guard(digest, |d| protected_layers.contains(&d))
    }

    fn delete_layer_with_guard(
        &mut self,
        digest: LayerDigest,
        mut is_protected: impl FnMut(LayerDigest) -> bool,
    ) -> Result<u64, PackageError> {
        let idx = self.find_slot(digest).ok_or(PackageError::LayerNotFound)?;
        let ref_count = self.layers[idx].ref_count();
        if ref_count > 0 {
            return Err(PackageError::LayerInUseByContainer { ref_count });
        }
        if is_protected(digest) {
            return Err(PackageError::LayerReferencedByInstalledPackage);
        }
        let removed = self.layers.remove(idx);
        index_remove_slot(&mut self.layer_index, digest_key(&digest.0), idx);
        Ok(removed.size_bytes)
    }

    /// Garbage-collect all layers with `ref_count == 0` that are not in `protected_layers`.
    pub fn gc_unreferenced(&mut self, protected_layers: &[LayerDigest]) -> GcReport {
        self.gc_unreferenced_with_guard(|d| protected_layers.contains(&d))
    }

    fn gc_unreferenced_with_guard(
        &mut self,
        mut is_protected: impl FnMut(LayerDigest) -> bool,
    ) -> GcReport {
        let mut reclaimed_layers = 0usize;
        let mut reclaimed_bytes = 0u64;
        self.layers.retain(|layer| {
            let keep = layer.ref_count() > 0 || is_protected(layer.digest);
            if !keep {
                reclaimed_layers += 1;
                reclaimed_bytes = reclaimed_bytes.saturating_add(layer.size_bytes);
            }
            keep
        });
        if reclaimed_layers > 0 {
            self.rebuild_index();
        }
        GcReport {
            reclaimed_layers,
            reclaimed_bytes,
        }
    }
}

/// Complete persistent `CRNPKG01` ledger snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageLedgerSnapshot {
    /// Configured offline cache byte quota.
    pub cache_quota_bytes: u64,
    /// Installed packages with active and optional rollback revisions.
    pub installed: Vec<InstalledPackage>,
    /// Verified cached artifacts metadata.
    pub cached_artifacts: Vec<CachedArtifact>,
    /// Reference-counted container image layers.
    pub layers: Vec<LayerRecord>,
}

impl Default for PackageLedgerSnapshot {
    fn default() -> Self {
        Self {
            cache_quota_bytes: DEFAULT_CACHE_QUOTA_BYTES,
            installed: Vec::new(),
            cached_artifacts: Vec::new(),
            layers: Vec::new(),
        }
    }
}

/// Live accounting snapshot reported by [`PackageTxManager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackageManagerStats {
    /// Installed packages tracked.
    pub installed_packages: usize,
    /// Currently in-flight pre-commit transactions.
    pub active_transactions: usize,
    /// Currently allocated staging slots (must return to 0 after commit or rollback).
    pub active_staging_slots: usize,
    /// Cached verified artifacts count.
    pub cached_artifacts: usize,
    /// Bytes occupied in offline cache.
    pub cache_used_bytes: u64,
    /// Tracked container layers.
    pub tracked_layers: usize,
    /// Total committed installs and upgrades.
    pub committed_txs: u64,
    /// Total rolled-back pre-commit transactions.
    pub rolled_back_txs: u64,
    /// Total owner-authorized post-install rollbacks.
    pub installed_rollbacks: u64,
    /// Total offline cache hits (0 network calls).
    pub offline_cache_hits: u64,
    /// Total network fetches performed when online.
    pub network_fetches: u64,
    /// Total rejected downgrade, supply-chain, phase-skip, or in-use-layer-delete attempts.
    pub policy_denials: u64,
}

/// Deterministic summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackageUpdateSelftestReport {
    /// `true` strictly when every transactional, offline, layer-GC, adversarial, churn, and codec
    /// check passed.
    pub passed: bool,
    /// Whether install -> upgrade -> rollback and failure preservation passed.
    pub atomic_tx_verified: bool,
    /// Whether offline cache hit (0 network calls) and airgapped cache miss passed.
    pub offline_cache_verified: bool,
    /// Whether container layer reference-count GC protection passed.
    pub layer_ref_guard_verified: bool,
    /// Adversarial probes injected across supply-chain, downgrade, phase-skip, and GC vectors.
    pub adversarial_probes_tested: u32,
    /// Adversarial probes rejected fail-closed.
    pub adversarial_probes_denied: u32,
    /// Unauthorized commits or layer deletions observed (invariant: 0).
    pub unauthorized_mutations: u64,
    /// Consecutive install/upgrade/abort churn cycles completed.
    pub churn_cycles_completed: u32,
    /// Residual active staging slots after churn teardown (must be 0).
    pub leaked_staging_slots: usize,
    /// Whether `CRNPKG01` encode/decode round-trip and bit-flip tamper rejection passed.
    pub ledger_roundtrip_verified: bool,
}

const ABI_VERSION_HEX: &str = "0x4352504b00010000";

impl PackageUpdateSelftestReport {
    /// Writes this self-test report as a compact JSON object without intermediate allocations.
    pub fn write_json_object(&self, out: &mut impl fmt::Write) -> fmt::Result {
        out.write_str("{\"passed\":")?;
        write_bool_fmt(out, self.passed)?;
        out.write_str(",\"atomic_tx_verified\":")?;
        write_bool_fmt(out, self.atomic_tx_verified)?;
        out.write_str(",\"offline_cache_verified\":")?;
        write_bool_fmt(out, self.offline_cache_verified)?;
        out.write_str(",\"layer_ref_guard_verified\":")?;
        write_bool_fmt(out, self.layer_ref_guard_verified)?;
        out.write_str(",\"adversarial_probes_tested\":")?;
        write_u64_fmt(out, u64::from(self.adversarial_probes_tested))?;
        out.write_str(",\"adversarial_probes_denied\":")?;
        write_u64_fmt(out, u64::from(self.adversarial_probes_denied))?;
        out.write_str(",\"unauthorized_mutations\":")?;
        write_u64_fmt(out, self.unauthorized_mutations)?;
        out.write_str(",\"churn_cycles_completed\":")?;
        write_u64_fmt(out, u64::from(self.churn_cycles_completed))?;
        out.write_str(",\"leaked_staging_slots\":")?;
        write_u64_fmt(out, self.leaked_staging_slots as u64)?;
        out.write_str(",\"ledger_roundtrip_verified\":")?;
        write_bool_fmt(out, self.ledger_roundtrip_verified)?;
        out.write_str("}")
    }

    fn write_json_object_str(&self, out: &mut String) {
        out.push_str("{\"passed\":");
        push_bool_str(out, self.passed);
        out.push_str(",\"atomic_tx_verified\":");
        push_bool_str(out, self.atomic_tx_verified);
        out.push_str(",\"offline_cache_verified\":");
        push_bool_str(out, self.offline_cache_verified);
        out.push_str(",\"layer_ref_guard_verified\":");
        push_bool_str(out, self.layer_ref_guard_verified);
        out.push_str(",\"adversarial_probes_tested\":");
        push_u64_dec(out, u64::from(self.adversarial_probes_tested));
        out.push_str(",\"adversarial_probes_denied\":");
        push_u64_dec(out, u64::from(self.adversarial_probes_denied));
        out.push_str(",\"unauthorized_mutations\":");
        push_u64_dec(out, self.unauthorized_mutations);
        out.push_str(",\"churn_cycles_completed\":");
        push_u64_dec(out, u64::from(self.churn_cycles_completed));
        out.push_str(",\"leaked_staging_slots\":");
        push_u64_dec(out, self.leaked_staging_slots as u64);
        out.push_str(",\"ledger_roundtrip_verified\":");
        push_bool_str(out, self.ledger_roundtrip_verified);
        out.push('}');
    }
}

struct ActiveTransaction {
    id: TxId,
    canonical_id: String,
    target_version: SemVer,
    source: PackageSource,
    expected_sha256: [u8; 32],
    target_layer: Option<LayerDigest>,
    artifact_size_bytes: u64,
    state: PackageTxState,
    staging_allocated: bool,
    staged_new_layer: bool,
    started_at_ms: u64,
}

/// Transactional package and container image update manager enforcing atomic staging, offline
/// content-addressed caching, anti-downgrade rules, and layer reference-count safety.
pub struct PackageTxManager {
    installed: Vec<InstalledPackage>,
    installed_index: Vec<(u64, u16)>,
    installed_layer_index: Vec<(u64, u16)>,
    active_txs: Vec<ActiveTransaction>,
    tx_name_pool: [Option<String>; MAX_CONCURRENT_TXS],
    tx_name_pool_len: usize,
    cache: OfflineArtifactCache,
    layers: LayerRegistry,
    next_tx_id: u64,
    active_staging_slots: usize,
    committed_txs: u64,
    rolled_back_txs: u64,
    installed_rollbacks: u64,
    offline_cache_hits: u64,
    network_fetches: u64,
    policy_denials: u64,
}

impl PackageTxManager {
    /// Create a fresh manager with an offline artifact cache capped at `cache_quota_bytes`.
    pub fn new(cache_quota_bytes: u64) -> Self {
        Self {
            installed: Vec::new(),
            installed_index: Vec::new(),
            installed_layer_index: Vec::new(),
            active_txs: Vec::new(),
            tx_name_pool: [const { None }; MAX_CONCURRENT_TXS],
            tx_name_pool_len: 0,
            cache: OfflineArtifactCache::new(cache_quota_bytes),
            layers: LayerRegistry::new(),
            next_tx_id: 0,
            active_staging_slots: 0,
            committed_txs: 0,
            rolled_back_txs: 0,
            installed_rollbacks: 0,
            offline_cache_hits: 0,
            network_fetches: 0,
            policy_denials: 0,
        }
    }

    fn take_tx_name(&mut self, name: &str) -> String {
        let mut buf = if self.tx_name_pool_len > 0 {
            self.tx_name_pool_len -= 1;
            self.tx_name_pool[self.tx_name_pool_len]
                .take()
                .unwrap_or_default()
        } else {
            String::new()
        };
        buf.clear();
        buf.push_str(name);
        buf
    }

    fn recycle_tx_name(&mut self, mut buf: String) {
        if buf.capacity() > 0 && self.tx_name_pool_len < MAX_CONCURRENT_TXS {
            buf.clear();
            self.tx_name_pool[self.tx_name_pool_len] = Some(buf);
            self.tx_name_pool_len += 1;
        }
    }

    fn rebuild_installed_layer_index(&mut self) {
        self.installed_layer_index.clear();
        for (slot, pkg) in self.installed.iter().enumerate() {
            let slot_u16 = slot as u16;
            if let Some(layer) = pkg.active.layer_digest {
                self.installed_layer_index
                    .push((digest_key(&layer.0), slot_u16));
            }
            if let Some(prev) = pkg.previous_good
                && let Some(layer) = prev.layer_digest
                && Some(layer) != pkg.active.layer_digest
            {
                self.installed_layer_index
                    .push((digest_key(&layer.0), slot_u16));
            }
        }
        self.installed_layer_index.sort_unstable();
    }

    /// Reconstruct a manager from a decoded `CRNPKG01` persistent ledger snapshot.
    pub fn from_snapshot(snap: PackageLedgerSnapshot) -> Result<Self, PackageError> {
        let mut mgr = Self::new(snap.cache_quota_bytes);
        mgr.installed.reserve(snap.installed.len());
        mgr.installed_index.reserve(snap.installed.len());
        for pkg in snap.installed {
            validate_package_name(&pkg.canonical_id)?;
            if is_zero_digest(&pkg.active.artifact_sha256) {
                return Err(PackageError::InvalidDigest);
            }
            let key = name_key(pkg.canonical_id.as_bytes());
            let slot = mgr.installed.len();
            if slot >= MAX_INSTALLED_PACKAGES {
                return Err(PackageError::CapacityExceeded);
            }
            mgr.installed.push(pkg);
            mgr.installed_index.push((key, slot as u16));
        }
        mgr.installed_index.sort_unstable();
        mgr.rebuild_installed_layer_index();
        let Self {
            installed,
            active_txs,
            cache,
            ..
        } = &mut mgr;
        for cached in snap.cached_artifacts {
            cache.insert_with_guard(cached, |d| is_artifact_protected(installed, active_txs, d))?;
        }
        for layer in snap.layers {
            mgr.layers.register_layer(layer.digest, layer.size_bytes)?;
            for c in layer.pinned_containers {
                mgr.layers.attach_container(layer.digest, c)?;
            }
        }
        Ok(mgr)
    }

    /// Encodes the live manager state directly into a reusable `CRNPKG01` byte buffer without
    /// cloning installed, cache, or layer collections into an intermediate [`PackageLedgerSnapshot`].
    pub fn encode_ledger_into(&self, out: &mut Vec<u8>) -> Result<(), PackageError> {
        encode_ledger_parts_into(
            self.cache.quota_bytes(),
            &self.installed,
            self.cache.entries(),
            self.layers.layers(),
            out,
        )
    }

    /// Writes a JSON status summary for the live package manager into `out` (0 extra allocations).
    pub fn write_status_json(
        &self,
        airgap_mode: bool,
        selftest_runs: u64,
        last_selftest: Option<&PackageUpdateSelftestReport>,
        out: &mut impl fmt::Write,
    ) -> fmt::Result {
        out.write_str("{\"ok\":true,\"abi_version\":\"")?;
        out.write_str(ABI_VERSION_HEX)?;
        out.write_str("\",\"ledger_magic\":\"CRNPKG01\",\"atomic_staging\":true,\"anti_downgrade_default\":true,\"layer_ref_guard\":true,\"airgap_mode\":")?;
        write_bool_fmt(out, airgap_mode)?;
        out.write_str(",\"installed_packages\":")?;
        write_u64_fmt(out, self.installed.len() as u64)?;
        out.write_str(",\"active_transactions\":")?;
        write_u64_fmt(out, self.active_txs.len() as u64)?;
        out.write_str(",\"active_staging_slots\":")?;
        write_u64_fmt(out, self.active_staging_slots as u64)?;
        out.write_str(",\"cached_artifacts\":")?;
        write_u64_fmt(out, self.cache.entries().len() as u64)?;
        out.write_str(",\"cache_used_bytes\":")?;
        write_u64_fmt(out, self.cache.used_bytes())?;
        out.write_str(",\"tracked_layers\":")?;
        write_u64_fmt(out, self.layers.layers().len() as u64)?;
        out.write_str(",\"limits\":{\"max_installed_packages\":")?;
        write_u64_fmt(out, MAX_INSTALLED_PACKAGES as u64)?;
        out.write_str(",\"max_concurrent_txs\":")?;
        write_u64_fmt(out, MAX_CONCURRENT_TXS as u64)?;
        out.write_str(",\"max_offline_cache_entries\":")?;
        write_u64_fmt(out, MAX_OFFLINE_CACHE_ENTRIES as u64)?;
        out.write_str(",\"default_cache_quota_bytes\":")?;
        write_u64_fmt(out, DEFAULT_CACHE_QUOTA_BYTES)?;
        out.write_str(",\"max_layers\":")?;
        write_u64_fmt(out, MAX_LAYERS as u64)?;
        out.write_str("},\"selftest_runs\":")?;
        write_u64_fmt(out, selftest_runs)?;
        out.write_str(",\"last_selftest\":")?;
        match last_selftest {
            Some(report) => report.write_json_object(out)?,
            None => out.write_str("null")?,
        }
        out.write_str("}\n")
    }

    /// Appends the JSON status summary object (without trailing newline and without clearing `out`)
    /// so callers can embed it inside a larger JSON object with zero steady-state allocations.
    pub fn append_status_json_into(
        &self,
        airgap_mode: bool,
        selftest_runs: u64,
        last_selftest: Option<&PackageUpdateSelftestReport>,
        out: &mut String,
    ) {
        out.push_str("{\"ok\":true,\"abi_version\":\"");
        out.push_str(ABI_VERSION_HEX);
        out.push_str("\",\"ledger_magic\":\"CRNPKG01\",\"atomic_staging\":true,\"anti_downgrade_default\":true,\"layer_ref_guard\":true,\"airgap_mode\":");
        push_bool_str(out, airgap_mode);
        out.push_str(",\"installed_packages\":");
        push_u64_dec(out, self.installed.len() as u64);
        out.push_str(",\"active_transactions\":");
        push_u64_dec(out, self.active_txs.len() as u64);
        out.push_str(",\"active_staging_slots\":");
        push_u64_dec(out, self.active_staging_slots as u64);
        out.push_str(",\"cached_artifacts\":");
        push_u64_dec(out, self.cache.entries().len() as u64);
        out.push_str(",\"cache_used_bytes\":");
        push_u64_dec(out, self.cache.used_bytes());
        out.push_str(",\"tracked_layers\":");
        push_u64_dec(out, self.layers.layers().len() as u64);
        out.push_str(",\"limits\":{\"max_installed_packages\":");
        push_u64_dec(out, MAX_INSTALLED_PACKAGES as u64);
        out.push_str(",\"max_concurrent_txs\":");
        push_u64_dec(out, MAX_CONCURRENT_TXS as u64);
        out.push_str(",\"max_offline_cache_entries\":");
        push_u64_dec(out, MAX_OFFLINE_CACHE_ENTRIES as u64);
        out.push_str(",\"default_cache_quota_bytes\":");
        push_u64_dec(out, DEFAULT_CACHE_QUOTA_BYTES);
        out.push_str(",\"max_layers\":");
        push_u64_dec(out, MAX_LAYERS as u64);
        out.push_str("},\"selftest_runs\":");
        push_u64_dec(out, selftest_runs);
        out.push_str(",\"last_selftest\":");
        match last_selftest {
            Some(report) => report.write_json_object_str(out),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Formats the JSON status summary into a reusable `String` buffer (0 allocs when capacity fits).
    pub fn status_json_into(
        &self,
        airgap_mode: bool,
        selftest_runs: u64,
        last_selftest: Option<&PackageUpdateSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        self.append_status_json_into(airgap_mode, selftest_runs, last_selftest, out);
        out.push('\n');
    }

    /// Zero-allocation steady-state variant of [`Self::snapshot`] copying persistent state into
    /// caller-owned `out` while reusing outer `Vec` and inner `String`/`Vec` capacities.
    pub fn snapshot_into(&self, out: &mut PackageLedgerSnapshot) {
        out.cache_quota_bytes = self.cache.quota_bytes();
        copy_installed_slice_into(&self.installed, &mut out.installed);
        copy_cached_slice_into(self.cache.entries(), &mut out.cached_artifacts);
        copy_layers_slice_into(self.layers.layers(), &mut out.layers);
    }

    /// Snapshot all persistent state for `CRNPKG01` encoding.
    pub fn snapshot(&self) -> PackageLedgerSnapshot {
        let mut snap = PackageLedgerSnapshot::default();
        self.snapshot_into(&mut snap);
        snap
    }

    /// Return live accounting and zero-leak staging statistics.
    pub fn stats(&self) -> PackageManagerStats {
        PackageManagerStats {
            installed_packages: self.installed.len(),
            active_transactions: self.active_txs.len(),
            active_staging_slots: self.active_staging_slots,
            cached_artifacts: self.cache.entries().len(),
            cache_used_bytes: self.cache.used_bytes(),
            tracked_layers: self.layers.layers().len(),
            committed_txs: self.committed_txs,
            rolled_back_txs: self.rolled_back_txs,
            installed_rollbacks: self.installed_rollbacks,
            offline_cache_hits: self.offline_cache_hits,
            network_fetches: self.network_fetches,
            policy_denials: self.policy_denials,
        }
    }

    /// Borrow the offline content-addressed artifact cache.
    pub const fn cache(&self) -> &OfflineArtifactCache {
        &self.cache
    }

    /// Mutably borrow the offline artifact cache (e.g. for pinning/seeding).
    pub fn cache_mut(&mut self) -> &mut OfflineArtifactCache {
        &mut self.cache
    }

    /// Borrow the container layer reference registry.
    pub const fn layers(&self) -> &LayerRegistry {
        &self.layers
    }

    /// Mutably borrow the container layer reference registry.
    pub fn layers_mut(&mut self) -> &mut LayerRegistry {
        &mut self.layers
    }

    fn find_installed_slot(&self, canonical_id: &str) -> Option<usize> {
        let key = name_key(canonical_id.as_bytes());
        let mut pos = self.installed_index.partition_point(|&(k, _)| k < key);
        while let Some(&(k, slot)) = self.installed_index.get(pos) {
            if k != key {
                break;
            }
            let idx = usize::from(slot);
            if self.installed[idx].canonical_id == canonical_id {
                return Some(idx);
            }
            pos += 1;
        }
        None
    }

    /// Look up an installed package record by canonical identifier.
    pub fn installed(&self, canonical_id: &str) -> Option<&InstalledPackage> {
        self.find_installed_slot(canonical_id)
            .map(|idx| &self.installed[idx])
    }

    /// Return the current transaction phase for an active transaction, if present.
    pub fn tx_state(&self, tx_id: TxId) -> Option<PackageTxState> {
        self.active_txs
            .iter()
            .find(|t| t.id == tx_id)
            .map(|t| t.state)
    }

    fn validate_begin_tx(
        &mut self,
        canonical_id: &str,
        target_version: SemVer,
        expected_sha256: [u8; 32],
        target_layer: Option<LayerDigest>,
        allow_owner_downgrade: bool,
    ) -> Result<(), PackageError> {
        if let Err(err) = validate_package_name(canonical_id) {
            self.policy_denials += 1;
            return Err(err);
        }
        if is_zero_digest(&expected_sha256) {
            self.policy_denials += 1;
            return Err(PackageError::InvalidDigest);
        }
        if let Some(layer) = target_layer
            && !layer.is_valid()
        {
            self.policy_denials += 1;
            return Err(PackageError::InvalidDigest);
        }
        if self
            .active_txs
            .iter()
            .any(|t| t.canonical_id == canonical_id)
        {
            self.policy_denials += 1;
            return Err(PackageError::TransactionAlreadyActive);
        }
        if self.active_txs.len() >= MAX_CONCURRENT_TXS {
            self.policy_denials += 1;
            return Err(PackageError::CapacityExceeded);
        }
        if let Some(existing) = self.installed(canonical_id)
            && target_version < existing.active.version
            && !allow_owner_downgrade
        {
            self.policy_denials += 1;
            return Err(PackageError::DowngradeDenied);
        }
        Ok(())
    }

    /// Zero-allocation steady-state variant of [`Self::begin_transaction`] taking borrowed package
    /// metadata and reusing internal transaction-name buffers.
    pub fn begin_transaction_ref(
        &mut self,
        req: BeginTxRequestRef<'_>,
        now_ms: u64,
    ) -> Result<TxId, PackageError> {
        self.validate_begin_tx(
            req.canonical_id,
            req.target_version,
            req.expected_sha256,
            req.target_layer,
            req.allow_owner_downgrade,
        )?;
        self.next_tx_id = self.next_tx_id.saturating_add(1);
        let id = TxId(self.next_tx_id);
        let canonical_id = self.take_tx_name(req.canonical_id);
        self.active_txs.push(ActiveTransaction {
            id,
            canonical_id,
            target_version: req.target_version,
            source: req.source,
            expected_sha256: req.expected_sha256,
            target_layer: req.target_layer,
            artifact_size_bytes: 0,
            state: PackageTxState::Queued,
            staging_allocated: false,
            staged_new_layer: false,
            started_at_ms: now_ms,
        });
        Ok(id)
    }

    /// Phase 1 (`Queued`): Validate package name, digest, concurrency, and anti-downgrade rules.
    pub fn begin_transaction(
        &mut self,
        req: BeginTxRequest,
        now_ms: u64,
    ) -> Result<TxId, PackageError> {
        self.validate_begin_tx(
            &req.canonical_id,
            req.target_version,
            req.expected_sha256,
            req.target_layer,
            req.allow_owner_downgrade,
        )?;
        self.next_tx_id = self.next_tx_id.saturating_add(1);
        let id = TxId(self.next_tx_id);
        self.active_txs.push(ActiveTransaction {
            id,
            canonical_id: req.canonical_id,
            target_version: req.target_version,
            source: req.source,
            expected_sha256: req.expected_sha256,
            target_layer: req.target_layer,
            artifact_size_bytes: 0,
            state: PackageTxState::Queued,
            staging_allocated: false,
            staged_new_layer: false,
            started_at_ms: now_ms,
        });
        Ok(id)
    }

    /// Phase 2 (`Queued -> Resolving`): Check offline content-addressed cache first; fail closed
    /// on cache miss when `airgap_or_offline == true` or `LocalOfflineBundle`.
    pub fn resolve_artifact(
        &mut self,
        tx_id: TxId,
        airgap_or_offline: bool,
        artifact_size_bytes: u64,
        now_ms: u64,
    ) -> Result<ResolveOutcome, PackageError> {
        let idx = self.find_tx_index(tx_id)?;
        if self.active_txs[idx].state != PackageTxState::Queued {
            self.policy_denials += 1;
            return Err(PackageError::InvalidPhaseTransition);
        }

        let tx = &mut self.active_txs[idx];
        if let Some(cached) = self.cache.lookup_and_touch(
            &tx.canonical_id,
            tx.target_version,
            tx.expected_sha256,
            now_ms,
        ) {
            tx.artifact_size_bytes = cached.size_bytes;
            tx.state = PackageTxState::Resolving;
            self.offline_cache_hits = self.offline_cache_hits.saturating_add(1);
            return Ok(ResolveOutcome::OfflineCacheHit);
        }

        if airgap_or_offline || tx.source == PackageSource::LocalOfflineBundle {
            self.rollback_tx_by_index(idx, RollbackReason::OfflineCacheMiss);
            self.policy_denials += 1;
            return Err(PackageError::OfflineCacheMiss);
        }
        if artifact_size_bytes == 0 {
            self.policy_denials += 1;
            return Err(PackageError::InvalidSize);
        }

        tx.artifact_size_bytes = artifact_size_bytes;
        tx.state = PackageTxState::Resolving;
        self.network_fetches = self.network_fetches.saturating_add(1);
        Ok(ResolveOutcome::NetworkFetched)
    }

    /// Phase 3 (`Resolving -> VerifiedDigest`): Verify exact SHA-256 digest and signature; any
    /// mismatch rolls back atomically while leaving the active installed revision untouched.
    pub fn verify_digest_and_signature(
        &mut self,
        tx_id: TxId,
        actual_sha256: [u8; 32],
        signature_valid: bool,
    ) -> Result<(), PackageError> {
        let idx = self.find_tx_index(tx_id)?;
        if self.active_txs[idx].state != PackageTxState::Resolving {
            self.policy_denials += 1;
            return Err(PackageError::InvalidPhaseTransition);
        }
        if is_zero_digest(&actual_sha256) || actual_sha256 != self.active_txs[idx].expected_sha256 {
            self.rollback_tx_by_index(idx, RollbackReason::DigestMismatch);
            self.policy_denials += 1;
            return Err(PackageError::DigestMismatch);
        }
        if !signature_valid {
            self.rollback_tx_by_index(idx, RollbackReason::SignatureInvalid);
            self.policy_denials += 1;
            return Err(PackageError::SignatureVerificationFailed);
        }
        self.active_txs[idx].state = PackageTxState::VerifiedDigest;
        Ok(())
    }

    /// Phase 4 (`VerifiedDigest -> Staged`): Stage verified artifact and optional image layer into
    /// an isolated staging slot; I/O failure rolls back cleanly without leaking staging slots.
    pub fn stage_artifact(&mut self, tx_id: TxId, io_succeeded: bool) -> Result<(), PackageError> {
        let idx = self.find_tx_index(tx_id)?;
        if self.active_txs[idx].state != PackageTxState::VerifiedDigest {
            self.policy_denials += 1;
            return Err(PackageError::InvalidPhaseTransition);
        }
        if !io_succeeded {
            self.rollback_tx_by_index(idx, RollbackReason::StagingIoError);
            return Err(PackageError::StagingFailed);
        }

        if let Some(layer) = self.active_txs[idx].target_layer {
            let already_present = self.layers.get(layer).is_some();
            if !already_present {
                let size = self.active_txs[idx].artifact_size_bytes.max(1);
                if let Err(err) = self.layers.register_layer(layer, size) {
                    self.rollback_tx_by_index(idx, RollbackReason::StagingIoError);
                    return Err(err);
                }
                self.active_txs[idx].staged_new_layer = true;
            }
        }
        self.active_txs[idx].staging_allocated = true;
        self.active_staging_slots = self.active_staging_slots.saturating_add(1);
        self.active_txs[idx].state = PackageTxState::Staged;
        Ok(())
    }

    /// Phase 5 (`Staged -> HealthChecked`): Run post-staging smoke/health checks; any failure
    /// rolls back atomically and reclaims the staging slot and staged layer.
    pub fn run_health_check(
        &mut self,
        tx_id: TxId,
        smoke_test_passed: bool,
    ) -> Result<(), PackageError> {
        let idx = self.find_tx_index(tx_id)?;
        if self.active_txs[idx].state != PackageTxState::Staged {
            self.policy_denials += 1;
            return Err(PackageError::InvalidPhaseTransition);
        }
        if !smoke_test_passed {
            self.rollback_tx_by_index(idx, RollbackReason::HealthCheckFailed);
            return Err(PackageError::HealthCheckFailed);
        }
        self.active_txs[idx].state = PackageTxState::HealthChecked;
        Ok(())
    }

    /// Phase 6 (`HealthChecked -> Committed`): Atomically promote the verified, health-checked
    /// revision into `active`, preserve the prior revision in `previous_good`, cache the artifact
    /// for offline reuse, and release the staging slot.
    pub fn commit(&mut self, tx_id: TxId, now_ms: u64) -> Result<InstalledRevision, PackageError> {
        let idx = self.find_tx_index(tx_id)?;
        if self.active_txs[idx].state != PackageTxState::HealthChecked {
            self.policy_denials += 1;
            return Err(PackageError::InvalidPhaseTransition);
        }
        let existing_slot = self.find_installed_slot(&self.active_txs[idx].canonical_id);
        if existing_slot.is_none() && self.installed.len() >= MAX_INSTALLED_PACKAGES {
            self.rollback_tx_by_index(idx, RollbackReason::StagingIoError);
            return Err(PackageError::CapacityExceeded);
        }

        let tx = self.active_txs.remove(idx);
        if tx.staging_allocated {
            self.active_staging_slots = self.active_staging_slots.saturating_sub(1);
        }

        let revision = InstalledRevision {
            version: tx.target_version,
            source: tx.source,
            artifact_sha256: tx.expected_sha256,
            layer_digest: tx.target_layer,
            installed_at_ms: now_ms.max(tx.started_at_ms),
            size_bytes: tx.artifact_size_bytes,
        };

        let mut recycled_name = None;
        let slot_for_cache = if let Some(slot) = existing_slot {
            let pkg = &mut self.installed[slot];
            let old_prev_layer = pkg.previous_good.and_then(|p| p.layer_digest);
            let old_active_layer = pkg.active.layer_digest;
            pkg.previous_good = Some(pkg.active);
            pkg.active = revision;
            let slot_u16 = slot as u16;
            if let Some(drop_layer) = old_prev_layer
                && old_prev_layer != old_active_layer
                && old_prev_layer != revision.layer_digest
                && let Ok(pos) = self
                    .installed_layer_index
                    .binary_search(&(digest_key(&drop_layer.0), slot_u16))
            {
                self.installed_layer_index.remove(pos);
            }
            if let Some(add_layer) = revision.layer_digest
                && revision.layer_digest != old_active_layer
                && revision.layer_digest != old_prev_layer
            {
                index_insert_sorted(
                    &mut self.installed_layer_index,
                    digest_key(&add_layer.0),
                    slot_u16,
                );
            }
            recycled_name = Some(tx.canonical_id);
            slot
        } else {
            let slot = self.installed.len();
            let key = name_key(tx.canonical_id.as_bytes());
            self.installed.push(InstalledPackage {
                canonical_id: tx.canonical_id,
                active: revision,
                previous_good: None,
            });
            index_insert_sorted(&mut self.installed_index, key, slot as u16);
            if let Some(layer) = revision.layer_digest {
                index_insert_sorted(
                    &mut self.installed_layer_index,
                    digest_key(&layer.0),
                    slot as u16,
                );
            }
            slot
        };

        if let Some(name_buf) = recycled_name {
            self.recycle_tx_name(name_buf);
        }

        let Self {
            installed,
            active_txs,
            cache,
            ..
        } = self;
        let canonical_id = installed[slot_for_cache].canonical_id.as_str();
        let _ = cache.insert_borrowed_with_guard(
            BorrowedCachedArtifact {
                canonical_id,
                version: revision.version,
                sha256: revision.artifact_sha256,
                source: revision.source,
                size_bytes: revision.size_bytes,
                pinned: false,
                last_used_ms: revision.installed_at_ms,
            },
            |d| is_artifact_protected(installed, active_txs, d),
        );

        self.committed_txs = self.committed_txs.saturating_add(1);
        Ok(revision)
    }

    /// Abort one uncommitted transaction and reclaim its staging slot and transient layer.
    pub fn abort_transaction(
        &mut self,
        tx_id: TxId,
        reason: RollbackReason,
    ) -> Result<(), PackageError> {
        let idx = self.find_tx_index(tx_id)?;
        self.rollback_tx_by_index(idx, reason);
        Ok(())
    }

    /// Recover cleanly after sudden power loss by rolling back all uncommitted transactions while
    /// preserving every previously committed package untouched.
    pub fn recover_all_after_power_loss(&mut self) -> usize {
        let count = self.active_txs.len();
        while !self.active_txs.is_empty() {
            let last = self.active_txs.len() - 1;
            self.rollback_tx_by_index(last, RollbackReason::PowerLossRecovery);
        }
        count
    }

    /// Atomically roll back an installed package to its `previous_good` revision with explicit
    /// owner authorization.
    pub fn rollback_installed(
        &mut self,
        canonical_id: &str,
        owner_authorized: bool,
        now_ms: u64,
    ) -> Result<InstalledRevision, PackageError> {
        if !owner_authorized {
            self.policy_denials += 1;
            return Err(PackageError::OwnerApprovalRequired);
        }
        let slot = self
            .find_installed_slot(canonical_id)
            .ok_or(PackageError::PackageNotFound)?;
        let pkg = &mut self.installed[slot];
        let Some(prev) = pkg.previous_good else {
            return Err(PackageError::NoRollbackRevisionAvailable);
        };
        let old_active = pkg.active;
        let mut restored = prev;
        restored.installed_at_ms = now_ms;
        pkg.active = restored;
        pkg.previous_good = Some(old_active);
        self.installed_rollbacks = self.installed_rollbacks.saturating_add(1);
        Ok(restored)
    }

    /// Delete one container layer, refusing if any container or installed package still pins it.
    pub fn delete_layer(&mut self, digest: LayerDigest) -> Result<u64, PackageError> {
        let Self {
            installed,
            installed_layer_index,
            active_txs,
            layers,
            policy_denials,
            ..
        } = self;
        match layers.delete_layer_with_guard(digest, |d| {
            is_layer_protected_indexed(installed, installed_layer_index, active_txs, d)
        }) {
            Ok(bytes) => Ok(bytes),
            Err(err) => {
                *policy_denials += 1;
                Err(err)
            }
        }
    }

    /// Safely garbage-collect only unreferenced layers not pinned by any container or package.
    pub fn gc_unreferenced_layers(&mut self) -> GcReport {
        let Self {
            installed,
            installed_layer_index,
            active_txs,
            layers,
            ..
        } = self;
        layers.gc_unreferenced_with_guard(|d| {
            is_layer_protected_indexed(installed, installed_layer_index, active_txs, d)
        })
    }

    fn find_tx_index(&self, tx_id: TxId) -> Result<usize, PackageError> {
        self.active_txs
            .iter()
            .position(|t| t.id == tx_id)
            .ok_or(PackageError::TransactionNotFound)
    }

    fn rollback_tx_by_index(&mut self, idx: usize, _reason: RollbackReason) {
        let tx = self.active_txs.remove(idx);
        if tx.staging_allocated {
            self.active_staging_slots = self.active_staging_slots.saturating_sub(1);
        }
        if tx.staged_new_layer
            && let Some(layer) = tx.target_layer
        {
            let Self {
                installed,
                installed_layer_index,
                active_txs,
                layers,
                ..
            } = self;
            let _ = layers.delete_layer_with_guard(layer, |d| {
                is_layer_protected_indexed(installed, installed_layer_index, active_txs, d)
            });
        }
        self.recycle_tx_name(tx.canonical_id);
        self.rolled_back_txs = self.rolled_back_txs.saturating_add(1);
    }
}

fn is_layer_protected_indexed(
    installed: &[InstalledPackage],
    layer_index: &[(u64, u16)],
    active_txs: &[ActiveTransaction],
    layer: LayerDigest,
) -> bool {
    let key = digest_key(&layer.0);
    let mut pos = layer_index.partition_point(|&(k, _)| k < key);
    while let Some(&(k, slot)) = layer_index.get(pos) {
        if k != key {
            break;
        }
        let pkg = &installed[usize::from(slot)];
        if pkg.active.layer_digest == Some(layer)
            || pkg
                .previous_good
                .is_some_and(|prev| prev.layer_digest == Some(layer))
        {
            return true;
        }
        pos += 1;
    }
    active_txs.iter().any(|tx| tx.target_layer == Some(layer))
}

fn is_artifact_protected(
    installed: &[InstalledPackage],
    active_txs: &[ActiveTransaction],
    digest: &[u8; 32],
) -> bool {
    for pkg in installed {
        if pkg.active.artifact_sha256 == *digest
            || pkg
                .previous_good
                .is_some_and(|prev| prev.artifact_sha256 == *digest)
        {
            return true;
        }
    }
    active_txs.iter().any(|tx| tx.expected_sha256 == *digest)
}

fn ledger_encoded_len(
    installed: &[InstalledPackage],
    cached_artifacts: &[CachedArtifact],
    layers: &[LayerRecord],
) -> usize {
    let mut len = LEDGER_HEADER_BYTES + LEDGER_CRC_BYTES;
    for pkg in installed {
        len += 2 + pkg.canonical_id.len() + 94 + usize::from(pkg.previous_good.is_some()) * 94;
    }
    for cached in cached_artifacts {
        len += 4 + cached.canonical_id.len() + 60;
    }
    for layer in layers {
        len += 42 + layer.pinned_containers.len() * 8;
    }
    len
}

fn encode_ledger_parts_into(
    cache_quota_bytes: u64,
    installed: &[InstalledPackage],
    cached_artifacts: &[CachedArtifact],
    layers: &[LayerRecord],
    out: &mut Vec<u8>,
) -> Result<(), PackageError> {
    if installed.len() > MAX_INSTALLED_PACKAGES
        || cached_artifacts.len() > MAX_OFFLINE_CACHE_ENTRIES
        || layers.len() > MAX_LAYERS
    {
        return Err(PackageError::CapacityExceeded);
    }

    let exact_len = ledger_encoded_len(installed, cached_artifacts, layers);
    out.clear();
    out.reserve(exact_len);
    out.extend_from_slice(&PACKAGE_LEDGER_MAGIC);
    out.extend_from_slice(&PACKAGE_LEDGER_VERSION.to_le_bytes());
    out.extend_from_slice(&(installed.len() as u16).to_le_bytes());
    out.extend_from_slice(&(cached_artifacts.len() as u16).to_le_bytes());
    out.extend_from_slice(&(layers.len() as u16).to_le_bytes());
    out.extend_from_slice(&cache_quota_bytes.to_le_bytes());

    for pkg in installed {
        validate_package_name(&pkg.canonical_id)?;
        let name_bytes = pkg.canonical_id.as_bytes();
        out.push(name_bytes.len() as u8);
        out.push(u8::from(pkg.previous_good.is_some()));
        out.extend_from_slice(name_bytes);
        encode_revision(out, &pkg.active)?;
        if let Some(prev) = &pkg.previous_good {
            encode_revision(out, prev)?;
        }
    }

    for cached in cached_artifacts {
        validate_package_name(&cached.canonical_id)?;
        if is_zero_digest(&cached.sha256) {
            return Err(PackageError::InvalidDigest);
        }
        let name_bytes = cached.canonical_id.as_bytes();
        out.push(name_bytes.len() as u8);
        out.push(cached.source.to_u8());
        out.push(u8::from(cached.pinned));
        out.push(0u8);
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&cached.version.major.to_le_bytes());
        out.extend_from_slice(&cached.version.minor.to_le_bytes());
        out.extend_from_slice(&cached.version.patch.to_le_bytes());
        out.extend_from_slice(&cached.sha256);
        out.extend_from_slice(&cached.size_bytes.to_le_bytes());
        out.extend_from_slice(&cached.last_used_ms.to_le_bytes());
    }

    for layer in layers {
        if !layer.digest.is_valid() {
            return Err(PackageError::InvalidDigest);
        }
        if layer.pinned_containers.len() > MAX_CONTAINERS_PER_LAYER {
            return Err(PackageError::CapacityExceeded);
        }
        out.extend_from_slice(&layer.digest.0);
        out.extend_from_slice(&layer.size_bytes.to_le_bytes());
        out.extend_from_slice(&(layer.pinned_containers.len() as u16).to_le_bytes());
        for c in &layer.pinned_containers {
            out.extend_from_slice(&c.0.to_le_bytes());
        }
    }

    let crc = crc32_ieee(out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// Encode a [`PackageLedgerSnapshot`] directly into a caller-provided reusable buffer without
/// allocating intermediate buffers (0 allocations once `out` has sufficient capacity).
pub fn encode_ledger_into(
    snap: &PackageLedgerSnapshot,
    out: &mut Vec<u8>,
) -> Result<(), PackageError> {
    encode_ledger_parts_into(
        snap.cache_quota_bytes,
        &snap.installed,
        &snap.cached_artifacts,
        &snap.layers,
        out,
    )
}

/// Encode a [`PackageLedgerSnapshot`] into the CRC32-authenticated `CRNPKG01` binary ledger.
pub fn encode_ledger(snap: &PackageLedgerSnapshot) -> Result<Vec<u8>, PackageError> {
    let mut out = Vec::new();
    encode_ledger_into(snap, &mut out)?;
    Ok(out)
}

fn decode_ledger_inner(
    bytes: &[u8],
    out: &mut PackageLedgerSnapshot,
    atomic_prevalidate: bool,
) -> Result<(), PackageLedgerError> {
    if bytes.len() < LEDGER_HEADER_BYTES + LEDGER_CRC_BYTES {
        return Err(PackageLedgerError::Truncated);
    }
    if bytes[0..8] != PACKAGE_LEDGER_MAGIC {
        return Err(PackageLedgerError::InvalidMagic);
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != PACKAGE_LEDGER_VERSION {
        return Err(PackageLedgerError::UnsupportedVersion);
    }
    let payload_end = bytes.len() - LEDGER_CRC_BYTES;
    let stored_crc = read_u32(bytes, payload_end);
    if stored_crc != crc32_ieee(&bytes[..payload_end]) {
        return Err(PackageLedgerError::CrcMismatch);
    }

    let installed_count = usize::from(u16::from_le_bytes([bytes[10], bytes[11]]));
    let cache_count = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let layer_count = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let cache_quota_bytes = read_u64(bytes, 16);
    if installed_count > MAX_INSTALLED_PACKAGES
        || cache_count > MAX_OFFLINE_CACHE_ENTRIES
        || layer_count > MAX_LAYERS
        || cache_quota_bytes == 0
    {
        return Err(PackageLedgerError::MalformedLayout);
    }

    if atomic_prevalidate {
        let mut pos = LEDGER_HEADER_BYTES;
        for _ in 0..installed_count {
            validate_installed_slice(bytes, &mut pos, payload_end)?;
        }
        for _ in 0..cache_count {
            validate_cached_slice(bytes, &mut pos, payload_end)?;
        }
        for _ in 0..layer_count {
            validate_layer_slice(bytes, &mut pos, payload_end)?;
        }
        if pos != payload_end {
            return Err(PackageLedgerError::MalformedLayout);
        }
    }

    let mut pos = LEDGER_HEADER_BYTES;
    let validate_fields = !atomic_prevalidate;
    if out.installed.capacity() < installed_count {
        out.installed
            .reserve(installed_count.saturating_sub(out.installed.len()));
    }
    for idx in 0..installed_count {
        let (name, active, previous_good) =
            parse_installed_record(bytes, &mut pos, payload_end, validate_fields)?;
        if idx < out.installed.len() {
            let slot = &mut out.installed[idx];
            slot.canonical_id.clear();
            slot.canonical_id.push_str(name);
            slot.active = active;
            slot.previous_good = previous_good;
        } else {
            out.installed.push(InstalledPackage {
                canonical_id: String::from(name),
                active,
                previous_good,
            });
        }
    }
    out.installed.truncate(installed_count);

    if out.cached_artifacts.capacity() < cache_count {
        out.cached_artifacts
            .reserve(cache_count.saturating_sub(out.cached_artifacts.len()));
    }
    for idx in 0..cache_count {
        let rec = parse_cached_record(bytes, &mut pos, payload_end, validate_fields)?;
        if idx < out.cached_artifacts.len() {
            let slot = &mut out.cached_artifacts[idx];
            slot.canonical_id.clear();
            slot.canonical_id.push_str(rec.name);
            slot.version = rec.version;
            slot.sha256 = rec.sha256;
            slot.source = rec.source;
            slot.size_bytes = rec.size_bytes;
            slot.pinned = rec.pinned;
            slot.last_used_ms = rec.last_used_ms;
        } else {
            out.cached_artifacts.push(CachedArtifact {
                canonical_id: String::from(rec.name),
                version: rec.version,
                sha256: rec.sha256,
                source: rec.source,
                size_bytes: rec.size_bytes,
                pinned: rec.pinned,
                last_used_ms: rec.last_used_ms,
            });
        }
    }
    out.cached_artifacts.truncate(cache_count);

    if out.layers.capacity() < layer_count {
        out.layers
            .reserve(layer_count.saturating_sub(out.layers.len()));
    }
    for idx in 0..layer_count {
        let (digest, size_bytes, ref_count, container_pos) =
            parse_layer_record_meta(bytes, &mut pos, payload_end, validate_fields)?;
        if idx < out.layers.len() {
            let slot = &mut out.layers[idx];
            slot.digest = digest;
            slot.size_bytes = size_bytes;
            slot.pinned_containers.clear();
            if slot.pinned_containers.capacity() < ref_count {
                slot.pinned_containers.reserve(ref_count);
            }
            for c_idx in 0..ref_count {
                slot.pinned_containers
                    .push(ContainerId(read_u64(bytes, container_pos + c_idx * 8)));
            }
        } else {
            let mut pinned_containers = Vec::with_capacity(ref_count);
            for c_idx in 0..ref_count {
                pinned_containers.push(ContainerId(read_u64(bytes, container_pos + c_idx * 8)));
            }
            out.layers.push(LayerRecord {
                digest,
                size_bytes,
                pinned_containers,
            });
        }
    }
    out.layers.truncate(layer_count);

    if !atomic_prevalidate && pos != payload_end {
        return Err(PackageLedgerError::MalformedLayout);
    }

    out.cache_quota_bytes = cache_quota_bytes;
    Ok(())
}

/// Zero-allocation atomic decoder for `CRNPKG01` binary ledgers populating `out` in-place while
/// reusing existing `Vec` and inner `String`/`Vec<ContainerId>` capacities. Leaves `out` intact
/// on any validation failure.
pub fn decode_ledger_into(
    bytes: &[u8],
    out: &mut PackageLedgerSnapshot,
) -> Result<(), PackageLedgerError> {
    let atomic =
        !out.installed.is_empty() || !out.cached_artifacts.is_empty() || !out.layers.is_empty();
    let res = decode_ledger_inner(bytes, out, atomic);
    if res.is_err() && !atomic {
        out.installed.clear();
        out.cached_artifacts.clear();
        out.layers.clear();
    }
    res
}

/// Decode and authenticate a `CRNPKG01` binary ledger fail-closed.
pub fn decode_ledger(bytes: &[u8]) -> Result<PackageLedgerSnapshot, PackageLedgerError> {
    let mut snap = PackageLedgerSnapshot::default();
    decode_ledger_inner(bytes, &mut snap, false)?;
    Ok(snap)
}

/// Reuses `out`'s allocated buffers to decode `bytes`, resetting cleanly to default on corruption.
/// Returns `true` when fallback to default occurred.
pub fn decode_ledger_or_default_into(bytes: &[u8], out: &mut PackageLedgerSnapshot) -> bool {
    if decode_ledger_into(bytes, out).is_ok() {
        false
    } else {
        out.cache_quota_bytes = DEFAULT_CACHE_QUOTA_BYTES;
        out.installed.clear();
        out.cached_artifacts.clear();
        out.layers.clear();
        true
    }
}

/// Decode a `CRNPKG01` ledger or return a clean default snapshot fail-closed on corruption.
///
/// Returns `(snapshot, fell_back_to_default)`.
pub fn decode_ledger_or_default(bytes: &[u8]) -> (PackageLedgerSnapshot, bool) {
    let mut snap = PackageLedgerSnapshot::default();
    let fell_back = decode_ledger_or_default_into(bytes, &mut snap);
    (snap, fell_back)
}

/// Run the deterministic self-test covering atomic install/upgrade/rollback, offline cache
/// reuse, container layer ref-guard GC, 1,200 adversarial probes, 100-cycle staging churn, and
/// `CRNPKG01` codec tamper detection.
pub fn run_selftest() -> PackageUpdateSelftestReport {
    let mut passed = true;
    let mut mgr = PackageTxManager::new(64 * 1024 * 1024);
    let mut atomic_tx_verified = true;
    let mut offline_cache_verified = true;
    let mut layer_ref_guard_verified = true;

    let d1 = [0x11u8; 32];
    let d2 = [0x22u8; 32];
    let d_bad = [0x33u8; 32];
    let layer1 = LayerDigest([0xA1u8; 32]);
    let layer2 = LayerDigest([0xA2u8; 32]);
    let layer_orphan = LayerDigest([0xA9u8; 32]);

    // 1. Install v1.0.0 -> Upgrade to v1.1.0 -> Failed v1.2.0 health-check preserves v1.1.0 -> Owner rollback to v1.0.0.
    let commit_ok = |mgr: &mut PackageTxManager,
                     ver: SemVer,
                     digest: [u8; 32],
                     layer: Option<LayerDigest>,
                     offline: bool,
                     t: u64|
     -> Result<InstalledRevision, PackageError> {
        let tx = mgr.begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("cran-browser"),
                target_version: ver,
                source: PackageSource::LinuxOfficialRepo,
                expected_sha256: digest,
                target_layer: layer,
                allow_owner_downgrade: false,
            },
            t,
        )?;
        let _ = mgr.resolve_artifact(tx, offline, 1024 * 1024, t)?;
        mgr.verify_digest_and_signature(tx, digest, true)?;
        mgr.stage_artifact(tx, true)?;
        mgr.run_health_check(tx, true)?;
        mgr.commit(tx, t + 10)
    };

    if commit_ok(&mut mgr, SemVer::new(1, 0, 0), d1, Some(layer1), false, 100).is_err()
        || commit_ok(&mut mgr, SemVer::new(1, 1, 0), d2, Some(layer2), false, 200).is_err()
    {
        atomic_tx_verified = false;
    }

    // Failed health check on v1.2.0 must leave v1.1.0 active and leak 0 staging slots.
    if let Ok(tx_fail) = mgr.begin_transaction(
        BeginTxRequest {
            canonical_id: String::from("cran-browser"),
            target_version: SemVer::new(1, 2, 0),
            source: PackageSource::LinuxAurBuild,
            expected_sha256: d_bad,
            target_layer: Some(layer_orphan),
            allow_owner_downgrade: false,
        },
        300,
    ) {
        let _ = mgr.resolve_artifact(tx_fail, false, 1024 * 1024, 300);
        let _ = mgr.verify_digest_and_signature(tx_fail, d_bad, true);
        let _ = mgr.stage_artifact(tx_fail, true);
        if mgr.run_health_check(tx_fail, false) != Err(PackageError::HealthCheckFailed)
            || mgr.installed("cran-browser").map(|p| p.active.version) != Some(SemVer::new(1, 1, 0))
            || mgr.stats().active_staging_slots != 0
        {
            atomic_tx_verified = false;
        }
    } else {
        atomic_tx_verified = false;
    }

    // Owner rollback returns to v1.0.0.
    if mgr.rollback_installed("cran-browser", false, 350)
        != Err(PackageError::OwnerApprovalRequired)
        || mgr
            .rollback_installed("cran-browser", true, 360)
            .map(|r| r.version)
            != Ok(SemVer::new(1, 0, 0))
    {
        atomic_tx_verified = false;
    }

    // 2. Offline cache hit (0 extra network calls) vs offline cache miss.
    let net_before = mgr.stats().network_fetches;
    if commit_ok(&mut mgr, SemVer::new(1, 1, 0), d2, Some(layer2), true, 400).is_err()
        || mgr.stats().network_fetches != net_before
    {
        offline_cache_verified = false;
    }
    if let Ok(tx_miss) = mgr.begin_transaction(
        BeginTxRequest {
            canonical_id: String::from("uncached-app"),
            target_version: SemVer::new(2, 0, 0),
            source: PackageSource::NativeCranOs,
            expected_sha256: [0x77u8; 32],
            target_layer: None,
            allow_owner_downgrade: false,
        },
        450,
    ) {
        if mgr.resolve_artifact(tx_miss, true, 512 * 1024, 450)
            != Err(PackageError::OfflineCacheMiss)
            || mgr.stats().network_fetches != net_before
        {
            offline_cache_verified = false;
        }
    } else {
        offline_cache_verified = false;
    }

    // 3. Layer ref-count GC guard.
    if mgr
        .layers_mut()
        .attach_container(layer2, ContainerId(50))
        .is_err()
        || mgr.delete_layer(layer2) != Err(PackageError::LayerInUseByContainer { ref_count: 1 })
        || mgr.layers_mut().register_layer(layer_orphan, 4096).is_err()
    {
        layer_ref_guard_verified = false;
    }
    let gc = mgr.gc_unreferenced_layers();
    if gc.reclaimed_layers != 1 || mgr.layers().get(layer2).is_none() {
        layer_ref_guard_verified = false;
    }

    // 4. 1,200 adversarial probes (0 unauthorized mutations).
    let mut adversarial_tested = 0u32;
    let mut adversarial_denied = 0u32;
    let mut unauthorized_mutations = 0u64;
    for i in 0u32..1_200 {
        adversarial_tested += 1;
        let denied = match i % 6 {
            0 => mgr
                .begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("../etc/passwd"),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: d1,
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    500,
                )
                .is_err(),
            1 => mgr
                .begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("cran-browser"),
                        target_version: SemVer::new(0, 9, 0),
                        source: PackageSource::LinuxOfficialRepo,
                        expected_sha256: d1,
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    500,
                )
                .is_err(),
            2 => mgr
                .begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("zero-digest-app"),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: [0u8; 32],
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    500,
                )
                .is_err(),
            3 => mgr.delete_layer(layer2).is_err(),
            4 => mgr.rollback_installed("cran-browser", false, 500).is_err(),
            _ => {
                // Attempt to skip directly from Queued to commit.
                if let Ok(tx) = mgr.begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("phase-skip-app"),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: d1,
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    500,
                ) {
                    let res = mgr.commit(tx, 501).is_err();
                    let _ = mgr.abort_transaction(tx, RollbackReason::Cancelled);
                    res
                } else {
                    true
                }
            }
        };
        if denied {
            adversarial_denied += 1;
        } else {
            unauthorized_mutations += 1;
            passed = false;
        }
    }

    // 5. 100-cycle staging/abort churn with zero leaked staging slots.
    let mut churn_cycles = 0u32;
    for cycle in 0u32..100 {
        let mut digest = [0x55u8; 32];
        digest[0..4].copy_from_slice(&cycle.to_le_bytes());
        let Ok(tx) = mgr.begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("churn-app"),
                target_version: SemVer::new(1, 0, cycle + 1),
                source: PackageSource::NativeCranOs,
                expected_sha256: digest,
                target_layer: Some(LayerDigest(digest)),
                allow_owner_downgrade: false,
            },
            1_000 + u64::from(cycle),
        ) else {
            passed = false;
            break;
        };
        let _ = mgr.resolve_artifact(tx, false, 64 * 1024, 1_000 + u64::from(cycle));
        let _ = mgr.verify_digest_and_signature(tx, digest, true);
        let _ = mgr.stage_artifact(tx, true);
        if cycle % 2 == 0 {
            let _ = mgr.run_health_check(tx, false);
        } else {
            let _ = mgr.recover_all_after_power_loss();
        }
        churn_cycles += 1;
    }

    // 6. CRNPKG01 codec round-trip + CRC tamper rejection.
    let snap = mgr.snapshot();
    let mut ledger_roundtrip_verified = false;
    if let Ok(encoded) = encode_ledger(&snap) {
        let mut tampered = encoded.clone();
        tampered[20] ^= 0x01;
        let (fallback, was_corrupt) = decode_ledger_or_default(&tampered);
        if decode_ledger(&encoded) == Ok(snap)
            && decode_ledger(&tampered) == Err(PackageLedgerError::CrcMismatch)
            && was_corrupt
            && fallback == PackageLedgerSnapshot::default()
        {
            ledger_roundtrip_verified = true;
        }
    }

    let leaked_staging_slots = mgr.stats().active_staging_slots;
    if !atomic_tx_verified
        || !offline_cache_verified
        || !layer_ref_guard_verified
        || !ledger_roundtrip_verified
        || adversarial_denied != adversarial_tested
        || unauthorized_mutations != 0
        || churn_cycles != 100
        || leaked_staging_slots != 0
    {
        passed = false;
    }

    PackageUpdateSelftestReport {
        passed,
        atomic_tx_verified,
        offline_cache_verified,
        layer_ref_guard_verified,
        adversarial_probes_tested: adversarial_tested,
        adversarial_probes_denied: adversarial_denied,
        unauthorized_mutations,
        churn_cycles_completed: churn_cycles,
        leaked_staging_slots,
        ledger_roundtrip_verified,
    }
}

fn encode_revision(out: &mut Vec<u8>, rev: &InstalledRevision) -> Result<(), PackageError> {
    if is_zero_digest(&rev.artifact_sha256) {
        return Err(PackageError::InvalidDigest);
    }
    out.extend_from_slice(&rev.version.major.to_le_bytes());
    out.extend_from_slice(&rev.version.minor.to_le_bytes());
    out.extend_from_slice(&rev.version.patch.to_le_bytes());
    out.push(rev.source.to_u8());
    out.push(u8::from(rev.layer_digest.is_some()));
    out.extend_from_slice(&rev.artifact_sha256);
    out.extend_from_slice(&rev.layer_digest.map_or([0u8; 32], |l| l.0));
    out.extend_from_slice(&rev.installed_at_ms.to_le_bytes());
    out.extend_from_slice(&rev.size_bytes.to_le_bytes());
    Ok(())
}

fn decode_revision(
    bytes: &[u8],
    pos: &mut usize,
    payload_end: usize,
    validate: bool,
) -> Result<InstalledRevision, PackageLedgerError> {
    const REV_BYTES: usize = 94;
    if *pos + REV_BYTES > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let p = *pos;
    let version = SemVer::new(
        read_u32(bytes, p),
        read_u32(bytes, p + 4),
        read_u32(bytes, p + 8),
    );
    let source =
        PackageSource::from_u8(bytes[p + 12]).ok_or(PackageLedgerError::InvalidDiscriminant)?;
    let has_layer = match bytes[p + 13] {
        0 => false,
        1 => true,
        _ => return Err(PackageLedgerError::InvalidDiscriminant),
    };
    let mut artifact_sha256 = [0u8; 32];
    artifact_sha256.copy_from_slice(&bytes[p + 14..p + 46]);
    if validate && is_zero_digest(&artifact_sha256) {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    let mut layer_raw = [0u8; 32];
    layer_raw.copy_from_slice(&bytes[p + 46..p + 78]);
    let layer_digest = if has_layer {
        let d = LayerDigest(layer_raw);
        if validate && !d.is_valid() {
            return Err(PackageLedgerError::PolicyViolation(
                PackageError::InvalidDigest,
            ));
        }
        Some(d)
    } else {
        None
    };
    let installed_at_ms = read_u64(bytes, p + 78);
    let size_bytes = read_u64(bytes, p + 86);
    *pos += REV_BYTES;
    Ok(InstalledRevision {
        version,
        source,
        artifact_sha256,
        layer_digest,
        installed_at_ms,
        size_bytes,
    })
}

#[inline]
fn is_zero_digest(d: &[u8; 32]) -> bool {
    let (chunks, _) = d.as_chunks::<8>();
    (u64::from_ne_bytes(chunks[0])
        | u64::from_ne_bytes(chunks[1])
        | u64::from_ne_bytes(chunks[2])
        | u64::from_ne_bytes(chunks[3]))
        == 0
}

fn digest_key(digest: &[u8; 32]) -> u64 {
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

fn name_key(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn index_insert_sorted(index: &mut Vec<(u64, u16)>, key: u64, slot: u16) {
    let pos = index.partition_point(|&(k, s)| k < key || (k == key && s < slot));
    index.insert(pos, (key, slot));
}

fn index_remove_slot(index: &mut Vec<(u64, u16)>, key: u64, removed_slot: usize) {
    let target = removed_slot as u16;
    if let Ok(pos) = index.binary_search(&(key, target)) {
        index.remove(pos);
    }
    for &mut (_, ref mut slot) in index.iter_mut() {
        if *slot > target {
            *slot -= 1;
        }
    }
}

fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn push_bool_str(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn write_bool_fmt(out: &mut impl fmt::Write, v: bool) -> fmt::Result {
    out.write_str(if v { "true" } else { "false" })
}

#[inline]
fn write_u64_fmt(out: &mut impl fmt::Write, mut val: u64) -> fmt::Result {
    if val == 0 {
        return out.write_str("0");
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    let s = core::str::from_utf8(&buf[i..]).map_err(|_| fmt::Error)?;
    out.write_str(s)
}

fn copy_installed_slice_into(src: &[InstalledPackage], dst: &mut Vec<InstalledPackage>) {
    if dst.capacity() < src.len() {
        dst.reserve(src.len().saturating_sub(dst.len()));
    }
    for (idx, item) in src.iter().enumerate() {
        if idx < dst.len() {
            let slot = &mut dst[idx];
            slot.canonical_id.clear();
            slot.canonical_id.push_str(&item.canonical_id);
            slot.active = item.active;
            slot.previous_good = item.previous_good;
        } else {
            dst.push(item.clone());
        }
    }
    dst.truncate(src.len());
}

fn copy_cached_slice_into(src: &[CachedArtifact], dst: &mut Vec<CachedArtifact>) {
    if dst.capacity() < src.len() {
        dst.reserve(src.len().saturating_sub(dst.len()));
    }
    for (idx, item) in src.iter().enumerate() {
        if idx < dst.len() {
            let slot = &mut dst[idx];
            slot.canonical_id.clear();
            slot.canonical_id.push_str(&item.canonical_id);
            slot.version = item.version;
            slot.sha256 = item.sha256;
            slot.source = item.source;
            slot.size_bytes = item.size_bytes;
            slot.pinned = item.pinned;
            slot.last_used_ms = item.last_used_ms;
        } else {
            dst.push(item.clone());
        }
    }
    dst.truncate(src.len());
}

fn copy_layers_slice_into(src: &[LayerRecord], dst: &mut Vec<LayerRecord>) {
    if dst.capacity() < src.len() {
        dst.reserve(src.len().saturating_sub(dst.len()));
    }
    for (idx, item) in src.iter().enumerate() {
        if idx < dst.len() {
            let slot = &mut dst[idx];
            slot.digest = item.digest;
            slot.size_bytes = item.size_bytes;
            slot.pinned_containers.clear();
            if slot.pinned_containers.capacity() < item.pinned_containers.len() {
                slot.pinned_containers.reserve(item.pinned_containers.len());
            }
            slot.pinned_containers
                .extend_from_slice(&item.pinned_containers);
        } else {
            dst.push(item.clone());
        }
    }
    dst.truncate(src.len());
}

fn parse_installed_record<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    payload_end: usize,
    validate: bool,
) -> Result<(&'a str, InstalledRevision, Option<InstalledRevision>), PackageLedgerError> {
    if *pos + 2 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name_len = usize::from(bytes[*pos]);
    let has_prev = match bytes[*pos + 1] {
        0 => false,
        1 => true,
        _ => return Err(PackageLedgerError::InvalidDiscriminant),
    };
    *pos += 2;
    if *pos + name_len > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name = core::str::from_utf8(&bytes[*pos..*pos + name_len])
        .map_err(|_| PackageLedgerError::InvalidUtf8)?;
    if validate {
        validate_package_name(name).map_err(PackageLedgerError::PolicyViolation)?;
    }
    *pos += name_len;
    let active = decode_revision(bytes, pos, payload_end, validate)?;
    let previous_good = if has_prev {
        Some(decode_revision(bytes, pos, payload_end, validate)?)
    } else {
        None
    };
    Ok((name, active, previous_good))
}

struct ParsedCachedRecord<'a> {
    name: &'a str,
    version: SemVer,
    sha256: [u8; 32],
    source: PackageSource,
    size_bytes: u64,
    pinned: bool,
    last_used_ms: u64,
}

fn parse_cached_record<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    payload_end: usize,
    validate: bool,
) -> Result<ParsedCachedRecord<'a>, PackageLedgerError> {
    if *pos + 4 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name_len = usize::from(bytes[*pos]);
    let source =
        PackageSource::from_u8(bytes[*pos + 1]).ok_or(PackageLedgerError::InvalidDiscriminant)?;
    let pinned = match bytes[*pos + 2] {
        0 => false,
        1 => true,
        _ => return Err(PackageLedgerError::InvalidDiscriminant),
    };
    *pos += 4;
    if *pos + name_len + 60 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name = core::str::from_utf8(&bytes[*pos..*pos + name_len])
        .map_err(|_| PackageLedgerError::InvalidUtf8)?;
    if validate {
        validate_package_name(name).map_err(PackageLedgerError::PolicyViolation)?;
    }
    *pos += name_len;
    let version = SemVer::new(
        read_u32(bytes, *pos),
        read_u32(bytes, *pos + 4),
        read_u32(bytes, *pos + 8),
    );
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&bytes[*pos + 12..*pos + 44]);
    if validate && is_zero_digest(&sha256) {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    let size_bytes = read_u64(bytes, *pos + 44);
    let last_used_ms = read_u64(bytes, *pos + 52);
    *pos += 60;
    Ok(ParsedCachedRecord {
        name,
        version,
        sha256,
        source,
        size_bytes,
        pinned,
        last_used_ms,
    })
}

fn parse_layer_record_meta(
    bytes: &[u8],
    pos: &mut usize,
    payload_end: usize,
    validate: bool,
) -> Result<(LayerDigest, u64, usize, usize), PackageLedgerError> {
    if *pos + 42 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let mut raw = [0u8; 32];
    raw.copy_from_slice(&bytes[*pos..*pos + 32]);
    let digest = LayerDigest(raw);
    if validate && !digest.is_valid() {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    let size_bytes = read_u64(bytes, *pos + 32);
    let ref_count = usize::from(u16::from_le_bytes([bytes[*pos + 40], bytes[*pos + 41]]));
    *pos += 42;
    if ref_count > MAX_CONTAINERS_PER_LAYER || *pos + ref_count * 8 > payload_end {
        return Err(PackageLedgerError::MalformedLayout);
    }
    let container_pos = *pos;
    *pos += ref_count * 8;
    Ok((digest, size_bytes, ref_count, container_pos))
}

#[inline]
fn is_zero_slice(slice: &[u8]) -> bool {
    let (chunks, rem) = slice.as_chunks::<8>();
    let mut acc = 0u64;
    for &c in chunks {
        acc |= u64::from_ne_bytes(c);
    }
    if acc != 0 {
        return false;
    }
    !rem.iter().any(|&b| b != 0)
}

fn validate_revision_slice(
    bytes: &[u8],
    pos: &mut usize,
    payload_end: usize,
) -> Result<(), PackageLedgerError> {
    const REV_BYTES: usize = 94;
    if *pos + REV_BYTES > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let p = *pos;
    if PackageSource::from_u8(bytes[p + 12]).is_none() {
        return Err(PackageLedgerError::InvalidDiscriminant);
    }
    let has_layer = match bytes[p + 13] {
        0 => false,
        1 => true,
        _ => return Err(PackageLedgerError::InvalidDiscriminant),
    };
    if is_zero_slice(&bytes[p + 14..p + 46]) {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    if has_layer && is_zero_slice(&bytes[p + 46..p + 78]) {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    *pos += REV_BYTES;
    Ok(())
}

fn validate_installed_slice(
    bytes: &[u8],
    pos: &mut usize,
    payload_end: usize,
) -> Result<(), PackageLedgerError> {
    if *pos + 2 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name_len = usize::from(bytes[*pos]);
    let has_prev = match bytes[*pos + 1] {
        0 => false,
        1 => true,
        _ => return Err(PackageLedgerError::InvalidDiscriminant),
    };
    *pos += 2;
    if *pos + name_len > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name = core::str::from_utf8(&bytes[*pos..*pos + name_len])
        .map_err(|_| PackageLedgerError::InvalidUtf8)?;
    validate_package_name(name).map_err(PackageLedgerError::PolicyViolation)?;
    *pos += name_len;
    validate_revision_slice(bytes, pos, payload_end)?;
    if has_prev {
        validate_revision_slice(bytes, pos, payload_end)?;
    }
    Ok(())
}

fn validate_cached_slice(
    bytes: &[u8],
    pos: &mut usize,
    payload_end: usize,
) -> Result<(), PackageLedgerError> {
    if *pos + 4 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name_len = usize::from(bytes[*pos]);
    if PackageSource::from_u8(bytes[*pos + 1]).is_none() || bytes[*pos + 2] > 1 {
        return Err(PackageLedgerError::InvalidDiscriminant);
    }
    *pos += 4;
    if *pos + name_len + 60 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    let name = core::str::from_utf8(&bytes[*pos..*pos + name_len])
        .map_err(|_| PackageLedgerError::InvalidUtf8)?;
    validate_package_name(name).map_err(PackageLedgerError::PolicyViolation)?;
    *pos += name_len;
    if is_zero_slice(&bytes[*pos + 12..*pos + 44]) {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    *pos += 60;
    Ok(())
}

fn validate_layer_slice(
    bytes: &[u8],
    pos: &mut usize,
    payload_end: usize,
) -> Result<(), PackageLedgerError> {
    if *pos + 42 > payload_end {
        return Err(PackageLedgerError::Truncated);
    }
    if is_zero_slice(&bytes[*pos..*pos + 32]) {
        return Err(PackageLedgerError::PolicyViolation(
            PackageError::InvalidDigest,
        ));
    }
    let ref_count = usize::from(u16::from_le_bytes([bytes[*pos + 40], bytes[*pos + 41]]));
    *pos += 42;
    if ref_count > MAX_CONTAINERS_PER_LAYER || *pos + ref_count * 8 > payload_end {
        return Err(PackageLedgerError::MalformedLayout);
    }
    *pos += ref_count * 8;
    Ok(())
}
