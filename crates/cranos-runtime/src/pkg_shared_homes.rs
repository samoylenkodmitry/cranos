#![forbid(unsafe_code)]
//! User-installable Linux app revisions, disposable untrusted AUR builder provenance,
//! atomic publish/rollback, and isolated <-> shared guest-group saved-home preservation.
//!
//! Design invariants:
//! - Boot-owned trusted catalog entries (`LINUX.CFG`) are strictly read-only and never
//!   modified, shadowed, or hidden by user package installs, failed updates, or removals.
//! - Every user-installed app carries a separate entry point, an immutable package revision
//!   bound to its verified SHA-256 payload digest, structured builder provenance (requiring
//!   disposable untrusted sandbox isolation + non-zero PKGBUILD SHA-256 for AUR packages),
//!   a permanent isolated [`SavedHomeId`], and an optional named [`SharedGroupId`].
//! - Switching an app between [`HomeMode::Isolated`] and [`HomeMode::SharedGroup`] updates
//!   only its active home binding atomically while keeping both its isolated saved home and
//!   every shared group saved home completely intact on disk.

use alloc::string::String;
use alloc::vec::Vec;

use crate::measured_boot_policy::sha256_bytes;
use crate::vram_layout::push_json_escaped;

/// Canonical header magic for persisted package-and-home state manifests.
pub const MANIFEST_MAGIC: &str = "CRNPKGSH01";
/// Maximum user-installed package records managed concurrently.
pub const MAX_USER_PACKAGES: usize = 64;
/// Maximum named shared guest groups managed concurrently.
pub const MAX_SHARED_GROUPS: usize = 32;
/// Maximum immutable staged revision payload size verified in-store (512 KiB).
pub const MAX_REVISION_PAYLOAD_BYTES: usize = 512 * 1024;
/// Maximum single saved-home file size read or written through the host bridge (256 KiB).
pub const MAX_HOME_FILE_BYTES: usize = 256 * 1024;
/// Maximum persisted manifest size (128 KiB).
pub const MAX_MANIFEST_BYTES: usize = 128 * 1024;

const STORE_SUBDIR: &str = "PkgStore";
const REVS_SUBDIR: &str = "PkgStore/revs";
const HOMES_SUBDIR: &str = "PkgStore/homes";
const STATE_FILE: &str = "PkgStore/STATE.CFG";
const BACKUP_FILE: &str = "PkgStore/STATE.BAK";

/// Monotonically increasing immutable package revision identifier (`>= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackageRevisionId(pub u64);

/// Validated immutable saved-home identifier (`iso-<app>-<8hex>` or `grp-<group>-<8hex>`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SavedHomeId(String);

impl SavedHomeId {
    /// Returns the validated saved-home identifier string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns `true` when this saved home belongs to an isolated per-app slot.
    pub fn is_isolated(&self) -> bool {
        self.0.starts_with("iso-")
    }

    /// Returns `true` when this saved home belongs to a named shared guest group.
    pub fn is_shared_group(&self) -> bool {
        self.0.starts_with("grp-")
    }
}

/// Validated named shared guest-group identifier (`[a-z0-9][a-z0-9_-]{0,31}`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharedGroupId(String);

impl SharedGroupId {
    /// Parses and validates a named shared guest-group identifier.
    pub fn new(raw: &str) -> Result<Self, PkgStoreError> {
        validate_slug(raw, 32, "shared group id")?;
        Ok(Self(String::from(raw)))
    }

    /// Returns the validated group name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Active container/home attachment mode of a user-installed Linux application.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HomeMode {
    /// App runs isolated with its own permanent `isolated_home_id`.
    Isolated,
    /// App runs in the named shared guest group with the group's shared saved home,
    /// preserving its permanent `isolated_home_id` untouched on disk.
    SharedGroup(SharedGroupId),
}

impl HomeMode {
    /// Returns `"isolated"` or `"shared"`.
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Isolated => "isolated",
            Self::SharedGroup(_) => "shared",
        }
    }

    /// Returns the active shared group name when in [`Self::SharedGroup`] mode.
    pub fn group_name(&self) -> Option<&str> {
        match self {
            Self::Isolated => None,
            Self::SharedGroup(g) => Some(g.as_str()),
        }
    }
}

/// Source classification for a user-installed Linux package revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageOrigin {
    /// Signed package from an Arch official repository (`core`, `extra`, `multilib`).
    OfficialRepo,
    /// User-submitted AUR build script treated strictly as untrusted code.
    AurUntrusted,
}

impl PackageOrigin {
    /// Returns the canonical wire string (`"official"` or `"aur"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OfficialRepo => "official",
            Self::AurUntrusted => "aur",
        }
    }

    /// Parses `"official"` or `"aur"`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "official" => Some(Self::OfficialRepo),
            "aur" => Some(Self::AurUntrusted),
            _ => None,
        }
    }
}

/// Isolation attestation produced by the disposable package builder guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuilderIsolationReceipt {
    /// Must be `true`: build ran inside an ephemeral disposable guest with no host catalog rights.
    pub disposable_guest: bool,
    /// Must be `true` for AUR builds: PKGBUILD executed in an untrusted unprivileged sandbox.
    pub aur_untrusted_sandbox: bool,
    /// Monotonic non-zero builder job identifier echoed in the build receipt.
    pub builder_job_id: u64,
    /// Unix/monotonic timestamp (seconds) when the immutable revision artifact was sealed.
    pub built_at_secs: u64,
}

/// Verifiable origin and disposable-builder provenance attached to each immutable revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageProvenance {
    /// Official repository vs. untrusted AUR build script.
    pub origin: PackageOrigin,
    /// Repository name (`"extra"`, `"core"`, `"aur"`, etc.).
    pub repo_name: String,
    /// Upstream package identifier.
    pub package_name: String,
    /// Upstream package version string (e.g. `"2.7.9-1"`).
    pub upstream_version: String,
    /// HTTPS upstream package or AUR metadata URL.
    pub upstream_url: String,
    /// Required non-zero SHA-256 of the untrusted `PKGBUILD` script for AUR packages.
    pub pkgbuild_sha256: Option<[u8; 32]>,
    /// Builder sandbox isolation receipt.
    pub receipt: BuilderIsolationReceipt,
}

impl PackageProvenance {
    /// Validates all provenance fields and fail-closed untrusted AUR isolation requirements.
    pub fn validate(&self) -> Result<(), PkgStoreError> {
        if !self.receipt.disposable_guest || self.receipt.builder_job_id == 0 {
            return Err(PkgStoreError::UntrustedBuilderRequired);
        }
        validate_package_name(&self.package_name)?;
        validate_version(&self.upstream_version)?;
        validate_https_url(&self.upstream_url)?;
        match self.origin {
            PackageOrigin::AurUntrusted => {
                if !self.receipt.aur_untrusted_sandbox {
                    return Err(PkgStoreError::UntrustedBuilderRequired);
                }
                if self.repo_name != "aur" {
                    return Err(PkgStoreError::InvalidIdentifier(
                        "AUR provenance repo_name must be 'aur'",
                    ));
                }
                let Some(hash) = self.pkgbuild_sha256 else {
                    return Err(PkgStoreError::MissingAurProvenance);
                };
                if hash == [0u8; 32] {
                    return Err(PkgStoreError::MissingAurProvenance);
                }
            }
            PackageOrigin::OfficialRepo => {
                validate_slug(&self.repo_name, 24, "official repository name")?;
                if self.repo_name == "aur" {
                    return Err(PkgStoreError::InvalidIdentifier(
                        "official package cannot claim 'aur' repository",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Writes a human-readable provenance summary into `out` suitable for UI/API display.
    pub fn display_summary_into(&self, out: &mut String) {
        match self.origin {
            PackageOrigin::AurUntrusted => {
                out.push_str("AUR (untrusted PKGBUILD sha256:");
                if let Some(hash) = self.pkgbuild_sha256 {
                    push_hex_prefix8(out, &hash);
                } else {
                    out.push_str("missing");
                }
                out.push_str("..., disposable sandbox job #");
                push_u64_dec(out, self.receipt.builder_job_id);
                out.push_str(") ");
            }
            PackageOrigin::OfficialRepo => {
                out.push_str("Official [");
                out.push_str(&self.repo_name);
                out.push_str("] (disposable builder job #");
                push_u64_dec(out, self.receipt.builder_job_id);
                out.push_str(") ");
            }
        }
        out.push_str(&self.package_name);
        out.push(' ');
        out.push_str(&self.upstream_version);
        out.push_str(" - ");
        out.push_str(&self.upstream_url);
    }
}

/// Immutable, content-addressed published package revision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImmutableRevision {
    /// Strictly increasing revision number.
    pub revision: PackageRevisionId,
    /// Separate executable entry point inside the package image.
    pub entry_point: String,
    /// Verified SHA-256 digest of the immutable staged revision artifact.
    pub content_sha256: [u8; 32],
    /// Size of the immutable revision artifact in bytes.
    pub payload_bytes: u64,
    /// Provenance & disposable-builder isolation attestation.
    pub provenance: PackageProvenance,
}

/// Read-only view of a boot-owned trusted catalog entry from `LINUX.CFG`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustedCatalogEntry {
    /// Read-only container image stem.
    pub image: String,
    /// Trusted catalog program entry point.
    pub program: String,
    /// Display label from `LINUX.CFG`.
    pub label: String,
    /// Optional trusted share group name.
    pub share_group: Option<String>,
    /// Optional trusted home directory spec.
    pub home_dir: Option<String>,
}

/// Named shared guest group carrying its own unique, non-colliding saved home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedGroupRecord {
    /// Validated shared guest-group identifier.
    pub group: SharedGroupId,
    /// Unique saved home shared by members currently attached to this group.
    pub group_home_id: SavedHomeId,
    /// Creation timestamp (seconds).
    pub created_at_secs: u64,
}

/// User-installed Linux application record with immutable revision pointer and separate homes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserPackageRecord {
    /// Unique user app identifier (cannot shadow trusted catalog entries).
    pub app_id: String,
    /// Display label.
    pub label: String,
    /// Currently active immutable package revision.
    pub active_revision: ImmutableRevision,
    /// Previous immutable package revision retained for atomic rollback.
    pub previous_revision: Option<ImmutableRevision>,
    /// Total immutable revisions published for this application.
    pub revision_history_count: u32,
    /// Permanent isolated saved-home ID (never deleted or overwritten during mode switches).
    pub isolated_home_id: SavedHomeId,
    /// Active attachment mode (`Isolated` or `SharedGroup`).
    pub mode: HomeMode,
}

impl UserPackageRecord {
    /// Resolves the saved home ID currently active for this app's mode.
    pub fn active_home_id<'a>(
        &'a self,
        groups: &'a [SharedGroupRecord],
    ) -> Option<&'a SavedHomeId> {
        match &self.mode {
            HomeMode::Isolated => Some(&self.isolated_home_id),
            HomeMode::SharedGroup(group) => groups
                .iter()
                .find(|g| g.group == *group)
                .map(|g| &g.group_home_id),
        }
    }
}

/// Request to atomically stage, verify, and publish an immutable package revision.
#[derive(Clone, Debug)]
pub struct PublishStageRequest<'a> {
    /// Unique user application identifier.
    pub app_id: &'a str,
    /// Human-readable display label.
    pub label: &'a str,
    /// Separate executable entry point inside the package image.
    pub entry_point: &'a str,
    /// Expected SHA-256 digest of `staged_payload`.
    pub declared_sha256: [u8; 32],
    /// Staged immutable package artifact bytes emitted by the disposable builder guest.
    pub staged_payload: &'a [u8],
    /// Provenance & disposable-builder isolation receipt.
    pub provenance: PackageProvenance,
    /// Optional initial named shared guest group (only applied when creating a new app).
    pub initial_group: Option<&'a str>,
}

/// Outcome returned after a successful atomic publish or update.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishOutcome {
    /// User application identifier.
    pub app_id: String,
    /// Newly activated immutable revision ID.
    pub revision: PackageRevisionId,
    /// Previously active revision ID if this publish updated an existing app.
    pub replaced_revision: Option<PackageRevisionId>,
    /// Verified SHA-256 digest of the active revision.
    pub content_sha256: [u8; 32],
    /// Permanent isolated saved home ID.
    pub isolated_home_id: SavedHomeId,
    /// Currently active saved home ID.
    pub active_home_id: SavedHomeId,
    /// Active home mode.
    pub mode: HomeMode,
}

/// Outcome returned after switching an application between isolated and shared modes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModeSwitchOutcome {
    /// User application identifier.
    pub app_id: String,
    /// Previous home mode before the switch.
    pub previous_mode: HomeMode,
    /// New active home mode after the switch.
    pub active_mode: HomeMode,
    /// Permanent isolated saved home ID (preserved intact).
    pub isolated_home_id: SavedHomeId,
    /// Active saved home ID after the switch.
    pub active_home_id: SavedHomeId,
    /// Previous active saved home ID before the switch (preserved intact).
    pub preserved_previous_home_id: SavedHomeId,
}

/// Outcome returned after writing a file inside an app's currently active saved home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeFileReceipt {
    /// User application identifier.
    pub app_id: String,
    /// Saved home ID that received the write.
    pub home_id: SavedHomeId,
    /// Active home mode at write time.
    pub mode: HomeMode,
    /// Canonical relative path inside the active saved home.
    pub rel_path: String,
    /// Absolute path on the dedicated storage volume.
    pub abs_path: String,
    /// Exact byte length written.
    pub bytes: usize,
    /// SHA-256 digest of the committed file bytes.
    pub sha256: [u8; 32],
}

/// Typed fail-closed error surface for the user package & shared-home store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PkgStoreError {
    /// No separate writable non-ESP storage volume is mounted.
    NoStorageVolume,
    /// Identifier, label, version, or URL violated validation rules.
    InvalidIdentifier(&'static str),
    /// Relative home path contained traversal, reserved names, or forbidden characters.
    InvalidPath(&'static str),
    /// User app ID attempted to collide with or shadow a trusted catalog entry.
    TrustedCatalogConflict,
    /// Build lacked required disposable-guest or untrusted-AUR-sandbox attestation.
    UntrustedBuilderRequired,
    /// AUR package lacked a required non-zero `PKGBUILD` SHA-256 digest.
    MissingAurProvenance,
    /// Staged bytes or on-disk immutable artifact did not match expected SHA-256.
    DigestMismatch,
    /// Requested user application ID does not exist.
    AppNotFound,
    /// Requested shared guest group does not exist.
    GroupNotFound,
    /// Application has no previous immutable revision to roll back to.
    NoPreviousRevision,
    /// Store capacity or payload size limit exceeded.
    CapacityExceeded(&'static str),
    /// Persisted manifest failed format or SHA-256 integrity verification.
    CorruptManifest(&'static str),
    /// Requested file does not exist inside the app's active saved home.
    FileNotFound,
    /// Underlying storage backend reported an I/O failure.
    IoError(&'static str),
}

impl PkgStoreError {
    /// Returns the HTTP status line for API responses.
    pub const fn http_status(&self) -> &'static str {
        match self {
            Self::NoStorageVolume => "503 Service Unavailable",
            Self::InvalidIdentifier(_) | Self::InvalidPath(_) | Self::MissingAurProvenance => {
                "400 Bad Request"
            }
            Self::UntrustedBuilderRequired => "403 Forbidden",
            Self::AppNotFound | Self::GroupNotFound | Self::FileNotFound => "404 Not Found",
            Self::TrustedCatalogConflict | Self::NoPreviousRevision => "409 Conflict",
            Self::DigestMismatch => "422 Unprocessable Entity",
            Self::CapacityExceeded(_) => "507 Insufficient Storage",
            Self::CorruptManifest(_) | Self::IoError(_) => "500 Internal Server Error",
        }
    }

    /// Returns a stable machine-readable error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::NoStorageVolume => "no_package_volume",
            Self::InvalidIdentifier(_) => "invalid_identifier",
            Self::InvalidPath(_) => "invalid_path",
            Self::TrustedCatalogConflict => "trusted_catalog_conflict",
            Self::UntrustedBuilderRequired => "untrusted_builder_required",
            Self::MissingAurProvenance => "missing_aur_provenance",
            Self::DigestMismatch => "digest_mismatch",
            Self::AppNotFound => "app_not_found",
            Self::GroupNotFound => "group_not_found",
            Self::NoPreviousRevision => "no_previous_revision",
            Self::CapacityExceeded(_) => "capacity_exceeded",
            Self::CorruptManifest(_) => "corrupt_manifest",
            Self::FileNotFound => "file_not_found",
            Self::IoError(_) => "io_error",
        }
    }

    /// Returns a concise human-readable error message.
    pub const fn message(&self) -> &'static str {
        match self {
            Self::NoStorageVolume => {
                "No separate writable data volume is available for user packages"
            }
            Self::InvalidIdentifier(m)
            | Self::InvalidPath(m)
            | Self::CapacityExceeded(m)
            | Self::CorruptManifest(m)
            | Self::IoError(m) => m,
            Self::TrustedCatalogConflict => {
                "User package ID conflicts with a boot-owned trusted catalog entry"
            }
            Self::UntrustedBuilderRequired => {
                "Package publish requires a disposable untrusted builder sandbox receipt"
            }
            Self::MissingAurProvenance => {
                "AUR package publish requires a non-zero PKGBUILD SHA-256 provenance digest"
            }
            Self::DigestMismatch => "Package artifact SHA-256 digest verification failed",
            Self::AppNotFound => "User-installed application not found",
            Self::GroupNotFound => "Named shared guest group not found",
            Self::NoPreviousRevision => {
                "Application has no previous immutable revision for rollback"
            }
            Self::FileNotFound => "File not found in active saved home",
        }
    }

    /// Serializes this error as JSON `{"ok":false,"code":...,"error":...}` into `out`.
    pub fn write_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":false,\"code\":\"");
        out.push_str(self.code());
        out.push_str("\",\"error\":\"");
        push_json_escaped(out, self.message());
        out.push_str("\"}");
    }
}

/// Directory entry returned when listing an app's active saved home.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeDirEntry {
    /// Entry basename.
    pub name: String,
    /// `true` when the entry is a subdirectory.
    pub is_dir: bool,
    /// File size in bytes (`0` for directories).
    pub bytes: u32,
}

/// Abstract durable storage backend used by [`PkgSharedHomesStore`].
pub trait PkgStoreBackend {
    /// Creates `abs_path` and any missing parent directories.
    fn ensure_dir(&mut self, abs_path: &str) -> Result<(), &'static str>;
    /// Atomically writes `data` to `abs_path` with readback verification.
    fn write_verified(&mut self, abs_path: &str, data: &[u8]) -> Result<(), &'static str>;
    /// Reads up to `max_bytes` from `abs_path`.
    fn read_file(&mut self, abs_path: &str, max_bytes: usize) -> Result<Vec<u8>, &'static str>;
    /// Removes `abs_path` from storage.
    fn remove_file(&mut self, abs_path: &str) -> Result<(), &'static str>;
    /// Lists `(name, is_dir, size_bytes)` entries inside `abs_path`.
    fn list_dir(&mut self, abs_path: &str) -> Result<Vec<(String, bool, u32)>, &'static str>;
}

/// Pure-safe manager for trusted catalog separation, immutable user package revisions,
/// untrusted AUR provenance, atomic publish/rollback, and isolated <-> shared saved homes.
#[derive(Clone, Debug)]
pub struct PkgSharedHomesStore {
    volume_root: String,
    trusted_catalog: Vec<TrustedCatalogEntry>,
    user_packages: Vec<UserPackageRecord>,
    shared_groups: Vec<SharedGroupRecord>,
    next_revision_id: u64,
    next_home_seq: u64,
    recovered_from_backup: bool,
    last_manifest_bytes: Vec<u8>,
}

impl PkgSharedHomesStore {
    /// Hydrates or initializes the store on a dedicated non-ESP volume root (e.g. `"/data0"`).
    ///
    /// - Rejects `/esp*` and invalid roots fail-closed.
    /// - Keeps `trusted_catalog` strictly read-only and always readable.
    /// - Verifies `STATE.CFG` SHA-256 trailer and automatically recovers from `STATE.BAK` if primary
    ///   manifest is corrupt or truncated.
    /// - Re-verifies every active user package's immutable revision artifact SHA-256 on disk.
    pub fn hydrate(
        backend: &mut impl PkgStoreBackend,
        volume_root: &str,
        trusted_catalog: Vec<TrustedCatalogEntry>,
    ) -> Result<Self, PkgStoreError> {
        validate_volume_root(volume_root)?;
        ensure_base_dirs(backend, volume_root)?;

        let state_path = join_root_rel(volume_root, STATE_FILE);
        let backup_path = join_root_rel(volume_root, BACKUP_FILE);

        let mut recovered_from_backup = false;
        let parsed = match backend.read_file(&state_path, MAX_MANIFEST_BYTES) {
            Ok(raw) => match parse_manifest(&raw) {
                Ok(state) => Some((state, raw)),
                Err(_) => match backend.read_file(&backup_path, MAX_MANIFEST_BYTES) {
                    Ok(bak) => {
                        let state = parse_manifest(&bak)?;
                        recovered_from_backup = true;
                        let _ = backend.write_verified(&state_path, &bak);
                        Some((state, bak))
                    }
                    Err(_) => {
                        return Err(PkgStoreError::CorruptManifest(
                            "corrupt primary manifest and no valid backup",
                        ));
                    }
                },
            },
            Err(_) => match backend.read_file(&backup_path, MAX_MANIFEST_BYTES) {
                Ok(bak) => {
                    let state = parse_manifest(&bak)?;
                    recovered_from_backup = true;
                    let _ = backend.write_verified(&state_path, &bak);
                    Some((state, bak))
                }
                Err(_) => None,
            },
        };

        let mut store = match parsed {
            Some((state, raw)) => Self {
                volume_root: String::from(volume_root),
                trusted_catalog,
                user_packages: state.user_packages,
                shared_groups: state.shared_groups,
                next_revision_id: state.next_revision_id.max(1),
                next_home_seq: state.next_home_seq.max(1),
                recovered_from_backup,
                last_manifest_bytes: raw,
            },
            None => Self {
                volume_root: String::from(volume_root),
                trusted_catalog,
                user_packages: Vec::new(),
                shared_groups: Vec::new(),
                next_revision_id: 1,
                next_home_seq: 1,
                recovered_from_backup: false,
                last_manifest_bytes: Vec::new(),
            },
        };

        // Re-verify every hydrated active revision artifact on disk against its recorded SHA-256.
        for pkg in &store.user_packages {
            verify_revision_artifact(
                backend,
                &store.volume_root,
                &pkg.app_id,
                &pkg.active_revision,
            )?;
        }
        // Ensure home directories exist for every hydrated isolated and shared home.
        for pkg in &store.user_packages {
            let dir = home_dir_path(&store.volume_root, &pkg.isolated_home_id);
            backend.ensure_dir(&dir).map_err(PkgStoreError::IoError)?;
        }
        for grp in &store.shared_groups {
            let dir = home_dir_path(&store.volume_root, &grp.group_home_id);
            backend.ensure_dir(&dir).map_err(PkgStoreError::IoError)?;
        }
        // Ensure internal counters remain strictly ahead of all hydrated IDs.
        for pkg in &store.user_packages {
            if pkg.active_revision.revision.0 >= store.next_revision_id {
                store.next_revision_id = pkg.active_revision.revision.0.saturating_add(1);
            }
            if let Some(prev) = &pkg.previous_revision
                && prev.revision.0 >= store.next_revision_id
            {
                store.next_revision_id = prev.revision.0.saturating_add(1);
            }
        }
        Ok(store)
    }

    /// Returns the dedicated non-ESP volume root backing this store (e.g. `"/data0"`).
    pub fn volume_root(&self) -> &str {
        &self.volume_root
    }

    /// Returns `true` if hydration recovered automatically from `STATE.BAK`.
    pub const fn recovered_from_backup(&self) -> bool {
        self.recovered_from_backup
    }

    /// Refreshes the read-only boot-owned trusted catalog view without touching user state.
    pub fn set_trusted_catalog(&mut self, entries: Vec<TrustedCatalogEntry>) {
        self.trusted_catalog = entries;
    }

    /// Returns the strictly read-only trusted catalog entries.
    pub fn trusted_catalog(&self) -> &[TrustedCatalogEntry] {
        &self.trusted_catalog
    }

    /// Returns all published user-installed package records.
    pub fn user_packages(&self) -> &[UserPackageRecord] {
        &self.user_packages
    }

    /// Returns all named shared guest groups and their unique saved homes.
    pub fn shared_groups(&self) -> &[SharedGroupRecord] {
        &self.shared_groups
    }

    /// Looks up a user-installed package record by `app_id`.
    pub fn find_user_package(&self, app_id: &str) -> Option<&UserPackageRecord> {
        self.user_packages.iter().find(|p| p.app_id == app_id)
    }

    /// Looks up a named shared guest group record by group name.
    pub fn find_shared_group(&self, group_name: &str) -> Option<&SharedGroupRecord> {
        self.shared_groups
            .iter()
            .find(|g| g.group.as_str() == group_name)
    }

    /// Atomically stages, verifies, and publishes an immutable package revision from a disposable
    /// package builder guest.
    ///
    /// On ANY validation, provenance, digest, or I/O error, the prior active revision, all saved
    /// homes, and the trusted catalog remain 100% unchanged.
    pub fn publish_revision(
        &mut self,
        backend: &mut impl PkgStoreBackend,
        req: &PublishStageRequest<'_>,
    ) -> Result<PublishOutcome, PkgStoreError> {
        validate_slug(req.app_id, 32, "user app id")?;
        validate_label(req.label)?;
        validate_entry_point(req.entry_point)?;
        req.provenance.validate()?;

        if self.conflicts_with_trusted_catalog(req.app_id) {
            return Err(PkgStoreError::TrustedCatalogConflict);
        }
        if req.staged_payload.is_empty() {
            return Err(PkgStoreError::InvalidIdentifier(
                "staged package payload is empty",
            ));
        }
        if req.staged_payload.len() > MAX_REVISION_PAYLOAD_BYTES {
            return Err(PkgStoreError::CapacityExceeded(
                "staged package payload exceeds revision size limit",
            ));
        }

        let actual_sha = sha256_bytes(req.staged_payload);
        if actual_sha != req.declared_sha256 {
            return Err(PkgStoreError::DigestMismatch);
        }

        let existing_idx = self
            .user_packages
            .iter()
            .position(|p| p.app_id == req.app_id);
        if existing_idx.is_none() && self.user_packages.len() >= MAX_USER_PACKAGES {
            return Err(PkgStoreError::CapacityExceeded(
                "maximum user-installed package count reached",
            ));
        }

        let initial_group = match req.initial_group {
            Some(g) if !g.is_empty() => Some(SharedGroupId::new(g)?),
            _ => None,
        };

        let rev_id = PackageRevisionId(self.next_revision_id);
        let new_rev = ImmutableRevision {
            revision: rev_id,
            entry_point: String::from(req.entry_point),
            content_sha256: actual_sha,
            payload_bytes: req.staged_payload.len() as u64,
            provenance: req.provenance.clone(),
        };

        // Step 1: Write immutable revision artifact to a unique revision path (never overwriting
        // the active revision) and verify SHA-256 readback before touching manifest state.
        let app_rev_dir = app_revs_dir(&self.volume_root, req.app_id);
        backend
            .ensure_dir(&app_rev_dir)
            .map_err(PkgStoreError::IoError)?;
        let rev_path = revision_artifact_path(&self.volume_root, req.app_id, rev_id);
        backend
            .write_verified(&rev_path, req.staged_payload)
            .map_err(PkgStoreError::IoError)?;
        if let Err(err) = verify_revision_artifact(backend, &self.volume_root, req.app_id, &new_rev)
        {
            let _ = backend.remove_file(&rev_path);
            return Err(err);
        }

        // Step 2: Prepare candidate next state (pure in-memory copy until manifest commits!).
        let mut next_packages = self.user_packages.clone();
        let mut next_groups = self.shared_groups.clone();
        let mut next_home_seq = self.next_home_seq;
        let next_revision_id = self.next_revision_id.saturating_add(1);

        let (replaced_revision, isolated_home_id, active_home_id, active_mode) =
            if let Some(idx) = existing_idx {
                let rec = &mut next_packages[idx];
                let old_rev = rec.active_revision.clone();
                let old_id = old_rev.revision;
                rec.label = String::from(req.label.trim());
                rec.previous_revision = Some(old_rev);
                rec.active_revision = new_rev;
                rec.revision_history_count = rec.revision_history_count.saturating_add(1);
                let active_home = rec
                    .active_home_id(&next_groups)
                    .cloned()
                    .unwrap_or_else(|| rec.isolated_home_id.clone());
                (
                    Some(old_id),
                    rec.isolated_home_id.clone(),
                    active_home,
                    rec.mode.clone(),
                )
            } else {
                let iso_home = allocate_unique_home_id(
                    "iso",
                    req.app_id,
                    &mut next_home_seq,
                    &next_packages,
                    &next_groups,
                );
                let iso_dir = home_dir_path(&self.volume_root, &iso_home);
                if let Err(e) = backend.ensure_dir(&iso_dir) {
                    let _ = backend.remove_file(&rev_path);
                    return Err(PkgStoreError::IoError(e));
                }

                let (mode, active_home) = if let Some(group) = initial_group {
                    let grp_home = match ensure_group_in_list(
                        backend,
                        &self.volume_root,
                        &group,
                        req.provenance.receipt.built_at_secs,
                        &mut next_home_seq,
                        &next_packages,
                        &mut next_groups,
                    ) {
                        Ok(h) => h,
                        Err(e) => {
                            let _ = backend.remove_file(&rev_path);
                            return Err(e);
                        }
                    };
                    (HomeMode::SharedGroup(group), grp_home)
                } else {
                    (HomeMode::Isolated, iso_home.clone())
                };

                next_packages.push(UserPackageRecord {
                    app_id: String::from(req.app_id),
                    label: String::from(req.label.trim()),
                    active_revision: new_rev,
                    previous_revision: None,
                    revision_history_count: 1,
                    isolated_home_id: iso_home.clone(),
                    mode: mode.clone(),
                });
                (None, iso_home, active_home, mode)
            };

        // Step 3: Atomically persist STATE.BAK + STATE.CFG with SHA-256 verification.
        let manifest_bytes = encode_manifest(
            &next_packages,
            &next_groups,
            next_revision_id,
            next_home_seq,
        );
        if let Err(err) = self.commit_manifest(backend, &manifest_bytes) {
            let _ = backend.remove_file(&rev_path);
            return Err(err);
        }

        // Step 4: Commit candidate state in memory only after durable disk verification.
        self.user_packages = next_packages;
        self.shared_groups = next_groups;
        self.next_revision_id = next_revision_id;
        self.next_home_seq = next_home_seq;
        self.last_manifest_bytes = manifest_bytes;

        Ok(PublishOutcome {
            app_id: String::from(req.app_id),
            revision: rev_id,
            replaced_revision,
            content_sha256: actual_sha,
            isolated_home_id,
            active_home_id,
            mode: active_mode,
        })
    }

    /// Atomically rolls back `app_id` to its previous immutable revision after verifying the
    /// previous revision's on-disk SHA-256 artifact integrity.
    pub fn rollback_revision(
        &mut self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
    ) -> Result<PublishOutcome, PkgStoreError> {
        let idx = self
            .user_packages
            .iter()
            .position(|p| p.app_id == app_id)
            .ok_or(PkgStoreError::AppNotFound)?;
        let target_prev = self.user_packages[idx]
            .previous_revision
            .clone()
            .ok_or(PkgStoreError::NoPreviousRevision)?;

        verify_revision_artifact(backend, &self.volume_root, app_id, &target_prev)?;

        let mut next_packages = self.user_packages.clone();
        let rec = &mut next_packages[idx];
        let old_active = rec.active_revision.clone();
        rec.active_revision = target_prev.clone();
        rec.previous_revision = Some(old_active.clone());

        let active_home_id = rec
            .active_home_id(&self.shared_groups)
            .cloned()
            .unwrap_or_else(|| rec.isolated_home_id.clone());
        let isolated_home_id = rec.isolated_home_id.clone();
        let mode = rec.mode.clone();

        let manifest_bytes = encode_manifest(
            &next_packages,
            &self.shared_groups,
            self.next_revision_id,
            self.next_home_seq,
        );
        self.commit_manifest(backend, &manifest_bytes)?;
        self.user_packages = next_packages;
        self.last_manifest_bytes = manifest_bytes;

        Ok(PublishOutcome {
            app_id: String::from(app_id),
            revision: target_prev.revision,
            replaced_revision: Some(old_active.revision),
            content_sha256: target_prev.content_sha256,
            isolated_home_id,
            active_home_id,
            mode,
        })
    }

    /// Switches `app_id` between [`HomeMode::Isolated`] and [`HomeMode::SharedGroup`] atomically,
    /// strictly preserving BOTH the app's permanent isolated saved home AND any named shared
    /// guest group saved home intact on disk.
    pub fn switch_home_mode(
        &mut self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
        target_mode: HomeMode,
        now_secs: u64,
    ) -> Result<ModeSwitchOutcome, PkgStoreError> {
        let idx = self
            .user_packages
            .iter()
            .position(|p| p.app_id == app_id)
            .ok_or(PkgStoreError::AppNotFound)?;

        let mut next_packages = self.user_packages.clone();
        let mut next_groups = self.shared_groups.clone();
        let mut next_home_seq = self.next_home_seq;

        let previous_mode = next_packages[idx].mode.clone();
        let isolated_home_id = next_packages[idx].isolated_home_id.clone();
        let preserved_previous_home_id = next_packages[idx]
            .active_home_id(&next_groups)
            .cloned()
            .unwrap_or_else(|| isolated_home_id.clone());

        let active_home_id = match &target_mode {
            HomeMode::Isolated => {
                let iso_dir = home_dir_path(&self.volume_root, &isolated_home_id);
                backend
                    .ensure_dir(&iso_dir)
                    .map_err(PkgStoreError::IoError)?;
                isolated_home_id.clone()
            }
            HomeMode::SharedGroup(group) => ensure_group_in_list(
                backend,
                &self.volume_root,
                group,
                now_secs,
                &mut next_home_seq,
                &next_packages,
                &mut next_groups,
            )?,
        };

        next_packages[idx].mode = target_mode.clone();

        let manifest_bytes = encode_manifest(
            &next_packages,
            &next_groups,
            self.next_revision_id,
            next_home_seq,
        );
        self.commit_manifest(backend, &manifest_bytes)?;
        self.user_packages = next_packages;
        self.shared_groups = next_groups;
        self.next_home_seq = next_home_seq;
        self.last_manifest_bytes = manifest_bytes;

        Ok(ModeSwitchOutcome {
            app_id: String::from(app_id),
            previous_mode,
            active_mode: target_mode,
            isolated_home_id,
            active_home_id,
            preserved_previous_home_id,
        })
    }

    /// Removes a user-installed package record without modifying the trusted catalog or deleting
    /// any shared guest group home.
    pub fn remove_user_app(
        &mut self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
    ) -> Result<(), PkgStoreError> {
        let idx = self
            .user_packages
            .iter()
            .position(|p| p.app_id == app_id)
            .ok_or(PkgStoreError::AppNotFound)?;
        let mut next_packages = self.user_packages.clone();
        next_packages.remove(idx);

        let manifest_bytes = encode_manifest(
            &next_packages,
            &self.shared_groups,
            self.next_revision_id,
            self.next_home_seq,
        );
        self.commit_manifest(backend, &manifest_bytes)?;
        self.user_packages = next_packages;
        self.last_manifest_bytes = manifest_bytes;
        Ok(())
    }

    /// Writes `data` strictly inside `app_id`'s currently active saved home (isolated or shared).
    pub fn write_active_home_file(
        &self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
        rel_path: &str,
        data: &[u8],
    ) -> Result<HomeFileReceipt, PkgStoreError> {
        let normalized = validate_home_rel_path(rel_path)?;
        if data.len() > MAX_HOME_FILE_BYTES {
            return Err(PkgStoreError::CapacityExceeded(
                "home file exceeds maximum allowed size",
            ));
        }
        let rec = self
            .find_user_package(app_id)
            .ok_or(PkgStoreError::AppNotFound)?;
        let home_id = rec
            .active_home_id(&self.shared_groups)
            .ok_or(PkgStoreError::GroupNotFound)?;
        let abs_path = home_file_path(&self.volume_root, home_id, &normalized);
        if let Some((parent, _)) = abs_path.rsplit_once('/') {
            backend.ensure_dir(parent).map_err(PkgStoreError::IoError)?;
        }
        backend
            .write_verified(&abs_path, data)
            .map_err(PkgStoreError::IoError)?;
        let sha256 = sha256_bytes(data);
        Ok(HomeFileReceipt {
            app_id: String::from(app_id),
            home_id: home_id.clone(),
            mode: rec.mode.clone(),
            rel_path: normalized,
            abs_path,
            bytes: data.len(),
            sha256,
        })
    }

    /// Reads a file strictly from `app_id`'s currently active saved home (never crossing into
    /// another app's home or the inactive mode's home).
    pub fn read_active_home_file(
        &self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
        rel_path: &str,
    ) -> Result<(SavedHomeId, Vec<u8>), PkgStoreError> {
        let normalized = validate_home_rel_path(rel_path)?;
        let rec = self
            .find_user_package(app_id)
            .ok_or(PkgStoreError::AppNotFound)?;
        let home_id = rec
            .active_home_id(&self.shared_groups)
            .ok_or(PkgStoreError::GroupNotFound)?;
        let abs_path = home_file_path(&self.volume_root, home_id, &normalized);
        let bytes = backend
            .read_file(&abs_path, MAX_HOME_FILE_BYTES)
            .map_err(|_| PkgStoreError::FileNotFound)?;
        Ok((home_id.clone(), bytes))
    }

    /// Lists files strictly inside `app_id`'s currently active saved home directory.
    pub fn list_active_home_files(
        &self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
    ) -> Result<(SavedHomeId, Vec<HomeDirEntry>), PkgStoreError> {
        let rec = self
            .find_user_package(app_id)
            .ok_or(PkgStoreError::AppNotFound)?;
        let home_id = rec
            .active_home_id(&self.shared_groups)
            .ok_or(PkgStoreError::GroupNotFound)?;
        let dir = home_dir_path(&self.volume_root, home_id);
        let raw_entries = backend.list_dir(&dir).unwrap_or_default();
        let mut entries = Vec::with_capacity(raw_entries.len());
        for (name, is_dir, bytes) in raw_entries {
            entries.push(HomeDirEntry {
                name,
                is_dir,
                bytes,
            });
        }
        Ok((home_id.clone(), entries))
    }

    /// Reads the immutable on-disk revision artifact for `app_id`'s active revision and verifies
    /// its SHA-256 digest before returning the bytes.
    pub fn read_active_revision_artifact(
        &self,
        backend: &mut impl PkgStoreBackend,
        app_id: &str,
    ) -> Result<(PackageRevisionId, Vec<u8>), PkgStoreError> {
        let rec = self
            .find_user_package(app_id)
            .ok_or(PkgStoreError::AppNotFound)?;
        let path = revision_artifact_path(&self.volume_root, app_id, rec.active_revision.revision);
        let bytes = backend
            .read_file(&path, MAX_REVISION_PAYLOAD_BYTES)
            .map_err(PkgStoreError::IoError)?;
        if sha256_bytes(&bytes) != rec.active_revision.content_sha256 {
            return Err(PkgStoreError::DigestMismatch);
        }
        Ok((rec.active_revision.revision, bytes))
    }

    /// Serializes the combined catalog JSON (read-only `trusted_catalog` + `user_packages` with
    /// full provenance display + `shared_groups`) directly into `out`.
    pub fn write_catalog_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":true,\"storage_available\":true,\"storage_root\":\"");
        push_json_escaped(out, &self.volume_root);
        out.push_str("\",\"recovered_from_backup\":");
        out.push_str(if self.recovered_from_backup {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"trusted_catalog\":[");
        write_trusted_entries_json_into(&self.trusted_catalog, out);
        out.push_str("],\"shared_groups\":[");
        for (i, grp) in self.shared_groups.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"group\":\"");
            push_json_escaped(out, grp.group.as_str());
            out.push_str("\",\"group_home_id\":\"");
            push_json_escaped(out, grp.group_home_id.as_str());
            out.push_str("\",\"created_at_secs\":");
            push_u64_dec(out, grp.created_at_secs);
            out.push_str(",\"member_count\":");
            let members = self
                .user_packages
                .iter()
                .filter(|p| p.mode.group_name() == Some(grp.group.as_str()))
                .count() as u64;
            push_u64_dec(out, members);
            out.push('}');
        }
        out.push_str("],\"user_packages\":[");
        let mut summary_scratch = String::with_capacity(160);
        for (i, pkg) in self.user_packages.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_user_package_json_into(pkg, &self.shared_groups, &mut summary_scratch, out);
        }
        out.push_str("]}");
    }

    fn conflicts_with_trusted_catalog(&self, app_id: &str) -> bool {
        self.trusted_catalog
            .iter()
            .any(|t| t.program.eq_ignore_ascii_case(app_id) || t.image.eq_ignore_ascii_case(app_id))
    }

    fn commit_manifest(
        &self,
        backend: &mut impl PkgStoreBackend,
        next_bytes: &[u8],
    ) -> Result<(), PkgStoreError> {
        if next_bytes.len() > MAX_MANIFEST_BYTES {
            return Err(PkgStoreError::CapacityExceeded(
                "package store manifest exceeds maximum size",
            ));
        }
        let state_path = join_root_rel(&self.volume_root, STATE_FILE);
        let backup_path = join_root_rel(&self.volume_root, BACKUP_FILE);
        if !self.last_manifest_bytes.is_empty() {
            backend
                .write_verified(&backup_path, &self.last_manifest_bytes)
                .map_err(PkgStoreError::IoError)?;
        }
        backend
            .write_verified(&state_path, next_bytes)
            .map_err(PkgStoreError::IoError)?;
        let readback = backend
            .read_file(&state_path, MAX_MANIFEST_BYTES)
            .map_err(PkgStoreError::IoError)?;
        if readback != next_bytes {
            return Err(PkgStoreError::IoError("manifest readback mismatch"));
        }
        Ok(())
    }
}

/// Writes the read-only catalog JSON when no separate writable storage volume is mounted,
/// preserving full readability of boot-owned trusted catalog entries.
pub fn write_unavailable_catalog_json_into(
    trusted_catalog: &[TrustedCatalogEntry],
    out: &mut String,
) {
    out.push_str(
        "{\"ok\":true,\"storage_available\":false,\"storage_root\":null,\"recovered_from_backup\":false,\"trusted_catalog\":[",
    );
    write_trusted_entries_json_into(trusted_catalog, out);
    out.push_str("],\"shared_groups\":[],\"user_packages\":[]}");
}

/// Parses a 64-character lowercase or uppercase hexadecimal SHA-256 string into 32 bytes.
pub fn parse_sha256_hex(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.trim().as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let (pairs, _) = bytes.as_chunks::<2>();
    for (slot, &[hi_b, lo_b]) in out.iter_mut().zip(pairs) {
        let hi = hex_nibble(hi_b)?;
        let lo = hex_nibble(lo_b)?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

/// Appends the lowercase 64-character hexadecimal representation of `digest` into `out`.
pub fn push_sha256_hex(out: &mut String, digest: &[u8; 32]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in digest.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_hex_prefix8(out: &mut String, digest: &[u8; 32]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    for (i, &b) in digest[..8].iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_u64_dec(out: &mut String, mut value: u64) {
    if value == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = 0usize;
    while value > 0 {
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        i += 1;
    }
    while i > 0 {
        i -= 1;
        out.push(buf[i] as char);
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn write_trusted_entries_json_into(entries: &[TrustedCatalogEntry], out: &mut String) {
    for (i, t) in entries.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"image\":\"");
        push_json_escaped(out, &t.image);
        out.push_str("\",\"program\":\"");
        push_json_escaped(out, &t.program);
        out.push_str("\",\"label\":\"");
        push_json_escaped(out, &t.label);
        out.push_str("\",\"share_group\":");
        match &t.share_group {
            Some(g) => {
                out.push('"');
                push_json_escaped(out, g);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"home_dir\":");
        match &t.home_dir {
            Some(h) => {
                out.push('"');
                push_json_escaped(out, h);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"read_only\":true}");
    }
}

fn write_revision_json_into(
    rev: &ImmutableRevision,
    summary_scratch: &mut String,
    out: &mut String,
) {
    summary_scratch.clear();
    rev.provenance.display_summary_into(summary_scratch);

    out.push_str("{\"revision\":");
    push_u64_dec(out, rev.revision.0);
    out.push_str(",\"entry_point\":\"");
    push_json_escaped(out, &rev.entry_point);
    out.push_str("\",\"content_sha256\":\"");
    push_sha256_hex(out, &rev.content_sha256);
    out.push_str("\",\"payload_bytes\":");
    push_u64_dec(out, rev.payload_bytes);
    out.push_str(",\"provenance\":{\"origin\":\"");
    out.push_str(rev.provenance.origin.as_str());
    out.push_str("\",\"repo_name\":\"");
    push_json_escaped(out, &rev.provenance.repo_name);
    out.push_str("\",\"package_name\":\"");
    push_json_escaped(out, &rev.provenance.package_name);
    out.push_str("\",\"upstream_version\":\"");
    push_json_escaped(out, &rev.provenance.upstream_version);
    out.push_str("\",\"upstream_url\":\"");
    push_json_escaped(out, &rev.provenance.upstream_url);
    out.push_str("\",\"pkgbuild_sha256\":");
    match &rev.provenance.pkgbuild_sha256 {
        Some(h) => {
            out.push('"');
            push_sha256_hex(out, h);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"disposable_guest\":");
    out.push_str(if rev.provenance.receipt.disposable_guest {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"aur_untrusted_sandbox\":");
    out.push_str(if rev.provenance.receipt.aur_untrusted_sandbox {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"builder_job_id\":");
    push_u64_dec(out, rev.provenance.receipt.builder_job_id);
    out.push_str(",\"built_at_secs\":");
    push_u64_dec(out, rev.provenance.receipt.built_at_secs);
    out.push_str(",\"display\":\"");
    push_json_escaped(out, summary_scratch);
    out.push_str("\"}}");
}

fn write_user_package_json_into(
    pkg: &UserPackageRecord,
    groups: &[SharedGroupRecord],
    summary_scratch: &mut String,
    out: &mut String,
) {
    let active_home = pkg
        .active_home_id(groups)
        .map_or(pkg.isolated_home_id.as_str(), SavedHomeId::as_str);

    out.push_str("{\"app_id\":\"");
    push_json_escaped(out, &pkg.app_id);
    out.push_str("\",\"label\":\"");
    push_json_escaped(out, &pkg.label);
    out.push_str("\",\"home_mode\":\"");
    out.push_str(pkg.mode.kind_str());
    out.push_str("\",\"shared_group\":");
    match pkg.mode.group_name() {
        Some(g) => {
            out.push('"');
            push_json_escaped(out, g);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"isolated_home_id\":\"");
    push_json_escaped(out, pkg.isolated_home_id.as_str());
    out.push_str("\",\"active_home_id\":\"");
    push_json_escaped(out, active_home);
    out.push_str("\",\"revision_history_count\":");
    push_u64_dec(out, u64::from(pkg.revision_history_count));
    out.push_str(",\"active_revision\":");
    write_revision_json_into(&pkg.active_revision, summary_scratch, out);
    out.push_str(",\"previous_revision\":");
    match &pkg.previous_revision {
        Some(prev) => write_revision_json_into(prev, summary_scratch, out),
        None => out.push_str("null"),
    }
    out.push('}');
}

fn validate_volume_root(root: &str) -> Result<(), PkgStoreError> {
    let Some(rest) = root.strip_prefix("/data") else {
        return Err(PkgStoreError::NoStorageVolume);
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PkgStoreError::NoStorageVolume);
    }
    Ok(())
}

fn validate_slug(s: &str, max_len: usize, what: &'static str) -> Result<(), PkgStoreError> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > max_len {
        return Err(PkgStoreError::InvalidIdentifier(what));
    }
    if !(b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) {
        return Err(PkgStoreError::InvalidIdentifier(what));
    }
    if !b
        .iter()
        .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'_')
    {
        return Err(PkgStoreError::InvalidIdentifier(what));
    }
    Ok(())
}

fn validate_entry_point(s: &str) -> Result<(), PkgStoreError> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 48 || s.contains("..") {
        return Err(PkgStoreError::InvalidIdentifier("entry point"));
    }
    if !b[0].is_ascii_alphanumeric() {
        return Err(PkgStoreError::InvalidIdentifier("entry point"));
    }
    if !b
        .iter()
        .all(|&c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_' || c == b'.')
    {
        return Err(PkgStoreError::InvalidIdentifier("entry point"));
    }
    Ok(())
}

fn validate_package_name(s: &str) -> Result<(), PkgStoreError> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 64 || s.contains("..") {
        return Err(PkgStoreError::InvalidIdentifier("package name"));
    }
    if !(b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) {
        return Err(PkgStoreError::InvalidIdentifier("package name"));
    }
    if !b.iter().all(|&c| {
        c.is_ascii_lowercase()
            || c.is_ascii_digit()
            || matches!(c, b'-' | b'_' | b'.' | b'+' | b'@')
    }) {
        return Err(PkgStoreError::InvalidIdentifier("package name"));
    }
    Ok(())
}

fn validate_label(s: &str) -> Result<(), PkgStoreError> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 48 {
        return Err(PkgStoreError::InvalidIdentifier("app label"));
    }
    if trimmed.chars().any(|c| c.is_control() || c == '|') {
        return Err(PkgStoreError::InvalidIdentifier("app label"));
    }
    Ok(())
}

fn validate_version(s: &str) -> Result<(), PkgStoreError> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 48 {
        return Err(PkgStoreError::InvalidIdentifier("upstream version"));
    }
    if !b
        .iter()
        .all(|&c| (0x21..=0x7e).contains(&c) && c != b'|' && c != b'=')
    {
        return Err(PkgStoreError::InvalidIdentifier("upstream version"));
    }
    Ok(())
}

fn validate_https_url(s: &str) -> Result<(), PkgStoreError> {
    if s.len() < 12 || s.len() > 192 {
        return Err(PkgStoreError::InvalidIdentifier("upstream URL"));
    }
    let Some(rest) = s.strip_prefix("https://") else {
        return Err(PkgStoreError::InvalidIdentifier(
            "upstream URL must use https://",
        ));
    };
    let host = rest.split('/').next().unwrap_or("");
    if host.is_empty() || host.starts_with('.') || !host.contains('.') {
        return Err(PkgStoreError::InvalidIdentifier("upstream URL host"));
    }
    if !s.bytes().all(|c| (0x21..=0x7e).contains(&c) && c != b'|') {
        return Err(PkgStoreError::InvalidIdentifier("upstream URL"));
    }
    Ok(())
}

fn validate_saved_home_id(s: &str) -> Result<SavedHomeId, PkgStoreError> {
    let valid_prefix = s.starts_with("iso-") || s.starts_with("grp-");
    let b = s.as_bytes();
    if !valid_prefix || b.len() < 14 || b.len() > 56 {
        return Err(PkgStoreError::CorruptManifest("invalid saved home id"));
    }
    if !b
        .iter()
        .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'_')
    {
        return Err(PkgStoreError::CorruptManifest("invalid saved home id"));
    }
    Ok(SavedHomeId(String::from(s)))
}

fn validate_home_rel_path(raw: &str) -> Result<String, PkgStoreError> {
    if raw.is_empty() || raw.len() > 128 {
        return Err(PkgStoreError::InvalidPath("invalid home relative path"));
    }
    if raw.starts_with('/')
        || raw.ends_with('/')
        || raw
            .bytes()
            .any(|b| b == 0 || b == b'\\' || b == b':' || b.is_ascii_control() || b == b'|')
    {
        return Err(PkgStoreError::InvalidPath(
            "forbidden character or leading slash in home path",
        ));
    }
    let mut normalized = String::with_capacity(raw.len());
    let mut seg_count = 0usize;
    for seg in raw.split('/') {
        seg_count += 1;
        if seg_count > 4 || seg.is_empty() || seg.len() > 48 {
            return Err(PkgStoreError::InvalidPath("invalid home path segment"));
        }
        if seg == "." || seg == ".." || seg.starts_with('.') {
            return Err(PkgStoreError::InvalidPath(
                "path traversal or dotfile rejected",
            ));
        }
        if !seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(PkgStoreError::InvalidPath(
                "invalid characters in home path",
            ));
        }
        if seg.eq_ignore_ascii_case("STATE.CFG")
            || seg.eq_ignore_ascii_case("STATE.BAK")
            || seg.eq_ignore_ascii_case("STORE.KEY")
            || seg.eq_ignore_ascii_case("LOCK.KEY")
            || seg.eq_ignore_ascii_case("CRANCFG.DAT")
            || seg.eq_ignore_ascii_case("LINUX.CFG")
        {
            return Err(PkgStoreError::InvalidPath(
                "reserved system filename rejected",
            ));
        }
        if !normalized.is_empty() {
            normalized.push('/');
        }
        normalized.push_str(seg);
    }
    Ok(normalized)
}

fn join_root_rel(root: &str, rel: &str) -> String {
    let mut out = String::with_capacity(root.len() + 1 + rel.len());
    out.push_str(root);
    out.push('/');
    out.push_str(rel);
    out
}

fn ensure_base_dirs(backend: &mut impl PkgStoreBackend, root: &str) -> Result<(), PkgStoreError> {
    backend
        .ensure_dir(&join_root_rel(root, STORE_SUBDIR))
        .map_err(PkgStoreError::IoError)?;
    backend
        .ensure_dir(&join_root_rel(root, REVS_SUBDIR))
        .map_err(PkgStoreError::IoError)?;
    backend
        .ensure_dir(&join_root_rel(root, HOMES_SUBDIR))
        .map_err(PkgStoreError::IoError)?;
    Ok(())
}

fn app_revs_dir(root: &str, app_id: &str) -> String {
    let mut out = String::with_capacity(root.len() + REVS_SUBDIR.len() + app_id.len() + 2);
    out.push_str(root);
    out.push('/');
    out.push_str(REVS_SUBDIR);
    out.push('/');
    out.push_str(app_id);
    out
}

fn revision_artifact_path(root: &str, app_id: &str, rev: PackageRevisionId) -> String {
    let mut out = String::with_capacity(root.len() + REVS_SUBDIR.len() + app_id.len() + 32);
    out.push_str(root);
    out.push('/');
    out.push_str(REVS_SUBDIR);
    out.push('/');
    out.push_str(app_id);
    out.push_str("/rev-");
    push_u64_dec(&mut out, rev.0);
    out.push_str(".bin");
    out
}

fn home_dir_path(root: &str, home_id: &SavedHomeId) -> String {
    let mut out =
        String::with_capacity(root.len() + HOMES_SUBDIR.len() + home_id.as_str().len() + 2);
    out.push_str(root);
    out.push('/');
    out.push_str(HOMES_SUBDIR);
    out.push('/');
    out.push_str(home_id.as_str());
    out
}

fn home_file_path(root: &str, home_id: &SavedHomeId, rel_path: &str) -> String {
    let mut out = String::with_capacity(
        root.len() + HOMES_SUBDIR.len() + home_id.as_str().len() + rel_path.len() + 3,
    );
    out.push_str(root);
    out.push('/');
    out.push_str(HOMES_SUBDIR);
    out.push('/');
    out.push_str(home_id.as_str());
    out.push('/');
    out.push_str(rel_path);
    out
}

fn verify_revision_artifact(
    backend: &mut impl PkgStoreBackend,
    root: &str,
    app_id: &str,
    rev: &ImmutableRevision,
) -> Result<(), PkgStoreError> {
    let path = revision_artifact_path(root, app_id, rev.revision);
    let data = backend
        .read_file(&path, MAX_REVISION_PAYLOAD_BYTES)
        .map_err(|_| PkgStoreError::DigestMismatch)?;
    if data.len() as u64 != rev.payload_bytes || sha256_bytes(&data) != rev.content_sha256 {
        return Err(PkgStoreError::DigestMismatch);
    }
    Ok(())
}

fn allocate_unique_home_id(
    prefix: &str,
    slug: &str,
    seq: &mut u64,
    packages: &[UserPackageRecord],
    groups: &[SharedGroupRecord],
) -> SavedHomeId {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    loop {
        let cur = *seq;
        *seq = seq.saturating_add(1);
        let mut seed = String::with_capacity(prefix.len() + slug.len() + 24);
        seed.push_str(prefix);
        seed.push(':');
        seed.push_str(slug);
        seed.push(':');
        push_u64_dec(&mut seed, cur);
        let digest = sha256_bytes(seed.as_bytes());

        let mut id = String::with_capacity(prefix.len() + slug.len() + 10);
        id.push_str(prefix);
        id.push('-');
        id.push_str(slug);
        id.push('-');
        for &b in &digest[..4] {
            id.push(HEX[(b >> 4) as usize] as char);
            id.push(HEX[(b & 0x0f) as usize] as char);
        }
        let collides = packages.iter().any(|p| p.isolated_home_id.as_str() == id)
            || groups.iter().any(|g| g.group_home_id.as_str() == id);
        if !collides {
            return SavedHomeId(id);
        }
    }
}

fn ensure_group_in_list(
    backend: &mut impl PkgStoreBackend,
    root: &str,
    group: &SharedGroupId,
    now_secs: u64,
    next_home_seq: &mut u64,
    packages: &[UserPackageRecord],
    groups: &mut Vec<SharedGroupRecord>,
) -> Result<SavedHomeId, PkgStoreError> {
    if let Some(existing) = groups.iter().find(|g| g.group == *group) {
        let dir = home_dir_path(root, &existing.group_home_id);
        backend.ensure_dir(&dir).map_err(PkgStoreError::IoError)?;
        return Ok(existing.group_home_id.clone());
    }
    if groups.len() >= MAX_SHARED_GROUPS {
        return Err(PkgStoreError::CapacityExceeded(
            "maximum named shared guest groups reached",
        ));
    }
    let grp_home = allocate_unique_home_id("grp", group.as_str(), next_home_seq, packages, groups);
    let dir = home_dir_path(root, &grp_home);
    backend.ensure_dir(&dir).map_err(PkgStoreError::IoError)?;
    groups.push(SharedGroupRecord {
        group: group.clone(),
        group_home_id: grp_home.clone(),
        created_at_secs: now_secs,
    });
    Ok(grp_home)
}

fn encode_revision_line(out: &mut String, role: &str, rev: &ImmutableRevision) {
    out.push_str("REV|");
    out.push_str(role);
    out.push('|');
    push_u64_dec(out, rev.revision.0);
    out.push('|');
    out.push_str(&rev.entry_point);
    out.push('|');
    push_sha256_hex(out, &rev.content_sha256);
    out.push('|');
    push_u64_dec(out, rev.payload_bytes);
    out.push('|');
    out.push_str(rev.provenance.origin.as_str());
    out.push('|');
    out.push_str(&rev.provenance.repo_name);
    out.push('|');
    out.push_str(&rev.provenance.package_name);
    out.push('|');
    out.push_str(&rev.provenance.upstream_version);
    out.push('|');
    out.push_str(&rev.provenance.upstream_url);
    out.push('|');
    match &rev.provenance.pkgbuild_sha256 {
        Some(h) => push_sha256_hex(out, h),
        None => out.push_str("none"),
    }
    out.push('|');
    out.push(if rev.provenance.receipt.disposable_guest {
        '1'
    } else {
        '0'
    });
    out.push('|');
    out.push(if rev.provenance.receipt.aur_untrusted_sandbox {
        '1'
    } else {
        '0'
    });
    out.push('|');
    push_u64_dec(out, rev.provenance.receipt.builder_job_id);
    out.push('|');
    push_u64_dec(out, rev.provenance.receipt.built_at_secs);
    out.push('\n');
}

fn encode_manifest(
    packages: &[UserPackageRecord],
    groups: &[SharedGroupRecord],
    next_revision_id: u64,
    next_home_seq: u64,
) -> Vec<u8> {
    let mut out = String::with_capacity(256 + packages.len() * 384 + groups.len() * 96);
    out.push_str(MANIFEST_MAGIC);
    out.push('\n');
    out.push_str("SEQ|");
    push_u64_dec(&mut out, next_revision_id);
    out.push('|');
    push_u64_dec(&mut out, next_home_seq);
    out.push('\n');
    for grp in groups {
        out.push_str("GRP|");
        out.push_str(grp.group.as_str());
        out.push('|');
        out.push_str(grp.group_home_id.as_str());
        out.push('|');
        push_u64_dec(&mut out, grp.created_at_secs);
        out.push('\n');
    }
    for pkg in packages {
        out.push_str("APP|");
        out.push_str(&pkg.app_id);
        out.push('|');
        out.push_str(&pkg.label);
        out.push('|');
        out.push_str(pkg.isolated_home_id.as_str());
        out.push('|');
        match &pkg.mode {
            HomeMode::Isolated => out.push_str("iso"),
            HomeMode::SharedGroup(g) => {
                out.push_str("grp:");
                out.push_str(g.as_str());
            }
        }
        out.push('|');
        push_u64_dec(&mut out, u64::from(pkg.revision_history_count));
        out.push('\n');
        encode_revision_line(&mut out, "active", &pkg.active_revision);
        if let Some(prev) = &pkg.previous_revision {
            encode_revision_line(&mut out, "prev", prev);
        }
    }
    let body_hash = sha256_bytes(out.as_bytes());
    out.push_str("SHA256=");
    push_sha256_hex(&mut out, &body_hash);
    out.push('\n');
    out.into_bytes()
}

struct ParsedManifest {
    user_packages: Vec<UserPackageRecord>,
    shared_groups: Vec<SharedGroupRecord>,
    next_revision_id: u64,
    next_home_seq: u64,
}

fn parse_revision_fields<'a>(
    parts: &[&'a str],
) -> Result<(&'a str, ImmutableRevision), PkgStoreError> {
    if parts.len() != 16 || parts[0] != "REV" {
        return Err(PkgStoreError::CorruptManifest("malformed REV record"));
    }
    let role = parts[1];
    let rev_num = parts[2]
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or(PkgStoreError::CorruptManifest("invalid revision id"))?;
    validate_entry_point(parts[3])
        .map_err(|_| PkgStoreError::CorruptManifest("invalid entry_point"))?;
    let content_sha256 = parse_sha256_hex(parts[4])
        .ok_or(PkgStoreError::CorruptManifest("invalid content_sha256"))?;
    let payload_bytes = parts[5]
        .parse::<u64>()
        .ok()
        .filter(|&n| n > 0 && n <= MAX_REVISION_PAYLOAD_BYTES as u64)
        .ok_or(PkgStoreError::CorruptManifest("invalid payload_bytes"))?;
    let origin =
        PackageOrigin::parse(parts[6]).ok_or(PkgStoreError::CorruptManifest("invalid origin"))?;
    let pkgbuild_sha256 = if parts[11] == "none" {
        None
    } else {
        Some(
            parse_sha256_hex(parts[11])
                .ok_or(PkgStoreError::CorruptManifest("invalid pkgbuild_sha256"))?,
        )
    };
    let disposable_guest = match parts[12] {
        "1" => true,
        "0" => false,
        _ => {
            return Err(PkgStoreError::CorruptManifest(
                "invalid disposable_guest flag",
            ));
        }
    };
    let aur_untrusted_sandbox = match parts[13] {
        "1" => true,
        "0" => false,
        _ => {
            return Err(PkgStoreError::CorruptManifest(
                "invalid aur_untrusted_sandbox flag",
            ));
        }
    };
    let builder_job_id = parts[14]
        .parse::<u64>()
        .map_err(|_| PkgStoreError::CorruptManifest("invalid builder_job_id"))?;
    let built_at_secs = parts[15]
        .parse::<u64>()
        .map_err(|_| PkgStoreError::CorruptManifest("invalid built_at_secs"))?;
    let provenance = PackageProvenance {
        origin,
        repo_name: String::from(parts[7]),
        package_name: String::from(parts[8]),
        upstream_version: String::from(parts[9]),
        upstream_url: String::from(parts[10]),
        pkgbuild_sha256,
        receipt: BuilderIsolationReceipt {
            disposable_guest,
            aur_untrusted_sandbox,
            builder_job_id,
            built_at_secs,
        },
    };
    provenance
        .validate()
        .map_err(|_| PkgStoreError::CorruptManifest("invalid revision provenance"))?;
    Ok((
        role,
        ImmutableRevision {
            revision: PackageRevisionId(rev_num),
            entry_point: String::from(parts[3]),
            content_sha256,
            payload_bytes,
            provenance,
        },
    ))
}

fn parse_manifest(raw: &[u8]) -> Result<ParsedManifest, PkgStoreError> {
    let text = core::str::from_utf8(raw)
        .map_err(|_| PkgStoreError::CorruptManifest("non-UTF8 manifest"))?;
    let marker = "SHA256=";
    let pos = text.rfind(marker).ok_or(PkgStoreError::CorruptManifest(
        "missing SHA256 integrity trailer",
    ))?;
    let body = &text[..pos];
    let trailer = text[pos + marker.len()..].trim();
    let expected = parse_sha256_hex(trailer)
        .ok_or(PkgStoreError::CorruptManifest("malformed SHA256 trailer"))?;
    if sha256_bytes(body.as_bytes()) != expected {
        return Err(PkgStoreError::CorruptManifest(
            "manifest SHA256 checksum mismatch",
        ));
    }

    let mut lines = body.lines();
    if lines.next() != Some(MANIFEST_MAGIC) {
        return Err(PkgStoreError::CorruptManifest("invalid manifest magic"));
    }
    let seq_line = lines
        .next()
        .ok_or(PkgStoreError::CorruptManifest("missing SEQ header"))?;
    let mut seq_parts = seq_line.split('|');
    if seq_parts.next() != Some("SEQ") {
        return Err(PkgStoreError::CorruptManifest("malformed SEQ header"));
    }
    let next_revision_id = seq_parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .ok_or(PkgStoreError::CorruptManifest("invalid next_revision_id"))?;
    let next_home_seq = seq_parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .ok_or(PkgStoreError::CorruptManifest("invalid next_home_seq"))?;

    let mut shared_groups: Vec<SharedGroupRecord> = Vec::new();
    let mut user_packages: Vec<UserPackageRecord> = Vec::new();

    struct PendingApp {
        app_id: String,
        label: String,
        isolated_home_id: SavedHomeId,
        mode: HomeMode,
        revision_history_count: u32,
        active_revision: Option<ImmutableRevision>,
        previous_revision: Option<ImmutableRevision>,
    }

    let flush_pending = |pending: Option<PendingApp>,
                         out: &mut Vec<UserPackageRecord>|
     -> Result<(), PkgStoreError> {
        if let Some(p) = pending {
            let active_revision = p.active_revision.ok_or(PkgStoreError::CorruptManifest(
                "APP missing active revision",
            ))?;
            out.push(UserPackageRecord {
                app_id: p.app_id,
                label: p.label,
                active_revision,
                previous_revision: p.previous_revision,
                revision_history_count: p.revision_history_count,
                isolated_home_id: p.isolated_home_id,
                mode: p.mode,
            });
        }
        Ok(())
    };

    let mut pending: Option<PendingApp> = None;
    let mut parts_buf: Vec<&str> = Vec::with_capacity(16);

    for line in lines {
        if line.is_empty() {
            continue;
        }
        parts_buf.clear();
        parts_buf.extend(line.split('|'));
        match parts_buf.first().copied() {
            Some("GRP") => {
                if parts_buf.len() != 4 || shared_groups.len() >= MAX_SHARED_GROUPS {
                    return Err(PkgStoreError::CorruptManifest("malformed GRP record"));
                }
                let group = SharedGroupId::new(parts_buf[1])
                    .map_err(|_| PkgStoreError::CorruptManifest("invalid GRP name"))?;
                let group_home_id = validate_saved_home_id(parts_buf[2])?;
                if !group_home_id.is_shared_group() {
                    return Err(PkgStoreError::CorruptManifest(
                        "GRP home must start with grp-",
                    ));
                }
                let created_at_secs = parts_buf[3]
                    .parse::<u64>()
                    .map_err(|_| PkgStoreError::CorruptManifest("invalid GRP timestamp"))?;
                if shared_groups.iter().any(|g| g.group == group) {
                    return Err(PkgStoreError::CorruptManifest("duplicate GRP record"));
                }
                shared_groups.push(SharedGroupRecord {
                    group,
                    group_home_id,
                    created_at_secs,
                });
            }
            Some("APP") => {
                flush_pending(pending.take(), &mut user_packages)?;
                if parts_buf.len() != 6 || user_packages.len() >= MAX_USER_PACKAGES {
                    return Err(PkgStoreError::CorruptManifest("malformed APP record"));
                }
                validate_slug(parts_buf[1], 32, "app_id")
                    .map_err(|_| PkgStoreError::CorruptManifest("invalid APP id"))?;
                validate_label(parts_buf[2])
                    .map_err(|_| PkgStoreError::CorruptManifest("invalid APP label"))?;
                let isolated_home_id = validate_saved_home_id(parts_buf[3])?;
                if !isolated_home_id.is_isolated() {
                    return Err(PkgStoreError::CorruptManifest(
                        "APP isolated home must start with iso-",
                    ));
                }
                let mode = if parts_buf[4] == "iso" {
                    HomeMode::Isolated
                } else if let Some(g) = parts_buf[4].strip_prefix("grp:") {
                    let gid = SharedGroupId::new(g)
                        .map_err(|_| PkgStoreError::CorruptManifest("invalid APP group mode"))?;
                    HomeMode::SharedGroup(gid)
                } else {
                    return Err(PkgStoreError::CorruptManifest("invalid APP mode"));
                };
                let revision_history_count = parts_buf[5].parse::<u32>().map_err(|_| {
                    PkgStoreError::CorruptManifest("invalid revision_history_count")
                })?;
                if user_packages.iter().any(|p| p.app_id == parts_buf[1]) {
                    return Err(PkgStoreError::CorruptManifest("duplicate APP id"));
                }
                pending = Some(PendingApp {
                    app_id: String::from(parts_buf[1]),
                    label: String::from(parts_buf[2]),
                    isolated_home_id,
                    mode,
                    revision_history_count,
                    active_revision: None,
                    previous_revision: None,
                });
            }
            Some("REV") => {
                let Some(cur) = pending.as_mut() else {
                    return Err(PkgStoreError::CorruptManifest("orphan REV record"));
                };
                let (role, rev) = parse_revision_fields(&parts_buf)?;
                match role {
                    "active" => {
                        if cur.active_revision.is_some() {
                            return Err(PkgStoreError::CorruptManifest("duplicate active REV"));
                        }
                        cur.active_revision = Some(rev);
                    }
                    "prev" => {
                        if cur.previous_revision.is_some() {
                            return Err(PkgStoreError::CorruptManifest("duplicate prev REV"));
                        }
                        cur.previous_revision = Some(rev);
                    }
                    _ => return Err(PkgStoreError::CorruptManifest("unknown REV role")),
                }
            }
            _ => return Err(PkgStoreError::CorruptManifest("unknown manifest record")),
        }
    }
    flush_pending(pending.take(), &mut user_packages)?;

    // Verify referential integrity: every SharedGroup mode references an existing group record,
    // and no two isolated/group saved home IDs collide.
    for (i, pkg) in user_packages.iter().enumerate() {
        if let HomeMode::SharedGroup(ref g) = pkg.mode
            && !shared_groups.iter().any(|sg| sg.group == *g)
        {
            return Err(PkgStoreError::CorruptManifest(
                "APP references missing shared group",
            ));
        }
        if user_packages[..i]
            .iter()
            .any(|other| other.isolated_home_id == pkg.isolated_home_id)
        {
            return Err(PkgStoreError::CorruptManifest(
                "duplicate isolated saved home id",
            ));
        }
    }
    for (i, grp) in shared_groups.iter().enumerate() {
        if shared_groups[..i]
            .iter()
            .any(|other| other.group_home_id == grp.group_home_id)
        {
            return Err(PkgStoreError::CorruptManifest(
                "duplicate shared group saved home id",
            ));
        }
    }

    Ok(ParsedManifest {
        user_packages,
        shared_groups,
        next_revision_id,
        next_home_seq,
    })
}
