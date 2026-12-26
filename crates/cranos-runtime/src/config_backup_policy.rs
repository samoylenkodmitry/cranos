#![forbid(unsafe_code)]
//! Portable system configuration backup bundle (`CRNBCK01`), transactional dry-run/rollback
//! restore engine, and two-step factory-reset confirmation guard (`#7`, `#274`, `#1`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;

/// Wire magic prefix for CranOS configuration backup bundles (`CRNBCK01`).
pub const CONFIG_BACKUP_MAGIC: &[u8; 8] = b"CRNBCK01";
/// Wire format version for [`CONFIG_BACKUP_MAGIC`].
pub const CONFIG_BACKUP_VERSION: u16 = 1;
/// Number of distinct system configuration domains managed by [`ConfigStore`].
pub const MAX_DOMAINS: usize = 8;
/// Maximum payload bytes permitted in a single [`ConfigSection`] (`64 KiB`).
pub const MAX_SECTION_PAYLOAD_BYTES: usize = 64 * 1024;
/// Maximum combined section payload bytes permitted across one [`ConfigBundle`] (`512 KiB`).
pub const MAX_BUNDLE_PAYLOAD_BYTES: usize = 512 * 1024;
/// Default maximum section schema version supported by a newly initialized [`ConfigStore`].
pub const DEFAULT_SUPPORTED_SCHEMA_VERSION: u16 = 1;
/// Maximum TTL (in seconds) allowed when issuing a two-step factory-reset challenge.
pub const MAX_RESET_CHALLENGE_TTL_SECS: u64 = 300;

const BUNDLE_HEADER_LEN: usize = 72;
const SECTION_HEADER_LEN: usize = 48;
const BUNDLE_TRAILER_LEN: usize = 36;
const BUNDLE_HASH_DOMAIN: &[u8] = b"CRNBCK01-BUNDLE\0";
const RESET_HASH_DOMAIN: &[u8] = b"CRNBCK01-RESET\0";

/// Logical subsystem domain inside a portable configuration backup bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ConfigDomain {
    /// Display topology, DPI scale, wallpaper, and desktop look.
    DisplayAndDesktop = 1,
    /// Keyboard layouts, touchpad gestures, accessibility, and pointer curves.
    InputAndAccessibility = 2,
    /// Audio hotplug preferences, per-sink volumes, and media session policies.
    AudioAndMedia = 3,
    /// CranVR streaming bitrate, mirror routing, and capture preferences.
    VrAndCapture = 4,
    /// Network routes, DNS/SNTP preferences, and container firewall rules.
    NetworkAndFirewall = 5,
    /// Storage mount policies, snapshot retention, and package update policy.
    StorageAndPackages = 6,
    /// Battery, thermal fan curve, sleep/S3 wake policy, and P-state limits.
    PowerAndThermal = 7,
    /// Security lock policy, USB guard, and owner-scoped policy toggles.
    SecurityPolicies = 8,
}

impl ConfigDomain {
    /// Canonical list of all supported configuration domains.
    pub const ALL: [Self; MAX_DOMAINS] = [
        Self::DisplayAndDesktop,
        Self::InputAndAccessibility,
        Self::AudioAndMedia,
        Self::VrAndCapture,
        Self::NetworkAndFirewall,
        Self::StorageAndPackages,
        Self::PowerAndThermal,
        Self::SecurityPolicies,
    ];

    /// Stable numeric wire ID (`1..=8`).
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Decodes a numeric wire ID into a [`ConfigDomain`].
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::DisplayAndDesktop),
            2 => Some(Self::InputAndAccessibility),
            3 => Some(Self::AudioAndMedia),
            4 => Some(Self::VrAndCapture),
            5 => Some(Self::NetworkAndFirewall),
            6 => Some(Self::StorageAndPackages),
            7 => Some(Self::PowerAndThermal),
            8 => Some(Self::SecurityPolicies),
            _ => None,
        }
    }

    /// Zero-based index inside fixed `MAX_DOMAINS` arrays.
    pub const fn index(self) -> usize {
        (self as usize) - 1
    }

    /// Stable lowercase identifier for diffs and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DisplayAndDesktop => "display_and_desktop",
            Self::InputAndAccessibility => "input_and_accessibility",
            Self::AudioAndMedia => "audio_and_media",
            Self::VrAndCapture => "vr_and_capture",
            Self::NetworkAndFirewall => "network_and_firewall",
            Self::StorageAndPackages => "storage_and_packages",
            Self::PowerAndThermal => "power_and_thermal",
            Self::SecurityPolicies => "security_policies",
        }
    }

    /// Conventional 8-byte domain magic prefix.
    pub const fn default_magic(self) -> [u8; 8] {
        match self {
            Self::DisplayAndDesktop => *b"CRNDISP1",
            Self::InputAndAccessibility => *b"CRNINPT1",
            Self::AudioAndMedia => *b"CRNAUD01",
            Self::VrAndCapture => *b"CRNVRC01",
            Self::NetworkAndFirewall => *b"CRNNET01",
            Self::StorageAndPackages => *b"CRNSTO01",
            Self::PowerAndThermal => *b"CRNPWR01",
            Self::SecurityPolicies => *b"CRNSEC01",
        }
    }
}

/// Export confidentiality policy controlling whether secret-tagged sections may be exported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportMode {
    /// Cleartext portable export; strictly forbids any section with `contains_secrets == true`.
    PortableNoSecrets,
    /// Authenticated owner-encrypted archive requiring non-zero salt and 256-bit auth tag.
    EncryptedOwnerArchive {
        /// Per-export KDF salt (must contain at least one non-zero byte).
        salt: [u8; 16],
        /// Integrity/authentication tag covering the encrypted archive payload (must be non-zero).
        auth_tag: [u8; 32],
    },
}

/// One authenticated configuration domain snapshot carried inside a [`ConfigBundle`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigSection {
    /// Target subsystem domain.
    pub domain: ConfigDomain,
    /// Domain codec magic tag (e.g., `CRNAUD01`, `CRNNET01`).
    pub magic: [u8; 8],
    /// Schema revision (`>= 1`).
    pub schema_version: u16,
    /// Indicates whether this payload holds credentials, tokens, or sensitive keys.
    pub contains_secrets: bool,
    /// Domain serialized configuration bytes.
    pub payload: Vec<u8>,
    /// SHA-256 digest of `payload`.
    pub payload_sha256: [u8; 32],
}

impl ConfigSection {
    /// Builds a validated [`ConfigSection`] and computes its `payload_sha256`.
    pub fn new(
        domain: ConfigDomain,
        magic: [u8; 8],
        schema_version: u16,
        contains_secrets: bool,
        payload: Vec<u8>,
    ) -> Result<Self, BackupError> {
        if schema_version == 0 {
            return Err(BackupError::IncompatibleSchema);
        }
        if payload.len() > MAX_SECTION_PAYLOAD_BYTES {
            return Err(BackupError::OversizedSection);
        }
        let payload_sha256: [u8; 32] = Sha256::digest(&payload).into();
        Ok(Self {
            domain,
            magic,
            schema_version,
            contains_secrets,
            payload,
            payload_sha256,
        })
    }
}

/// Authenticated portable or encrypted-owner configuration backup bundle (`CRNBCK01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigBundle {
    /// Container format version (`1`).
    pub version: u16,
    /// Portability / secret-handling mode.
    pub export_mode: ExportMode,
    /// Creation timestamp (seconds since Unix epoch).
    pub created_epoch_secs: u64,
    /// Domain sections sorted/deduplicated cleanly.
    pub sections: Vec<ConfigSection>,
    /// Outer SHA-256 digest binding header and every section cleanly.
    pub bundle_sha256: [u8; 32],
}

impl ConfigBundle {
    /// Encodes this bundle directly into reusable `out` in `CRNBCK01` wire format with trailing
    /// CRC32 and zero temporary body allocations.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), BackupError> {
        validate_bundle_invariants(self.version, self.export_mode, &self.sections)?;
        if stream_bundle_sha256(
            self.version,
            self.export_mode,
            self.created_epoch_secs,
            &self.sections,
        ) != self.bundle_sha256
        {
            return Err(BackupError::ChecksumMismatch);
        }
        let needed = estimate_encoded_size(&self.sections);
        out.clear();
        if out.capacity() < needed {
            out.reserve(needed);
        }
        write_bundle_body(
            out,
            self.version,
            self.export_mode,
            self.created_epoch_secs,
            &self.sections,
        );
        out.extend_from_slice(&self.bundle_sha256);
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Creates an empty bundle container suitable for reuse with [`Self::decode_into`].
    pub const fn empty() -> Self {
        Self {
            version: CONFIG_BACKUP_VERSION,
            export_mode: ExportMode::PortableNoSecrets,
            created_epoch_secs: 0,
            sections: Vec::new(),
            bundle_sha256: [0u8; 32],
        }
    }

    /// Strictly decodes and authenticates a `CRNBCK01` wire buffer into reusable `out`, reusing
    /// `out.sections` and section payload buffer capacities for zero steady-state allocations.
    pub fn decode_into(
        bytes: &[u8],
        store: Option<&ConfigStore>,
        out: &mut Self,
    ) -> Result<(), BackupError> {
        decode_bundle_into_inner(bytes, store, out)
    }

    /// Encodes this bundle into an authenticated `CRNBCK01` wire buffer with trailing CRC32.
    pub fn encode(&self) -> Result<Vec<u8>, BackupError> {
        let mut out = Vec::with_capacity(estimate_encoded_size(&self.sections));
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Verifies `CRNBCK01` wire framing, CRC32, outer SHA-256, and per-section SHA-256 digests
    /// (plus optional `store` schema/magic compatibility) in place with zero heap allocations.
    pub fn verify_wire(bytes: &[u8], store: Option<&ConfigStore>) -> Result<usize, BackupError> {
        verify_wire_inner(bytes, store)
    }

    /// Decodes and authenticates a `CRNBCK01` wire buffer fail-closed.
    ///
    /// Rejects truncated/overlong inputs, bad magic, unsupported container version, CRC32 or
    /// SHA-256 tampering, duplicate domains, oversized payloads, empty encryption envelope tags,
    /// and any `contains_secrets == true` section under [`ExportMode::PortableNoSecrets`].
    pub fn decode(bytes: &[u8]) -> Result<Self, BackupError> {
        let mut out = Self {
            sections: Vec::with_capacity(MAX_DOMAINS),
            ..Self::empty()
        };
        decode_bundle_into_inner(bytes, None, &mut out)?;
        Ok(out)
    }

    /// Decodes a `CRNBCK01` bundle and additionally requires every section to match the target
    /// store's supported schema ceiling and expected magic tags.
    pub fn decode_for_store(bytes: &[u8], store: &ConfigStore) -> Result<Self, BackupError> {
        let mut out = Self {
            sections: Vec::with_capacity(MAX_DOMAINS),
            ..Self::empty()
        };
        decode_bundle_into_inner(bytes, Some(store), &mut out)?;
        Ok(out)
    }
}

/// Non-mutating restore preview categorizing every domain in a [`ConfigBundle`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct DryRunDiff {
    /// Domains absent in live store that would be newly populated.
    pub added: Vec<ConfigDomain>,
    /// Domains present in live store whose magic, schema, or payload would change.
    pub updated: Vec<ConfigDomain>,
    /// Domains identical to live store state.
    pub unchanged: Vec<ConfigDomain>,
    /// Domains incompatible with supported schema versions or domain magic expectations.
    pub rejected_incompatible: Vec<ConfigDomain>,
}

impl DryRunDiff {
    /// Clears all diff lists while retaining allocated buffer capacities for reuse.
    pub fn clear(&mut self) {
        self.added.clear();
        self.updated.clear();
        self.unchanged.clear();
        self.rejected_incompatible.clear();
    }

    /// Returns `true` only when zero domains are marked incompatible.
    pub fn can_apply_cleanly(&self) -> bool {
        self.rejected_incompatible.is_empty()
    }
}

/// Result of an atomic [`ConfigStore::apply_restore_atomic`] transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreOutcome {
    /// Domains added or updated during the committed restore.
    pub applied: Vec<ConfigDomain>,
    /// Domains already identical to live state.
    pub unchanged: Vec<ConfigDomain>,
    /// Always `false` on `Ok`; failure paths return `Err` with automatic rollback guaranteed.
    pub rolled_back: bool,
}

/// Principal requesting a scoped configuration or factory reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetCaller {
    /// Authenticated local host owner / control UI.
    HostOwner,
    /// Sandboxed Linux or Windows container guest (never permitted to reset host state).
    Container(u32),
}

/// Scoped CranOS reset ladder protecting user data unless explicit two-step factory reset passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResetLevel {
    /// Clears only `DisplayAndDesktop` and `InputAndAccessibility`.
    ResetDesktopUiOnly,
    /// Clears only `NetworkAndFirewall`.
    ResetNetworkAndFirewall,
    /// Clears all configuration domains while guaranteeing user files, saved memory, and snapshots stay intact.
    ResetAllConfigKeepUserData,
    /// Complete device reset; requires `HostOwner` + fresh unexpired single-use [`ResetConfirmation`].
    FullFactoryReset,
}

/// Single-use expiring challenge issued for two-step `FullFactoryReset` confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetChallenge {
    /// Monotonic non-zero challenge identifier.
    pub challenge_id: u64,
    /// Expiration timestamp in seconds.
    pub expires_at_secs: u64,
    /// Domain-separated SHA-256 confirmation digest the UI must echo back.
    pub confirm_digest: [u8; 32],
}

/// Two-step confirmation response submitted by `HostOwner` for `FullFactoryReset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResetConfirmation {
    /// Matching `challenge_id` from [`ResetChallenge`].
    pub challenge_id: u64,
    /// Matching `confirm_digest` from [`ResetChallenge`].
    pub confirm_digest: [u8; 32],
}

/// Verified outcome of executing a scoped reset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResetOutcome {
    /// Executed reset tier.
    pub level: ResetLevel,
    /// Configuration domains cleared by this reset.
    pub cleared_domains: Vec<ConfigDomain>,
    /// Guarantees user documents/home volumes were preserved.
    pub preserve_user_files: bool,
    /// Guarantees saved program memory (`CRNMEM`) was preserved.
    pub preserve_saved_memory: bool,
    /// Guarantees container/VM snapshots were preserved.
    pub preserve_snapshots: bool,
}

/// Errors returned by backup encoding, decoding, transactional restore, and reset guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackupError {
    /// Refused to include a secret-tagged section inside a plaintext `PortableNoSecrets` bundle.
    PlaintextSecretExportForbidden,
    /// Encrypted export requires non-zero salt and non-zero authentication tag.
    InvalidEncryptionEnvelope,
    /// Duplicate [`ConfigDomain`] present in bundle.
    DuplicateDomain,
    /// Single section exceeds `MAX_SECTION_PAYLOAD_BYTES` (`64 KiB`) or bundle exceeds `512 KiB`.
    OversizedSection,
    /// Unsupported wire format version or unaccepted schema version.
    IncompatibleSchema,
    /// Buffer truncated, trailing bytes present, or length mismatch.
    InvalidCodecLength,
    /// Wire header does not start with `CRNBCK01`.
    BadMagic,
    /// Unsupported `CRNBCK01` container version.
    UnsupportedVersion,
    /// Outer SHA-256, per-section SHA-256, or CRC32 integrity verification failed.
    ChecksumMismatch,
    /// Reserved byte/bit non-zero or unknown enum tag.
    CorruptPayload,
    /// Domain payload rejected by restore validator; all changes rolled back atomically.
    ValidationFailed(ConfigDomain, &'static str),
    /// Caller lacks authority for the requested reset or challenge operation.
    UnauthorizedCaller,
    /// `FullFactoryReset` attempted without an issued single-use challenge confirmation.
    MissingConfirmation,
    /// Submitted challenge ID or confirmation digest did not match the pending challenge.
    InvalidConfirmation,
    /// Pending `FullFactoryReset` challenge has expired or clock moved before issue time.
    ChallengeExpired,
    /// Submitted challenge ID was already consumed or invalidated (replay rejected).
    ChallengeReplayed,
    /// Invalid challenge TTL (`0` or `> MAX_RESET_CHALLENGE_TTL_SECS`) or empty confirmation phrase.
    InvalidChallengeRequest,
}

impl fmt::Display for BackupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PlaintextSecretExportForbidden => {
                f.write_str("plaintext portable backup cannot include secret-bearing sections")
            }
            Self::InvalidEncryptionEnvelope => {
                f.write_str("encrypted archive requires non-zero salt and auth tag")
            }
            Self::DuplicateDomain => f.write_str("duplicate configuration domain in bundle"),
            Self::OversizedSection => {
                f.write_str("configuration section or bundle exceeds size cap")
            }
            Self::IncompatibleSchema => f.write_str("incompatible domain schema version or magic"),
            Self::InvalidCodecLength => f.write_str("invalid CRNBCK01 payload length"),
            Self::BadMagic => f.write_str("bad CRNBCK01 bundle magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNBCK01 bundle version"),
            Self::ChecksumMismatch => f.write_str("CRNBCK01 integrity digest or CRC32 mismatch"),
            Self::CorruptPayload => f.write_str("corrupt CRNBCK01 header or section framing"),
            Self::ValidationFailed(domain, reason) => {
                write!(
                    f,
                    "restore validation failed on {}: {reason}",
                    domain.as_str()
                )
            }
            Self::UnauthorizedCaller => f.write_str("caller not authorized for host config reset"),
            Self::MissingConfirmation => {
                f.write_str("full factory reset requires confirmation token")
            }
            Self::InvalidConfirmation => f.write_str("factory reset confirmation mismatch"),
            Self::ChallengeExpired => f.write_str("factory reset challenge expired"),
            Self::ChallengeReplayed => f.write_str("factory reset challenge replay rejected"),
            Self::InvalidChallengeRequest => f.write_str("invalid factory reset challenge request"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingChallenge {
    challenge: ResetChallenge,
    issued_at_secs: u64,
    used: bool,
}

/// Transactional multi-domain configuration repository with scoped reset guard (`#7`, `#274`, `#1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigStore {
    sections: [Option<ConfigSection>; MAX_DOMAINS],
    max_schemas: [u16; MAX_DOMAINS],
    expected_magics: [Option<[u8; 8]>; MAX_DOMAINS],
    preserve_user_files: bool,
    preserve_saved_memory: bool,
    preserve_snapshots: bool,
    factory_wiped: bool,
    next_challenge_id: u64,
    pending_challenge: Option<PendingChallenge>,
    last_consumed_challenge_id: Option<u64>,
}

impl ConfigStore {
    /// Creates an empty [`ConfigStore`] with schema ceiling `1` across all domains and intact user data.
    pub const fn new() -> Self {
        Self {
            sections: [const { None }; MAX_DOMAINS],
            max_schemas: [DEFAULT_SUPPORTED_SCHEMA_VERSION; MAX_DOMAINS],
            expected_magics: [None; MAX_DOMAINS],
            preserve_user_files: true,
            preserve_saved_memory: true,
            preserve_snapshots: true,
            factory_wiped: false,
            next_challenge_id: 1,
            pending_challenge: None,
            last_consumed_challenge_id: None,
        }
    }

    /// Inserts or updates one configuration section directly in live store state.
    pub fn set_section(&mut self, section: ConfigSection) -> Result<(), BackupError> {
        self.check_section_compatible(&section)?;
        let idx = section.domain.index();
        self.sections[idx] = Some(section);
        self.factory_wiped = false;
        Ok(())
    }

    /// Returns a read-only reference to the live section for `domain`.
    pub fn section(&self, domain: ConfigDomain) -> Option<&ConfigSection> {
        self.sections[domain.index()].as_ref()
    }

    /// Configures maximum supported schema version for `domain`.
    pub fn set_supported_schema(
        &mut self,
        domain: ConfigDomain,
        max_schema: u16,
    ) -> Result<(), BackupError> {
        if max_schema == 0 {
            return Err(BackupError::IncompatibleSchema);
        }
        self.max_schemas[domain.index()] = max_schema;
        Ok(())
    }

    /// Returns the maximum supported schema version for `domain`.
    pub const fn supported_schema(&self, domain: ConfigDomain) -> u16 {
        self.max_schemas[domain.index()]
    }

    /// Requires a specific 8-byte codec magic when restoring `domain`.
    pub fn set_expected_magic(&mut self, domain: ConfigDomain, magic: Option<[u8; 8]>) {
        self.expected_magics[domain.index()] = magic;
    }

    /// Returns `(preserve_user_files, preserve_saved_memory, preserve_snapshots, factory_wiped)`.
    pub const fn user_data_state(&self) -> (bool, bool, bool, bool) {
        (
            self.preserve_user_files,
            self.preserve_saved_memory,
            self.preserve_snapshots,
            self.factory_wiped,
        )
    }

    /// Exports live sections (or only `selected` domains if `Some`) as an authenticated [`ConfigBundle`].
    ///
    /// Returns [`BackupError::PlaintextSecretExportForbidden`] whenever `mode` is
    /// [`ExportMode::PortableNoSecrets`] and any included section has `contains_secrets == true`.
    pub fn export_bundle(
        &self,
        mode: ExportMode,
        created_epoch_secs: u64,
        selected: Option<&[ConfigDomain]>,
    ) -> Result<ConfigBundle, BackupError> {
        validate_export_mode(mode)?;
        let mut sections = Vec::new();
        for domain in ConfigDomain::ALL {
            if let Some(filter) = selected
                && !filter.contains(&domain)
            {
                continue;
            }
            if let Some(sec) = self.sections[domain.index()].as_ref() {
                if matches!(mode, ExportMode::PortableNoSecrets) && sec.contains_secrets {
                    return Err(BackupError::PlaintextSecretExportForbidden);
                }
                sections.push(sec.clone());
            }
        }
        validate_bundle_invariants(CONFIG_BACKUP_VERSION, mode, &sections)?;

        let bundle_sha256 =
            stream_bundle_sha256(CONFIG_BACKUP_VERSION, mode, created_epoch_secs, &sections);
        Ok(ConfigBundle {
            version: CONFIG_BACKUP_VERSION,
            export_mode: mode,
            created_epoch_secs,
            sections,
            bundle_sha256,
        })
    }

    /// Non-mutating restore preview writing results directly into reusable `diff` with zero heap
    /// allocations once `diff` buffers have capacity.
    pub fn preview_restore_into(&self, bundle: &ConfigBundle, diff: &mut DryRunDiff) {
        diff.clear();
        if verify_bundle_integrity(bundle).is_err() {
            for sec in &bundle.sections {
                diff.rejected_incompatible.push(sec.domain);
            }
            return;
        }

        for sec in &bundle.sections {
            if self.check_section_compatible(sec).is_err() {
                diff.rejected_incompatible.push(sec.domain);
                continue;
            }
            match self.sections[sec.domain.index()].as_ref() {
                None => diff.added.push(sec.domain),
                Some(cur) if cur == sec => diff.unchanged.push(sec.domain),
                Some(_) => diff.updated.push(sec.domain),
            }
        }
    }

    /// Previews what `apply_restore_atomic` would add, update, skip, or reject without mutating state.
    pub fn preview_restore(&self, bundle: &ConfigBundle) -> DryRunDiff {
        let mut diff = DryRunDiff::default();
        self.preview_restore_into(bundle, &mut diff);
        diff
    }

    /// Atomically applies `bundle` across all included domains, rolling back 100% of earlier
    /// changes if any compatibility check or domain `validator` fails midway through.
    pub fn apply_restore_atomic<F>(
        &mut self,
        bundle: &ConfigBundle,
        mut validator: F,
    ) -> Result<RestoreOutcome, BackupError>
    where
        F: FnMut(&ConfigSection) -> Result<(), &'static str>,
    {
        verify_bundle_integrity(bundle)?;
        for sec in &bundle.sections {
            self.check_section_compatible(sec)?;
        }
        for sec in &bundle.sections {
            if let Err(reason) = validator(sec) {
                return Err(BackupError::ValidationFailed(sec.domain, reason));
            }
        }

        let mut applied = Vec::with_capacity(bundle.sections.len());
        let mut unchanged = Vec::with_capacity(bundle.sections.len());
        for sec in &bundle.sections {
            let slot = sec.domain.index();
            let same = self.sections[slot].as_ref().is_some_and(|cur| cur == sec);
            if same {
                unchanged.push(sec.domain);
            } else {
                self.sections[slot] = Some(sec.clone());
                applied.push(sec.domain);
            }
        }

        self.factory_wiped = false;
        Ok(RestoreOutcome {
            applied,
            unchanged,
            rolled_back: false,
        })
    }

    /// Issues a single-use, expiring challenge required to authorize [`ResetLevel::FullFactoryReset`].
    pub fn issue_factory_reset_challenge(
        &mut self,
        caller: ResetCaller,
        now_secs: u64,
        ttl_secs: u64,
        confirmation_phrase: &str,
    ) -> Result<ResetChallenge, BackupError> {
        if !matches!(caller, ResetCaller::HostOwner) {
            return Err(BackupError::UnauthorizedCaller);
        }
        if ttl_secs == 0
            || ttl_secs > MAX_RESET_CHALLENGE_TTL_SECS
            || confirmation_phrase.trim().is_empty()
        {
            return Err(BackupError::InvalidChallengeRequest);
        }
        let challenge_id = self.next_challenge_id;
        self.next_challenge_id = self.next_challenge_id.saturating_add(1);
        let expires_at_secs = now_secs.saturating_add(ttl_secs);
        let mut h = Sha256::new();
        h.update(RESET_HASH_DOMAIN);
        h.update(challenge_id.to_le_bytes());
        h.update(now_secs.to_le_bytes());
        h.update(expires_at_secs.to_le_bytes());
        h.update(confirmation_phrase.as_bytes());
        let confirm_digest: [u8; 32] = h.finalize().into();

        let challenge = ResetChallenge {
            challenge_id,
            expires_at_secs,
            confirm_digest,
        };
        self.pending_challenge = Some(PendingChallenge {
            challenge,
            issued_at_secs: now_secs,
            used: false,
        });
        Ok(challenge)
    }

    /// Executes a scoped system reset, guaranteeing user files, saved memory, and snapshots remain
    /// intact on every tier except an explicitly confirmed `HostOwner` `FullFactoryReset`.
    pub fn execute_reset(
        &mut self,
        caller: ResetCaller,
        level: ResetLevel,
        now_secs: u64,
        confirmation: Option<ResetConfirmation>,
    ) -> Result<ResetOutcome, BackupError> {
        if !matches!(caller, ResetCaller::HostOwner) {
            return Err(BackupError::UnauthorizedCaller);
        }

        let mut cleared = Vec::new();
        match level {
            ResetLevel::ResetDesktopUiOnly => {
                for domain in [
                    ConfigDomain::DisplayAndDesktop,
                    ConfigDomain::InputAndAccessibility,
                ] {
                    if self.sections[domain.index()].take().is_some() {
                        cleared.push(domain);
                    }
                }
                Ok(ResetOutcome {
                    level,
                    cleared_domains: cleared,
                    preserve_user_files: self.preserve_user_files,
                    preserve_saved_memory: self.preserve_saved_memory,
                    preserve_snapshots: self.preserve_snapshots,
                })
            }
            ResetLevel::ResetNetworkAndFirewall => {
                if self.sections[ConfigDomain::NetworkAndFirewall.index()]
                    .take()
                    .is_some()
                {
                    cleared.push(ConfigDomain::NetworkAndFirewall);
                }
                Ok(ResetOutcome {
                    level,
                    cleared_domains: cleared,
                    preserve_user_files: self.preserve_user_files,
                    preserve_saved_memory: self.preserve_saved_memory,
                    preserve_snapshots: self.preserve_snapshots,
                })
            }
            ResetLevel::ResetAllConfigKeepUserData => {
                for domain in ConfigDomain::ALL {
                    if self.sections[domain.index()].take().is_some() {
                        cleared.push(domain);
                    }
                }
                self.preserve_user_files = true;
                self.preserve_saved_memory = true;
                self.preserve_snapshots = true;
                Ok(ResetOutcome {
                    level,
                    cleared_domains: cleared,
                    preserve_user_files: true,
                    preserve_saved_memory: true,
                    preserve_snapshots: true,
                })
            }
            ResetLevel::FullFactoryReset => {
                self.consume_factory_challenge(now_secs, confirmation)?;
                for domain in ConfigDomain::ALL {
                    if self.sections[domain.index()].take().is_some() {
                        cleared.push(domain);
                    }
                }
                self.preserve_user_files = false;
                self.preserve_saved_memory = false;
                self.preserve_snapshots = false;
                self.factory_wiped = true;
                Ok(ResetOutcome {
                    level,
                    cleared_domains: cleared,
                    preserve_user_files: false,
                    preserve_saved_memory: false,
                    preserve_snapshots: false,
                })
            }
        }
    }

    fn consume_factory_challenge(
        &mut self,
        now_secs: u64,
        confirmation: Option<ResetConfirmation>,
    ) -> Result<(), BackupError> {
        let Some(conf) = confirmation else {
            return Err(BackupError::MissingConfirmation);
        };
        let Some(pending) = self.pending_challenge else {
            if self.last_consumed_challenge_id == Some(conf.challenge_id) {
                return Err(BackupError::ChallengeReplayed);
            }
            return Err(BackupError::MissingConfirmation);
        };
        if pending.used {
            return Err(BackupError::ChallengeReplayed);
        }
        if conf.challenge_id != pending.challenge.challenge_id {
            return Err(BackupError::InvalidConfirmation);
        }
        if now_secs < pending.issued_at_secs || now_secs > pending.challenge.expires_at_secs {
            self.pending_challenge = None;
            return Err(BackupError::ChallengeExpired);
        }
        if !ct_eq_32(&conf.confirm_digest, &pending.challenge.confirm_digest) {
            return Err(BackupError::InvalidConfirmation);
        }
        self.pending_challenge = None;
        self.last_consumed_challenge_id = Some(conf.challenge_id);
        Ok(())
    }

    fn check_section_compatible(&self, sec: &ConfigSection) -> Result<(), BackupError> {
        if sec.schema_version == 0 || sec.schema_version > self.max_schemas[sec.domain.index()] {
            return Err(BackupError::IncompatibleSchema);
        }
        if let Some(expected) = self.expected_magics[sec.domain.index()]
            && sec.magic != expected
        {
            return Err(BackupError::IncompatibleSchema);
        }
        if sec.payload.len() > MAX_SECTION_PAYLOAD_BYTES {
            return Err(BackupError::OversizedSection);
        }
        let actual: [u8; 32] = Sha256::digest(&sec.payload).into();
        if actual != sec.payload_sha256 {
            return Err(BackupError::ChecksumMismatch);
        }
        Ok(())
    }
}

impl Default for ConfigStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary of the built-in kernel/runtime selftest (`config_backup_policy::run_selftest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigBackupSelftestReport {
    /// Overall pass/fail verdict (`true` iff all subchecks passed).
    pub ok: bool,
    /// Verified `CRNBCK01` round-trip and tamper rejection.
    pub codec_integrity_ok: bool,
    /// Verified plaintext secret export prohibition and encrypted archive envelope checks.
    pub secret_guard_ok: bool,
    /// Verified dry-run diff preview and mid-restore atomic rollback.
    pub atomic_rollback_ok: bool,
    /// Verified scoped reset ladder and single-use two-step factory-reset challenge guard.
    pub reset_guard_ok: bool,
}

impl ConfigBackupSelftestReport {
    /// Appends deterministic compact JSON directly into `out` without allocating.
    pub fn write_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        push_bool(out, self.ok);
        out.push_str(",\"codec_integrity_ok\":");
        push_bool(out, self.codec_integrity_ok);
        out.push_str(",\"secret_guard_ok\":");
        push_bool(out, self.secret_guard_ok);
        out.push_str(",\"atomic_rollback_ok\":");
        push_bool(out, self.atomic_rollback_ok);
        out.push_str(",\"reset_guard_ok\":");
        push_bool(out, self.reset_guard_ok);
        out.push_str("}\n");
    }

    /// Serializes this report as deterministic compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(144);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs a deterministic verification suite over backup, atomic rollback, and factory-reset guards.
pub fn run_selftest() -> ConfigBackupSelftestReport {
    let mut store = ConfigStore::new();
    let disp = ConfigSection::new(
        ConfigDomain::DisplayAndDesktop,
        ConfigDomain::DisplayAndDesktop.default_magic(),
        1,
        false,
        Vec::from(*b"scale=200;night=on"),
    );
    let net = ConfigSection::new(
        ConfigDomain::NetworkAndFirewall,
        ConfigDomain::NetworkAndFirewall.default_magic(),
        1,
        true,
        Vec::from(*b"wifi_psk=secret_key"),
    );
    let (Ok(disp), Ok(net)) = (disp, net) else {
        return ConfigBackupSelftestReport {
            ok: false,
            codec_integrity_ok: false,
            secret_guard_ok: false,
            atomic_rollback_ok: false,
            reset_guard_ok: false,
        };
    };

    let init_ok = store.set_section(disp).is_ok() && store.set_section(net).is_ok();
    let plaintext_blocked = store.export_bundle(ExportMode::PortableNoSecrets, 1_700_000_000, None)
        == Err(BackupError::PlaintextSecretExportForbidden);
    let enc_mode = ExportMode::EncryptedOwnerArchive {
        salt: [0x11; 16],
        auth_tag: [0x22; 32],
    };
    let enc_bundle = store.export_bundle(enc_mode, 1_700_000_000, None);
    let secret_guard_ok = init_ok && plaintext_blocked && enc_bundle.is_ok();

    let (codec_integrity_ok, atomic_rollback_ok) = match enc_bundle {
        Ok(bundle) => {
            let wire = bundle.encode();
            let roundtrip = wire
                .as_ref()
                .ok()
                .and_then(|b| ConfigBundle::decode(b).ok())
                .is_some_and(|d| d == bundle);
            let tamper = wire.ok().is_some_and(|mut b| {
                b[14] ^= 0x01;
                ConfigBundle::decode(&b) == Err(BackupError::ChecksumMismatch)
            });

            let mut target = ConfigStore::new();
            let pre_net = ConfigSection::new(
                ConfigDomain::NetworkAndFirewall,
                ConfigDomain::NetworkAndFirewall.default_magic(),
                1,
                false,
                Vec::from(*b"original_firewall"),
            );
            let rollback_ok = if let Ok(pre_net) = pre_net {
                let _ = target.set_section(pre_net.clone());
                let diff = target.preview_restore(&bundle);
                let diff_ok = diff.added == alloc::vec![ConfigDomain::DisplayAndDesktop]
                    && diff.updated == alloc::vec![ConfigDomain::NetworkAndFirewall];
                let res = target.apply_restore_atomic(&bundle, |sec| {
                    if sec.domain == ConfigDomain::NetworkAndFirewall {
                        Err("simulated invalid firewall policy")
                    } else {
                        Ok(())
                    }
                });
                diff_ok
                    && res
                        == Err(BackupError::ValidationFailed(
                            ConfigDomain::NetworkAndFirewall,
                            "simulated invalid firewall policy",
                        ))
                    && target.section(ConfigDomain::DisplayAndDesktop).is_none()
                    && target.section(ConfigDomain::NetworkAndFirewall) == Some(&pre_net)
            } else {
                false
            };
            (roundtrip && tamper, rollback_ok)
        }
        Err(_) => (false, false),
    };

    let container_denied = store.execute_reset(
        ResetCaller::Container(1),
        ResetLevel::FullFactoryReset,
        100,
        None,
    ) == Err(BackupError::UnauthorizedCaller);
    let keep_data = store.execute_reset(
        ResetCaller::HostOwner,
        ResetLevel::ResetAllConfigKeepUserData,
        100,
        None,
    );
    let keep_ok = keep_data.as_ref().is_ok_and(|out| {
        out.preserve_user_files && out.preserve_saved_memory && out.preserve_snapshots
    });
    let ch = store.issue_factory_reset_challenge(ResetCaller::HostOwner, 200, 60, "RESET ALL");
    let full_ok = ch.as_ref().is_ok_and(|c| {
        let conf = ResetConfirmation {
            challenge_id: c.challenge_id,
            confirm_digest: c.confirm_digest,
        };
        let first = store.execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            220,
            Some(conf),
        );
        let replay = store.execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            221,
            Some(conf),
        );
        first.is_ok_and(|o| !o.preserve_user_files) && replay == Err(BackupError::ChallengeReplayed)
    });
    let reset_guard_ok = container_denied && keep_ok && full_ok;

    ConfigBackupSelftestReport {
        ok: codec_integrity_ok && secret_guard_ok && atomic_rollback_ok && reset_guard_ok,
        codec_integrity_ok,
        secret_guard_ok,
        atomic_rollback_ok,
        reset_guard_ok,
    }
}

fn validate_export_mode(mode: ExportMode) -> Result<(), BackupError> {
    if let ExportMode::EncryptedOwnerArchive { salt, auth_tag } = mode
        && (salt.iter().all(|&b| b == 0) || auth_tag.iter().all(|&b| b == 0))
    {
        return Err(BackupError::InvalidEncryptionEnvelope);
    }
    Ok(())
}

fn verify_bundle_integrity(bundle: &ConfigBundle) -> Result<(), BackupError> {
    validate_bundle_invariants(bundle.version, bundle.export_mode, &bundle.sections)?;
    if stream_bundle_sha256(
        bundle.version,
        bundle.export_mode,
        bundle.created_epoch_secs,
        &bundle.sections,
    ) != bundle.bundle_sha256
    {
        return Err(BackupError::ChecksumMismatch);
    }
    Ok(())
}

fn fill_bundle_header(
    hdr: &mut [u8; BUNDLE_HEADER_LEN],
    version: u16,
    mode: ExportMode,
    created_epoch_secs: u64,
    section_count: usize,
) {
    hdr[0..8].copy_from_slice(CONFIG_BACKUP_MAGIC);
    hdr[8..10].copy_from_slice(&version.to_le_bytes());
    let (mode_tag, salt, auth_tag) = match mode {
        ExportMode::PortableNoSecrets => (1u8, [0u8; 16], [0u8; 32]),
        ExportMode::EncryptedOwnerArchive { salt, auth_tag } => (2u8, salt, auth_tag),
    };
    hdr[10] = mode_tag;
    hdr[11] = 0;
    hdr[12..20].copy_from_slice(&created_epoch_secs.to_le_bytes());
    hdr[20..36].copy_from_slice(&salt);
    hdr[36..68].copy_from_slice(&auth_tag);
    hdr[68..70].copy_from_slice(&(section_count as u16).to_le_bytes());
    hdr[70..72].copy_from_slice(&0u16.to_le_bytes());
}

fn fill_section_header(hdr: &mut [u8; SECTION_HEADER_LEN], sec: &ConfigSection) {
    hdr[0] = sec.domain.as_u8();
    hdr[1] = u8::from(sec.contains_secrets);
    hdr[2..4].copy_from_slice(&sec.schema_version.to_le_bytes());
    hdr[4..12].copy_from_slice(&sec.magic);
    hdr[12..16].copy_from_slice(&(sec.payload.len() as u32).to_le_bytes());
    hdr[16..48].copy_from_slice(&sec.payload_sha256);
}

fn stream_bundle_sha256(
    version: u16,
    mode: ExportMode,
    created_epoch_secs: u64,
    sections: &[ConfigSection],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(BUNDLE_HASH_DOMAIN);
    let mut hdr = [0u8; BUNDLE_HEADER_LEN];
    fill_bundle_header(&mut hdr, version, mode, created_epoch_secs, sections.len());
    h.update(hdr);
    let mut sec_hdr = [0u8; SECTION_HEADER_LEN];
    for sec in sections {
        fill_section_header(&mut sec_hdr, sec);
        h.update(sec_hdr);
        h.update(&sec.payload);
    }
    h.finalize().into()
}

fn validate_bundle_invariants(
    version: u16,
    export_mode: ExportMode,
    sections: &[ConfigSection],
) -> Result<(), BackupError> {
    if version != CONFIG_BACKUP_VERSION {
        return Err(BackupError::UnsupportedVersion);
    }
    validate_export_mode(export_mode)?;
    if sections.len() > MAX_DOMAINS {
        return Err(BackupError::DuplicateDomain);
    }
    let mut seen = [false; MAX_DOMAINS];
    let mut total_payload = 0usize;
    for sec in sections {
        let idx = sec.domain.index();
        if seen[idx] {
            return Err(BackupError::DuplicateDomain);
        }
        seen[idx] = true;
        if sec.schema_version == 0 {
            return Err(BackupError::IncompatibleSchema);
        }
        if sec.payload.len() > MAX_SECTION_PAYLOAD_BYTES {
            return Err(BackupError::OversizedSection);
        }
        total_payload = total_payload.saturating_add(sec.payload.len());
        if total_payload > MAX_BUNDLE_PAYLOAD_BYTES {
            return Err(BackupError::OversizedSection);
        }
        if matches!(export_mode, ExportMode::PortableNoSecrets) && sec.contains_secrets {
            return Err(BackupError::PlaintextSecretExportForbidden);
        }
        let actual: [u8; 32] = Sha256::digest(&sec.payload).into();
        if actual != sec.payload_sha256 {
            return Err(BackupError::ChecksumMismatch);
        }
    }
    Ok(())
}

fn estimate_encoded_size(sections: &[ConfigSection]) -> usize {
    let body: usize = sections
        .iter()
        .map(|s| SECTION_HEADER_LEN + s.payload.len())
        .sum();
    BUNDLE_HEADER_LEN + body + BUNDLE_TRAILER_LEN
}

fn write_bundle_body(
    out: &mut Vec<u8>,
    version: u16,
    mode: ExportMode,
    created_epoch_secs: u64,
    sections: &[ConfigSection],
) {
    let mut hdr = [0u8; BUNDLE_HEADER_LEN];
    fill_bundle_header(&mut hdr, version, mode, created_epoch_secs, sections.len());
    out.extend_from_slice(&hdr);

    let mut sec_hdr = [0u8; SECTION_HEADER_LEN];
    for sec in sections {
        fill_section_header(&mut sec_hdr, sec);
        out.extend_from_slice(&sec_hdr);
        out.extend_from_slice(&sec.payload);
    }
}

fn push_bool(out: &mut String, b: bool) {
    out.push_str(if b { "true" } else { "false" });
}

fn compute_bundle_sha256(body: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(BUNDLE_HASH_DOMAIN);
    h.update(body);
    h.finalize().into()
}

fn parse_bundle_wire_sections<'a>(
    bytes: &'a [u8],
    store: Option<&ConfigStore>,
    mut on_section: impl FnMut(
        ConfigDomain,
        [u8; 8],
        u16,
        bool,
        [u8; 32],
        &'a [u8],
    ) -> Result<(), BackupError>,
) -> Result<(u16, ExportMode, u64, usize, [u8; 32]), BackupError> {
    if bytes.len() < BUNDLE_HEADER_LEN + BUNDLE_TRAILER_LEN {
        return Err(BackupError::InvalidCodecLength);
    }
    if &bytes[..8] != CONFIG_BACKUP_MAGIC {
        return Err(BackupError::BadMagic);
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != CONFIG_BACKUP_VERSION {
        return Err(BackupError::UnsupportedVersion);
    }

    let crc_off = bytes.len() - 4;
    let sha_off = crc_off - 32;
    let expected_crc = u32::from_le_bytes([
        bytes[crc_off],
        bytes[crc_off + 1],
        bytes[crc_off + 2],
        bytes[crc_off + 3],
    ]);
    if crc32_ieee(&bytes[..crc_off]) != expected_crc {
        return Err(BackupError::ChecksumMismatch);
    }
    let mut bundle_sha256 = [0u8; 32];
    bundle_sha256.copy_from_slice(&bytes[sha_off..crc_off]);
    if compute_bundle_sha256(&bytes[..sha_off]) != bundle_sha256 {
        return Err(BackupError::ChecksumMismatch);
    }

    let mode_tag = bytes[10];
    if bytes[11] != 0 || u16::from_le_bytes([bytes[70], bytes[71]]) != 0 {
        return Err(BackupError::CorruptPayload);
    }
    let created_epoch_secs = u64::from_le_bytes(
        bytes[12..20]
            .try_into()
            .map_err(|_| BackupError::CorruptPayload)?,
    );
    let mut salt = [0u8; 16];
    salt.copy_from_slice(&bytes[20..36]);
    let mut auth_tag = [0u8; 32];
    auth_tag.copy_from_slice(&bytes[36..68]);
    let export_mode = match mode_tag {
        1 => {
            if salt != [0u8; 16] || auth_tag != [0u8; 32] {
                return Err(BackupError::CorruptPayload);
            }
            ExportMode::PortableNoSecrets
        }
        2 => {
            let mode = ExportMode::EncryptedOwnerArchive { salt, auth_tag };
            validate_export_mode(mode)?;
            mode
        }
        _ => return Err(BackupError::CorruptPayload),
    };

    let section_count = u16::from_le_bytes([bytes[68], bytes[69]]) as usize;
    if section_count > MAX_DOMAINS {
        return Err(BackupError::DuplicateDomain);
    }

    let mut pos = BUNDLE_HEADER_LEN;
    let mut seen = [false; MAX_DOMAINS];
    let mut total_payload = 0usize;

    for _ in 0..section_count {
        if pos + SECTION_HEADER_LEN > sha_off {
            return Err(BackupError::InvalidCodecLength);
        }
        let domain = ConfigDomain::from_u8(bytes[pos]).ok_or(BackupError::CorruptPayload)?;
        let sec_flags = bytes[pos + 1];
        if sec_flags & !1 != 0 {
            return Err(BackupError::CorruptPayload);
        }
        let contains_secrets = (sec_flags & 1) != 0;
        let schema_version = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
        if schema_version == 0 {
            return Err(BackupError::IncompatibleSchema);
        }
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&bytes[pos + 4..pos + 12]);
        let payload_len = u32::from_le_bytes([
            bytes[pos + 12],
            bytes[pos + 13],
            bytes[pos + 14],
            bytes[pos + 15],
        ]) as usize;
        if payload_len > MAX_SECTION_PAYLOAD_BYTES {
            return Err(BackupError::OversizedSection);
        }
        total_payload = total_payload.saturating_add(payload_len);
        if total_payload > MAX_BUNDLE_PAYLOAD_BYTES {
            return Err(BackupError::OversizedSection);
        }
        let mut payload_sha256 = [0u8; 32];
        payload_sha256.copy_from_slice(&bytes[pos + 16..pos + 48]);
        pos += SECTION_HEADER_LEN;
        if pos + payload_len > sha_off {
            return Err(BackupError::InvalidCodecLength);
        }
        if seen[domain.index()] {
            return Err(BackupError::DuplicateDomain);
        }
        seen[domain.index()] = true;
        if matches!(export_mode, ExportMode::PortableNoSecrets) && contains_secrets {
            return Err(BackupError::PlaintextSecretExportForbidden);
        }
        if let Some(target_store) = store {
            if schema_version > target_store.max_schemas[domain.index()] {
                return Err(BackupError::IncompatibleSchema);
            }
            if let Some(expected) = target_store.expected_magics[domain.index()]
                && magic != expected
            {
                return Err(BackupError::IncompatibleSchema);
            }
        }

        let payload_slice = &bytes[pos..pos + payload_len];
        pos += payload_len;
        let actual: [u8; 32] = Sha256::digest(payload_slice).into();
        if actual != payload_sha256 {
            return Err(BackupError::ChecksumMismatch);
        }
        on_section(
            domain,
            magic,
            schema_version,
            contains_secrets,
            payload_sha256,
            payload_slice,
        )?;
    }

    if pos != sha_off {
        return Err(BackupError::InvalidCodecLength);
    }

    Ok((
        version,
        export_mode,
        created_epoch_secs,
        section_count,
        bundle_sha256,
    ))
}

fn verify_wire_inner(bytes: &[u8], store: Option<&ConfigStore>) -> Result<usize, BackupError> {
    let (_, _, _, count, _) = parse_bundle_wire_sections(bytes, store, |_, _, _, _, _, _| Ok(()))?;
    Ok(count)
}

fn decode_bundle_into_inner(
    bytes: &[u8],
    store: Option<&ConfigStore>,
    out: &mut ConfigBundle,
) -> Result<(), BackupError> {
    let mut count = 0usize;
    let parsed = parse_bundle_wire_sections(
        bytes,
        store,
        |domain, magic, schema_version, contains_secrets, payload_sha256, payload_slice| {
            if let Some(slot) = out.sections.get_mut(count) {
                slot.domain = domain;
                slot.magic = magic;
                slot.schema_version = schema_version;
                slot.contains_secrets = contains_secrets;
                slot.payload.clear();
                slot.payload.extend_from_slice(payload_slice);
                slot.payload_sha256 = payload_sha256;
            } else {
                out.sections.push(ConfigSection {
                    domain,
                    magic,
                    schema_version,
                    contains_secrets,
                    payload: payload_slice.to_vec(),
                    payload_sha256,
                });
            }
            count += 1;
            Ok(())
        },
    );
    match parsed {
        Ok((version, export_mode, created_epoch_secs, _, bundle_sha256)) => {
            out.sections.truncate(count);
            out.version = version;
            out.export_mode = export_mode;
            out.created_epoch_secs = created_epoch_secs;
            out.bundle_sha256 = bundle_sha256;
            Ok(())
        }
        Err(e) => {
            out.sections.clear();
            Err(e)
        }
    }
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
