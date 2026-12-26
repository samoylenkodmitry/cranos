//! Offline reproducible `CRNP` v2 shader pack provenance store, multi-SM compatibility
//! matrix (`sm_75`, `sm_86`, `sm_89`), 3-build determinism verifier, and crash-safe two-bank
//! ESP transactional rollback (`CRNSHD01`, `/esp/CRANSHD0.DAT` & `/esp/CRANSHD1.DAT`).
//!
//! Pure `#![no_std]` + `alloc` implementation with zero `unsafe` so provenance validation,
//! reproducibility checks, and torn-bank crash recovery run identically in host tests and
//! `cranos-kernel`.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::shader_handles::{CrnpStageKey, crnp_header, fnv1a64};
use crate::wgsl_pipeline::{
    MAX_ENTRY_POINT_LEN, ShaderStage, json_escape_into, validate_entry_identifier,
};

/// Magic bytes identifying a persistent shader provenance store bank (`"CRNSHD01"`).
pub const SHADER_STORE_MAGIC: &[u8; 8] = b"CRNSHD01";
/// Binary envelope format version for `CRNSHD01`.
pub const SHADER_STORE_VERSION: u32 = 1;
/// Two-bank ESP paths used for alternating crash-safe atomic commits.
pub const SHADER_STORE_BANKS: [&str; 2] = ["/esp/CRANSHD0.DAT", "/esp/CRANSHD1.DAT"];
/// Maximum persisted bank payload size (`512 KiB`, bounded within `fat32::MAX_SAFE_WRITE_BYTES`).
pub const MAX_SHADER_STORE_BYTES: usize = 512 * 1024;
/// Maximum provenance entries tracked inside one [`ShaderPackManifest`].
pub const MAX_MANIFEST_ENTRIES: usize = 256;
/// Required number of independent clean captures checked by [`verify_reproducible_pack_builds`].
pub const REQUIRED_REPRODUCIBLE_BUILDS: usize = 3;

const MESA_STAGE_VERTEX: u32 = 0;
const MESA_STAGE_FRAGMENT: u32 = 4;
const MESA_STAGE_COMPUTE: u32 = 5;

/// NVIDIA SM target architectures managed in the compatibility matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u32)]
pub enum ShaderSmArch {
    Sm75 = 75,
    Sm86 = 86,
    Sm89 = 89,
}

impl ShaderSmArch {
    /// Parses a numeric SM generation (`75`, `86`, `89`) into [`ShaderSmArch`].
    pub const fn from_u32(sm: u32) -> Result<Self, ShaderPackStoreError> {
        match sm {
            75 => Ok(Self::Sm75),
            86 => Ok(Self::Sm86),
            89 => Ok(Self::Sm89),
            _ => Err(ShaderPackStoreError::UnsupportedSm(sm)),
        }
    }

    /// Returns all supported SM architectures in fixed canonical matrix order.
    pub const fn all() -> [Self; 3] {
        [Self::Sm75, Self::Sm86, Self::Sm89]
    }

    /// Returns the numeric SM generation (`75`, `86`, or `89`).
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Returns the canonical architecture label (`"sm_75"`, `"sm_86"`, `"sm_89"`).
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sm75 => "sm_75",
            Self::Sm86 => "sm_86",
            Self::Sm89 => "sm_89",
        }
    }

    const fn matrix_index(self) -> usize {
        match self {
            Self::Sm75 => 0,
            Self::Sm86 => 1,
            Self::Sm89 => 2,
        }
    }
}

/// Active trust tier selected for one SM architecture inside [`ShaderPackStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ActivePackSlot {
    Empty = 0,
    Recovery = 1,
    Stable = 2,
    Candidate = 3,
}

impl ActivePackSlot {
    /// Returns the canonical human-readable slot label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Recovery => "recovery",
            Self::Stable => "stable",
            Self::Candidate => "candidate",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Empty),
            1 => Some(Self::Recovery),
            2 => Some(Self::Stable),
            3 => Some(Self::Candidate),
            _ => None,
        }
    }
}

/// Per-shader content-addressed provenance metadata linking source, IR, overrides, and SASS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderProvenanceEntry {
    pub wgsl_sha256: [u8; 32],
    pub naga_ir_sha256: [u8; 32],
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub sass_sha256: [u8; 32],
    pub stage: ShaderStage,
    pub entry_point: String,
    pub entry_hash: u64,
}

impl ShaderProvenanceEntry {
    /// Returns the `CRNP` v2 stage key matching this provenance record.
    pub const fn stage_key(&self) -> CrnpStageKey {
        CrnpStageKey {
            source_hash: self.source_hash,
            overrides_hash: self.overrides_hash,
            entry_hash: self.entry_hash,
        }
    }
}

/// Caller-supplied input provenance metadata paired with an assembled `CRNP` v2 archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderPackInput<'a> {
    pub wgsl_sha256: [u8; 32],
    pub naga_ir_sha256: [u8; 32],
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub stage: ShaderStage,
    pub entry_point: &'a str,
}

/// Content-addressed manifest capturing a reproducible, offline-compiled `CRNP` v2 pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderPackManifest {
    pub pack_sha256: [u8; 32],
    pub target_sm: ShaderSmArch,
    pub compiler_id: u64,
    pub toolchain_sha256: [u8; 32],
    pub format_version: u32,
    pub entry_count: u32,
    pub offline_linux_free: bool,
    pub entries: Vec<ShaderProvenanceEntry>,
}

use crate::shader_handles::parse_crnv;

fn stage_key_hash(key: CrnpStageKey) -> usize {
    let h = key.source_hash
        ^ key.overrides_hash.rotate_left(17)
        ^ key.entry_hash.rotate_left(33);
    (h ^ (h >> 32)) as usize
}

fn check_unique_keys_direct(
    entries: &[ShaderProvenanceEntry],
) -> Result<(), ShaderPackStoreError> {
    if entries.len() <= 24 {
        for (i, entry) in entries.iter().enumerate() {
            let key = entry.stage_key();
            if entries[..i].iter().any(|prev| prev.stage_key() == key) {
                return Err(ShaderPackStoreError::InvalidManifest(format!(
                    "duplicate CRNP stage key for '{}'",
                    entry.entry_point
                )));
            }
        }
        return Ok(());
    }
    let mut table = [0u16; 512];
    for (i, entry) in entries.iter().enumerate() {
        let key = entry.stage_key();
        let mut slot_idx = stage_key_hash(key) & 511;
        loop {
            let existing = table[slot_idx];
            if existing == 0 {
                table[slot_idx] = (i + 1) as u16;
                break;
            }
            if entries[usize::from(existing - 1)].stage_key() == key {
                return Err(ShaderPackStoreError::InvalidManifest(format!(
                    "duplicate CRNP stage key for '{}'",
                    entry.entry_point
                )));
            }
            slot_idx = (slot_idx + 1) & 511;
        }
    }
    Ok(())
}

impl ShaderPackManifest {
    /// Validates structural invariants without inspecting an external pack byte slice.
    pub fn validate_invariants(&self) -> Result<(), ShaderPackStoreError> {
        if self.format_version != 2 {
            return Err(ShaderPackStoreError::InvalidFormatVersion {
                expected: 2,
                got: self.format_version,
            });
        }
        if self.compiler_id == 0 {
            return Err(ShaderPackStoreError::CompilerIdUnpinnedOrZero);
        }
        if !self.offline_linux_free {
            return Err(ShaderPackStoreError::LinuxDependencyPresent);
        }
        if self.entries.is_empty() || self.entries.len() > MAX_MANIFEST_ENTRIES {
            return Err(ShaderPackStoreError::InvalidManifest(format!(
                "manifest entry count {} outside 1..={MAX_MANIFEST_ENTRIES}",
                self.entries.len()
            )));
        }
        if self.entry_count as usize != self.entries.len() {
            return Err(ShaderPackStoreError::InvalidManifest(format!(
                "manifest entry_count {} != entries.len() {}",
                self.entry_count,
                self.entries.len()
            )));
        }
        for entry in &self.entries {
            validate_entry_identifier(&entry.entry_point)
                .map_err(|e| ShaderPackStoreError::InvalidManifest(format!("{e}")))?;
            if entry.entry_hash != fnv1a64(entry.entry_point.as_bytes()) {
                return Err(ShaderPackStoreError::InvalidManifest(format!(
                    "entry_hash mismatch for '{}'",
                    entry.entry_point
                )));
            }
        }
        check_unique_keys_direct(&self.entries)
    }
}

/// Captured build artifact pair evaluated by [`verify_reproducible_pack_builds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackBuildCapture<'a> {
    pub manifest: &'a ShaderPackManifest,
    pub pack_bytes: &'a [u8],
}

/// Diagnostic failure reported when 3 independent pack builds diverge or fail verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReproducibilityMismatch {
    InvalidBuildCount {
        expected: usize,
        got: usize,
    },
    PackVerificationFailed {
        build_index: usize,
        reason: String,
    },
    CompilerIdDrift {
        build_index: usize,
        expected: u64,
        got: u64,
    },
    ToolchainDrift {
        build_index: usize,
        expected: [u8; 32],
        got: [u8; 32],
    },
    SmDrift {
        build_index: usize,
        expected: ShaderSmArch,
        got: ShaderSmArch,
    },
    EntryCountDrift {
        build_index: usize,
        expected: usize,
        got: usize,
    },
    EntryOrderDrift {
        build_index: usize,
        index: usize,
        expected_entry: String,
        got_entry: String,
    },
    InputProvenanceDrift {
        build_index: usize,
        index: usize,
        entry_point: String,
    },
    SassDigestDrift {
        build_index: usize,
        index: usize,
        entry_point: String,
        expected: [u8; 32],
        got: [u8; 32],
    },
    PackDigestDrift {
        build_index: usize,
        expected: [u8; 32],
        got: [u8; 32],
    },
    ArchiveByteDrift {
        build_index: usize,
        first_diff_offset: usize,
        expected_byte: u8,
        got_byte: u8,
    },
}

impl fmt::Display for ReproducibilityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBuildCount { expected, got } => {
                write!(
                    f,
                    "expected {expected} independent build captures, got {got}"
                )
            }
            Self::PackVerificationFailed {
                build_index,
                reason,
            } => write!(f, "build {build_index} failed provenance check: {reason}"),
            Self::CompilerIdDrift {
                build_index,
                expected,
                got,
            } => write!(
                f,
                "build {build_index} compiler_id drifted ({got:#018x} != {expected:#018x})"
            ),
            Self::ToolchainDrift { build_index, .. } => {
                write!(f, "build {build_index} toolchain_sha256 drifted")
            }
            Self::SmDrift {
                build_index,
                expected,
                got,
            } => write!(
                f,
                "build {build_index} SM drifted ({} != {})",
                got.name(),
                expected.name()
            ),
            Self::EntryCountDrift {
                build_index,
                expected,
                got,
            } => write!(
                f,
                "build {build_index} entry count drifted ({got} != {expected})"
            ),
            Self::EntryOrderDrift {
                build_index,
                index,
                expected_entry,
                got_entry,
            } => write!(
                f,
                "build {build_index} entry order drifted at index {index} ('{got_entry}' != '{expected_entry}')"
            ),
            Self::InputProvenanceDrift {
                build_index,
                index,
                entry_point,
            } => write!(
                f,
                "build {build_index} input provenance drifted at index {index} ('{entry_point}')"
            ),
            Self::SassDigestDrift {
                build_index,
                index,
                entry_point,
                ..
            } => write!(
                f,
                "build {build_index} SASS digest drifted at index {index} ('{entry_point}')"
            ),
            Self::PackDigestDrift { build_index, .. } => {
                write!(f, "build {build_index} CRNP v2 pack SHA-256 drifted")
            }
            Self::ArchiveByteDrift {
                build_index,
                first_diff_offset,
                expected_byte,
                got_byte,
            } => write!(
                f,
                "build {build_index} archive byte drift at offset {first_diff_offset} ({got_byte:#04x} != {expected_byte:#04x})"
            ),
        }
    }
}

/// Summary returned when 3 clean builds match bit-for-bit with verified provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReproducibilityReport {
    pub pack_sha256: [u8; 32],
    pub target_sm: ShaderSmArch,
    pub compiler_id: u64,
    pub entry_count: usize,
    pub verified_builds: usize,
}

/// Failure classification returned by crash-safe two-bank ESP commit operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderStorePersistError {
    /// Destination write or preflight aborted without advancing the committed generation; prior bank intact.
    AbortedClean(String),
    /// Post-write media state could not be verified as committed or cleanly rolled back.
    Ambiguous(String),
}

impl ShaderStorePersistError {
    /// Returns the human-readable persistence failure detail.
    pub fn message(&self) -> &str {
        match self {
            Self::AbortedClean(msg) | Self::Ambiguous(msg) => msg.as_str(),
        }
    }
}

/// Fail-closed validation, reproducibility, matrix, or persistence error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShaderPackStoreError {
    UnsupportedSm(u32),
    SmMismatch {
        expected: u32,
        got: u32,
    },
    CompilerIdUnpinnedOrZero,
    CompilerIdMismatch {
        expected: u64,
        got: u64,
    },
    InvalidFormatVersion {
        expected: u32,
        got: u32,
    },
    LinuxDependencyPresent,
    InvalidManifest(String),
    ArchiveDigestMismatch,
    InvalidCrnpArchive(String),
    MissingArchiveEntry {
        entry_point: String,
        source_hash: u64,
    },
    SassDigestMismatch {
        entry_point: String,
    },
    RecoveryAlreadyPinned(ShaderSmArch),
    NoCandidateStaged(ShaderSmArch),
    NoRollbackTarget(ShaderSmArch),
    Reproducibility(ReproducibilityMismatch),
    Persist(ShaderStorePersistError),
}

impl From<ShaderStorePersistError> for ShaderPackStoreError {
    fn from(err: ShaderStorePersistError) -> Self {
        Self::Persist(err)
    }
}

impl From<ReproducibilityMismatch> for ShaderPackStoreError {
    fn from(err: ReproducibilityMismatch) -> Self {
        Self::Reproducibility(err)
    }
}

impl fmt::Display for ShaderPackStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSm(sm) => write!(f, "unsupported NVIDIA SM target sm_{sm}"),
            Self::SmMismatch { expected, got } => {
                write!(f, "SM mismatch: expected sm_{expected}, got sm_{got}")
            }
            Self::CompilerIdUnpinnedOrZero => {
                f.write_str("pinned non-zero Mesa NAK compiler_id is required")
            }
            Self::CompilerIdMismatch { expected, got } => write!(
                f,
                "compiler_id mismatch: expected {expected:#018x}, got {got:#018x}"
            ),
            Self::InvalidFormatVersion { expected, got } => {
                write!(f, "CRNP format version must be v{expected}, got v{got}")
            }
            Self::LinuxDependencyPresent => {
                f.write_str("shader pack lacks offline_linux_free=true closure attestation")
            }
            Self::InvalidManifest(msg) => write!(f, "invalid shader pack manifest: {msg}"),
            Self::ArchiveDigestMismatch => {
                f.write_str("CRNP v2 archive SHA-256 does not match manifest pack_sha256")
            }
            Self::InvalidCrnpArchive(msg) => write!(f, "invalid CRNP v2 archive: {msg}"),
            Self::MissingArchiveEntry {
                entry_point,
                source_hash,
            } => write!(
                f,
                "CRNP v2 archive missing provenance entry '{entry_point}' ({source_hash:#018x})"
            ),
            Self::SassDigestMismatch { entry_point } => {
                write!(f, "CRNV SASS SHA-256 mismatch for entry '{entry_point}'")
            }
            Self::RecoveryAlreadyPinned(sm) => {
                write!(
                    f,
                    "immutable Recovery baseline is already pinned for {}",
                    sm.name()
                )
            }
            Self::NoCandidateStaged(sm) => {
                write!(f, "no Candidate shader pack staged for {}", sm.name())
            }
            Self::NoRollbackTarget(sm) => {
                write!(
                    f,
                    "no verified Stable or Recovery rollback target for {}",
                    sm.name()
                )
            }
            Self::Reproducibility(err) => write!(f, "reproducibility verification failed: {err}"),
            Self::Persist(err) => write!(f, "two-bank persistence error: {}", err.message()),
        }
    }
}

/// Computes the SHA-256 digest of `bytes`.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

const fn mesa_stage_for(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Vertex => MESA_STAGE_VERTEX,
        ShaderStage::Fragment => MESA_STAGE_FRAGMENT,
        ShaderStage::Compute => MESA_STAGE_COMPUTE,
    }
}

/// Builds a content-addressed [`ShaderPackManifest`] directly from compiled `CRNP` v2 archive bytes
/// and input digests, validating format version, compiler ID, SM, and every embedded `CRNV` blob.
pub fn build_provenance_manifest(
    target_sm: ShaderSmArch,
    compiler_id: u64,
    toolchain_sha256: [u8; 32],
    offline_linux_free: bool,
    inputs: &[ShaderPackInput<'_>],
    pack_bytes: &[u8],
) -> Result<ShaderPackManifest, ShaderPackStoreError> {
    if compiler_id == 0 {
        return Err(ShaderPackStoreError::CompilerIdUnpinnedOrZero);
    }
    if !offline_linux_free {
        return Err(ShaderPackStoreError::LinuxDependencyPresent);
    }
    if inputs.is_empty() || inputs.len() > MAX_MANIFEST_ENTRIES {
        return Err(ShaderPackStoreError::InvalidManifest(format!(
            "input count {} outside 1..={MAX_MANIFEST_ENTRIES}",
            inputs.len()
        )));
    }
    let hdr = crnp_header(pack_bytes).ok_or_else(|| {
        ShaderPackStoreError::InvalidCrnpArchive(String::from("malformed CRNP header"))
    })?;
    if hdr.version != 2 {
        return Err(ShaderPackStoreError::InvalidFormatVersion {
            expected: 2,
            got: hdr.version,
        });
    }
    if hdr.sm != target_sm.as_u32() {
        return Err(ShaderPackStoreError::SmMismatch {
            expected: target_sm.as_u32(),
            got: hdr.sm,
        });
    }
    if hdr.compiler_id != compiler_id {
        return Err(ShaderPackStoreError::CompilerIdMismatch {
            expected: compiler_id,
            got: hdr.compiler_id,
        });
    }
    if hdr.entry_count != inputs.len() {
        return Err(ShaderPackStoreError::InvalidManifest(format!(
            "CRNP archive entry_count {} != inputs len {}",
            hdr.entry_count,
            inputs.len()
        )));
    }
    let table_end = 24usize
        .checked_add(hdr.entry_count.checked_mul(32).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(String::from("CRNP table overflow"))
        })?)
        .ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(String::from("CRNP table overflow"))
        })?;

    let mut entries = Vec::with_capacity(inputs.len());
    for input in inputs {
        validate_entry_identifier(input.entry_point)
            .map_err(|e| ShaderPackStoreError::InvalidManifest(format!("{e}")))?;
        let entry_hash = fnv1a64(input.entry_point.as_bytes());
        let key = CrnpStageKey {
            source_hash: input.source_hash,
            overrides_hash: input.overrides_hash,
            entry_hash,
        };
        let raw_crnv =
            lookup_crnp_v2_entry(pack_bytes, table_end, hdr.entry_count, key).ok_or_else(|| {
                ShaderPackStoreError::MissingArchiveEntry {
                    entry_point: String::from(input.entry_point),
                    source_hash: input.source_hash,
                }
            })?;
        let blob = parse_crnv(raw_crnv).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(format!(
                "corrupt CRNV blob for '{}'",
                input.entry_point
            ))
        })?;
        if blob.sm != target_sm.as_u32() {
            return Err(ShaderPackStoreError::SmMismatch {
                expected: target_sm.as_u32(),
                got: blob.sm,
            });
        }
        if blob.stage != mesa_stage_for(input.stage) {
            return Err(ShaderPackStoreError::InvalidCrnpArchive(format!(
                "CRNV stage {} mismatch for '{}' (expected {})",
                blob.stage,
                input.entry_point,
                mesa_stage_for(input.stage)
            )));
        }
        entries.push(ShaderProvenanceEntry {
            wgsl_sha256: input.wgsl_sha256,
            naga_ir_sha256: input.naga_ir_sha256,
            source_hash: input.source_hash,
            overrides_hash: input.overrides_hash,
            sass_sha256: sha256_bytes(raw_crnv),
            stage: input.stage,
            entry_point: String::from(input.entry_point),
            entry_hash,
        });
    }

    let manifest = ShaderPackManifest {
        pack_sha256: sha256_bytes(pack_bytes),
        target_sm,
        compiler_id,
        toolchain_sha256,
        format_version: 2,
        entry_count: entries.len() as u32,
        offline_linux_free,
        entries,
    };
    manifest.validate_invariants()?;
    Ok(manifest)
}

fn lookup_crnp_v2_entry(
    pack: &[u8],
    table_end: usize,
    entry_count: usize,
    key: CrnpStageKey,
) -> Option<&[u8]> {
    for i in 0..entry_count {
        let base = 24 + i * 32;
        let sh = u64::from_le_bytes(pack[base..base + 8].try_into().ok()?);
        let oh = u64::from_le_bytes(pack[base + 8..base + 16].try_into().ok()?);
        let eh = u64::from_le_bytes(pack[base + 16..base + 24].try_into().ok()?);
        if sh == key.source_hash && oh == key.overrides_hash && eh == key.entry_hash {
            let off = u32::from_le_bytes(pack[base + 24..base + 28].try_into().ok()?) as usize;
            let len = u32::from_le_bytes(pack[base + 28..base + 32].try_into().ok()?) as usize;
            if off < table_end {
                return None;
            }
            let end = off.checked_add(len)?;
            return pack.get(off..end);
        }
    }
    None
}

fn verify_pack_archive_header_and_entries<'a, I>(
    pack_sha256: &[u8; 32],
    target_sm: ShaderSmArch,
    compiler_id: u64,
    format_version: u32,
    entry_count: usize,
    entries: I,
    pack_bytes: &[u8],
) -> Result<(), ShaderPackStoreError>
where
    I: Iterator<Item = (CrnpStageKey, ShaderStage, &'a str, u64, [u8; 32])>,
{
    if sha256_bytes(pack_bytes) != *pack_sha256 {
        return Err(ShaderPackStoreError::ArchiveDigestMismatch);
    }
    let hdr = crnp_header(pack_bytes).ok_or_else(|| {
        ShaderPackStoreError::InvalidCrnpArchive(String::from("malformed CRNP header"))
    })?;
    if hdr.version != format_version {
        return Err(ShaderPackStoreError::InvalidFormatVersion {
            expected: format_version,
            got: hdr.version,
        });
    }
    if hdr.sm != target_sm.as_u32() {
        return Err(ShaderPackStoreError::SmMismatch {
            expected: target_sm.as_u32(),
            got: hdr.sm,
        });
    }
    if hdr.compiler_id != compiler_id {
        return Err(ShaderPackStoreError::CompilerIdMismatch {
            expected: compiler_id,
            got: hdr.compiler_id,
        });
    }
    if hdr.entry_count != entry_count {
        return Err(ShaderPackStoreError::InvalidManifest(format!(
            "archive entry count {} != manifest entries {}",
            hdr.entry_count, entry_count
        )));
    }
    let table_end = 24usize
        .checked_add(hdr.entry_count.checked_mul(32).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(String::from("CRNP table overflow"))
        })?)
        .ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(String::from("CRNP table overflow"))
        })?;
    for (stage_key, stage, entry_point, source_hash, sass_sha256) in entries {
        let raw_crnv = lookup_crnp_v2_entry(pack_bytes, table_end, hdr.entry_count, stage_key)
            .ok_or_else(|| ShaderPackStoreError::MissingArchiveEntry {
                entry_point: String::from(entry_point),
                source_hash,
            })?;
        let blob = parse_crnv(raw_crnv).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(format!(
                "corrupt CRNV blob for '{entry_point}'"
            ))
        })?;
        if blob.sm != target_sm.as_u32() {
            return Err(ShaderPackStoreError::SmMismatch {
                expected: target_sm.as_u32(),
                got: blob.sm,
            });
        }
        if blob.stage != mesa_stage_for(stage) {
            return Err(ShaderPackStoreError::InvalidCrnpArchive(format!(
                "CRNV stage {} mismatch for '{entry_point}'",
                blob.stage
            )));
        }
        if sha256_bytes(raw_crnv) != sass_sha256 {
            return Err(ShaderPackStoreError::SassDigestMismatch {
                entry_point: String::from(entry_point),
            });
        }
    }
    Ok(())
}

/// Cryptographically verifies a [`ShaderPackManifest`] against raw `CRNP` v2 archive bytes,
/// ensuring identical pack digest, header SM, compiler ID, entry count, and per-shader SASS SHA-256.
pub fn verify_pack_manifest_and_archive(
    manifest: &ShaderPackManifest,
    pack_bytes: &[u8],
) -> Result<(), ShaderPackStoreError> {
    manifest.validate_invariants()?;
    verify_pack_archive_header_and_entries(
        &manifest.pack_sha256,
        manifest.target_sm,
        manifest.compiler_id,
        manifest.format_version,
        manifest.entries.len(),
        manifest.entries.iter().map(|entry| {
            (
                entry.stage_key(),
                entry.stage,
                entry.entry_point.as_str(),
                entry.source_hash,
                entry.sass_sha256,
            )
        }),
        pack_bytes,
    )
}

/// Verifies 3 independent clean builds of a `CRNP` v2 shader pack for bit-for-bit determinism,
/// identical compiler identity, toolchain digest, entry ordering, and per-shader SASS digests.
pub fn verify_reproducible_pack_builds(
    captures: &[PackBuildCapture<'_>],
) -> Result<ReproducibilityReport, ReproducibilityMismatch> {
    if captures.len() != REQUIRED_REPRODUCIBLE_BUILDS {
        return Err(ReproducibilityMismatch::InvalidBuildCount {
            expected: REQUIRED_REPRODUCIBLE_BUILDS,
            got: captures.len(),
        });
    }
    for (idx, cap) in captures.iter().enumerate() {
        verify_pack_manifest_and_archive(cap.manifest, cap.pack_bytes).map_err(|err| {
            ReproducibilityMismatch::PackVerificationFailed {
                build_index: idx,
                reason: format!("{err}"),
            }
        })?;
    }

    let base = captures[0];
    for (build_index, cur) in captures.iter().enumerate().skip(1) {
        if cur.manifest.compiler_id != base.manifest.compiler_id {
            return Err(ReproducibilityMismatch::CompilerIdDrift {
                build_index,
                expected: base.manifest.compiler_id,
                got: cur.manifest.compiler_id,
            });
        }
        if cur.manifest.toolchain_sha256 != base.manifest.toolchain_sha256 {
            return Err(ReproducibilityMismatch::ToolchainDrift {
                build_index,
                expected: base.manifest.toolchain_sha256,
                got: cur.manifest.toolchain_sha256,
            });
        }
        if cur.manifest.target_sm != base.manifest.target_sm {
            return Err(ReproducibilityMismatch::SmDrift {
                build_index,
                expected: base.manifest.target_sm,
                got: cur.manifest.target_sm,
            });
        }
        if cur.manifest.entries.len() != base.manifest.entries.len() {
            return Err(ReproducibilityMismatch::EntryCountDrift {
                build_index,
                expected: base.manifest.entries.len(),
                got: cur.manifest.entries.len(),
            });
        }
        for (index, (expected_e, got_e)) in base
            .manifest
            .entries
            .iter()
            .zip(&cur.manifest.entries)
            .enumerate()
        {
            if expected_e.entry_point != got_e.entry_point
                || expected_e.stage != got_e.stage
                || expected_e.entry_hash != got_e.entry_hash
            {
                return Err(ReproducibilityMismatch::EntryOrderDrift {
                    build_index,
                    index,
                    expected_entry: expected_e.entry_point.clone(),
                    got_entry: got_e.entry_point.clone(),
                });
            }
            if expected_e.wgsl_sha256 != got_e.wgsl_sha256
                || expected_e.naga_ir_sha256 != got_e.naga_ir_sha256
                || expected_e.source_hash != got_e.source_hash
                || expected_e.overrides_hash != got_e.overrides_hash
            {
                return Err(ReproducibilityMismatch::InputProvenanceDrift {
                    build_index,
                    index,
                    entry_point: expected_e.entry_point.clone(),
                });
            }
            if expected_e.sass_sha256 != got_e.sass_sha256 {
                return Err(ReproducibilityMismatch::SassDigestDrift {
                    build_index,
                    index,
                    entry_point: expected_e.entry_point.clone(),
                    expected: expected_e.sass_sha256,
                    got: got_e.sass_sha256,
                });
            }
        }
        if cur.manifest.pack_sha256 != base.manifest.pack_sha256 {
            return Err(ReproducibilityMismatch::PackDigestDrift {
                build_index,
                expected: base.manifest.pack_sha256,
                got: cur.manifest.pack_sha256,
            });
        }
        if cur.pack_bytes != base.pack_bytes {
            let diff_at = base
                .pack_bytes
                .iter()
                .zip(cur.pack_bytes.iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| base.pack_bytes.len().min(cur.pack_bytes.len()));
            let eb = base.pack_bytes.get(diff_at).copied().unwrap_or(0);
            let gb = cur.pack_bytes.get(diff_at).copied().unwrap_or(0);
            return Err(ReproducibilityMismatch::ArchiveByteDrift {
                build_index,
                first_diff_offset: diff_at,
                expected_byte: eb,
                got_byte: gb,
            });
        }
    }

    Ok(ReproducibilityReport {
        pack_sha256: base.manifest.pack_sha256,
        target_sm: base.manifest.target_sm,
        compiler_id: base.manifest.compiler_id,
        entry_count: base.manifest.entries.len(),
        verified_builds: captures.len(),
    })
}

/// Three-tier shader pack trust slots (`Recovery`, `Stable`, `Candidate`) for one SM target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SmPackSlots {
    pub sm: ShaderSmArch,
    pub recovery: Option<ShaderPackManifest>,
    pub stable: Option<ShaderPackManifest>,
    pub candidate: Option<ShaderPackManifest>,
    pub active_slot: ActivePackSlot,
}

impl SmPackSlots {
    /// Creates empty slots for `sm`.
    pub const fn new(sm: ShaderSmArch) -> Self {
        Self {
            sm,
            recovery: None,
            stable: None,
            candidate: None,
            active_slot: ActivePackSlot::Empty,
        }
    }

    /// Returns the currently active manifest for `sm`, or `None` when unpopulated.
    pub fn active_manifest(&self) -> Option<&ShaderPackManifest> {
        match self.active_slot {
            ActivePackSlot::Empty => None,
            ActivePackSlot::Recovery => self.recovery.as_ref(),
            ActivePackSlot::Stable => self.stable.as_ref(),
            ActivePackSlot::Candidate => self.candidate.as_ref(),
        }
    }
}

/// Persistent multi-SM (`sm_75`, `sm_86`, `sm_89`) shader pack provenance and rollback ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderPackStore {
    pub generation: u64,
    pub pinned_compiler_id: u64,
    pub promotions: u64,
    pub rollbacks: u64,
    pub slots: [SmPackSlots; 3],
}

impl ShaderPackStore {
    /// Creates an initialized empty multi-SM store optionally pinned to `pinned_compiler_id`.
    pub const fn new(pinned_compiler_id: u64) -> Self {
        Self {
            generation: 0,
            pinned_compiler_id,
            promotions: 0,
            rollbacks: 0,
            slots: [
                SmPackSlots::new(ShaderSmArch::Sm75),
                SmPackSlots::new(ShaderSmArch::Sm86),
                SmPackSlots::new(ShaderSmArch::Sm89),
            ],
        }
    }

    /// Returns an immutable view of the compatibility slots for `sm`.
    pub const fn slot(&self, sm: ShaderSmArch) -> &SmPackSlots {
        &self.slots[sm.matrix_index()]
    }

    /// Returns a mutable reference to the compatibility slots for `sm`.
    pub fn slot_mut(&mut self, sm: ShaderSmArch) -> &mut SmPackSlots {
        &mut self.slots[sm.matrix_index()]
    }

    /// Returns the total count of shader provenance entries across all stored SM slots.
    pub fn total_provenance_entries(&self) -> usize {
        self.slots
            .iter()
            .map(|slot| {
                slot.recovery.as_ref().map_or(0, |m| m.entries.len())
                    + slot.stable.as_ref().map_or(0, |m| m.entries.len())
                    + slot.candidate.as_ref().map_or(0, |m| m.entries.len())
            })
            .sum()
    }

    /// Formats deterministic store telemetry and multi-SM matrix status into `out` without
    /// intermediate heap allocations once `out` has capacity.
    pub fn write_status_json(
        &self,
        active_bank: Option<usize>,
        unreadable_banks: usize,
        corrupt_banks: usize,
        store_unavailable: Option<&str>,
        warnings: &[String],
        out: &mut String,
    ) {
        out.clear();
        let _ = write!(
            out,
            "{{\"magic\":\"CRNSHD01\",\"version\":{},\"generation\":{},\"pinned_compiler_id\":\"{:#018x}\",\"promotions\":{},\"rollbacks\":{},\"total_provenance_entries\":{},\"active_bank\":",
            SHADER_STORE_VERSION,
            self.generation,
            self.pinned_compiler_id,
            self.promotions,
            self.rollbacks,
            self.total_provenance_entries(),
        );
        match active_bank {
            Some(bank) => {
                let _ = write!(out, "{bank}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"unreadable_banks\":{unreadable_banks},\"corrupt_banks\":{corrupt_banks},\"store_unavailable\":",
        );
        match store_unavailable {
            Some(msg) => {
                out.push('"');
                json_escape_into(msg, out);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"warnings\":[");
        for (i, warn) in warnings.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            json_escape_into(warn, out);
            out.push('"');
        }
        out.push_str("],\"matrix\":[");
        for (i, slot) in self.slots.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"sm\":{},\"arch\":\"{}\",\"active_slot\":\"{}\",\"recovery\":",
                slot.sm.as_u32(),
                slot.sm.name(),
                slot.active_slot.as_str(),
            );
            write_manifest_summary_json(slot.recovery.as_ref(), out);
            out.push_str(",\"stable\":");
            write_manifest_summary_json(slot.stable.as_ref(), out);
            out.push_str(",\"candidate\":");
            write_manifest_summary_json(slot.candidate.as_ref(), out);
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Formats deterministic store telemetry and multi-SM matrix status as compact JSON.
    pub fn to_status_json(
        &self,
        active_bank: Option<usize>,
        unreadable_banks: usize,
        corrupt_banks: usize,
        store_unavailable: Option<&str>,
        warnings: &[String],
    ) -> String {
        let mut out = String::with_capacity(1024);
        self.write_status_json(
            active_bank,
            unreadable_banks,
            corrupt_banks,
            store_unavailable,
            warnings,
            &mut out,
        );
        out
    }

    /// Encodes the store into a caller-supplied `CRNSHD01` byte buffer with zero heap allocations
    /// once `out` has sufficient capacity.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), String> {
        self.encode_with_generation_into(self.generation, out)
    }

    fn encode_with_generation_into(
        &self,
        generation: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let total_len = store_encoded_len(self)?;
        if total_len > MAX_SHADER_STORE_BYTES {
            return Err(format!(
                "encoded shader pack store ({total_len} B) exceeds {MAX_SHADER_STORE_BYTES} B limit",
            ));
        }
        for slot in &self.slots {
            for opt in [&slot.recovery, &slot.stable, &slot.candidate] {
                if let Some(man) = opt.as_ref() {
                    man.validate_invariants().map_err(|e| format!("{e}"))?;
                }
            }
        }
        out.clear();
        out.reserve(total_len);
        out.extend_from_slice(SHADER_STORE_MAGIC);
        out.extend_from_slice(&SHADER_STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&generation.to_le_bytes());
        out.extend_from_slice(&self.pinned_compiler_id.to_le_bytes());
        out.extend_from_slice(&self.promotions.to_le_bytes());
        out.extend_from_slice(&self.rollbacks.to_le_bytes());
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        for slot in &self.slots {
            out.extend_from_slice(&slot.sm.as_u32().to_le_bytes());
            out.push(slot.active_slot as u8);
            encode_opt_manifest(out, slot.recovery.as_ref());
            encode_opt_manifest(out, slot.stable.as_ref());
            encode_opt_manifest(out, slot.candidate.as_ref());
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes the store into a CRC32-authenticated `CRNSHD01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes and authenticates a `CRNSHD01` envelope into zero-copy borrowed views without
    /// heap allocations.
    pub fn decode_ref(raw: &[u8]) -> Result<ShaderPackStoreRef<'_>, String> {
        decode_store_ref_inner(raw)
    }

    /// Decodes and authenticates a `CRNSHD01` binary envelope directly into `self`, reusing
    /// existing `Vec` and `String` capacities across calls. Leaves `self` unchanged on error.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), String> {
        let view = Self::decode_ref(raw)?;
        self.generation = view.generation;
        self.pinned_compiler_id = view.pinned_compiler_id;
        self.promotions = view.promotions;
        self.rollbacks = view.rollbacks;
        for (dst, src) in self.slots.iter_mut().zip(view.slots.iter()) {
            dst.sm = src.sm;
            dst.active_slot = src.active_slot;
            assign_opt_manifest(&mut dst.recovery, src.recovery);
            assign_opt_manifest(&mut dst.stable, src.stable);
            assign_opt_manifest(&mut dst.candidate, src.candidate);
        }
        Ok(())
    }

    /// Decodes and authenticates a `CRNSHD01` binary envelope (magic, version, CRC32, and SM matrix).
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
        let view = Self::decode_ref(raw)?;
        Ok(view.to_owned_store())
    }
}

/// Zero-copy borrowed view of one provenance entry decoded from `CRNSHD01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderProvenanceEntryRef<'a> {
    pub wgsl_sha256: [u8; 32],
    pub naga_ir_sha256: [u8; 32],
    pub source_hash: u64,
    pub overrides_hash: u64,
    pub sass_sha256: [u8; 32],
    pub stage: ShaderStage,
    pub entry_point: &'a str,
    pub entry_hash: u64,
}

impl ShaderProvenanceEntryRef<'_> {
    /// Returns the `CRNP` v2 stage key matching this provenance record.
    pub const fn stage_key(&self) -> CrnpStageKey {
        CrnpStageKey {
            source_hash: self.source_hash,
            overrides_hash: self.overrides_hash,
            entry_hash: self.entry_hash,
        }
    }

    fn matches_owned(&self, owned: &ShaderProvenanceEntry) -> bool {
        self.wgsl_sha256 == owned.wgsl_sha256
            && self.naga_ir_sha256 == owned.naga_ir_sha256
            && self.source_hash == owned.source_hash
            && self.overrides_hash == owned.overrides_hash
            && self.sass_sha256 == owned.sass_sha256
            && self.stage == owned.stage
            && self.entry_point == owned.entry_point
            && self.entry_hash == owned.entry_hash
    }
}

/// Zero-copy borrowed view of one manifest decoded from `CRNSHD01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderPackManifestRef<'a> {
    pub pack_sha256: [u8; 32],
    pub target_sm: ShaderSmArch,
    pub compiler_id: u64,
    pub toolchain_sha256: [u8; 32],
    pub format_version: u32,
    pub entry_count: u32,
    pub offline_linux_free: bool,
    entries_bytes: &'a [u8],
}

impl<'a> ShaderPackManifestRef<'a> {
    /// Returns the number of shader provenance entries in this manifest.
    pub const fn entry_count(&self) -> usize {
        self.entry_count as usize
    }

    /// Iterates provenance entries sequentially without heap allocations.
    pub fn entries(&self) -> impl Iterator<Item = ShaderProvenanceEntryRef<'a>> + '_ {
        ManifestEntriesIter {
            cur: StoreCursor::new(self.entries_bytes),
            remaining: self.entry_count as usize,
        }
    }

    /// Looks up an entry matching `key` without allocating.
    pub fn find_entry(&self, key: CrnpStageKey) -> Option<ShaderProvenanceEntryRef<'a>> {
        self.entries().find(|e| e.stage_key() == key)
    }

    /// Cryptographically verifies this borrowed manifest against raw `CRNP` v2 archive bytes
    /// without heap allocations on valid packs.
    pub fn verify_against_archive(&self, pack_bytes: &[u8]) -> Result<(), ShaderPackStoreError> {
        verify_pack_archive_header_and_entries(
            &self.pack_sha256,
            self.target_sm,
            self.compiler_id,
            self.format_version,
            self.entry_count as usize,
            self.entries().map(|entry| {
                (
                    entry.stage_key(),
                    entry.stage,
                    entry.entry_point,
                    entry.source_hash,
                    entry.sass_sha256,
                )
            }),
            pack_bytes,
        )
    }

    /// Converts this borrowed manifest into an owned [`ShaderPackManifest`].
    pub fn to_owned_manifest(&self) -> ShaderPackManifest {
        let mut entries = Vec::with_capacity(self.entry_count as usize);
        for entry in self.entries() {
            entries.push(ShaderProvenanceEntry {
                wgsl_sha256: entry.wgsl_sha256,
                naga_ir_sha256: entry.naga_ir_sha256,
                source_hash: entry.source_hash,
                overrides_hash: entry.overrides_hash,
                sass_sha256: entry.sass_sha256,
                stage: entry.stage,
                entry_point: String::from(entry.entry_point),
                entry_hash: entry.entry_hash,
            });
        }
        ShaderPackManifest {
            pack_sha256: self.pack_sha256,
            target_sm: self.target_sm,
            compiler_id: self.compiler_id,
            toolchain_sha256: self.toolchain_sha256,
            format_version: self.format_version,
            entry_count: self.entry_count,
            offline_linux_free: self.offline_linux_free,
            entries,
        }
    }

    fn matches_owned(&self, owned: &ShaderPackManifest) -> bool {
        if self.pack_sha256 != owned.pack_sha256
            || self.target_sm != owned.target_sm
            || self.compiler_id != owned.compiler_id
            || self.toolchain_sha256 != owned.toolchain_sha256
            || self.format_version != owned.format_version
            || self.entry_count != owned.entry_count
            || self.offline_linux_free != owned.offline_linux_free
            || self.entries().count() != owned.entries.len()
        {
            return false;
        }
        self.entries()
            .zip(owned.entries.iter())
            .all(|(r, o)| r.matches_owned(o))
    }
}

struct ManifestEntriesIter<'a> {
    cur: StoreCursor<'a>,
    remaining: usize,
}

impl<'a> Iterator for ManifestEntriesIter<'a> {
    type Item = ShaderProvenanceEntryRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        read_entry_ref_unchecked(&mut self.cur)
    }
}

/// Zero-copy borrowed compatibility slots for one SM target decoded from `CRNSHD01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmPackSlotsRef<'a> {
    pub sm: ShaderSmArch,
    pub recovery: Option<ShaderPackManifestRef<'a>>,
    pub stable: Option<ShaderPackManifestRef<'a>>,
    pub candidate: Option<ShaderPackManifestRef<'a>>,
    pub active_slot: ActivePackSlot,
}

impl<'a> SmPackSlotsRef<'a> {
    /// Returns the currently active borrowed manifest for `sm`, if populated.
    pub const fn active_manifest(&self) -> Option<ShaderPackManifestRef<'a>> {
        match self.active_slot {
            ActivePackSlot::Empty => None,
            ActivePackSlot::Recovery => self.recovery,
            ActivePackSlot::Stable => self.stable,
            ActivePackSlot::Candidate => self.candidate,
        }
    }

    fn matches_owned(&self, owned: &SmPackSlots) -> bool {
        self.sm == owned.sm
            && self.active_slot == owned.active_slot
            && match_opt_manifest(self.recovery, owned.recovery.as_ref())
            && match_opt_manifest(self.stable, owned.stable.as_ref())
            && match_opt_manifest(self.candidate, owned.candidate.as_ref())
    }
}

/// Zero-copy borrowed multi-SM store view decoded from `CRNSHD01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderPackStoreRef<'a> {
    pub generation: u64,
    pub pinned_compiler_id: u64,
    pub promotions: u64,
    pub rollbacks: u64,
    pub slots: [SmPackSlotsRef<'a>; 3],
}

impl<'a> ShaderPackStoreRef<'a> {
    /// Returns an immutable borrowed view of the compatibility slots for `sm`.
    pub const fn slot(&self, sm: ShaderSmArch) -> &SmPackSlotsRef<'a> {
        &self.slots[sm.matrix_index()]
    }

    /// Converts this borrowed store view into an owned [`ShaderPackStore`].
    pub fn to_owned_store(&self) -> ShaderPackStore {
        let map_slot = |s: &SmPackSlotsRef<'a>| SmPackSlots {
            sm: s.sm,
            recovery: s.recovery.map(|m| m.to_owned_manifest()),
            stable: s.stable.map(|m| m.to_owned_manifest()),
            candidate: s.candidate.map(|m| m.to_owned_manifest()),
            active_slot: s.active_slot,
        };
        ShaderPackStore {
            generation: self.generation,
            pinned_compiler_id: self.pinned_compiler_id,
            promotions: self.promotions,
            rollbacks: self.rollbacks,
            slots: [
                map_slot(&self.slots[0]),
                map_slot(&self.slots[1]),
                map_slot(&self.slots[2]),
            ],
        }
    }

    fn matches_store(&self, expected: &ShaderPackStore, expected_generation: u64) -> bool {
        self.generation == expected_generation
            && self.pinned_compiler_id == expected.pinned_compiler_id
            && self.promotions == expected.promotions
            && self.rollbacks == expected.rollbacks
            && self
                .slots
                .iter()
                .zip(expected.slots.iter())
                .all(|(r, o)| r.matches_owned(o))
    }
}

fn match_opt_manifest(r: Option<ShaderPackManifestRef<'_>>, o: Option<&ShaderPackManifest>) -> bool {
    match (r, o) {
        (None, None) => true,
        (Some(rv), Some(ov)) => rv.matches_owned(ov),
        _ => false,
    }
}

fn assign_opt_manifest(dst: &mut Option<ShaderPackManifest>, src: Option<ShaderPackManifestRef<'_>>) {
    let Some(src_man) = src else {
        *dst = None;
        return;
    };
    let Some(existing) = dst.as_mut() else {
        *dst = Some(src_man.to_owned_manifest());
        return;
    };
    existing.pack_sha256 = src_man.pack_sha256;
    existing.target_sm = src_man.target_sm;
    existing.compiler_id = src_man.compiler_id;
    existing.toolchain_sha256 = src_man.toolchain_sha256;
    existing.format_version = src_man.format_version;
    existing.entry_count = src_man.entry_count;
    existing.offline_linux_free = src_man.offline_linux_free;
    let count = src_man.entry_count as usize;
    let existing_len = existing.entries.len();
    for (reuse_idx, entry) in src_man.entries().enumerate() {
        if reuse_idx < existing_len {
            let slot = &mut existing.entries[reuse_idx];
            slot.wgsl_sha256 = entry.wgsl_sha256;
            slot.naga_ir_sha256 = entry.naga_ir_sha256;
            slot.source_hash = entry.source_hash;
            slot.overrides_hash = entry.overrides_hash;
            slot.sass_sha256 = entry.sass_sha256;
            slot.stage = entry.stage;
            slot.entry_point.clear();
            slot.entry_point.push_str(entry.entry_point);
            slot.entry_hash = entry.entry_hash;
        } else {
            existing.entries.push(ShaderProvenanceEntry {
                wgsl_sha256: entry.wgsl_sha256,
                naga_ir_sha256: entry.naga_ir_sha256,
                source_hash: entry.source_hash,
                overrides_hash: entry.overrides_hash,
                sass_sha256: entry.sass_sha256,
                stage: entry.stage,
                entry_point: String::from(entry.entry_point),
                entry_hash: entry.entry_hash,
            });
        }
    }
    existing.entries.truncate(count);
}

fn manifest_encoded_len(m: &ShaderPackManifest) -> usize {
    let entries_bytes: usize = m
        .entries
        .iter()
        .map(|e| 32 + 32 + 8 + 8 + 32 + 1 + 2 + e.entry_point.len() + 8)
        .sum();
    1 + 32 + 4 + 8 + 32 + 4 + 4 + 1 + entries_bytes
}

fn store_encoded_len(store: &ShaderPackStore) -> Result<usize, String> {
    let mut total = 8usize + 4 + 8 + 8 + 8 + 8 + 4 + 4;
    for slot in &store.slots {
        total += 4 + 1;
        for opt in [&slot.recovery, &slot.stable, &slot.candidate] {
            total = total
                .checked_add(opt.as_ref().map_or(1, manifest_encoded_len))
                .ok_or_else(|| String::from("shader store size overflow"))?;
        }
    }
    Ok(total)
}

fn write_hex_32_into(bytes: &[u8; 32], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
    }
    if let Ok(hex) = core::str::from_utf8(&buf) {
        out.push_str(hex);
    }
}

fn write_manifest_summary_json(m: Option<&ShaderPackManifest>, out: &mut String) {
    let Some(man) = m else {
        out.push_str("null");
        return;
    };
    out.push_str("{\"pack_sha256\":\"");
    write_hex_32_into(&man.pack_sha256, out);
    out.push_str("\",\"toolchain_sha256\":\"");
    write_hex_32_into(&man.toolchain_sha256, out);
    let _ = write!(
        out,
        "\",\"compiler_id\":\"{:#018x}\",\"format_version\":{},\"entries\":{},\"offline_linux_free\":{}}}",
        man.compiler_id, man.format_version, man.entry_count, man.offline_linux_free,
    );
}

fn encode_opt_manifest(out: &mut Vec<u8>, m: Option<&ShaderPackManifest>) {
    let Some(man) = m else {
        out.push(0);
        return;
    };
    out.push(1);
    out.extend_from_slice(&man.pack_sha256);
    out.extend_from_slice(&man.target_sm.as_u32().to_le_bytes());
    out.extend_from_slice(&man.compiler_id.to_le_bytes());
    out.extend_from_slice(&man.toolchain_sha256);
    out.extend_from_slice(&man.format_version.to_le_bytes());
    out.extend_from_slice(&man.entry_count.to_le_bytes());
    out.push(u8::from(man.offline_linux_free));
    for entry in &man.entries {
        out.extend_from_slice(&entry.wgsl_sha256);
        out.extend_from_slice(&entry.naga_ir_sha256);
        out.extend_from_slice(&entry.source_hash.to_le_bytes());
        out.extend_from_slice(&entry.overrides_hash.to_le_bytes());
        out.extend_from_slice(&entry.sass_sha256);
        out.push(mesa_stage_for(entry.stage) as u8);
        out.extend_from_slice(&(entry.entry_point.len() as u16).to_le_bytes());
        out.extend_from_slice(entry.entry_point.as_bytes());
        out.extend_from_slice(&entry.entry_hash.to_le_bytes());
    }
}

fn read_stage_u8(byte: u8) -> Result<ShaderStage, String> {
    match byte as u32 {
        MESA_STAGE_VERTEX => Ok(ShaderStage::Vertex),
        MESA_STAGE_FRAGMENT => Ok(ShaderStage::Fragment),
        MESA_STAGE_COMPUTE => Ok(ShaderStage::Compute),
        other => Err(format!("invalid shader stage byte {other}")),
    }
}

fn read_entry_ref_unchecked<'a>(cur: &mut StoreCursor<'a>) -> Option<ShaderProvenanceEntryRef<'a>> {
    let wgsl_sha256 = cur.hash32().ok()?;
    let naga_ir_sha256 = cur.hash32().ok()?;
    let source_hash = cur.u64().ok()?;
    let overrides_hash = cur.u64().ok()?;
    let sass_sha256 = cur.hash32().ok()?;
    let stage = read_stage_u8(cur.u8().ok()?).ok()?;
    let entry_point = cur.str_slice(MAX_ENTRY_POINT_LEN).ok()?;
    let entry_hash = cur.u64().ok()?;
    Some(ShaderProvenanceEntryRef {
        wgsl_sha256,
        naga_ir_sha256,
        source_hash,
        overrides_hash,
        sass_sha256,
        stage,
        entry_point,
        entry_hash,
    })
}

fn read_stage_key_at(buf: &[u8], record_off: usize) -> CrnpStageKey {
    let source_hash = u64::from_le_bytes(buf[record_off + 64..record_off + 72].try_into().unwrap());
    let overrides_hash =
        u64::from_le_bytes(buf[record_off + 72..record_off + 80].try_into().unwrap());
    let name_len =
        usize::from(u16::from_le_bytes(buf[record_off + 113..record_off + 115].try_into().unwrap()));
    let eh_off = record_off + 115 + name_len;
    let entry_hash = u64::from_le_bytes(buf[eh_off..eh_off + 8].try_into().unwrap());
    CrnpStageKey {
        source_hash,
        overrides_hash,
        entry_hash,
    }
}

fn check_unique_keys_ref(
    buf: &[u8],
    offsets: &[u32],
    new_key: CrnpStageKey,
    new_entry_point: &str,
) -> Result<(), String> {
    if offsets
        .iter()
        .any(|&off| read_stage_key_at(buf, off as usize) == new_key)
    {
        return Err(format!(
            "{}",
            ShaderPackStoreError::InvalidManifest(format!(
                "duplicate CRNP stage key for '{new_entry_point}'"
            ))
        ));
    }
    Ok(())
}

fn validate_manifest_ref_coherence(
    sm: ShaderSmArch,
    pinned_compiler_id: u64,
    active_slot: ActivePackSlot,
    recovery: Option<ShaderPackManifestRef<'_>>,
    stable: Option<ShaderPackManifestRef<'_>>,
    candidate: Option<ShaderPackManifestRef<'_>>,
) -> Result<(), ShaderPackStoreError> {
    let check = |m: ShaderPackManifestRef<'_>| -> Result<(), ShaderPackStoreError> {
        if m.target_sm != sm {
            return Err(ShaderPackStoreError::SmMismatch {
                expected: sm.as_u32(),
                got: m.target_sm.as_u32(),
            });
        }
        if pinned_compiler_id != 0 && m.compiler_id != pinned_compiler_id {
            return Err(ShaderPackStoreError::CompilerIdMismatch {
                expected: pinned_compiler_id,
                got: m.compiler_id,
            });
        }
        Ok(())
    };
    if let Some(m) = recovery {
        check(m)?;
    }
    if let Some(m) = stable {
        check(m)?;
    }
    if let Some(m) = candidate {
        check(m)?;
    }
    let active_ok = match active_slot {
        ActivePackSlot::Empty => true,
        ActivePackSlot::Recovery => recovery.is_some(),
        ActivePackSlot::Stable => stable.is_some(),
        ActivePackSlot::Candidate => candidate.is_some(),
    };
    if !active_ok {
        return Err(ShaderPackStoreError::InvalidManifest(format!(
            "active_slot '{}' points to absent manifest for {}",
            active_slot.as_str(),
            sm.name()
        )));
    }
    Ok(())
}

#[inline(never)]
fn check_unique_keys_ref_large(
    entries_slice: &[u8],
    offsets: &mut [u32; MAX_MANIFEST_ENTRIES],
    entry_starts_count: usize,
) -> Result<(), String> {
    let mut hash_table = [0u16; 512];
    let mut cur = StoreCursor::new(entries_slice);
    for i in 0..entry_starts_count {
        let rel_start = cur.pos;
        let _ = cur.hash32()?;
        let _ = cur.hash32()?;
        let source_hash = cur.u64()?;
        let overrides_hash = cur.u64()?;
        let _ = cur.hash32()?;
        let _ = cur.u8()?;
        let entry_point = cur.str_slice(MAX_ENTRY_POINT_LEN)?;
        let entry_hash = cur.u64()?;
        offsets[i] = rel_start as u32;
        let key = CrnpStageKey {
            source_hash,
            overrides_hash,
            entry_hash,
        };
        let mut slot_idx = stage_key_hash(key) & 511;
        loop {
            let existing = hash_table[slot_idx];
            if existing == 0 {
                hash_table[slot_idx] = (i + 1) as u16;
                break;
            }
            let prev_off = offsets[usize::from(existing - 1)] as usize;
            if read_stage_key_at(entries_slice, prev_off) == key {
                return Err(format!(
                    "{}",
                    ShaderPackStoreError::InvalidManifest(format!(
                        "duplicate CRNP stage key for '{entry_point}'"
                    ))
                ));
            }
            slot_idx = (slot_idx + 1) & 511;
        }
    }
    Ok(())
}

fn decode_opt_manifest_ref<'a>(
    cur: &mut StoreCursor<'a>,
) -> Result<Option<ShaderPackManifestRef<'a>>, String> {
    match cur.u8()? {
        0 => Ok(None),
        1 => {
            let pack_sha256 = cur.hash32()?;
            let target_sm = ShaderSmArch::from_u32(cur.u32()?).map_err(|e| format!("{e}"))?;
            let compiler_id = cur.u64()?;
            let toolchain_sha256 = cur.hash32()?;
            let format_version = cur.u32()?;
            let entry_count = cur.u32()?;
            let count = entry_count as usize;
            if count == 0 || count > MAX_MANIFEST_ENTRIES {
                return Err(format!("manifest entry count {count} out of range"));
            }
            let offline_linux_free = cur.bool()?;
            if format_version != 2 {
                return Err(format!(
                    "{}",
                    ShaderPackStoreError::InvalidFormatVersion {
                        expected: 2,
                        got: format_version,
                    }
                ));
            }
            if compiler_id == 0 {
                return Err(format!("{}", ShaderPackStoreError::CompilerIdUnpinnedOrZero));
            }
            if !offline_linux_free {
                return Err(format!("{}", ShaderPackStoreError::LinuxDependencyPresent));
            }

            let entries_start = cur.pos;
            let mut small_offsets = [0u32; 24];

            for i in 0..count {
                let rel_start = cur.pos - entries_start;
                let _wgsl = cur.hash32()?;
                let _naga = cur.hash32()?;
                let source_hash = cur.u64()?;
                let overrides_hash = cur.u64()?;
                let _sass = cur.hash32()?;
                let _stage = read_stage_u8(cur.u8()?)?;
                let entry_point = cur.str_slice(MAX_ENTRY_POINT_LEN)?;
                let entry_hash = cur.u64()?;

                validate_entry_identifier(entry_point).map_err(|e| {
                    format!("{}", ShaderPackStoreError::InvalidManifest(format!("{e}")))
                })?;
                if entry_hash != fnv1a64(entry_point.as_bytes()) {
                    return Err(format!(
                        "{}",
                        ShaderPackStoreError::InvalidManifest(format!(
                            "entry_hash mismatch for '{entry_point}'"
                        ))
                    ));
                }
                if count <= 24 {
                    let key = CrnpStageKey {
                        source_hash,
                        overrides_hash,
                        entry_hash,
                    };
                    check_unique_keys_ref(
                        &cur.buf[entries_start..],
                        &small_offsets[..i],
                        key,
                        entry_point,
                    )?;
                    small_offsets[i] = rel_start as u32;
                }
            }
            let entries_bytes = &cur.buf[entries_start..cur.pos];
            if count > 24 {
                let mut large_offsets = [0u32; MAX_MANIFEST_ENTRIES];
                check_unique_keys_ref_large(entries_bytes, &mut large_offsets, count)?;
            }
            Ok(Some(ShaderPackManifestRef {
                pack_sha256,
                target_sm,
                compiler_id,
                toolchain_sha256,
                format_version,
                entry_count,
                offline_linux_free,
                entries_bytes,
            }))
        }
        other => Err(format!("invalid optional manifest tag {other}")),
    }
}

fn decode_store_ref_inner(raw: &[u8]) -> Result<ShaderPackStoreRef<'_>, String> {
    const MIN_STORE_BYTES: usize = 8 + 4 + 8 + 8 + 8 + 8 + 4 + 4;
    if raw.len() < MIN_STORE_BYTES || raw.len() > MAX_SHADER_STORE_BYTES {
        return Err(String::from("shader store blob length out of bounds"));
    }
    let body = &raw[..raw.len() - 4];
    let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
    if crc32_ieee(body) != expected_crc {
        return Err(String::from("shader store CRC32 mismatch"));
    }
    let mut cur = StoreCursor::new(body);
    if cur.take(8)? != SHADER_STORE_MAGIC {
        return Err(String::from("shader store magic mismatch"));
    }
    let version = cur.u32()?;
    if version != SHADER_STORE_VERSION {
        return Err(format!("unsupported shader store version {version}"));
    }
    let generation = cur.u64()?;
    let pinned_compiler_id = cur.u64()?;
    let promotions = cur.u64()?;
    let rollbacks = cur.u64()?;
    let slot_count = cur.u32()? as usize;
    if slot_count != 3 {
        return Err(format!("expected 3 SM matrix slots, got {slot_count}"));
    }

    let empty_slot = |sm| SmPackSlotsRef {
        sm,
        recovery: None,
        stable: None,
        candidate: None,
        active_slot: ActivePackSlot::Empty,
    };
    let mut slots = [
        empty_slot(ShaderSmArch::Sm75),
        empty_slot(ShaderSmArch::Sm86),
        empty_slot(ShaderSmArch::Sm89),
    ];
    let mut seen = [false; 3];
    for _ in 0..slot_count {
        let sm_raw = cur.u32()?;
        let sm = ShaderSmArch::from_u32(sm_raw).map_err(|e| format!("{e}"))?;
        let idx = sm.matrix_index();
        if seen[idx] {
            return Err(format!("duplicate SM matrix slot {}", sm.name()));
        }
        seen[idx] = true;
        let active_slot = ActivePackSlot::from_u8(cur.u8()?)
            .ok_or_else(|| String::from("invalid ActivePackSlot discriminant"))?;
        let recovery = decode_opt_manifest_ref(&mut cur)?;
        let stable = decode_opt_manifest_ref(&mut cur)?;
        let candidate = decode_opt_manifest_ref(&mut cur)?;
        validate_manifest_ref_coherence(
            sm,
            pinned_compiler_id,
            active_slot,
            recovery,
            stable,
            candidate,
        )
        .map_err(|e| format!("{e}"))?;
        slots[idx] = SmPackSlotsRef {
            sm,
            recovery,
            stable,
            candidate,
            active_slot,
        };
    }
    if cur.remaining() != 0 {
        return Err(String::from("trailing bytes in shader store envelope"));
    }
    Ok(ShaderPackStoreRef {
        generation,
        pinned_compiler_id,
        promotions,
        rollbacks,
        slots,
    })
}

struct StoreCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> StoreCursor<'a> {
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
            .ok_or_else(|| String::from("truncated shader pack store"))?;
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
            _ => Err(String::from("invalid boolean byte in shader store")),
        }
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

    fn str_slice(&mut self, max_len: usize) -> Result<&'a str, String> {
        let len = usize::from(u16::from_le_bytes(self.take(2)?.try_into().unwrap()));
        if len > max_len {
            return Err(format!("shader store string len {len} > {max_len}"));
        }
        let bytes = self.take(len)?;
        core::str::from_utf8(bytes).map_err(|_| String::from("non-UTF-8 string in shader store"))
    }
}

/// Abstract ESP storage backend for crash-safe two-bank persistence of [`ShaderPackStore`].
pub trait ShaderStoreIo {
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String>;
    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String>;
}

/// Outcome of restoring [`ShaderPackStore`] across both ESP banks at boot.
#[derive(Clone, Debug)]
pub struct RestoredShaderStore {
    pub store: ShaderPackStore,
    pub active_bank: Option<usize>,
    pub unreadable_banks: usize,
    pub corrupt_banks: usize,
    pub warnings: Vec<String>,
}

impl RestoredShaderStore {
    /// Returns `true` when boot recovery must suspend store mutations fail-closed:
    /// - Any bank suffered an unresolved read I/O error.
    /// - Zero valid banks survived while at least one bank existed and failed validation.
    pub const fn should_suspend_store(&self) -> bool {
        self.unreadable_banks > 0 || (self.active_bank.is_none() && self.corrupt_banks > 0)
    }
}

/// Loads `/esp/CRANSHD0.DAT` and `/esp/CRANSHD1.DAT`, verifies `CRNSHD01` headers, CRC32s, and
/// manifest coherence, and returns the highest-generation valid bank (automatically surviving a
/// single torn-write or corrupt bank).
pub fn restore_store_from<IO: ShaderStoreIo>(
    io: &IO,
    fallback_compiler_id: u64,
) -> RestoredShaderStore {
    let mut best: Option<(usize, ShaderPackStore)> = None;
    let mut unreadable_banks = 0usize;
    let mut corrupt_banks = 0usize;
    let mut warnings = Vec::new();
    for (bank, path) in SHADER_STORE_BANKS.iter().enumerate() {
        match io.read_bank(path) {
            Ok(Some(raw)) => match ShaderPackStore::decode(&raw) {
                Ok(store) => {
                    if fallback_compiler_id != 0
                        && store.pinned_compiler_id != 0
                        && store.pinned_compiler_id != fallback_compiler_id
                    {
                        corrupt_banks += 1;
                        warnings.push(format!(
                            "bank {bank} ({path}) compiler_id {:#018x} != pinned {:#018x}",
                            store.pinned_compiler_id, fallback_compiler_id
                        ));
                        continue;
                    }
                    let take = match &best {
                        None => true,
                        Some((_, cur)) => store.generation > cur.generation,
                    };
                    if take {
                        best = Some((bank, store));
                    }
                }
                Err(err) => {
                    corrupt_banks += 1;
                    warnings.push(format!("bank {bank} ({path}) invalid: {err}"));
                }
            },
            Ok(None) => {}
            Err(err) => {
                unreadable_banks += 1;
                warnings.push(format!("bank {bank} ({path}) read failed: {err}"));
            }
        }
    }
    match best {
        Some((bank, store)) => RestoredShaderStore {
            store,
            active_bank: Some(bank),
            unreadable_banks,
            corrupt_banks,
            warnings,
        },
        None => RestoredShaderStore {
            store: ShaderPackStore::new(fallback_compiler_id),
            active_bank: None,
            unreadable_banks,
            corrupt_banks,
            warnings,
        },
    }
}

struct WriteAttempt<'a> {
    target_bank: usize,
    active_bank: Option<usize>,
    expected_prev_gen: u64,
    expected_next_gen: u64,
    staged: &'a ShaderPackStore,
    encoded: &'a [u8],
    recover_if_committed: bool,
}

fn reconcile_after_write<IO: ShaderStoreIo>(
    io: &IO,
    attempt: &WriteAttempt<'_>,
    cause: String,
) -> Result<(usize, u64), ShaderStorePersistError> {
    let target_bank = attempt.target_bank;
    let target_name = SHADER_STORE_BANKS[target_bank];
    let target_read = io.read_bank(target_name);
    if let Ok(Some(bytes)) = &target_read
        && let Ok(parsed) = ShaderPackStore::decode_ref(bytes)
    {
        if attempt.recover_if_committed
            && bytes.as_slice() == attempt.encoded
            && parsed.matches_store(attempt.staged, attempt.expected_next_gen)
        {
            return Ok((target_bank, attempt.expected_next_gen));
        }
        if parsed.generation > attempt.expected_prev_gen {
            return Err(ShaderStorePersistError::Ambiguous(format!(
                "{cause}; destination bank {target_bank} holds unconfirmed generation {}",
                parsed.generation
            )));
        }
    }

    let target_not_committed = match target_read {
        Ok(None) => true,
        Ok(Some(bytes)) => match ShaderPackStore::decode_ref(&bytes) {
            Err(_) => true,
            Ok(parsed) => parsed.generation <= attempt.expected_prev_gen,
        },
        Err(_) => false,
    };
    if !target_not_committed {
        return Err(ShaderStorePersistError::Ambiguous(format!(
            "{cause}; reconciliation could not verify target bank {target_bank}"
        )));
    }

    match attempt.active_bank {
        Some(prev_bank) => {
            let prev_name = SHADER_STORE_BANKS[prev_bank];
            match io.read_bank(prev_name) {
                Ok(Some(bytes)) => match ShaderPackStore::decode_ref(&bytes) {
                    Ok(parsed) if parsed.generation == attempt.expected_prev_gen => {
                        Err(ShaderStorePersistError::AbortedClean(cause))
                    }
                    Ok(parsed) => Err(ShaderStorePersistError::Ambiguous(format!(
                        "{cause}; prior bank {prev_bank} generation {} != expected {}",
                        parsed.generation, attempt.expected_prev_gen
                    ))),
                    Err(err) => Err(ShaderStorePersistError::Ambiguous(format!(
                        "{cause}; prior bank {prev_bank} invalid during reconciliation: {err}"
                    ))),
                },
                Ok(None) => Err(ShaderStorePersistError::Ambiguous(format!(
                    "{cause}; prior bank {prev_bank} missing during reconciliation"
                ))),
                Err(err) => Err(ShaderStorePersistError::Ambiguous(format!(
                    "{cause}; prior bank {prev_bank} unreadable during reconciliation: {err}"
                ))),
            }
        }
        None => {
            let other_bank = 1 - target_bank;
            match io.read_bank(SHADER_STORE_BANKS[other_bank]) {
                Ok(None) => Err(ShaderStorePersistError::AbortedClean(cause)),
                Ok(Some(bytes)) => match ShaderPackStore::decode_ref(&bytes) {
                    Err(_) => Err(ShaderStorePersistError::AbortedClean(cause)),
                    Ok(parsed) if parsed.generation <= attempt.expected_prev_gen => {
                        Err(ShaderStorePersistError::AbortedClean(cause))
                    }
                    Ok(parsed) => Err(ShaderStorePersistError::Ambiguous(format!(
                        "{cause}; sibling bank {other_bank} holds unexpected generation {}",
                        parsed.generation
                    ))),
                },
                Err(err) => Err(ShaderStorePersistError::Ambiguous(format!(
                    "{cause}; sibling bank {other_bank} unreadable during reconciliation: {err}"
                ))),
            }
        }
    }
}

/// Crash-safely commits `staged` to the inactive bank (`1 - active_bank`) with preflight checks,
/// durable write, mandatory byte-exact readback confirmation, and validated reconciliation.
pub fn commit_store_to<IO: ShaderStoreIo>(
    io: &IO,
    staged: &ShaderPackStore,
    expected_prev_gen: u64,
    active_bank: Option<usize>,
) -> Result<(usize, u64), ShaderStorePersistError> {
    let target_bank = match active_bank {
        Some(cur) => 1 - cur,
        None => 0,
    };
    let target_name = SHADER_STORE_BANKS[target_bank];
    match io.read_bank(target_name) {
        Ok(Some(existing)) => {
            if let Ok(parsed) = ShaderPackStore::decode_ref(&existing)
                && parsed.generation > expected_prev_gen
            {
                return Err(ShaderStorePersistError::AbortedClean(format!(
                    "destination bank {target_bank} holds newer generation {} > {}",
                    parsed.generation, expected_prev_gen
                )));
            }
        }
        Ok(None) => {}
        Err(err) => {
            return Err(ShaderStorePersistError::AbortedClean(format!(
                "destination bank {target_bank} preflight read failed: {err}"
            )));
        }
    }

    let next_gen = expected_prev_gen.checked_add(1).ok_or_else(|| {
        ShaderStorePersistError::AbortedClean(String::from("shader store generation overflow"))
    })?;
    let mut encoded = Vec::new();
    staged
        .encode_with_generation_into(next_gen, &mut encoded)
        .map_err(ShaderStorePersistError::AbortedClean)?;

    let mut attempt = WriteAttempt {
        target_bank,
        active_bank,
        expected_prev_gen,
        expected_next_gen: next_gen,
        staged,
        encoded: &encoded,
        recover_if_committed: true,
    };

    if let Err(write_err) = io.write_bank(target_name, &encoded) {
        return reconcile_after_write(
            io,
            &attempt,
            format!("write to {target_name} failed: {write_err}"),
        );
    }

    match io.read_bank(target_name) {
        Ok(Some(read_back)) if read_back == encoded => Ok((target_bank, next_gen)),
        Ok(Some(_)) => {
            attempt.recover_if_committed = false;
            reconcile_after_write(
                io,
                &attempt,
                format!("destination bank {target_name} readback mismatch"),
            )
        }
        Ok(None) => {
            attempt.recover_if_committed = false;
            reconcile_after_write(
                io,
                &attempt,
                format!("destination bank {target_name} missing on readback"),
            )
        }
        Err(read_err) => reconcile_after_write(
            io,
            &attempt,
            format!("destination bank {target_name} readback failed: {read_err}"),
        ),
    }
}

fn verify_pack_admission(
    store: &ShaderPackStore,
    expected_sm: ShaderSmArch,
    manifest: &ShaderPackManifest,
    pack_bytes: &[u8],
) -> Result<(), ShaderPackStoreError> {
    if manifest.target_sm != expected_sm {
        return Err(ShaderPackStoreError::SmMismatch {
            expected: expected_sm.as_u32(),
            got: manifest.target_sm.as_u32(),
        });
    }
    if store.pinned_compiler_id != 0 && manifest.compiler_id != store.pinned_compiler_id {
        return Err(ShaderPackStoreError::CompilerIdMismatch {
            expected: store.pinned_compiler_id,
            got: manifest.compiler_id,
        });
    }
    verify_pack_manifest_and_archive(manifest, pack_bytes)
}

fn commit_staged_store<IO: ShaderStoreIo>(
    io: &IO,
    store: &mut ShaderPackStore,
    active_bank: &mut Option<usize>,
    mut staged: ShaderPackStore,
) -> Result<usize, ShaderPackStoreError> {
    let (bank, new_gen) = commit_store_to(io, &staged, store.generation, *active_bank)?;
    staged.generation = new_gen;
    *store = staged;
    *active_bank = Some(bank);
    Ok(bank)
}

/// Pins an immutable `Recovery` baseline shader pack for `expected_sm` on first install.
pub fn install_recovery_tx<IO: ShaderStoreIo>(
    io: &IO,
    store: &mut ShaderPackStore,
    active_bank: &mut Option<usize>,
    expected_sm: ShaderSmArch,
    manifest: ShaderPackManifest,
    pack_bytes: &[u8],
) -> Result<usize, ShaderPackStoreError> {
    if store.slot(expected_sm).recovery.is_some() {
        return Err(ShaderPackStoreError::RecoveryAlreadyPinned(expected_sm));
    }
    verify_pack_admission(store, expected_sm, &manifest, pack_bytes)?;
    let mut staged = store.clone();
    if staged.pinned_compiler_id == 0 {
        staged.pinned_compiler_id = manifest.compiler_id;
    }
    let slot = staged.slot_mut(expected_sm);
    slot.recovery = Some(manifest);
    if slot.active_slot == ActivePackSlot::Empty {
        slot.active_slot = ActivePackSlot::Recovery;
    }
    commit_staged_store(io, store, active_bank, staged)
}

/// Stages a verified `Candidate` shader pack for `expected_sm` and durably persists it before
/// trial or promotion. Optionally activates `Candidate` as the trial active slot when `trial == true`.
pub fn stage_candidate_tx<IO: ShaderStoreIo>(
    io: &IO,
    store: &mut ShaderPackStore,
    active_bank: &mut Option<usize>,
    expected_sm: ShaderSmArch,
    manifest: ShaderPackManifest,
    pack_bytes: &[u8],
    trial: bool,
) -> Result<usize, ShaderPackStoreError> {
    verify_pack_admission(store, expected_sm, &manifest, pack_bytes)?;
    let mut staged = store.clone();
    if staged.pinned_compiler_id == 0 {
        staged.pinned_compiler_id = manifest.compiler_id;
    }
    let slot = staged.slot_mut(expected_sm);
    slot.candidate = Some(manifest);
    if trial {
        slot.active_slot = ActivePackSlot::Candidate;
    }
    commit_staged_store(io, store, active_bank, staged)
}

/// Verifies a staged `Candidate` for `sm` against `pack_bytes` (and optional 3-build captures),
/// promoting `Candidate -> Stable` ONLY AFTER durable write and readback confirmation succeed.
/// On verification failure, automatically rolls back `Candidate -> Stable -> Recovery`.
pub fn promote_candidate_tx<IO: ShaderStoreIo>(
    io: &IO,
    store: &mut ShaderPackStore,
    active_bank: &mut Option<usize>,
    sm: ShaderSmArch,
    pack_bytes: &[u8],
    reproducible_builds: Option<&[PackBuildCapture<'_>]>,
) -> Result<usize, ShaderPackStoreError> {
    let candidate = store
        .slot(sm)
        .candidate
        .clone()
        .ok_or(ShaderPackStoreError::NoCandidateStaged(sm))?;

    let verify_res = (|| -> Result<(), ShaderPackStoreError> {
        verify_pack_admission(store, sm, &candidate, pack_bytes)?;
        if let Some(captures) = reproducible_builds {
            let report = verify_reproducible_pack_builds(captures)?;
            if report.target_sm != sm {
                return Err(ShaderPackStoreError::SmMismatch {
                    expected: sm.as_u32(),
                    got: report.target_sm.as_u32(),
                });
            }
            if report.pack_sha256 != candidate.pack_sha256 {
                return Err(ShaderPackStoreError::ArchiveDigestMismatch);
            }
        }
        Ok(())
    })();

    if let Err(err) = verify_res {
        if store.slot(sm).candidate.is_some()
            && (store.slot(sm).stable.is_some() || store.slot(sm).recovery.is_some())
        {
            let _ = rollback_sm_tx(io, store, active_bank, sm);
        }
        return Err(err);
    }

    let mut staged = store.clone();
    let slot = staged.slot_mut(sm);
    slot.stable = slot.candidate.take();
    slot.active_slot = ActivePackSlot::Stable;
    staged.promotions = staged.promotions.saturating_add(1);
    commit_staged_store(io, store, active_bank, staged)
}

/// Atomically rolls back `sm` one trust tier (`Candidate -> Stable`, or `Stable -> Recovery`) and
/// persists the rollback durably across alternating ESP banks while preserving `Recovery`.
pub fn rollback_sm_tx<IO: ShaderStoreIo>(
    io: &IO,
    store: &mut ShaderPackStore,
    active_bank: &mut Option<usize>,
    sm: ShaderSmArch,
) -> Result<(ActivePackSlot, usize), ShaderPackStoreError> {
    let mut staged = store.clone();
    let next_active = {
        let slot = staged.slot_mut(sm);
        if slot.candidate.is_some() || slot.active_slot == ActivePackSlot::Candidate {
            slot.candidate = None;
            if slot.stable.is_some() {
                slot.active_slot = ActivePackSlot::Stable;
            } else if slot.recovery.is_some() {
                slot.active_slot = ActivePackSlot::Recovery;
            } else {
                return Err(ShaderPackStoreError::NoRollbackTarget(sm));
            }
        } else if slot.stable.is_some() {
            if slot.recovery.is_none() {
                return Err(ShaderPackStoreError::NoRollbackTarget(sm));
            }
            slot.stable = None;
            slot.active_slot = ActivePackSlot::Recovery;
        } else {
            return Err(ShaderPackStoreError::NoRollbackTarget(sm));
        }
        slot.active_slot
    };
    staged.rollbacks = staged.rollbacks.saturating_add(1);
    let bank = commit_staged_store(io, store, active_bank, staged)?;
    Ok((next_active, bank))
}
