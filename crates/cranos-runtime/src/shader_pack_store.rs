//! Offline reproducible `CRNP` v2 shader pack provenance store, multi-SM compatibility
//! matrix (`sm_75`, `sm_86`, `sm_89`), 3-build determinism verifier, and crash-safe two-bank
//! ESP transactional rollback (`CRNSHD01`, `/esp/CRANSHD0.DAT` & `/esp/CRANSHD1.DAT`).
//!
//! Pure `#![no_std]` + `alloc` implementation with zero `unsafe` so provenance validation,
//! reproducibility checks, and torn-bank crash recovery run identically in host tests and
//! `cranos-kernel`.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::dev_loop::hex_encode_32;
use crate::shader_handles::{CrnpStageKey, crnp_header, fnv1a64, lookup_crnp_key, parse_crnv};
use crate::wgsl_pipeline::{
    MAX_ENTRY_POINT_LEN, ShaderStage, json_escape, validate_entry_identifier,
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
        let mut seen = BTreeSet::new();
        for entry in &self.entries {
            validate_entry_identifier(&entry.entry_point)
                .map_err(|e| ShaderPackStoreError::InvalidManifest(format!("{e}")))?;
            if entry.entry_hash != fnv1a64(entry.entry_point.as_bytes()) {
                return Err(ShaderPackStoreError::InvalidManifest(format!(
                    "entry_hash mismatch for '{}'",
                    entry.entry_point
                )));
            }
            if !seen.insert(entry.stage_key()) {
                return Err(ShaderPackStoreError::InvalidManifest(format!(
                    "duplicate CRNP stage key for '{}'",
                    entry.entry_point
                )));
            }
        }
        Ok(())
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
        let raw_crnv = lookup_crnp_key(pack_bytes, key).ok_or_else(|| {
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

/// Cryptographically verifies a [`ShaderPackManifest`] against raw `CRNP` v2 archive bytes,
/// ensuring identical pack digest, header SM, compiler ID, entry count, and per-shader SASS SHA-256.
pub fn verify_pack_manifest_and_archive(
    manifest: &ShaderPackManifest,
    pack_bytes: &[u8],
) -> Result<(), ShaderPackStoreError> {
    manifest.validate_invariants()?;
    if sha256_bytes(pack_bytes) != manifest.pack_sha256 {
        return Err(ShaderPackStoreError::ArchiveDigestMismatch);
    }
    let hdr = crnp_header(pack_bytes).ok_or_else(|| {
        ShaderPackStoreError::InvalidCrnpArchive(String::from("malformed CRNP header"))
    })?;
    if hdr.version != manifest.format_version {
        return Err(ShaderPackStoreError::InvalidFormatVersion {
            expected: manifest.format_version,
            got: hdr.version,
        });
    }
    if hdr.sm != manifest.target_sm.as_u32() {
        return Err(ShaderPackStoreError::SmMismatch {
            expected: manifest.target_sm.as_u32(),
            got: hdr.sm,
        });
    }
    if hdr.compiler_id != manifest.compiler_id {
        return Err(ShaderPackStoreError::CompilerIdMismatch {
            expected: manifest.compiler_id,
            got: hdr.compiler_id,
        });
    }
    if hdr.entry_count != manifest.entries.len() {
        return Err(ShaderPackStoreError::InvalidManifest(format!(
            "archive entry count {} != manifest entries {}",
            hdr.entry_count,
            manifest.entries.len()
        )));
    }
    for entry in &manifest.entries {
        let raw_crnv = lookup_crnp_key(pack_bytes, entry.stage_key()).ok_or_else(|| {
            ShaderPackStoreError::MissingArchiveEntry {
                entry_point: entry.entry_point.clone(),
                source_hash: entry.source_hash,
            }
        })?;
        let blob = parse_crnv(raw_crnv).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(format!(
                "corrupt CRNV blob for '{}'",
                entry.entry_point
            ))
        })?;
        if blob.sm != manifest.target_sm.as_u32() {
            return Err(ShaderPackStoreError::SmMismatch {
                expected: manifest.target_sm.as_u32(),
                got: blob.sm,
            });
        }
        if blob.stage != mesa_stage_for(entry.stage) {
            return Err(ShaderPackStoreError::InvalidCrnpArchive(format!(
                "CRNV stage {} mismatch for '{}'",
                blob.stage, entry.entry_point
            )));
        }
        if sha256_bytes(raw_crnv) != entry.sass_sha256 {
            return Err(ShaderPackStoreError::SassDigestMismatch {
                entry_point: entry.entry_point.clone(),
            });
        }
    }
    Ok(())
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

    fn validate_slot_coherence(&self, pinned_compiler_id: u64) -> Result<(), ShaderPackStoreError> {
        let validate_one = |m: &ShaderPackManifest| -> Result<(), ShaderPackStoreError> {
            m.validate_invariants()?;
            if m.target_sm != self.sm {
                return Err(ShaderPackStoreError::SmMismatch {
                    expected: self.sm.as_u32(),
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
        if let Some(m) = &self.recovery {
            validate_one(m)?;
        }
        if let Some(m) = &self.stable {
            validate_one(m)?;
        }
        if let Some(m) = &self.candidate {
            validate_one(m)?;
        }
        let active_ok = match self.active_slot {
            ActivePackSlot::Empty => true,
            ActivePackSlot::Recovery => self.recovery.is_some(),
            ActivePackSlot::Stable => self.stable.is_some(),
            ActivePackSlot::Candidate => self.candidate.is_some(),
        };
        if !active_ok {
            return Err(ShaderPackStoreError::InvalidManifest(format!(
                "active_slot '{}' points to absent manifest for {}",
                self.active_slot.as_str(),
                self.sm.name()
            )));
        }
        Ok(())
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

    /// Formats deterministic store telemetry and multi-SM matrix status as compact JSON.
    pub fn to_status_json(
        &self,
        active_bank: Option<usize>,
        unreadable_banks: usize,
        corrupt_banks: usize,
        store_unavailable: Option<&str>,
        warnings: &[String],
    ) -> String {
        let mut out = format!(
            "{{\"magic\":\"CRNSHD01\",\"version\":{},\"generation\":{},\"pinned_compiler_id\":\"{:#018x}\",\"promotions\":{},\"rollbacks\":{},\"total_provenance_entries\":{},\"active_bank\":{},\"unreadable_banks\":{},\"corrupt_banks\":{},\"store_unavailable\":{},\"warnings\":[",
            SHADER_STORE_VERSION,
            self.generation,
            self.pinned_compiler_id,
            self.promotions,
            self.rollbacks,
            self.total_provenance_entries(),
            active_bank.map_or_else(|| String::from("null"), |b| format!("{b}")),
            unreadable_banks,
            corrupt_banks,
            store_unavailable.map_or_else(
                || String::from("null"),
                |s| format!("\"{}\"", json_escape(s))
            ),
        );
        for (i, warn) in warnings.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(&json_escape(warn));
            out.push('"');
        }
        out.push_str("],\"matrix\":[");
        for (i, slot) in self.slots.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = core::fmt::write(
                &mut out,
                format_args!(
                    "{{\"sm\":{},\"arch\":\"{}\",\"active_slot\":\"{}\",\"recovery\":{},\"stable\":{},\"candidate\":{}}}",
                    slot.sm.as_u32(),
                    slot.sm.name(),
                    slot.active_slot.as_str(),
                    manifest_summary_json(slot.recovery.as_ref()),
                    manifest_summary_json(slot.stable.as_ref()),
                    manifest_summary_json(slot.candidate.as_ref()),
                ),
            );
        }
        out.push_str("]}\n");
        out
    }

    /// Encodes the store into a CRC32-authenticated `CRNSHD01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(SHADER_STORE_MAGIC);
        out.extend_from_slice(&SHADER_STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.pinned_compiler_id.to_le_bytes());
        out.extend_from_slice(&self.promotions.to_le_bytes());
        out.extend_from_slice(&self.rollbacks.to_le_bytes());
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        for slot in &self.slots {
            out.extend_from_slice(&slot.sm.as_u32().to_le_bytes());
            out.push(slot.active_slot as u8);
            encode_opt_manifest(&mut out, slot.recovery.as_ref())?;
            encode_opt_manifest(&mut out, slot.stable.as_ref())?;
            encode_opt_manifest(&mut out, slot.candidate.as_ref())?;
        }
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        if out.len() > MAX_SHADER_STORE_BYTES {
            return Err(format!(
                "encoded shader pack store ({} B) exceeds {} B limit",
                out.len(),
                MAX_SHADER_STORE_BYTES
            ));
        }
        Ok(out)
    }

    /// Decodes and authenticates a `CRNSHD01` binary envelope (magic, version, CRC32, and SM matrix).
    pub fn decode(raw: &[u8]) -> Result<Self, String> {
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

        let mut slots = [
            SmPackSlots::new(ShaderSmArch::Sm75),
            SmPackSlots::new(ShaderSmArch::Sm86),
            SmPackSlots::new(ShaderSmArch::Sm89),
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
            let recovery = decode_opt_manifest(&mut cur)?;
            let stable = decode_opt_manifest(&mut cur)?;
            let candidate = decode_opt_manifest(&mut cur)?;
            let s = SmPackSlots {
                sm,
                recovery,
                stable,
                candidate,
                active_slot,
            };
            s.validate_slot_coherence(pinned_compiler_id)
                .map_err(|e| format!("{e}"))?;
            slots[idx] = s;
        }
        if cur.remaining() != 0 {
            return Err(String::from("trailing bytes in shader store envelope"));
        }
        Ok(Self {
            generation,
            pinned_compiler_id,
            promotions,
            rollbacks,
            slots,
        })
    }
}

fn manifest_summary_json(m: Option<&ShaderPackManifest>) -> String {
    match m {
        None => String::from("null"),
        Some(man) => format!(
            "{{\"pack_sha256\":\"{}\",\"toolchain_sha256\":\"{}\",\"compiler_id\":\"{:#018x}\",\"format_version\":{},\"entries\":{},\"offline_linux_free\":{}}}",
            hex_encode_32(&man.pack_sha256),
            hex_encode_32(&man.toolchain_sha256),
            man.compiler_id,
            man.format_version,
            man.entry_count,
            man.offline_linux_free,
        ),
    }
}

fn encode_opt_manifest(out: &mut Vec<u8>, m: Option<&ShaderPackManifest>) -> Result<(), String> {
    let Some(man) = m else {
        out.push(0);
        return Ok(());
    };
    man.validate_invariants().map_err(|e| format!("{e}"))?;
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
    Ok(())
}

fn decode_opt_manifest(cur: &mut StoreCursor<'_>) -> Result<Option<ShaderPackManifest>, String> {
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
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                let wgsl_sha256 = cur.hash32()?;
                let naga_ir_sha256 = cur.hash32()?;
                let source_hash = cur.u64()?;
                let overrides_hash = cur.u64()?;
                let sass_sha256 = cur.hash32()?;
                let stage = match cur.u8()? as u32 {
                    MESA_STAGE_VERTEX => ShaderStage::Vertex,
                    MESA_STAGE_FRAGMENT => ShaderStage::Fragment,
                    MESA_STAGE_COMPUTE => ShaderStage::Compute,
                    other => return Err(format!("invalid shader stage byte {other}")),
                };
                let entry_point = cur.string(MAX_ENTRY_POINT_LEN)?;
                let entry_hash = cur.u64()?;
                entries.push(ShaderProvenanceEntry {
                    wgsl_sha256,
                    naga_ir_sha256,
                    source_hash,
                    overrides_hash,
                    sass_sha256,
                    stage,
                    entry_point,
                    entry_hash,
                });
            }
            let man = ShaderPackManifest {
                pack_sha256,
                target_sm,
                compiler_id,
                toolchain_sha256,
                format_version,
                entry_count,
                offline_linux_free,
                entries,
            };
            man.validate_invariants().map_err(|e| format!("{e}"))?;
            Ok(Some(man))
        }
        other => Err(format!("invalid optional manifest tag {other}")),
    }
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

    fn string(&mut self, max_len: usize) -> Result<String, String> {
        let len = usize::from(u16::from_le_bytes(self.take(2)?.try_into().unwrap()));
        if len > max_len {
            return Err(format!("shader store string len {len} > {max_len}"));
        }
        let bytes = self.take(len)?;
        let s = core::str::from_utf8(bytes)
            .map_err(|_| String::from("non-UTF-8 string in shader store"))?;
        Ok(String::from(s))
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
    committed: &'a ShaderPackStore,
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
        && let Ok(parsed) = ShaderPackStore::decode(bytes)
    {
        if attempt.recover_if_committed
            && bytes.as_slice() == attempt.encoded
            && parsed == *attempt.committed
        {
            return Ok((target_bank, attempt.committed.generation));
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
        Ok(Some(bytes)) => match ShaderPackStore::decode(&bytes) {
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
                Ok(Some(bytes)) => match ShaderPackStore::decode(&bytes) {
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
                Ok(Some(bytes)) => match ShaderPackStore::decode(&bytes) {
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
            if let Ok(parsed) = ShaderPackStore::decode(&existing)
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
    let mut committed = staged.clone();
    committed.generation = next_gen;
    let encoded = committed
        .encode()
        .map_err(ShaderStorePersistError::AbortedClean)?;

    let mut attempt = WriteAttempt {
        target_bank,
        active_bank,
        expected_prev_gen,
        committed: &committed,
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
