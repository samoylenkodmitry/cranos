//! Offline reproducible `CRNP` v2 shader pack provenance store, multi-SM compatibility
//! matrix (`sm_75`, `sm_86`, `sm_89`), 3-build determinism verifier, and crash-safe two-bank
//! ESP transactional rollback (`CRNSHD01`, `/esp/CRANSHD0.DAT` & `/esp/CRANSHD1.DAT`).
//!
//! Pure `#![no_std]` + `alloc` implementation with zero `unsafe` so provenance validation,
//! reproducibility checks, and torn-bank crash recovery run identically in host tests and
//! `cranos-kernel`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::gpu_protocol::push_hex_u64_0x16;
use crate::openai_sse::push_u64_dec;
use crate::shader_handles::{CrnpStageKey, crnp_header, fnv1a64};
use crate::wgsl_pipeline::{
    MAX_ENTRY_POINT_LEN, ShaderStage, WgslPipelineError, json_escape_into,
    validate_entry_identifier,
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

#[cold]
fn err_duplicate_stage_key_msg(entry_point: &str, prefix_manifest: bool) -> String {
    let mut s = String::with_capacity(64 + entry_point.len());
    if prefix_manifest {
        s.push_str("invalid shader pack manifest: ");
    }
    s.push_str("duplicate CRNP stage key for '");
    s.push_str(entry_point);
    s.push('\'');
    s
}

#[cold]
fn err_entry_id_msg(entry: &str, err: WgslPipelineError, prefix_manifest: bool) -> String {
    let mut s = String::with_capacity(96 + entry.len());
    if prefix_manifest {
        s.push_str("invalid shader pack manifest: ");
    }
    match err {
        WgslPipelineError::InvalidEntryIdentifier(raw) => {
            s.push_str("entry '");
            s.push_str(&raw);
            s.push_str("' must be a valid non-empty ASCII identifier");
        }
        other => {
            s.push_str(other.code());
        }
    }
    s
}

#[cold]
fn err_entry_hash_mismatch_msg(entry: &str, prefix_manifest: bool) -> String {
    let mut s = String::with_capacity(64 + entry.len());
    if prefix_manifest {
        s.push_str("invalid shader pack manifest: ");
    }
    s.push_str("entry_hash mismatch for '");
    s.push_str(entry);
    s.push('\'');
    s
}

#[cold]
fn err_corrupt_crnv_msg(entry: &str) -> String {
    let mut s = String::with_capacity(24 + entry.len());
    s.push_str("corrupt CRNV blob for '");
    s.push_str(entry);
    s.push('\'');
    s
}

#[cold]
fn err_crnv_stage_mismatch_msg(stage: u32, entry: &str, expected: Option<u32>) -> String {
    let mut s = String::with_capacity(64 + entry.len());
    s.push_str("CRNV stage ");
    push_u64_dec(&mut s, u64::from(stage));
    s.push_str(" mismatch for '");
    s.push_str(entry);
    s.push('\'');
    if let Some(exp) = expected {
        s.push_str(" (expected ");
        push_u64_dec(&mut s, u64::from(exp));
        s.push(')');
    }
    s
}

#[cold]
fn err_range_pair_msg(prefix: &str, a: u64, mid: &str, b: u64) -> String {
    let mut s = String::with_capacity(prefix.len() + mid.len() + 40);
    s.push_str(prefix);
    push_u64_dec(&mut s, a);
    s.push_str(mid);
    push_u64_dec(&mut s, b);
    s
}

fn check_unique_keys_direct(
    entries: &[ShaderProvenanceEntry],
) -> Result<(), ShaderPackStoreError> {
    if entries.len() <= 24 {
        for (i, entry) in entries.iter().enumerate() {
            let key = entry.stage_key();
            if entries[..i].iter().any(|prev| prev.stage_key() == key) {
                return Err(ShaderPackStoreError::InvalidManifest(
                    err_duplicate_stage_key_msg(&entry.entry_point, false),
                ));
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
                return Err(ShaderPackStoreError::InvalidManifest(
                    err_duplicate_stage_key_msg(&entry.entry_point, false),
                ));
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
            let mut msg = err_range_pair_msg(
                "manifest entry count ",
                self.entries.len() as u64,
                " outside 1..=",
                MAX_MANIFEST_ENTRIES as u64,
            );
            msg.shrink_to_fit();
            return Err(ShaderPackStoreError::InvalidManifest(msg));
        }
        if self.entry_count as usize != self.entries.len() {
            return Err(ShaderPackStoreError::InvalidManifest(err_range_pair_msg(
                "manifest entry_count ",
                u64::from(self.entry_count),
                " != entries.len() ",
                self.entries.len() as u64,
            )));
        }
        for entry in &self.entries {
            validate_entry_identifier(&entry.entry_point)
                .map_err(|e| ShaderPackStoreError::InvalidManifest(err_entry_id_msg(&entry.entry_point, e, false)))?;
            if entry.entry_hash != fnv1a64(entry.entry_point.as_bytes()) {
                return Err(ShaderPackStoreError::InvalidManifest(
                    err_entry_hash_mismatch_msg(&entry.entry_point, false),
                ));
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

trait ErrSink {
    fn write_str(&mut self, s: &str) -> fmt::Result;

    fn write_u64(&mut self, mut v: u64) -> fmt::Result {
        let mut buf = [0u8; 20];
        let mut i = buf.len();
        loop {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        if let Ok(s) = core::str::from_utf8(&buf[i..]) {
            self.write_str(s)?;
        }
        Ok(())
    }

    fn write_hex_u8_0x2(&mut self, v: u8) -> fmt::Result {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let buf = [b'0', b'x', HEX[(v >> 4) as usize], HEX[(v & 0x0F) as usize]];
        if let Ok(s) = core::str::from_utf8(&buf) {
            self.write_str(s)?;
        }
        Ok(())
    }

    fn write_hex_u64_0x16(&mut self, v: u64) -> fmt::Result {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 18];
        buf[0] = b'0';
        buf[1] = b'x';
        for i in 0..16 {
            buf[2 + i] = HEX[((v >> ((15 - i) * 4)) & 0xF) as usize];
        }
        if let Ok(s) = core::str::from_utf8(&buf) {
            self.write_str(s)?;
        }
        Ok(())
    }
}

impl ErrSink for String {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }

    fn write_u64(&mut self, v: u64) -> fmt::Result {
        push_u64_dec(self, v);
        Ok(())
    }

    fn write_hex_u64_0x16(&mut self, v: u64) -> fmt::Result {
        push_hex_u64_0x16(self, v);
        Ok(())
    }
}

impl ErrSink for fmt::Formatter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        fmt::Formatter::write_str(self, s)
    }
}

impl ReproducibilityMismatch {
    fn write_to_sink<S: ErrSink + ?Sized>(&self, sink: &mut S) -> fmt::Result {
        match self {
            Self::InvalidBuildCount { expected, got } => {
                sink.write_str("expected ")?;
                sink.write_u64(*expected as u64)?;
                sink.write_str(" independent build captures, got ")?;
                sink.write_u64(*got as u64)
            }
            Self::PackVerificationFailed {
                build_index,
                reason,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" failed provenance check: ")?;
                sink.write_str(reason)
            }
            Self::CompilerIdDrift {
                build_index,
                expected,
                got,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" compiler_id drifted (")?;
                sink.write_hex_u64_0x16(*got)?;
                sink.write_str(" != ")?;
                sink.write_hex_u64_0x16(*expected)?;
                sink.write_str(")")
            }
            Self::ToolchainDrift { build_index, .. } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" toolchain_sha256 drifted")
            }
            Self::SmDrift {
                build_index,
                expected,
                got,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" SM drifted (")?;
                sink.write_str(got.name())?;
                sink.write_str(" != ")?;
                sink.write_str(expected.name())?;
                sink.write_str(")")
            }
            Self::EntryCountDrift {
                build_index,
                expected,
                got,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" entry count drifted (")?;
                sink.write_u64(*got as u64)?;
                sink.write_str(" != ")?;
                sink.write_u64(*expected as u64)?;
                sink.write_str(")")
            }
            Self::EntryOrderDrift {
                build_index,
                index,
                expected_entry,
                got_entry,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" entry order drifted at index ")?;
                sink.write_u64(*index as u64)?;
                sink.write_str(" ('")?;
                sink.write_str(got_entry)?;
                sink.write_str("' != '")?;
                sink.write_str(expected_entry)?;
                sink.write_str("')")
            }
            Self::InputProvenanceDrift {
                build_index,
                index,
                entry_point,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" input provenance drifted at index ")?;
                sink.write_u64(*index as u64)?;
                sink.write_str(" ('")?;
                sink.write_str(entry_point)?;
                sink.write_str("')")
            }
            Self::SassDigestDrift {
                build_index,
                index,
                entry_point,
                ..
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" SASS digest drifted at index ")?;
                sink.write_u64(*index as u64)?;
                sink.write_str(" ('")?;
                sink.write_str(entry_point)?;
                sink.write_str("')")
            }
            Self::PackDigestDrift { build_index, .. } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" CRNP v2 pack SHA-256 drifted")
            }
            Self::ArchiveByteDrift {
                build_index,
                first_diff_offset,
                expected_byte,
                got_byte,
            } => {
                sink.write_str("build ")?;
                sink.write_u64(*build_index as u64)?;
                sink.write_str(" archive byte drift at offset ")?;
                sink.write_u64(*first_diff_offset as u64)?;
                sink.write_str(" (")?;
                sink.write_hex_u8_0x2(*got_byte)?;
                sink.write_str(" != ")?;
                sink.write_hex_u8_0x2(*expected_byte)?;
                sink.write_str(")")
            }
        }
    }
}

impl fmt::Display for ReproducibilityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_to_sink(f)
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

impl ShaderPackStoreError {
    fn write_to_sink<S: ErrSink + ?Sized>(&self, sink: &mut S) -> fmt::Result {
        match self {
            Self::UnsupportedSm(sm) => {
                sink.write_str("unsupported NVIDIA SM target sm_")?;
                sink.write_u64(u64::from(*sm))
            }
            Self::SmMismatch { expected, got } => {
                sink.write_str("SM mismatch: expected sm_")?;
                sink.write_u64(u64::from(*expected))?;
                sink.write_str(", got sm_")?;
                sink.write_u64(u64::from(*got))
            }
            Self::CompilerIdUnpinnedOrZero => {
                sink.write_str("pinned non-zero Mesa NAK compiler_id is required")
            }
            Self::CompilerIdMismatch { expected, got } => {
                sink.write_str("compiler_id mismatch: expected ")?;
                sink.write_hex_u64_0x16(*expected)?;
                sink.write_str(", got ")?;
                sink.write_hex_u64_0x16(*got)
            }
            Self::InvalidFormatVersion { expected, got } => {
                sink.write_str("CRNP format version must be v")?;
                sink.write_u64(u64::from(*expected))?;
                sink.write_str(", got v")?;
                sink.write_u64(u64::from(*got))
            }
            Self::LinuxDependencyPresent => {
                sink.write_str("shader pack lacks offline_linux_free=true closure attestation")
            }
            Self::InvalidManifest(msg) => {
                sink.write_str("invalid shader pack manifest: ")?;
                sink.write_str(msg)
            }
            Self::ArchiveDigestMismatch => {
                sink.write_str("CRNP v2 archive SHA-256 does not match manifest pack_sha256")
            }
            Self::InvalidCrnpArchive(msg) => {
                sink.write_str("invalid CRNP v2 archive: ")?;
                sink.write_str(msg)
            }
            Self::MissingArchiveEntry {
                entry_point,
                source_hash,
            } => {
                sink.write_str("CRNP v2 archive missing provenance entry '")?;
                sink.write_str(entry_point)?;
                sink.write_str("' (")?;
                sink.write_hex_u64_0x16(*source_hash)?;
                sink.write_str(")")
            }
            Self::SassDigestMismatch { entry_point } => {
                sink.write_str("CRNV SASS SHA-256 mismatch for entry '")?;
                sink.write_str(entry_point)?;
                sink.write_str("'")
            }
            Self::RecoveryAlreadyPinned(sm) => {
                sink.write_str("immutable Recovery baseline is already pinned for ")?;
                sink.write_str(sm.name())
            }
            Self::NoCandidateStaged(sm) => {
                sink.write_str("no Candidate shader pack staged for ")?;
                sink.write_str(sm.name())
            }
            Self::NoRollbackTarget(sm) => {
                sink.write_str("no verified Stable or Recovery rollback target for ")?;
                sink.write_str(sm.name())
            }
            Self::Reproducibility(err) => {
                sink.write_str("reproducibility verification failed: ")?;
                err.write_to_sink(sink)
            }
            Self::Persist(err) => {
                sink.write_str("two-bank persistence error: ")?;
                sink.write_str(err.message())
            }
        }
    }

    #[cold]
    fn to_error_string(&self) -> String {
        let mut s = String::with_capacity(96);
        let _ = self.write_to_sink(&mut s);
        s
    }
}

impl fmt::Display for ShaderPackStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_to_sink(f)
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
        return Err(ShaderPackStoreError::InvalidManifest(err_range_pair_msg(
            "input count ",
            inputs.len() as u64,
            " outside 1..=",
            MAX_MANIFEST_ENTRIES as u64,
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
        return Err(ShaderPackStoreError::InvalidManifest(err_range_pair_msg(
            "CRNP archive entry_count ",
            hdr.entry_count as u64,
            " != inputs len ",
            inputs.len() as u64,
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
    let crnp_index = CrnpTableIndex::build(pack_bytes, hdr.entry_count);
    for (idx, input) in inputs.iter().enumerate() {
        validate_entry_identifier(input.entry_point).map_err(|e| {
            ShaderPackStoreError::InvalidManifest(err_entry_id_msg(input.entry_point, e, false))
        })?;
        let entry_hash = fnv1a64(input.entry_point.as_bytes());
        let key = CrnpStageKey {
            source_hash: input.source_hash,
            overrides_hash: input.overrides_hash,
            entry_hash,
        };
        let raw_crnv = crnp_index
            .lookup(pack_bytes, table_end, hdr.entry_count, key, idx)
            .ok_or_else(|| ShaderPackStoreError::MissingArchiveEntry {
                entry_point: String::from(input.entry_point),
                source_hash: input.source_hash,
            })?;
        let blob = parse_crnv(raw_crnv).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(err_corrupt_crnv_msg(input.entry_point))
        })?;
        if blob.sm != target_sm.as_u32() {
            return Err(ShaderPackStoreError::SmMismatch {
                expected: target_sm.as_u32(),
                got: blob.sm,
            });
        }
        let expected_stage = mesa_stage_for(input.stage);
        if blob.stage != expected_stage {
            return Err(ShaderPackStoreError::InvalidCrnpArchive(
                err_crnv_stage_mismatch_msg(blob.stage, input.entry_point, Some(expected_stage)),
            ));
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

#[inline]
fn crnp_entry_key_at(pack: &[u8], idx: usize) -> Option<CrnpStageKey> {
    let base = 24 + idx * 32;
    let slice = pack.get(base..base + 24)?;
    Some(CrnpStageKey {
        source_hash: u64::from_le_bytes(slice[0..8].try_into().ok()?),
        overrides_hash: u64::from_le_bytes(slice[8..16].try_into().ok()?),
        entry_hash: u64::from_le_bytes(slice[16..24].try_into().ok()?),
    })
}

#[inline]
fn crnp_entry_slice_at(pack: &[u8], table_end: usize, idx: usize) -> Option<&[u8]> {
    let base = 24 + idx * 32;
    let off = u32::from_le_bytes(pack.get(base + 24..base + 28)?.try_into().ok()?) as usize;
    let len = u32::from_le_bytes(pack.get(base + 28..base + 32)?.try_into().ok()?) as usize;
    if off < table_end {
        return None;
    }
    let end = off.checked_add(len)?;
    pack.get(off..end)
}

struct CrnpTableIndex {
    hashed: bool,
    slots: [u16; 512],
}

impl CrnpTableIndex {
    fn build(pack: &[u8], entry_count: usize) -> Self {
        let mut slots = [0u16; 512];
        if entry_count <= 16 || entry_count > MAX_MANIFEST_ENTRIES {
            return Self {
                hashed: false,
                slots,
            };
        }
        for i in 0..entry_count {
            let Some(key) = crnp_entry_key_at(pack, i) else {
                return Self {
                    hashed: false,
                    slots,
                };
            };
            let mut slot_idx = stage_key_hash(key) & 511;
            loop {
                let existing = slots[slot_idx];
                if existing == 0 {
                    slots[slot_idx] = (i + 1) as u16;
                    break;
                }
                if crnp_entry_key_at(pack, usize::from(existing - 1)) == Some(key) {
                    break;
                }
                slot_idx = (slot_idx + 1) & 511;
            }
        }
        Self {
            hashed: true,
            slots,
        }
    }

    fn lookup<'a>(
        &self,
        pack: &'a [u8],
        table_end: usize,
        entry_count: usize,
        key: CrnpStageKey,
        hint_idx: usize,
    ) -> Option<&'a [u8]> {
        if !self.hashed {
            if hint_idx < entry_count && crnp_entry_key_at(pack, hint_idx) == Some(key) {
                return crnp_entry_slice_at(pack, table_end, hint_idx);
            }
            for i in 0..entry_count {
                if crnp_entry_key_at(pack, i) == Some(key) {
                    return crnp_entry_slice_at(pack, table_end, i);
                }
            }
            return None;
        }
        let mut slot_idx = stage_key_hash(key) & 511;
        loop {
            let existing = self.slots[slot_idx];
            if existing == 0 {
                return None;
            }
            let idx = usize::from(existing - 1);
            if crnp_entry_key_at(pack, idx) == Some(key) {
                return crnp_entry_slice_at(pack, table_end, idx);
            }
            slot_idx = (slot_idx + 1) & 511;
        }
    }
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
        return Err(ShaderPackStoreError::InvalidManifest(err_range_pair_msg(
            "archive entry count ",
            hdr.entry_count as u64,
            " != manifest entries ",
            entry_count as u64,
        )));
    }
    let table_end = 24usize
        .checked_add(hdr.entry_count.checked_mul(32).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(String::from("CRNP table overflow"))
        })?)
        .ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(String::from("CRNP table overflow"))
        })?;
    let crnp_index = CrnpTableIndex::build(pack_bytes, hdr.entry_count);
    for (idx, (stage_key, stage, entry_point, source_hash, sass_sha256)) in entries.enumerate() {
        let raw_crnv = crnp_index
            .lookup(pack_bytes, table_end, hdr.entry_count, stage_key, idx)
            .ok_or_else(|| ShaderPackStoreError::MissingArchiveEntry {
                entry_point: String::from(entry_point),
                source_hash,
            })?;
        let blob = parse_crnv(raw_crnv).ok_or_else(|| {
            ShaderPackStoreError::InvalidCrnpArchive(err_corrupt_crnv_msg(entry_point))
        })?;
        if blob.sm != target_sm.as_u32() {
            return Err(ShaderPackStoreError::SmMismatch {
                expected: target_sm.as_u32(),
                got: blob.sm,
            });
        }
        if blob.stage != mesa_stage_for(stage) {
            return Err(ShaderPackStoreError::InvalidCrnpArchive(
                err_crnv_stage_mismatch_msg(blob.stage, entry_point, None),
            ));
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
    let base = captures[0];
    verify_pack_manifest_and_archive(base.manifest, base.pack_bytes).map_err(|err| {
        ReproducibilityMismatch::PackVerificationFailed {
            build_index: 0,
            reason: err.to_error_string(),
        }
    })?;

    let mut exact_match = [false; REQUIRED_REPRODUCIBLE_BUILDS];
    exact_match[0] = true;
    for (idx, cur) in captures.iter().enumerate().skip(1) {
        if cur.manifest == base.manifest && cur.pack_bytes == base.pack_bytes {
            exact_match[idx] = true;
            continue;
        }
        verify_pack_manifest_and_archive(cur.manifest, cur.pack_bytes).map_err(|err| {
            ReproducibilityMismatch::PackVerificationFailed {
                build_index: idx,
                reason: err.to_error_string(),
            }
        })?;
    }

    for (build_index, cur) in captures.iter().enumerate().skip(1) {
        if exact_match[build_index] {
            continue;
        }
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
        out.push_str("{\"magic\":\"CRNSHD01\",\"version\":");
        push_u64_dec(out, u64::from(SHADER_STORE_VERSION));
        out.push_str(",\"generation\":");
        push_u64_dec(out, self.generation);
        out.push_str(",\"pinned_compiler_id\":\"");
        push_hex_u64_0x16(out, self.pinned_compiler_id);
        out.push_str("\",\"promotions\":");
        push_u64_dec(out, self.promotions);
        out.push_str(",\"rollbacks\":");
        push_u64_dec(out, self.rollbacks);
        out.push_str(",\"total_provenance_entries\":");
        push_u64_dec(out, self.total_provenance_entries() as u64);
        out.push_str(",\"active_bank\":");
        match active_bank {
            Some(bank) => push_u64_dec(out, bank as u64),
            None => out.push_str("null"),
        }
        out.push_str(",\"unreadable_banks\":");
        push_u64_dec(out, unreadable_banks as u64);
        out.push_str(",\"corrupt_banks\":");
        push_u64_dec(out, corrupt_banks as u64);
        out.push_str(",\"store_unavailable\":");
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
            out.push_str("{\"sm\":");
            push_u64_dec(out, u64::from(slot.sm.as_u32()));
            out.push_str(",\"arch\":\"");
            out.push_str(slot.sm.name());
            out.push_str("\",\"active_slot\":\"");
            out.push_str(slot.active_slot.as_str());
            out.push_str("\",\"recovery\":");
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
            let mut s = err_range_pair_msg(
                "encoded shader pack store (",
                total_len as u64,
                " B) exceeds ",
                MAX_SHADER_STORE_BYTES as u64,
            );
            s.push_str(" B limit");
            return Err(s);
        }
        for slot in &self.slots {
            for opt in [&slot.recovery, &slot.stable, &slot.candidate] {
                if let Some(man) = opt.as_ref() {
                    man.validate_invariants().map_err(|e| e.to_error_string())?;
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
    out.push_str("\",\"compiler_id\":\"");
    push_hex_u64_0x16(out, man.compiler_id);
    out.push_str("\",\"format_version\":");
    push_u64_dec(out, u64::from(man.format_version));
    out.push_str(",\"entries\":");
    push_u64_dec(out, u64::from(man.entry_count));
    out.push_str(",\"offline_linux_free\":");
    out.push_str(if man.offline_linux_free { "true" } else { "false" });
    out.push('}');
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
        other => {
            let mut s = String::with_capacity(32);
            s.push_str("invalid shader stage byte ");
            push_u64_dec(&mut s, u64::from(other));
            Err(s)
        }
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
        return Err(err_duplicate_stage_key_msg(new_entry_point, true));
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
        let mut msg = String::with_capacity(56);
        msg.push_str("active_slot '");
        msg.push_str(active_slot.as_str());
        msg.push_str("' points to absent manifest for ");
        msg.push_str(sm.name());
        return Err(ShaderPackStoreError::InvalidManifest(msg));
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
                return Err(err_duplicate_stage_key_msg(entry_point, true));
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
            let target_sm = ShaderSmArch::from_u32(cur.u32()?).map_err(|e| e.to_error_string())?;
            let compiler_id = cur.u64()?;
            let toolchain_sha256 = cur.hash32()?;
            let format_version = cur.u32()?;
            let entry_count = cur.u32()?;
            let count = entry_count as usize;
            if count == 0 || count > MAX_MANIFEST_ENTRIES {
                let mut s = String::with_capacity(40);
                s.push_str("manifest entry count ");
                push_u64_dec(&mut s, count as u64);
                s.push_str(" out of range");
                return Err(s);
            }
            let offline_linux_free = cur.bool()?;
            if format_version != 2 {
                return Err(ShaderPackStoreError::InvalidFormatVersion {
                    expected: 2,
                    got: format_version,
                }
                .to_error_string());
            }
            if compiler_id == 0 {
                return Err(ShaderPackStoreError::CompilerIdUnpinnedOrZero.to_error_string());
            }
            if !offline_linux_free {
                return Err(ShaderPackStoreError::LinuxDependencyPresent.to_error_string());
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

                validate_entry_identifier(entry_point)
                    .map_err(|e| err_entry_id_msg(entry_point, e, true))?;
                if entry_hash != fnv1a64(entry_point.as_bytes()) {
                    return Err(err_entry_hash_mismatch_msg(entry_point, true));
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
        other => {
            let mut s = String::with_capacity(36);
            s.push_str("invalid optional manifest tag ");
            push_u64_dec(&mut s, u64::from(other));
            Err(s)
        }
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
        let mut s = String::with_capacity(40);
        s.push_str("unsupported shader store version ");
        push_u64_dec(&mut s, u64::from(version));
        return Err(s);
    }
    let generation = cur.u64()?;
    let pinned_compiler_id = cur.u64()?;
    let promotions = cur.u64()?;
    let rollbacks = cur.u64()?;
    let slot_count = cur.u32()? as usize;
    if slot_count != 3 {
        let mut s = String::with_capacity(40);
        s.push_str("expected 3 SM matrix slots, got ");
        push_u64_dec(&mut s, slot_count as u64);
        return Err(s);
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
        let sm = ShaderSmArch::from_u32(sm_raw).map_err(|e| e.to_error_string())?;
        let idx = sm.matrix_index();
        if seen[idx] {
            let mut s = String::with_capacity(32);
            s.push_str("duplicate SM matrix slot ");
            s.push_str(sm.name());
            return Err(s);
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
        .map_err(|e| e.to_error_string())?;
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
            return Err(err_range_pair_msg(
                "shader store string len ",
                len as u64,
                " > ",
                max_len as u64,
            ));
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

#[cold]
fn warn_bank_header(bank: usize, path: &str, suffix: &str) -> String {
    let mut s = String::with_capacity(48 + path.len() + suffix.len());
    s.push_str("bank ");
    push_u64_dec(&mut s, bank as u64);
    s.push_str(" (");
    s.push_str(path);
    s.push_str(") ");
    s.push_str(suffix);
    s
}

/// Loads `/esp/CRANSHD0.DAT` and `/esp/CRANSHD1.DAT`, verifies `CRNSHD01` headers, CRC32s, and
/// manifest coherence, and returns the highest-generation valid bank (automatically surviving a
/// single torn-write or corrupt bank).
pub fn restore_store_from<IO: ShaderStoreIo>(
    io: &IO,
    fallback_compiler_id: u64,
) -> RestoredShaderStore {
    let mut best: Option<(usize, u64, Vec<u8>)> = None;
    let mut unreadable_banks = 0usize;
    let mut corrupt_banks = 0usize;
    let mut warnings = Vec::new();
    for (bank, path) in SHADER_STORE_BANKS.iter().enumerate() {
        match io.read_bank(path) {
            Ok(Some(raw)) => match ShaderPackStore::decode_ref(&raw) {
                Ok(view) => {
                    if fallback_compiler_id != 0
                        && view.pinned_compiler_id != 0
                        && view.pinned_compiler_id != fallback_compiler_id
                    {
                        corrupt_banks += 1;
                        let mut w = warn_bank_header(bank, path, "compiler_id ");
                        push_hex_u64_0x16(&mut w, view.pinned_compiler_id);
                        w.push_str(" != pinned ");
                        push_hex_u64_0x16(&mut w, fallback_compiler_id);
                        warnings.push(w);
                        continue;
                    }
                    let take = match &best {
                        None => true,
                        Some((_, cur_gen, _)) => view.generation > *cur_gen,
                    };
                    if take {
                        let generation = view.generation;
                        best = Some((bank, generation, raw));
                    }
                }
                Err(err) => {
                    corrupt_banks += 1;
                    let mut w = warn_bank_header(bank, path, "invalid: ");
                    w.push_str(&err);
                    warnings.push(w);
                }
            },
            Ok(None) => {}
            Err(err) => {
                unreadable_banks += 1;
                let mut w = warn_bank_header(bank, path, "read failed: ");
                w.push_str(&err);
                warnings.push(w);
            }
        }
    }
    match best {
        Some((bank, _, raw)) => {
            let store = ShaderPackStore::decode_ref(&raw)
                .expect("winning bank already validated")
                .to_owned_store();
            RestoredShaderStore {
                store,
                active_bank: Some(bank),
                unreadable_banks,
                corrupt_banks,
                warnings,
            }
        }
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

#[cold]
fn err_reconcile_msg(cause: &str, prefix: &str, bank: usize, mid: &str, tail_num: Option<u64>, extra: Option<&str>) -> String {
    let mut s = String::with_capacity(cause.len() + prefix.len() + mid.len() + 48);
    s.push_str(cause);
    s.push_str(prefix);
    push_u64_dec(&mut s, bank as u64);
    s.push_str(mid);
    if let Some(n) = tail_num {
        push_u64_dec(&mut s, n);
    }
    if let Some(ex) = extra {
        s.push_str(ex);
    }
    s
}

#[cold]
fn err_dest_bank_msg(target_name: &str, prefix: &str, mid: &str, err_detail: Option<&str>) -> String {
    let mut s = String::with_capacity(prefix.len() + target_name.len() + mid.len() + err_detail.map_or(0, str::len));
    s.push_str(prefix);
    s.push_str(target_name);
    s.push_str(mid);
    if let Some(d) = err_detail {
        s.push_str(d);
    }
    s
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
            return Err(ShaderStorePersistError::Ambiguous(err_reconcile_msg(
                &cause,
                "; destination bank ",
                target_bank,
                " holds unconfirmed generation ",
                Some(parsed.generation),
                None,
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
        return Err(ShaderStorePersistError::Ambiguous(err_reconcile_msg(
            &cause,
            "; reconciliation could not verify target bank ",
            target_bank,
            "",
            None,
            None,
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
                    Ok(parsed) => {
                        let mut s = err_reconcile_msg(
                            &cause,
                            "; prior bank ",
                            prev_bank,
                            " generation ",
                            Some(parsed.generation),
                            Some(" != expected "),
                        );
                        push_u64_dec(&mut s, attempt.expected_prev_gen);
                        Err(ShaderStorePersistError::Ambiguous(s))
                    }
                    Err(err) => {
                        let mut s = err_reconcile_msg(
                            &cause,
                            "; prior bank ",
                            prev_bank,
                            " invalid during reconciliation: ",
                            None,
                            None,
                        );
                        s.push_str(&err);
                        Err(ShaderStorePersistError::Ambiguous(s))
                    }
                },
                Ok(None) => Err(ShaderStorePersistError::Ambiguous(err_reconcile_msg(
                    &cause,
                    "; prior bank ",
                    prev_bank,
                    " missing during reconciliation",
                    None,
                    None,
                ))),
                Err(err) => Err(ShaderStorePersistError::Ambiguous(err_reconcile_msg(
                    &cause,
                    "; prior bank ",
                    prev_bank,
                    " unreadable during reconciliation: ",
                    None,
                    Some(&err),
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
                    Ok(parsed) => Err(ShaderStorePersistError::Ambiguous(err_reconcile_msg(
                        &cause,
                        "; sibling bank ",
                        other_bank,
                        " holds unexpected generation ",
                        Some(parsed.generation),
                        None,
                    ))),
                },
                Err(err) => Err(ShaderStorePersistError::Ambiguous(err_reconcile_msg(
                    &cause,
                    "; sibling bank ",
                    other_bank,
                    " unreadable during reconciliation: ",
                    None,
                    Some(&err),
                ))),
            }
        }
    }
}

/// Crash-safely commits `staged` to the inactive bank (`1 - active_bank`), reusing `encoded`
/// across commits to avoid per-commit serialization buffer allocations.
pub fn commit_store_to_with_buf<IO: ShaderStoreIo>(
    io: &IO,
    staged: &ShaderPackStore,
    expected_prev_gen: u64,
    active_bank: Option<usize>,
    encoded: &mut Vec<u8>,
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
                let mut s = String::with_capacity(64);
                s.push_str("destination bank ");
                push_u64_dec(&mut s, target_bank as u64);
                s.push_str(" holds newer generation ");
                push_u64_dec(&mut s, parsed.generation);
                s.push_str(" > ");
                push_u64_dec(&mut s, expected_prev_gen);
                return Err(ShaderStorePersistError::AbortedClean(s));
            }
        }
        Ok(None) => {}
        Err(err) => {
            let mut s = String::with_capacity(64 + err.len());
            s.push_str("destination bank ");
            push_u64_dec(&mut s, target_bank as u64);
            s.push_str(" preflight read failed: ");
            s.push_str(&err);
            return Err(ShaderStorePersistError::AbortedClean(s));
        }
    }

    let next_gen = expected_prev_gen.checked_add(1).ok_or_else(|| {
        ShaderStorePersistError::AbortedClean(String::from("shader store generation overflow"))
    })?;
    staged
        .encode_with_generation_into(next_gen, encoded)
        .map_err(ShaderStorePersistError::AbortedClean)?;

    let mut attempt = WriteAttempt {
        target_bank,
        active_bank,
        expected_prev_gen,
        expected_next_gen: next_gen,
        staged,
        encoded: encoded.as_slice(),
        recover_if_committed: true,
    };

    if let Err(write_err) = io.write_bank(target_name, encoded.as_slice()) {
        return reconcile_after_write(
            io,
            &attempt,
            err_dest_bank_msg(target_name, "write to ", " failed: ", Some(&write_err)),
        );
    }

    match io.read_bank(target_name) {
        Ok(Some(read_back)) if read_back == *encoded => Ok((target_bank, next_gen)),
        Ok(Some(_)) => {
            attempt.recover_if_committed = false;
            reconcile_after_write(
                io,
                &attempt,
                err_dest_bank_msg(target_name, "destination bank ", " readback mismatch", None),
            )
        }
        Ok(None) => {
            attempt.recover_if_committed = false;
            reconcile_after_write(
                io,
                &attempt,
                err_dest_bank_msg(
                    target_name,
                    "destination bank ",
                    " missing on readback",
                    None,
                ),
            )
        }
        Err(read_err) => reconcile_after_write(
            io,
            &attempt,
            err_dest_bank_msg(
                target_name,
                "destination bank ",
                " readback failed: ",
                Some(&read_err),
            ),
        ),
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
    let mut encoded = Vec::new();
    commit_store_to_with_buf(io, staged, expected_prev_gen, active_bank, &mut encoded)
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
    let prev_gen = store.generation;
    let prev_compiler_id = store.pinned_compiler_id;
    let prev_active_slot = store.slot(expected_sm).active_slot;
    if store.pinned_compiler_id == 0 {
        store.pinned_compiler_id = manifest.compiler_id;
    }
    {
        let slot = store.slot_mut(expected_sm);
        slot.recovery = Some(manifest);
        if slot.active_slot == ActivePackSlot::Empty {
            slot.active_slot = ActivePackSlot::Recovery;
        }
    }
    match commit_store_to(io, store, prev_gen, *active_bank) {
        Ok((bank, new_gen)) => {
            store.generation = new_gen;
            *active_bank = Some(bank);
            Ok(bank)
        }
        Err(err) => {
            store.pinned_compiler_id = prev_compiler_id;
            let slot = store.slot_mut(expected_sm);
            slot.recovery = None;
            slot.active_slot = prev_active_slot;
            Err(err.into())
        }
    }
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
    let prev_gen = store.generation;
    let prev_compiler_id = store.pinned_compiler_id;
    let prev_active_slot = store.slot(expected_sm).active_slot;
    if store.pinned_compiler_id == 0 {
        store.pinned_compiler_id = manifest.compiler_id;
    }
    let prev_candidate = {
        let slot = store.slot_mut(expected_sm);
        let old = slot.candidate.replace(manifest);
        if trial {
            slot.active_slot = ActivePackSlot::Candidate;
        }
        old
    };
    match commit_store_to(io, store, prev_gen, *active_bank) {
        Ok((bank, new_gen)) => {
            store.generation = new_gen;
            *active_bank = Some(bank);
            Ok(bank)
        }
        Err(err) => {
            store.pinned_compiler_id = prev_compiler_id;
            let slot = store.slot_mut(expected_sm);
            slot.candidate = prev_candidate;
            slot.active_slot = prev_active_slot;
            Err(err.into())
        }
    }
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
        .as_ref()
        .ok_or(ShaderPackStoreError::NoCandidateStaged(sm))?;
    let candidate_pack_sha256 = candidate.pack_sha256;

    let verify_res = (|| -> Result<(), ShaderPackStoreError> {
        verify_pack_admission(store, sm, candidate, pack_bytes)?;
        if let Some(captures) = reproducible_builds {
            let report = verify_reproducible_pack_builds(captures)?;
            if report.target_sm != sm {
                return Err(ShaderPackStoreError::SmMismatch {
                    expected: sm.as_u32(),
                    got: report.target_sm.as_u32(),
                });
            }
            if report.pack_sha256 != candidate_pack_sha256 {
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

    let prev_gen = store.generation;
    let prev_promotions = store.promotions;
    let prev_active_slot = store.slot(sm).active_slot;
    let prev_stable = {
        let slot = store.slot_mut(sm);
        let old_stable = slot.stable.take();
        slot.stable = slot.candidate.take();
        slot.active_slot = ActivePackSlot::Stable;
        old_stable
    };
    store.promotions = store.promotions.saturating_add(1);
    match commit_store_to(io, store, prev_gen, *active_bank) {
        Ok((bank, new_gen)) => {
            store.generation = new_gen;
            *active_bank = Some(bank);
            Ok(bank)
        }
        Err(err) => {
            store.promotions = prev_promotions;
            let slot = store.slot_mut(sm);
            slot.candidate = slot.stable.take();
            slot.stable = prev_stable;
            slot.active_slot = prev_active_slot;
            Err(err.into())
        }
    }
}

/// Atomically rolls back `sm` one trust tier (`Candidate -> Stable`, or `Stable -> Recovery`) and
/// persists the rollback durably across alternating ESP banks while preserving `Recovery`.
pub fn rollback_sm_tx<IO: ShaderStoreIo>(
    io: &IO,
    store: &mut ShaderPackStore,
    active_bank: &mut Option<usize>,
    sm: ShaderSmArch,
) -> Result<(ActivePackSlot, usize), ShaderPackStoreError> {
    let prev_gen = store.generation;
    let prev_rollbacks = store.rollbacks;
    let (drop_candidate, next_active) = {
        let slot = store.slot(sm);
        if slot.candidate.is_some() || slot.active_slot == ActivePackSlot::Candidate {
            if slot.stable.is_some() {
                (true, ActivePackSlot::Stable)
            } else if slot.recovery.is_some() {
                (true, ActivePackSlot::Recovery)
            } else {
                return Err(ShaderPackStoreError::NoRollbackTarget(sm));
            }
        } else if slot.stable.is_some() {
            if slot.recovery.is_none() {
                return Err(ShaderPackStoreError::NoRollbackTarget(sm));
            }
            (false, ActivePackSlot::Recovery)
        } else {
            return Err(ShaderPackStoreError::NoRollbackTarget(sm));
        }
    };
    let prev_active_slot = store.slot(sm).active_slot;
    let removed_manifest = {
        let slot = store.slot_mut(sm);
        let removed = if drop_candidate {
            slot.candidate.take()
        } else {
            slot.stable.take()
        };
        slot.active_slot = next_active;
        removed
    };
    store.rollbacks = store.rollbacks.saturating_add(1);
    match commit_store_to(io, store, prev_gen, *active_bank) {
        Ok((bank, new_gen)) => {
            store.generation = new_gen;
            *active_bank = Some(bank);
            Ok((next_active, bank))
        }
        Err(err) => {
            store.rollbacks = prev_rollbacks;
            let slot = store.slot_mut(sm);
            if drop_candidate {
                slot.candidate = removed_manifest;
            } else {
                slot.stable = removed_manifest;
            }
            slot.active_slot = prev_active_slot;
            Err(err.into())
        }
    }
}
