#![forbid(unsafe_code)]
//! Track F Level 4 (`#173`): independent toolchain bootstrap, minimal auditable Stage-0 seed
//! verification, Wheeler's Diverse Double-Compilation (DDC) verifier, end-to-end seed-to-production
//! provenance auditing, and a CRC32-authenticated `CRNDDC01` certificate ledger.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::elf;

/// Binary magic header for the CRC32-authenticated DDC certificate ledger.
pub const DDC_CERT_MAGIC: &[u8; 8] = b"CRNDDC01";
/// Current wire format version for `CRNDDC01` certificate ledgers.
pub const DDC_CERT_VERSION: u32 = 1;
/// Hard auditability binary ceiling for an independent minimal Stage-0 seed (64 KiB).
pub const MAX_STAGE0_SEED_BYTES: usize = 64 * 1024;
/// Maximum retained certificates in a bounded [`DdcCertificateLedger`].
pub const MAX_DDC_CERTIFICATES: usize = 64;
/// Maximum encoded wire size of a single `CRNDDC01` ledger blob.
pub const MAX_DDC_LEDGER_BYTES: usize = 128 * 1024;
/// Maximum test-corpus cases attached to a DDC stage output.
pub const MAX_DDC_TEST_CORPUS: usize = 64;
/// Maximum byte length of metadata label strings.
pub const MAX_DDC_TEXT_LEN: usize = 128;
/// Maximum byte length of optional binary diff prefix samples on stage outputs.
pub const MAX_BINARY_SAMPLE_BYTES: usize = 256;
/// Maximum stages allowed in an end-to-end bootstrap provenance chain.
pub const MAX_CHAIN_STAGES: usize = 8;

const ZERO_HASH: [u8; 32] = [0u8; 32];
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_R: u32 = 4;

/// Declared minimal instruction-set subset permitted for a human-auditable Stage-0 seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SeedIsaSubset {
    /// Minimal `hex0`-style machine-code monitor using base integer instructions only.
    Hex0Minimal = 1,
    /// Baseline integer x86-64 without SIMD or vector extensions.
    X86_64Base = 2,
    /// Baseline x86-64 with SSE2 scalar floating-point support.
    X86_64Sse2 = 3,
}

impl SeedIsaSubset {
    /// Canonical lowercase label for diagnostics and transcript hashing.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hex0Minimal => "hex0_minimal",
            Self::X86_64Base => "x86_64_base",
            Self::X86_64Sse2 => "x86_64_sse2",
        }
    }

    /// Decodes an ISA subset discriminant from its wire byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Hex0Minimal),
            2 => Some(Self::X86_64Base),
            3 => Some(Self::X86_64Sse2),
            _ => None,
        }
    }
}

/// Specification of a minimal auditable Stage-0 bootstrap seed candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinimalSeedSpec {
    /// Human-readable seed identifier (e.g., `"cranos-stage0-hex0"`).
    pub seed_name: String,
    /// Independent origin lineage identifier (e.g., `"cleanroom-stage0"`).
    pub origin_lineage: String,
    /// Declared minimal ISA subset audited for this seed binary.
    pub isa_subset: SeedIsaSubset,
    /// SHA-256 digest of the human-audited Stage-0 source text.
    pub source_sha256: [u8; 32],
    /// Expected SHA-256 digest of the static Stage-0 ELF64 binary bytes.
    pub expected_binary_sha256: [u8; 32],
    /// Expected deterministic source-to-machine-bytes transcript hash.
    pub transcript_sha256: [u8; 32],
    /// Raw static x86-64 ELF64 binary bytes (`<= 64 KiB`).
    pub binary_bytes: Vec<u8>,
}

/// Verified audit report emitted by [`audit_minimal_seed`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedAuditReport {
    /// Verified seed identifier.
    pub seed_name: String,
    /// Verified independent origin lineage.
    pub origin_lineage: String,
    /// Declared minimal ISA subset.
    pub isa_subset: SeedIsaSubset,
    /// Verified binary length in bytes (`<= MAX_STAGE0_SEED_BYTES`).
    pub binary_bytes_len: usize,
    /// Number of static `PT_LOAD` segments present in the seed ELF64.
    pub load_segment_count: usize,
    /// Verified ELF64 entry virtual address.
    pub entry_vaddr: u64,
    /// SHA-256 digest of the audited Stage-0 source.
    pub source_sha256: [u8; 32],
    /// Verified SHA-256 digest of the Stage-0 binary.
    pub binary_sha256: [u8; 32],
    /// Verified reproducible source-to-machine-bytes transcript hash.
    pub transcript_sha256: [u8; 32],
}

/// Identity of one parent compiler seed participating in Wheeler's Diverse Double-Compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcSeedToolchain {
    /// Human-readable compiler name (e.g., `"stage0-cleanroom"` or `"host-rustc"`).
    pub name: String,
    /// Independent toolchain lineage family; trusted and untrusted seeds must have distinct lineages.
    pub origin_lineage: String,
    /// SHA-256 digest of the seed compiler binary.
    pub compiler_sha256: [u8; 32],
    /// Target triple produced by this seed compiler (e.g., `"x86_64-unknown-cranos"`).
    pub target_triple: String,
}

/// Deterministic test-corpus execution record validating compiled compiler behavior.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcCorpusCase {
    /// Unique test case name within the corpus.
    pub name: String,
    /// SHA-256 digest of the test source/input program.
    pub input_sha256: [u8; 32],
    /// SHA-256 digest of the compiled binary or execution output.
    pub output_sha256: [u8; 32],
}

/// Output artifact of one DDC compilation stage (`c_T`, `c_U`, `c_TT`, or `c_UT`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcStageOutput {
    /// SHA-256 digest of the parent compiler binary that executed this build.
    pub parent_compiler_sha256: [u8; 32],
    /// SHA-256 digest of the pinned compiler source tree `s_A` compiled in this stage.
    pub source_tree_sha256: [u8; 32],
    /// SHA-256 digest of the compiler binary emitted by this stage.
    pub compiler_sha256: [u8; 32],
    /// Exact byte length of the compiler binary emitted by this stage.
    pub compiler_size_bytes: u64,
    /// Optional leading byte sample (up to [`MAX_BINARY_SAMPLE_BYTES`]) for exact diff diagnostics.
    pub binary_sample: Vec<u8>,
    /// Deterministic test-corpus results emitted by executing this compiled compiler.
    pub corpus_cases: Vec<DdcCorpusCase>,
}

impl DdcStageOutput {
    /// Computes the deterministic SHA-256 digest over all attached test-corpus cases.
    pub fn corpus_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"CRNDDC01:CORPUS");
        hasher.update((self.corpus_cases.len() as u64).to_le_bytes());
        for case in &self.corpus_cases {
            hasher.update((case.name.len() as u32).to_le_bytes());
            hasher.update(case.name.as_bytes());
            hasher.update(case.input_sha256);
            hasher.update(case.output_sha256);
        }
        hasher.finalize().into()
    }
}

/// Complete two-stage Diverse Double-Compilation run comparing a trusted diverse seed `T` against
/// an untrusted candidate parent compiler `U` on the same pinned source closure `s_A`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcRunArtifact {
    /// SHA-256 digest of the pinned compiler source tree `s_A`.
    pub source_tree_sha256: [u8; 32],
    /// Independent diverse trusted seed toolchain `T`.
    pub seed_trusted: DdcSeedToolchain,
    /// Untrusted candidate parent compiler `U` being audited for backdoors.
    pub seed_untrusted: DdcSeedToolchain,
    /// Stage 1 output `c_T = compile(T, s_A)`.
    pub stage1_trusted: DdcStageOutput,
    /// Stage 1 output `c_U = compile(U, s_A)`.
    pub stage1_untrusted: DdcStageOutput,
    /// Stage 2 output `c_TT = compile(c_T, s_A)`.
    pub stage2_trusted: DdcStageOutput,
    /// Stage 2 output `c_UT = compile(c_U, s_A)`.
    pub stage2_untrusted: DdcStageOutput,
}

/// Diagnostic payload emitted whenever Stage-2 DDC outputs fail to converge bit-for-bit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcDivergenceInfo {
    /// SHA-256 digest of Stage-2 trusted output `c_TT`.
    pub stage2_trusted_sha256: [u8; 32],
    /// SHA-256 digest of Stage-2 untrusted output `c_UT`.
    pub stage2_untrusted_sha256: [u8; 32],
    /// Byte size of Stage-2 trusted output `c_TT`.
    pub stage2_trusted_size: u64,
    /// Byte size of Stage-2 untrusted output `c_UT`.
    pub stage2_untrusted_size: u64,
    /// First differing byte offset observed in binary samples (or digest byte offset fallback).
    pub first_diff_offset: Option<usize>,
    /// Whether the Stage-2 test-corpus execution digests matched despite binary divergence.
    pub corpus_digests_match: bool,
    /// Human-readable diagnostic summary of the suspected divergence.
    pub reason: String,
}

/// Cryptographic verdict returned by [`verify_ddc_proof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DdcVerdict {
    /// Bit-exact Stage-2 convergence (`c_TT == c_UT`) with matching test-corpus execution digests.
    VerifiedClean {
        /// Converged SHA-256 digest shared by `c_TT` and `c_UT`.
        converged_compiler_sha256: [u8; 32],
        /// `true` when Stage-1 outputs differed (`c_T != c_U`) yet converged at Stage 2.
        stage1_diverged_as_expected: bool,
        /// Converged deterministic test-corpus digest.
        corpus_digest: [u8; 32],
        /// Domain-separated SHA-256 proof digest binding seeds, Stage 1, Stage 2, and corpus.
        proof_digest: [u8; 32],
    },
    /// Stage-2 outputs diverged (`c_TT != c_UT` or corpus mismatch): Trusting-Trust trojan signature.
    TrojanSuspectedDivergence(DdcDivergenceInfo),
}

/// Stage position in an end-to-end seed-to-production compiler bootstrap chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum BootstrapChainStage {
    /// Minimal audited Stage-0 seed binary (`<= 64 KiB`, zero dynamic imports).
    Stage0MinimalSeed = 0,
    /// Intermediate bootstrap compiler built directly by the Stage-0 seed.
    Stage1Intermediate = 1,
    /// DDC-verified self-hosting compiler whose output converged bit-for-bit across diverse seeds.
    Stage2DdcVerified = 2,
    /// Final production CranOS Rust compiler built by the DDC-verified compiler.
    ProductionRustc = 3,
}

impl BootstrapChainStage {
    /// Canonical lowercase stage identifier string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stage0MinimalSeed => "stage0_minimal_seed",
            Self::Stage1Intermediate => "stage1_intermediate",
            Self::Stage2DdcVerified => "stage2_ddc_verified",
            Self::ProductionRustc => "production_rustc",
        }
    }
}

/// One provenance link in the seed-to-production bootstrap chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapChainLink {
    /// Stage role of this link.
    pub stage: BootstrapChainStage,
    /// Human-readable description of the stage build.
    pub label: String,
    /// SHA-256 of the parent compiler (or Stage-0 transcript digest for [`BootstrapChainStage::Stage0MinimalSeed`]).
    pub parent_compiler_sha256: [u8; 32],
    /// SHA-256 of the pinned source input compiled at this stage.
    pub source_sha256: [u8; 32],
    /// SHA-256 of the compiler binary produced by this stage.
    pub output_compiler_sha256: [u8; 32],
}

/// Verified end-to-end provenance report produced by [`audit_bootstrap_chain`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapChainAudit {
    /// SHA-256 digest of the audited minimal Stage-0 seed binary.
    pub stage0_seed_sha256: [u8; 32],
    /// SHA-256 digest of the DDC-verified Stage-2 compiler.
    pub ddc_verified_sha256: [u8; 32],
    /// SHA-256 digest of the final production compiler.
    pub production_compiler_sha256: [u8; 32],
    /// Number of contiguous verified links in the chain.
    pub link_count: usize,
    /// Domain-separated SHA-256 digest committing the full ordered provenance chain.
    pub chain_digest: [u8; 32],
}

/// Immutable verified certificate stored in [`DdcCertificateLedger`] (`CRNDDC01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcCertificate {
    /// Monotonic sequence number assigned by the ledger.
    pub cert_seq: u64,
    /// Monotonic timestamp (ns) when the certificate was recorded.
    pub timestamp_ns: u64,
    /// Trusted diverse seed name.
    pub seed_trusted_name: String,
    /// Untrusted parent compiler name.
    pub seed_untrusted_name: String,
    /// Trusted seed origin lineage.
    pub seed_trusted_lineage: String,
    /// Untrusted parent compiler origin lineage.
    pub seed_untrusted_lineage: String,
    /// Audited Stage-0 minimal seed binary SHA-256.
    pub stage0_binary_sha256: [u8; 32],
    /// Pinned compiler source tree `s_A` SHA-256.
    pub source_tree_sha256: [u8; 32],
    /// Stage-1 trusted output `c_T` SHA-256.
    pub stage1_trusted_sha256: [u8; 32],
    /// Stage-1 untrusted output `c_U` SHA-256.
    pub stage1_untrusted_sha256: [u8; 32],
    /// Converged Stage-2 compiler SHA-256.
    pub converged_compiler_sha256: [u8; 32],
    /// Final production compiler SHA-256 from the audited bootstrap chain.
    pub production_compiler_sha256: [u8; 32],
    /// Deterministic Stage-2 test-corpus digest.
    pub corpus_digest: [u8; 32],
    /// Domain-separated DDC proof digest.
    pub proof_digest: [u8; 32],
    /// Domain-separated seed-to-production chain digest.
    pub chain_digest: [u8; 32],
    /// Whether Stage-1 outputs differed across the two diverse seeds.
    pub stage1_diverged: bool,
}

/// Fail-closed error returned by Stage-0 seed auditing, DDC verification, chain auditing, or ledger I/O.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DdcError {
    /// A required field was empty, zeroed, or exceeded its byte ceiling.
    InvalidField {
        /// Name of the invalid field.
        field: &'static str,
        /// Explanation of the violation.
        reason: &'static str,
    },
    /// Stage-0 seed binary exceeded the strict 64 KiB auditability ceiling.
    SeedExceedsSizeCeiling {
        /// Actual byte size of the seed binary.
        actual: usize,
        /// Hard maximum ceiling ([`MAX_STAGE0_SEED_BYTES`]).
        max: usize,
    },
    /// Stage-0 seed binary bytes did not match `expected_binary_sha256`.
    BinaryDigestMismatch {
        /// Expected SHA-256 digest.
        expected: [u8; 32],
        /// Computed SHA-256 digest.
        actual: [u8; 32],
    },
    /// Stage-0 source-to-machine-bytes transcript hash did not reproduce.
    TranscriptHashMismatch {
        /// Expected transcript SHA-256 digest.
        expected: [u8; 32],
        /// Recomputed transcript SHA-256 digest.
        actual: [u8; 32],
    },
    /// Stage-0 seed binary failed static ELF64 structural validation.
    MalformedSeedElf(String),
    /// Stage-0 seed binary attempted dynamic linking (`ET_DYN`, `PT_DYNAMIC`, or `PT_INTERP`).
    DynamicImportsForbidden(&'static str),
    /// Trusted and untrusted DDC seeds were not genuinely diverse (identical binary or lineage).
    InsufficientSeedDiversity(&'static str),
    /// Trusted and untrusted DDC seeds targeted different triples.
    TargetTripleMismatch {
        /// Target triple of trusted seed.
        trusted: String,
        /// Target triple of untrusted seed.
        untrusted: String,
    },
    /// A DDC stage compiled a different source tree than `run.source_tree_sha256`.
    SourceTreeMismatch {
        /// Stage label whose source hash did not match.
        stage: &'static str,
    },
    /// Parent-compiler SHA-256 link did not match the preceding seed or Stage-1 output.
    BrokenProvenanceLink {
        /// Stage label with the broken parent digest.
        stage: &'static str,
    },
    /// Stage-2 DDC output omitted required test-corpus cases.
    EmptyTestCorpus,
    /// Stage-2 test corpus exceeded [`MAX_DDC_TEST_CORPUS`] or contained duplicate case names.
    InvalidTestCorpus(&'static str),
    /// Bootstrap chain audit refused to accept an unverified or divergent DDC verdict.
    UnverifiedDdcStage,
    /// Seed-to-production chain failed stage ordering, anchor, or parent->child linkage checks.
    BrokenChainLink {
        /// Zero-based index in the chain where verification failed.
        stage_index: usize,
        /// Reason for rejection.
        reason: &'static str,
    },
    /// Encoded `CRNDDC01` ledger exceeded [`MAX_DDC_LEDGER_BYTES`].
    LedgerTooLarge {
        /// Attempted encoded size in bytes.
        actual: usize,
        /// Hard wire ceiling.
        max: usize,
    },
    /// `CRNDDC01` binary ledger failed magic, version, CRC32, or bounds validation.
    CorruptCertificateLedger(&'static str),
}

impl fmt::Display for DdcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Summary produced by [`run_selftest`] exercising every DDC and seed-audit invariant.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcSelftestReport {
    /// `true` if every selftest invariant passed.
    pub ok: bool,
    /// Number of independent verification checks passed.
    pub checks_passed: u32,
    /// Verified Stage-0 minimal seed size in bytes.
    pub stage0_seed_bytes: usize,
    /// Whether the clean Wheeler DDC run diverged at Stage 1 and converged bit-for-bit at Stage 2.
    pub clean_ddc_verified: bool,
    /// Whether the simulated Ken Thompson Trusting-Trust trojan was caught by Stage-2 divergence.
    pub trojan_detected: bool,
    /// Whether the full 4-stage seed-to-production chain passed contiguous provenance auditing.
    pub chain_audited: bool,
    /// Whether `CRNDDC01` CRC32 tamper detection and two-bank recovery succeeded.
    pub ledger_crc_verified: bool,
    /// Converged Stage-2 compiler SHA-256 from the clean selftest proof.
    pub converged_compiler_sha256: [u8; 32],
    /// Optional failure message when `ok == false`.
    pub error: Option<String>,
}

/// Computes the deterministic SHA-256 digest of a byte slice.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// Computes the deterministic source-to-machine-bytes transcript hash for a Stage-0 minimal seed.
pub fn compute_seed_transcript_hash(
    source_sha256: [u8; 32],
    binary_sha256: [u8; 32],
    isa_subset: SeedIsaSubset,
    build_transcript: &[u8],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"CRNDDC01:SEED_TRANSCRIPT");
    hasher.update(source_sha256);
    hasher.update(binary_sha256);
    hasher.update([isa_subset as u8]);
    hasher.update((build_transcript.len() as u64).to_le_bytes());
    hasher.update(build_transcript);
    hasher.finalize().into()
}

/// Writes a minimal valid static x86-64 `ET_EXEC` ELF64 binary with one RX `PT_LOAD` segment and
/// zero dynamic imports directly into `out`, reusing existing capacity with zero allocations.
pub fn build_minimal_static_seed_elf_into(code: &[u8], entry_vaddr: u64, out: &mut Vec<u8>) {
    const HDR_SIZE: usize = 64;
    const PHDR_SIZE: usize = 56;
    const CODE_OFF: usize = HDR_SIZE + PHDR_SIZE;
    let code_len = code.len().max(1);
    let total = CODE_OFF + code_len;
    out.clear();
    out.resize(total, 0);

    // ELF64 header (ET_EXEC, EM_X86_64, 1 program header).
    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    out[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    out[24..32].copy_from_slice(&entry_vaddr.to_le_bytes());
    out[32..40].copy_from_slice(&(HDR_SIZE as u64).to_le_bytes()); // e_phoff
    out[52..54].copy_from_slice(&(HDR_SIZE as u16).to_le_bytes()); // e_ehsize
    out[54..56].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes()); // e_phentsize
    out[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // Single PT_LOAD RX segment mapped at entry_vaddr.
    let ph = HDR_SIZE;
    out[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
    out[ph + 4..ph + 8].copy_from_slice(&(PF_R | PF_X).to_le_bytes());
    out[ph + 8..ph + 16].copy_from_slice(&(CODE_OFF as u64).to_le_bytes());
    out[ph + 16..ph + 24].copy_from_slice(&entry_vaddr.to_le_bytes());
    out[ph + 24..ph + 32].copy_from_slice(&entry_vaddr.to_le_bytes());
    out[ph + 32..ph + 40].copy_from_slice(&(code_len as u64).to_le_bytes());
    out[ph + 40..ph + 48].copy_from_slice(&(code_len as u64).to_le_bytes());
    out[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());

    if code.is_empty() {
        out[CODE_OFF] = 0xC3; // ret
    } else {
        out[CODE_OFF..CODE_OFF + code.len()].copy_from_slice(code);
    }
}

/// Builds a minimal valid static x86-64 `ET_EXEC` ELF64 binary with one RX `PT_LOAD` segment and
/// zero dynamic imports (useful for deterministic Stage-0 seed selftests and integration tests).
pub fn build_minimal_static_seed_elf(code: &[u8], entry_vaddr: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(120 + code.len().max(1));
    build_minimal_static_seed_elf_into(code, entry_vaddr, &mut buf);
    buf
}

/// Audits a Stage-0 minimal bootstrap seed into caller-owned `out`, reusing `seed_name` and
/// `origin_lineage` capacities with zero steady-state heap allocations.
pub fn audit_minimal_seed_into(
    spec: &MinimalSeedSpec,
    build_transcript: &[u8],
    out: &mut SeedAuditReport,
) -> Result<(), DdcError> {
    validate_text("seed_name", &spec.seed_name)?;
    validate_text("origin_lineage", &spec.origin_lineage)?;
    validate_non_zero_hash("source_sha256", spec.source_sha256)?;
    validate_non_zero_hash("expected_binary_sha256", spec.expected_binary_sha256)?;
    validate_non_zero_hash("transcript_sha256", spec.transcript_sha256)?;
    if build_transcript.is_empty() {
        return Err(DdcError::InvalidField {
            field: "build_transcript",
            reason: "build transcript must be non-empty",
        });
    }
    if spec.binary_bytes.is_empty() {
        return Err(DdcError::InvalidField {
            field: "binary_bytes",
            reason: "Stage-0 seed binary must be non-empty",
        });
    }
    if spec.binary_bytes.len() > MAX_STAGE0_SEED_BYTES {
        return Err(DdcError::SeedExceedsSizeCeiling {
            actual: spec.binary_bytes.len(),
            max: MAX_STAGE0_SEED_BYTES,
        });
    }

    let actual_binary_sha256 = sha256_bytes(&spec.binary_bytes);
    if actual_binary_sha256 != spec.expected_binary_sha256 {
        return Err(DdcError::BinaryDigestMismatch {
            expected: spec.expected_binary_sha256,
            actual: actual_binary_sha256,
        });
    }

    let actual_transcript = compute_seed_transcript_hash(
        spec.source_sha256,
        actual_binary_sha256,
        spec.isa_subset,
        build_transcript,
    );
    if actual_transcript != spec.transcript_sha256 {
        return Err(DdcError::TranscriptHashMismatch {
            expected: spec.transcript_sha256,
            actual: actual_transcript,
        });
    }

    let img = elf::validate_summary(&spec.binary_bytes).map_err(DdcError::MalformedSeedElf)?;
    if img.dynamic {
        return Err(DdcError::DynamicImportsForbidden(
            "ET_DYN / relocatable seed images are forbidden; Stage-0 seed must be static ET_EXEC",
        ));
    }

    // Walk raw program headers to forbid PT_DYNAMIC / PT_INTERP dynamic loader dependencies.
    let e_phoff = read_u64_le(&spec.binary_bytes, 32)
        .ok_or_else(|| DdcError::MalformedSeedElf(String::from("truncated ELF64 e_phoff field")))?
        as usize;
    let e_phentsize = read_u16_le(&spec.binary_bytes, 54).ok_or_else(|| {
        DdcError::MalformedSeedElf(String::from("truncated ELF64 e_phentsize field"))
    })? as usize;
    let e_phnum = read_u16_le(&spec.binary_bytes, 56)
        .ok_or_else(|| DdcError::MalformedSeedElf(String::from("truncated ELF64 e_phnum field")))?
        as usize;

    for i in 0..e_phnum {
        let ph_off = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(&spec.binary_bytes, ph_off).ok_or_else(|| {
            DdcError::MalformedSeedElf(String::from("truncated ELF64 program header"))
        })?;
        if p_type == PT_DYNAMIC {
            return Err(DdcError::DynamicImportsForbidden(
                "PT_DYNAMIC segment is forbidden in a minimal Stage-0 seed",
            ));
        }
        if p_type == PT_INTERP {
            return Err(DdcError::DynamicImportsForbidden(
                "PT_INTERP dynamic linker reference is forbidden in a minimal Stage-0 seed",
            ));
        }
    }

    out.seed_name.clear();
    out.seed_name.push_str(&spec.seed_name);
    out.origin_lineage.clear();
    out.origin_lineage.push_str(&spec.origin_lineage);
    out.isa_subset = spec.isa_subset;
    out.binary_bytes_len = spec.binary_bytes.len();
    out.load_segment_count = img.load_segment_count;
    out.entry_vaddr = img.entry;
    out.source_sha256 = spec.source_sha256;
    out.binary_sha256 = actual_binary_sha256;
    out.transcript_sha256 = actual_transcript;
    Ok(())
}

/// Audits a Stage-0 minimal bootstrap seed against size ceiling (`<= 64 KiB`),
/// static ELF64, zero dynamic imports (`PT_DYNAMIC`/`PT_INTERP`/`ET_DYN` forbidden), `W^X`,
/// binary digest, and reproducible source-to-machine-bytes transcript invariants.
pub fn audit_minimal_seed(
    spec: &MinimalSeedSpec,
    build_transcript: &[u8],
) -> Result<SeedAuditReport, DdcError> {
    let mut report = SeedAuditReport {
        seed_name: String::new(),
        origin_lineage: String::new(),
        isa_subset: spec.isa_subset,
        binary_bytes_len: 0,
        load_segment_count: 0,
        entry_vaddr: 0,
        source_sha256: [0; 32],
        binary_sha256: [0; 32],
        transcript_sha256: [0; 32],
    };
    audit_minimal_seed_into(spec, build_transcript, &mut report)?;
    Ok(report)
}

/// Evaluates Wheeler's Diverse Double-Compilation (DDC) proof on `run`.
///
/// Enforces true seed diversity (distinct seed binary digests and distinct toolchain lineages),
/// identical pinned compiler source `s_A`, contiguous parent->child provenance across Stage 1 and
/// Stage 2, and bit-exact Stage-2 convergence (`c_TT == c_UT`) with matching corpus execution
/// digests. Explicitly permits `c_T != c_U` at Stage 1 and returns
/// [`DdcVerdict::TrojanSuspectedDivergence`] whenever Stage-2 outputs diverge.
pub fn verify_ddc_proof(run: &DdcRunArtifact) -> Result<DdcVerdict, DdcError> {
    validate_non_zero_hash("source_tree_sha256", run.source_tree_sha256)?;
    validate_seed_toolchain("seed_trusted", &run.seed_trusted)?;
    validate_seed_toolchain("seed_untrusted", &run.seed_untrusted)?;

    if run.seed_trusted.compiler_sha256 == run.seed_untrusted.compiler_sha256 {
        return Err(DdcError::InsufficientSeedDiversity(
            "trusted and untrusted seeds share an identical compiler binary SHA-256",
        ));
    }
    if eq_ascii_trimmed_ignore_case(
        &run.seed_trusted.origin_lineage,
        &run.seed_untrusted.origin_lineage,
    ) {
        return Err(DdcError::InsufficientSeedDiversity(
            "trusted and untrusted seeds share the same toolchain origin lineage",
        ));
    }
    if run.seed_trusted.target_triple != run.seed_untrusted.target_triple {
        return Err(DdcError::TargetTripleMismatch {
            trusted: run.seed_trusted.target_triple.clone(),
            untrusted: run.seed_untrusted.target_triple.clone(),
        });
    }

    validate_stage_output("stage1_trusted", &run.stage1_trusted, false)?;
    validate_stage_output("stage1_untrusted", &run.stage1_untrusted, false)?;
    validate_stage_output("stage2_trusted", &run.stage2_trusted, true)?;
    validate_stage_output("stage2_untrusted", &run.stage2_untrusted, true)?;

    // Every stage must compile the exact same pinned source closure `s_A`.
    for (label, stage) in [
        ("stage1_trusted", &run.stage1_trusted),
        ("stage1_untrusted", &run.stage1_untrusted),
        ("stage2_trusted", &run.stage2_trusted),
        ("stage2_untrusted", &run.stage2_untrusted),
    ] {
        if stage.source_tree_sha256 != run.source_tree_sha256 {
            return Err(DdcError::SourceTreeMismatch { stage: label });
        }
    }

    // Verify exact parent -> child compiler links for both branches of the DDC diamond.
    if run.stage1_trusted.parent_compiler_sha256 != run.seed_trusted.compiler_sha256 {
        return Err(DdcError::BrokenProvenanceLink {
            stage: "stage1_trusted",
        });
    }
    if run.stage1_untrusted.parent_compiler_sha256 != run.seed_untrusted.compiler_sha256 {
        return Err(DdcError::BrokenProvenanceLink {
            stage: "stage1_untrusted",
        });
    }
    if run.stage2_trusted.parent_compiler_sha256 != run.stage1_trusted.compiler_sha256 {
        return Err(DdcError::BrokenProvenanceLink {
            stage: "stage2_trusted",
        });
    }
    if run.stage2_untrusted.parent_compiler_sha256 != run.stage1_untrusted.compiler_sha256 {
        return Err(DdcError::BrokenProvenanceLink {
            stage: "stage2_untrusted",
        });
    }

    let corpus_t = run.stage2_trusted.corpus_digest();
    let corpus_u = run.stage2_untrusted.corpus_digest();
    let corpus_digests_match = corpus_t == corpus_u;

    let binary_match = run.stage2_trusted.compiler_sha256 == run.stage2_untrusted.compiler_sha256
        && run.stage2_trusted.compiler_size_bytes == run.stage2_untrusted.compiler_size_bytes;

    if !binary_match || !corpus_digests_match {
        let first_diff_offset = find_first_diff(
            &run.stage2_trusted.binary_sample,
            &run.stage2_untrusted.binary_sample,
        )
        .or_else(|| {
            find_first_diff(
                &run.stage2_trusted.compiler_sha256,
                &run.stage2_untrusted.compiler_sha256,
            )
        });
        let reason = if !binary_match && corpus_digests_match {
            String::from(
                "Stage-2 compiler binaries diverged (c_TT != c_UT) despite identical test-corpus digests: Trusting-Trust self-replicating backdoor signature",
            )
        } else if !binary_match {
            String::from(
                "Stage-2 compiler binaries and test-corpus digests diverged between diverse seeds",
            )
        } else {
            String::from("Stage-2 test-corpus execution digests diverged between diverse seeds")
        };
        return Ok(DdcVerdict::TrojanSuspectedDivergence(DdcDivergenceInfo {
            stage2_trusted_sha256: run.stage2_trusted.compiler_sha256,
            stage2_untrusted_sha256: run.stage2_untrusted.compiler_sha256,
            stage2_trusted_size: run.stage2_trusted.compiler_size_bytes,
            stage2_untrusted_size: run.stage2_untrusted.compiler_size_bytes,
            first_diff_offset,
            corpus_digests_match,
            reason,
        }));
    }

    let stage1_diverged_as_expected =
        run.stage1_trusted.compiler_sha256 != run.stage1_untrusted.compiler_sha256;
    let converged_compiler_sha256 = run.stage2_trusted.compiler_sha256;

    let mut hasher = Sha256::new();
    hasher.update(b"CRNDDC01:PROOF");
    hasher.update(run.source_tree_sha256);
    hasher.update(run.seed_trusted.compiler_sha256);
    hasher.update(run.seed_untrusted.compiler_sha256);
    hasher.update(run.stage1_trusted.compiler_sha256);
    hasher.update(run.stage1_untrusted.compiler_sha256);
    hasher.update(converged_compiler_sha256);
    hasher.update(corpus_t);
    let proof_digest: [u8; 32] = hasher.finalize().into();

    Ok(DdcVerdict::VerifiedClean {
        converged_compiler_sha256,
        stage1_diverged_as_expected,
        corpus_digest: corpus_t,
        proof_digest,
    })
}

/// Audits a full seed-to-production bootstrap chain (`Stage0MinimalSeed -> Stage1Intermediate ->
/// Stage2DdcVerified -> ProductionRustc`) requiring contiguous `parent_compiler_sha256 ==
/// prev.output_compiler_sha256` links anchored to both [`SeedAuditReport`] and a clean [`DdcVerdict`].
pub fn audit_bootstrap_chain(
    seed_audit: &SeedAuditReport,
    ddc_verdict: &DdcVerdict,
    links: &[BootstrapChainLink],
) -> Result<BootstrapChainAudit, DdcError> {
    let converged_compiler_sha256 = match ddc_verdict {
        DdcVerdict::VerifiedClean {
            converged_compiler_sha256,
            ..
        } => *converged_compiler_sha256,
        DdcVerdict::TrojanSuspectedDivergence(_) => return Err(DdcError::UnverifiedDdcStage),
    };

    if links.len() < 4 || links.len() > MAX_CHAIN_STAGES {
        return Err(DdcError::BrokenChainLink {
            stage_index: 0,
            reason: "chain must contain between 4 and MAX_CHAIN_STAGES links",
        });
    }

    let mut seen_stage1 = false;
    let mut seen_stage2_ddc = false;
    let mut prev_stage = None;
    let mut prev_output = None;

    for (idx, link) in links.iter().enumerate() {
        validate_text("chain_link_label", &link.label)?;
        validate_non_zero_hash("parent_compiler_sha256", link.parent_compiler_sha256)?;
        validate_non_zero_hash("source_sha256", link.source_sha256)?;
        validate_non_zero_hash("output_compiler_sha256", link.output_compiler_sha256)?;

        if idx == 0 {
            if link.stage != BootstrapChainStage::Stage0MinimalSeed {
                return Err(DdcError::BrokenChainLink {
                    stage_index: 0,
                    reason: "chain must begin at Stage0MinimalSeed",
                });
            }
            if link.output_compiler_sha256 != seed_audit.binary_sha256
                || link.source_sha256 != seed_audit.source_sha256
                || link.parent_compiler_sha256 != seed_audit.transcript_sha256
            {
                return Err(DdcError::BrokenChainLink {
                    stage_index: 0,
                    reason: "Stage0 link does not match audited SeedAuditReport digests",
                });
            }
        } else {
            if let Some(prev_s) = prev_stage
                && link.stage < prev_s
            {
                return Err(DdcError::BrokenChainLink {
                    stage_index: idx,
                    reason: "bootstrap chain stages must progress monotonically",
                });
            }
            if let Some(prev_out) = prev_output
                && link.parent_compiler_sha256 != prev_out
            {
                return Err(DdcError::BrokenChainLink {
                    stage_index: idx,
                    reason: "parent_compiler_sha256 does not match prior stage output_compiler_sha256",
                });
            }
            if link.stage == BootstrapChainStage::Stage0MinimalSeed {
                return Err(DdcError::BrokenChainLink {
                    stage_index: idx,
                    reason: "duplicate Stage0MinimalSeed link inside chain",
                });
            }
        }

        if link.stage == BootstrapChainStage::Stage1Intermediate {
            seen_stage1 = true;
        }
        if link.stage == BootstrapChainStage::Stage2DdcVerified {
            if link.output_compiler_sha256 != converged_compiler_sha256 {
                return Err(DdcError::BrokenChainLink {
                    stage_index: idx,
                    reason: "Stage2DdcVerified output does not match converged DDC compiler digest",
                });
            }
            seen_stage2_ddc = true;
        }
        prev_stage = Some(link.stage);
        prev_output = Some(link.output_compiler_sha256);
    }

    let last = links.last().ok_or(DdcError::BrokenChainLink {
        stage_index: 0,
        reason: "empty bootstrap chain",
    })?;
    if !seen_stage1 || !seen_stage2_ddc || last.stage != BootstrapChainStage::ProductionRustc {
        return Err(DdcError::BrokenChainLink {
            stage_index: links.len().saturating_sub(1),
            reason: "chain must cover Stage0 -> Stage1 -> Stage2DdcVerified -> ProductionRustc",
        });
    }

    let mut hasher = Sha256::new();
    hasher.update(b"CRNDDC01:CHAIN");
    hasher.update((links.len() as u64).to_le_bytes());
    for link in links {
        hasher.update([link.stage as u8]);
        hasher.update(link.parent_compiler_sha256);
        hasher.update(link.source_sha256);
        hasher.update(link.output_compiler_sha256);
    }
    let chain_digest: [u8; 32] = hasher.finalize().into();

    Ok(BootstrapChainAudit {
        stage0_seed_sha256: seed_audit.binary_sha256,
        ddc_verified_sha256: converged_compiler_sha256,
        production_compiler_sha256: last.output_compiler_sha256,
        link_count: links.len(),
        chain_digest,
    })
}

/// Bounded CRC32-authenticated `CRNDDC01` certificate ledger retaining up to [`MAX_DDC_CERTIFICATES`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DdcCertificateLedger {
    generation: u64,
    total_recorded: u64,
    certificates: Vec<DdcCertificate>,
}

impl Default for DdcCertificateLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl DdcCertificateLedger {
    /// Creates an empty `CRNDDC01` certificate ledger.
    pub const fn new() -> Self {
        Self {
            generation: 0,
            total_recorded: 0,
            certificates: Vec::new(),
        }
    }

    /// Returns the monotonic ledger mutation generation.
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns total certificates recorded over the ledger's lifetime (including ring evictions).
    pub const fn total_recorded(&self) -> u64 {
        self.total_recorded
    }

    /// Returns the currently retained certificates in chronological order.
    pub fn certificates(&self) -> &[DdcCertificate] {
        &self.certificates
    }

    /// Returns the most recently recorded verified DDC certificate, if any.
    pub fn latest(&self) -> Option<&DdcCertificate> {
        self.certificates.last()
    }

    /// Records a verified DDC proof and audited bootstrap chain as a new immutable certificate
    /// and returns a borrow of the stored entry without cloning it.
    pub fn record_verified_ref(
        &mut self,
        timestamp_ns: u64,
        run: &DdcRunArtifact,
        verdict: &DdcVerdict,
        chain: &BootstrapChainAudit,
    ) -> Result<&DdcCertificate, DdcError> {
        let (converged_compiler_sha256, stage1_diverged, corpus_digest, proof_digest) =
            match verdict {
                DdcVerdict::VerifiedClean {
                    converged_compiler_sha256,
                    stage1_diverged_as_expected,
                    corpus_digest,
                    proof_digest,
                } => (
                    *converged_compiler_sha256,
                    *stage1_diverged_as_expected,
                    *corpus_digest,
                    *proof_digest,
                ),
                DdcVerdict::TrojanSuspectedDivergence(_) => {
                    return Err(DdcError::UnverifiedDdcStage);
                }
            };
        if chain.ddc_verified_sha256 != converged_compiler_sha256 {
            return Err(DdcError::BrokenChainLink {
                stage_index: 2,
                reason: "chain DDC compiler digest does not match verified DDC verdict",
            });
        }

        let cert_seq = self.total_recorded.saturating_add(1);
        if self.certificates.len() == MAX_DDC_CERTIFICATES {
            self.certificates.rotate_left(1);
            let slot = self.certificates.last_mut().expect("non-empty ring");
            slot.cert_seq = cert_seq;
            slot.timestamp_ns = timestamp_ns;
            slot.seed_trusted_name.clear();
            slot.seed_trusted_name.push_str(&run.seed_trusted.name);
            slot.seed_untrusted_name.clear();
            slot.seed_untrusted_name.push_str(&run.seed_untrusted.name);
            slot.seed_trusted_lineage.clear();
            slot.seed_trusted_lineage
                .push_str(&run.seed_trusted.origin_lineage);
            slot.seed_untrusted_lineage.clear();
            slot.seed_untrusted_lineage
                .push_str(&run.seed_untrusted.origin_lineage);
            slot.stage0_binary_sha256 = chain.stage0_seed_sha256;
            slot.source_tree_sha256 = run.source_tree_sha256;
            slot.stage1_trusted_sha256 = run.stage1_trusted.compiler_sha256;
            slot.stage1_untrusted_sha256 = run.stage1_untrusted.compiler_sha256;
            slot.converged_compiler_sha256 = converged_compiler_sha256;
            slot.production_compiler_sha256 = chain.production_compiler_sha256;
            slot.corpus_digest = corpus_digest;
            slot.proof_digest = proof_digest;
            slot.chain_digest = chain.chain_digest;
            slot.stage1_diverged = stage1_diverged;
        } else {
            self.certificates.push(DdcCertificate {
                cert_seq,
                timestamp_ns,
                seed_trusted_name: run.seed_trusted.name.clone(),
                seed_untrusted_name: run.seed_untrusted.name.clone(),
                seed_trusted_lineage: run.seed_trusted.origin_lineage.clone(),
                seed_untrusted_lineage: run.seed_untrusted.origin_lineage.clone(),
                stage0_binary_sha256: chain.stage0_seed_sha256,
                source_tree_sha256: run.source_tree_sha256,
                stage1_trusted_sha256: run.stage1_trusted.compiler_sha256,
                stage1_untrusted_sha256: run.stage1_untrusted.compiler_sha256,
                converged_compiler_sha256,
                production_compiler_sha256: chain.production_compiler_sha256,
                corpus_digest,
                proof_digest,
                chain_digest: chain.chain_digest,
                stage1_diverged,
            });
        }
        self.total_recorded = cert_seq;
        self.generation = self.generation.saturating_add(1);
        Ok(self.certificates.last().expect("certificate pushed"))
    }

    /// Records a verified DDC proof and audited bootstrap chain as a new immutable certificate.
    pub fn record_verified(
        &mut self,
        timestamp_ns: u64,
        run: &DdcRunArtifact,
        verdict: &DdcVerdict,
        chain: &BootstrapChainAudit,
    ) -> Result<DdcCertificate, DdcError> {
        self.record_verified_ref(timestamp_ns, run, verdict, chain)
            .cloned()
    }

    /// Serializes the ledger into caller-provided `out` after clearing it (0 heap allocs when reused).
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), DdcError> {
        out.clear();
        let want = 64 + self.certificates.len() * 384;
        if out.capacity() < want {
            out.reserve(want - out.len());
        }
        out.extend_from_slice(DDC_CERT_MAGIC);
        out.extend_from_slice(&DDC_CERT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&self.total_recorded.to_le_bytes());
        out.extend_from_slice(&(self.certificates.len() as u32).to_le_bytes());

        for cert in &self.certificates {
            out.extend_from_slice(&cert.cert_seq.to_le_bytes());
            out.extend_from_slice(&cert.timestamp_ns.to_le_bytes());
            write_str(out, &cert.seed_trusted_name)?;
            write_str(out, &cert.seed_untrusted_name)?;
            write_str(out, &cert.seed_trusted_lineage)?;
            write_str(out, &cert.seed_untrusted_lineage)?;
            out.extend_from_slice(&cert.stage0_binary_sha256);
            out.extend_from_slice(&cert.source_tree_sha256);
            out.extend_from_slice(&cert.stage1_trusted_sha256);
            out.extend_from_slice(&cert.stage1_untrusted_sha256);
            out.extend_from_slice(&cert.converged_compiler_sha256);
            out.extend_from_slice(&cert.production_compiler_sha256);
            out.extend_from_slice(&cert.corpus_digest);
            out.extend_from_slice(&cert.proof_digest);
            out.extend_from_slice(&cert.chain_digest);
            out.push(u8::from(cert.stage1_diverged));
        }

        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        if out.len() > MAX_DDC_LEDGER_BYTES {
            return Err(DdcError::LedgerTooLarge {
                actual: out.len(),
                max: MAX_DDC_LEDGER_BYTES,
            });
        }
        Ok(())
    }

    /// Serializes the ledger into the CRC32-authenticated `CRNDDC01` binary wire format.
    pub fn encode(&self) -> Result<Vec<u8>, DdcError> {
        let mut out = Vec::with_capacity(64 + self.certificates.len() * 384);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Validates a `CRNDDC01` binary ledger blob without allocating heap buffers, returning
    /// `(generation, total_recorded, count)`.
    pub fn verify_encoded(bytes: &[u8]) -> Result<(u64, u64, usize), DdcError> {
        let (payload, generation, total_recorded, count) = validate_ddc_header(bytes)?;
        let mut cur = 32usize;
        for _ in 0..count {
            let _ = parse_ddc_cert_entry(payload, &mut cur)?;
        }
        if cur != payload.len() {
            return Err(DdcError::CorruptCertificateLedger(
                "trailing bytes after final certificate",
            ));
        }
        Ok((generation, total_recorded, count))
    }

    /// Decodes and authenticates a `CRNDDC01` binary ledger blob, failing closed on any CRC32,
    /// magic, version, truncation, trailing-bytes, or field violation.
    pub fn decode(bytes: &[u8]) -> Result<Self, DdcError> {
        let (payload, generation, total_recorded, count) = validate_ddc_header(bytes)?;

        let mut cur = 32usize;
        let mut certificates = Vec::with_capacity(count);
        for _ in 0..count {
            let parsed = parse_ddc_cert_entry(payload, &mut cur)?;
            certificates.push(parsed.into_owned());
        }
        if cur != payload.len() {
            return Err(DdcError::CorruptCertificateLedger(
                "trailing bytes after final certificate",
            ));
        }

        Ok(Self {
            generation,
            total_recorded,
            certificates,
        })
    }

    /// Restores the highest-generation valid `CRNDDC01` ledger from two redundant banks,
    /// transparently recovering if one bank has a corrupt CRC32 or truncated write.
    pub fn restore_two_bank(
        bank0: Option<&[u8]>,
        bank1: Option<&[u8]>,
    ) -> Result<(Self, Option<usize>), DdcError> {
        let d0 = bank0.map(Self::decode);
        let d1 = bank1.map(Self::decode);
        match (d0, d1) {
            (Some(Ok(l0)), Some(Ok(l1))) => {
                if l1.generation > l0.generation {
                    Ok((l1, Some(1)))
                } else {
                    Ok((l0, Some(0)))
                }
            }
            (Some(Ok(l0)), _) => Ok((l0, Some(0))),
            (_, Some(Ok(l1))) => Ok((l1, Some(1))),
            (None, None) => Ok((Self::new(), None)),
            (Some(Err(e)), _) | (_, Some(Err(e))) => Err(e),
        }
    }

    /// Appends a compact read-only JSON status object (without trailing newline and without
    /// clearing `out`) so callers can embed it inside a larger JSON object with zero allocations.
    pub fn append_status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&DdcSelftestReport>,
        out: &mut String,
    ) {
        out.push_str("{\"ok\":true,\"format_magic\":\"CRNDDC01\",\"format_version\":");
        push_dec_u64(out, u64::from(DDC_CERT_VERSION));
        out.push_str(",\"max_stage0_seed_bytes\":");
        push_dec_u64(out, MAX_STAGE0_SEED_BYTES as u64);
        out.push_str(",\"ledger_capacity\":");
        push_dec_u64(out, MAX_DDC_CERTIFICATES as u64);
        out.push_str(",\"ledger_generation\":");
        push_dec_u64(out, self.generation);
        out.push_str(",\"certificates_stored\":");
        push_dec_u64(out, self.certificates.len() as u64);
        out.push_str(",\"total_recorded\":");
        push_dec_u64(out, self.total_recorded);
        out.push_str(",\"selftest_runs\":");
        push_dec_u64(out, selftest_runs);
        out.push_str(",\"latest_certificate\":");
        match self.latest() {
            Some(c) => {
                out.push_str("{\"cert_seq\":");
                push_dec_u64(out, c.cert_seq);
                out.push_str(",\"timestamp_ns\":");
                push_dec_u64(out, c.timestamp_ns);
                out.push_str(",\"seed_trusted\":\"");
                write_json_escaped_into(out, &c.seed_trusted_name);
                out.push_str("\",\"seed_untrusted\":\"");
                write_json_escaped_into(out, &c.seed_untrusted_name);
                out.push_str("\",\"stage1_diverged\":");
                push_bool(out, c.stage1_diverged);
                out.push_str(",\"converged_compiler_sha256\":\"");
                push_hex_32(out, &c.converged_compiler_sha256);
                out.push_str("\",\"production_compiler_sha256\":\"");
                push_hex_32(out, &c.production_compiler_sha256);
                out.push_str("\",\"proof_digest\":\"");
                push_hex_32(out, &c.proof_digest);
                out.push_str("\",\"chain_digest\":\"");
                push_hex_32(out, &c.chain_digest);
                out.push_str("\"}");
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"last_selftest\":");
        match last_selftest {
            Some(r) => r.write_json_object(out),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Writes a read-only JSON status snapshot (with trailing newline) into `out` after clearing
    /// it (0 steady-state allocations).
    pub fn write_status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&DdcSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        let want = 512;
        if out.capacity() < want {
            out.reserve(want - out.len());
        }
        self.append_status_json_into(selftest_runs, last_selftest, out);
        out.push('\n');
    }

    /// Renders a read-only JSON status snapshot of the ledger and optional selftest report.
    pub fn status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&DdcSelftestReport>,
    ) -> String {
        let mut out = String::with_capacity(512);
        self.write_status_json(selftest_runs, last_selftest, &mut out);
        out
    }
}

impl DdcSelftestReport {
    /// Appends this selftest report as a compact JSON object (without trailing newline) onto `out`
    /// WITHOUT clearing `out`.
    pub fn write_json_object(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        push_bool(out, self.ok);
        out.push_str(",\"checks_passed\":");
        push_dec_u64(out, u64::from(self.checks_passed));
        out.push_str(",\"stage0_seed_bytes\":");
        push_dec_u64(out, self.stage0_seed_bytes as u64);
        out.push_str(",\"clean_ddc_verified\":");
        push_bool(out, self.clean_ddc_verified);
        out.push_str(",\"trojan_detected\":");
        push_bool(out, self.trojan_detected);
        out.push_str(",\"chain_audited\":");
        push_bool(out, self.chain_audited);
        out.push_str(",\"ledger_crc_verified\":");
        push_bool(out, self.ledger_crc_verified);
        out.push_str(",\"converged_compiler_sha256\":\"");
        push_hex_32(out, &self.converged_compiler_sha256);
        out.push_str("\",\"error\":");
        match &self.error {
            Some(e) => {
                out.push('"');
                write_json_escaped_into(out, e);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Renders this selftest report as a compact JSON object (without trailing newline).
    pub fn to_json_object(&self) -> String {
        let mut out = String::with_capacity(256);
        self.write_json_object(&mut out);
        out
    }
}

fn ddc_err_string(e: DdcError) -> String {
    let mut s = String::with_capacity(64);
    let _ = fmt::write(&mut s, format_args!("{e}"));
    s
}

/// Runs a complete, deterministic in-memory self-test of minimal Stage-0 seed auditing, clean
/// Wheeler DDC convergence, Ken Thompson Trusting-Trust trojan detection, 4-stage provenance
/// chaining, and `CRNDDC01` CRC32 tamper detection + two-bank recovery.
pub fn run_selftest() -> DdcSelftestReport {
    match run_selftest_inner() {
        Ok(report) => report,
        Err(err) => DdcSelftestReport {
            ok: false,
            checks_passed: 0,
            stage0_seed_bytes: 0,
            clean_ddc_verified: false,
            trojan_detected: false,
            chain_audited: false,
            ledger_crc_verified: false,
            converged_compiler_sha256: ZERO_HASH,
            error: Some(err),
        },
    }
}

fn run_selftest_inner() -> Result<DdcSelftestReport, String> {
    // 1. Audit a minimal static x86-64 Stage-0 seed (< 4 KiB, zero dynamic imports).
    let stage0_src = b"; cranos stage0 hex0 seed\nxor eax, eax\nret\n";
    let stage0_transcript = b"hex0-pass-1 -> static-elf64-x86_64";
    let stage0_elf = build_minimal_static_seed_elf(&[0x31, 0xC0, 0xC3], 0x40_1000);
    let stage0_src_sha = sha256_bytes(stage0_src);
    let stage0_bin_sha = sha256_bytes(&stage0_elf);
    let stage0_tx_sha = compute_seed_transcript_hash(
        stage0_src_sha,
        stage0_bin_sha,
        SeedIsaSubset::Hex0Minimal,
        stage0_transcript,
    );
    let seed_spec = MinimalSeedSpec {
        seed_name: String::from("cranos-stage0-hex0"),
        origin_lineage: String::from("cleanroom-stage0"),
        isa_subset: SeedIsaSubset::Hex0Minimal,
        source_sha256: stage0_src_sha,
        expected_binary_sha256: stage0_bin_sha,
        transcript_sha256: stage0_tx_sha,
        binary_bytes: stage0_elf,
    };
    let seed_audit = audit_minimal_seed(&seed_spec, stage0_transcript).map_err(ddc_err_string)?;

    // 2. Clean Wheeler DDC: distinct Stage-1 outputs (c_T != c_U), bit-exact Stage-2 convergence.
    let s_a = sha256_bytes(b"cranos-rustc-source-closure-s_A");
    let seed_t = DdcSeedToolchain {
        name: String::from("cranos-stage0-cleanroom"),
        origin_lineage: String::from("cleanroom-stage0"),
        compiler_sha256: sha256_bytes(b"stage1-intermediate-from-stage0"),
        target_triple: String::from("x86_64-unknown-cranos"),
    };
    let seed_u = DdcSeedToolchain {
        name: String::from("host-rustc-candidate"),
        origin_lineage: String::from("upstream-llvm-rustc"),
        compiler_sha256: sha256_bytes(b"host-rustc-binary"),
        target_triple: String::from("x86_64-unknown-cranos"),
    };
    let c_t_sha = sha256_bytes(b"c_T-unoptimized-stage1-binary");
    let c_u_sha = sha256_bytes(b"c_U-optimized-stage1-binary");
    let c_stage2_bytes = b"CRANOS-RUSTC-STAGE2-CONVERGED-ELF";
    let c_stage2_sha = sha256_bytes(c_stage2_bytes);
    let corpus = vec![DdcCorpusCase {
        name: String::from("hello_elf"),
        input_sha256: sha256_bytes(b"fn main() {}"),
        output_sha256: sha256_bytes(b"hello_elf_out"),
    }];
    let seed_t_sha = seed_t.compiler_sha256;
    let seed_u_sha = seed_u.compiler_sha256;
    let clean_run = DdcRunArtifact {
        source_tree_sha256: s_a,
        seed_trusted: seed_t,
        seed_untrusted: seed_u,
        stage1_trusted: DdcStageOutput {
            parent_compiler_sha256: seed_t_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_t_sha,
            compiler_size_bytes: 1_200_000,
            binary_sample: b"c_T_prefix".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage1_untrusted: DdcStageOutput {
            parent_compiler_sha256: seed_u_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_u_sha,
            compiler_size_bytes: 980_000,
            binary_sample: b"c_U_prefix".to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_trusted: DdcStageOutput {
            parent_compiler_sha256: c_t_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_stage2_sha,
            compiler_size_bytes: 1_048_576,
            binary_sample: c_stage2_bytes.to_vec(),
            corpus_cases: corpus.clone(),
        },
        stage2_untrusted: DdcStageOutput {
            parent_compiler_sha256: c_u_sha,
            source_tree_sha256: s_a,
            compiler_sha256: c_stage2_sha,
            compiler_size_bytes: 1_048_576,
            binary_sample: c_stage2_bytes.to_vec(),
            corpus_cases: corpus,
        },
    };
    let clean_verdict = verify_ddc_proof(&clean_run).map_err(ddc_err_string)?;
    let clean_ddc_verified = matches!(
        clean_verdict,
        DdcVerdict::VerifiedClean {
            stage1_diverged_as_expected: true,
            ..
        }
    );
    if !clean_ddc_verified {
        return Err(String::from("clean DDC proof failed to converge"));
    }

    // 3. Simulated Ken Thompson Trusting-Trust trojan: corpus still passes, c_UT != c_TT!
    let mut trojan_run = clean_run.clone();
    let trojan_bytes = b"CRANOS-RUSTC-STAGE2-BACKDOOR!-ELF";
    trojan_run.stage2_untrusted.compiler_sha256 = sha256_bytes(trojan_bytes);
    trojan_run.stage2_untrusted.binary_sample = trojan_bytes.to_vec();
    let trojan_verdict = verify_ddc_proof(&trojan_run).map_err(ddc_err_string)?;
    let trojan_detected = matches!(
        trojan_verdict,
        DdcVerdict::TrojanSuspectedDivergence(ref info)
            if info.corpus_digests_match && info.first_diff_offset == Some(20)
    );
    if !trojan_detected {
        return Err(String::from("Trusting-Trust trojan was not detected"));
    }

    // 4. Full 4-stage seed-to-production chain audit.
    let prod_sha = sha256_bytes(b"cranos-production-rustc-final");
    let chain_links = vec![
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage0MinimalSeed,
            label: String::from("stage0-hex0"),
            parent_compiler_sha256: seed_audit.transcript_sha256,
            source_sha256: seed_audit.source_sha256,
            output_compiler_sha256: seed_audit.binary_sha256,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage1Intermediate,
            label: String::from("stage1-intermediate"),
            parent_compiler_sha256: seed_audit.binary_sha256,
            source_sha256: sha256_bytes(b"stage1-source"),
            output_compiler_sha256: seed_t_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::Stage2DdcVerified,
            label: String::from("stage2-ddc"),
            parent_compiler_sha256: seed_t_sha,
            source_sha256: s_a,
            output_compiler_sha256: c_stage2_sha,
        },
        BootstrapChainLink {
            stage: BootstrapChainStage::ProductionRustc,
            label: String::from("production-rustc"),
            parent_compiler_sha256: c_stage2_sha,
            source_sha256: s_a,
            output_compiler_sha256: prod_sha,
        },
    ];
    let chain_audit =
        audit_bootstrap_chain(&seed_audit, &clean_verdict, &chain_links).map_err(ddc_err_string)?;

    // 5. CRNDDC01 certificate ledger encode, CRC tamper detection, and two-bank recovery.
    let mut ledger = DdcCertificateLedger::new();
    let _cert = ledger
        .record_verified_ref(1_000_000, &clean_run, &clean_verdict, &chain_audit)
        .map_err(ddc_err_string)?;
    let bank0 = ledger.encode().map_err(ddc_err_string)?;
    let mut corrupt_bank1 = bank0.clone();
    corrupt_bank1[16] ^= 0x55;
    if DdcCertificateLedger::decode(&corrupt_bank1).is_ok() {
        return Err(String::from("CRNDDC01 failed to reject corrupted CRC32"));
    }
    let (restored, chosen) =
        DdcCertificateLedger::restore_two_bank(Some(&bank0), Some(&corrupt_bank1))
            .map_err(ddc_err_string)?;
    let ledger_crc_verified = chosen == Some(0) && restored == ledger;
    if !ledger_crc_verified {
        return Err(String::from("CRNDDC01 two-bank recovery failed"));
    }

    Ok(DdcSelftestReport {
        ok: true,
        checks_passed: 5,
        stage0_seed_bytes: seed_audit.binary_bytes_len,
        clean_ddc_verified,
        trojan_detected,
        chain_audited: true,
        ledger_crc_verified,
        converged_compiler_sha256: c_stage2_sha,
        error: None,
    })
}

fn validate_text(field: &'static str, s: &str) -> Result<(), DdcError> {
    if s.trim().is_empty() || s.len() > MAX_DDC_TEXT_LEN {
        return Err(DdcError::InvalidField {
            field,
            reason: "must be non-empty and <= MAX_DDC_TEXT_LEN bytes",
        });
    }
    Ok(())
}

fn validate_non_zero_hash(field: &'static str, h: [u8; 32]) -> Result<(), DdcError> {
    if h == ZERO_HASH {
        return Err(DdcError::InvalidField {
            field,
            reason: "SHA-256 digest must be non-zero",
        });
    }
    Ok(())
}

fn validate_seed_toolchain(field: &'static str, seed: &DdcSeedToolchain) -> Result<(), DdcError> {
    validate_text(field, &seed.name)?;
    validate_text("origin_lineage", &seed.origin_lineage)?;
    validate_text("target_triple", &seed.target_triple)?;
    validate_non_zero_hash("compiler_sha256", seed.compiler_sha256)?;
    Ok(())
}

fn validate_stage_output(
    stage_label: &'static str,
    out: &DdcStageOutput,
    require_corpus: bool,
) -> Result<(), DdcError> {
    validate_non_zero_hash("parent_compiler_sha256", out.parent_compiler_sha256)?;
    validate_non_zero_hash("source_tree_sha256", out.source_tree_sha256)?;
    validate_non_zero_hash("compiler_sha256", out.compiler_sha256)?;
    if out.compiler_size_bytes == 0 {
        return Err(DdcError::InvalidField {
            field: stage_label,
            reason: "compiler_size_bytes must be non-zero",
        });
    }
    if out.binary_sample.len() > MAX_BINARY_SAMPLE_BYTES {
        return Err(DdcError::InvalidField {
            field: "binary_sample",
            reason: "binary_sample exceeds MAX_BINARY_SAMPLE_BYTES",
        });
    }
    if require_corpus && out.corpus_cases.is_empty() {
        return Err(DdcError::EmptyTestCorpus);
    }
    if out.corpus_cases.len() > MAX_DDC_TEST_CORPUS {
        return Err(DdcError::InvalidTestCorpus(
            "corpus_cases exceeds MAX_DDC_TEST_CORPUS",
        ));
    }
    let mut seen = [""; MAX_DDC_TEST_CORPUS];
    for (seen_len, case) in out.corpus_cases.iter().enumerate() {
        validate_text("corpus_case_name", &case.name)?;
        validate_non_zero_hash("corpus_input_sha256", case.input_sha256)?;
        validate_non_zero_hash("corpus_output_sha256", case.output_sha256)?;
        let name = case.name.as_str();
        if seen[..seen_len].contains(&name) {
            return Err(DdcError::InvalidTestCorpus(
                "duplicate test case name in DDC corpus",
            ));
        }
        seen[seen_len] = name;
    }
    Ok(())
}

fn eq_ascii_trimmed_ignore_case(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim())
}

fn find_first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        if a[i] != b[i] {
            return Some(i);
        }
    }
    if a.len() != b.len() {
        Some(min_len)
    } else {
        None
    }
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

fn write_str(out: &mut Vec<u8>, s: &str) -> Result<(), DdcError> {
    validate_text("certificate_text", s)?;
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

fn take_u8(b: &[u8], cur: &mut usize) -> Result<u8, DdcError> {
    let v = *b
        .get(*cur)
        .ok_or(DdcError::CorruptCertificateLedger("unexpected EOF"))?;
    *cur += 1;
    Ok(v)
}

fn take_u64(b: &[u8], cur: &mut usize) -> Result<u64, DdcError> {
    let v = read_u64_le(b, *cur).ok_or(DdcError::CorruptCertificateLedger("unexpected EOF"))?;
    *cur += 8;
    Ok(v)
}

fn take_hash(b: &[u8], cur: &mut usize) -> Result<[u8; 32], DdcError> {
    let slice = b
        .get(*cur..*cur + 32)
        .ok_or(DdcError::CorruptCertificateLedger("truncated SHA-256"))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(slice);
    *cur += 32;
    if out == ZERO_HASH {
        return Err(DdcError::CorruptCertificateLedger(
            "zero SHA-256 digest inside certificate",
        ));
    }
    Ok(out)
}

struct DdcCertSlice<'a> {
    cert_seq: u64,
    timestamp_ns: u64,
    seed_trusted_name: &'a str,
    seed_untrusted_name: &'a str,
    seed_trusted_lineage: &'a str,
    seed_untrusted_lineage: &'a str,
    stage0_binary_sha256: [u8; 32],
    source_tree_sha256: [u8; 32],
    stage1_trusted_sha256: [u8; 32],
    stage1_untrusted_sha256: [u8; 32],
    converged_compiler_sha256: [u8; 32],
    production_compiler_sha256: [u8; 32],
    corpus_digest: [u8; 32],
    proof_digest: [u8; 32],
    chain_digest: [u8; 32],
    stage1_diverged: bool,
}

impl DdcCertSlice<'_> {
    fn into_owned(self) -> DdcCertificate {
        DdcCertificate {
            cert_seq: self.cert_seq,
            timestamp_ns: self.timestamp_ns,
            seed_trusted_name: String::from(self.seed_trusted_name),
            seed_untrusted_name: String::from(self.seed_untrusted_name),
            seed_trusted_lineage: String::from(self.seed_trusted_lineage),
            seed_untrusted_lineage: String::from(self.seed_untrusted_lineage),
            stage0_binary_sha256: self.stage0_binary_sha256,
            source_tree_sha256: self.source_tree_sha256,
            stage1_trusted_sha256: self.stage1_trusted_sha256,
            stage1_untrusted_sha256: self.stage1_untrusted_sha256,
            converged_compiler_sha256: self.converged_compiler_sha256,
            production_compiler_sha256: self.production_compiler_sha256,
            corpus_digest: self.corpus_digest,
            proof_digest: self.proof_digest,
            chain_digest: self.chain_digest,
            stage1_diverged: self.stage1_diverged,
        }
    }
}

fn parse_ddc_cert_entry<'a>(
    payload: &'a [u8],
    cur: &mut usize,
) -> Result<DdcCertSlice<'a>, DdcError> {
    let cert_seq = take_u64(payload, cur)?;
    let timestamp_ns = take_u64(payload, cur)?;
    let seed_trusted_name = take_str_slice(payload, cur)?;
    let seed_untrusted_name = take_str_slice(payload, cur)?;
    let seed_trusted_lineage = take_str_slice(payload, cur)?;
    let seed_untrusted_lineage = take_str_slice(payload, cur)?;
    let stage0_binary_sha256 = take_hash(payload, cur)?;
    let source_tree_sha256 = take_hash(payload, cur)?;
    let stage1_trusted_sha256 = take_hash(payload, cur)?;
    let stage1_untrusted_sha256 = take_hash(payload, cur)?;
    let converged_compiler_sha256 = take_hash(payload, cur)?;
    let production_compiler_sha256 = take_hash(payload, cur)?;
    let corpus_digest = take_hash(payload, cur)?;
    let proof_digest = take_hash(payload, cur)?;
    let chain_digest = take_hash(payload, cur)?;
    let flag = take_u8(payload, cur)?;
    if flag > 1 {
        return Err(DdcError::CorruptCertificateLedger(
            "invalid boolean flag in certificate",
        ));
    }
    if cert_seq == 0 {
        return Err(DdcError::CorruptCertificateLedger(
            "certificate sequence must be non-zero",
        ));
    }
    Ok(DdcCertSlice {
        cert_seq,
        timestamp_ns,
        seed_trusted_name,
        seed_untrusted_name,
        seed_trusted_lineage,
        seed_untrusted_lineage,
        stage0_binary_sha256,
        source_tree_sha256,
        stage1_trusted_sha256,
        stage1_untrusted_sha256,
        converged_compiler_sha256,
        production_compiler_sha256,
        corpus_digest,
        proof_digest,
        chain_digest,
        stage1_diverged: flag == 1,
    })
}

fn validate_ddc_header(bytes: &[u8]) -> Result<(&[u8], u64, u64, usize), DdcError> {
    if bytes.len() < 36 {
        return Err(DdcError::CorruptCertificateLedger("ledger blob too short"));
    }
    if bytes.len() > MAX_DDC_LEDGER_BYTES {
        return Err(DdcError::LedgerTooLarge {
            actual: bytes.len(),
            max: MAX_DDC_LEDGER_BYTES,
        });
    }
    let payload = &bytes[..bytes.len() - 4];
    let stored_crc = read_u32_le(bytes, bytes.len() - 4)
        .ok_or(DdcError::CorruptCertificateLedger("missing trailing CRC32"))?;
    if crc32_ieee(payload) != stored_crc {
        return Err(DdcError::CorruptCertificateLedger("CRC32 mismatch"));
    }
    if &payload[0..8] != DDC_CERT_MAGIC {
        return Err(DdcError::CorruptCertificateLedger("invalid CRNDDC01 magic"));
    }
    let version =
        read_u32_le(payload, 8).ok_or(DdcError::CorruptCertificateLedger("truncated version"))?;
    if version != DDC_CERT_VERSION {
        return Err(DdcError::CorruptCertificateLedger(
            "unsupported CRNDDC01 version",
        ));
    }
    let generation = read_u64_le(payload, 12)
        .ok_or(DdcError::CorruptCertificateLedger("truncated generation"))?;
    let total_recorded = read_u64_le(payload, 20).ok_or(DdcError::CorruptCertificateLedger(
        "truncated total_recorded",
    ))?;
    let count = read_u32_le(payload, 28)
        .ok_or(DdcError::CorruptCertificateLedger("truncated count"))? as usize;
    if count > MAX_DDC_CERTIFICATES {
        return Err(DdcError::CorruptCertificateLedger(
            "certificate count exceeds MAX_DDC_CERTIFICATES",
        ));
    }
    Ok((payload, generation, total_recorded, count))
}

fn take_str_slice<'a>(b: &'a [u8], cur: &mut usize) -> Result<&'a str, DdcError> {
    let len = read_u16_le(b, *cur)
        .ok_or(DdcError::CorruptCertificateLedger("truncated string len"))? as usize;
    *cur += 2;
    if len == 0 || len > MAX_DDC_TEXT_LEN {
        return Err(DdcError::CorruptCertificateLedger(
            "invalid certificate string length",
        ));
    }
    let slice = b
        .get(*cur..*cur + len)
        .ok_or(DdcError::CorruptCertificateLedger("truncated string body"))?;
    *cur += len;
    core::str::from_utf8(slice)
        .map_err(|_| DdcError::CorruptCertificateLedger("invalid UTF-8 in certificate"))
}

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

fn push_dec_u64(out: &mut String, mut v: u64) {
    const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
    if v < 10 {
        out.push((b'0' + v as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + v as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_32(out: &mut String, bytes: &[u8; 32]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn write_json_escaped_into(out: &mut String, input: &str) {
    let bytes = input.as_bytes();
    let mut clean_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x00..=0x1F => Some(""),
            _ => continue,
        };
        out.push_str(&input[clean_start..i]);
        if let Some(seq) = esc {
            out.push_str(seq);
        }
        clean_start = i + 1;
    }
    out.push_str(&input[clean_start..]);
}
