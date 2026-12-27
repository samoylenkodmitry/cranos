//! Track F Stage 6 (`#173`): self-hosting native compiler bootstrap provenance,
//! A -> B -> C reproducible equivalence verification, differential reference checking,
//! and 3-generation transactional toolchain rollback (`Recovery` / `Stable` / `Candidate`)
//! persisted via a CRC32-authenticated two-bank ledger (`CRNBST01`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;

/// Binary magic header for the two-bank bootstrap ledger.
pub const BOOTSTRAP_STORE_MAGIC: &[u8; 8] = b"CRNBST01";
/// Current on-disk binary format version.
pub const BOOTSTRAP_STORE_VERSION: u32 = 1;
/// Two alternating ESP bank paths for crash-safe atomic ledger replacement.
pub const BOOTSTRAP_STORE_BANKS: [&str; 2] = ["/esp/CRANBST0.DAT", "/esp/CRANBST1.DAT"];
/// Maximum encoded size of a single bank blob.
pub const MAX_BOOTSTRAP_STORE_BYTES: usize = 128 * 1024;
/// Maximum retained hash-chained bootstrap receipts per ledger bank.
pub const MAX_RECEIPTS: usize = 64;
/// Maximum differential test cases per bootstrap verification request.
pub const MAX_DIFF_CASES: usize = 64;
/// Maximum byte length of a target triple string.
pub const MAX_TARGET_LEN: usize = 64;
/// Maximum byte length of deterministic compiler flags.
pub const MAX_FLAGS_LEN: usize = 256;
/// Maximum byte length of receipt detail or differential case name strings.
pub const MAX_TEXT_LEN: usize = 256;

const ZERO_HASH: [u8; 32] = [0u8; 32];

/// Bootstrap compiler generation stage in the A -> B -> C fixed-point chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BootstrapStage {
    /// Factory or seed compiler used to build Stage B.
    StageA = 1,
    /// Native compiler built by Stage A from the pinned source closure.
    StageB = 2,
    /// Self-hosted compiler built by Stage B from the same pinned source closure.
    StageC = 3,
}

impl BootstrapStage {
    /// Canonical stage identifier string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StageA => "stage_a",
            Self::StageB => "stage_b",
            Self::StageC => "stage_c",
        }
    }

    /// Decodes a stage discriminant from its wire byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::StageA),
            2 => Some(Self::StageB),
            3 => Some(Self::StageC),
            _ => None,
        }
    }
}

/// Three-generation toolchain slot identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ToolchainSlot {
    /// Immutable factory seed toolchain.
    Recovery = 0,
    /// Last-known-good promoted self-hosted toolchain.
    Stable = 1,
    /// Verified trial toolchain awaiting promotion or rollback.
    Candidate = 2,
}

impl ToolchainSlot {
    /// Canonical slot name string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recovery => "recovery",
            Self::Stable => "stable",
            Self::Candidate => "candidate",
        }
    }

    /// Decodes a slot discriminant from its wire byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Recovery),
            1 => Some(Self::Stable),
            2 => Some(Self::Candidate),
            _ => None,
        }
    }
}

/// Action recorded in the tamper-evident bootstrap receipt chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BootstrapAction {
    /// Initialized the immutable factory `Recovery` toolchain seed.
    InitializeRecovery = 1,
    /// Verified A -> B -> C equivalence and differential corpus and staged `Candidate`.
    StageCandidate = 2,
    /// Rejected a candidate bootstrap verification fail-closed.
    VerifyCandidateFailed = 3,
    /// Promoted the verified `Candidate` to `Stable`.
    PromoteCandidate = 4,
    /// Rolled back from a defective `Candidate` to `Stable`.
    RollbackToStable = 5,
    /// Rolled back to immutable `Recovery` after `Stable` invalidation or candidate failure.
    RollbackToRecovery = 6,
    /// Explicitly invalidated a defective `Stable` generation and activated `Recovery`.
    InvalidateStable = 7,
}

impl BootstrapAction {
    /// Canonical action identifier string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InitializeRecovery => "initialize_recovery",
            Self::StageCandidate => "stage_candidate",
            Self::VerifyCandidateFailed => "verify_candidate_failed",
            Self::PromoteCandidate => "promote_candidate",
            Self::RollbackToStable => "rollback_to_stable",
            Self::RollbackToRecovery => "rollback_to_recovery",
            Self::InvalidateStable => "invalidate_stable",
        }
    }

    /// Decodes an action discriminant from its wire byte.
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::InitializeRecovery),
            2 => Some(Self::StageCandidate),
            3 => Some(Self::VerifyCandidateFailed),
            4 => Some(Self::PromoteCandidate),
            5 => Some(Self::RollbackToStable),
            6 => Some(Self::RollbackToRecovery),
            7 => Some(Self::InvalidateStable),
            _ => None,
        }
    }
}

/// Structured fail-closed error emitted by bootstrap verification, ledger decoding, or rollback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootstrapError {
    /// One or more required provenance fields were missing, zeroed, or out of bounds.
    InvalidField { field: &'static str, reason: String },
    /// A stage record carried an unexpected [`BootstrapStage`] discriminant.
    StageOrderMismatch {
        expected: BootstrapStage,
        actual: BootstrapStage,
    },
    /// `StageB` or `StageC` parent compiler hash did not match the preceding stage's compiler.
    BrokenParentLinkage {
        stage: BootstrapStage,
        expected: [u8; 32],
        actual: Option<[u8; 32]>,
    },
    /// Build inputs diverged across stages (source closure, linker, sysroot, target, or flags).
    InputClosureMismatch { field: &'static str },
    /// `StageB.compiler_sha256 != StageC.compiler_sha256` (non-deterministic or poisoned Stage B).
    CompilerEquivalenceMismatch {
        stage_b: [u8; 32],
        stage_c: [u8; 32],
    },
    /// `StageB.built_artifact_sha256 != StageC.built_artifact_sha256`.
    ArtifactEquivalenceMismatch {
        stage_b: [u8; 32],
        stage_c: [u8; 32],
    },
    /// `StageB.built_kernel_sha256 != StageC.built_kernel_sha256`.
    KernelEquivalenceMismatch {
        stage_b: Option<[u8; 32]>,
        stage_c: Option<[u8; 32]>,
    },
    /// Differential corpus contained zero cases or exceeded [`MAX_DIFF_CASES`].
    InvalidDifferentialCorpus { reason: String },
    /// Differential corpus contained duplicate case names.
    DuplicateDifferentialCase { name: String },
    /// Case reference `rustc` hash disagreed with the pinned corpus reference compiler hash.
    ReferenceCompilerMismatch {
        case: String,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    /// Candidate compiler output or exit code diverged from the pinned reference `rustc`.
    DifferentialMismatch {
        case: String,
        reference_output: [u8; 32],
        candidate_output: [u8; 32],
        reference_exit_code: i32,
        candidate_exit_code: i32,
    },
    /// Immutable factory `Recovery` slot has not been initialized yet.
    RecoveryNotInitialized,
    /// Attempted to overwrite or mutate the immutable `Recovery` toolchain seed.
    RecoveryImmutable,
    /// Promotion requested with no staged verified `Candidate`.
    NoCandidateStaged,
    /// Staged `Candidate` lacks verified A -> B -> C equivalence or differential verification.
    CandidateNotVerified,
    /// Requested promotion provenance hash does not match the staged `Candidate`.
    PromotionHashMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    /// No passing `StageCandidate` receipt bound to the candidate provenance hash exists.
    MissingVerificationReceipt { provenance_hash: [u8; 32] },
    /// Arithmetic overflow in generation or receipt counters.
    GenerationOverflow,
    /// Ledger encoding, decoding, CRC32, or hash-chain integrity check failed.
    CorruptLedger(String),
}

impl BootstrapError {
    /// Short machine-readable diagnostic error code for HTTP/JSON responses.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidField { .. } => "invalid_field",
            Self::StageOrderMismatch { .. } => "stage_order_mismatch",
            Self::BrokenParentLinkage { .. } => "broken_parent_linkage",
            Self::InputClosureMismatch { .. } => "input_closure_mismatch",
            Self::CompilerEquivalenceMismatch { .. } => "compiler_equivalence_mismatch",
            Self::ArtifactEquivalenceMismatch { .. } => "artifact_equivalence_mismatch",
            Self::KernelEquivalenceMismatch { .. } => "kernel_equivalence_mismatch",
            Self::InvalidDifferentialCorpus { .. } => "invalid_differential_corpus",
            Self::DuplicateDifferentialCase { .. } => "duplicate_differential_case",
            Self::ReferenceCompilerMismatch { .. } => "reference_compiler_mismatch",
            Self::DifferentialMismatch { .. } => "differential_mismatch",
            Self::RecoveryNotInitialized => "recovery_not_initialized",
            Self::RecoveryImmutable => "recovery_immutable",
            Self::NoCandidateStaged => "no_candidate_staged",
            Self::CandidateNotVerified => "candidate_not_verified",
            Self::PromotionHashMismatch { .. } => "promotion_hash_mismatch",
            Self::MissingVerificationReceipt { .. } => "missing_verification_receipt",
            Self::GenerationOverflow => "generation_overflow",
            Self::CorruptLedger(_) => "corrupt_ledger",
        }
    }

    /// Appends the human-readable diagnostic message into `out` without clearing `out` or invoking
    /// `core::fmt` formatting machinery.
    pub fn append_display_into(&self, out: &mut String) {
        self.append_with_sink(out, usize::MAX, false);
    }

    fn append_with_sink(&self, out: &mut String, max_len: usize, sanitize_ascii: bool) {
        let push_s = |out: &mut String, s: &str| {
            if sanitize_ascii {
                push_trunc_ascii_str(out, max_len, s);
            } else {
                out.push_str(s);
            }
        };
        let push_hex = |out: &mut String, h: &[u8; 32]| {
            let arr = crate::dev_loop::hex_encode_32_to_array(h);
            let s = core::str::from_utf8(&arr).unwrap_or("");
            if sanitize_ascii {
                push_trunc_ascii_str(out, max_len, s);
            } else {
                out.push_str(s);
            }
        };
        let push_opt_hex = |out: &mut String, opt: Option<[u8; 32]>| match opt {
            Some(h) => push_hex(out, &h),
            None => push_s(out, "none"),
        };
        let push_i32 = |out: &mut String, v: i32| {
            if sanitize_ascii {
                push_trunc_ascii_i32(out, max_len, v);
            } else {
                push_i32_dec(out, v);
            }
        };
        match self {
            Self::InvalidField { field, reason } => {
                push_s(out, "invalid field '");
                push_s(out, field);
                push_s(out, "': ");
                push_s(out, reason);
            }
            Self::StageOrderMismatch { expected, actual } => {
                push_s(out, "stage order mismatch: expected ");
                push_s(out, expected.as_str());
                push_s(out, ", got ");
                push_s(out, actual.as_str());
            }
            Self::BrokenParentLinkage {
                stage,
                expected,
                actual,
            } => {
                push_s(out, stage.as_str());
                push_s(out, " parent compiler mismatch: expected ");
                push_hex(out, expected);
                push_s(out, ", got ");
                push_opt_hex(out, *actual);
            }
            Self::InputClosureMismatch { field } => {
                push_s(out, "bootstrap input closure mismatch on '");
                push_s(out, field);
                push_s(out, "'");
            }
            Self::CompilerEquivalenceMismatch { stage_b, stage_c } => {
                push_s(out, "A->B->C compiler equivalence failed: StageB ");
                push_hex(out, stage_b);
                push_s(out, " != StageC ");
                push_hex(out, stage_c);
            }
            Self::ArtifactEquivalenceMismatch { stage_b, stage_c } => {
                push_s(out, "A->B->C built artifact equivalence failed: StageB ");
                push_hex(out, stage_b);
                push_s(out, " != StageC ");
                push_hex(out, stage_c);
            }
            Self::KernelEquivalenceMismatch { stage_b, stage_c } => {
                push_s(out, "A->B->C built kernel equivalence failed: StageB ");
                push_opt_hex(out, *stage_b);
                push_s(out, " != StageC ");
                push_opt_hex(out, *stage_c);
            }
            Self::InvalidDifferentialCorpus { reason } => {
                push_s(out, "invalid differential corpus: ");
                push_s(out, reason);
            }
            Self::DuplicateDifferentialCase { name } => {
                push_s(out, "duplicate differential test case '");
                push_s(out, name);
                push_s(out, "'");
            }
            Self::ReferenceCompilerMismatch {
                case,
                expected,
                actual,
            } => {
                push_s(out, "differential case '");
                push_s(out, case);
                push_s(out, "' reference rustc ");
                push_hex(out, actual);
                push_s(out, " != pinned ");
                push_hex(out, expected);
            }
            Self::DifferentialMismatch {
                case,
                reference_output,
                candidate_output,
                reference_exit_code,
                candidate_exit_code,
            } => {
                push_s(out, "differential mismatch on '");
                push_s(out, case);
                push_s(out, "': ref=(");
                push_hex(out, reference_output);
                push_s(out, ", exit=");
                push_i32(out, *reference_exit_code);
                push_s(out, ") != cand=(");
                push_hex(out, candidate_output);
                push_s(out, ", exit=");
                push_i32(out, *candidate_exit_code);
                push_s(out, ")");
            }
            Self::RecoveryNotInitialized => {
                push_s(out, "immutable recovery toolchain seed is not initialized");
            }
            Self::RecoveryImmutable => {
                push_s(
                    out,
                    "factory recovery toolchain seed is immutable once initialized",
                );
            }
            Self::NoCandidateStaged => {
                push_s(out, "no verified candidate toolchain is staged");
            }
            Self::CandidateNotVerified => {
                push_s(
                    out,
                    "staged candidate lacks passing A->B->C and differential verification",
                );
            }
            Self::PromotionHashMismatch { expected, actual } => {
                push_s(out, "promotion provenance hash mismatch: requested ");
                push_hex(out, expected);
                push_s(out, ", staged ");
                push_hex(out, actual);
            }
            Self::MissingVerificationReceipt { provenance_hash } => {
                push_s(out, "no passing verification receipt bound to provenance ");
                push_hex(out, provenance_hash);
            }
            Self::GenerationOverflow => {
                push_s(out, "bootstrap ledger generation overflow");
            }
            Self::CorruptLedger(msg) => {
                push_s(out, "corrupt bootstrap ledger: ");
                push_s(out, msg);
            }
        }
    }
}

pub(crate) fn write_hex_32(f: &mut impl fmt::Write, bytes: &[u8; 32]) -> fmt::Result {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
    }
    let s = core::str::from_utf8(&buf).unwrap_or("");
    f.write_str(s)
}

struct Hex32<'a>(&'a [u8; 32]);

impl fmt::Display for Hex32<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_hex_32(f, self.0)
    }
}

struct OptHex32(Option<[u8; 32]>);

impl fmt::Display for OptHex32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(h) => write_hex_32(f, h),
            None => f.write_str("none"),
        }
    }
}

impl fmt::Display for BootstrapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidField { field, reason } => write!(f, "invalid field '{field}': {reason}"),
            Self::StageOrderMismatch { expected, actual } => write!(
                f,
                "stage order mismatch: expected {}, got {}",
                expected.as_str(),
                actual.as_str()
            ),
            Self::BrokenParentLinkage {
                stage,
                expected,
                actual,
            } => write!(
                f,
                "{} parent compiler mismatch: expected {}, got {}",
                stage.as_str(),
                Hex32(expected),
                OptHex32(*actual),
            ),
            Self::InputClosureMismatch { field } => {
                write!(f, "bootstrap input closure mismatch on '{field}'")
            }
            Self::CompilerEquivalenceMismatch { stage_b, stage_c } => write!(
                f,
                "A->B->C compiler equivalence failed: StageB {} != StageC {}",
                Hex32(stage_b),
                Hex32(stage_c)
            ),
            Self::ArtifactEquivalenceMismatch { stage_b, stage_c } => write!(
                f,
                "A->B->C built artifact equivalence failed: StageB {} != StageC {}",
                Hex32(stage_b),
                Hex32(stage_c)
            ),
            Self::KernelEquivalenceMismatch { stage_b, stage_c } => write!(
                f,
                "A->B->C built kernel equivalence failed: StageB {} != StageC {}",
                OptHex32(*stage_b),
                OptHex32(*stage_c),
            ),
            Self::InvalidDifferentialCorpus { reason } => {
                write!(f, "invalid differential corpus: {reason}")
            }
            Self::DuplicateDifferentialCase { name } => {
                write!(f, "duplicate differential test case '{name}'")
            }
            Self::ReferenceCompilerMismatch {
                case,
                expected,
                actual,
            } => write!(
                f,
                "differential case '{case}' reference rustc {} != pinned {}",
                Hex32(actual),
                Hex32(expected)
            ),
            Self::DifferentialMismatch {
                case,
                reference_output,
                candidate_output,
                reference_exit_code,
                candidate_exit_code,
            } => write!(
                f,
                "differential mismatch on '{case}': ref=({}, exit={reference_exit_code}) != cand=({}, exit={candidate_exit_code})",
                Hex32(reference_output),
                Hex32(candidate_output)
            ),
            Self::RecoveryNotInitialized => {
                write!(f, "immutable recovery toolchain seed is not initialized")
            }
            Self::RecoveryImmutable => {
                write!(
                    f,
                    "factory recovery toolchain seed is immutable once initialized"
                )
            }
            Self::NoCandidateStaged => write!(f, "no verified candidate toolchain is staged"),
            Self::CandidateNotVerified => {
                write!(
                    f,
                    "staged candidate lacks passing A->B->C and differential verification"
                )
            }
            Self::PromotionHashMismatch { expected, actual } => write!(
                f,
                "promotion provenance hash mismatch: requested {}, staged {}",
                Hex32(expected),
                Hex32(actual)
            ),
            Self::MissingVerificationReceipt { provenance_hash } => write!(
                f,
                "no passing verification receipt bound to provenance {}",
                Hex32(provenance_hash)
            ),
            Self::GenerationOverflow => write!(f, "bootstrap ledger generation overflow"),
            Self::CorruptLedger(msg) => write!(f, "corrupt bootstrap ledger: {msg}"),
        }
    }
}

/// Complete provenance record for one bootstrap stage (`StageA`, `StageB`, or `StageC`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageProvenance {
    /// Stage role in the A -> B -> C bootstrap chain.
    pub stage: BootstrapStage,
    /// SHA-256 digest of the compiler binary produced or active in this stage.
    pub compiler_sha256: [u8; 32],
    /// SHA-256 digest of the parent compiler that built this stage (`None` allowed for `StageA`).
    pub parent_compiler_sha256: Option<[u8; 32]>,
    /// SHA-256 digest of the linker binary (`cranos-ld` or host linker).
    pub linker_sha256: [u8; 32],
    /// SHA-256 digest of the pinned offline sysroot manifest.
    pub sysroot_manifest_sha256: [u8; 32],
    /// SHA-256 digest of the pinned offline `source_store` closure.
    pub source_closure_sha256: [u8; 32],
    /// Target triple built by this stage (for example `x86_64-unknown-cranos`).
    pub target_triple: String,
    /// Exact deterministic compiler flags used during compilation.
    pub deterministic_flags: String,
    /// SHA-256 digest of the deterministic test/application artifact built by this stage.
    pub built_artifact_sha256: [u8; 32],
    /// Optional SHA-256 digest of the `cranos-kernel` ELF built by this stage.
    pub built_kernel_sha256: Option<[u8; 32]>,
}

impl StageProvenance {
    /// Validates that all required digests are non-zero and all strings are bounded printable ASCII.
    pub fn validate(&self) -> Result<(), BootstrapError> {
        require_non_zero("compiler_sha256", &self.compiler_sha256)?;
        if let Some(parent) = &self.parent_compiler_sha256 {
            require_non_zero("parent_compiler_sha256", parent)?;
        }
        require_non_zero("linker_sha256", &self.linker_sha256)?;
        require_non_zero("sysroot_manifest_sha256", &self.sysroot_manifest_sha256)?;
        require_non_zero("source_closure_sha256", &self.source_closure_sha256)?;
        require_non_zero("built_artifact_sha256", &self.built_artifact_sha256)?;
        if let Some(kernel) = &self.built_kernel_sha256 {
            require_non_zero("built_kernel_sha256", kernel)?;
        }
        validate_ascii_field("target_triple", &self.target_triple, MAX_TARGET_LEN, false)?;
        validate_ascii_field(
            "deterministic_flags",
            &self.deterministic_flags,
            MAX_FLAGS_LEN,
            true,
        )?;
        Ok(())
    }

    /// Computes a deterministic domain-separated SHA-256 commitment over all stage provenance fields.
    pub fn provenance_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"CRNBST01:STAGE");
        h.update([self.stage as u8]);
        h.update(self.compiler_sha256);
        hash_opt_32(&mut h, self.parent_compiler_sha256);
        h.update(self.linker_sha256);
        h.update(self.sysroot_manifest_sha256);
        h.update(self.source_closure_sha256);
        hash_str(&mut h, &self.target_triple);
        hash_str(&mut h, &self.deterministic_flags);
        h.update(self.built_artifact_sha256);
        hash_opt_32(&mut h, self.built_kernel_sha256);
        h.finalize().into()
    }
}

/// One differential test case comparing the candidate compiler against a pinned reference `rustc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DifferentialCase {
    /// Unique identifier for the differential test case.
    pub name: String,
    /// SHA-256 digest of the pinned reference `rustc` used to produce the baseline.
    pub reference_rustc_sha256: [u8; 32],
    /// SHA-256 digest of the reference compiler's artifact or execution output.
    pub reference_output_sha256: [u8; 32],
    /// SHA-256 digest of the candidate (`StageC`) compiler's artifact or execution output.
    pub candidate_output_sha256: [u8; 32],
    /// Exit code produced by the reference run.
    pub reference_exit_code: i32,
    /// Exit code produced by the candidate run.
    pub candidate_exit_code: i32,
}

impl DifferentialCase {
    /// Returns `true` when both the output digest and exit code match the pinned reference.
    pub fn is_equivalent(&self) -> bool {
        hashes_equal(&self.reference_output_sha256, &self.candidate_output_sha256)
            && self.reference_exit_code == self.candidate_exit_code
    }
}

/// Pinned differential test corpus evaluated against a reference `rustc` baseline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DifferentialCorpus {
    /// SHA-256 digest of the pinned reference `rustc` compiler binary.
    pub reference_rustc_sha256: [u8; 32],
    /// Differential test cases comparing reference and candidate outputs.
    pub cases: Vec<DifferentialCase>,
}

impl DifferentialCorpus {
    /// Computes a deterministic domain-separated SHA-256 commitment over the entire corpus.
    pub fn corpus_sha256(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"CRNBST01:DIFF");
        h.update(self.reference_rustc_sha256);
        h.update((self.cases.len() as u32).to_le_bytes());
        for case in &self.cases {
            hash_str(&mut h, &case.name);
            h.update(case.reference_rustc_sha256);
            h.update(case.reference_output_sha256);
            h.update(case.candidate_output_sha256);
            h.update(case.reference_exit_code.to_le_bytes());
            h.update(case.candidate_exit_code.to_le_bytes());
        }
        h.finalize().into()
    }

    /// Validates all corpus invariants and checks every case for exact reference equivalence.
    pub fn verify(&self) -> Result<[u8; 32], BootstrapError> {
        require_non_zero("reference_rustc_sha256", &self.reference_rustc_sha256)?;
        if self.cases.is_empty() {
            return Err(BootstrapError::InvalidDifferentialCorpus {
                reason: String::from("differential corpus must contain at least one test case"),
            });
        }
        if self.cases.len() > MAX_DIFF_CASES {
            let mut reason = String::with_capacity(64);
            reason.push_str("differential corpus count ");
            crate::notices::push_u64_dec(&mut reason, self.cases.len() as u64);
            reason.push_str(" exceeds limit ");
            crate::notices::push_u64_dec(&mut reason, MAX_DIFF_CASES as u64);
            return Err(BootstrapError::InvalidDifferentialCorpus { reason });
        }
        let mut seen = [""; MAX_DIFF_CASES];
        let mut seen_hashes = [0u64; MAX_DIFF_CASES];
        let mut h = Sha256::new();
        h.update(b"CRNBST01:DIFF");
        h.update(self.reference_rustc_sha256);
        h.update((self.cases.len() as u32).to_le_bytes());
        for (seen_len, case) in self.cases.iter().enumerate() {
            validate_ascii_field("case.name", &case.name, MAX_TEXT_LEN, false)?;
            let name = case.name.as_str();
            let nh = fnv1a_u64(name.as_bytes());
            let mut duplicate = false;
            for j in 0..seen_len {
                if seen_hashes[j] == nh && seen[j] == name {
                    duplicate = true;
                    break;
                }
            }
            if duplicate {
                return Err(BootstrapError::DuplicateDifferentialCase {
                    name: case.name.clone(),
                });
            }
            seen[seen_len] = name;
            seen_hashes[seen_len] = nh;
            require_non_zero("case.reference_rustc_sha256", &case.reference_rustc_sha256)?;
            require_non_zero(
                "case.reference_output_sha256",
                &case.reference_output_sha256,
            )?;
            require_non_zero(
                "case.candidate_output_sha256",
                &case.candidate_output_sha256,
            )?;
            if !hashes_equal(&case.reference_rustc_sha256, &self.reference_rustc_sha256) {
                return Err(BootstrapError::ReferenceCompilerMismatch {
                    case: case.name.clone(),
                    expected: self.reference_rustc_sha256,
                    actual: case.reference_rustc_sha256,
                });
            }
            if !case.is_equivalent() {
                return Err(BootstrapError::DifferentialMismatch {
                    case: case.name.clone(),
                    reference_output: case.reference_output_sha256,
                    candidate_output: case.candidate_output_sha256,
                    reference_exit_code: case.reference_exit_code,
                    candidate_exit_code: case.candidate_exit_code,
                });
            }
            hash_str(&mut h, name);
            h.update(case.reference_rustc_sha256);
            h.update(case.reference_output_sha256);
            h.update(case.candidate_output_sha256);
            h.update(case.reference_exit_code.to_le_bytes());
            h.update(case.candidate_exit_code.to_le_bytes());
        }
        Ok(h.finalize().into())
    }
}

/// Complete A -> B -> C bootstrap verification bundle submitted to the equivalence verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapChain {
    /// Stage A (seed compiler) provenance.
    pub stage_a: StageProvenance,
    /// Stage B (native compiler built by Stage A) provenance.
    pub stage_b: StageProvenance,
    /// Stage C (self-hosted compiler built by Stage B) provenance.
    pub stage_c: StageProvenance,
    /// Pinned reference `rustc` differential correctness corpus.
    pub differential: DifferentialCorpus,
}

fn compute_chain_provenance_hash(
    stage_a_hash: [u8; 32],
    stage_b_hash: [u8; 32],
    stage_c_hash: [u8; 32],
    differential_corpus_sha256: [u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"CRNBST01:CHAIN");
    h.update(stage_a_hash);
    h.update(stage_b_hash);
    h.update(stage_c_hash);
    h.update(differential_corpus_sha256);
    h.finalize().into()
}

impl BootstrapChain {
    /// Computes the canonical SHA-256 provenance commitment binding A, B, C, and differential results.
    pub fn chain_provenance_hash(&self) -> [u8; 32] {
        compute_chain_provenance_hash(
            self.stage_a.provenance_hash(),
            self.stage_b.provenance_hash(),
            self.stage_c.provenance_hash(),
            self.differential.corpus_sha256(),
        )
    }
}

/// Verified fixed-point A -> B -> C equivalence and differential verification summary.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EquivalenceVerdict {
    /// Canonical provenance hash uniquely identifying this verified candidate bootstrap chain.
    pub candidate_provenance_hash: [u8; 32],
    /// Commitment over Stage A provenance.
    pub stage_a_hash: [u8; 32],
    /// Commitment over Stage B provenance.
    pub stage_b_hash: [u8; 32],
    /// Commitment over Stage C provenance.
    pub stage_c_hash: [u8; 32],
    /// Verified bit-exact compiler binary digest (`StageB == StageC`).
    pub compiler_sha256: [u8; 32],
    /// Verified linker binary digest (`StageB == StageC`).
    pub linker_sha256: [u8; 32],
    /// Verified offline sysroot manifest digest (`StageB == StageC`).
    pub sysroot_manifest_sha256: [u8; 32],
    /// Verified offline `source_store` closure digest (`StageA == StageB == StageC`).
    pub source_closure_sha256: [u8; 32],
    /// Verified bit-exact built artifact digest (`StageB == StageC`).
    pub built_artifact_sha256: [u8; 32],
    /// Optional verified bit-exact built kernel ELF digest (`StageB == StageC`).
    pub built_kernel_sha256: Option<[u8; 32]>,
    /// Verified differential corpus commitment hash.
    pub differential_corpus_sha256: [u8; 32],
    /// Number of passing differential test cases verified.
    pub differential_case_count: u32,
    /// Target triple verified across B and C.
    pub target_triple: String,
    /// Deterministic compiler flags verified across B and C.
    pub deterministic_flags: String,
}

/// Zero-allocation steady-state variant of [`verify_bootstrap_equivalence`] writing the verified
/// summary into caller-owned `out` while reusing `target_triple` and `deterministic_flags` buffers.
pub fn verify_bootstrap_equivalence_into(
    chain: &BootstrapChain,
    out: &mut EquivalenceVerdict,
) -> Result<(), BootstrapError> {
    if chain.stage_a.stage != BootstrapStage::StageA {
        return Err(BootstrapError::StageOrderMismatch {
            expected: BootstrapStage::StageA,
            actual: chain.stage_a.stage,
        });
    }
    if chain.stage_b.stage != BootstrapStage::StageB {
        return Err(BootstrapError::StageOrderMismatch {
            expected: BootstrapStage::StageB,
            actual: chain.stage_b.stage,
        });
    }
    if chain.stage_c.stage != BootstrapStage::StageC {
        return Err(BootstrapError::StageOrderMismatch {
            expected: BootstrapStage::StageC,
            actual: chain.stage_c.stage,
        });
    }

    chain.stage_a.validate()?;
    chain.stage_b.validate()?;
    chain.stage_c.validate()?;

    if chain.stage_b.parent_compiler_sha256 != Some(chain.stage_a.compiler_sha256) {
        return Err(BootstrapError::BrokenParentLinkage {
            stage: BootstrapStage::StageB,
            expected: chain.stage_a.compiler_sha256,
            actual: chain.stage_b.parent_compiler_sha256,
        });
    }
    if chain.stage_c.parent_compiler_sha256 != Some(chain.stage_b.compiler_sha256) {
        return Err(BootstrapError::BrokenParentLinkage {
            stage: BootstrapStage::StageC,
            expected: chain.stage_b.compiler_sha256,
            actual: chain.stage_c.parent_compiler_sha256,
        });
    }

    if !hashes_equal(
        &chain.stage_a.source_closure_sha256,
        &chain.stage_b.source_closure_sha256,
    ) || !hashes_equal(
        &chain.stage_b.source_closure_sha256,
        &chain.stage_c.source_closure_sha256,
    ) {
        return Err(BootstrapError::InputClosureMismatch {
            field: "source_closure_sha256",
        });
    }
    if !hashes_equal(&chain.stage_b.linker_sha256, &chain.stage_c.linker_sha256) {
        return Err(BootstrapError::InputClosureMismatch {
            field: "linker_sha256",
        });
    }
    if !hashes_equal(
        &chain.stage_b.sysroot_manifest_sha256,
        &chain.stage_c.sysroot_manifest_sha256,
    ) {
        return Err(BootstrapError::InputClosureMismatch {
            field: "sysroot_manifest_sha256",
        });
    }
    if chain.stage_b.target_triple != chain.stage_c.target_triple {
        return Err(BootstrapError::InputClosureMismatch {
            field: "target_triple",
        });
    }
    if chain.stage_b.deterministic_flags != chain.stage_c.deterministic_flags {
        return Err(BootstrapError::InputClosureMismatch {
            field: "deterministic_flags",
        });
    }

    if !hashes_equal(
        &chain.stage_b.compiler_sha256,
        &chain.stage_c.compiler_sha256,
    ) {
        return Err(BootstrapError::CompilerEquivalenceMismatch {
            stage_b: chain.stage_b.compiler_sha256,
            stage_c: chain.stage_c.compiler_sha256,
        });
    }

    if !hashes_equal(
        &chain.stage_b.built_artifact_sha256,
        &chain.stage_c.built_artifact_sha256,
    ) {
        return Err(BootstrapError::ArtifactEquivalenceMismatch {
            stage_b: chain.stage_b.built_artifact_sha256,
            stage_c: chain.stage_c.built_artifact_sha256,
        });
    }

    let kernels_match = match (
        chain.stage_b.built_kernel_sha256,
        chain.stage_c.built_kernel_sha256,
    ) {
        (None, None) => true,
        (Some(kb), Some(kc)) => hashes_equal(&kb, &kc),
        _ => false,
    };
    if !kernels_match {
        return Err(BootstrapError::KernelEquivalenceMismatch {
            stage_b: chain.stage_b.built_kernel_sha256,
            stage_c: chain.stage_c.built_kernel_sha256,
        });
    }

    let differential_corpus_sha256 = chain.differential.verify()?;
    let stage_a_hash = chain.stage_a.provenance_hash();
    let stage_b_hash = chain.stage_b.provenance_hash();
    let stage_c_hash = chain.stage_c.provenance_hash();
    let candidate_provenance_hash = compute_chain_provenance_hash(
        stage_a_hash,
        stage_b_hash,
        stage_c_hash,
        differential_corpus_sha256,
    );

    out.candidate_provenance_hash = candidate_provenance_hash;
    out.stage_a_hash = stage_a_hash;
    out.stage_b_hash = stage_b_hash;
    out.stage_c_hash = stage_c_hash;
    out.compiler_sha256 = chain.stage_c.compiler_sha256;
    out.linker_sha256 = chain.stage_c.linker_sha256;
    out.sysroot_manifest_sha256 = chain.stage_c.sysroot_manifest_sha256;
    out.source_closure_sha256 = chain.stage_c.source_closure_sha256;
    out.built_artifact_sha256 = chain.stage_c.built_artifact_sha256;
    out.built_kernel_sha256 = chain.stage_c.built_kernel_sha256;
    out.differential_corpus_sha256 = differential_corpus_sha256;
    out.differential_case_count = chain.differential.cases.len() as u32;
    out.target_triple.clear();
    out.target_triple.push_str(&chain.stage_c.target_triple);
    out.deterministic_flags.clear();
    out.deterministic_flags
        .push_str(&chain.stage_c.deterministic_flags);
    Ok(())
}

/// Strictly verifies A -> B -> C fixed-point compiler equivalence, artifact reproducibility,
/// input closure integrity, and differential reference `rustc` agreement.
pub fn verify_bootstrap_equivalence(
    chain: &BootstrapChain,
) -> Result<EquivalenceVerdict, BootstrapError> {
    let mut verdict = EquivalenceVerdict::default();
    verify_bootstrap_equivalence_into(chain, &mut verdict)?;
    Ok(verdict)
}

/// Persisted metadata for one toolchain generation (`Recovery`, `Stable`, or `Candidate`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolchainRecord {
    /// Monotonic toolchain generation (`0` for immutable factory `Recovery`, `>= 1` for updates).
    pub generation: u64,
    /// Cryptographic provenance commitment binding inputs, compiler, and verification evidence.
    pub provenance_hash: [u8; 32],
    /// SHA-256 digest of the active compiler binary.
    pub compiler_sha256: [u8; 32],
    /// SHA-256 digest of the linker binary.
    pub linker_sha256: [u8; 32],
    /// SHA-256 digest of the offline sysroot manifest.
    pub sysroot_manifest_sha256: [u8; 32],
    /// SHA-256 digest of the pinned source closure.
    pub source_closure_sha256: [u8; 32],
    /// SHA-256 digest of the deterministic built artifact.
    pub built_artifact_sha256: [u8; 32],
    /// Optional SHA-256 digest of the built kernel ELF.
    pub built_kernel_sha256: Option<[u8; 32]>,
    /// Differential verification corpus hash (always `Some` for verified candidates/promoted builds).
    pub differential_corpus_sha256: Option<[u8; 32]>,
    /// Target triple string.
    pub target_triple: String,
    /// Deterministic flags string.
    pub deterministic_flags: String,
    /// Whether bit-exact A -> B -> C equivalence was verified for this toolchain.
    pub verified_equivalence: bool,
    /// Whether differential reference `rustc` corpus verification passed for this toolchain.
    pub verified_differential: bool,
}

impl ToolchainRecord {
    /// Creates an immutable factory `Recovery` toolchain record (`generation == 0`) from a seed stage.
    pub fn from_recovery_seed(seed: &StageProvenance) -> Result<Self, BootstrapError> {
        if seed.stage != BootstrapStage::StageA {
            return Err(BootstrapError::StageOrderMismatch {
                expected: BootstrapStage::StageA,
                actual: seed.stage,
            });
        }
        seed.validate()?;
        Ok(Self {
            generation: 0,
            provenance_hash: seed.provenance_hash(),
            compiler_sha256: seed.compiler_sha256,
            linker_sha256: seed.linker_sha256,
            sysroot_manifest_sha256: seed.sysroot_manifest_sha256,
            source_closure_sha256: seed.source_closure_sha256,
            built_artifact_sha256: seed.built_artifact_sha256,
            built_kernel_sha256: seed.built_kernel_sha256,
            differential_corpus_sha256: None,
            target_triple: seed.target_triple.clone(),
            deterministic_flags: seed.deterministic_flags.clone(),
            verified_equivalence: false,
            verified_differential: false,
        })
    }

    fn copy_from_verdict(&mut self, generation: u64, verdict: &EquivalenceVerdict) {
        self.generation = generation;
        self.provenance_hash = verdict.candidate_provenance_hash;
        self.compiler_sha256 = verdict.compiler_sha256;
        self.linker_sha256 = verdict.linker_sha256;
        self.sysroot_manifest_sha256 = verdict.sysroot_manifest_sha256;
        self.source_closure_sha256 = verdict.source_closure_sha256;
        self.built_artifact_sha256 = verdict.built_artifact_sha256;
        self.built_kernel_sha256 = verdict.built_kernel_sha256;
        self.differential_corpus_sha256 = Some(verdict.differential_corpus_sha256);
        self.target_triple.clear();
        self.target_triple.push_str(&verdict.target_triple);
        self.deterministic_flags.clear();
        self.deterministic_flags
            .push_str(&verdict.deterministic_flags);
        self.verified_equivalence = true;
        self.verified_differential = true;
    }

    /// Creates a verified `Candidate` record bound to an [`EquivalenceVerdict`].
    pub fn from_verdict(generation: u64, verdict: &EquivalenceVerdict) -> Self {
        Self {
            generation,
            provenance_hash: verdict.candidate_provenance_hash,
            compiler_sha256: verdict.compiler_sha256,
            linker_sha256: verdict.linker_sha256,
            sysroot_manifest_sha256: verdict.sysroot_manifest_sha256,
            source_closure_sha256: verdict.source_closure_sha256,
            built_artifact_sha256: verdict.built_artifact_sha256,
            built_kernel_sha256: verdict.built_kernel_sha256,
            differential_corpus_sha256: Some(verdict.differential_corpus_sha256),
            target_triple: verdict.target_triple.clone(),
            deterministic_flags: verdict.deterministic_flags.clone(),
            verified_equivalence: true,
            verified_differential: true,
        }
    }

    /// Validates that all required digests and string bounds are intact.
    pub fn validate(&self) -> Result<(), BootstrapError> {
        require_non_zero("provenance_hash", &self.provenance_hash)?;
        require_non_zero("compiler_sha256", &self.compiler_sha256)?;
        require_non_zero("linker_sha256", &self.linker_sha256)?;
        require_non_zero("sysroot_manifest_sha256", &self.sysroot_manifest_sha256)?;
        require_non_zero("source_closure_sha256", &self.source_closure_sha256)?;
        require_non_zero("built_artifact_sha256", &self.built_artifact_sha256)?;
        if let Some(kernel) = &self.built_kernel_sha256 {
            require_non_zero("built_kernel_sha256", kernel)?;
        }
        if let Some(diff) = &self.differential_corpus_sha256 {
            require_non_zero("differential_corpus_sha256", diff)?;
        }
        validate_ascii_field("target_triple", &self.target_triple, MAX_TARGET_LEN, false)?;
        validate_ascii_field(
            "deterministic_flags",
            &self.deterministic_flags,
            MAX_FLAGS_LEN,
            true,
        )?;
        Ok(())
    }

    /// Returns `true` when this record satisfies all verification gates required for promotion.
    pub const fn is_promotable(&self) -> bool {
        self.verified_equivalence
            && self.verified_differential
            && self.differential_corpus_sha256.is_some()
            && self.generation >= 1
    }
}

/// Tamper-evident hash-chained receipt for one bootstrap lifecycle transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootstrapReceipt {
    /// Strictly monotonic 1-based receipt identifier.
    pub id: u64,
    /// Monotonic kernel timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Action recorded by this receipt.
    pub action: BootstrapAction,
    /// Active toolchain slot immediately after the action.
    pub resulting_slot: ToolchainSlot,
    /// Whether the requested operation succeeded.
    pub ok: bool,
    /// Provenance commitment hash bound to this event (if applicable).
    pub provenance_hash: Option<[u8; 32]>,
    /// Compiler binary SHA-256 bound to this event (if applicable).
    pub compiler_sha256: Option<[u8; 32]>,
    /// Short bounded diagnostic summary.
    pub detail: String,
    /// Hash of the immediately preceding receipt (or chain anchor).
    pub prev_hash: [u8; 32],
    /// SHA-256 hash chaining this receipt to `prev_hash`.
    pub entry_hash: [u8; 32],
}

impl BootstrapReceipt {
    /// Computes the expected SHA-256 chain hash for this receipt.
    pub fn compute_entry_hash(&self) -> [u8; 32] {
        compute_receipt_entry_hash(&ReceiptHashFields {
            id: self.id,
            timestamp_ns: self.timestamp_ns,
            action: self.action as u8,
            resulting_slot: self.resulting_slot as u8,
            ok: self.ok,
            provenance_hash: self.provenance_hash,
            compiler_sha256: self.compiler_sha256,
            detail_bytes: self.detail.as_bytes(),
            prev_hash: self.prev_hash,
        })
    }
}

struct ReceiptHashFields<'a> {
    id: u64,
    timestamp_ns: u64,
    action: u8,
    resulting_slot: u8,
    ok: bool,
    provenance_hash: Option<[u8; 32]>,
    compiler_sha256: Option<[u8; 32]>,
    detail_bytes: &'a [u8],
    prev_hash: [u8; 32],
}

fn compute_receipt_entry_hash(f: &ReceiptHashFields<'_>) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"CRNBST01:RCPT");
    h.update(f.id.to_le_bytes());
    h.update(f.timestamp_ns.to_le_bytes());
    h.update([f.action, f.resulting_slot, u8::from(f.ok)]);
    hash_opt_32(&mut h, f.provenance_hash);
    hash_opt_32(&mut h, f.compiler_sha256);
    h.update((f.detail_bytes.len() as u32).to_le_bytes());
    h.update(f.detail_bytes);
    h.update(f.prev_hash);
    h.finalize().into()
}

/// Three-generation transactional toolchain bootstrap state persisted across two ESP banks.
#[derive(Clone, Debug)]
pub struct ToolchainBootstrapStore {
    ledger_generation: u64,
    toolchain_generation: u64,
    active_slot: ToolchainSlot,
    recovery: Option<ToolchainRecord>,
    stable: Option<ToolchainRecord>,
    previous_stable: Option<ToolchainRecord>,
    candidate: Option<ToolchainRecord>,
    recycled_record: Option<ToolchainRecord>,
    next_receipt_id: u64,
    chain_anchor_id: u64,
    chain_anchor_hash: [u8; 32],
    receipts: Vec<BootstrapReceipt>,
}

impl PartialEq for ToolchainBootstrapStore {
    fn eq(&self, other: &Self) -> bool {
        self.matches_with_generation(other, other.ledger_generation)
            && self.ledger_generation == other.ledger_generation
    }
}

impl Eq for ToolchainBootstrapStore {}

impl Default for ToolchainBootstrapStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolchainBootstrapStore {
    /// Creates an empty, uninitialized 3-generation bootstrap store.
    pub const fn new() -> Self {
        Self {
            ledger_generation: 0,
            toolchain_generation: 0,
            active_slot: ToolchainSlot::Recovery,
            recovery: None,
            stable: None,
            previous_stable: None,
            candidate: None,
            recycled_record: None,
            next_receipt_id: 1,
            chain_anchor_id: 0,
            chain_anchor_hash: ZERO_HASH,
            receipts: Vec::new(),
        }
    }

    fn recycle_record(&mut self, rec: ToolchainRecord) {
        let replace = self.recycled_record.as_ref().is_none_or(|cur| {
            rec.target_triple.capacity() + rec.deterministic_flags.capacity()
                > cur.target_triple.capacity() + cur.deterministic_flags.capacity()
        });
        if replace {
            self.recycled_record = Some(rec);
        }
    }

    /// Creates a store initialized with an immutable factory `Recovery` toolchain seed.
    pub fn with_recovery(
        recovery: ToolchainRecord,
        timestamp_ns: u64,
    ) -> Result<Self, BootstrapError> {
        let mut store = Self::new();
        store.initialize_recovery(recovery, timestamp_ns)?;
        Ok(store)
    }

    /// Current monotonic two-bank persistence generation.
    pub const fn ledger_generation(&self) -> u64 {
        self.ledger_generation
    }

    /// Sets the ledger generation after a verified durable bank commit.
    pub fn set_ledger_generation(&mut self, generation: u64) {
        self.ledger_generation = generation;
    }

    /// Highest promoted self-hosted toolchain generation (`0` while on factory seed only).
    pub const fn toolchain_generation(&self) -> u64 {
        self.toolchain_generation
    }

    /// Currently active toolchain slot.
    pub const fn active_slot(&self) -> ToolchainSlot {
        self.active_slot
    }

    /// Immutable factory `Recovery` seed record, if initialized.
    pub const fn recovery(&self) -> Option<&ToolchainRecord> {
        self.recovery.as_ref()
    }

    /// Last-known-good promoted `Stable` toolchain record, if any.
    pub const fn stable(&self) -> Option<&ToolchainRecord> {
        self.stable.as_ref()
    }

    /// Prior `Stable` record retained after a second-generation promotion, if any.
    pub const fn previous_stable(&self) -> Option<&ToolchainRecord> {
        self.previous_stable.as_ref()
    }

    /// Currently staged verified trial `Candidate` record, if any.
    pub const fn candidate(&self) -> Option<&ToolchainRecord> {
        self.candidate.as_ref()
    }

    /// Returns the currently active toolchain record, falling back safely if a slot is empty.
    pub fn active_record(&self) -> Option<&ToolchainRecord> {
        match self.active_slot {
            ToolchainSlot::Candidate => self
                .candidate
                .as_ref()
                .or(self.stable.as_ref())
                .or(self.recovery.as_ref()),
            ToolchainSlot::Stable => self.stable.as_ref().or(self.recovery.as_ref()),
            ToolchainSlot::Recovery => self.recovery.as_ref(),
        }
    }

    /// Retained hash-chained bootstrap receipts.
    pub fn receipts(&self) -> &[BootstrapReceipt] {
        &self.receipts
    }

    /// Initializes the immutable factory `Recovery` seed once. Subsequent calls fail closed.
    pub fn initialize_recovery(
        &mut self,
        mut recovery: ToolchainRecord,
        timestamp_ns: u64,
    ) -> Result<&BootstrapReceipt, BootstrapError> {
        if self.recovery.is_some() {
            return Err(BootstrapError::RecoveryImmutable);
        }
        recovery.validate()?;
        recovery.generation = 0;
        let prov = recovery.provenance_hash;
        let compiler = recovery.compiler_sha256;
        self.recovery = Some(recovery);
        self.active_slot = ToolchainSlot::Recovery;
        let target_triple = self
            .recovery
            .as_ref()
            .map_or("", |r| r.target_triple.as_str());
        // Copy short target triple onto stack so `push_receipt_with` can mutably borrow `self`.
        let mut triple_buf = [0u8; MAX_TARGET_LEN];
        let triple_len = target_triple.len().min(MAX_TARGET_LEN);
        triple_buf[..triple_len].copy_from_slice(&target_triple.as_bytes()[..triple_len]);
        let triple_str = core::str::from_utf8(&triple_buf[..triple_len]).unwrap_or("");
        Ok(self.push_receipt_with(
            ReceiptDraft {
                timestamp_ns,
                action: BootstrapAction::InitializeRecovery,
                ok: true,
                provenance_hash: Some(prov),
                compiler_sha256: Some(compiler),
                detail_cap: MAX_TEXT_LEN.min(64),
            },
            |detail| {
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, "initialized recovery seed (");
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, triple_str);
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, ")");
            },
        ))
    }

    /// Zero-allocation steady-state variant of [`Self::verify_and_stage_candidate`] writing the
    /// verified [`EquivalenceVerdict`] into `verdict_out` and reusing candidate `String` buffers.
    pub fn verify_and_stage_candidate_into(
        &mut self,
        chain: &BootstrapChain,
        timestamp_ns: u64,
        verdict_out: &mut EquivalenceVerdict,
    ) -> Result<&BootstrapReceipt, BootstrapError> {
        if self.recovery.is_none() {
            return Err(BootstrapError::RecoveryNotInitialized);
        }
        verify_bootstrap_equivalence_into(chain, verdict_out)?;
        let candidate_gen = self
            .toolchain_generation
            .checked_add(1)
            .ok_or(BootstrapError::GenerationOverflow)?;
        if let Some(existing) = self.candidate.as_mut() {
            existing.copy_from_verdict(candidate_gen, verdict_out);
        } else if let Some(mut recycled) = self.recycled_record.take() {
            recycled.copy_from_verdict(candidate_gen, verdict_out);
            self.candidate = Some(recycled);
        } else {
            self.candidate = Some(ToolchainRecord::from_verdict(candidate_gen, verdict_out));
        }
        let diff_cases = verdict_out.differential_case_count;
        let receipt = self.push_receipt_with(
            ReceiptDraft {
                timestamp_ns,
                action: BootstrapAction::StageCandidate,
                ok: true,
                provenance_hash: Some(verdict_out.candidate_provenance_hash),
                compiler_sha256: Some(verdict_out.compiler_sha256),
                detail_cap: 64,
            },
            |detail| {
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, "verified A->B->C gen=");
                push_trunc_ascii_u64(detail, MAX_TEXT_LEN, candidate_gen);
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, " diff_cases=");
                push_trunc_ascii_u64(detail, MAX_TEXT_LEN, u64::from(diff_cases));
            },
        );
        Ok(receipt)
    }

    /// Verifies A -> B -> C equivalence and differential reference results; stages `Candidate`
    /// only on 100% pass without mutating `Stable`, `Recovery`, or `active_slot`.
    pub fn verify_and_stage_candidate(
        &mut self,
        chain: &BootstrapChain,
        timestamp_ns: u64,
    ) -> Result<(EquivalenceVerdict, &BootstrapReceipt), BootstrapError> {
        let mut verdict = EquivalenceVerdict::default();
        self.verify_and_stage_candidate_into(chain, timestamp_ns, &mut verdict)?;
        Ok((verdict, self.receipts.last().unwrap()))
    }

    /// Appends a tamper-evident failure receipt after a rejected candidate verification without
    /// mutating `Recovery`, `Stable`, `Candidate`, or `active_slot`.
    pub fn record_failed_verification(
        &mut self,
        provenance_hash: Option<[u8; 32]>,
        compiler_sha256: Option<[u8; 32]>,
        error: &BootstrapError,
        timestamp_ns: u64,
    ) -> &BootstrapReceipt {
        self.push_receipt_with(
            ReceiptDraft {
                timestamp_ns,
                action: BootstrapAction::VerifyCandidateFailed,
                ok: false,
                provenance_hash,
                compiler_sha256,
                detail_cap: MAX_TEXT_LEN.min(128),
            },
            |detail| {
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, error.code());
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, ": ");
                error.append_with_sink(detail, MAX_TEXT_LEN, true);
            },
        )
    }

    /// Promotes the staged verified `Candidate` to `Stable` only when bound to the exact
    /// `expected_provenance_hash` with a passing verification receipt. Preserves the prior
    /// `Stable` in `previous_stable` and leaves `Recovery` untouched.
    pub fn promote_candidate(
        &mut self,
        expected_provenance_hash: [u8; 32],
        timestamp_ns: u64,
    ) -> Result<(&ToolchainRecord, &BootstrapReceipt), BootstrapError> {
        if self.recovery.is_none() {
            return Err(BootstrapError::RecoveryNotInitialized);
        }
        let candidate = self
            .candidate
            .as_ref()
            .ok_or(BootstrapError::NoCandidateStaged)?;
        if !candidate.is_promotable() {
            return Err(BootstrapError::CandidateNotVerified);
        }
        if !hashes_equal(&candidate.provenance_hash, &expected_provenance_hash) {
            return Err(BootstrapError::PromotionHashMismatch {
                expected: expected_provenance_hash,
                actual: candidate.provenance_hash,
            });
        }
        let has_receipt = self.receipts.iter().rev().any(|r| {
            r.action == BootstrapAction::StageCandidate
                && r.ok
                && r.provenance_hash
                    .is_some_and(|h| hashes_equal(&h, &expected_provenance_hash))
        });
        if !has_receipt {
            return Err(BootstrapError::MissingVerificationReceipt {
                provenance_hash: expected_provenance_hash,
            });
        }

        let next_gen = self
            .toolchain_generation
            .checked_add(1)
            .ok_or(BootstrapError::GenerationOverflow)?;
        let mut promoted = self.candidate.take().unwrap();
        promoted.generation = next_gen;
        let prov = promoted.provenance_hash;
        let compiler = promoted.compiler_sha256;
        if let Some(old_stable) = self.stable.take() {
            let dropped_prev = self.previous_stable.replace(old_stable);
            if let Some(prev) = dropped_prev {
                self.recycle_record(prev);
            }
        }
        self.stable = Some(promoted);
        self.toolchain_generation = next_gen;
        self.active_slot = ToolchainSlot::Stable;

        self.push_receipt_with(
            ReceiptDraft {
                timestamp_ns,
                action: BootstrapAction::PromoteCandidate,
                ok: true,
                provenance_hash: Some(prov),
                compiler_sha256: Some(compiler),
                detail_cap: 48,
            },
            |detail| {
                push_trunc_ascii_str(detail, MAX_TEXT_LEN, "promoted candidate to stable gen=");
                push_trunc_ascii_u64(detail, MAX_TEXT_LEN, next_gen);
            },
        );
        let stable_ref = self.stable.as_ref().unwrap();
        let receipt_ref = self.receipts.last().unwrap();
        Ok((stable_ref, receipt_ref))
    }

    /// Performs automatic 3-generation rollback (`Candidate -> Stable -> Recovery`):
    /// - If a `Candidate` is staged, discards it and activates `Stable` (or `Recovery` if no `Stable` exists).
    /// - Otherwise, if `Stable` is present, invalidates `Stable` and activates immutable `Recovery`.
    /// - If already on immutable `Recovery`, remains safely on `Recovery`.
    pub fn rollback(
        &mut self,
        reason: &str,
        timestamp_ns: u64,
    ) -> Result<(ToolchainSlot, &BootstrapReceipt), BootstrapError> {
        if self.recovery.is_none() {
            return Err(BootstrapError::RecoveryNotInitialized);
        }
        let reason_trimmed = clean_detail_slice(reason);
        if let Some(discarded) = self.candidate.take() {
            self.recycle_record(discarded);
            let (slot, action, prefix) = if self.stable.is_some() {
                (
                    ToolchainSlot::Stable,
                    BootstrapAction::RollbackToStable,
                    "discarded candidate -> stable: ",
                )
            } else {
                (
                    ToolchainSlot::Recovery,
                    BootstrapAction::RollbackToRecovery,
                    "discarded candidate -> recovery: ",
                )
            };
            self.active_slot = slot;
            let active = self.active_record();
            let prov = active.map(|r| r.provenance_hash);
            let compiler = active.map(|r| r.compiler_sha256);
            let cap = (prefix.len() + reason_trimmed.len().min(MAX_TEXT_LEN / 2)).min(MAX_TEXT_LEN);
            let receipt = self.push_receipt_with(
                ReceiptDraft {
                    timestamp_ns,
                    action,
                    ok: true,
                    provenance_hash: prov,
                    compiler_sha256: compiler,
                    detail_cap: cap,
                },
                |detail| {
                    detail.push_str(prefix);
                    write_sanitized_reason(detail, reason_trimmed, MAX_TEXT_LEN / 2);
                },
            );
            return Ok((slot, receipt));
        }

        if self.stable.is_some() {
            self.invalidate_stable(reason, timestamp_ns)
        } else {
            self.active_slot = ToolchainSlot::Recovery;
            let active = self.recovery.as_ref();
            let prov = active.map(|r| r.provenance_hash);
            let compiler = active.map(|r| r.compiler_sha256);
            let receipt = self.push_receipt_with(
                ReceiptDraft {
                    timestamp_ns,
                    action: BootstrapAction::RollbackToRecovery,
                    ok: true,
                    provenance_hash: prov,
                    compiler_sha256: compiler,
                    detail_cap: MAX_TEXT_LEN.min(64),
                },
                |detail| {
                    detail.push_str("already on immutable recovery: ");
                    write_sanitized_reason(detail, reason_trimmed, MAX_TEXT_LEN / 2);
                },
            );
            Ok((ToolchainSlot::Recovery, receipt))
        }
    }

    /// Invalidates the current `Stable` generation (and any staged `Candidate`) and falls back
    /// atomically to the immutable factory `Recovery` seed.
    pub fn invalidate_stable(
        &mut self,
        reason: &str,
        timestamp_ns: u64,
    ) -> Result<(ToolchainSlot, &BootstrapReceipt), BootstrapError> {
        if self.recovery.is_none() {
            return Err(BootstrapError::RecoveryNotInitialized);
        }
        let reason_trimmed = clean_detail_slice(reason);
        if let Some(cand) = self.candidate.take() {
            self.recycle_record(cand);
        }
        if let Some(old_st) = self.stable.take() {
            self.recycle_record(old_st);
        }
        self.active_slot = ToolchainSlot::Recovery;
        let rec = self.recovery.as_ref().unwrap();
        let prov = Some(rec.provenance_hash);
        let compiler = Some(rec.compiler_sha256);
        let receipt = self.push_receipt_with(
            ReceiptDraft {
                timestamp_ns,
                action: BootstrapAction::InvalidateStable,
                ok: true,
                provenance_hash: prov,
                compiler_sha256: compiler,
                detail_cap: MAX_TEXT_LEN.min(64),
            },
            |detail| {
                detail.push_str("invalidated stable -> recovery: ");
                write_sanitized_reason(detail, reason_trimmed, MAX_TEXT_LEN / 2);
            },
        );
        Ok((ToolchainSlot::Recovery, receipt))
    }

    /// Verifies internal slot invariants and the complete SHA-256 receipt hash chain.
    pub fn verify_integrity(&self) -> Result<(), BootstrapError> {
        validate_slot_meta(
            self.recovery.as_ref().map(SlotMeta::from_record),
            self.stable.as_ref().map(SlotMeta::from_record),
            self.previous_stable.as_ref().map(SlotMeta::from_record),
            self.candidate.as_ref().map(SlotMeta::from_record),
            self.active_slot,
            self.toolchain_generation,
        )?;
        if let Some(rec) = &self.recovery {
            rec.validate()?;
        }
        if let Some(st) = &self.stable {
            st.validate()?;
        }
        if let Some(prev) = &self.previous_stable {
            prev.validate()?;
        }
        if let Some(cand) = &self.candidate {
            cand.validate()?;
        }

        if self.receipts.len() > MAX_RECEIPTS {
            return Err(BootstrapError::CorruptLedger(String::from(
                "receipt count exceeds MAX_RECEIPTS",
            )));
        }
        if self.chain_anchor_id == 0 && !hashes_equal(&self.chain_anchor_hash, &ZERO_HASH) {
            return Err(BootstrapError::CorruptLedger(String::from(
                "non-zero chain_anchor_hash with chain_anchor_id 0",
            )));
        }
        let mut expected_prev = self.chain_anchor_hash;
        let mut expected_id = self
            .chain_anchor_id
            .checked_add(1)
            .ok_or(BootstrapError::GenerationOverflow)?;
        for r in &self.receipts {
            if r.id != expected_id {
                return Err(BootstrapError::CorruptLedger(err_receipt_id_gap(
                    expected_id,
                    r.id,
                )));
            }
            if !hashes_equal(&r.prev_hash, &expected_prev) {
                return Err(BootstrapError::CorruptLedger(err_receipt_tag(
                    r.id,
                    " prev_hash mismatch",
                )));
            }
            let computed = r.compute_entry_hash();
            if !hashes_equal(&r.entry_hash, &computed) {
                return Err(BootstrapError::CorruptLedger(err_receipt_tag(
                    r.id,
                    " entry_hash tampered",
                )));
            }
            expected_prev = r.entry_hash;
            expected_id = expected_id
                .checked_add(1)
                .ok_or(BootstrapError::GenerationOverflow)?;
        }
        if self.next_receipt_id != expected_id {
            return Err(BootstrapError::CorruptLedger(err_next_receipt_mismatch(
                self.next_receipt_id,
                expected_id,
            )));
        }
        Ok(())
    }

    /// Exact encoded byte length of this store as a `CRNBST01` binary envelope.
    pub fn encoded_byte_len(&self) -> usize {
        let mut len = 8 + 4 + 8 + 8 + 4 + 8 + 8 + 32 + 4 + 4;
        for rec in [
            self.recovery.as_ref(),
            self.stable.as_ref(),
            self.previous_stable.as_ref(),
            self.candidate.as_ref(),
        ] {
            len += encoded_opt_record_len(rec);
        }
        for r in &self.receipts {
            len += 8 + 8 + 4;
            len += if r.provenance_hash.is_some() { 33 } else { 1 };
            len += if r.compiler_sha256.is_some() { 33 } else { 1 };
            len += 2 + r.detail.len();
            len += 64;
        }
        len
    }

    fn encode_with_generation_into(
        &self,
        ledger_generation: u64,
        out: &mut Vec<u8>,
    ) -> Result<(), BootstrapError> {
        validate_slot_meta(
            self.recovery.as_ref().map(SlotMeta::from_record),
            self.stable.as_ref().map(SlotMeta::from_record),
            self.previous_stable.as_ref().map(SlotMeta::from_record),
            self.candidate.as_ref().map(SlotMeta::from_record),
            self.active_slot,
            self.toolchain_generation,
        )?;
        if self.receipts.len() > MAX_RECEIPTS {
            return Err(BootstrapError::CorruptLedger(String::from(
                "receipt count exceeds MAX_RECEIPTS",
            )));
        }
        let expected_next = self
            .chain_anchor_id
            .checked_add(1)
            .and_then(|v| v.checked_add(self.receipts.len() as u64))
            .ok_or(BootstrapError::GenerationOverflow)?;
        if self.next_receipt_id != expected_next {
            return Err(BootstrapError::CorruptLedger(err_next_receipt_mismatch(
                self.next_receipt_id,
                expected_next,
            )));
        }
        debug_assert!(self.verify_integrity().is_ok());
        let exact_len = self.encoded_byte_len();
        if exact_len > MAX_BOOTSTRAP_STORE_BYTES {
            return Err(BootstrapError::CorruptLedger(err_encoded_len_exceeded(
                exact_len,
            )));
        }
        out.clear();
        if out.capacity() < exact_len {
            out.reserve(exact_len);
        }
        out.extend_from_slice(BOOTSTRAP_STORE_MAGIC);
        out.extend_from_slice(&BOOTSTRAP_STORE_VERSION.to_le_bytes());
        out.extend_from_slice(&ledger_generation.to_le_bytes());
        out.extend_from_slice(&self.toolchain_generation.to_le_bytes());
        out.push(self.active_slot as u8);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&self.next_receipt_id.to_le_bytes());
        out.extend_from_slice(&self.chain_anchor_id.to_le_bytes());
        out.extend_from_slice(&self.chain_anchor_hash);
        write_opt_record(out, self.recovery.as_ref());
        write_opt_record(out, self.stable.as_ref());
        write_opt_record(out, self.previous_stable.as_ref());
        write_opt_record(out, self.candidate.as_ref());
        out.extend_from_slice(&(self.receipts.len() as u32).to_le_bytes());
        for r in &self.receipts {
            out.extend_from_slice(&r.id.to_le_bytes());
            out.extend_from_slice(&r.timestamp_ns.to_le_bytes());
            out.push(r.action as u8);
            out.push(r.resulting_slot as u8);
            out.push(u8::from(r.ok));
            out.push(0);
            write_opt_hash(out, r.provenance_hash);
            write_opt_hash(out, r.compiler_sha256);
            write_str(out, &r.detail);
            out.extend_from_slice(&r.prev_hash);
            out.extend_from_slice(&r.entry_hash);
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes the store into `out` after clearing it, reusing buffer capacity with zero intermediate allocations.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), BootstrapError> {
        self.encode_with_generation_into(self.ledger_generation, out)
    }

    /// Encodes the store into a CRC32-authenticated `CRNBST01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, BootstrapError> {
        let mut out = Vec::with_capacity(self.encoded_byte_len());
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Validates a `CRNBST01` envelope (CRC32, magic, version, slot invariants, and full receipt SHA-256 chain)
    /// without allocating any heap buffers, returning `(ledger_generation, toolchain_generation, receipt_count)`.
    pub fn verify_encoded_bytes(raw: &[u8]) -> Result<(u64, u64, usize), BootstrapError> {
        let meta = verify_encoded_meta(raw)?;
        Ok((
            meta.ledger_generation,
            meta.toolchain_generation,
            meta.receipt_count,
        ))
    }

    fn reset_empty(&mut self) {
        self.ledger_generation = 0;
        self.toolchain_generation = 0;
        self.active_slot = ToolchainSlot::Recovery;
        self.recovery = None;
        self.stable = None;
        self.previous_stable = None;
        self.candidate = None;
        self.next_receipt_id = 1;
        self.chain_anchor_id = 0;
        self.chain_anchor_hash = ZERO_HASH;
        self.receipts.clear();
    }

    /// Decodes and verifies a `CRNBST01` binary envelope into `self`, reusing slot and receipt
    /// buffers for zero steady-state heap allocations once capacities are warmed.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), BootstrapError> {
        let res = self.decode_inner(raw);
        if res.is_err() {
            self.reset_empty();
        }
        res
    }

    fn decode_inner(&mut self, raw: &[u8]) -> Result<(), BootstrapError> {
        const MIN_BYTES: usize = 8 + 4 + 8 + 8 + 4 + 8 + 8 + 32 + 4 + 4 + 4;
        if raw.len() < MIN_BYTES || raw.len() > MAX_BOOTSTRAP_STORE_BYTES {
            return Err(BootstrapError::CorruptLedger(String::from(
                "bootstrap ledger blob length out of bounds",
            )));
        }
        let body = &raw[..raw.len() - 4];
        let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != want_crc {
            return Err(BootstrapError::CorruptLedger(String::from(
                "bootstrap ledger CRC32 mismatch",
            )));
        }
        let mut cur = Cursor::new(body);
        if cur.take(8)? != BOOTSTRAP_STORE_MAGIC {
            return Err(BootstrapError::CorruptLedger(String::from(
                "bootstrap ledger magic mismatch",
            )));
        }
        let version = cur.u32()?;
        if version != BOOTSTRAP_STORE_VERSION {
            return Err(BootstrapError::CorruptLedger(err_unsupported_version(
                version,
            )));
        }
        let ledger_generation = cur.u64()?;
        let toolchain_generation = cur.u64()?;
        let active_slot = ToolchainSlot::from_u8(cur.u8()?).ok_or_else(|| {
            BootstrapError::CorruptLedger(String::from("invalid active_slot discriminant"))
        })?;
        if cur.take(3)? != [0, 0, 0] {
            return Err(BootstrapError::CorruptLedger(String::from(
                "non-zero reserved header padding bytes",
            )));
        }
        let next_receipt_id = cur.u64()?;
        let chain_anchor_id = cur.u64()?;
        let chain_anchor_hash = cur.hash32()?;
        read_opt_record_into(&mut cur, &mut self.recovery)?;
        read_opt_record_into(&mut cur, &mut self.stable)?;
        read_opt_record_into(&mut cur, &mut self.previous_stable)?;
        read_opt_record_into(&mut cur, &mut self.candidate)?;
        let receipt_count = cur.u32()? as usize;
        if receipt_count > MAX_RECEIPTS {
            return Err(BootstrapError::CorruptLedger(err_receipt_count_exceeded(
                receipt_count,
            )));
        }
        self.ledger_generation = ledger_generation;
        self.toolchain_generation = toolchain_generation;
        self.active_slot = active_slot;
        self.next_receipt_id = next_receipt_id;
        self.chain_anchor_id = chain_anchor_id;
        self.chain_anchor_hash = chain_anchor_hash;
        self.receipts.truncate(receipt_count);
        if self.receipts.capacity() < receipt_count {
            self.receipts.reserve(receipt_count - self.receipts.len());
        }
        for idx in 0..receipt_count {
            let id = cur.u64()?;
            let timestamp_ns = cur.u64()?;
            let action = BootstrapAction::from_u8(cur.u8()?).ok_or_else(|| {
                BootstrapError::CorruptLedger(String::from("invalid BootstrapAction discriminant"))
            })?;
            let resulting_slot = ToolchainSlot::from_u8(cur.u8()?).ok_or_else(|| {
                BootstrapError::CorruptLedger(String::from("invalid receipt slot discriminant"))
            })?;
            let ok = cur.bool()?;
            if cur.u8()? != 0 {
                return Err(BootstrapError::CorruptLedger(String::from(
                    "non-zero receipt padding byte",
                )));
            }
            let provenance_hash = cur.opt_hash32()?;
            let compiler_sha256 = cur.opt_hash32()?;
            let detail_slice = cur.str_slice(MAX_TEXT_LEN)?;
            let prev_hash = cur.hash32()?;
            let entry_hash = cur.hash32()?;
            if let Some(slot) = self.receipts.get_mut(idx) {
                slot.id = id;
                slot.timestamp_ns = timestamp_ns;
                slot.action = action;
                slot.resulting_slot = resulting_slot;
                slot.ok = ok;
                slot.provenance_hash = provenance_hash;
                slot.compiler_sha256 = compiler_sha256;
                slot.detail.clear();
                slot.detail.push_str(detail_slice);
                slot.prev_hash = prev_hash;
                slot.entry_hash = entry_hash;
            } else {
                let mut detail = String::with_capacity(detail_slice.len().max(64));
                detail.push_str(detail_slice);
                self.receipts.push(BootstrapReceipt {
                    id,
                    timestamp_ns,
                    action,
                    resulting_slot,
                    ok,
                    provenance_hash,
                    compiler_sha256,
                    detail,
                    prev_hash,
                    entry_hash,
                });
            }
        }
        if cur.remaining() != 0 {
            return Err(BootstrapError::CorruptLedger(String::from(
                "trailing bytes in bootstrap ledger envelope",
            )));
        }
        self.verify_integrity()
    }

    fn matches_with_generation(&self, other: &Self, expected_gen: u64) -> bool {
        self.ledger_generation == expected_gen
            && self.toolchain_generation == other.toolchain_generation
            && self.active_slot == other.active_slot
            && self.recovery == other.recovery
            && self.stable == other.stable
            && self.previous_stable == other.previous_stable
            && self.candidate == other.candidate
            && self.next_receipt_id == other.next_receipt_id
            && self.chain_anchor_id == other.chain_anchor_id
            && self.chain_anchor_hash == other.chain_anchor_hash
            && self.receipts == other.receipts
    }

    /// Decodes and verifies a `CRNBST01` binary envelope (length, CRC32, magic, version,
    /// slot invariants, and complete SHA-256 receipt chain).
    pub fn decode(raw: &[u8]) -> Result<Self, BootstrapError> {
        let mut store = Self::new();
        store.decode_into(raw)?;
        Ok(store)
    }

    fn push_receipt_with(
        &mut self,
        draft: ReceiptDraft,
        fill_detail: impl FnOnce(&mut String),
    ) -> &BootstrapReceipt {
        let prev_hash = self
            .receipts
            .last()
            .map_or(self.chain_anchor_hash, |r| r.entry_hash);
        let id = self.next_receipt_id;
        self.next_receipt_id = self.next_receipt_id.saturating_add(1);
        if self.receipts.len() >= MAX_RECEIPTS {
            self.receipts.rotate_left(1);
            let reused = self.receipts.last_mut().unwrap();
            self.chain_anchor_id = reused.id;
            self.chain_anchor_hash = reused.entry_hash;
            reused.id = id;
            reused.timestamp_ns = draft.timestamp_ns;
            reused.action = draft.action;
            reused.resulting_slot = self.active_slot;
            reused.ok = draft.ok;
            reused.provenance_hash = draft.provenance_hash;
            reused.compiler_sha256 = draft.compiler_sha256;
            reused.detail.clear();
            fill_detail(&mut reused.detail);
            reused.prev_hash = prev_hash;
            reused.entry_hash = reused.compute_entry_hash();
        } else {
            let mut detail = String::with_capacity(draft.detail_cap.max(64));
            fill_detail(&mut detail);
            let mut receipt = BootstrapReceipt {
                id,
                timestamp_ns: draft.timestamp_ns,
                action: draft.action,
                resulting_slot: self.active_slot,
                ok: draft.ok,
                provenance_hash: draft.provenance_hash,
                compiler_sha256: draft.compiler_sha256,
                detail,
                prev_hash,
                entry_hash: ZERO_HASH,
            };
            receipt.entry_hash = receipt.compute_entry_hash();
            self.receipts.push(receipt);
        }
        self.receipts.last().unwrap()
    }
}

struct ReceiptDraft {
    timestamp_ns: u64,
    action: BootstrapAction,
    ok: bool,
    provenance_hash: Option<[u8; 32]>,
    compiler_sha256: Option<[u8; 32]>,
    detail_cap: usize,
}

/// Abstract two-bank persistent I/O backend for [`ToolchainBootstrapStore`].
pub trait BootstrapStoreIo {
    /// Reads one bank file (`Ok(None)` when absent on fresh media).
    fn read_bank(&self, path: &str) -> Result<Option<Vec<u8>>, String>;
    /// Writes one bank file atomically.
    fn write_bank(&self, path: &str, data: &[u8]) -> Result<(), String>;
}

/// Outcome of restoring [`ToolchainBootstrapStore`] from the two-bank ESP ledger.
#[derive(Clone, Debug)]
pub struct RestoredBootstrapStore {
    /// Highest-generation valid store (or an empty store on fresh media).
    pub store: ToolchainBootstrapStore,
    /// Active bank index (`Some(0)` or `Some(1)`), or `None` on fresh media.
    pub active_bank: Option<usize>,
    /// Number of banks that encountered I/O read errors.
    pub unreadable_banks: usize,
    /// Number of banks present on disk that failed CRC32/format/chain validation.
    pub corrupt_banks: usize,
    /// Human-readable recovery diagnostics.
    pub warnings: Vec<String>,
}

impl RestoredBootstrapStore {
    /// Returns `true` when boot recovery must suspend mutations fail-closed:
    /// any bank had an unresolved read error, or all present banks were corrupt.
    pub const fn should_suspend_store(&self) -> bool {
        self.unreadable_banks > 0 || (self.active_bank.is_none() && self.corrupt_banks > 0)
    }
}

/// Failure classification returned by [`commit_store_to`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BootstrapPersistError {
    /// Write or preflight failed cleanly; the previous committed bank is verified intact.
    AbortedClean(String),
    /// Media state could not be proven either cleanly committed or cleanly aborted.
    Ambiguous(String),
}

impl BootstrapPersistError {
    /// Returns the error description string.
    pub fn message(&self) -> &str {
        match self {
            Self::AbortedClean(m) | Self::Ambiguous(m) => m.as_str(),
        }
    }
}

/// Loads `/esp/CRANBST0.DAT` and `/esp/CRANBST1.DAT`, validates CRC32 + SHA-256 receipt chains,
/// and returns the highest-generation valid bank, transparently recovering from a torn bank write.
pub fn restore_store_from<IO: BootstrapStoreIo>(io: &IO) -> RestoredBootstrapStore {
    let mut best: Option<(usize, ToolchainBootstrapStore)> = None;
    let mut unreadable_banks = 0usize;
    let mut corrupt_banks = 0usize;
    let mut warnings = Vec::new();
    for (bank, path) in BOOTSTRAP_STORE_BANKS.iter().enumerate() {
        match io.read_bank(path) {
            Ok(Some(raw)) => match ToolchainBootstrapStore::decode(&raw) {
                Ok(store) => {
                    let take = match &best {
                        None => true,
                        Some((_, cur)) => store.ledger_generation > cur.ledger_generation,
                    };
                    if take {
                        best = Some((bank, store));
                    }
                }
                Err(err) => {
                    corrupt_banks += 1;
                    let mut w = String::with_capacity(64 + path.len());
                    w.push_str("bank ");
                    crate::notices::push_u64_dec(&mut w, bank as u64);
                    w.push_str(" (");
                    w.push_str(path);
                    w.push_str(") invalid: ");
                    err.append_display_into(&mut w);
                    warnings.push(w);
                }
            },
            Ok(None) => {}
            Err(err) => {
                unreadable_banks += 1;
                let mut w = String::with_capacity(32 + path.len() + err.len());
                w.push_str("bank ");
                crate::notices::push_u64_dec(&mut w, bank as u64);
                w.push_str(" (");
                w.push_str(path);
                w.push_str(") read failed: ");
                w.push_str(&err);
                warnings.push(w);
            }
        }
    }
    match best {
        Some((bank, store)) => RestoredBootstrapStore {
            store,
            active_bank: Some(bank),
            unreadable_banks,
            corrupt_banks,
            warnings,
        },
        None => RestoredBootstrapStore {
            store: ToolchainBootstrapStore::new(),
            active_bank: None,
            unreadable_banks,
            corrupt_banks,
            warnings,
        },
    }
}

/// Durably commits a staged [`ToolchainBootstrapStore`] to `1 - active_bank` reusing caller `encode_buf`.
pub fn commit_store_to_with_buf<IO: BootstrapStoreIo>(
    io: &IO,
    staged: &ToolchainBootstrapStore,
    expected_prev_gen: u64,
    active_bank: Option<usize>,
    encode_buf: &mut Vec<u8>,
) -> Result<(usize, u64), BootstrapPersistError> {
    let target_bank = match active_bank {
        Some(cur) => 1 - cur,
        None => 0,
    };
    let target_path = BOOTSTRAP_STORE_BANKS[target_bank];

    // Preflight prior active bank with zero heap allocations to enforce immutable Recovery.
    if let Some(prev_bank) = active_bank {
        let prev_path = BOOTSTRAP_STORE_BANKS[prev_bank];
        match io.read_bank(prev_path) {
            Ok(Some(bytes)) => match verify_encoded_meta(&bytes) {
                Ok(prev_meta) => {
                    if prev_meta.ledger_generation != expected_prev_gen {
                        let mut s = String::with_capacity(72);
                        s.push_str("active bank ");
                        crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                        s.push_str(" generation ");
                        crate::notices::push_u64_dec(&mut s, prev_meta.ledger_generation);
                        s.push_str(" != expected ");
                        crate::notices::push_u64_dec(&mut s, expected_prev_gen);
                        return Err(BootstrapPersistError::AbortedClean(s));
                    }
                    if !recovery_bytes_compatible(
                        prev_meta.recovery_bytes,
                        staged.recovery.as_ref(),
                    ) {
                        return Err(BootstrapPersistError::AbortedClean(String::from(
                            "refused to alter immutable recovery toolchain seed",
                        )));
                    }
                }
                Err(err) => {
                    let mut s = String::with_capacity(80);
                    s.push_str("active bank ");
                    crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                    s.push_str(" preflight decode failed: ");
                    err.append_display_into(&mut s);
                    return Err(BootstrapPersistError::AbortedClean(s));
                }
            },
            Ok(None) => {
                let mut s = String::with_capacity(48);
                s.push_str("active bank ");
                crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                s.push_str(" missing during preflight");
                return Err(BootstrapPersistError::AbortedClean(s));
            }
            Err(err) => {
                let mut s = String::with_capacity(48 + err.len());
                s.push_str("active bank ");
                crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                s.push_str(" preflight read failed: ");
                s.push_str(&err);
                return Err(BootstrapPersistError::AbortedClean(s));
            }
        }
    }

    // Preflight inactive destination bank with zero heap allocations.
    match io.read_bank(target_path) {
        Ok(Some(existing)) => {
            if let Ok(parsed) = verify_encoded_meta(&existing)
                && parsed.ledger_generation > expected_prev_gen
            {
                let mut s = String::with_capacity(80);
                s.push_str("destination bank ");
                crate::notices::push_u64_dec(&mut s, target_bank as u64);
                s.push_str(" holds newer generation ");
                crate::notices::push_u64_dec(&mut s, parsed.ledger_generation);
                s.push_str(" > ");
                crate::notices::push_u64_dec(&mut s, expected_prev_gen);
                return Err(BootstrapPersistError::AbortedClean(s));
            }
        }
        Ok(None) => {}
        Err(err) => {
            let mut s = String::with_capacity(56 + err.len());
            s.push_str("destination bank ");
            crate::notices::push_u64_dec(&mut s, target_bank as u64);
            s.push_str(" preflight read failed: ");
            s.push_str(&err);
            return Err(BootstrapPersistError::AbortedClean(s));
        }
    }

    let next_gen = expected_prev_gen.checked_add(1).ok_or_else(|| {
        BootstrapPersistError::AbortedClean(String::from("bootstrap ledger generation overflow"))
    })?;
    staged
        .encode_with_generation_into(next_gen, encode_buf)
        .map_err(|e| {
            let mut s = String::with_capacity(64);
            e.append_display_into(&mut s);
            BootstrapPersistError::AbortedClean(s)
        })?;

    let ctx = ReconcileCtx {
        target_bank,
        active_bank,
        expected_prev_gen,
        staged,
        next_gen,
        expected_encoded: encode_buf,
    };

    if let Err(write_err) = io.write_bank(target_path, encode_buf) {
        let mut cause = String::with_capacity(24 + target_path.len() + write_err.len());
        cause.push_str("write to ");
        cause.push_str(target_path);
        cause.push_str(" failed: ");
        cause.push_str(&write_err);
        return reconcile_after_write(io, &ctx, cause);
    }

    match io.read_bank(target_path) {
        Ok(Some(read_back)) if read_back == *encode_buf => Ok((target_bank, next_gen)),
        Ok(Some(_)) => {
            let mut cause = String::with_capacity(40 + target_path.len());
            cause.push_str("destination bank ");
            cause.push_str(target_path);
            cause.push_str(" readback mismatch");
            reconcile_after_write(io, &ctx, cause)
        }
        Ok(None) => {
            let mut cause = String::with_capacity(44 + target_path.len());
            cause.push_str("destination bank ");
            cause.push_str(target_path);
            cause.push_str(" missing on readback");
            reconcile_after_write(io, &ctx, cause)
        }
        Err(read_err) => {
            let mut cause = String::with_capacity(40 + target_path.len() + read_err.len());
            cause.push_str("destination bank ");
            cause.push_str(target_path);
            cause.push_str(" readback failed: ");
            cause.push_str(&read_err);
            reconcile_after_write(io, &ctx, cause)
        }
    }
}

/// Durably commits a staged [`ToolchainBootstrapStore`] to the inactive bank (`1 - active_bank`)
/// with preflight checks, recovery-immutability check, write, byte-exact readback verification,
/// and crash reconciliation on any uncertain I/O outcome.
pub fn commit_store_to<IO: BootstrapStoreIo>(
    io: &IO,
    staged: &ToolchainBootstrapStore,
    expected_prev_gen: u64,
    active_bank: Option<usize>,
) -> Result<(usize, u64), BootstrapPersistError> {
    let mut encode_buf = Vec::with_capacity(staged.encoded_byte_len());
    commit_store_to_with_buf(io, staged, expected_prev_gen, active_bank, &mut encode_buf)
}

struct ReconcileCtx<'a> {
    target_bank: usize,
    active_bank: Option<usize>,
    expected_prev_gen: u64,
    staged: &'a ToolchainBootstrapStore,
    next_gen: u64,
    expected_encoded: &'a [u8],
}

fn reconcile_after_write<IO: BootstrapStoreIo>(
    io: &IO,
    ctx: &ReconcileCtx<'_>,
    cause: String,
) -> Result<(usize, u64), BootstrapPersistError> {
    let target_bank = ctx.target_bank;
    let active_bank = ctx.active_bank;
    let expected_prev_gen = ctx.expected_prev_gen;
    let next_gen = ctx.next_gen;
    let target_path = BOOTSTRAP_STORE_BANKS[target_bank];
    let target_read = io.read_bank(target_path);
    if let Ok(Some(bytes)) = &target_read {
        if bytes.as_slice() == ctx.expected_encoded {
            return Ok((target_bank, next_gen));
        }
        if let Ok(parsed) = ToolchainBootstrapStore::decode(bytes) {
            if parsed.matches_with_generation(ctx.staged, next_gen) {
                return Ok((target_bank, next_gen));
            }
            if parsed.ledger_generation > expected_prev_gen {
                let mut s = String::with_capacity(cause.len() + 80);
                s.push_str(&cause);
                s.push_str("; reconciliation found unexpected bank ");
                crate::notices::push_u64_dec(&mut s, target_bank as u64);
                s.push_str(" generation ");
                crate::notices::push_u64_dec(&mut s, parsed.ledger_generation);
                s.push_str(" != ");
                crate::notices::push_u64_dec(&mut s, next_gen);
                return Err(BootstrapPersistError::Ambiguous(s));
            }
        }
    }

    let target_cleanly_not_committed = match target_read {
        Ok(None) => true,
        Ok(Some(bytes)) => match verify_encoded_meta(&bytes) {
            Err(_) => true,
            Ok(parsed) => parsed.ledger_generation <= expected_prev_gen,
        },
        Err(_) => false,
    };
    if !target_cleanly_not_committed {
        let mut s = String::with_capacity(cause.len() + 64);
        s.push_str(&cause);
        s.push_str("; reconciliation could not verify target bank ");
        crate::notices::push_u64_dec(&mut s, target_bank as u64);
        return Err(BootstrapPersistError::Ambiguous(s));
    }

    match active_bank {
        Some(prev_bank) => {
            let prev_path = BOOTSTRAP_STORE_BANKS[prev_bank];
            match io.read_bank(prev_path) {
                Ok(Some(bytes)) => match verify_encoded_meta(&bytes) {
                    Ok(parsed) if parsed.ledger_generation == expected_prev_gen => {
                        Err(BootstrapPersistError::AbortedClean(cause))
                    }
                    Ok(parsed) => {
                        let mut s = String::with_capacity(cause.len() + 80);
                        s.push_str(&cause);
                        s.push_str("; prior bank ");
                        crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                        s.push_str(" generation ");
                        crate::notices::push_u64_dec(&mut s, parsed.ledger_generation);
                        s.push_str(" != expected ");
                        crate::notices::push_u64_dec(&mut s, expected_prev_gen);
                        Err(BootstrapPersistError::Ambiguous(s))
                    }
                    Err(err) => {
                        let mut s = String::with_capacity(cause.len() + 96);
                        s.push_str(&cause);
                        s.push_str("; prior bank ");
                        crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                        s.push_str(" invalid during reconciliation: ");
                        err.append_display_into(&mut s);
                        Err(BootstrapPersistError::Ambiguous(s))
                    }
                },
                Ok(None) => {
                    let mut s = String::with_capacity(cause.len() + 56);
                    s.push_str(&cause);
                    s.push_str("; prior bank ");
                    crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                    s.push_str(" missing during reconciliation");
                    Err(BootstrapPersistError::Ambiguous(s))
                }
                Err(err) => {
                    let mut s = String::with_capacity(cause.len() + 64 + err.len());
                    s.push_str(&cause);
                    s.push_str("; prior bank ");
                    crate::notices::push_u64_dec(&mut s, prev_bank as u64);
                    s.push_str(" unreadable during reconciliation: ");
                    s.push_str(&err);
                    Err(BootstrapPersistError::Ambiguous(s))
                }
            }
        }
        None => {
            let other_bank = 1 - target_bank;
            match io.read_bank(BOOTSTRAP_STORE_BANKS[other_bank]) {
                Ok(None) => Err(BootstrapPersistError::AbortedClean(cause)),
                Ok(Some(bytes)) => match verify_encoded_meta(&bytes) {
                    Err(_) => Err(BootstrapPersistError::AbortedClean(cause)),
                    Ok(parsed) if parsed.ledger_generation <= expected_prev_gen => {
                        Err(BootstrapPersistError::AbortedClean(cause))
                    }
                    Ok(parsed) => {
                        let mut s = String::with_capacity(cause.len() + 72);
                        s.push_str(&cause);
                        s.push_str("; sibling bank ");
                        crate::notices::push_u64_dec(&mut s, other_bank as u64);
                        s.push_str(" holds unexpected generation ");
                        crate::notices::push_u64_dec(&mut s, parsed.ledger_generation);
                        Err(BootstrapPersistError::Ambiguous(s))
                    }
                },
                Err(err) => {
                    let mut s = String::with_capacity(cause.len() + 64 + err.len());
                    s.push_str(&cause);
                    s.push_str("; sibling bank ");
                    crate::notices::push_u64_dec(&mut s, other_bank as u64);
                    s.push_str(" unreadable during reconciliation: ");
                    s.push_str(&err);
                    Err(BootstrapPersistError::Ambiguous(s))
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SlotMeta {
    generation: u64,
    promotable: bool,
}

impl SlotMeta {
    const fn from_record(r: &ToolchainRecord) -> Self {
        Self {
            generation: r.generation,
            promotable: r.is_promotable(),
        }
    }
}

fn validate_slot_meta(
    recovery: Option<SlotMeta>,
    stable: Option<SlotMeta>,
    previous_stable: Option<SlotMeta>,
    candidate: Option<SlotMeta>,
    active_slot: ToolchainSlot,
    toolchain_generation: u64,
) -> Result<(), BootstrapError> {
    if let Some(rec) = recovery {
        if rec.generation != 0 {
            return Err(BootstrapError::CorruptLedger(String::from(
                "recovery toolchain record must have generation 0",
            )));
        }
    } else if stable.is_some()
        || previous_stable.is_some()
        || candidate.is_some()
        || active_slot != ToolchainSlot::Recovery
    {
        return Err(BootstrapError::CorruptLedger(String::from(
            "non-recovery slots present without recovery seed",
        )));
    }
    if let Some(st) = stable {
        if !st.promotable {
            return Err(BootstrapError::CorruptLedger(String::from(
                "stable record missing required bootstrap verification flags",
            )));
        }
        if st.generation > toolchain_generation {
            return Err(BootstrapError::CorruptLedger(String::from(
                "stable generation exceeds store toolchain_generation",
            )));
        }
    }
    if let Some(prev) = previous_stable
        && !prev.promotable
    {
        return Err(BootstrapError::CorruptLedger(String::from(
            "previous_stable record missing required verification flags",
        )));
    }
    if let Some(cand) = candidate
        && !cand.promotable
    {
        return Err(BootstrapError::CorruptLedger(String::from(
            "candidate record missing required verification flags",
        )));
    }
    match active_slot {
        ToolchainSlot::Recovery => Ok(()),
        ToolchainSlot::Stable if stable.is_none() => Err(BootstrapError::CorruptLedger(
            String::from("active_slot is Stable but stable record is missing"),
        )),
        ToolchainSlot::Candidate if candidate.is_none() => Err(BootstrapError::CorruptLedger(
            String::from("active_slot is Candidate but candidate record is missing"),
        )),
        _ => Ok(()),
    }
}

struct VerifiedMeta<'a> {
    ledger_generation: u64,
    toolchain_generation: u64,
    receipt_count: usize,
    recovery_bytes: &'a [u8],
}

fn verify_opt_record_slice<'a>(
    cur: &mut Cursor<'a>,
) -> Result<(Option<SlotMeta>, &'a [u8]), BootstrapError> {
    let start = cur.pos;
    let tag = cur.u8()?;
    match tag {
        0 => Ok((None, &cur.buf[start..cur.pos])),
        1 => {
            let generation = cur.u64()?;
            let provenance_hash = cur.hash32()?;
            let compiler_sha256 = cur.hash32()?;
            let linker_sha256 = cur.hash32()?;
            let sysroot_manifest_sha256 = cur.hash32()?;
            let source_closure_sha256 = cur.hash32()?;
            let built_artifact_sha256 = cur.hash32()?;
            let built_kernel_sha256 = cur.opt_hash32()?;
            let differential_corpus_sha256 = cur.opt_hash32()?;
            let target_triple = cur.str_slice(MAX_TARGET_LEN)?;
            let deterministic_flags = cur.str_slice(MAX_FLAGS_LEN)?;
            let verified_equivalence = cur.bool()?;
            let verified_differential = cur.bool()?;
            require_non_zero("provenance_hash", &provenance_hash)?;
            require_non_zero("compiler_sha256", &compiler_sha256)?;
            require_non_zero("linker_sha256", &linker_sha256)?;
            require_non_zero("sysroot_manifest_sha256", &sysroot_manifest_sha256)?;
            require_non_zero("source_closure_sha256", &source_closure_sha256)?;
            require_non_zero("built_artifact_sha256", &built_artifact_sha256)?;
            if let Some(kernel) = &built_kernel_sha256 {
                require_non_zero("built_kernel_sha256", kernel)?;
            }
            if let Some(diff) = &differential_corpus_sha256 {
                require_non_zero("differential_corpus_sha256", diff)?;
            }
            validate_ascii_field("target_triple", target_triple, MAX_TARGET_LEN, false)?;
            validate_ascii_field(
                "deterministic_flags",
                deterministic_flags,
                MAX_FLAGS_LEN,
                true,
            )?;
            let promotable = verified_equivalence
                && verified_differential
                && differential_corpus_sha256.is_some()
                && generation >= 1;
            Ok((
                Some(SlotMeta {
                    generation,
                    promotable,
                }),
                &cur.buf[start..cur.pos],
            ))
        }
        _ => Err(BootstrapError::CorruptLedger(String::from(
            "invalid optional toolchain record tag",
        ))),
    }
}

fn recovery_bytes_compatible(prev_rec_bytes: &[u8], staged_rec: Option<&ToolchainRecord>) -> bool {
    let mut cur = Cursor::new(prev_rec_bytes);
    match cur.u8() {
        Ok(0) => return true,
        Ok(1) => {}
        _ => return false,
    }
    let Some(r) = staged_rec else {
        return false;
    };
    let Ok(generation) = cur.u64() else {
        return false;
    };
    generation == r.generation
        && cur.hash32().ok().as_ref() == Some(&r.provenance_hash)
        && cur.hash32().ok().as_ref() == Some(&r.compiler_sha256)
        && cur.hash32().ok().as_ref() == Some(&r.linker_sha256)
        && cur.hash32().ok().as_ref() == Some(&r.sysroot_manifest_sha256)
        && cur.hash32().ok().as_ref() == Some(&r.source_closure_sha256)
        && cur.hash32().ok().as_ref() == Some(&r.built_artifact_sha256)
        && cur.opt_hash32().ok() == Some(r.built_kernel_sha256)
        && cur.opt_hash32().ok() == Some(r.differential_corpus_sha256)
        && cur.str_slice(MAX_TARGET_LEN).ok() == Some(r.target_triple.as_str())
        && cur.str_slice(MAX_FLAGS_LEN).ok() == Some(r.deterministic_flags.as_str())
        && cur.bool().ok() == Some(r.verified_equivalence)
        && cur.bool().ok() == Some(r.verified_differential)
        && cur.remaining() == 0
}

fn verify_encoded_meta(raw: &[u8]) -> Result<VerifiedMeta<'_>, BootstrapError> {
    const MIN_BYTES: usize = 8 + 4 + 8 + 8 + 4 + 8 + 8 + 32 + 4 + 4 + 4;
    if raw.len() < MIN_BYTES || raw.len() > MAX_BOOTSTRAP_STORE_BYTES {
        return Err(BootstrapError::CorruptLedger(String::from(
            "bootstrap ledger blob length out of bounds",
        )));
    }
    let body = &raw[..raw.len() - 4];
    let want_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
    if crc32_ieee(body) != want_crc {
        return Err(BootstrapError::CorruptLedger(String::from(
            "bootstrap ledger CRC32 mismatch",
        )));
    }
    let mut cur = Cursor::new(body);
    if cur.take(8)? != BOOTSTRAP_STORE_MAGIC {
        return Err(BootstrapError::CorruptLedger(String::from(
            "bootstrap ledger magic mismatch",
        )));
    }
    let version = cur.u32()?;
    if version != BOOTSTRAP_STORE_VERSION {
        return Err(BootstrapError::CorruptLedger(err_unsupported_version(
            version,
        )));
    }
    let ledger_generation = cur.u64()?;
    let toolchain_generation = cur.u64()?;
    let active_slot = ToolchainSlot::from_u8(cur.u8()?).ok_or_else(|| {
        BootstrapError::CorruptLedger(String::from("invalid active_slot discriminant"))
    })?;
    if cur.take(3)? != [0, 0, 0] {
        return Err(BootstrapError::CorruptLedger(String::from(
            "non-zero reserved header padding bytes",
        )));
    }
    let next_receipt_id = cur.u64()?;
    let chain_anchor_id = cur.u64()?;
    let chain_anchor_hash = cur.hash32()?;
    let (rec_meta, recovery_bytes) = verify_opt_record_slice(&mut cur)?;
    let (stable_meta, _) = verify_opt_record_slice(&mut cur)?;
    let (prev_stable_meta, _) = verify_opt_record_slice(&mut cur)?;
    let (cand_meta, _) = verify_opt_record_slice(&mut cur)?;
    validate_slot_meta(
        rec_meta,
        stable_meta,
        prev_stable_meta,
        cand_meta,
        active_slot,
        toolchain_generation,
    )?;

    let receipt_count = cur.u32()? as usize;
    if receipt_count > MAX_RECEIPTS {
        return Err(BootstrapError::CorruptLedger(err_receipt_count_exceeded(
            receipt_count,
        )));
    }
    if chain_anchor_id == 0 && !hashes_equal(&chain_anchor_hash, &ZERO_HASH) {
        return Err(BootstrapError::CorruptLedger(String::from(
            "non-zero chain_anchor_hash with chain_anchor_id 0",
        )));
    }
    let mut expected_prev = chain_anchor_hash;
    let mut expected_id = chain_anchor_id
        .checked_add(1)
        .ok_or(BootstrapError::GenerationOverflow)?;
    for _ in 0..receipt_count {
        let id = cur.u64()?;
        let timestamp_ns = cur.u64()?;
        let action = BootstrapAction::from_u8(cur.u8()?).ok_or_else(|| {
            BootstrapError::CorruptLedger(String::from("invalid BootstrapAction discriminant"))
        })?;
        let resulting_slot = ToolchainSlot::from_u8(cur.u8()?).ok_or_else(|| {
            BootstrapError::CorruptLedger(String::from("invalid receipt slot discriminant"))
        })?;
        let ok = cur.bool()?;
        if cur.u8()? != 0 {
            return Err(BootstrapError::CorruptLedger(String::from(
                "non-zero receipt padding byte",
            )));
        }
        let provenance_hash = cur.opt_hash32()?;
        let compiler_sha256 = cur.opt_hash32()?;
        let detail = cur.str_slice(MAX_TEXT_LEN)?;
        let prev_hash = cur.hash32()?;
        let entry_hash = cur.hash32()?;

        if id != expected_id {
            return Err(BootstrapError::CorruptLedger(err_receipt_id_gap(
                expected_id,
                id,
            )));
        }
        if !hashes_equal(&prev_hash, &expected_prev) {
            return Err(BootstrapError::CorruptLedger(err_receipt_tag(
                id,
                " prev_hash mismatch",
            )));
        }
        let computed = compute_receipt_entry_hash(&ReceiptHashFields {
            id,
            timestamp_ns,
            action: action as u8,
            resulting_slot: resulting_slot as u8,
            ok,
            provenance_hash,
            compiler_sha256,
            detail_bytes: detail.as_bytes(),
            prev_hash,
        });
        if !hashes_equal(&entry_hash, &computed) {
            return Err(BootstrapError::CorruptLedger(err_receipt_tag(
                id,
                " entry_hash tampered",
            )));
        }
        expected_prev = entry_hash;
        expected_id = expected_id
            .checked_add(1)
            .ok_or(BootstrapError::GenerationOverflow)?;
    }
    if cur.remaining() != 0 {
        return Err(BootstrapError::CorruptLedger(String::from(
            "trailing bytes in bootstrap ledger envelope",
        )));
    }
    if next_receipt_id != expected_id {
        return Err(BootstrapError::CorruptLedger(err_next_receipt_mismatch(
            next_receipt_id,
            expected_id,
        )));
    }

    Ok(VerifiedMeta {
        ledger_generation,
        toolchain_generation,
        receipt_count,
        recovery_bytes,
    })
}

#[inline]
fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn hashes_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u64;
    for (ca, cb) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        diff |= u64::from_ne_bytes(*ca) ^ u64::from_ne_bytes(*cb);
    }
    diff == 0
}

fn require_non_zero(field: &'static str, hash: &[u8; 32]) -> Result<(), BootstrapError> {
    if hashes_equal(hash, &ZERO_HASH) {
        return Err(BootstrapError::InvalidField {
            field,
            reason: String::from("SHA-256 digest must be non-zero"),
        });
    }
    Ok(())
}

fn validate_ascii_field(
    field: &'static str,
    value: &str,
    max_len: usize,
    allow_empty: bool,
) -> Result<(), BootstrapError> {
    if !allow_empty && value.trim().is_empty() {
        return Err(BootstrapError::InvalidField {
            field,
            reason: String::from("must be non-empty"),
        });
    }
    if value.len() > max_len {
        let mut reason = String::with_capacity(48);
        reason.push_str("length ");
        crate::notices::push_u64_dec(&mut reason, value.len() as u64);
        reason.push_str(" exceeds limit ");
        crate::notices::push_u64_dec(&mut reason, max_len as u64);
        return Err(BootstrapError::InvalidField { field, reason });
    }
    if !value.bytes().all(|b| (0x20..=0x7E).contains(&b)) {
        return Err(BootstrapError::InvalidField {
            field,
            reason: String::from("must contain printable ASCII characters only"),
        });
    }
    Ok(())
}

fn push_trunc_ascii_str(out: &mut String, max_len: usize, s: &str) {
    let rem = max_len.saturating_sub(out.len());
    if rem == 0 {
        return;
    }
    let bytes = s.as_bytes();
    let take = bytes.len().min(rem);
    let slice = &bytes[..take];
    if slice.iter().all(|&b| (0x20..=0x7E).contains(&b)) {
        // Every byte is printable ASCII (valid UTF-8).
        out.push_str(core::str::from_utf8(slice).unwrap_or(""));
        return;
    }
    for &b in slice {
        let ch = if (0x20..=0x7E).contains(&b) {
            b as char
        } else {
            '?'
        };
        out.push(ch);
    }
}

fn push_u64_stack(mut v: u64, buf: &mut [u8; 20]) -> &str {
    if v == 0 {
        buf[19] = b'0';
        return core::str::from_utf8(&buf[19..]).unwrap_or("0");
    }
    let mut pos = 20usize;
    while v > 0 {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    core::str::from_utf8(&buf[pos..]).unwrap_or("")
}

fn push_trunc_ascii_u64(out: &mut String, max_len: usize, val: u64) {
    let mut buf = [0u8; 20];
    push_trunc_ascii_str(out, max_len, push_u64_stack(val, &mut buf));
}

fn push_i32_dec(out: &mut String, val: i32) {
    if val < 0 {
        out.push('-');
    }
    crate::notices::push_u64_dec(out, u64::from(val.unsigned_abs()));
}

fn push_trunc_ascii_i32(out: &mut String, max_len: usize, val: i32) {
    if val < 0 {
        push_trunc_ascii_str(out, max_len, "-");
    }
    push_trunc_ascii_u64(out, max_len, u64::from(val.unsigned_abs()));
}

#[cold]
#[inline(never)]
fn err_receipt_id_gap(expected_id: u64, got_id: u64) -> String {
    let mut s = String::with_capacity(64);
    s.push_str("receipt id gap: expected ");
    crate::notices::push_u64_dec(&mut s, expected_id);
    s.push_str(", got ");
    crate::notices::push_u64_dec(&mut s, got_id);
    s
}

#[cold]
#[inline(never)]
fn err_receipt_tag(id: u64, suffix: &str) -> String {
    let mut s = String::with_capacity(32 + suffix.len());
    s.push_str("receipt ");
    crate::notices::push_u64_dec(&mut s, id);
    s.push_str(suffix);
    s
}

#[cold]
#[inline(never)]
fn err_next_receipt_mismatch(next_id: u64, expected_id: u64) -> String {
    let mut s = String::with_capacity(64);
    s.push_str("next_receipt_id ");
    crate::notices::push_u64_dec(&mut s, next_id);
    s.push_str(" != expected ");
    crate::notices::push_u64_dec(&mut s, expected_id);
    s
}

#[cold]
#[inline(never)]
fn err_encoded_len_exceeded(exact_len: usize) -> String {
    let mut s = String::with_capacity(72);
    s.push_str("encoded bootstrap ledger (");
    crate::notices::push_u64_dec(&mut s, exact_len as u64);
    s.push_str(" B) exceeds ");
    crate::notices::push_u64_dec(&mut s, MAX_BOOTSTRAP_STORE_BYTES as u64);
    s.push_str(" B limit");
    s
}

#[cold]
#[inline(never)]
fn err_unsupported_version(version: u32) -> String {
    let mut s = String::with_capacity(56);
    s.push_str("unsupported bootstrap ledger version ");
    crate::notices::push_u64_dec(&mut s, u64::from(version));
    s
}

#[cold]
#[inline(never)]
fn err_receipt_count_exceeded(receipt_count: usize) -> String {
    let mut s = String::with_capacity(48);
    s.push_str("receipt count ");
    crate::notices::push_u64_dec(&mut s, receipt_count as u64);
    s.push_str(" exceeds ");
    crate::notices::push_u64_dec(&mut s, MAX_RECEIPTS as u64);
    s
}

fn clean_detail_slice(raw: &str) -> &str {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "operator requested rollback"
    } else {
        trimmed
    }
}

fn write_sanitized_reason(out: &mut String, reason: &str, max_reason_bytes: usize) {
    for &b in reason.as_bytes().iter().take(max_reason_bytes) {
        if out.len() >= MAX_TEXT_LEN {
            break;
        }
        let ch = if (0x20..=0x7E).contains(&b) {
            b as char
        } else {
            '?'
        };
        out.push(ch);
    }
}

fn hash_opt_32(h: &mut Sha256, opt: Option<[u8; 32]>) {
    match opt {
        Some(bytes) => {
            h.update([1u8]);
            h.update(bytes);
        }
        None => h.update([0u8]),
    }
}

fn hash_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u32).to_le_bytes());
    h.update(s.as_bytes());
}

fn write_opt_hash(out: &mut Vec<u8>, opt: Option<[u8; 32]>) {
    match opt {
        Some(bytes) => {
            out.push(1);
            out.extend_from_slice(&bytes);
        }
        None => out.push(0),
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_opt_record(out: &mut Vec<u8>, rec: Option<&ToolchainRecord>) {
    match rec {
        None => out.push(0),
        Some(r) => {
            out.push(1);
            out.extend_from_slice(&r.generation.to_le_bytes());
            out.extend_from_slice(&r.provenance_hash);
            out.extend_from_slice(&r.compiler_sha256);
            out.extend_from_slice(&r.linker_sha256);
            out.extend_from_slice(&r.sysroot_manifest_sha256);
            out.extend_from_slice(&r.source_closure_sha256);
            out.extend_from_slice(&r.built_artifact_sha256);
            write_opt_hash(out, r.built_kernel_sha256);
            write_opt_hash(out, r.differential_corpus_sha256);
            write_str(out, &r.target_triple);
            write_str(out, &r.deterministic_flags);
            out.push(u8::from(r.verified_equivalence));
            out.push(u8::from(r.verified_differential));
        }
    }
}

fn encoded_opt_record_len(rec: Option<&ToolchainRecord>) -> usize {
    match rec {
        None => 1,
        Some(r) => {
            1 + 8
                + 6 * 32
                + if r.built_kernel_sha256.is_some() {
                    33
                } else {
                    1
                }
                + if r.differential_corpus_sha256.is_some() {
                    33
                } else {
                    1
                }
                + 2
                + r.target_triple.len()
                + 2
                + r.deterministic_flags.len()
                + 2
        }
    }
}

fn read_opt_record_into(
    cur: &mut Cursor<'_>,
    slot: &mut Option<ToolchainRecord>,
) -> Result<(), BootstrapError> {
    match cur.u8()? {
        0 => {
            *slot = None;
            Ok(())
        }
        1 => {
            let generation = cur.u64()?;
            let provenance_hash = cur.hash32()?;
            let compiler_sha256 = cur.hash32()?;
            let linker_sha256 = cur.hash32()?;
            let sysroot_manifest_sha256 = cur.hash32()?;
            let source_closure_sha256 = cur.hash32()?;
            let built_artifact_sha256 = cur.hash32()?;
            let built_kernel_sha256 = cur.opt_hash32()?;
            let differential_corpus_sha256 = cur.opt_hash32()?;
            let target_triple = cur.str_slice(MAX_TARGET_LEN)?;
            let deterministic_flags = cur.str_slice(MAX_FLAGS_LEN)?;
            let verified_equivalence = cur.bool()?;
            let verified_differential = cur.bool()?;
            if let Some(existing) = slot.as_mut() {
                existing.generation = generation;
                existing.provenance_hash = provenance_hash;
                existing.compiler_sha256 = compiler_sha256;
                existing.linker_sha256 = linker_sha256;
                existing.sysroot_manifest_sha256 = sysroot_manifest_sha256;
                existing.source_closure_sha256 = source_closure_sha256;
                existing.built_artifact_sha256 = built_artifact_sha256;
                existing.built_kernel_sha256 = built_kernel_sha256;
                existing.differential_corpus_sha256 = differential_corpus_sha256;
                existing.target_triple.clear();
                existing.target_triple.push_str(target_triple);
                existing.deterministic_flags.clear();
                existing.deterministic_flags.push_str(deterministic_flags);
                existing.verified_equivalence = verified_equivalence;
                existing.verified_differential = verified_differential;
            } else {
                *slot = Some(ToolchainRecord {
                    generation,
                    provenance_hash,
                    compiler_sha256,
                    linker_sha256,
                    sysroot_manifest_sha256,
                    source_closure_sha256,
                    built_artifact_sha256,
                    built_kernel_sha256,
                    differential_corpus_sha256,
                    target_triple: String::from(target_triple),
                    deterministic_flags: String::from(deterministic_flags),
                    verified_equivalence,
                    verified_differential,
                });
            }
            Ok(())
        }
        _ => Err(BootstrapError::CorruptLedger(String::from(
            "invalid optional toolchain record tag",
        ))),
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    const fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BootstrapError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| {
                BootstrapError::CorruptLedger(String::from("truncated bootstrap ledger"))
            })?;
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, BootstrapError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, BootstrapError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BootstrapError::CorruptLedger(String::from(
                "invalid boolean byte in bootstrap ledger",
            ))),
        }
    }

    fn u16(&mut self) -> Result<u16, BootstrapError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, BootstrapError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, BootstrapError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn hash32(&mut self) -> Result<[u8; 32], BootstrapError> {
        Ok(self.take(32)?.try_into().unwrap())
    }

    fn opt_hash32(&mut self) -> Result<Option<[u8; 32]>, BootstrapError> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.hash32()?)),
            _ => Err(BootstrapError::CorruptLedger(String::from(
                "invalid optional hash tag in bootstrap ledger",
            ))),
        }
    }

    fn str_slice(&mut self, max_len: usize) -> Result<&'a str, BootstrapError> {
        let len = usize::from(self.u16()?);
        if len > max_len {
            let mut s = String::with_capacity(56);
            s.push_str("bootstrap ledger string len ");
            crate::notices::push_u64_dec(&mut s, len as u64);
            s.push_str(" > ");
            crate::notices::push_u64_dec(&mut s, max_len as u64);
            return Err(BootstrapError::CorruptLedger(s));
        }
        let bytes = self.take(len)?;
        core::str::from_utf8(bytes).map_err(|_| {
            BootstrapError::CorruptLedger(String::from("non-UTF-8 string in bootstrap ledger"))
        })
    }
}
