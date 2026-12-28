//! Dual-backend (`Cranelift` + `LLVM`) + dual-linker (`cranos-ld` + `lld`) native toolchain
//! planning, SIMD & bare-metal kernel linker validation, and explicit Linux-free Naga/NAK GPU
//! shader provenance (`CRNSHP01`) verification.
//!
//! All types and validators are `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, and
//! zero-`format!` so both host tools and Ring-0 `cranos-kernel` enforce identical fail-closed
//! invariants.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::builder::NativeLayout;
use crate::shader_handles::{
    CrnpStageKey, crnp_header, is_supported_sm, lookup_crnp_key, parse_crnv,
};
use crate::toolchain::{Id, digest};
use crate::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, validate_entry_identifier, validate_spirv_binary,
};
use crate::worker::is_valid_rel_path;

/// Pinned Mesa `26.0.1` Ring-3 NAK compiler identity (`EXPECTED_COMPILER_ID` in `cranos-nak`).
pub const PINNED_NAK_COMPILER_ID: u64 = 0x48ad_b05d_8027_15ba;
/// Canonical Naga structural hash domain version recorded in shader provenance manifests.
pub const NAGA_PROVENANCE_VERSION: &str = "CRNP_NAGA_V1";
/// Wire header for deterministic, SHA-256-verified GPU shader provenance manifests.
pub const SHADER_PROVENANCE_MAGIC: &str = "CRNSHP01";
/// Maximum entries permitted in one `CRNSHP01` shader provenance manifest.
pub const MAX_SHADER_PROVENANCE_ENTRIES: usize = 256;
/// Maximum serialized byte size of one `CRNSHP01` shader provenance manifest (256 KiB).
pub const MAX_SHADER_PROVENANCE_BYTES: usize = 256 * 1024;
/// Maximum SIMD target features allowed in one compilation request.
pub const MAX_SIMD_FEATURES: usize = 12;

/// Native `CRANBLD1` tool path for the Cranelift-backed Rust compiler.
pub const TOOL_RUSTC_CRANELIFT: &str = "bin/rustc";
/// Native `CRANBLD1` tool path for the LLVM-backed Rust compiler (SIMD & full kernel builds).
pub const TOOL_RUSTC_LLVM: &str = "bin/rustc-llvm";
/// Native `CRANBLD1` tool path for CranOS's built-in static ELF64 linker (`cranos-ld`).
pub const TOOL_CRANOS_LD: &str = "bin/ld";
/// Native `CRANBLD1` tool path for native GNU-flavor `LLD` (`rust-lld` / `lld`).
pub const TOOL_LLD: &str = "bin/lld";
/// Native `CRANBLD1` tool path for the pinned Ring-3 Mesa `26.0.1` NAK shader compiler.
pub const TOOL_NAK_COMPILE: &str = "bin/nak-compile";
/// Verified higher-half bare-metal kernel linker script inside `CRANBLD1`.
pub const KERNEL_LINKER_SCRIPT_PATH: &str = "link/kernel.ld";
/// Verified bare-metal kernel target spec inside `CRANBLD1`.
pub const KERNEL_TARGET_SPEC_PATH: &str = "x86_64-cranos.json";

/// Code generation backend selected for a native CranOS compilation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CodegenBackend {
    /// Cranelift codegen backend (fast iteration, single-file and multi-crate hosted builds).
    #[default]
    Cranelift,
    /// LLVM codegen backend (AVX2/FMA SIMD-heavy crates and full bare-metal CranOS kernel).
    Llvm,
}

impl CodegenBackend {
    /// Returns the canonical lowercase backend name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cranelift => "cranelift",
            Self::Llvm => "llvm",
        }
    }

    /// Parses `"cranelift"` or `"llvm"` case-insensitively.
    pub fn parse(raw: &str) -> Result<Self, BackendSelectionError> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("cranelift") {
            Ok(Self::Cranelift)
        } else if trimmed.eq_ignore_ascii_case("llvm") {
            Ok(Self::Llvm)
        } else {
            Err(BackendSelectionError::UnknownCodegenBackend)
        }
    }

    /// Returns the `CRANBLD1` executable path corresponding to this backend.
    pub const fn tool_path(self) -> &'static str {
        match self {
            Self::Cranelift => TOOL_RUSTC_CRANELIFT,
            Self::Llvm => TOOL_RUSTC_LLVM,
        }
    }
}

/// Native ELF linker selected to link compiled static archives/objects inside CranOS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NativeLinker {
    /// Built-in pure-Rust static ELF64 linker (`bin/ld`).
    #[default]
    CranosLd,
    /// Native GNU-flavor `LLD` linker (`bin/lld`) supporting full linker scripts (`link/kernel.ld`).
    Lld,
}

impl NativeLinker {
    /// Returns the canonical lowercase linker identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CranosLd => "cranos-ld",
            Self::Lld => "lld",
        }
    }

    /// Parses `"cranos-ld"` / `"ld"` or `"lld"` / `"rust-lld"` case-insensitively.
    pub fn parse(raw: &str) -> Result<Self, BackendSelectionError> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("cranos-ld") || trimmed.eq_ignore_ascii_case("ld") {
            Ok(Self::CranosLd)
        } else if trimmed.eq_ignore_ascii_case("lld") || trimmed.eq_ignore_ascii_case("rust-lld") {
            Ok(Self::Lld)
        } else {
            Err(BackendSelectionError::UnknownLinker)
        }
    }

    /// Returns the `CRANBLD1` executable path corresponding to this linker.
    pub const fn tool_path(self) -> &'static str {
        match self {
            Self::CranosLd => TOOL_CRANOS_LD,
            Self::Lld => TOOL_LLD,
        }
    }
}

/// Allowlisted x86-64 SIMD / ISA target features supported by the native LLVM backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SimdFeature {
    Sse42,
    Avx,
    Avx2,
    Fma,
    F16c,
    Bmi1,
    Bmi2,
    Popcnt,
    Aes,
    Pclmulqdq,
    Sha,
    Xsave,
}

impl SimdFeature {
    /// Returns the canonical LLVM `+feature` token (without the leading `+`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sse42 => "sse4.2",
            Self::Avx => "avx",
            Self::Avx2 => "avx2",
            Self::Fma => "fma",
            Self::F16c => "f16c",
            Self::Bmi1 => "bmi1",
            Self::Bmi2 => "bmi2",
            Self::Popcnt => "popcnt",
            Self::Aes => "aes",
            Self::Pclmulqdq => "pclmulqdq",
            Self::Sha => "sha",
            Self::Xsave => "xsave",
        }
    }

    /// Parses a single allowlisted SIMD feature token (accepts optional leading `+`).
    pub fn parse(raw: &str) -> Result<Self, BackendSelectionError> {
        let tok = raw.trim();
        if tok.starts_with('-') {
            return Err(BackendSelectionError::UnsupportedSimdFeature);
        }
        let bare = tok.strip_prefix('+').unwrap_or(tok);
        match bare {
            "sse4.2" => Ok(Self::Sse42),
            "avx" => Ok(Self::Avx),
            "avx2" => Ok(Self::Avx2),
            "fma" => Ok(Self::Fma),
            "f16c" => Ok(Self::F16c),
            "bmi1" => Ok(Self::Bmi1),
            "bmi2" => Ok(Self::Bmi2),
            "popcnt" => Ok(Self::Popcnt),
            "aes" => Ok(Self::Aes),
            "pclmulqdq" => Ok(Self::Pclmulqdq),
            "sha" => Ok(Self::Sha),
            "xsave" => Ok(Self::Xsave),
            _ => Err(BackendSelectionError::UnsupportedSimdFeature),
        }
    }
}

/// Validated, deduplicated, deterministically ordered set of SIMD target features.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SimdFeatureSet {
    features: Vec<SimdFeature>,
}

impl SimdFeatureSet {
    /// Parses a comma-separated list of SIMD features (e.g. `"avx2,fma,f16c"`).
    pub fn parse_csv(raw: &str) -> Result<Self, BackendSelectionError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        let mut features = Vec::new();
        for part in trimmed.split(',') {
            if features.len() >= MAX_SIMD_FEATURES {
                return Err(BackendSelectionError::TooManySimdFeatures);
            }
            let feat = SimdFeature::parse(part)?;
            if features.contains(&feat) {
                return Err(BackendSelectionError::DuplicateSimdFeature);
            }
            features.push(feat);
        }
        features.sort_unstable();
        Ok(Self { features })
    }

    /// Returns true when no extra SIMD target features are enabled.
    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// Returns the ordered slice of validated SIMD features.
    pub fn as_slice(&self) -> &[SimdFeature] {
        &self.features
    }

    /// Formats the canonical `-Ctarget-feature=+f1,+f2` rustc flag into `out`.
    pub fn write_rustc_flag_into(&self, out: &mut String) {
        if self.features.is_empty() {
            return;
        }
        out.push_str("-Ctarget-feature=");
        for (i, feat) in self.features.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('+');
            out.push_str(feat.as_str());
        }
    }
}

/// Capabilities discovered inside a verified `CRANBLD1` toolchain volume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolchainBackendCapabilities {
    pub cranelift_present: bool,
    pub llvm_present: bool,
    pub cranos_ld_present: bool,
    pub lld_present: bool,
    pub kernel_linker_script_present: bool,
    pub kernel_target_spec_present: bool,
    pub nak_compiler_present: bool,
}

/// Structured fail-closed errors for backend, linker, SIMD, and target validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendSelectionError {
    UnknownCodegenBackend,
    UnknownLinker,
    UnsupportedSimdFeature,
    DuplicateSimdFeature,
    TooManySimdFeatures,
    MissingCraneliftBackend,
    MissingLlvmBackend,
    LlvmRequiredForSimd,
    MissingCranosLdLinker,
    MissingLldLinker,
    MissingKernelLinkerScript,
    MissingKernelTargetSpec,
    InvalidPath,
    InvalidCrateIdentifier,
    InvalidEdition,
    NoLinkerInputs,
}

impl BackendSelectionError {
    /// Returns a static diagnostic message with zero heap allocation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnknownCodegenBackend => "unknown codegen backend (expected cranelift or llvm)",
            Self::UnknownLinker => "unknown native linker (expected cranos-ld or lld)",
            Self::UnsupportedSimdFeature => "unsupported or disallowed SIMD target feature",
            Self::DuplicateSimdFeature => "duplicate SIMD target feature",
            Self::TooManySimdFeatures => "too many SIMD target features",
            Self::MissingCraneliftBackend => "bin/rustc (Cranelift) is not installed in CRANBLD1",
            Self::MissingLlvmBackend => "bin/rustc-llvm (LLVM) is not installed in CRANBLD1",
            Self::LlvmRequiredForSimd => {
                "explicit SIMD target features require the native LLVM backend (--backend llvm)"
            }
            Self::MissingCranosLdLinker => "bin/ld (cranos-ld) is not installed in CRANBLD1",
            Self::MissingLldLinker => "bin/lld (LLD) is not installed in CRANBLD1",
            Self::MissingKernelLinkerScript => {
                "link/kernel.ld is not installed in CRANBLD1 for LLD kernel linking"
            }
            Self::MissingKernelTargetSpec => {
                "x86_64-cranos.json is not installed in CRANBLD1 for bare-metal kernel builds"
            }
            Self::InvalidPath => "invalid or non-canonical workspace path",
            Self::InvalidCrateIdentifier => "invalid Rust crate identifier",
            Self::InvalidEdition => "unsupported Rust edition",
            Self::NoLinkerInputs => "linker invocation requires at least one object or archive",
        }
    }
}

impl ToolchainBackendCapabilities {
    /// Validates whether the requested `(backend, linker, layout, simd)` combination is supported
    /// by this verified `CRANBLD1` volume, failing closed on any missing binary or invalid pairing.
    pub fn validate_selection(
        self,
        backend: CodegenBackend,
        linker: NativeLinker,
        layout: NativeLayout,
        simd: &SimdFeatureSet,
    ) -> Result<(), BackendSelectionError> {
        if !simd.is_empty() && backend != CodegenBackend::Llvm {
            return Err(BackendSelectionError::LlvmRequiredForSimd);
        }
        match backend {
            CodegenBackend::Cranelift if !self.cranelift_present => {
                return Err(BackendSelectionError::MissingCraneliftBackend);
            }
            CodegenBackend::Llvm if !self.llvm_present => {
                return Err(BackendSelectionError::MissingLlvmBackend);
            }
            _ => {}
        }
        match linker {
            NativeLinker::CranosLd if !self.cranos_ld_present => {
                return Err(BackendSelectionError::MissingCranosLdLinker);
            }
            NativeLinker::Lld if !self.lld_present => {
                return Err(BackendSelectionError::MissingLldLinker);
            }
            _ => {}
        }
        if layout == NativeLayout::Kernel && linker == NativeLinker::Lld {
            if !self.kernel_linker_script_present {
                return Err(BackendSelectionError::MissingKernelLinkerScript);
            }
            if !self.kernel_target_spec_present {
                return Err(BackendSelectionError::MissingKernelTargetSpec);
            }
        }
        Ok(())
    }
}

fn is_valid_crate_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && !s.as_bytes()[0].is_ascii_digit()
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Builds canonical, injection-free `rustc` arguments for either Cranelift (`bin/rustc`) or
/// LLVM (`bin/rustc-llvm`), enforcing SIMD backend gating and bare-metal kernel target flags.
pub fn plan_codegen_args(
    backend: CodegenBackend,
    layout: NativeLayout,
    simd: &SimdFeatureSet,
    crate_name: &str,
    edition: &str,
    output_rel: &str,
    entry_rel: &str,
) -> Result<Vec<String>, BackendSelectionError> {
    if !simd.is_empty() && backend != CodegenBackend::Llvm {
        return Err(BackendSelectionError::LlvmRequiredForSimd);
    }
    if !is_valid_crate_ident(crate_name) {
        return Err(BackendSelectionError::InvalidCrateIdentifier);
    }
    if !matches!(edition, "2015" | "2018" | "2021" | "2024") {
        return Err(BackendSelectionError::InvalidEdition);
    }
    if !is_valid_rel_path(output_rel)
        || !is_valid_rel_path(entry_rel)
        || !entry_rel.ends_with(".rs")
    {
        return Err(BackendSelectionError::InvalidPath);
    }
    let mut args = Vec::with_capacity(18);
    let mut tool = String::with_capacity(1 + backend.tool_path().len());
    tool.push('/');
    tool.push_str(backend.tool_path());
    args.push(tool);

    let mut ed = String::with_capacity(10 + edition.len());
    ed.push_str("--edition=");
    ed.push_str(edition);
    args.push(ed);

    args.push(String::from(if layout == NativeLayout::Sandbox {
        "--crate-type=rlib"
    } else {
        "--crate-type=staticlib"
    }));

    let mut cn = String::with_capacity(13 + crate_name.len());
    cn.push_str("--crate-name=");
    cn.push_str(crate_name);
    args.push(cn);

    if layout == NativeLayout::Kernel && backend == CodegenBackend::Llvm {
        args.push(String::from("--target=/x86_64-cranos.json"));
    } else {
        args.push(String::from("--target=/x86_64-unknown-cranos.json"));
    }
    args.push(String::from("-Zunstable-options"));
    if backend == CodegenBackend::Llvm {
        args.push(String::from("-Zcodegen-backend=llvm"));
        args.push(String::from("-Copt-level=3"));
    } else {
        args.push(String::from("-Copt-level=2"));
    }
    args.push(String::from("-Cpanic=abort"));
    args.push(String::from("--sysroot=/"));
    if layout == NativeLayout::Kernel {
        args.push(String::from("-Cno-redzone=yes"));
    }
    if !simd.is_empty() {
        let mut feat_flag = String::with_capacity(64);
        simd.write_rustc_flag_into(&mut feat_flag);
        args.push(feat_flag);
    }
    args.push(String::from("-o"));
    let mut out_arg = String::with_capacity(1 + output_rel.len());
    out_arg.push('/');
    out_arg.push_str(output_rel);
    args.push(out_arg);

    let mut in_arg = String::with_capacity(1 + entry_rel.len());
    in_arg.push('/');
    in_arg.push_str(entry_rel);
    args.push(in_arg);
    Ok(args)
}

/// Builds canonical, injection-free linker arguments for either `cranos-ld` (`bin/ld`) or
/// GNU-flavor `lld` (`bin/lld`), binding `link/app.ld`, `link/sandbox.ld`, or `link/kernel.ld`.
pub fn plan_linker_args(
    linker: NativeLinker,
    layout: NativeLayout,
    output_rel: &str,
    inputs_rel: &[&str],
    exec_after: bool,
) -> Result<Vec<String>, BackendSelectionError> {
    if !is_valid_rel_path(output_rel) {
        return Err(BackendSelectionError::InvalidPath);
    }
    if inputs_rel.is_empty() {
        return Err(BackendSelectionError::NoLinkerInputs);
    }
    for &inp in inputs_rel {
        if !is_valid_rel_path(inp) {
            return Err(BackendSelectionError::InvalidPath);
        }
    }
    let mut args = Vec::with_capacity(12 + inputs_rel.len());
    match linker {
        NativeLinker::CranosLd => {
            args.push(String::from("cranos-ld"));
            args.push(String::from("--layout"));
            args.push(String::from(layout.as_str()));
            args.push(String::from("--entry"));
            args.push(String::from("_start"));
            if exec_after && layout == NativeLayout::Standalone {
                args.push(String::from("--exec"));
            }
            args.push(String::from("-o"));
            args.push(String::from(output_rel));
            for &inp in inputs_rel {
                args.push(String::from(inp));
            }
        }
        NativeLinker::Lld => {
            args.push(String::from("lld"));
            args.push(String::from("-flavor"));
            args.push(String::from("gnu"));
            args.push(String::from("-m"));
            args.push(String::from("elf_x86_64"));
            args.push(String::from("--nostdlib"));
            args.push(String::from("--gc-sections"));
            args.push(String::from("--build-id=none"));
            args.push(String::from("-e"));
            args.push(String::from("_start"));
            args.push(String::from("-T"));
            args.push(String::from(match layout {
                NativeLayout::Standalone => "/link/app.ld",
                NativeLayout::Sandbox => "/link/sandbox.ld",
                NativeLayout::Kernel => "/link/kernel.ld",
            }));
            args.push(String::from("-o"));
            let mut out_arg = String::with_capacity(1 + output_rel.len());
            out_arg.push('/');
            out_arg.push_str(output_rel);
            args.push(out_arg);
            for &inp in inputs_rel {
                let mut in_arg = String::with_capacity(1 + inp.len());
                in_arg.push('/');
                in_arg.push_str(inp);
                args.push(in_arg);
            }
        }
    }
    Ok(args)
}

// ============================================================================
// Explicit Linux-Free Naga / Ring-3 NAK Shader Provenance (`CRNSHP01`)
// ============================================================================

/// Execution origin recorded for a compiled GPU shader artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderCompilerOrigin {
    /// Compiled natively inside CranOS Ring-3 (`NAK_COMP.ELF` / `bin/nak-compile`, 0 Linux boots).
    Ring3Nak,
    /// Precompiled offline via `tools/cranos-shader-precompile` against the pinned Mesa NAK binary.
    OfflinePinnedNak,
    /// Disallowed Linux builder guest compilation (always rejected fail-closed).
    LinuxGuestDisallowed,
}

impl ShaderCompilerOrigin {
    /// Returns the wire tag stored in `CRNSHP01` records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ring3Nak => "ring3_nak",
            Self::OfflinePinnedNak => "offline_pinned_nak",
            Self::LinuxGuestDisallowed => "linux_guest",
        }
    }

    /// Parses a wire origin tag.
    pub fn parse(raw: &str) -> Result<Self, ShaderProvenanceError> {
        match raw {
            "ring3_nak" => Ok(Self::Ring3Nak),
            "offline_pinned_nak" => Ok(Self::OfflinePinnedNak),
            "linux_guest" => Ok(Self::LinuxGuestDisallowed),
            _ => Err(ShaderProvenanceError::UnknownOrigin),
        }
    }
}

/// Complete provenance record binding WGSL -> Naga SPIR-V -> Ring-3 NAK -> CRNV v1 -> CRNP v2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderBuildArtifact {
    pub wgsl_sha256: Id,
    pub naga_version: String,
    pub spirv_sha256: Id,
    pub nak_elf_sha256: Id,
    pub compiler_id: u64,
    pub target_sm: u32,
    pub stage: ShaderStage,
    pub entry_point: String,
    pub stage_key: CrnpStageKey,
    pub crnv_sha256: Id,
    pub crnp_sha256: Id,
    pub origin: ShaderCompilerOrigin,
    pub linux_guest_boots: u64,
}

/// Fail-closed validation errors for explicit GPU shader provenance tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderProvenanceError {
    HiddenLinuxDependency,
    UnsupportedNagaVersion,
    CompilerIdMismatch,
    UnsupportedSm,
    InvalidEntryPoint,
    InvalidSpirv,
    WgslDigestMismatch,
    SpirvDigestMismatch,
    NakBinaryDigestMismatch,
    CrnvDigestMismatch,
    MalformedCrnv,
    CrnvSmMismatch,
    CrnpDigestMismatch,
    MalformedCrnp,
    LegacyWildcardCrnpRejected,
    CrnpCompilerIdMismatch,
    CrnpSmMismatch,
    CrnpStageMissingOrTampered,
    UnknownOrigin,
    ManifestFormatError,
    ManifestLimitExceeded,
    DuplicateArtifactKey,
}

impl ShaderProvenanceError {
    /// Returns a static diagnostic string with zero heap allocation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HiddenLinuxDependency => {
                "shader artifact carries a forbidden Linux guest dependency"
            }
            Self::UnsupportedNagaVersion => "unexpected Naga lowering version tag",
            Self::CompilerIdMismatch => "NAK compiler_id does not match pinned Mesa 26.0.1 ID",
            Self::UnsupportedSm => "unsupported target GPU SM architecture",
            Self::InvalidEntryPoint => "invalid shader entry point identifier",
            Self::InvalidSpirv => "invalid SPIR-V binary input",
            Self::WgslDigestMismatch => "WGSL source SHA-256 mismatch",
            Self::SpirvDigestMismatch => "Naga-lowered SPIR-V SHA-256 mismatch",
            Self::NakBinaryDigestMismatch => "pinned Ring-3 NAK compiler ELF SHA-256 mismatch",
            Self::CrnvDigestMismatch => "compiled CRNV v1 SHA-256 mismatch",
            Self::MalformedCrnv => "malformed CRNV v1 shader payload",
            Self::CrnvSmMismatch => "CRNV v1 SM target does not match provenance target_sm",
            Self::CrnpDigestMismatch => "packaged CRNP v2 archive SHA-256 mismatch",
            Self::MalformedCrnp => "malformed CRNP shader archive",
            Self::LegacyWildcardCrnpRejected => {
                "unpinned CRNP v1 wildcard archive rejected (CRNP v2 compiler_id pin required)"
            }
            Self::CrnpCompilerIdMismatch => "CRNP v2 header compiler_id mismatch",
            Self::CrnpSmMismatch => "CRNP v2 header SM mismatch",
            Self::CrnpStageMissingOrTampered => {
                "CRNP v2 archive stage payload is missing or does not match CRNV v1 bytes"
            }
            Self::UnknownOrigin => "unknown shader compiler origin",
            Self::ManifestFormatError => "malformed CRNSHP01 shader provenance manifest",
            Self::ManifestLimitExceeded => "CRNSHP01 shader provenance manifest exceeds limits",
            Self::DuplicateArtifactKey => "duplicate shader stage key in CRNSHP01 manifest",
        }
    }
}

/// Verifies every cryptographic link in one shader artifact's Linux-free provenance chain:
/// `WGSL -> Naga (CRNP_NAGA_V1) -> SPIR-V -> pinned Ring-3 NAK ELF -> CRNV v1 -> CRNP v2`.
#[allow(clippy::too_many_arguments)]
pub fn verify_shader_artifact_provenance(
    artifact: &ShaderBuildArtifact,
    raw_wgsl: &[u8],
    raw_spirv: &[u8],
    raw_crnv: &[u8],
    raw_crnp: &[u8],
    expected_nak_elf_sha256: Id,
) -> Result<(), ShaderProvenanceError> {
    if artifact.origin == ShaderCompilerOrigin::LinuxGuestDisallowed
        || artifact.linux_guest_boots != 0
    {
        return Err(ShaderProvenanceError::HiddenLinuxDependency);
    }
    if artifact.naga_version != NAGA_PROVENANCE_VERSION {
        return Err(ShaderProvenanceError::UnsupportedNagaVersion);
    }
    if artifact.compiler_id != PINNED_NAK_COMPILER_ID {
        return Err(ShaderProvenanceError::CompilerIdMismatch);
    }
    if !is_supported_sm(artifact.target_sm) {
        return Err(ShaderProvenanceError::UnsupportedSm);
    }
    if validate_entry_identifier(&artifact.entry_point).is_err() {
        return Err(ShaderProvenanceError::InvalidEntryPoint);
    }
    if validate_spirv_binary(
        raw_spirv,
        Some(artifact.stage),
        Some(&artifact.entry_point),
        ShaderCompilePolicy::default(),
    )
    .is_err()
    {
        return Err(ShaderProvenanceError::InvalidSpirv);
    }
    if artifact.nak_elf_sha256 != expected_nak_elf_sha256 || expected_nak_elf_sha256 == [0u8; 32] {
        return Err(ShaderProvenanceError::NakBinaryDigestMismatch);
    }
    let wgsl_actual: Id = Sha256::digest(raw_wgsl).into();
    if wgsl_actual != artifact.wgsl_sha256 {
        return Err(ShaderProvenanceError::WgslDigestMismatch);
    }
    let spirv_actual: Id = Sha256::digest(raw_spirv).into();
    if spirv_actual != artifact.spirv_sha256 {
        return Err(ShaderProvenanceError::SpirvDigestMismatch);
    }
    let crnv_actual: Id = Sha256::digest(raw_crnv).into();
    if crnv_actual != artifact.crnv_sha256 {
        return Err(ShaderProvenanceError::CrnvDigestMismatch);
    }
    let parsed_crnv = parse_crnv(raw_crnv).ok_or(ShaderProvenanceError::MalformedCrnv)?;
    if parsed_crnv.sm != artifact.target_sm {
        return Err(ShaderProvenanceError::CrnvSmMismatch);
    }
    let crnp_actual: Id = Sha256::digest(raw_crnp).into();
    if crnp_actual != artifact.crnp_sha256 {
        return Err(ShaderProvenanceError::CrnpDigestMismatch);
    }
    let hdr = crnp_header(raw_crnp).ok_or(ShaderProvenanceError::MalformedCrnp)?;
    if hdr.version != 2 {
        return Err(ShaderProvenanceError::LegacyWildcardCrnpRejected);
    }
    if hdr.compiler_id != artifact.compiler_id {
        return Err(ShaderProvenanceError::CrnpCompilerIdMismatch);
    }
    if hdr.sm != artifact.target_sm {
        return Err(ShaderProvenanceError::CrnpSmMismatch);
    }
    let stored_stage = lookup_crnp_key(raw_crnp, artifact.stage_key)
        .ok_or(ShaderProvenanceError::CrnpStageMissingOrTampered)?;
    if stored_stage != raw_crnv {
        return Err(ShaderProvenanceError::CrnpStageMissingOrTampered);
    }
    Ok(())
}

fn push_id_hex(out: &mut String, id: Id) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for b in id {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}

fn push_u64_hex16(out: &mut String, val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for i in 0..16 {
        let nib = ((val >> (60 - i * 4)) & 0x0f) as usize;
        out.push(HEX[nib] as char);
    }
}

fn push_u64_dec(out: &mut String, mut n: u64) {
    if n == 0 {
        out.push('0');
        return;
    }
    let mut tmp = [0u8; 20];
    let mut len = 0usize;
    while n > 0 {
        tmp[len] = b'0' + (n % 10) as u8;
        len += 1;
        n /= 10;
    }
    for i in (0..len).rev() {
        out.push(tmp[i] as char);
    }
}

fn stage_wire_name(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
    }
}

fn parse_stage_wire(raw: &str) -> Result<ShaderStage, ShaderProvenanceError> {
    match raw {
        "vertex" => Ok(ShaderStage::Vertex),
        "fragment" => Ok(ShaderStage::Fragment),
        "compute" => Ok(ShaderStage::Compute),
        _ => Err(ShaderProvenanceError::ManifestFormatError),
    }
}

/// Encodes a set of verified [`ShaderBuildArtifact`]s into a deterministic `CRNSHP01` wire
/// manifest and returns `(manifest_bytes, manifest_sha256)`.
pub fn encode_shader_provenance_manifest(
    artifacts: &[ShaderBuildArtifact],
) -> Result<(Vec<u8>, Id), ShaderProvenanceError> {
    if artifacts.is_empty() || artifacts.len() > MAX_SHADER_PROVENANCE_ENTRIES {
        return Err(ShaderProvenanceError::ManifestLimitExceeded);
    }
    let mut text = String::with_capacity(64 + artifacts.len() * 384);
    text.push_str(SHADER_PROVENANCE_MAGIC);
    text.push('\n');
    for a in artifacts {
        if a.origin == ShaderCompilerOrigin::LinuxGuestDisallowed || a.linux_guest_boots != 0 {
            return Err(ShaderProvenanceError::HiddenLinuxDependency);
        }
        if a.naga_version != NAGA_PROVENANCE_VERSION {
            return Err(ShaderProvenanceError::UnsupportedNagaVersion);
        }
        if a.compiler_id != PINNED_NAK_COMPILER_ID {
            return Err(ShaderProvenanceError::CompilerIdMismatch);
        }
        if !is_supported_sm(a.target_sm) {
            return Err(ShaderProvenanceError::UnsupportedSm);
        }
        if validate_entry_identifier(&a.entry_point).is_err() {
            return Err(ShaderProvenanceError::InvalidEntryPoint);
        }
        text.push_str(a.origin.as_str());
        text.push(' ');
        push_u64_dec(&mut text, a.linux_guest_boots);
        text.push(' ');
        text.push_str(&a.naga_version);
        text.push(' ');
        push_u64_hex16(&mut text, a.compiler_id);
        text.push(' ');
        push_u64_dec(&mut text, u64::from(a.target_sm));
        text.push(' ');
        text.push_str(stage_wire_name(a.stage));
        text.push(' ');
        text.push_str(&a.entry_point);
        text.push(' ');
        push_u64_hex16(&mut text, a.stage_key.source_hash);
        text.push(' ');
        push_u64_hex16(&mut text, a.stage_key.overrides_hash);
        text.push(' ');
        push_u64_hex16(&mut text, a.stage_key.entry_hash);
        text.push(' ');
        push_id_hex(&mut text, a.wgsl_sha256);
        text.push(' ');
        push_id_hex(&mut text, a.spirv_sha256);
        text.push(' ');
        push_id_hex(&mut text, a.nak_elf_sha256);
        text.push(' ');
        push_id_hex(&mut text, a.crnv_sha256);
        text.push(' ');
        push_id_hex(&mut text, a.crnp_sha256);
        text.push('\n');
    }
    if text.len() > MAX_SHADER_PROVENANCE_BYTES {
        return Err(ShaderProvenanceError::ManifestLimitExceeded);
    }
    let bytes = text.into_bytes();
    let pin: Id = Sha256::digest(&bytes).into();
    Ok((bytes, pin))
}

/// Decodes and verifies a `CRNSHP01` shader provenance manifest against its pinned SHA-256,
/// rejecting any tamper, Linux-tainted entry, wrong compiler ID, or duplicate stage key.
pub fn decode_and_verify_shader_provenance_manifest(
    bytes: &[u8],
    expected_pin: Id,
) -> Result<Vec<ShaderBuildArtifact>, ShaderProvenanceError> {
    if bytes.is_empty() || bytes.len() > MAX_SHADER_PROVENANCE_BYTES {
        return Err(ShaderProvenanceError::ManifestLimitExceeded);
    }
    let actual_pin: Id = Sha256::digest(bytes).into();
    if actual_pin != expected_pin {
        return Err(ShaderProvenanceError::ManifestFormatError);
    }
    let text =
        core::str::from_utf8(bytes).map_err(|_| ShaderProvenanceError::ManifestFormatError)?;
    let mut lines = text.lines();
    if lines.next() != Some(SHADER_PROVENANCE_MAGIC) {
        return Err(ShaderProvenanceError::ManifestFormatError);
    }
    let mut out = Vec::new();
    for line in lines {
        if out.len() >= MAX_SHADER_PROVENANCE_ENTRIES {
            return Err(ShaderProvenanceError::ManifestLimitExceeded);
        }
        let mut fields = line.split(' ');
        let origin = ShaderCompilerOrigin::parse(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )?;
        let linux_guest_boots = fields
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        if origin == ShaderCompilerOrigin::LinuxGuestDisallowed || linux_guest_boots != 0 {
            return Err(ShaderProvenanceError::HiddenLinuxDependency);
        }
        let naga_version = fields
            .next()
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        if naga_version != NAGA_PROVENANCE_VERSION {
            return Err(ShaderProvenanceError::UnsupportedNagaVersion);
        }
        let compiler_id = fields
            .next()
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        if compiler_id != PINNED_NAK_COMPILER_ID {
            return Err(ShaderProvenanceError::CompilerIdMismatch);
        }
        let target_sm = fields
            .next()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        if !is_supported_sm(target_sm) {
            return Err(ShaderProvenanceError::UnsupportedSm);
        }
        let stage = parse_stage_wire(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )?;
        let entry_point = fields
            .next()
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        if validate_entry_identifier(entry_point).is_err() {
            return Err(ShaderProvenanceError::InvalidEntryPoint);
        }
        let source_hash = fields
            .next()
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        let overrides_hash = fields
            .next()
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        let entry_hash = fields
            .next()
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or(ShaderProvenanceError::ManifestFormatError)?;
        let stage_key = CrnpStageKey {
            source_hash,
            overrides_hash,
            entry_hash,
        };
        let wgsl_sha256 = digest(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )
        .map_err(|_| ShaderProvenanceError::ManifestFormatError)?;
        let spirv_sha256 = digest(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )
        .map_err(|_| ShaderProvenanceError::ManifestFormatError)?;
        let nak_elf_sha256 = digest(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )
        .map_err(|_| ShaderProvenanceError::ManifestFormatError)?;
        let crnv_sha256 = digest(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )
        .map_err(|_| ShaderProvenanceError::ManifestFormatError)?;
        let crnp_sha256 = digest(
            fields
                .next()
                .ok_or(ShaderProvenanceError::ManifestFormatError)?,
        )
        .map_err(|_| ShaderProvenanceError::ManifestFormatError)?;
        if fields.next().is_some() {
            return Err(ShaderProvenanceError::ManifestFormatError);
        }
        if out.iter().any(|existing: &ShaderBuildArtifact| {
            existing.stage_key == stage_key && existing.target_sm == target_sm
        }) {
            return Err(ShaderProvenanceError::DuplicateArtifactKey);
        }
        out.push(ShaderBuildArtifact {
            wgsl_sha256,
            naga_version: String::from(naga_version),
            spirv_sha256,
            nak_elf_sha256,
            compiler_id,
            target_sm,
            stage,
            entry_point: String::from(entry_point),
            stage_key,
            crnv_sha256,
            crnp_sha256,
            origin,
            linux_guest_boots,
        });
    }
    if out.is_empty() {
        return Err(ShaderProvenanceError::ManifestFormatError);
    }
    Ok(out)
}
