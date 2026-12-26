//! End-to-end native offline multi-crate workspace build, incremental cache, build-script
//! directive validation, native `elf_link` linking, and `elf_loader_policy` verification
//! pipeline (Track F Stage 3).
//!
//! Unifies five core Track F building blocks into a single pure-safe (`#![forbid(unsafe_code)]`,
//! `#![no_std]` + `alloc`), deterministic, Linux-free build pipeline:
//! - [`crate::cargo_graph`]: offline `Cargo.toml` / `Cargo.lock` planning, host/target plane
//!   splitting, topological wave scheduling, and SHA-256 unit cache keys.
//! - [`crate::proc_macro_sandbox`]: Ring-3 sandbox confinement, directive quotas, and resource
//!   bounds for `build.rs` and procedural macros.
//! - [`crate::elf_archive`]: zero-copy `.rlib` / `.a` archive verification before linking.
//! - [`crate::elf_link`]: pure-safe static ELF64 linking pulling only demanded archive members
//!   with zero external `ld`/`lld`/`gcc`.
//! - [`crate::elf_loader_policy`]: zero-allocation Ring-3 `W^X`, alignment, guard-page, and
//!   ASLR validation of every linked ELF64 binary.

#![forbid(unsafe_code)]

use alloc::{collections::BTreeSet, format, string::String, vec, vec::Vec};
use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};
use sha2::{Digest, Sha256};

use crate::cargo_graph::{
    BuildGraph, BuildUnit, CargoGraphError, CompileTarget, RustcInvocation, UnitId, UnitKind,
};
use crate::elf_archive::Archive;
use crate::elf_link::{LinkConfig, LinkInput, LinkStats, link};
use crate::elf_loader_policy::{
    AslrLayoutPlan, AslrMode, BinaryTrustTier, ElfImageSpec, ElfLoadDeny, ElfLoaderPolicy,
    ElfLoaderPolicyError, ElfObjectType, ElfSegmentSpec, MAX_LOAD_SEGMENTS, MAX_PLANNED_REGIONS,
    MappedRegion, RegionKind, SegmentFlags, TlsSegmentSpec,
};
use crate::proc_macro_sandbox::{
    ExecutionRing, InvocationId, InvocationSpec, MacroExecKind, ProcMacroSandbox,
    ProcMacroSandboxConfig, ResourceUsageSample, SandboxDecision, SandboxDeny, SandboxError,
    SandboxIoOp,
};

/// Maximum accepted stdout byte length from a single `build.rs` invocation (`512 KiB`).
pub const MAX_BUILD_SCRIPT_STDOUT_BYTES: usize = 512 * 1024;
/// Maximum accepted byte length for a single `build.rs` directive line (`4 KiB`).
pub const MAX_BUILD_SCRIPT_DIRECTIVE_LINE_BYTES: usize = 4 * 1024;
/// Maximum validated directives accepted from a single `build.rs` invocation.
pub const MAX_BUILD_SCRIPT_DIRECTIVES: usize = 512;
/// Maximum accepted byte length of a single cached or linked artifact (`64 MiB`).
pub const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

const BUILD_SCRIPT_OUT_DOMAIN: &[u8] = b"CRANOS-BUILD-SCRIPT-OUT-V1\0";
const PIPELINE_UNIT_KEY_DOMAIN: &[u8] = b"CRANOS-PIPELINE-UNIT-V1\0";
const PIPELINE_RECEIPT_DOMAIN: &[u8] = b"CRANOS-PIPELINE-RECEIPT-V1\0";

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PT_INTERP: u32 = 3;
const PT_TLS: u32 = 7;
const PT_GNU_STACK: u32 = 0x6474_E551;
const PT_GNU_RELRO: u32 = 0x6474_E552;

const SENSITIVE_ABS_PREFIXES: &[&str] = &[
    "/cranos", "/esp", "/home", "/etc", "/proc", "/sys", "/dev", "/root", "/var/run",
];

/// Fail-closed reason why a `build.rs` directive line was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DirectiveRejectReason {
    /// Line exceeded [`MAX_BUILD_SCRIPT_DIRECTIVE_LINE_BYTES`].
    LineTooLong,
    /// Line contained NUL, ASCII control characters, or Unicode bidirectional overrides.
    ContainsNulOrControl,
    /// Path contained `..` traversal, backslashes, repeated slashes, or a sensitive host root.
    PathTraversal,
    /// Value contained shell metacharacters (`;`, `|`, `&`, `` ` ``, `$`, `<`, `>`).
    ShellMetacharacter,
    /// Arbitrary `rustc` or linker flag injection (`rustc-flags`, `rustc-link-arg*`) is forbidden.
    ArbitraryRustcFlagForbidden,
    /// Unrecognized `cargo:` / `cargo::` directive verb.
    UnknownDirective,
    /// Directive syntax was malformed (missing `=`, empty key, or invalid identifier).
    MalformedSyntax,
    /// Total directives exceeded [`MAX_BUILD_SCRIPT_DIRECTIVES`].
    TooManyDirectives,
    /// Total `build.rs` stdout exceeded [`MAX_BUILD_SCRIPT_STDOUT_BYTES`].
    StdoutTooLarge,
}

impl fmt::Display for DirectiveRejectReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LineTooLong => f.write_str("build-script directive line exceeds length cap"),
            Self::ContainsNulOrControl => {
                f.write_str("build-script directive contains NUL, control, or bidi characters")
            }
            Self::PathTraversal => {
                f.write_str("build-script directive path contains traversal or sensitive root")
            }
            Self::ShellMetacharacter => {
                f.write_str("build-script directive contains shell metacharacters")
            }
            Self::ArbitraryRustcFlagForbidden => {
                f.write_str("arbitrary rustc/linker flag injection directives are forbidden")
            }
            Self::UnknownDirective => f.write_str("unknown build-script cargo directive"),
            Self::MalformedSyntax => f.write_str("malformed build-script cargo directive syntax"),
            Self::TooManyDirectives => f.write_str("build-script exceeded directive count limit"),
            Self::StdoutTooLarge => f.write_str("build-script stdout exceeded size cap"),
        }
    }
}

/// Zero-allocation borrowed representation of one validated `build.rs` directive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildScriptDirectiveRef<'a> {
    /// `cargo::rustc-cfg=<expr>`
    RustcCfg(&'a str),
    /// `cargo::rustc-env=<key>=<value>`
    RustcEnv {
        /// Environment variable key.
        key: &'a str,
        /// Environment variable value.
        value: &'a str,
    },
    /// `cargo::rustc-link-lib=[<kind>=]<name>`
    RustcLinkLib {
        /// Optional library kind (`static`, `dylib`, `framework`, `raw-dylib`, `bundle`).
        kind: Option<&'a str>,
        /// Library name.
        name: &'a str,
    },
    /// `cargo::rustc-link-search=[<kind>=]<path>`
    RustcLinkSearch {
        /// Optional search kind (`dependency`, `crate`, `native`, `framework`, `all`).
        kind: Option<&'a str>,
        /// Validated search directory path.
        path: &'a str,
    },
    /// `cargo::rerun-if-changed=<path>`
    RerunIfChanged(&'a str),
    /// `cargo::rerun-if-env-changed=<key>`
    RerunIfEnvChanged(&'a str),
    /// `cargo::warning=<message>`
    Warning(&'a str),
}

/// Owned validated `cargo::rustc-link-lib` entry.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LinkLibSpec {
    /// Optional validated link library kind.
    pub kind: Option<String>,
    /// Validated library name.
    pub name: String,
}

/// Owned validated `cargo::rustc-link-search` entry.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct LinkSearchSpec {
    /// Optional validated link search kind.
    pub kind: Option<String>,
    /// Validated search directory path.
    pub path: String,
}

/// Canonical validated output collected from a `build.rs` invocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ValidatedBuildScriptOutput {
    /// Sorted, deduplicated `--cfg` expressions.
    pub cfgs: Vec<String>,
    /// Deterministically sorted `(key, value)` environment pairs injected into the crate.
    pub envs: Vec<(String, String)>,
    /// Ordered, deduplicated link libraries.
    pub link_libs: Vec<LinkLibSpec>,
    /// Ordered, deduplicated link search paths.
    pub link_search_paths: Vec<LinkSearchSpec>,
    /// Sorted, deduplicated `rerun-if-changed` paths.
    pub rerun_if_changed: Vec<String>,
    /// Sorted, deduplicated `rerun-if-env-changed` keys.
    pub rerun_if_env_changed: Vec<String>,
    /// Collected diagnostic warnings.
    pub warnings: Vec<String>,
    /// Domain-separated SHA-256 digest of all validated build-script outputs.
    pub output_sha256: [u8; 32],
}

impl ValidatedBuildScriptOutput {
    /// Applies validated `cfg`, `link-search`, and `link-lib` directives onto `invocation`.
    pub fn apply_to_invocation(&self, invocation: &mut RustcInvocation) {
        for cfg in &self.cfgs {
            invocation.args.push(String::from("--cfg"));
            invocation.args.push(cfg.clone());
        }
        for search in &self.link_search_paths {
            invocation.args.push(String::from("-L"));
            if let Some(kind) = &search.kind {
                invocation.args.push(format!("{kind}={}", search.path));
            } else {
                invocation.args.push(search.path.clone());
            }
        }
        for lib in &self.link_libs {
            invocation.args.push(String::from("-l"));
            if let Some(kind) = &lib.kind {
                invocation.args.push(format!("{kind}={}", lib.name));
            } else {
                invocation.args.push(lib.name.clone());
            }
        }
    }
}

/// Fail-closed error returned by [`CargoPipeline::execute`] and pipeline helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineError {
    /// Build was cooperatively cancelled between waves or units without corrupting the cache.
    Cancelled {
        /// Wave index active when cancellation was observed.
        wave: usize,
        /// Number of units completed cleanly before aborting.
        completed_units: usize,
    },
    /// Underlying build-graph planning error.
    Graph(CargoGraphError),
    /// A `build.rs` stdout directive failed strict validation.
    BuildScriptDirective {
        /// 1-based stdout line number (`0` for total-stdout/quota violations).
        line: usize,
        /// Rejection reason.
        reason: DirectiveRejectReason,
    },
    /// Sandbox configuration or invocation setup failed fail-closed.
    SandboxConfig(SandboxError),
    /// Sandbox runtime policy denied a build-script or proc-macro action or quota.
    SandboxDenied {
        /// Offending compilation unit.
        unit: UnitId,
        /// Exact sandbox denial code.
        deny: SandboxDeny,
    },
    /// Pluggable compiler backend failed compiling a unit.
    BackendCompileFailed {
        /// Failing compilation unit.
        unit: UnitId,
        /// Crate name.
        crate_name: String,
        /// Backend diagnostic message.
        message: String,
    },
    /// Cached artifact bytes failed SHA-256 content integrity verification.
    ArtifactTampered {
        /// Unit whose cached artifact failed verification.
        unit: UnitId,
        /// Expected SHA-256 digest recorded at store time.
        expected: [u8; 32],
        /// Recomputed SHA-256 digest of the stored bytes.
        actual: [u8; 32],
    },
    /// Compiled or linked artifact exceeded [`MAX_ARTIFACT_BYTES`].
    ArtifactTooLarge {
        /// Offending unit.
        unit: UnitId,
        /// Actual byte length.
        bytes: usize,
        /// Maximum permitted byte length.
        max: usize,
    },
    /// Archive (`.rlib`/`.a`) failed zero-copy structural verification via [`crate::elf_archive`].
    ArchiveInvalid {
        /// Offending library unit.
        unit: UnitId,
        /// Archive parser diagnostic.
        message: String,
    },
    /// Pure-safe native linking via [`crate::elf_link`] failed.
    LinkFailed {
        /// Offending binary unit.
        unit: UnitId,
        /// Linker diagnostic.
        message: String,
    },
    /// Linked ELF64 binary had malformed headers or program headers.
    ElfHeaderInvalid {
        /// Offending binary unit.
        unit: UnitId,
        /// Structural reason.
        reason: &'static str,
    },
    /// Linked ELF64 binary was rejected by [`crate::elf_loader_policy`].
    LoaderPolicyDenied {
        /// Offending binary unit.
        unit: UnitId,
        /// Hardened Ring-3 loader denial code.
        deny: ElfLoadDeny,
    },
    /// Configured [`ElfLoaderPolicy`] failed bounds validation.
    InvalidLoaderPolicy(ElfLoaderPolicyError),
    /// A required prerequisite unit artifact was absent when building a dependent unit.
    MissingDependencyArtifact {
        /// Dependent unit.
        unit: UnitId,
        /// Missing prerequisite unit.
        dep: UnitId,
    },
    /// Output slice passed to a zero-allocation probe helper was smaller than `graph.units().len()`.
    ProbeBufferTooSmall {
        /// Required length.
        needed: usize,
        /// Provided length.
        provided: usize,
    },
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled {
                wave,
                completed_units,
            } => write!(
                f,
                "build cancelled at wave {wave} after {completed_units} completed units"
            ),
            Self::Graph(err) => write!(f, "cargo graph error: {err}"),
            Self::BuildScriptDirective { line, reason } => {
                write!(
                    f,
                    "build-script directive rejected on line {line}: {reason}"
                )
            }
            Self::SandboxConfig(err) => write!(f, "proc-macro sandbox config error: {err:?}"),
            Self::SandboxDenied { unit, deny } => {
                write!(f, "sandbox denied unit {}: {deny:?}", unit.0)
            }
            Self::BackendCompileFailed {
                unit,
                crate_name,
                message,
            } => write!(
                f,
                "backend failed compiling unit {} ({crate_name}): {message}",
                unit.0
            ),
            Self::ArtifactTampered { unit, .. } => {
                write!(
                    f,
                    "cached artifact integrity failure (SHA-256 mismatch) for unit {}",
                    unit.0
                )
            }
            Self::ArtifactTooLarge { unit, bytes, max } => {
                write!(
                    f,
                    "artifact for unit {} ({bytes} bytes) exceeds cap {max}",
                    unit.0
                )
            }
            Self::ArchiveInvalid { unit, message } => {
                write!(f, "invalid archive artifact for unit {}: {message}", unit.0)
            }
            Self::LinkFailed { unit, message } => {
                write!(f, "native elf_link failed for unit {}: {message}", unit.0)
            }
            Self::ElfHeaderInvalid { unit, reason } => {
                write!(
                    f,
                    "invalid ELF64 output header for unit {}: {reason}",
                    unit.0
                )
            }
            Self::LoaderPolicyDenied { unit, deny } => {
                write!(
                    f,
                    "elf_loader_policy rejected linked binary for unit {}: {deny}",
                    unit.0
                )
            }
            Self::InvalidLoaderPolicy(err) => write!(f, "invalid elf_loader_policy: {err}"),
            Self::MissingDependencyArtifact { unit, dep } => {
                write!(
                    f,
                    "unit {} missing prerequisite artifact from unit {}",
                    unit.0, dep.0
                )
            }
            Self::ProbeBufferTooSmall { needed, provided } => {
                write!(
                    f,
                    "cache probe output slice too small (need {needed}, got {provided})"
                )
            }
        }
    }
}

impl core::error::Error for PipelineError {}

impl From<CargoGraphError> for PipelineError {
    fn from(err: CargoGraphError) -> Self {
        Self::Graph(err)
    }
}

/// Kind of content-addressed artifact stored in an [`ArtifactStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    /// Relocatable ELF64 object file (`.o`).
    Object,
    /// GNU/BSD `ar` library archive (`.rlib` or `.a`).
    RlibArchive,
    /// Host procedural-macro dynamic library (`.so`).
    ProcMacroSharedLib,
    /// Validated `build.rs` build-script output record.
    BuildScriptOutput,
    /// Linked static x86-64 ELF64 binary validated by [`crate::elf_loader_policy`].
    LinkedElf64,
}

/// Integrity-tagged artifact stored in an [`ArtifactStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredArtifact {
    /// Artifact role.
    pub kind: ArtifactKind,
    /// Raw artifact payload bytes.
    pub bytes: Vec<u8>,
    /// Expected SHA-256 digest of `bytes`, re-verified fail-closed on every read.
    pub content_sha256: [u8; 32],
    /// Optional validated `build.rs` directives when `kind == ArtifactKind::BuildScriptOutput`.
    pub build_script_output: Option<ValidatedBuildScriptOutput>,
}

impl StoredArtifact {
    /// Constructs a new integrity-tagged artifact computing `content_sha256` from `bytes`.
    pub fn new(
        kind: ArtifactKind,
        bytes: Vec<u8>,
        build_script_output: Option<ValidatedBuildScriptOutput>,
    ) -> Self {
        let content_sha256 = sha256_bytes(&bytes);
        Self {
            kind,
            bytes,
            content_sha256,
            build_script_output,
        }
    }
}

/// Content-addressed incremental build artifact store interface.
pub trait ArtifactStore {
    /// Returns `true` if an entry exists for `cache_key` with zero heap allocations.
    fn contains_key(&self, cache_key: &[u8; 32]) -> bool;

    /// Fetches the artifact stored under `cache_key`, re-computing SHA-256 over its payload
    /// bytes and returning `Err((expected, actual))` fail-closed on corruption or tampering.
    fn get_verified(
        &self,
        cache_key: &[u8; 32],
    ) -> Result<Option<&StoredArtifact>, ([u8; 32], [u8; 32])>;

    /// Stores a verified artifact under `cache_key`.
    fn put(&mut self, cache_key: [u8; 32], artifact: StoredArtifact);

    /// Number of stored content-addressed artifacts.
    fn entry_count(&self) -> usize;
}

/// Power-of-two open-addressed in-memory [`ArtifactStore`] with O(1) zero-allocation lookups.
#[derive(Clone, Debug, Default)]
pub struct MemoryArtifactStore {
    occupied: Vec<bool>,
    keys: Vec<[u8; 32]>,
    vals: Vec<Option<StoredArtifact>>,
    len: usize,
}

impl MemoryArtifactStore {
    /// Creates an empty in-memory artifact store with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            occupied: Vec::new(),
            keys: Vec::new(),
            vals: Vec::new(),
            len: 0,
        }
    }

    /// Inserts an externally supplied (for example deserialized from disk) [`StoredArtifact`]
    /// without recomputing `content_sha256`; subsequent [`ArtifactStore::get_verified`] calls
    /// verify the digest fail-closed.
    pub fn insert_unverified(&mut self, cache_key: [u8; 32], artifact: StoredArtifact) {
        self.insert_raw(cache_key, artifact);
    }

    #[inline]
    fn key_hash(key: &[u8; 32]) -> usize {
        u64::from_le_bytes([
            key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
        ]) as usize
    }

    #[inline]
    fn find_slot(&self, key: &[u8; 32]) -> Option<usize> {
        let cap = self.occupied.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let mut idx = Self::key_hash(key) & mask;
        loop {
            if !self.occupied[idx] {
                return None;
            }
            if &self.keys[idx] == key {
                return Some(idx);
            }
            idx = (idx + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = if self.occupied.is_empty() {
            16
        } else {
            self.occupied.len() * 2
        };
        let mask = new_cap - 1;
        let mut new_occ = vec![false; new_cap];
        let mut new_keys = vec![[0u8; 32]; new_cap];
        let mut new_vals: Vec<Option<StoredArtifact>> = (0..new_cap).map(|_| None).collect();

        let old_occ = core::mem::take(&mut self.occupied);
        let old_keys = core::mem::take(&mut self.keys);
        let mut old_vals = core::mem::take(&mut self.vals);

        for i in 0..old_occ.len() {
            if !old_occ[i] {
                continue;
            }
            let key = old_keys[i];
            let mut idx = Self::key_hash(&key) & mask;
            while new_occ[idx] {
                idx = (idx + 1) & mask;
            }
            new_occ[idx] = true;
            new_keys[idx] = key;
            new_vals[idx] = old_vals[i].take();
        }
        self.occupied = new_occ;
        self.keys = new_keys;
        self.vals = new_vals;
    }

    fn insert_raw(&mut self, key: [u8; 32], artifact: StoredArtifact) {
        if self.occupied.is_empty() {
            self.grow();
        } else if (self.len + 1) * 4 > self.occupied.len() * 3 {
            if let Some(slot) = self.find_slot(&key) {
                self.vals[slot] = Some(artifact);
                return;
            }
            self.grow();
        }
        let mask = self.occupied.len() - 1;
        let mut idx = Self::key_hash(&key) & mask;
        loop {
            if !self.occupied[idx] {
                self.occupied[idx] = true;
                self.keys[idx] = key;
                self.vals[idx] = Some(artifact);
                self.len += 1;
                return;
            }
            if self.keys[idx] == key {
                self.vals[idx] = Some(artifact);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

impl ArtifactStore for MemoryArtifactStore {
    #[inline]
    fn contains_key(&self, cache_key: &[u8; 32]) -> bool {
        self.find_slot(cache_key).is_some()
    }

    #[inline]
    fn get_verified(
        &self,
        cache_key: &[u8; 32],
    ) -> Result<Option<&StoredArtifact>, ([u8; 32], [u8; 32])> {
        let Some(slot) = self.find_slot(cache_key) else {
            return Ok(None);
        };
        let Some(artifact) = self.vals[slot].as_ref() else {
            return Ok(None);
        };
        let actual = sha256_bytes(&artifact.bytes);
        if !ct_eq_32(&actual, &artifact.content_sha256) {
            return Err((artifact.content_sha256, actual));
        }
        Ok(Some(artifact))
    }

    fn put(&mut self, cache_key: [u8; 32], artifact: StoredArtifact) {
        self.insert_raw(cache_key, artifact);
    }

    #[inline]
    fn entry_count(&self) -> usize {
        self.len
    }
}

/// Cooperative cancellation interface polled between waves and compilation units.
pub trait CancellationCheck {
    /// Returns `true` when the build should abort cleanly before committing further work.
    fn is_cancelled(&self) -> bool;
}

/// Cancellation check that never cancels.
#[derive(Clone, Copy, Debug, Default)]
pub struct NeverCancel;

impl CancellationCheck for NeverCancel {
    #[inline]
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// Atomic cooperative cancellation flag shared across host/kernel build threads.
#[derive(Clone, Copy, Debug)]
pub struct AtomicCancelFlag<'a>(pub &'a AtomicBool);

impl CancellationCheck for AtomicCancelFlag<'_> {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Borrowed artifact of an already-built direct dependency supplied to a [`UnitCompilerBackend`].
#[derive(Clone, Copy, Debug)]
pub struct ResolvedDepArtifact<'a> {
    /// Crate extern alias (`--extern <extern_name>=...`).
    pub extern_name: &'a str,
    /// Dependency compilation unit ID.
    pub unit_id: UnitId,
    /// Dependency crate name.
    pub crate_name: &'a str,
    /// Stored artifact kind.
    pub kind: ArtifactKind,
    /// Verified artifact bytes.
    pub bytes: &'a [u8],
}

/// Request handed to [`UnitCompilerBackend::compile_unit`] on a cache miss.
#[derive(Clone, Debug)]
pub struct UnitCompileRequest<'a> {
    /// Planned build unit metadata.
    pub unit: &'a BuildUnit,
    /// Effective pipeline cache key (folding prerequisite `build.rs` outputs and transitive keys).
    pub effective_cache_key: [u8; 32],
    /// Concrete `rustc` invocation augmented with validated `build.rs` `cfg`/`-L`/`-l` flags.
    pub invocation: &'a RustcInvocation,
    /// Validated `cargo::rustc-env=K=V` environment pairs from the crate's `build.rs`.
    pub extra_env: &'a [(String, String)],
    /// Verified artifacts of direct non-build-script dependencies.
    pub dep_artifacts: &'a [ResolvedDepArtifact<'a>],
}

/// Output produced by [`UnitCompilerBackend::compile_unit`].
#[derive(Clone, Debug)]
pub struct CompiledUnitOutput {
    /// Kind of produced artifact (`Object` for target `Bin` units fed to native `elf_link`).
    pub kind: ArtifactKind,
    /// Raw compiled artifact bytes (`.o`, `.rlib`, `.so`, or build-script output bytes).
    pub bytes: Vec<u8>,
    /// Raw UTF-8 `build.rs` stdout to parse and validate when `unit.kind == UnitKind::BuildScript`.
    pub build_script_stdout: Option<String>,
    /// Optional resource sample enforced through [`ProcMacroSandbox::record_resource_usage`].
    pub sandbox_usage: Option<ResourceUsageSample>,
}

/// Pluggable compiler/executor backend invoked only on cache misses.
pub trait UnitCompilerBackend {
    /// Compiles (or executes, for `BuildScript`) a single unit whose effective key missed the cache.
    fn compile_unit(&mut self, req: &UnitCompileRequest<'_>) -> Result<CompiledUnitOutput, String>;
}

/// Configuration governing native offline [`CargoPipeline::execute`] runs.
#[derive(Clone, Debug)]
pub struct PipelineConfig {
    /// Logical artifact output directory passed to [`BuildGraph::rustc_invocation`].
    pub artifact_dir: String,
    /// Absolute sandbox root prefix under which crate sources live (e.g. `"/work/crates"`).
    pub sandbox_src_root: String,
    /// Absolute read-only sysroot directory passed to [`ProcMacroSandbox`].
    pub sandbox_sysroot_dir: String,
    /// Absolute sandbox `OUT_DIR` root prefix for `build.rs` invocations.
    pub sandbox_out_root: String,
    /// Static ELF64 layout and GC configuration passed to [`crate::elf_link::link`].
    pub link_config: LinkConfig,
    /// Ring-3 binary admission & layout policy enforced on every linked ELF64 output.
    pub loader_policy: ElfLoaderPolicy,
    /// Trust tier applied during [`crate::elf_loader_policy::validate_and_plan_into`].
    pub trust_tier: BinaryTrustTier,
    /// ASLR mode applied during [`crate::elf_loader_policy::validate_and_plan_into`].
    pub aslr_mode: AslrMode,
    /// Sandbox quota configuration enforced on host `build.rs` and `proc-macro` units.
    pub sandbox_config: ProcMacroSandboxConfig,
    /// When `true`, structurally verifies every [`ArtifactKind::RlibArchive`] via [`Archive::parse`].
    pub verify_rlib_archives: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            artifact_dir: String::from("/work/target"),
            sandbox_src_root: String::from("/work/crates"),
            sandbox_sysroot_dir: String::from("/work/sysroot"),
            sandbox_out_root: String::from("/work/out"),
            link_config: LinkConfig::default(),
            loader_policy: ElfLoaderPolicy::default(),
            trust_tier: BinaryTrustTier::NativeToolchainBinary,
            aslr_mode: AslrMode::DisabledForDifferentialTest,
            sandbox_config: ProcMacroSandboxConfig::default(),
            verify_rlib_archives: true,
        }
    }
}

/// Per-binary link and Ring-3 loader verification receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkedBinaryReceipt {
    /// Compilation unit ID of the linked binary.
    pub unit_id: UnitId,
    /// Binary crate name.
    pub crate_name: String,
    /// Effective pipeline SHA-256 cache key for this binary unit.
    pub cache_key: [u8; 32],
    /// SHA-256 digest of the emitted static ELF64 binary bytes.
    pub elf_sha256: [u8; 32],
    /// Byte length of the emitted static ELF64 binary.
    pub elf_bytes: usize,
    /// Detailed [`crate::elf_link::LinkStats`] when linked on this run (`None` on cache hit).
    pub link_stats: Option<LinkStats>,
    /// Verified Ring-3 layout plan returned by [`crate::elf_loader_policy::validate_and_plan_into`].
    pub loader_plan: AslrLayoutPlan,
    /// `true` if the linked ELF64 binary was served from the verified artifact cache.
    pub from_cache: bool,
}

/// Complete deterministic execution receipt returned by [`CargoPipeline::execute`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipelineReceipt {
    /// Total compilation units in the planned graph.
    pub total_units: usize,
    /// Total topological waves executed.
    pub total_waves: usize,
    /// Number of units satisfied directly from the verified cache.
    pub cached_units: usize,
    /// Number of units compiled/executed on cache miss.
    pub compiled_units: usize,
    /// Number of `build.rs` scripts executed on cache miss.
    pub build_scripts_run: usize,
    /// Receipts for every linked binary unit in deterministic wave order.
    pub linked_bins: Vec<LinkedBinaryReceipt>,
    /// Effective SHA-256 cache keys indexed by `UnitId::index()`.
    pub effective_unit_keys: Vec<[u8; 32]>,
    /// Deterministic SHA-256 digest over all effective unit keys and linked ELF64 digests.
    pub reproducible_sha256: [u8; 32],
}

/// Parses and validates a single `build.rs` stdout line with strictly zero heap allocations.
///
/// Non-`cargo:` stdout lines return `Ok(None)`. Both modern `cargo::` and legacy `cargo:`
/// directive prefixes are supported; arbitrary `rustc` or linker flag injections, NUL/control
/// bytes, shell metacharacters, and path traversal are rejected fail-closed.
pub fn parse_build_script_directive(
    raw_line: &str,
) -> Result<Option<BuildScriptDirectiveRef<'_>>, DirectiveRejectReason> {
    let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
    if line.len() > MAX_BUILD_SCRIPT_DIRECTIVE_LINE_BYTES {
        return Err(DirectiveRejectReason::LineTooLong);
    }
    if line.as_bytes().contains(&0) {
        return Err(DirectiveRejectReason::ContainsNulOrControl);
    }

    let body = if let Some(rest) = line.strip_prefix("cargo::") {
        rest
    } else if let Some(rest) = line.strip_prefix("cargo:") {
        rest
    } else {
        return Ok(None);
    };

    if has_forbidden_directive_chars(body) {
        return Err(DirectiveRejectReason::ContainsNulOrControl);
    }

    let Some((verb, value)) = body.split_once('=') else {
        return Err(DirectiveRejectReason::MalformedSyntax);
    };

    match verb {
        "rustc-flags"
        | "rustc-link-arg"
        | "rustc-link-arg-bin"
        | "rustc-link-arg-bins"
        | "rustc-link-arg-tests"
        | "rustc-link-arg-examples"
        | "rustc-link-arg-benches"
        | "rustc-cdylib-link-arg" => Err(DirectiveRejectReason::ArbitraryRustcFlagForbidden),
        "rustc-cfg" => {
            validate_cfg_expr(value)?;
            Ok(Some(BuildScriptDirectiveRef::RustcCfg(value)))
        }
        "rustc-env" => {
            let Some((key, env_val)) = value.split_once('=') else {
                return Err(DirectiveRejectReason::MalformedSyntax);
            };
            if !is_valid_ascii_ident(key) {
                return Err(DirectiveRejectReason::MalformedSyntax);
            }
            if contains_shell_meta(env_val) {
                return Err(DirectiveRejectReason::ShellMetacharacter);
            }
            Ok(Some(BuildScriptDirectiveRef::RustcEnv {
                key,
                value: env_val,
            }))
        }
        "rustc-link-lib" => {
            let (kind, name) = match value.split_once('=') {
                Some((k, n)) => {
                    if !matches!(k, "static" | "dylib" | "framework" | "raw-dylib" | "bundle") {
                        return Err(DirectiveRejectReason::MalformedSyntax);
                    }
                    (Some(k), n)
                }
                None => (None, value),
            };
            validate_lib_name(name)?;
            Ok(Some(BuildScriptDirectiveRef::RustcLinkLib { kind, name }))
        }
        "rustc-link-search" => {
            let (kind, path) = match value.split_once('=') {
                Some((k, p)) => {
                    if !matches!(k, "dependency" | "crate" | "native" | "framework" | "all") {
                        return Err(DirectiveRejectReason::MalformedSyntax);
                    }
                    (Some(k), p)
                }
                None => (None, value),
            };
            validate_directive_path(path)?;
            Ok(Some(BuildScriptDirectiveRef::RustcLinkSearch {
                kind,
                path,
            }))
        }
        "rerun-if-changed" => {
            validate_directive_path(value)?;
            Ok(Some(BuildScriptDirectiveRef::RerunIfChanged(value)))
        }
        "rerun-if-env-changed" => {
            if !is_valid_ascii_ident(value) {
                return Err(DirectiveRejectReason::MalformedSyntax);
            }
            Ok(Some(BuildScriptDirectiveRef::RerunIfEnvChanged(value)))
        }
        "warning" => Ok(Some(BuildScriptDirectiveRef::Warning(value))),
        _ => Err(DirectiveRejectReason::UnknownDirective),
    }
}

/// Parses, validates, and canonicalizes an entire `build.rs` stdout stream, optionally enforcing
/// every directive against an active [`ProcMacroSandbox`] build-script invocation.
pub fn parse_build_script_stdout(
    stdout: &str,
    mut sandbox_ctx: Option<(&mut ProcMacroSandbox, InvocationId, UnitId, &str)>,
) -> Result<ValidatedBuildScriptOutput, PipelineError> {
    if stdout.len() > MAX_BUILD_SCRIPT_STDOUT_BYTES {
        return Err(PipelineError::BuildScriptDirective {
            line: 0,
            reason: DirectiveRejectReason::StdoutTooLarge,
        });
    }

    let mut out = ValidatedBuildScriptOutput::default();
    let mut directive_count = 0usize;

    for (idx, raw_line) in stdout.split('\n').enumerate() {
        let line_no = idx + 1;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let Some(parsed) = parse_build_script_directive(line).map_err(|reason| {
            PipelineError::BuildScriptDirective {
                line: line_no,
                reason,
            }
        })?
        else {
            continue;
        };

        directive_count += 1;
        if directive_count > MAX_BUILD_SCRIPT_DIRECTIVES {
            return Err(PipelineError::BuildScriptDirective {
                line: line_no,
                reason: DirectiveRejectReason::TooManyDirectives,
            });
        }

        if let Some((ref mut sandbox, inv_id, unit_id, crate_src_root)) = sandbox_ctx {
            authorize_directive_in_sandbox(sandbox, inv_id, unit_id, crate_src_root, line, parsed)?;
        }

        match parsed {
            BuildScriptDirectiveRef::RustcCfg(cfg) => out.cfgs.push(String::from(cfg)),
            BuildScriptDirectiveRef::RustcEnv { key, value } => {
                if let Some(existing) = out.envs.iter_mut().find(|(k, _)| k == key) {
                    existing.1.clear();
                    existing.1.push_str(value);
                } else {
                    out.envs.push((String::from(key), String::from(value)));
                }
            }
            BuildScriptDirectiveRef::RustcLinkLib { kind, name } => {
                let spec = LinkLibSpec {
                    kind: kind.map(String::from),
                    name: String::from(name),
                };
                if !out.link_libs.contains(&spec) {
                    out.link_libs.push(spec);
                }
            }
            BuildScriptDirectiveRef::RustcLinkSearch { kind, path } => {
                let spec = LinkSearchSpec {
                    kind: kind.map(String::from),
                    path: String::from(path),
                };
                if !out.link_search_paths.contains(&spec) {
                    out.link_search_paths.push(spec);
                }
            }
            BuildScriptDirectiveRef::RerunIfChanged(path) => {
                out.rerun_if_changed.push(String::from(path));
            }
            BuildScriptDirectiveRef::RerunIfEnvChanged(key) => {
                out.rerun_if_env_changed.push(String::from(key));
            }
            BuildScriptDirectiveRef::Warning(msg) => out.warnings.push(String::from(msg)),
        }
    }

    out.cfgs.sort();
    out.cfgs.dedup();
    out.envs.sort_by(|a, b| a.0.cmp(&b.0));
    out.rerun_if_changed.sort();
    out.rerun_if_changed.dedup();
    out.rerun_if_env_changed.sort();
    out.rerun_if_env_changed.dedup();
    out.output_sha256 = compute_build_script_output_sha256(&out);
    Ok(out)
}

/// Inspects raw ELF64 (`x86_64`) executable bytes and populates an [`ElfImageSpec`] directly
/// inside `out_segments` with strictly zero heap allocations, ready for
/// [`ElfLoaderPolicy::validate_and_plan_into`].
pub fn inspect_elf64_for_loader<'a>(
    elf: &[u8],
    out_segments: &'a mut [ElfSegmentSpec; MAX_LOAD_SEGMENTS],
) -> Result<ElfImageSpec<'a>, &'static str> {
    if elf.len() < 64 {
        return Err("ELF64 image shorter than 64-byte header");
    }
    if elf[0..4] != ELF_MAGIC {
        return Err("invalid ELF magic");
    }
    if elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB || elf[6] != EV_CURRENT {
        return Err("unsupported ELF class, endianness, or version");
    }
    let e_type = rd_u16(elf, 16).ok_or("truncated e_type")?;
    let object_type = match e_type {
        ET_EXEC => ElfObjectType::EtExec,
        ET_DYN => ElfObjectType::EtDyn,
        _ => return Err("unsupported ELF object type (expected ET_EXEC or ET_DYN)"),
    };
    let e_machine = rd_u16(elf, 18).ok_or("truncated e_machine")?;
    if e_machine != EM_X86_64 {
        return Err("unsupported ELF architecture (expected x86_64)");
    }
    let entry_vaddr = rd_u64(elf, 24).ok_or("truncated e_entry")?;
    let e_phoff = rd_u64(elf, 32).ok_or("truncated e_phoff")? as usize;
    let e_phentsize = rd_u16(elf, 54).ok_or("truncated e_phentsize")? as usize;
    let e_phnum = rd_u16(elf, 56).ok_or("truncated e_phnum")? as usize;
    if e_phnum == 0 || e_phentsize < 56 {
        return Err("missing or undersized ELF64 program header table");
    }
    let ph_table_bytes = e_phnum
        .checked_mul(e_phentsize)
        .ok_or("ELF64 program header table size overflow")?;
    let ph_table_end = e_phoff
        .checked_add(ph_table_bytes)
        .ok_or("ELF64 program header table offset overflow")?;
    if ph_table_end > elf.len() {
        return Err("ELF64 program header table extends past EOF");
    }

    let mut seg_count = 0usize;
    let mut tls: Option<TlsSegmentSpec> = None;
    let mut has_exec_stack = false;
    let mut has_gnu_relro = false;
    let mut has_foreign_interp = false;

    for i in 0..e_phnum {
        let base = e_phoff + i * e_phentsize;
        let p_type = rd_u32(elf, base).ok_or("truncated p_type")?;
        let p_flags = rd_u32(elf, base + 4).ok_or("truncated p_flags")?;
        let p_offset = rd_u64(elf, base + 8).ok_or("truncated p_offset")?;
        let p_vaddr = rd_u64(elf, base + 16).ok_or("truncated p_vaddr")?;
        let p_filesz = rd_u64(elf, base + 32).ok_or("truncated p_filesz")?;
        let p_memsz = rd_u64(elf, base + 40).ok_or("truncated p_memsz")?;
        let p_align = rd_u64(elf, base + 48).ok_or("truncated p_align")?;

        match p_type {
            PT_LOAD => {
                if seg_count >= MAX_LOAD_SEGMENTS {
                    return Err("ELF64 exceeds MAX_LOAD_SEGMENTS");
                }
                let file_end = p_offset
                    .checked_add(p_filesz)
                    .ok_or("PT_LOAD file range overflow")?;
                if (file_end as usize) > elf.len() {
                    return Err("PT_LOAD file payload extends past EOF");
                }
                out_segments[seg_count] = ElfSegmentSpec {
                    vaddr: p_vaddr,
                    offset: p_offset,
                    filesz: p_filesz,
                    memsz: p_memsz,
                    align: p_align,
                    flags: SegmentFlags::from_elf_p_flags(p_flags),
                };
                seg_count += 1;
            }
            PT_INTERP => has_foreign_interp = true,
            PT_TLS => {
                tls = Some(TlsSegmentSpec {
                    filesz: p_filesz,
                    memsz: p_memsz,
                    align: p_align,
                });
            }
            PT_GNU_STACK => {
                if (p_flags & 1) != 0 {
                    has_exec_stack = true;
                }
            }
            PT_GNU_RELRO => has_gnu_relro = true,
            _ => {}
        }
    }

    Ok(ElfImageSpec {
        object_type,
        entry_vaddr,
        segments: &out_segments[..seg_count],
        tls,
        has_exec_stack,
        has_gnu_relro,
        has_bind_now: false,
        has_foreign_interp,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    })
}

/// Probes cache hits for every unit in `graph` against `store` into `out_hit_flags` with strictly
/// zero heap allocations, returning `(hits, misses)`.
pub fn probe_graph_cache_hits_into(
    graph: &BuildGraph,
    store: &impl ArtifactStore,
    out_hit_flags: &mut [bool],
) -> Result<(usize, usize), PipelineError> {
    let units = graph.units();
    if out_hit_flags.len() < units.len() {
        return Err(PipelineError::ProbeBufferTooSmall {
            needed: units.len(),
            provided: out_hit_flags.len(),
        });
    }
    let mut hits = 0usize;
    let mut misses = 0usize;
    for (i, unit) in units.iter().enumerate() {
        let hit = store.contains_key(&unit.cache_key);
        out_hit_flags[i] = hit;
        if hit {
            hits += 1;
        } else {
            misses += 1;
        }
    }
    Ok((hits, misses))
}

/// Probes cache hits for an arbitrary slice of 32-byte effective cache keys against `store`
/// directly into `out_hit_flags` with strictly zero heap allocations, returning `(hits, misses)`.
pub fn probe_keys_cache_hits_into(
    keys: &[[u8; 32]],
    store: &impl ArtifactStore,
    out_hit_flags: &mut [bool],
) -> Result<(usize, usize), PipelineError> {
    if out_hit_flags.len() < keys.len() {
        return Err(PipelineError::ProbeBufferTooSmall {
            needed: keys.len(),
            provided: out_hit_flags.len(),
        });
    }
    let mut hits = 0usize;
    let mut misses = 0usize;
    for (i, key) in keys.iter().enumerate() {
        let hit = store.contains_key(key);
        out_hit_flags[i] = hit;
        if hit {
            hits += 1;
        } else {
            misses += 1;
        }
    }
    Ok((hits, misses))
}

/// End-to-end native offline workspace build, cache, link, and loader-verification runner.
pub struct CargoPipeline;

impl CargoPipeline {
    /// Executes every topological wave of `graph` against `store` and `backend`:
    /// - Enforces cooperative cancellation between waves and units (zero partial cache commits),
    /// - Runs host `build.rs` and `proc-macro` units under [`ProcMacroSandbox`] confinement and
    ///   folds validated `build.rs` outputs into dependent cache keys and `rustc` invocations,
    /// - Verifies cached artifacts fail-closed by SHA-256 on every hit,
    /// - Links target binaries natively via [`crate::elf_link::link`] (combining object bytes,
    ///   transitive target library `.rlib`/`.a` dependencies, and `sysroot_rlibs`),
    /// - Validates every linked ELF64 output through [`ElfLoaderPolicy::validate_and_plan_into`].
    pub fn execute<S, B, C>(
        graph: &BuildGraph,
        config: &PipelineConfig,
        store: &mut S,
        backend: &mut B,
        sysroot_rlibs: &[LinkInput<'_>],
        cancel: &C,
    ) -> Result<PipelineReceipt, PipelineError>
    where
        S: ArtifactStore,
        B: UnitCompilerBackend,
        C: CancellationCheck,
    {
        config
            .loader_policy
            .validate()
            .map_err(PipelineError::InvalidLoaderPolicy)?;
        let mut sandbox =
            ProcMacroSandbox::new(config.sandbox_config).map_err(PipelineError::SandboxConfig)?;

        let unit_count = graph.units().len();
        let mut effective_keys = vec![[0u8; 32]; unit_count];
        let mut build_script_outputs: Vec<Option<ValidatedBuildScriptOutput>> =
            vec![None; unit_count];
        let mut linked_bins: Vec<LinkedBinaryReceipt> = Vec::new();
        let mut cached_units = 0usize;
        let mut compiled_units = 0usize;
        let mut build_scripts_run = 0usize;
        let mut completed_units = 0usize;

        for wave in 0..graph.wave_count() {
            if cancel.is_cancelled() {
                return Err(PipelineError::Cancelled {
                    wave,
                    completed_units,
                });
            }
            let Some(wave_slice) = graph.wave_slice(wave) else {
                continue;
            };
            for &uid in wave_slice {
                if cancel.is_cancelled() {
                    return Err(PipelineError::Cancelled {
                        wave,
                        completed_units,
                    });
                }
                let unit = &graph.units()[uid.index()];
                let bs_dep_output = find_build_script_output(unit, &build_script_outputs);
                let eff_key = compute_effective_unit_key(
                    unit,
                    &effective_keys,
                    bs_dep_output,
                    if unit.kind == UnitKind::Bin {
                        Some((&config.link_config, sysroot_rlibs))
                    } else {
                        None
                    },
                );
                effective_keys[uid.index()] = eff_key;

                // 1. Content-addressed cache lookup with fail-closed SHA-256 verification.
                let cached_hit = match store.get_verified(&eff_key) {
                    Ok(opt) => opt,
                    Err((expected, actual)) => {
                        return Err(PipelineError::ArtifactTampered {
                            unit: uid,
                            expected,
                            actual,
                        });
                    }
                };
                if let Some(artifact) = cached_hit {
                    cached_units += 1;
                    if unit.kind == UnitKind::BuildScript {
                        build_script_outputs[uid.index()] = artifact.build_script_output.clone();
                    } else if unit.kind == UnitKind::Bin {
                        let loader_plan =
                            verify_elf_with_loader_policy(uid, &artifact.bytes, config)?;
                        linked_bins.push(LinkedBinaryReceipt {
                            unit_id: uid,
                            crate_name: unit.crate_name.clone(),
                            cache_key: eff_key,
                            elf_sha256: artifact.content_sha256,
                            elf_bytes: artifact.bytes.len(),
                            link_stats: None,
                            loader_plan,
                            from_cache: true,
                        });
                    }
                    completed_units += 1;
                    continue;
                }

                // 2. Cache miss: prepare invocation + verified dependency artifacts.
                let mut invocation = graph.rustc_invocation(uid, &config.artifact_dir).ok_or(
                    PipelineError::MissingDependencyArtifact {
                        unit: uid,
                        dep: uid,
                    },
                )?;
                let extra_env: &[(String, String)] = match bs_dep_output {
                    Some(bs) => {
                        bs.apply_to_invocation(&mut invocation);
                        bs.envs.as_slice()
                    }
                    None => &[],
                };

                // Register host build.rs / proc-macro execution inside ProcMacroSandbox.
                let crate_src_root = format!(
                    "{}/{}",
                    config.sandbox_src_root.trim_end_matches('/'),
                    sanitize_path_segment(&unit.package.name)
                );
                let out_dir_str = format!(
                    "{}/{}-{}",
                    config.sandbox_out_root.trim_end_matches('/'),
                    sanitize_path_segment(&unit.package.name),
                    uid.0
                );
                let active_inv_id =
                    if matches!(unit.kind, UnitKind::BuildScript | UnitKind::ProcMacro) {
                        let exec_kind = match unit.kind {
                            UnitKind::BuildScript => MacroExecKind::BuildScript,
                            _ => MacroExecKind::ProcMacro,
                        };
                        let bin_digest = nonzero_digest(eff_key);
                        let spec = InvocationSpec {
                            ring: ExecutionRing::Ring3,
                            kind: exec_kind,
                            binary_sha256: bin_digest,
                            crate_src_root: &crate_src_root,
                            sysroot_dir: &config.sandbox_sysroot_dir,
                            out_dir: if exec_kind == MacroExecKind::BuildScript {
                                Some(&out_dir_str)
                            } else {
                                None
                            },
                            dep_include_roots: &[],
                        };
                        Some(
                            sandbox
                                .begin_invocation(spec)
                                .map_err(PipelineError::SandboxConfig)?,
                        )
                    } else {
                        None
                    };

                // Collect verified direct non-build-script dependencies.
                let mut dep_refs: Vec<ResolvedDepArtifact<'_>> =
                    Vec::with_capacity(unit.deps.len());
                for dep in &unit.deps {
                    if dep.is_build_script {
                        continue;
                    }
                    let dep_key = effective_keys[dep.unit_id.index()];
                    let dep_art = match store.get_verified(&dep_key) {
                        Ok(Some(art)) => art,
                        Ok(None) => {
                            if let Some(inv_id) = active_inv_id {
                                sandbox.finish_invocation(inv_id);
                            }
                            return Err(PipelineError::MissingDependencyArtifact {
                                unit: uid,
                                dep: dep.unit_id,
                            });
                        }
                        Err((expected, actual)) => {
                            if let Some(inv_id) = active_inv_id {
                                sandbox.finish_invocation(inv_id);
                            }
                            return Err(PipelineError::ArtifactTampered {
                                unit: dep.unit_id,
                                expected,
                                actual,
                            });
                        }
                    };
                    let dep_unit = &graph.units()[dep.unit_id.index()];
                    dep_refs.push(ResolvedDepArtifact {
                        extern_name: &dep.extern_name,
                        unit_id: dep.unit_id,
                        crate_name: &dep_unit.crate_name,
                        kind: dep_art.kind,
                        bytes: &dep_art.bytes,
                    });
                }

                let req = UnitCompileRequest {
                    unit,
                    effective_cache_key: eff_key,
                    invocation: &invocation,
                    extra_env,
                    dep_artifacts: &dep_refs,
                };
                let compiled = match backend.compile_unit(&req) {
                    Ok(out) => out,
                    Err(message) => {
                        if let Some(inv_id) = active_inv_id {
                            sandbox.finish_invocation(inv_id);
                        }
                        return Err(PipelineError::BackendCompileFailed {
                            unit: uid,
                            crate_name: unit.crate_name.clone(),
                            message,
                        });
                    }
                };
                drop(dep_refs);

                // Never commit partial/stale artifacts if cancellation arrived mid-compile.
                if cancel.is_cancelled() {
                    if let Some(inv_id) = active_inv_id {
                        sandbox.finish_invocation(inv_id);
                    }
                    return Err(PipelineError::Cancelled {
                        wave,
                        completed_units,
                    });
                }

                if compiled.bytes.len() > MAX_ARTIFACT_BYTES {
                    if let Some(inv_id) = active_inv_id {
                        sandbox.finish_invocation(inv_id);
                    }
                    return Err(PipelineError::ArtifactTooLarge {
                        unit: uid,
                        bytes: compiled.bytes.len(),
                        max: MAX_ARTIFACT_BYTES,
                    });
                }

                // Enforce sandbox resource limits for build.rs / proc-macro units.
                if let (Some(inv_id), Some(usage)) = (active_inv_id, compiled.sandbox_usage)
                    && let SandboxDecision::Deny(deny) =
                        sandbox.record_resource_usage(inv_id, usage)
                {
                    return Err(PipelineError::SandboxDenied { unit: uid, deny });
                }

                match unit.kind {
                    UnitKind::BuildScript => {
                        let stdout_text = compiled.build_script_stdout.as_deref().unwrap_or("");
                        let inv_id = active_inv_id.expect("build script always sandboxed");
                        let parsed_bs = match parse_build_script_stdout(
                            stdout_text,
                            Some((&mut sandbox, inv_id, uid, &crate_src_root)),
                        ) {
                            Ok(v) => v,
                            Err(err) => {
                                sandbox.finish_invocation(inv_id);
                                return Err(err);
                            }
                        };
                        sandbox.finish_invocation(inv_id);
                        let stored_bytes = parsed_bs.output_sha256.to_vec();
                        build_script_outputs[uid.index()] = Some(parsed_bs.clone());
                        store.put(
                            eff_key,
                            StoredArtifact::new(
                                ArtifactKind::BuildScriptOutput,
                                stored_bytes,
                                Some(parsed_bs),
                            ),
                        );
                        build_scripts_run += 1;
                    }
                    UnitKind::ProcMacro => {
                        if let Some(inv_id) = active_inv_id {
                            sandbox.finish_invocation(inv_id);
                        }
                        store.put(
                            eff_key,
                            StoredArtifact::new(
                                ArtifactKind::ProcMacroSharedLib,
                                compiled.bytes,
                                None,
                            ),
                        );
                    }
                    UnitKind::Lib => {
                        if compiled.kind == ArtifactKind::RlibArchive && config.verify_rlib_archives
                        {
                            Archive::parse(&compiled.bytes).map_err(|err| {
                                PipelineError::ArchiveInvalid {
                                    unit: uid,
                                    message: format!("{err}"),
                                }
                            })?;
                        }
                        store.put(
                            eff_key,
                            StoredArtifact::new(compiled.kind, compiled.bytes, None),
                        );
                    }
                    UnitKind::Bin => {
                        let (elf_bytes, link_stats) = if compiled.kind == ArtifactKind::LinkedElf64
                        {
                            (compiled.bytes, None)
                        } else {
                            let trans_deps = collect_transitive_target_libs(graph, uid);
                            let mut link_inputs: Vec<LinkInput<'_>> =
                                Vec::with_capacity(1 + trans_deps.len() + sysroot_rlibs.len());
                            let primary_name = format!("{}.o", unit.crate_name);
                            link_inputs.push(LinkInput {
                                name: &primary_name,
                                bytes: &compiled.bytes,
                            });
                            let mut dep_names: Vec<String> = Vec::with_capacity(trans_deps.len());
                            for &dep_uid in &trans_deps {
                                dep_names.push(graph.units()[dep_uid.index()].artifact_filename());
                            }
                            for (i, &dep_uid) in trans_deps.iter().enumerate() {
                                let dep_key = effective_keys[dep_uid.index()];
                                let dep_art = match store.get_verified(&dep_key) {
                                    Ok(Some(art)) => art,
                                    Ok(None) => {
                                        return Err(PipelineError::MissingDependencyArtifact {
                                            unit: uid,
                                            dep: dep_uid,
                                        });
                                    }
                                    Err((expected, actual)) => {
                                        return Err(PipelineError::ArtifactTampered {
                                            unit: dep_uid,
                                            expected,
                                            actual,
                                        });
                                    }
                                };
                                link_inputs.push(LinkInput {
                                    name: &dep_names[i],
                                    bytes: &dep_art.bytes,
                                });
                            }
                            link_inputs.extend_from_slice(sysroot_rlibs);
                            let linked =
                                link(&link_inputs, &config.link_config).map_err(|message| {
                                    PipelineError::LinkFailed { unit: uid, message }
                                })?;
                            (linked.elf, Some(linked.stats))
                        };

                        if elf_bytes.len() > MAX_ARTIFACT_BYTES {
                            return Err(PipelineError::ArtifactTooLarge {
                                unit: uid,
                                bytes: elf_bytes.len(),
                                max: MAX_ARTIFACT_BYTES,
                            });
                        }
                        let loader_plan = verify_elf_with_loader_policy(uid, &elf_bytes, config)?;
                        let stored =
                            StoredArtifact::new(ArtifactKind::LinkedElf64, elf_bytes, None);
                        let elf_sha256 = stored.content_sha256;
                        let elf_len = stored.bytes.len();
                        store.put(eff_key, stored);
                        linked_bins.push(LinkedBinaryReceipt {
                            unit_id: uid,
                            crate_name: unit.crate_name.clone(),
                            cache_key: eff_key,
                            elf_sha256,
                            elf_bytes: elf_len,
                            link_stats,
                            loader_plan,
                            from_cache: false,
                        });
                    }
                }
                compiled_units += 1;
                completed_units += 1;
            }
        }

        let reproducible_sha256 = compute_receipt_sha256(&effective_keys, &linked_bins);
        Ok(PipelineReceipt {
            total_units: unit_count,
            total_waves: graph.wave_count(),
            cached_units,
            compiled_units,
            build_scripts_run,
            linked_bins,
            effective_unit_keys: effective_keys,
            reproducible_sha256,
        })
    }
}

fn verify_elf_with_loader_policy(
    unit_id: UnitId,
    elf_bytes: &[u8],
    config: &PipelineConfig,
) -> Result<AslrLayoutPlan, PipelineError> {
    let mut seg_buf = [ElfSegmentSpec {
        vaddr: 0,
        offset: 0,
        filesz: 0,
        memsz: 0,
        align: 4096,
        flags: SegmentFlags::NONE,
    }; MAX_LOAD_SEGMENTS];
    let spec = inspect_elf64_for_loader(elf_bytes, &mut seg_buf).map_err(|reason| {
        PipelineError::ElfHeaderInvalid {
            unit: unit_id,
            reason,
        }
    })?;
    let mut regions = [MappedRegion {
        start: 0,
        end: 0,
        flags: SegmentFlags::NONE,
        kind: RegionKind::GuardPage,
    }; MAX_PLANNED_REGIONS];
    config
        .loader_policy
        .validate_and_plan_into(&spec, config.trust_tier, config.aslr_mode, &mut regions)
        .map_err(|deny| PipelineError::LoaderPolicyDenied {
            unit: unit_id,
            deny,
        })
}

fn collect_transitive_target_libs(graph: &BuildGraph, root: UnitId) -> Vec<UnitId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    let mut libs = Vec::new();
    while let Some(uid) = stack.pop() {
        let unit = &graph.units()[uid.index()];
        for dep in &unit.deps {
            if dep.is_build_script {
                continue;
            }
            let dep_unit = &graph.units()[dep.unit_id.index()];
            if dep_unit.target == CompileTarget::Target
                && dep_unit.kind == UnitKind::Lib
                && visited.insert(dep.unit_id)
            {
                libs.push(dep.unit_id);
                stack.push(dep.unit_id);
            }
        }
    }
    // Sort reverse-topologically (dependents before deeper prerequisites) for single-pass archive
    // resolution order, breaking ties deterministically by UnitId.
    libs.sort_by(|a, b| {
        let wa = graph.units()[a.index()].wave;
        let wb = graph.units()[b.index()].wave;
        wb.cmp(&wa).then_with(|| a.cmp(b))
    });
    libs
}

fn find_build_script_output<'a>(
    unit: &BuildUnit,
    bs_outputs: &'a [Option<ValidatedBuildScriptOutput>],
) -> Option<&'a ValidatedBuildScriptOutput> {
    for dep in &unit.deps {
        if dep.is_build_script {
            return bs_outputs[dep.unit_id.index()].as_ref();
        }
    }
    None
}

fn compute_effective_unit_key(
    unit: &BuildUnit,
    effective_keys: &[[u8; 32]],
    bs_output: Option<&ValidatedBuildScriptOutput>,
    bin_link_ctx: Option<(&LinkConfig, &[LinkInput<'_>])>,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(PIPELINE_UNIT_KEY_DOMAIN);
    h.update(unit.cache_key);
    if let Some(bs) = bs_output {
        h.update([1u8]);
        h.update(bs.output_sha256);
    } else {
        h.update([0u8]);
    }
    for dep in &unit.deps {
        h.update((dep.unit_id.0).to_le_bytes());
        h.update([u8::from(dep.is_build_script)]);
        h.update(effective_keys[dep.unit_id.index()]);
    }
    if let Some((link_cfg, sysroot_rlibs)) = bin_link_ctx {
        h.update([1u8]);
        h.update([link_cfg.layout as u8, u8::from(link_cfg.gc_sections)]);
        hash_len_str(&mut h, &link_cfg.entry);
        h.update((sysroot_rlibs.len() as u64).to_le_bytes());
        for inp in sysroot_rlibs {
            hash_len_str(&mut h, inp.name);
            h.update(sha256_bytes(inp.bytes));
        }
    } else {
        h.update([0u8]);
    }
    let out = h.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

fn compute_build_script_output_sha256(out: &ValidatedBuildScriptOutput) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(BUILD_SCRIPT_OUT_DOMAIN);
    h.update((out.cfgs.len() as u64).to_le_bytes());
    for c in &out.cfgs {
        hash_len_str(&mut h, c);
    }
    h.update((out.envs.len() as u64).to_le_bytes());
    for (k, v) in &out.envs {
        hash_len_str(&mut h, k);
        hash_len_str(&mut h, v);
    }
    h.update((out.link_libs.len() as u64).to_le_bytes());
    for lib in &out.link_libs {
        hash_len_str(&mut h, lib.kind.as_deref().unwrap_or(""));
        hash_len_str(&mut h, &lib.name);
    }
    h.update((out.link_search_paths.len() as u64).to_le_bytes());
    for s in &out.link_search_paths {
        hash_len_str(&mut h, s.kind.as_deref().unwrap_or(""));
        hash_len_str(&mut h, &s.path);
    }
    h.update((out.rerun_if_changed.len() as u64).to_le_bytes());
    for p in &out.rerun_if_changed {
        hash_len_str(&mut h, p);
    }
    h.update((out.rerun_if_env_changed.len() as u64).to_le_bytes());
    for k in &out.rerun_if_env_changed {
        hash_len_str(&mut h, k);
    }
    let res = h.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&res);
    digest
}

fn compute_receipt_sha256(
    effective_keys: &[[u8; 32]],
    linked_bins: &[LinkedBinaryReceipt],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(PIPELINE_RECEIPT_DOMAIN);
    h.update((effective_keys.len() as u64).to_le_bytes());
    for key in effective_keys {
        h.update(key);
    }
    h.update((linked_bins.len() as u64).to_le_bytes());
    for bin in linked_bins {
        h.update(bin.unit_id.0.to_le_bytes());
        hash_len_str(&mut h, &bin.crate_name);
        h.update(bin.elf_sha256);
    }
    let res = h.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&res);
    digest
}

fn authorize_directive_in_sandbox(
    sandbox: &mut ProcMacroSandbox,
    inv_id: InvocationId,
    unit_id: UnitId,
    crate_src_root: &str,
    raw_line: &str,
    parsed: BuildScriptDirectiveRef<'_>,
) -> Result<(), PipelineError> {
    let decision = match parsed {
        BuildScriptDirectiveRef::RerunIfChanged(path) if !path.starts_with('/') => {
            let rewritten = format!("cargo::rerun-if-changed={crate_src_root}/{path}");
            sandbox.authorize_sandbox_io(
                inv_id,
                SandboxIoOp::EmitCargoDirective {
                    directive: &rewritten,
                },
            )
        }
        BuildScriptDirectiveRef::RustcLinkSearch { kind, path } if !path.starts_with('/') => {
            let rewritten = match kind {
                Some(k) => format!("cargo::rustc-link-search={k}={crate_src_root}/{path}"),
                None => format!("cargo::rustc-link-search={crate_src_root}/{path}"),
            };
            sandbox.authorize_sandbox_io(
                inv_id,
                SandboxIoOp::EmitCargoDirective {
                    directive: &rewritten,
                },
            )
        }
        _ => sandbox.authorize_sandbox_io(
            inv_id,
            SandboxIoOp::EmitCargoDirective {
                directive: raw_line,
            },
        ),
    };
    match decision {
        SandboxDecision::Allow => Ok(()),
        SandboxDecision::Deny(deny) => Err(PipelineError::SandboxDenied {
            unit: unit_id,
            deny,
        }),
    }
}

fn sanitize_path_segment(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
            out.push(b as char);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("crate");
    }
    out
}

fn nonzero_digest(mut d: [u8; 32]) -> [u8; 32] {
    if d.iter().all(|&b| b == 0) {
        d[0] = 1;
    }
    d
}

#[inline]
fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    let out = h.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&out);
    digest
}

#[inline]
fn hash_len_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

#[inline]
fn has_forbidden_directive_chars(s: &str) -> bool {
    for ch in s.chars() {
        let code = ch as u32;
        if code < 0x20
            || code == 0x7F
            || matches!(
                code,
                0x061C | 0x200E | 0x200F | 0x202A..=0x202E | 0x2066..=0x2069
            )
        {
            return true;
        }
    }
    false
}

#[inline]
fn contains_shell_meta(s: &str) -> bool {
    s.as_bytes()
        .iter()
        .any(|&b| matches!(b, b';' | b'|' | b'&' | b'`' | b'$' | b'<' | b'>'))
}

#[inline]
fn is_valid_ascii_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    let first = b[0];
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    b[1..]
        .iter()
        .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

fn validate_cfg_expr(expr: &str) -> Result<(), DirectiveRejectReason> {
    if expr.is_empty() {
        return Err(DirectiveRejectReason::MalformedSyntax);
    }
    if contains_shell_meta(expr) {
        return Err(DirectiveRejectReason::ShellMetacharacter);
    }
    if let Some((key, val)) = expr.split_once('=') {
        if !is_valid_ascii_ident(key) {
            return Err(DirectiveRejectReason::MalformedSyntax);
        }
        let inner = val
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .ok_or(DirectiveRejectReason::MalformedSyntax)?;
        if inner.contains('"') || inner.contains('\\') {
            return Err(DirectiveRejectReason::MalformedSyntax);
        }
        Ok(())
    } else if is_valid_ascii_ident(expr) {
        Ok(())
    } else {
        Err(DirectiveRejectReason::MalformedSyntax)
    }
}

fn validate_lib_name(name: &str) -> Result<(), DirectiveRejectReason> {
    if name.is_empty() {
        return Err(DirectiveRejectReason::MalformedSyntax);
    }
    if contains_shell_meta(name) {
        return Err(DirectiveRejectReason::ShellMetacharacter);
    }
    if name.contains("..") || name.contains('/') || name.contains('\\') {
        return Err(DirectiveRejectReason::PathTraversal);
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(DirectiveRejectReason::MalformedSyntax);
    }
    Ok(())
}

fn validate_directive_path(path: &str) -> Result<(), DirectiveRejectReason> {
    if path.is_empty() {
        return Err(DirectiveRejectReason::MalformedSyntax);
    }
    if contains_shell_meta(path) {
        return Err(DirectiveRejectReason::ShellMetacharacter);
    }
    if path.contains('\\') || path.contains("//") {
        return Err(DirectiveRejectReason::PathTraversal);
    }
    let trimmed = if path.len() > 1 && path.ends_with('/') {
        &path[..path.len() - 1]
    } else {
        path
    };
    if trimmed == "/" {
        return Err(DirectiveRejectReason::PathTraversal);
    }
    let segments = trimmed.strip_prefix('/').unwrap_or(trimmed);
    for seg in segments.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(DirectiveRejectReason::PathTraversal);
        }
    }
    if trimmed.starts_with('/') {
        for &prefix in SENSITIVE_ABS_PREFIXES {
            if trimmed == prefix
                || (trimmed.len() > prefix.len()
                    && trimmed.as_bytes().starts_with(prefix.as_bytes())
                    && trimmed.as_bytes()[prefix.len()] == b'/')
            {
                return Err(DirectiveRejectReason::PathTraversal);
            }
        }
    }
    Ok(())
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}
