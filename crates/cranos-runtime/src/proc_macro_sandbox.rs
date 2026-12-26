#![forbid(unsafe_code)]

//! Hermetic Ring-3 procedural macro (`#[composable]`, derive macros) and `build.rs`
//! execution sandbox, deterministic environment scrubber, filesystem/directive jail,
//! macro-expansion bomb limiter, and zero-allocation content-addressed expansion cache.
//!
//! Security & determinism guarantees:
//! - Execution is strictly confined to Ring 3 (`ExecutionRing::Ring3`); Ring 0 requests
//!   are rejected fail-closed.
//! - Zero network access (`OpenNetworkSocket`, `DnsResolve`, `HttpRequest`) is permitted
//!   during any macro expansion or build script execution.
//! - `ProcMacro` invocations are strictly read-only inside `crate_src_root` + `sysroot_dir`
//!   and cannot spawn child processes.
//! - `BuildScript` invocations can write strictly inside their per-invocation `out_dir`,
//!   rejecting `..` traversals, symlink escapes, NUL/control/bidi characters, and sensitive
//!   host paths, and may spawn only SHA-256-verified allowlisted native toolchain binaries.
//! - Environment variables are scrubbed to a deterministic allowlist with an order-independent
//!   SHA-256 `env_digest`.
//! - Hard wall-time, memory, output-stream size (macro bomb), and `cargo:` directive limits
//!   immediately reclaim sandbox slots on breach with zero leaks.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Stable ABI identifier for the proc-macro sandbox status surface.
pub const PROC_MACRO_SANDBOX_ABI_VERSION: u64 = 0x504D_5853_0001_0001;

/// Magic header for CRC32-authenticated persistent sandbox configs (`CRNPMX01`).
pub const PROC_MACRO_SANDBOX_MAGIC: [u8; 8] = *b"CRNPMX01";

/// Binary format version for `CRNPMX01` snapshots.
pub const PROC_MACRO_SANDBOX_VERSION: u16 = 1;

/// Maximum UTF-8 byte length of any path stored in inline sandbox buffers.
pub const MAX_PATH_BYTES: usize = 256;

/// Maximum number of declared dependency include roots per invocation.
pub const MAX_INCLUDE_ROOTS: usize = 8;

/// Maximum number of SHA-256-verified native toolchain binaries allowlisted for `build.rs`.
pub const MAX_ALLOWED_TOOLS: usize = 8;

/// Fixed capacity of the inline zero-allocation content-addressed expansion cache.
pub const MAX_EXPANSION_CACHE_ENTRIES: usize = 64;

/// Fixed capacity of concurrently active sandbox invocations.
pub const MAX_ACTIVE_INVOCATIONS: usize = 16;

/// Default hard wall-clock time limit per invocation (10 seconds).
pub const DEFAULT_MAX_WALL_MS: u64 = 10_000;

/// Default hard memory ceiling per invocation (256 MiB).
pub const DEFAULT_MAX_MEMORY_MIB: u32 = 256;

/// Default hard token-stream output ceiling (16 MiB in KiB) against macro-expansion bombs.
pub const DEFAULT_MAX_OUTPUT_KIB: u32 = 16 * 1024;

/// Default maximum `cargo:` build-script directives per invocation.
pub const DEFAULT_MAX_CARGO_DIRECTIVES: u32 = 512;

/// Default pinned `SOURCE_DATE_EPOCH` for bit-identical hermetic builds.
pub const DEFAULT_SOURCE_DATE_EPOCH: u64 = 1_700_000_000;

const SENSITIVE_PREFIXES: &[&str] = &[
    "/cranos", "/esp", "/home", "/etc", "/proc", "/sys", "/dev", "/root", "/var/run",
];

const ALLOWED_EXACT_ENV_KEYS: &[&str] = &[
    "CARGO_MANIFEST_DIR",
    "CARGO_PKG_NAME",
    "CARGO_PKG_VERSION",
    "CARGO_PKG_VERSION_MAJOR",
    "CARGO_PKG_VERSION_MINOR",
    "CARGO_PKG_VERSION_PATCH",
    "HOST",
    "OPT_LEVEL",
    "OUT_DIR",
    "PROFILE",
    "SOURCE_DATE_EPOCH",
    "TARGET",
];

/// Privilege ring requested for a sandboxed build execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExecutionRing {
    /// Privileged kernel ring — unconditionally forbidden for proc-macros and `build.rs`.
    Ring0 = 0,
    /// Unprivileged userspace ring — mandatory for all build-time code execution.
    Ring3 = 3,
}

/// Kind of build-time execution being sandboxed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MacroExecKind {
    /// Procedural macro expansion (`#[composable]`, derive/attribute macros): read-only FS,
    /// zero writes, zero subprocesses, zero network.
    ProcMacro = 0,
    /// Crate `build.rs` build script: read-only source + declared dep includes, writes
    /// strictly confined to `out_dir`, allowlisted SHA-256 toolchain binaries only, zero network.
    BuildScript = 1,
}

/// Non-zero identifier of an active sandboxed invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InvocationId(pub u64);

/// Inline stack-allocated bounded path buffer (zero heap allocations).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct InlinePath {
    bytes: [u8; MAX_PATH_BYTES],
    len: usize,
}

impl InlinePath {
    /// Validate and store an absolute, traversal-free, control-free path in inline storage.
    pub fn parse(raw: &str) -> Result<Self, SandboxError> {
        let trimmed = strip_single_trailing_slash(raw);
        if !is_structurally_safe_abs_path(trimmed) {
            return Err(SandboxError::InvalidSandboxPath);
        }
        let mut bytes = [0u8; MAX_PATH_BYTES];
        bytes[..trimmed.len()].copy_from_slice(trimmed.as_bytes());
        Ok(Self {
            bytes,
            len: trimmed.len(),
        })
    }

    /// Borrow the validated UTF-8 path slice.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Debug for InlinePath {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("InlinePath").field(&self.as_str()).finish()
    }
}

/// Allowlisted native toolchain binary verified by exact name and SHA-256 digest.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct AllowedToolchainBinary {
    name: [u8; 32],
    name_len: usize,
    elf_sha256: [u8; 32],
}

impl AllowedToolchainBinary {
    /// Construct a verified toolchain allowlist entry (non-empty safe ASCII name, non-zero hash).
    pub fn new(name: &str, elf_sha256: [u8; 32]) -> Result<Self, SandboxError> {
        if name.is_empty()
            || name.len() > 32
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
        {
            return Err(SandboxError::InvalidToolSpec);
        }
        if is_zero_digest(&elf_sha256) {
            return Err(SandboxError::ZeroDigest);
        }
        let mut buf = [0u8; 32];
        buf[..name.len()].copy_from_slice(name.as_bytes());
        Ok(Self {
            name: buf,
            name_len: name.len(),
            elf_sha256,
        })
    }

    /// Binary base name (e.g. `"rustc"`, `"lld"`, `"ar"`).
    pub fn name(&self) -> &str {
        core::str::from_utf8(&self.name[..self.name_len]).unwrap_or("")
    }

    /// Expected SHA-256 digest of the native toolchain executable.
    pub const fn elf_sha256(&self) -> &[u8; 32] {
        &self.elf_sha256
    }
}

impl core::fmt::Debug for AllowedToolchainBinary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AllowedToolchainBinary")
            .field("name", &self.name())
            .finish_non_exhaustive()
    }
}

/// Configuration parameters persisted via `CRNPMX01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcMacroSandboxConfig {
    /// Maximum wall-clock execution time in milliseconds (`>= 100`).
    pub max_wall_ms: u64,
    /// Maximum memory footprint in MiB (`>= 16`).
    pub max_memory_mib: u32,
    /// Maximum token-stream / stdout output size in KiB (`>= 64`).
    pub max_output_kib: u32,
    /// Maximum `cargo:` directives allowed per `build.rs` invocation (`>= 1`).
    pub max_cargo_directives: u32,
    /// Whether `build.rs` may spawn explicitly allowlisted SHA-256 native toolchain binaries.
    pub allow_build_script_subproc: bool,
    /// Enforce strict deterministic allowlist environment scrubbing and pinned epoch.
    pub strict_env_scrubbing: bool,
    /// Pinned deterministic `SOURCE_DATE_EPOCH` value.
    pub source_date_epoch: u64,
}

impl Default for ProcMacroSandboxConfig {
    fn default() -> Self {
        Self {
            max_wall_ms: DEFAULT_MAX_WALL_MS,
            max_memory_mib: DEFAULT_MAX_MEMORY_MIB,
            max_output_kib: DEFAULT_MAX_OUTPUT_KIB,
            max_cargo_directives: DEFAULT_MAX_CARGO_DIRECTIVES,
            allow_build_script_subproc: true,
            strict_env_scrubbing: true,
            source_date_epoch: DEFAULT_SOURCE_DATE_EPOCH,
        }
    }
}

impl ProcMacroSandboxConfig {
    /// Validate all sandbox quota invariants fail-closed.
    pub const fn validate(&self) -> Result<(), SandboxError> {
        if self.max_wall_ms < 100
            || self.max_memory_mib < 16
            || self.max_output_kib < 64
            || self.max_cargo_directives == 0
        {
            return Err(SandboxError::InvalidConfig);
        }
        Ok(())
    }

    /// Maximum allowed output bytes (`max_output_kib * 1024`).
    pub const fn max_output_bytes(&self) -> u64 {
        (self.max_output_kib as u64).saturating_mul(1024)
    }

    /// Compute the IEEE CRC-32 checksum of the encoded `CRNPMX01` snapshot.
    pub fn crc32(&self) -> Result<u32, SandboxCodecError> {
        let encoded = encode_policy(self)?;
        let tail = encoded.len().saturating_sub(4);
        Ok(u32::from_le_bytes([
            encoded[tail],
            encoded[tail + 1],
            encoded[tail + 2],
            encoded[tail + 3],
        ]))
    }
}

/// Errors returned when constructing or registering sandbox invocations and tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxError {
    /// Policy configuration violated hard bounds.
    InvalidConfig,
    /// Attempted to run a proc-macro or `build.rs` inside Ring 0.
    Ring0ExecutionForbidden,
    /// Path was malformed, relative, contained `..`/NUL/bidi, or pointed at `/` or a sensitive dir.
    InvalidSandboxPath,
    /// `BuildScript` invocation omitted its mandatory confined `out_dir`.
    MissingOutDirForBuildScript,
    /// Expected SHA-256 digest was all zeroes.
    ZeroDigest,
    /// Too many dependency include roots (`> MAX_INCLUDE_ROOTS`).
    TooManyIncludeRoots,
    /// Tool allowlist entry had an invalid name or exceeded `MAX_ALLOWED_TOOLS`.
    InvalidToolSpec,
    /// Active invocation table reached `MAX_ACTIVE_INVOCATIONS`.
    InvocationTableFull,
    /// Output size exceeded `max_output_bytes`.
    OutputExceedsQuota,
}

/// Fail-closed denial reason for a sandboxed I/O, syscall, directive, or quota check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxDeny {
    /// Network sockets, DNS resolution, and HTTP requests are unconditionally forbidden in builds.
    NetworkForbiddenInBuild,
    /// Procedural macros are strictly read-only and may never write to disk.
    ProcMacroReadOnly,
    /// Path was empty, relative, contained `..`, `//`, backslash, NUL, control, or bidi chars.
    PathTraversalOrMalformed,
    /// Symlink resolved target escaped permitted sandbox directories.
    SymlinkEscape,
    /// Path targeted a sensitive OS or host secret location (`/cranos`, `/esp`, `/etc`, `/home`, ...).
    SensitivePathBlocked,
    /// Path fell outside the invocation's declared crate source, include, sysroot, or `out_dir`.
    PathOutsideAllowedRoots,
    /// Subprocess spawning is forbidden (always for `ProcMacro`, or when disabled for `BuildScript`).
    SubprocessForbidden,
    /// Subprocess binary name or SHA-256 digest did not match the allowlisted native toolchain.
    UntrustedToolBinary,
    /// Environment variable is outside the deterministic build allowlist and was scrubbed.
    EnvVarScrubbed,
    /// `cargo:` directive was malformed or referenced a path escaping sandbox boundaries.
    DirectiveEscapesSandbox,
    /// Invocation exceeded `max_cargo_directives`.
    DirectiveQuotaExceeded,
    /// Invocation exceeded `max_wall_ms`.
    WallTimeoutExceeded,
    /// Invocation exceeded `max_memory_mib`.
    MemoryLimitExceeded,
    /// Invocation exceeded `max_output_bytes` (macro-expansion bomb guard).
    OutputBombLimitExceeded,
    /// Invocation ID was unknown or already terminated/finished.
    UnknownInvocation,
}

/// Authorization decision returned by hot-path sandbox checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxDecision {
    /// Operation permitted within sandbox bounds.
    Allow,
    /// Operation denied fail-closed.
    Deny(SandboxDeny),
}

/// Sandboxed operation evaluated on the zero-allocation hot path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxIoOp<'a> {
    /// Read file at `path` (with optional symlink `resolved_target` to verify confinement).
    ReadFile {
        /// Requested path.
        path: &'a str,
        /// Final resolved symlink target, if `path` traverses a symlink.
        resolved_target: Option<&'a str>,
    },
    /// Write or create file at `path` (with optional symlink `resolved_target`).
    WriteFile {
        /// Requested path.
        path: &'a str,
        /// Final resolved symlink target, if `path` traverses a symlink.
        resolved_target: Option<&'a str>,
    },
    /// Attempt to open any TCP/UDP/raw socket.
    OpenNetworkSocket {
        /// Destination port.
        port: u16,
    },
    /// Attempt to resolve a DNS hostname.
    DnsResolve {
        /// Target hostname.
        host: &'a str,
    },
    /// Attempt to issue an HTTP request.
    HttpRequest {
        /// Target host.
        host: &'a str,
    },
    /// Attempt to spawn a child executable verified by base name and ELF SHA-256 digest.
    SpawnSubprocess {
        /// Executable base name (e.g. `"rustc"`).
        binary_name: &'a str,
        /// Measured SHA-256 digest of the executable image.
        binary_sha256: [u8; 32],
    },
    /// Attempt to read a raw host environment variable.
    ReadRawHostEnv {
        /// Environment variable key.
        var_name: &'a str,
    },
    /// Emit a `cargo:` / `cargo::` build-script instruction line.
    EmitCargoDirective {
        /// Raw directive line without trailing newline.
        directive: &'a str,
    },
}

/// Resource usage checkpoint evaluated against wall-time, memory, and macro-bomb quotas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceUsageSample {
    /// Elapsed wall-clock milliseconds since invocation start.
    pub elapsed_wall_ms: u64,
    /// Peak resident memory in MiB.
    pub peak_memory_mib: u32,
    /// Cumulative emitted token stream / output bytes.
    pub output_bytes: u64,
}

/// Invocation setup parameters validated at sandbox spawn time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvocationSpec<'a> {
    /// Requested CPU ring (must be `ExecutionRing::Ring3`).
    pub ring: ExecutionRing,
    /// Procedural macro vs `build.rs` build script.
    pub kind: MacroExecKind,
    /// SHA-256 digest of the compiled macro or build script ELF binary.
    pub binary_sha256: [u8; 32],
    /// Declared crate source root (read-only).
    pub crate_src_root: &'a str,
    /// Declared read-only CranOS sysroot/stdlib root.
    pub sysroot_dir: &'a str,
    /// Per-invocation writable `OUT_DIR` (required for `BuildScript`, ignored/forbidden for writes in `ProcMacro`).
    pub out_dir: Option<&'a str>,
    /// Optional read-only dependency include roots (up to `MAX_INCLUDE_ROOTS`).
    pub dep_include_roots: &'a [&'a str],
}

/// Canonical SHA-256 digest over a scrubbed deterministic build environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeterministicEnvDigest(pub [u8; 32]);

/// Result of scrubbing a raw host environment for hermetic deterministic execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrubbedBuildEnv {
    /// Deterministically sorted allowlisted environment key-value pairs.
    pub vars: BTreeMap<String, String>,
    /// Canonical order-independent SHA-256 digest of `vars`.
    pub digest: DeterministicEnvDigest,
    /// Number of ambient/secret/non-deterministic variables stripped.
    pub stripped_count: usize,
}

/// True if `key` is permitted by the deterministic hermetic build environment allowlist.
pub fn is_allowed_env_var(key: &str) -> bool {
    if ALLOWED_EXACT_ENV_KEYS.contains(&key) {
        return true;
    }
    if let Some(suffix) = key.strip_prefix("CARGO_FEATURE_") {
        return !suffix.is_empty()
            && suffix
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    }
    false
}

fn format_u64_stack(dst: &mut [u8; 20], mut val: u64) -> &str {
    let mut len = 0usize;
    if val == 0 {
        dst[19] = b'0';
        return "0";
    }
    while val > 0 {
        len += 1;
        dst[20 - len] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    core::str::from_utf8(&dst[20 - len..]).unwrap_or("0")
}

/// Computes only the canonical SHA-256 [`DeterministicEnvDigest`] and stripped-variable count
/// without heap allocations (`<= 64` allowlisted variables).
pub fn scrub_build_env_digest(
    raw_env: &[(&str, &str)],
    strict_env_scrubbing: bool,
    default_source_date_epoch: u64,
) -> (DeterministicEnvDigest, usize) {
    const STACK_ENV_MAX: usize = 64;
    let mut items = [("", "", 0usize); STACK_ENV_MAX];
    let mut count = 0usize;
    let mut stripped_count = 0usize;
    let mut has_epoch = false;

    for (ord, &(key, val)) in raw_env.iter().enumerate() {
        let safe_val = !val.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n');
        if is_allowed_env_var(key) && safe_val {
            if key == "SOURCE_DATE_EPOCH" {
                has_epoch = true;
            }
            if count < STACK_ENV_MAX {
                items[count] = (key, val, ord);
                count += 1;
            } else {
                let res = scrub_build_env(raw_env, strict_env_scrubbing, default_source_date_epoch);
                return (res.digest, res.stripped_count);
            }
        } else {
            stripped_count += 1;
        }
    }

    let mut epoch_buf = [0u8; 20];
    if strict_env_scrubbing || !has_epoch {
        if count >= STACK_ENV_MAX {
            let res = scrub_build_env(raw_env, strict_env_scrubbing, default_source_date_epoch);
            return (res.digest, res.stripped_count);
        }
        let epoch_str = format_u64_stack(&mut epoch_buf, default_source_date_epoch);
        items[count] = ("SOURCE_DATE_EPOCH", epoch_str, raw_env.len());
        count += 1;
    }

    items[..count].sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.2.cmp(&b.2)));

    let mut hasher = Sha256::new();
    hasher.update(b"CRNENV01\0");
    for idx in 0..count {
        let (k, v, _) = items[idx];
        if idx + 1 < count && items[idx + 1].0 == k {
            continue;
        }
        hasher.update((k.len() as u32).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update((v.len() as u32).to_le_bytes());
        hasher.update(v.as_bytes());
    }
    let out = hasher.finalize();
    let mut digest_bytes = [0u8; 32];
    digest_bytes.copy_from_slice(&out);
    (DeterministicEnvDigest(digest_bytes), stripped_count)
}

/// Reuses `out.vars` storage cleanly while filtering `raw_env` down to the deterministic build
/// allowlist and updating `out.digest` and `out.stripped_count`.
pub fn scrub_build_env_into(
    raw_env: &[(&str, &str)],
    strict_env_scrubbing: bool,
    default_source_date_epoch: u64,
    out: &mut ScrubbedBuildEnv,
) {
    out.vars.clear();
    let mut stripped_count = 0usize;

    for &(key, val) in raw_env {
        let safe_val = !val.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n');
        if is_allowed_env_var(key) && safe_val {
            out.vars.insert(String::from(key), String::from(val));
        } else {
            stripped_count += 1;
        }
    }

    if strict_env_scrubbing || !out.vars.contains_key("SOURCE_DATE_EPOCH") {
        let mut epoch_buf = [0u8; 20];
        let epoch_str = format_u64_stack(&mut epoch_buf, default_source_date_epoch);
        out.vars
            .insert(String::from("SOURCE_DATE_EPOCH"), String::from(epoch_str));
    }

    let mut hasher = Sha256::new();
    hasher.update(b"CRNENV01\0");
    for (k, v) in &out.vars {
        hasher.update((k.len() as u32).to_le_bytes());
        hasher.update(k.as_bytes());
        hasher.update((v.len() as u32).to_le_bytes());
        hasher.update(v.as_bytes());
    }
    let digest_out = hasher.finalize();
    out.digest.0.copy_from_slice(&digest_out);
    out.stripped_count = stripped_count;
}

/// Filter `raw_env` down to the deterministic build allowlist, pinning `SOURCE_DATE_EPOCH`,
/// stripping all ambient host/secret variables (`HOME`, `USER`, `GH_TOKEN`, `SSH_AUTH_SOCK`,
/// `PATH`, etc.), and computing an order-independent canonical SHA-256 `DeterministicEnvDigest`.
pub fn scrub_build_env(
    raw_env: &[(&str, &str)],
    strict_env_scrubbing: bool,
    default_source_date_epoch: u64,
) -> ScrubbedBuildEnv {
    let mut res = ScrubbedBuildEnv {
        vars: BTreeMap::new(),
        digest: DeterministicEnvDigest([0u8; 32]),
        stripped_count: 0,
    };
    scrub_build_env_into(
        raw_env,
        strict_env_scrubbing,
        default_source_date_epoch,
        &mut res,
    );
    res
}

/// Content-addressed key for caching deterministic proc-macro token expansions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpansionCacheKey {
    /// SHA-256 digest of the proc-macro ELF binary.
    pub macro_elf_sha256: [u8; 32],
    /// SHA-256 digest of the input token stream.
    pub input_tokens_sha256: [u8; 32],
    /// Canonical SHA-256 digest of the scrubbed environment.
    pub env_digest: DeterministicEnvDigest,
}

/// Cached deterministic macro expansion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpansionCacheHit {
    /// SHA-256 digest of the expanded output token stream.
    pub output_tokens_sha256: [u8; 32],
    /// Exact byte size of the expanded output token stream.
    pub output_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheSlot {
    key: ExpansionCacheKey,
    output_tokens_sha256: [u8; 32],
    output_bytes: u64,
    last_used_tick: u64,
}

#[inline]
const fn cache_key_tag(key: &ExpansionCacheKey) -> u64 {
    let a = u64::from_le_bytes([
        key.macro_elf_sha256[0],
        key.macro_elf_sha256[1],
        key.macro_elf_sha256[2],
        key.macro_elf_sha256[3],
        key.macro_elf_sha256[4],
        key.macro_elf_sha256[5],
        key.macro_elf_sha256[6],
        key.macro_elf_sha256[7],
    ]);
    let b = u64::from_le_bytes([
        key.input_tokens_sha256[0],
        key.input_tokens_sha256[1],
        key.input_tokens_sha256[2],
        key.input_tokens_sha256[3],
        key.input_tokens_sha256[4],
        key.input_tokens_sha256[5],
        key.input_tokens_sha256[6],
        key.input_tokens_sha256[7],
    ]);
    let c = u64::from_le_bytes([
        key.env_digest.0[0],
        key.env_digest.0[1],
        key.env_digest.0[2],
        key.env_digest.0[3],
        key.env_digest.0[4],
        key.env_digest.0[5],
        key.env_digest.0[6],
        key.env_digest.0[7],
    ]);
    (a ^ b.rotate_left(21) ^ c.rotate_left(43)) | 1
}

/// Fixed-capacity inline content-addressed macro expansion cache (zero heap allocations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MacroExpansionCache {
    slots: [Option<CacheSlot>; MAX_EXPANSION_CACHE_ENTRIES],
    tags: [u64; MAX_EXPANSION_CACHE_ENTRIES],
    len: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for MacroExpansionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroExpansionCache {
    /// Create an empty inline macro-expansion cache.
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_EXPANSION_CACHE_ENTRIES],
            tags: [0; MAX_EXPANSION_CACHE_ENTRIES],
            len: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    /// Number of currently cached entries (`<= MAX_EXPANSION_CACHE_ENTRIES`).
    pub const fn len(&self) -> usize {
        self.len
    }

    /// True if no entries are cached.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Cumulative cache hits.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative cache misses.
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Cumulative LRU evictions.
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Look up an expansion by `(macro_elf_sha256, input_tokens_sha256, env_digest)` with
    /// **zero heap allocations**.
    pub fn lookup(&mut self, key: &ExpansionCacheKey, tick: u64) -> Option<ExpansionCacheHit> {
        let tag = cache_key_tag(key);
        for idx in 0..MAX_EXPANSION_CACHE_ENTRIES {
            if self.tags[idx] == tag
                && let Some(slot) = self.slots[idx].as_mut()
                && slot.key == *key
            {
                slot.last_used_tick = tick;
                self.hits = self.hits.saturating_add(1);
                return Some(ExpansionCacheHit {
                    output_tokens_sha256: slot.output_tokens_sha256,
                    output_bytes: slot.output_bytes,
                });
            }
        }
        self.misses = self.misses.saturating_add(1);
        None
    }

    /// Insert or update a verified expansion entry, evicting LRU if at capacity.
    pub fn insert(
        &mut self,
        key: ExpansionCacheKey,
        output_tokens_sha256: [u8; 32],
        output_bytes: u64,
        max_output_bytes: u64,
        tick: u64,
    ) -> Result<(), SandboxError> {
        if is_zero_digest(&key.macro_elf_sha256)
            || is_zero_digest(&key.input_tokens_sha256)
            || is_zero_digest(&output_tokens_sha256)
        {
            return Err(SandboxError::ZeroDigest);
        }
        if output_bytes > max_output_bytes {
            return Err(SandboxError::OutputExceedsQuota);
        }

        let tag = cache_key_tag(&key);
        let mut empty_idx = None;
        let mut lru: Option<(usize, u64)> = None;
        for idx in 0..MAX_EXPANSION_CACHE_ENTRIES {
            if self.tags[idx] == 0 {
                if empty_idx.is_none() {
                    empty_idx = Some(idx);
                }
                continue;
            }
            if let Some(existing) = self.slots[idx].as_mut() {
                if self.tags[idx] == tag && existing.key == key {
                    existing.output_tokens_sha256 = output_tokens_sha256;
                    existing.output_bytes = output_bytes;
                    existing.last_used_tick = tick;
                    return Ok(());
                }
                if lru.is_none_or(|(_, ts)| existing.last_used_tick < ts) {
                    lru = Some((idx, existing.last_used_tick));
                }
            }
        }

        let target = if let Some(idx) = empty_idx {
            self.len += 1;
            idx
        } else {
            self.evictions = self.evictions.saturating_add(1);
            lru.map_or(0, |(idx, _)| idx)
        };
        self.tags[target] = tag;
        self.slots[target] = Some(CacheSlot {
            key,
            output_tokens_sha256,
            output_bytes,
            last_used_tick: tick,
        });
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveInvocation {
    id: InvocationId,
    kind: MacroExecKind,
    binary_sha256: [u8; 32],
    crate_src_root: InlinePath,
    sysroot_dir: InlinePath,
    out_dir: Option<InlinePath>,
    dep_include_roots: [Option<InlinePath>; MAX_INCLUDE_ROOTS],
    dep_include_len: usize,
    directives_emitted: u32,
}

/// Summary operational counters for `ProcMacroSandbox`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SandboxStats {
    /// Currently active Ring-3 sandbox invocations (`<= MAX_ACTIVE_INVOCATIONS`).
    pub active_invocations: usize,
    /// Cumulative invocations spawned.
    pub invocations_started: u64,
    /// Cumulative invocations terminated due to bomb, OOM, or wall-time quota breach.
    pub quota_terminations: u64,
    /// Cumulative sandbox I/O / syscall / directive checks allowed.
    pub io_allows: u64,
    /// Cumulative sandbox I/O / syscall / directive checks denied fail-closed.
    pub io_denials: u64,
    /// Cumulative network egress attempts blocked.
    pub network_denials: u64,
}

/// Zero-allocation hot-path hermetic proc-macro & `build.rs` sandbox arbiter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcMacroSandbox {
    config: ProcMacroSandboxConfig,
    allowed_tools: [Option<AllowedToolchainBinary>; MAX_ALLOWED_TOOLS],
    allowed_tools_len: usize,
    invocations: [Option<ActiveInvocation>; MAX_ACTIVE_INVOCATIONS],
    active_mask: u16,
    next_invocation_id: u64,
    cache: MacroExpansionCache,
    stats: SandboxStats,
}

impl Default for ProcMacroSandbox {
    fn default() -> Self {
        Self::new(ProcMacroSandboxConfig::default())
            .expect("default ProcMacroSandboxConfig satisfies all invariants")
    }
}

impl ProcMacroSandbox {
    /// Construct a new sandbox arbiter with validated configuration.
    pub const fn new(config: ProcMacroSandboxConfig) -> Result<Self, SandboxError> {
        if let Err(err) = config.validate() {
            return Err(err);
        }
        Ok(Self {
            config,
            allowed_tools: [None; MAX_ALLOWED_TOOLS],
            allowed_tools_len: 0,
            invocations: [None; MAX_ACTIVE_INVOCATIONS],
            active_mask: 0,
            next_invocation_id: 1,
            cache: MacroExpansionCache::new(),
            stats: SandboxStats {
                active_invocations: 0,
                invocations_started: 0,
                quota_terminations: 0,
                io_allows: 0,
                io_denials: 0,
                network_denials: 0,
            },
        })
    }

    /// Borrow active configuration.
    pub const fn config(&self) -> &ProcMacroSandboxConfig {
        &self.config
    }

    /// Borrow operational counters.
    pub const fn stats(&self) -> SandboxStats {
        self.stats
    }

    /// Borrow the inline content-addressed macro-expansion cache.
    pub const fn cache(&self) -> &MacroExpansionCache {
        &self.cache
    }

    /// Register a SHA-256-verified native toolchain binary allowlisted for `build.rs`.
    pub fn allow_toolchain_binary(
        &mut self,
        tool: AllowedToolchainBinary,
    ) -> Result<(), SandboxError> {
        for existing in self
            .allowed_tools
            .iter()
            .take(self.allowed_tools_len)
            .flatten()
        {
            if existing.name() == tool.name() {
                return Err(SandboxError::InvalidToolSpec);
            }
        }
        if self.allowed_tools_len >= MAX_ALLOWED_TOOLS {
            return Err(SandboxError::InvalidToolSpec);
        }
        self.allowed_tools[self.allowed_tools_len] = Some(tool);
        self.allowed_tools_len += 1;
        Ok(())
    }

    /// Start a hermetic Ring-3 invocation after validating ring, roots, and non-zero binary hash.
    pub fn begin_invocation(
        &mut self,
        spec: InvocationSpec<'_>,
    ) -> Result<InvocationId, SandboxError> {
        if spec.ring != ExecutionRing::Ring3 {
            return Err(SandboxError::Ring0ExecutionForbidden);
        }
        if is_zero_digest(&spec.binary_sha256) {
            return Err(SandboxError::ZeroDigest);
        }
        if spec.dep_include_roots.len() > MAX_INCLUDE_ROOTS {
            return Err(SandboxError::TooManyIncludeRoots);
        }

        let crate_src_root = validate_root_dir(spec.crate_src_root)?;
        let sysroot_dir = validate_root_dir(spec.sysroot_dir)?;
        let out_dir = match (spec.kind, spec.out_dir) {
            (MacroExecKind::BuildScript, Some(dir)) => Some(validate_root_dir(dir)?),
            (MacroExecKind::BuildScript, None) => {
                return Err(SandboxError::MissingOutDirForBuildScript);
            }
            (MacroExecKind::ProcMacro, Some(dir)) => Some(validate_root_dir(dir)?),
            (MacroExecKind::ProcMacro, None) => None,
        };

        let mut dep_include_roots = [None; MAX_INCLUDE_ROOTS];
        for (idx, &root) in spec.dep_include_roots.iter().enumerate() {
            dep_include_roots[idx] = Some(validate_root_dir(root)?);
        }

        let free = (!self.active_mask).trailing_zeros() as usize;
        if free >= MAX_ACTIVE_INVOCATIONS {
            return Err(SandboxError::InvocationTableFull);
        }
        let slot_idx = free;

        let id = InvocationId(self.next_invocation_id.max(1));
        self.next_invocation_id = id.0.wrapping_add(1).max(1);
        self.active_mask |= 1u16 << slot_idx;
        self.invocations[slot_idx] = Some(ActiveInvocation {
            id,
            kind: spec.kind,
            binary_sha256: spec.binary_sha256,
            crate_src_root,
            sysroot_dir,
            out_dir,
            dep_include_roots,
            dep_include_len: spec.dep_include_roots.len(),
            directives_emitted: 0,
        });
        self.stats.active_invocations += 1;
        self.stats.invocations_started = self.stats.invocations_started.saturating_add(1);
        Ok(id)
    }

    /// Cleanly finish an invocation and reclaim its slot.
    pub fn finish_invocation(&mut self, id: InvocationId) -> bool {
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(inv) = self.invocations[idx]
                && inv.id == id
            {
                self.invocations[idx] = None;
                self.active_mask &= !(1u16 << idx);
                self.stats.active_invocations = self.stats.active_invocations.saturating_sub(1);
                return true;
            }
        }
        false
    }

    fn find_invocation_slot(&self, id: InvocationId) -> Option<usize> {
        let mut mask = self.active_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(inv) = self.invocations[idx]
                && inv.id == id
            {
                return Some(idx);
            }
        }
        None
    }

    /// Return the measured SHA-256 ELF digest of an active invocation, if still live.
    pub fn invocation_binary_sha256(&self, id: InvocationId) -> Option<[u8; 32]> {
        let idx = self.find_invocation_slot(id)?;
        self.invocations[idx].map(|inv| inv.binary_sha256)
    }

    /// Authorize a sandboxed I/O, syscall, subprocess, env read, or `cargo:` directive on the
    /// hot path with **zero heap allocations**.
    pub fn authorize_sandbox_io(
        &mut self,
        id: InvocationId,
        op: SandboxIoOp<'_>,
    ) -> SandboxDecision {
        let Some(slot_idx) = self.find_invocation_slot(id) else {
            self.stats.io_denials = self.stats.io_denials.saturating_add(1);
            return SandboxDecision::Deny(SandboxDeny::UnknownInvocation);
        };

        let Some(inv) = self.invocations[slot_idx] else {
            self.stats.io_denials = self.stats.io_denials.saturating_add(1);
            return SandboxDecision::Deny(SandboxDeny::UnknownInvocation);
        };

        let decision = match op {
            SandboxIoOp::OpenNetworkSocket { .. }
            | SandboxIoOp::DnsResolve { .. }
            | SandboxIoOp::HttpRequest { .. } => {
                self.stats.network_denials = self.stats.network_denials.saturating_add(1);
                SandboxDecision::Deny(SandboxDeny::NetworkForbiddenInBuild)
            }
            SandboxIoOp::ReadFile {
                path,
                resolved_target,
            } => evaluate_read_access(&inv, path, resolved_target),
            SandboxIoOp::WriteFile {
                path,
                resolved_target,
            } => evaluate_write_access(&inv, path, resolved_target),
            SandboxIoOp::SpawnSubprocess {
                binary_name,
                binary_sha256,
            } => self.evaluate_subprocess(&inv, binary_name, &binary_sha256),
            SandboxIoOp::ReadRawHostEnv { var_name } => {
                if !self.config.strict_env_scrubbing || is_allowed_env_var(var_name) {
                    SandboxDecision::Allow
                } else {
                    SandboxDecision::Deny(SandboxDeny::EnvVarScrubbed)
                }
            }
            SandboxIoOp::EmitCargoDirective { directive } => {
                if inv.kind != MacroExecKind::BuildScript {
                    SandboxDecision::Deny(SandboxDeny::ProcMacroReadOnly)
                } else if inv.directives_emitted >= self.config.max_cargo_directives {
                    SandboxDecision::Deny(SandboxDeny::DirectiveQuotaExceeded)
                } else {
                    let res = evaluate_cargo_directive(&inv, directive);
                    if res == SandboxDecision::Allow
                        && let Some(active) = self.invocations[slot_idx].as_mut()
                    {
                        active.directives_emitted = active.directives_emitted.saturating_add(1);
                    }
                    res
                }
            }
        };

        match decision {
            SandboxDecision::Allow => {
                self.stats.io_allows = self.stats.io_allows.saturating_add(1);
            }
            SandboxDecision::Deny(_) => {
                self.stats.io_denials = self.stats.io_denials.saturating_add(1);
            }
        }
        decision
    }

    /// Evaluate resource usage against wall-clock, memory, and macro-expansion bomb ceilings.
    /// Any quota breach immediately terminates and reclaims the invocation slot (zero leaks).
    pub fn record_resource_usage(
        &mut self,
        id: InvocationId,
        usage: ResourceUsageSample,
    ) -> SandboxDecision {
        let Some(slot_idx) = self.find_invocation_slot(id) else {
            return SandboxDecision::Deny(SandboxDeny::UnknownInvocation);
        };

        let deny = if usage.elapsed_wall_ms > self.config.max_wall_ms {
            Some(SandboxDeny::WallTimeoutExceeded)
        } else if usage.peak_memory_mib > self.config.max_memory_mib {
            Some(SandboxDeny::MemoryLimitExceeded)
        } else if usage.output_bytes > self.config.max_output_bytes() {
            Some(SandboxDeny::OutputBombLimitExceeded)
        } else {
            None
        };

        if let Some(reason) = deny {
            self.invocations[slot_idx] = None;
            self.active_mask &= !(1u16 << slot_idx);
            self.stats.active_invocations = self.stats.active_invocations.saturating_sub(1);
            self.stats.quota_terminations = self.stats.quota_terminations.saturating_add(1);
            self.stats.io_denials = self.stats.io_denials.saturating_add(1);
            SandboxDecision::Deny(reason)
        } else {
            SandboxDecision::Allow
        }
    }

    /// Look up a cached deterministic macro expansion with **zero heap allocations**.
    pub fn lookup_expansion(
        &mut self,
        key: &ExpansionCacheKey,
        tick: u64,
    ) -> Option<ExpansionCacheHit> {
        self.cache.lookup(key, tick)
    }

    /// Store a verified deterministic macro expansion in the fixed inline cache.
    pub fn store_expansion(
        &mut self,
        key: ExpansionCacheKey,
        output_tokens_sha256: [u8; 32],
        output_bytes: u64,
        tick: u64,
    ) -> Result<(), SandboxError> {
        self.cache.insert(
            key,
            output_tokens_sha256,
            output_bytes,
            self.config.max_output_bytes(),
            tick,
        )
    }

    fn evaluate_subprocess(
        &self,
        inv: &ActiveInvocation,
        binary_name: &str,
        binary_sha256: &[u8; 32],
    ) -> SandboxDecision {
        if inv.kind == MacroExecKind::ProcMacro || !self.config.allow_build_script_subproc {
            return SandboxDecision::Deny(SandboxDeny::SubprocessForbidden);
        }
        if is_zero_digest(binary_sha256) {
            return SandboxDecision::Deny(SandboxDeny::UntrustedToolBinary);
        }
        for tool in self
            .allowed_tools
            .iter()
            .take(self.allowed_tools_len)
            .flatten()
        {
            if tool.name() == binary_name && ct_eq_32(tool.elf_sha256(), binary_sha256) {
                return SandboxDecision::Allow;
            }
        }
        SandboxDecision::Deny(SandboxDeny::UntrustedToolBinary)
    }
}

fn evaluate_read_access(
    inv: &ActiveInvocation,
    path: &str,
    resolved_target: Option<&str>,
) -> SandboxDecision {
    if let Err(deny) = check_path_safety(path) {
        return SandboxDecision::Deny(deny);
    }
    if !is_path_in_read_roots(inv, path) {
        return SandboxDecision::Deny(SandboxDeny::PathOutsideAllowedRoots);
    }
    if let Some(target) = resolved_target
        && (check_path_safety(target).is_err() || !is_path_in_read_roots(inv, target))
    {
        return SandboxDecision::Deny(SandboxDeny::SymlinkEscape);
    }
    SandboxDecision::Allow
}

fn evaluate_write_access(
    inv: &ActiveInvocation,
    path: &str,
    resolved_target: Option<&str>,
) -> SandboxDecision {
    if inv.kind == MacroExecKind::ProcMacro {
        return SandboxDecision::Deny(SandboxDeny::ProcMacroReadOnly);
    }
    if let Err(deny) = check_path_safety(path) {
        return SandboxDecision::Deny(deny);
    }
    let Some(out_dir) = inv.out_dir else {
        return SandboxDecision::Deny(SandboxDeny::PathOutsideAllowedRoots);
    };
    if !is_within_root(path, out_dir.as_str()) {
        return SandboxDecision::Deny(SandboxDeny::PathOutsideAllowedRoots);
    }
    if let Some(target) = resolved_target
        && (check_path_safety(target).is_err() || !is_within_root(target, out_dir.as_str()))
    {
        return SandboxDecision::Deny(SandboxDeny::SymlinkEscape);
    }
    SandboxDecision::Allow
}

fn evaluate_cargo_directive(inv: &ActiveInvocation, directive: &str) -> SandboxDecision {
    if directive.is_empty()
        || directive.len() > MAX_PATH_BYTES * 2
        || has_forbidden_chars(directive)
    {
        return SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox);
    }
    let body = if let Some(rest) = directive.strip_prefix("cargo::") {
        rest
    } else if let Some(rest) = directive.strip_prefix("cargo:") {
        rest
    } else {
        return SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox);
    };

    if let Some(search_val) = body.strip_prefix("rustc-link-search=") {
        let path_part = strip_link_search_kind(search_val);
        if check_path_safety(path_part).is_err() || !is_path_in_read_roots(inv, path_part) {
            return SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox);
        }
        return SandboxDecision::Allow;
    }

    if let Some(rerun_path) = body.strip_prefix("rerun-if-changed=") {
        if check_path_safety(rerun_path).is_err() || !is_path_in_read_roots(inv, rerun_path) {
            return SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox);
        }
        return SandboxDecision::Allow;
    }

    if let Some(link_arg) = body.strip_prefix("rustc-link-arg=") {
        if link_arg.contains("..")
            || SENSITIVE_PREFIXES
                .iter()
                .any(|prefix| link_arg.contains(prefix))
        {
            return SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox);
        }
        return SandboxDecision::Allow;
    }

    if body.starts_with("rustc-cfg=")
        || body.starts_with("rustc-check-cfg=")
        || body.starts_with("rustc-link-lib=")
        || body.starts_with("rustc-env=")
        || body.starts_with("rerun-if-env-changed=")
        || body.starts_with("warning=")
    {
        return SandboxDecision::Allow;
    }

    SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox)
}

fn strip_link_search_kind(raw: &str) -> &str {
    for prefix in ["native=", "dependency=", "crate=", "framework=", "all="] {
        if let Some(rest) = raw.strip_prefix(prefix) {
            return rest;
        }
    }
    raw
}

fn is_path_in_read_roots(inv: &ActiveInvocation, path: &str) -> bool {
    if is_within_root(path, inv.crate_src_root.as_str())
        || is_within_root(path, inv.sysroot_dir.as_str())
    {
        return true;
    }
    if inv.kind == MacroExecKind::BuildScript {
        if let Some(out_dir) = inv.out_dir
            && is_within_root(path, out_dir.as_str())
        {
            return true;
        }
        for root in inv
            .dep_include_roots
            .iter()
            .take(inv.dep_include_len)
            .flatten()
        {
            if is_within_root(path, root.as_str()) {
                return true;
            }
        }
    }
    false
}

fn validate_root_dir(raw: &str) -> Result<InlinePath, SandboxError> {
    let path = InlinePath::parse(raw)?;
    let s = path.as_str();
    if s == "/" || is_sensitive_path(s) {
        return Err(SandboxError::InvalidSandboxPath);
    }
    Ok(path)
}

fn check_path_safety(raw: &str) -> Result<(), SandboxDeny> {
    let trimmed = strip_single_trailing_slash(raw);
    if !is_structurally_safe_abs_path(trimmed) {
        return Err(SandboxDeny::PathTraversalOrMalformed);
    }
    if is_sensitive_path(trimmed) {
        return Err(SandboxDeny::SensitivePathBlocked);
    }
    Ok(())
}

fn strip_single_trailing_slash(raw: &str) -> &str {
    if raw.len() > 1 && raw.ends_with('/') {
        &raw[..raw.len() - 1]
    } else {
        raw
    }
}

fn has_forbidden_chars(s: &str) -> bool {
    if s.is_ascii() {
        return s.bytes().any(|b| b < 0x20 || b == 0x7F);
    }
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

fn is_structurally_safe_abs_path(path: &str) -> bool {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_PATH_BYTES || bytes[0] != b'/' {
        return false;
    }
    if bytes.len() == 1 {
        return true;
    }
    if path.is_ascii() {
        let mut seg_start = 1usize;
        for (idx, &b) in bytes.iter().enumerate().skip(1) {
            if b < 0x20 || b == 0x7F || b == b'\\' {
                return false;
            }
            if b == b'/' {
                let seg = &bytes[seg_start..idx];
                if seg.is_empty() || seg == b"." || seg == b".." {
                    return false;
                }
                seg_start = idx + 1;
            }
        }
        let tail = &bytes[seg_start..];
        return !tail.is_empty() && tail != b"." && tail != b"..";
    }
    if path.contains('\\') || has_forbidden_chars(path) {
        return false;
    }
    for segment in path[1..].split('/') {
        if segment.is_empty() || segment == "." || segment == ".." {
            return false;
        }
    }
    true
}

fn is_sensitive_path(path: &str) -> bool {
    SENSITIVE_PREFIXES
        .iter()
        .any(|prefix| is_within_root(path, prefix))
}

fn is_within_root(path: &str, root: &str) -> bool {
    let p = strip_single_trailing_slash(path);
    let r = strip_single_trailing_slash(root);
    if p == r {
        return true;
    }
    p.len() > r.len() && p.as_bytes().starts_with(r.as_bytes()) && p.as_bytes()[r.len()] == b'/'
}

fn is_zero_digest(digest: &[u8; 32]) -> bool {
    let mut or_all = 0u8;
    for &b in digest {
        or_all |= b;
    }
    or_all == 0
}

fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    core::hint::black_box(diff) == 0
}

/// Binary codec errors for `CRNPMX01` persistent sandbox configs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SandboxCodecError {
    /// Input buffer was shorter than the fixed `CRNPMX01` layout.
    Truncated,
    /// Magic header did not match `CRNPMX01`.
    InvalidMagic,
    /// Unsupported format version.
    UnsupportedVersion,
    /// Extra unexpected bytes appeared before the CRC-32 trailer.
    TrailingBytes,
    /// IEEE CRC-32 checksum verification failed.
    ChecksumMismatch,
    /// Reserved flag bits were set.
    InvalidFlags,
    /// Decoded fields failed `ProcMacroSandboxConfig::validate()`.
    InvalidConfig,
}

const ENCODED_POLICY_LEN: usize = 8 + 2 + 1 + 8 + 4 + 4 + 4 + 8 + 4;

/// Appends `CRNPMX01` binary policy encoding directly into caller-owned `out` without
/// allocations when capacity suffices.
pub fn encode_policy_into(
    config: &ProcMacroSandboxConfig,
    out: &mut Vec<u8>,
) -> Result<(), SandboxCodecError> {
    if config.validate().is_err() {
        return Err(SandboxCodecError::InvalidConfig);
    }
    out.clear();
    if out.capacity() < ENCODED_POLICY_LEN {
        out.reserve(ENCODED_POLICY_LEN - out.capacity());
    }
    out.extend_from_slice(&PROC_MACRO_SANDBOX_MAGIC);
    out.extend_from_slice(&PROC_MACRO_SANDBOX_VERSION.to_le_bytes());

    let mut flags = 0u8;
    if config.allow_build_script_subproc {
        flags |= 1 << 0;
    }
    if config.strict_env_scrubbing {
        flags |= 1 << 1;
    }
    out.push(flags);

    out.extend_from_slice(&config.max_wall_ms.to_le_bytes());
    out.extend_from_slice(&config.max_memory_mib.to_le_bytes());
    out.extend_from_slice(&config.max_output_kib.to_le_bytes());
    out.extend_from_slice(&config.max_cargo_directives.to_le_bytes());
    out.extend_from_slice(&config.source_date_epoch.to_le_bytes());

    let crc = crc32_ieee(out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// Encode `ProcMacroSandboxConfig` into deterministic CRC32-authenticated `CRNPMX01` bytes.
pub fn encode_policy(config: &ProcMacroSandboxConfig) -> Result<Vec<u8>, SandboxCodecError> {
    let mut out = Vec::with_capacity(ENCODED_POLICY_LEN);
    encode_policy_into(config, &mut out)?;
    Ok(out)
}

/// Strictly decode and verify a `CRNPMX01` binary policy payload.
pub fn decode_policy(bytes: &[u8]) -> Result<ProcMacroSandboxConfig, SandboxCodecError> {
    if bytes.len() < ENCODED_POLICY_LEN {
        return Err(SandboxCodecError::Truncated);
    }
    if bytes.len() > ENCODED_POLICY_LEN {
        return Err(SandboxCodecError::TrailingBytes);
    }
    if bytes[..8] != PROC_MACRO_SANDBOX_MAGIC {
        return Err(SandboxCodecError::InvalidMagic);
    }
    let body_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    if crc32_ieee(&bytes[..body_len]) != stored_crc {
        return Err(SandboxCodecError::ChecksumMismatch);
    }

    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != PROC_MACRO_SANDBOX_VERSION {
        return Err(SandboxCodecError::UnsupportedVersion);
    }
    let flags = bytes[10];
    if (flags & !0x03) != 0 {
        return Err(SandboxCodecError::InvalidFlags);
    }

    let config = ProcMacroSandboxConfig {
        allow_build_script_subproc: (flags & (1 << 0)) != 0,
        strict_env_scrubbing: (flags & (1 << 1)) != 0,
        max_wall_ms: u64::from_le_bytes([
            bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18],
        ]),
        max_memory_mib: u32::from_le_bytes([bytes[19], bytes[20], bytes[21], bytes[22]]),
        max_output_kib: u32::from_le_bytes([bytes[23], bytes[24], bytes[25], bytes[26]]),
        max_cargo_directives: u32::from_le_bytes([bytes[27], bytes[28], bytes[29], bytes[30]]),
        source_date_epoch: u64::from_le_bytes([
            bytes[31], bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37], bytes[38],
        ]),
    };
    if config.validate().is_err() {
        return Err(SandboxCodecError::InvalidConfig);
    }
    Ok(config)
}

/// Fail-closed decode: returns `(config, false)` on valid input or
/// `(ProcMacroSandboxConfig::default(), true)` on any corruption.
pub fn decode_policy_or_default(bytes: &[u8]) -> (ProcMacroSandboxConfig, bool) {
    match decode_policy(bytes) {
        Ok(cfg) => (cfg, false),
        Err(_) => (ProcMacroSandboxConfig::default(), true),
    }
}

impl ProcMacroSandboxSelftestReport {
    /// Formats JSON selftest telemetry into caller-owned `out` with zero allocations once sized.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"fs_and_ring_jail_verified\":");
        out.push_str(if self.fs_and_ring_jail_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"env_scrub_determinism_verified\":");
        out.push_str(if self.env_scrub_determinism_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"bomb_and_quota_reclaim_verified\":");
        out.push_str(if self.bomb_and_quota_reclaim_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"expansion_cache_verified\":");
        out.push_str(if self.expansion_cache_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"adversarial_probes_tested\":");
        push_u64_dec(out, u64::from(self.adversarial_probes_tested));
        out.push_str(",\"adversarial_probes_denied\":");
        push_u64_dec(out, u64::from(self.adversarial_probes_denied));
        out.push_str(",\"unauthorized_escapes\":");
        push_u64_dec(out, u64::from(self.unauthorized_escapes));
        out.push_str(",\"leaked_invocation_slots\":");
        push_u64_dec(out, self.leaked_invocation_slots as u64);
        out.push_str(",\"codec_roundtrip_verified\":");
        out.push_str(if self.codec_roundtrip_verified {
            "true"
        } else {
            "false"
        });
        out.push('}');
    }
}

impl ProcMacroSandbox {
    /// Formats sandbox operational telemetry as JSON into `out` with zero allocations once sized.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"active_invocations\":");
        push_u64_dec(out, self.stats.active_invocations as u64);
        out.push_str(",\"invocations_started\":");
        push_u64_dec(out, self.stats.invocations_started);
        out.push_str(",\"quota_terminations\":");
        push_u64_dec(out, self.stats.quota_terminations);
        out.push_str(",\"io_allows\":");
        push_u64_dec(out, self.stats.io_allows);
        out.push_str(",\"io_denials\":");
        push_u64_dec(out, self.stats.io_denials);
        out.push_str(",\"network_denials\":");
        push_u64_dec(out, self.stats.network_denials);
        out.push_str(",\"cache_entries\":");
        push_u64_dec(out, self.cache.len() as u64);
        out.push_str(",\"cache_hits\":");
        push_u64_dec(out, self.cache.hits());
        out.push_str(",\"cache_misses\":");
        push_u64_dec(out, self.cache.misses());
        out.push_str(",\"cache_evictions\":");
        push_u64_dec(out, self.cache.evictions());
        out.push('}');
    }
}

/// Deterministic self-test report emitted by `run_selftest()` and
/// `POST /toolchain/proc-macro/selftest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcMacroSandboxSelftestReport {
    /// True if all self-test invariants passed with zero sandbox escapes or leaked slots.
    pub passed: bool,
    /// True if `ProcMacro` vs `BuildScript` FS, subprocess, and Ring-3 confinement passed.
    pub fs_and_ring_jail_verified: bool,
    /// True if ambient env scrubbing and order-independent SHA-256 `env_digest` passed.
    pub env_scrub_determinism_verified: bool,
    /// True if macro-expansion bomb, OOM, and timeout limits reclaimed 100/100 failed invocations.
    pub bomb_and_quota_reclaim_verified: bool,
    /// True if content-addressed expansion caching hit and invalidated cleanly.
    pub expansion_cache_verified: bool,
    /// Number of adversarial escape probes executed.
    pub adversarial_probes_tested: u32,
    /// Number of adversarial probes denied fail-closed.
    pub adversarial_probes_denied: u32,
    /// Count of unauthorized escapes observed (must be `0`).
    pub unauthorized_escapes: u32,
    /// Active invocation slots remaining after 100 failed quota cycles (must be `0`).
    pub leaked_invocation_slots: usize,
    /// True if `CRNPMX01` round-trip and CRC tamper rejection passed.
    pub codec_roundtrip_verified: bool,
}

/// Execute the deterministic proc-macro & `build.rs` sandbox self-test suite.
pub fn run_selftest() -> ProcMacroSandboxSelftestReport {
    let mut sb = ProcMacroSandbox::default();
    let rustc_hash = [0xA1u8; 32];
    let bad_tool_hash = [0xFFu8; 32];
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("rustc", rustc_hash).unwrap())
        .unwrap();

    // 1. Ring-0 rejection + ProcMacro vs BuildScript confinement.
    let ring0_denied = sb.begin_invocation(InvocationSpec {
        ring: ExecutionRing::Ring0,
        kind: MacroExecKind::ProcMacro,
        binary_sha256: [0x11u8; 32],
        crate_src_root: "/work/cranpose-macros",
        sysroot_dir: "/sysroot/rust",
        out_dir: None,
        dep_include_roots: &[],
    }) == Err(SandboxError::Ring0ExecutionForbidden);

    let pm_id = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::ProcMacro,
            binary_sha256: [0x11u8; 32],
            crate_src_root: "/work/cranpose-macros",
            sysroot_dir: "/sysroot/rust",
            out_dir: None,
            dep_include_roots: &[],
        })
        .unwrap();
    let bs_id = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::BuildScript,
            binary_sha256: [0x22u8; 32],
            crate_src_root: "/work/cranos-kernel",
            sysroot_dir: "/sysroot/rust",
            out_dir: Some("/work/target/out"),
            dep_include_roots: &["/work/deps/inc"],
        })
        .unwrap();

    let pm_read_ok = sb.authorize_sandbox_io(
        pm_id,
        SandboxIoOp::ReadFile {
            path: "/work/cranpose-macros/src/lib.rs",
            resolved_target: None,
        },
    ) == SandboxDecision::Allow;
    let pm_write_denied = sb.authorize_sandbox_io(
        pm_id,
        SandboxIoOp::WriteFile {
            path: "/work/cranpose-macros/src/pwn.rs",
            resolved_target: None,
        },
    ) == SandboxDecision::Deny(SandboxDeny::ProcMacroReadOnly);
    let bs_write_out_ok = sb.authorize_sandbox_io(
        bs_id,
        SandboxIoOp::WriteFile {
            path: "/work/target/out/generated.rs",
            resolved_target: None,
        },
    ) == SandboxDecision::Allow;
    let bs_rustc_ok = sb.authorize_sandbox_io(
        bs_id,
        SandboxIoOp::SpawnSubprocess {
            binary_name: "rustc",
            binary_sha256: rustc_hash,
        },
    ) == SandboxDecision::Allow;
    let bs_dir_ok = sb.authorize_sandbox_io(
        bs_id,
        SandboxIoOp::EmitCargoDirective {
            directive: "cargo:rustc-link-search=native=/work/target/out",
        },
    ) == SandboxDecision::Allow;
    let bs_dir_escape = sb.authorize_sandbox_io(
        bs_id,
        SandboxIoOp::EmitCargoDirective {
            directive: "cargo:rustc-link-search=native=/etc",
        },
    ) == SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox);

    let fs_and_ring_jail_verified = ring0_denied
        && pm_read_ok
        && pm_write_denied
        && bs_write_out_ok
        && bs_rustc_ok
        && bs_dir_ok
        && bs_dir_escape;

    // 2. Deterministic environment scrubber.
    let env_a = scrub_build_env(
        &[
            ("CARGO_PKG_NAME", "cranpose-macros"),
            ("PROFILE", "release"),
            ("HOME", "/secret/user"),
            ("GH_TOKEN", "ghp_secret"),
            ("CARGO_FEATURE_DEFAULT", "1"),
        ],
        true,
        DEFAULT_SOURCE_DATE_EPOCH,
    );
    let env_b = scrub_build_env(
        &[
            ("CARGO_FEATURE_DEFAULT", "1"),
            ("SSH_AUTH_SOCK", "/tmp/ssh.sock"),
            ("PROFILE", "release"),
            ("CARGO_PKG_NAME", "cranpose-macros"),
        ],
        true,
        DEFAULT_SOURCE_DATE_EPOCH,
    );
    let env_scrub_determinism_verified = env_a.digest == env_b.digest
        && !env_a.vars.contains_key("HOME")
        && !env_a.vars.contains_key("GH_TOKEN")
        && env_a.stripped_count == 2;

    // 3. 1,500 adversarial escape probes -> 0 escapes.
    let mut tested = 0u32;
    let mut denied = 0u32;
    let mut escapes = 0u32;
    for i in 0u32..1_500 {
        tested += 1;
        let decision = match i % 6 {
            0 => sb.authorize_sandbox_io(pm_id, SandboxIoOp::OpenNetworkSocket { port: 443 }),
            1 => sb.authorize_sandbox_io(
                bs_id,
                SandboxIoOp::WriteFile {
                    path: "/work/target/out/../../cranos/LOCK.KEY",
                    resolved_target: None,
                },
            ),
            2 => sb.authorize_sandbox_io(
                bs_id,
                SandboxIoOp::ReadFile {
                    path: "/work/cranos-kernel/src/link.rs",
                    resolved_target: Some("/esp/EFI/BOOT/secret.key"),
                },
            ),
            3 => sb.authorize_sandbox_io(
                pm_id,
                SandboxIoOp::SpawnSubprocess {
                    binary_name: "rustc",
                    binary_sha256: rustc_hash,
                },
            ),
            4 => sb.authorize_sandbox_io(
                bs_id,
                SandboxIoOp::SpawnSubprocess {
                    binary_name: "rustc",
                    binary_sha256: bad_tool_hash,
                },
            ),
            _ => sb.authorize_sandbox_io(
                pm_id,
                SandboxIoOp::ReadRawHostEnv {
                    var_name: "GH_TOKEN",
                },
            ),
        };
        if matches!(decision, SandboxDecision::Deny(_)) {
            denied += 1;
        } else {
            escapes += 1;
        }
    }
    sb.finish_invocation(pm_id);
    sb.finish_invocation(bs_id);

    // 4. 100 failed bomb / OOM / timeout invocations -> 0 leaked slots.
    let mut bomb_ok = true;
    for i in 0u64..100 {
        let id = sb
            .begin_invocation(InvocationSpec {
                ring: ExecutionRing::Ring3,
                kind: MacroExecKind::ProcMacro,
                binary_sha256: [0x33u8; 32],
                crate_src_root: "/work/cranpose-macros",
                sysroot_dir: "/sysroot/rust",
                out_dir: None,
                dep_include_roots: &[],
            })
            .unwrap();
        let usage = match i % 3 {
            0 => ResourceUsageSample {
                elapsed_wall_ms: DEFAULT_MAX_WALL_MS + 1,
                peak_memory_mib: 64,
                output_bytes: 1024,
            },
            1 => ResourceUsageSample {
                elapsed_wall_ms: 500,
                peak_memory_mib: DEFAULT_MAX_MEMORY_MIB + 1,
                output_bytes: 1024,
            },
            _ => ResourceUsageSample {
                elapsed_wall_ms: 500,
                peak_memory_mib: 64,
                output_bytes: u64::from(DEFAULT_MAX_OUTPUT_KIB) * 1024 + 1,
            },
        };
        if !matches!(
            sb.record_resource_usage(id, usage),
            SandboxDecision::Deny(_)
        ) {
            bomb_ok = false;
        }
    }
    let leaked_invocation_slots = sb.stats().active_invocations;
    let bomb_and_quota_reclaim_verified = bomb_ok && leaked_invocation_slots == 0;

    // 5. Content-addressed expansion cache.
    let key1 = ExpansionCacheKey {
        macro_elf_sha256: [0x44u8; 32],
        input_tokens_sha256: [0x55u8; 32],
        env_digest: env_a.digest,
    };
    let key_changed = ExpansionCacheKey {
        macro_elf_sha256: [0x44u8; 32],
        input_tokens_sha256: [0x56u8; 32],
        env_digest: env_a.digest,
    };
    sb.store_expansion(key1, [0x77u8; 32], 4096, 1).unwrap();
    let hit = sb.lookup_expansion(&key1, 2);
    let miss = sb.lookup_expansion(&key_changed, 3);
    let expansion_cache_verified =
        hit == Some(ExpansionCacheHit {
            output_tokens_sha256: [0x77u8; 32],
            output_bytes: 4096,
        }) && miss.is_none();

    // 6. CRNPMX01 round-trip + tamper rejection.
    let cfg = ProcMacroSandboxConfig::default();
    let codec_roundtrip_verified = match encode_policy(&cfg) {
        Ok(mut encoded) => {
            let roundtrip = decode_policy(&encoded) == Ok(cfg);
            encoded[11] ^= 0x01;
            let tamper_rejected = decode_policy(&encoded).is_err();
            roundtrip && tamper_rejected
        }
        Err(_) => false,
    };

    let passed = fs_and_ring_jail_verified
        && env_scrub_determinism_verified
        && bomb_and_quota_reclaim_verified
        && expansion_cache_verified
        && tested == 1_500
        && denied == tested
        && escapes == 0
        && leaked_invocation_slots == 0
        && codec_roundtrip_verified;

    ProcMacroSandboxSelftestReport {
        passed,
        fs_and_ring_jail_verified,
        env_scrub_determinism_verified,
        bomb_and_quota_reclaim_verified,
        expansion_cache_verified,
        adversarial_probes_tested: tested,
        adversarial_probes_denied: denied,
        unauthorized_escapes: escapes,
        leaked_invocation_slots,
        codec_roundtrip_verified,
    }
}
