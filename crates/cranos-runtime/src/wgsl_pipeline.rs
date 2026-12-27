#![forbid(unsafe_code)]
//! Host-testable live `WGSL -> SPIR-V` request validation, capability policy enforcement,
//! structural SPIR-V inspection, HTTP 422 JSON error formatting, and surface-scoped session
//! shader binding.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero raw pointer arithmetic or unverified
//! shortcuts so identical enforcement runs inside `cranos-kernel` and host integration tests.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::shader_handles::{
    CRNP_MAGIC, CrnpStageKey, CrnvBlob, OpaqueShaderHandle, ShaderHandleAttribution,
    ShaderHandleRegistry, ShaderPackId, ShaderPackScope, ShaderRegistryError, ShaderSourceKind,
    SurfaceId, SurfaceScope, fnv1a64, is_supported_sm, parse_crnv,
};

const FNV1A_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01B3;

/// Maximum WGSL source byte length accepted by live compilation (`64 KiB`).
pub const MAX_WGSL_SOURCE_BYTES: usize = 64 * 1024;
/// Maximum HTTP JSON envelope byte length accepted for wrapped JSON compile requests.
pub const MAX_JSON_REQUEST_BYTES: usize = 256 * 1024;
/// Maximum WGSL entry-point identifier byte length.
pub const MAX_ENTRY_POINT_LEN: usize = 128;
/// Minimum valid SPIR-V binary length in bytes (5-word header).
pub const MIN_SPIRV_BYTES: usize = 20;
/// Maximum accepted SPIR-V binary length in bytes (`4 MiB`).
pub const MAX_SPIRV_BYTES: usize = 4 * 1024 * 1024;
/// Little-endian SPIR-V magic word (`0x07230203`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;
/// SPIR-V `OpEntryPoint` opcode.
pub const SPIRV_OP_ENTRY_POINT: u16 = 15;
/// SPIR-V `OpCapability` opcode.
pub const SPIRV_OP_CAPABILITY: u16 = 17;
/// SPIR-V `ExecutionModel::Vertex`.
pub const SPIRV_EXECUTION_MODEL_VERTEX: u32 = 0;
/// SPIR-V `ExecutionModel::Fragment`.
pub const SPIRV_EXECUTION_MODEL_FRAGMENT: u32 = 4;
/// SPIR-V `ExecutionModel::GLCompute`.
pub const SPIRV_EXECUTION_MODEL_GL_COMPUTE: u32 = 5;

const SPIRV_CAP_ADDRESSES: u32 = 4;
const SPIRV_CAP_LINKAGE: u32 = 5;
const SPIRV_CAP_KERNEL: u32 = 6;
const SPIRV_CAP_FLOAT64: u32 = 10;
const SPIRV_CAP_INT64: u32 = 11;
const SPIRV_CAP_INT64_ATOMICS: u32 = 12;
const SPIRV_CAP_GROUP_NON_UNIFORM_MIN: u32 = 61;
const SPIRV_CAP_GROUP_NON_UNIFORM_MAX: u32 = 69;
const SPIRV_CAP_ATOMIC_STORAGE_OPS: u32 = 4445;
const SPIRV_CAP_RAY_QUERY_KHR: u32 = 4472;
const SPIRV_CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

/// Validated programmable shader pipeline stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

impl ShaderStage {
    /// Parses a stage identifier (`vs`/`vert`/`vertex`, `fs`/`frag`/`fragment`, `cs`/`comp`/`compute`).
    pub fn parse(raw: &str) -> Result<Self, WgslPipelineError> {
        match raw.trim() {
            "vs" | "vert" | "vertex" => Ok(Self::Vertex),
            "fs" | "frag" | "fragment" => Ok(Self::Fragment),
            "cs" | "comp" | "compute" => Ok(Self::Compute),
            _ => Err(WgslPipelineError::InvalidStage(String::from(raw))),
        }
    }

    /// Returns the short stage flag consumed by `scripts/cranos_nak_compile.c --stage`.
    pub const fn nak_arg(self) -> &'static str {
        match self {
            Self::Vertex => "vs",
            Self::Fragment => "fs",
            Self::Compute => "cs",
        }
    }

    /// Returns the canonical WGSL/API stage name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        }
    }

    /// Returns the corresponding SPIR-V `ExecutionModel` discriminant.
    pub const fn spirv_execution_model(self) -> u32 {
        match self {
            Self::Vertex => SPIRV_EXECUTION_MODEL_VERTEX,
            Self::Fragment => SPIRV_EXECUTION_MODEL_FRAGMENT,
            Self::Compute => SPIRV_EXECUTION_MODEL_GL_COMPUTE,
        }
    }
}

/// Capability and feature policy applied to session shader compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ShaderCompilePolicy {
    /// General Turing graphics/compute session policy (still enforces syntax, validation,
    /// bounds, entry point match, and forbids non-shader/ray/host capabilities).
    #[default]
    Standard,
    /// Restricted backdrop/session graphics policy: forbids compute shaders, storage
    /// writes, atomic types/operations, 64-bit scalar types, subgroups, and ray queries.
    Restricted,
}

impl ShaderCompilePolicy {
    /// Parses an optional policy string (`"standard"`/`"default"` or `"restricted"`/`"backdrop"`).
    pub fn parse(raw: Option<&str>) -> Result<Self, WgslPipelineError> {
        match raw {
            None => Ok(Self::Standard),
            Some(s) => match s.trim() {
                "standard" | "default" => Ok(Self::Standard),
                "restricted" | "backdrop" => Ok(Self::Restricted),
                other => Err(WgslPipelineError::InvalidPolicy(String::from(other))),
            },
        }
    }

    /// Returns the canonical policy name for structured responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Restricted => "restricted",
        }
    }

    /// Returns `true` when `stage` is permitted under this policy.
    pub const fn allows_stage(self, stage: ShaderStage) -> bool {
        match self {
            Self::Standard => true,
            Self::Restricted => matches!(stage, ShaderStage::Vertex | ShaderStage::Fragment),
        }
    }

    /// Returns `true` when storage buffer/image writes are permitted.
    pub const fn allows_storage_writes(self) -> bool {
        matches!(self, Self::Standard)
    }

    /// Returns `true` when atomic types or atomic operations are permitted.
    pub const fn allows_atomics(self) -> bool {
        matches!(self, Self::Standard)
    }

    /// Returns `true` when subgroup operations are permitted.
    pub const fn allows_subgroups(self) -> bool {
        matches!(self, Self::Standard)
    }

    /// Returns `true` when 64-bit integer or float types are permitted.
    pub const fn allows_64bit_types(self) -> bool {
        matches!(self, Self::Standard)
    }
}

/// Unvalidated live WGSL compilation request parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WgslCompileRequest<'a> {
    pub surface_id: u64,
    pub source: &'a str,
    pub stage: &'a str,
    pub entry: &'a str,
    pub requested_sm: Option<u32>,
    pub policy: ShaderCompilePolicy,
}

/// Validated, bounded live WGSL request ready for IR parsing, SPIR-V emission, and binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedWgslRequest<'a> {
    pub owner: SurfaceId,
    pub source: &'a str,
    pub wgsl_hash: u64,
    pub stage: ShaderStage,
    pub entry: &'a str,
    pub target_sm: u32,
    pub policy: ShaderCompilePolicy,
}

/// Structural metadata extracted from a validated SPIR-V binary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvModuleInfo {
    pub version_major: u8,
    pub version_minor: u8,
    pub word_count: usize,
    pub bound: u32,
    pub entry_point_count: usize,
}

/// Parsed HTTP input parameters extracted from `/gpu/compile_wgsl`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedWgslHttpInput {
    pub surface_id: u64,
    pub wgsl: String,
    pub stage: String,
    pub entry: String,
    pub sm: Option<u32>,
    pub policy: ShaderCompilePolicy,
}

/// Result metadata for a surface-bound compiled session shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionShaderBinding {
    pub pack_id: ShaderPackId,
    pub handle: OpaqueShaderHandle,
    pub owner: SurfaceId,
    pub wgsl_hash: u64,
    pub naga_hash: Option<u64>,
    pub compiler_id: u64,
    pub target_sm: u32,
    pub crnv_bytes: usize,
}

/// Fail-closed validation, translation, capability policy, or binding error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgslPipelineError {
    SurfaceIdRequired,
    EmptyWgslSource,
    WgslSourceTooLarge {
        bytes: usize,
        max: usize,
    },
    WgslContainsNulByte,
    InvalidStage(String),
    InvalidEntryIdentifier(String),
    UnsupportedSm(u32),
    SmMismatch {
        expected: u32,
        got: u32,
    },
    InvalidPolicy(String),
    DisallowedStageForPolicy {
        stage: ShaderStage,
        policy: ShaderCompilePolicy,
    },
    WgslParseError(String),
    WgslValidationError(String),
    EntryPointNotFound {
        entry: String,
        stage: ShaderStage,
    },
    DisallowedCapability {
        policy: ShaderCompilePolicy,
        reason: String,
    },
    SpirvEmitError(String),
    InvalidSpirvLength {
        bytes: usize,
    },
    MisalignedSpirvBytes {
        bytes: usize,
    },
    SpirvTooLarge {
        bytes: usize,
        max: usize,
    },
    InvalidSpirvMagic(u32),
    UnsupportedSpirvVersion {
        major: u8,
        minor: u8,
    },
    InvalidSpirvBound,
    InvalidSpirvSchema(u32),
    MalformedSpirvInstruction {
        word_offset: usize,
    },
    SpirvMissingEntryPoint {
        entry: String,
        execution_model: u32,
    },
    InvalidRequest(String),
    BuilderCompilationFailed(String),
    Registry(ShaderRegistryError),
}

impl WgslPipelineError {
    /// Returns a stable machine-readable error code for HTTP 422 JSON payloads.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::SurfaceIdRequired => "surface_id_required",
            Self::EmptyWgslSource => "wgsl_empty",
            Self::WgslSourceTooLarge { .. } => "wgsl_too_large",
            Self::WgslContainsNulByte => "wgsl_nul_byte",
            Self::InvalidStage(_) => "invalid_stage",
            Self::InvalidEntryIdentifier(_) => "invalid_entry_point",
            Self::UnsupportedSm(_) => "unsupported_sm",
            Self::SmMismatch { .. } => "sm_mismatch",
            Self::InvalidPolicy(_) => "invalid_policy",
            Self::DisallowedStageForPolicy { .. } => "disallowed_stage_for_policy",
            Self::WgslParseError(_) => "wgsl_parse_error",
            Self::WgslValidationError(_) => "wgsl_validation_error",
            Self::EntryPointNotFound { .. } => "entry_point_not_found",
            Self::DisallowedCapability { .. } => "disallowed_capability",
            Self::SpirvEmitError(_) => "spirv_emit_error",
            Self::InvalidSpirvLength { .. } => "spirv_invalid_length",
            Self::MisalignedSpirvBytes { .. } => "spirv_misaligned",
            Self::SpirvTooLarge { .. } => "spirv_too_large",
            Self::InvalidSpirvMagic(_) => "spirv_invalid_magic",
            Self::UnsupportedSpirvVersion { .. } => "spirv_unsupported_version",
            Self::InvalidSpirvBound => "spirv_invalid_bound",
            Self::InvalidSpirvSchema(_) => "spirv_invalid_schema",
            Self::MalformedSpirvInstruction { .. } => "spirv_malformed_instruction",
            Self::SpirvMissingEntryPoint { .. } => "spirv_missing_entry_point",
            Self::InvalidRequest(_) => "invalid_request",
            Self::BuilderCompilationFailed(_) => "builder_compilation_failed",
            Self::Registry(_) => "shader_registry_error",
        }
    }

    /// Returns the HTTP status line for pipeline validation/translation failures.
    pub const fn http_status(&self) -> &'static str {
        "422 Unprocessable Entity"
    }

    /// Formats this failure as a structured HTTP `422 Unprocessable Entity` JSON response body.
    pub fn to_http_422_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.code().len());
        self.write_http_422_json_into(&mut out);
        out
    }

    /// Formats this failure as a structured HTTP `422 Unprocessable Entity` JSON response body
    /// into `out`, reusing its capacity with zero heap allocations in steady state.
    pub fn write_http_422_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"ok\":false,\"code\":\"");
        out.push_str(self.code());
        out.push_str("\",\"error\":\"");
        if let Some(static_msg) = self.static_message() {
            out.push_str(static_msg);
        } else {
            let _ = fmt::write(&mut JsonEscapeWriter(out), format_args!("{self}"));
        }
        out.push_str("\"}\n");
    }

    const fn static_message(&self) -> Option<&'static str> {
        match self {
            Self::SurfaceIdRequired => {
                Some("session shader compilation requires a non-zero surface_id")
            }
            Self::EmptyWgslSource => Some("WGSL source cannot be empty"),
            Self::WgslContainsNulByte => Some("WGSL source must not contain NUL bytes"),
            Self::InvalidSpirvBound => Some("invalid SPIR-V ID bound 0"),
            _ => None,
        }
    }
}

impl From<ShaderRegistryError> for WgslPipelineError {
    fn from(err: ShaderRegistryError) -> Self {
        Self::Registry(err)
    }
}

impl fmt::Display for WgslPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SurfaceIdRequired => {
                f.write_str("session shader compilation requires a non-zero surface_id")
            }
            Self::EmptyWgslSource => f.write_str("WGSL source cannot be empty"),
            Self::WgslSourceTooLarge { bytes, max } => {
                write!(
                    f,
                    "WGSL source size {bytes} bytes exceeds cap of {max} bytes"
                )
            }
            Self::WgslContainsNulByte => f.write_str("WGSL source must not contain NUL bytes"),
            Self::InvalidStage(raw) => {
                write!(
                    f,
                    "stage '{raw}' must be one of vs/vertex, fs/fragment, cs/compute"
                )
            }
            Self::InvalidEntryIdentifier(raw) => {
                write!(
                    f,
                    "entry '{raw}' must be a valid non-empty ASCII identifier"
                )
            }
            Self::UnsupportedSm(sm) => write!(f, "unsupported NVIDIA SM target sm_{sm}"),
            Self::SmMismatch { expected, got } => {
                write!(
                    f,
                    "requested SM {got} does not match active GPU SM {expected}"
                )
            }
            Self::InvalidPolicy(raw) => {
                write!(
                    f,
                    "unknown shader policy '{raw}' (expected standard or restricted)"
                )
            }
            Self::DisallowedStageForPolicy { stage, policy } => write!(
                f,
                "shader stage '{}' is disallowed under '{}' policy",
                stage.as_str(),
                policy.as_str()
            ),
            Self::WgslParseError(msg) => write!(f, "WGSL parse error: {msg}"),
            Self::WgslValidationError(msg) => write!(f, "WGSL validation error: {msg}"),
            Self::EntryPointNotFound { entry, stage } => write!(
                f,
                "WGSL module does not define {} entry point '{entry}'",
                stage.as_str()
            ),
            Self::DisallowedCapability { policy, reason } => write!(
                f,
                "disallowed shader capability under '{}' policy: {reason}",
                policy.as_str()
            ),
            Self::SpirvEmitError(msg) => write!(f, "SPIR-V emission error: {msg}"),
            Self::InvalidSpirvLength { bytes } => {
                write!(
                    f,
                    "invalid SPIR-V byte length {bytes} (minimum {MIN_SPIRV_BYTES})"
                )
            }
            Self::MisalignedSpirvBytes { bytes } => {
                write!(f, "SPIR-V byte length {bytes} is not 4-byte word aligned")
            }
            Self::SpirvTooLarge { bytes, max } => {
                write!(f, "SPIR-V size {bytes} bytes exceeds cap of {max} bytes")
            }
            Self::InvalidSpirvMagic(magic) => {
                write!(
                    f,
                    "invalid SPIR-V magic header {magic:#010x} (expected {SPIRV_MAGIC:#010x})"
                )
            }
            Self::UnsupportedSpirvVersion { major, minor } => {
                write!(f, "unsupported SPIR-V version {major}.{minor}")
            }
            Self::InvalidSpirvBound => f.write_str("invalid SPIR-V ID bound 0"),
            Self::InvalidSpirvSchema(schema) => {
                write!(f, "invalid non-zero SPIR-V instruction schema {schema}")
            }
            Self::MalformedSpirvInstruction { word_offset } => {
                write!(
                    f,
                    "malformed SPIR-V instruction at word offset {word_offset}"
                )
            }
            Self::SpirvMissingEntryPoint {
                entry,
                execution_model,
            } => write!(
                f,
                "SPIR-V module missing OpEntryPoint '{entry}' for execution model {execution_model}"
            ),
            Self::InvalidRequest(msg) => write!(f, "invalid WGSL compile request: {msg}"),
            Self::BuilderCompilationFailed(msg) => {
                write!(f, "NAK builder compilation failed: {msg}")
            }
            Self::Registry(err) => write!(f, "{err}"),
        }
    }
}

/// Validates that `entry` is a non-empty ASCII WGSL identifier within [`MAX_ENTRY_POINT_LEN`].
pub fn validate_entry_identifier(entry: &str) -> Result<(), WgslPipelineError> {
    let bytes = entry.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_ENTRY_POINT_LEN {
        return Err(WgslPipelineError::InvalidEntryIdentifier(String::from(
            entry,
        )));
    }
    let first = bytes[0];
    let valid_first = first.is_ascii_alphabetic() || first == b'_';
    let valid_rest = bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid_first || !valid_rest || entry == "_" {
        return Err(WgslPipelineError::InvalidEntryIdentifier(String::from(
            entry,
        )));
    }
    Ok(())
}

/// Enforces size cap, non-emptiness, and NUL absence on `source` and returns its WGSL digest.
pub fn validate_wgsl_source(source: &str) -> Result<u64, WgslPipelineError> {
    if source.len() > MAX_WGSL_SOURCE_BYTES {
        return Err(WgslPipelineError::WgslSourceTooLarge {
            bytes: source.len(),
            max: MAX_WGSL_SOURCE_BYTES,
        });
    }
    if source.trim().is_empty() {
        return Err(WgslPipelineError::EmptyWgslSource);
    }
    let mut hash = FNV1A_OFFSET_BASIS;
    for &b in source.as_bytes() {
        if b == 0 {
            return Err(WgslPipelineError::WgslContainsNulByte);
        }
        hash ^= b as u64;
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    Ok(hash)
}

/// Resolves and verifies the target NVIDIA SM generation against an optional active GPU SM.
pub fn resolve_target_sm(
    requested_sm: Option<u32>,
    active_sm: Option<u32>,
) -> Result<u32, WgslPipelineError> {
    let target_sm = requested_sm.or(active_sm).unwrap_or(75);
    if !is_supported_sm(target_sm) {
        return Err(WgslPipelineError::UnsupportedSm(target_sm));
    }
    if let Some(gpu_sm) = active_sm
        && target_sm != gpu_sm
    {
        return Err(WgslPipelineError::SmMismatch {
            expected: gpu_sm,
            got: target_sm,
        });
    }
    Ok(target_sm)
}

/// Validates a live WGSL compilation request fail-closed before parsing or builder execution.
pub fn validate_wgsl_request<'a>(
    req: WgslCompileRequest<'a>,
    active_sm: Option<u32>,
) -> Result<ValidatedWgslRequest<'a>, WgslPipelineError> {
    let owner = SurfaceId::new(req.surface_id).ok_or(WgslPipelineError::SurfaceIdRequired)?;
    let wgsl_hash = validate_wgsl_source(req.source)?;
    let stage = ShaderStage::parse(req.stage)?;
    if !req.policy.allows_stage(stage) {
        return Err(WgslPipelineError::DisallowedStageForPolicy {
            stage,
            policy: req.policy,
        });
    }
    validate_entry_identifier(req.entry)?;
    let target_sm = resolve_target_sm(req.requested_sm, active_sm)?;
    Ok(ValidatedWgslRequest {
        owner,
        source: req.source,
        wgsl_hash,
        stage,
        entry: req.entry,
        target_sm,
        policy: req.policy,
    })
}

fn check_spirv_capability(cap: u32, policy: ShaderCompilePolicy) -> Result<(), WgslPipelineError> {
    match cap {
        SPIRV_CAP_ADDRESSES => Err(WgslPipelineError::DisallowedCapability {
            policy,
            reason: String::from("SPIR-V Addresses capability is disallowed"),
        }),
        SPIRV_CAP_LINKAGE => Err(WgslPipelineError::DisallowedCapability {
            policy,
            reason: String::from("SPIR-V Linkage capability is disallowed"),
        }),
        SPIRV_CAP_KERNEL => Err(WgslPipelineError::DisallowedCapability {
            policy,
            reason: String::from("SPIR-V Kernel execution capability is disallowed"),
        }),
        SPIRV_CAP_RAY_QUERY_KHR => Err(WgslPipelineError::DisallowedCapability {
            policy,
            reason: String::from("SPIR-V RayQueryKHR capability is disallowed"),
        }),
        SPIRV_CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES => {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from("SPIR-V PhysicalStorageBufferAddresses is disallowed"),
            })
        }
        SPIRV_CAP_FLOAT64 | SPIRV_CAP_INT64 if !policy.allows_64bit_types() => {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from(
                    "64-bit SPIR-V numeric types disallowed under restricted policy",
                ),
            })
        }
        SPIRV_CAP_INT64_ATOMICS | SPIRV_CAP_ATOMIC_STORAGE_OPS if !policy.allows_atomics() => {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from(
                    "SPIR-V atomic capabilities disallowed under restricted policy",
                ),
            })
        }
        c if (SPIRV_CAP_GROUP_NON_UNIFORM_MIN..=SPIRV_CAP_GROUP_NON_UNIFORM_MAX).contains(&c)
            && !policy.allows_subgroups() =>
        {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from(
                    "SPIR-V subgroup operations disallowed under restricted policy",
                ),
            })
        }
        _ => Ok(()),
    }
}

#[inline]
fn decode_spirv_entry_name(raw: &[u8]) -> Option<&str> {
    let nul_pos = raw.iter().position(|&b| b == 0)?;
    core::str::from_utf8(&raw[..nul_pos]).ok()
}

/// Validates SPIR-V binary framing, magic, version, bounds, disallowed capabilities, and
/// optional expected stage/entry point declaration before dispatching to Mesa NAK.
pub fn validate_spirv_binary(
    spirv: &[u8],
    expected_stage: Option<ShaderStage>,
    expected_entry: Option<&str>,
    policy: ShaderCompilePolicy,
) -> Result<SpirvModuleInfo, WgslPipelineError> {
    if !spirv.len().is_multiple_of(4) {
        return Err(WgslPipelineError::MisalignedSpirvBytes { bytes: spirv.len() });
    }
    if spirv.len() < MIN_SPIRV_BYTES {
        return Err(WgslPipelineError::InvalidSpirvLength { bytes: spirv.len() });
    }
    if spirv.len() > MAX_SPIRV_BYTES {
        return Err(WgslPipelineError::SpirvTooLarge {
            bytes: spirv.len(),
            max: MAX_SPIRV_BYTES,
        });
    }

    let (words, _) = spirv.as_chunks::<4>();
    let magic = u32::from_le_bytes(words[0]);
    if magic != SPIRV_MAGIC {
        return Err(WgslPipelineError::InvalidSpirvMagic(magic));
    }

    let version = u32::from_le_bytes(words[1]);
    let version_major = ((version >> 16) & 0xFF) as u8;
    let version_minor = ((version >> 8) & 0xFF) as u8;
    if (version & 0xFF00_00FF) != 0 || version_major != 1 || version_minor > 6 {
        return Err(WgslPipelineError::UnsupportedSpirvVersion {
            major: version_major,
            minor: version_minor,
        });
    }

    let bound = u32::from_le_bytes(words[3]);
    if bound == 0 {
        return Err(WgslPipelineError::InvalidSpirvBound);
    }

    let schema = u32::from_le_bytes(words[4]);
    if schema != 0 {
        return Err(WgslPipelineError::InvalidSpirvSchema(schema));
    }

    let word_count = words.len();
    let mut idx = 5usize;
    let mut entry_point_count = 0usize;
    let mut matched_expected = expected_stage.is_none() && expected_entry.is_none();
    let expected_model = expected_stage.map(ShaderStage::spirv_execution_model);

    while idx < word_count {
        let word0 = u32::from_le_bytes(words[idx]);
        let op = (word0 & 0xFFFF) as u16;
        let wc = (word0 >> 16) as usize;
        if wc == 0 || wc > word_count - idx {
            return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
        }

        if op == SPIRV_OP_CAPABILITY {
            if wc < 2 {
                return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
            }
            let cap = u32::from_le_bytes(words[idx + 1]);
            check_spirv_capability(cap, policy)?;
        } else if op == SPIRV_OP_ENTRY_POINT {
            if wc < 4 {
                return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
            }
            let exec_model = u32::from_le_bytes(words[idx + 1]);
            let fn_id = u32::from_le_bytes(words[idx + 2]);
            if fn_id == 0 || fn_id >= bound {
                return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
            }
            let name = decode_spirv_entry_name(&spirv[(idx + 3) * 4..(idx + wc) * 4])
                .ok_or(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx })?;
            entry_point_count += 1;

            if !matched_expected
                && expected_model.is_none_or(|model| exec_model == model)
                && expected_entry.is_none_or(|entry| name == entry)
            {
                matched_expected = true;
            }
        }

        idx += wc;
    }

    if !matched_expected {
        return Err(WgslPipelineError::SpirvMissingEntryPoint {
            entry: String::from(expected_entry.unwrap_or("")),
            execution_model: expected_model.unwrap_or(u32::MAX),
        });
    }

    Ok(SpirvModuleInfo {
        version_major,
        version_minor,
        word_count,
        bound,
        entry_point_count,
    })
}

fn encode_crnp_v2_pack_into(
    sm: u32,
    compiler_id: u64,
    entries: &[(CrnpStageKey, &[u8])],
    out: &mut Vec<u8>,
) {
    let header_size = 24 + entries.len() * 32;
    let mut payload_len = 0usize;
    for &(_, blob) in entries {
        payload_len = (payload_len + 3) & !3;
        payload_len += blob.len();
    }
    out.clear();
    out.reserve(header_size + payload_len);
    for w in [CRNP_MAGIC, 2u32, sm, entries.len() as u32] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&compiler_id.to_le_bytes());
    let mut cursor = header_size;
    for &(key, blob) in entries {
        cursor = (cursor + 3) & !3;
        out.extend_from_slice(&key.source_hash.to_le_bytes());
        out.extend_from_slice(&key.overrides_hash.to_le_bytes());
        out.extend_from_slice(&key.entry_hash.to_le_bytes());
        out.extend_from_slice(&(cursor as u32).to_le_bytes());
        out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        cursor += blob.len();
    }
    for &(_, blob) in entries {
        let pad = (4 - (out.len() & 3)) & 3;
        if pad > 0 {
            out.extend_from_slice(&[0u8; 3][..pad]);
        }
        out.extend_from_slice(blob);
    }
}

/// Registers a compiled `CRNV` stage into `ShaderPackScope::Session` owned by `req.owner`,
/// encoding the `CRNP v2` pack into caller-owned `pack_scratch` to eliminate per-call pack
/// buffer allocations.
pub fn bind_session_shader_into<P, F>(
    registry: &mut ShaderHandleRegistry<P>,
    req: &ValidatedWgslRequest<'_>,
    naga_hash: Option<u64>,
    crnv: &[u8],
    pack_scratch: &mut Vec<u8>,
    mut build_payload: F,
) -> Result<(SessionShaderBinding, Vec<(ShaderHandleAttribution, P)>), WgslPipelineError>
where
    F: FnMut(&CrnvBlob<'_>) -> Result<P, WgslPipelineError>,
{
    let blob = parse_crnv(crnv).ok_or(ShaderRegistryError::InvalidCrnvBlob)?;
    if blob.sm != req.target_sm {
        return Err(WgslPipelineError::Registry(
            ShaderRegistryError::CrnvSmMismatch {
                expected: req.target_sm,
                got: blob.sm,
            },
        ));
    }
    let entry_hash = fnv1a64(req.entry.as_bytes());
    let primary_key = CrnpStageKey {
        source_hash: req.wgsl_hash,
        overrides_hash: 0,
        entry_hash,
    };
    let mut entries_buf = [(primary_key, crnv); 2];
    let mut entries_len = 1usize;
    if let Some(nh) = naga_hash
        && nh != req.wgsl_hash
    {
        entries_buf[1] = (
            CrnpStageKey {
                source_hash: nh,
                overrides_hash: 0,
                entry_hash,
            },
            crnv,
        );
        entries_len = 2;
    }
    let compiler_id = registry.expected_compiler_id();
    encode_crnp_v2_pack_into(
        req.target_sm,
        compiler_id,
        &entries_buf[..entries_len],
        pack_scratch,
    );
    let (pack_id, _, reclaimed) = registry.register_pack(
        ShaderPackScope::Session,
        SurfaceScope::Surface(req.owner),
        pack_scratch,
    )?;
    let handle = match registry.resolve_and_mint(
        SurfaceScope::Surface(req.owner),
        ShaderSourceKind::Wgsl,
        req.wgsl_hash,
        &[],
        req.entry,
        req.entry,
        req.target_sm,
        &mut build_payload,
    ) {
        Ok((handle, _cached)) => handle,
        Err(crate::shader_handles::ResolveStageError::Registry(err)) => {
            return Err(WgslPipelineError::Registry(err));
        }
        Err(crate::shader_handles::ResolveStageError::Backend(err)) => {
            return Err(err);
        }
    };
    Ok((
        SessionShaderBinding {
            pack_id,
            handle,
            owner: req.owner,
            wgsl_hash: req.wgsl_hash,
            naga_hash,
            compiler_id,
            target_sm: req.target_sm,
            crnv_bytes: crnv.len(),
        },
        reclaimed,
    ))
}

/// Registers a compiled `CRNV` stage into `ShaderPackScope::Session` owned by `req.owner`,
/// indexing both the WGSL source digest and optional Naga IR structural digest under the active
/// pinned `compiler_id`, and immediately mints a surface-scoped opaque handle.
pub fn bind_session_shader<P, F>(
    registry: &mut ShaderHandleRegistry<P>,
    req: &ValidatedWgslRequest<'_>,
    naga_hash: Option<u64>,
    crnv: &[u8],
    build_payload: F,
) -> Result<(SessionShaderBinding, Vec<(ShaderHandleAttribution, P)>), WgslPipelineError>
where
    F: FnMut(&CrnvBlob<'_>) -> Result<P, WgslPipelineError>,
{
    let mut pack_scratch = Vec::new();
    bind_session_shader_into(
        registry,
        req,
        naga_hash,
        crnv,
        &mut pack_scratch,
        build_payload,
    )
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn url_decode_bytes_to_slice<'a>(raw: &'a str, scratch: &'a mut [u8; 256]) -> Option<&'a str> {
    let b = raw.as_bytes();
    if !b.iter().any(|&c| c == b'%' || c == b'+') {
        return Some(raw);
    }
    if b.len() > scratch.len() {
        return None;
    }
    let mut out_len = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(b[i + 1]), hex_nibble(b[i + 2]))
        {
            scratch[out_len] = (hi << 4) | lo;
            out_len += 1;
            i += 3;
            continue;
        }
        scratch[out_len] = if b[i] == b'+' { b' ' } else { b[i] };
        out_len += 1;
        i += 1;
    }
    core::str::from_utf8(&scratch[..out_len]).ok()
}

fn url_decode_into(raw: &str, out: &mut String) {
    out.clear();
    let b = raw.as_bytes();
    if !b.iter().any(|&c| c == b'%' || c == b'+') {
        out.push_str(raw);
        return;
    }
    let mut stack = [0u8; 256];
    if let Some(decoded) = url_decode_bytes_to_slice(raw, &mut stack) {
        out.push_str(decoded);
        return;
    }
    let mut buf = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(b[i + 1]), hex_nibble(b[i + 2]))
        {
            buf.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        buf.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    out.push_str(&String::from_utf8_lossy(&buf));
}

#[derive(Default)]
struct QueryParams<'a> {
    surface_id: Option<&'a str>,
    stage: Option<&'a str>,
    entry: Option<&'a str>,
    sm: Option<&'a str>,
    policy: Option<&'a str>,
}

fn parse_query_params(path_or_query: &str) -> QueryParams<'_> {
    let mut params = QueryParams::default();
    let query = match path_or_query.split_once('?') {
        Some((_, q)) => q,
        None => path_or_query,
    };
    if query.is_empty() || query.starts_with('/') {
        return params;
    }
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        match k {
            "surface_id" if params.surface_id.is_none() => params.surface_id = Some(v),
            "stage" if params.stage.is_none() => params.stage = Some(v),
            "entry" if params.entry.is_none() => params.entry = Some(v),
            "sm" if params.sm.is_none() => params.sm = Some(v),
            "policy" if params.policy.is_none() => params.policy = Some(v),
            _ => {}
        }
    }
    params
}

#[derive(Clone, Copy)]
enum JsonSpan {
    Str {
        start: usize,
        end: usize,
        has_escape: bool,
    },
    Prim {
        start: usize,
        end: usize,
    },
    Other,
}

#[derive(Default)]
struct ParsedJsonFields {
    surface_id: Option<JsonSpan>,
    stage: Option<JsonSpan>,
    entry: Option<JsonSpan>,
    sm: Option<JsonSpan>,
    policy: Option<JsonSpan>,
    wgsl: Option<JsonSpan>,
    source: Option<JsonSpan>,
}

fn parse_hex4(bytes: &[u8], start: usize) -> Option<u16> {
    let slice = bytes.get(start..start + 4)?;
    let d0 = hex_nibble(slice[0])? as u16;
    let d1 = hex_nibble(slice[1])? as u16;
    let d2 = hex_nibble(slice[2])? as u16;
    let d3 = hex_nibble(slice[3])? as u16;
    Some((d0 << 12) | (d1 << 8) | (d2 << 4) | d3)
}

#[inline]
const fn swar_has_zero(x: u64) -> u64 {
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

#[inline]
fn find_quote_or_backslash(bytes: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_le_bytes(c);
        let hit =
            swar_has_zero(w ^ 0x2222_2222_2222_2222) | swar_has_zero(w ^ 0x5C5C_5C5C_5C5C_5C5C);
        if hit != 0 {
            return Some(off + (hit.trailing_zeros() as usize >> 3));
        }
        off += 8;
    }
    for (idx, &b) in tail.iter().enumerate() {
        if b == b'"' || b == b'\\' {
            return Some(off + idx);
        }
    }
    None
}

#[inline]
fn find_backslash(bytes: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_le_bytes(c);
        let hit = swar_has_zero(w ^ 0x5C5C_5C5C_5C5C_5C5C);
        if hit != 0 {
            return Some(off + (hit.trailing_zeros() as usize >> 3));
        }
        off += 8;
    }
    for (idx, &b) in tail.iter().enumerate() {
        if b == b'\\' {
            return Some(off + idx);
        }
    }
    None
}

#[inline]
fn find_json_escape_needed(bytes: &[u8]) -> Option<usize> {
    let mut off = 0usize;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for &c in chunks {
        let w = u64::from_le_bytes(c);
        let hit = swar_has_zero(w & 0xE0E0_E0E0_E0E0_E0E0)
            | swar_has_zero(w ^ 0x2222_2222_2222_2222)
            | swar_has_zero(w ^ 0x5C5C_5C5C_5C5C_5C5C);
        if hit != 0 {
            return Some(off + (hit.trailing_zeros() as usize >> 3));
        }
        off += 8;
    }
    for (idx, &b) in tail.iter().enumerate() {
        if b == b'"' || b == b'\\' || b < 0x20 {
            return Some(off + idx);
        }
    }
    None
}

fn scan_json_string_span(
    bytes: &[u8],
    quote_pos: usize,
) -> Result<(usize, usize, bool, usize), WgslPipelineError> {
    if bytes.get(quote_pos) != Some(&b'"') {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "expected opening quote in JSON string",
        )));
    }
    let start = quote_pos + 1;
    let mut i = start;
    let mut has_escape = false;
    while i < bytes.len() {
        let Some(rel) = find_quote_or_backslash(&bytes[i..]) else {
            break;
        };
        let pos = i + rel;
        if bytes[pos] == b'"' {
            return Ok((start, pos, has_escape, pos + 1));
        }
        has_escape = true;
        if pos + 1 >= bytes.len() {
            return Err(WgslPipelineError::InvalidRequest(String::from(
                "unterminated JSON string literal",
            )));
        }
        i = pos + 2;
    }
    Err(WgslPipelineError::InvalidRequest(String::from(
        "unterminated JSON string or object",
    )))
}

fn decode_json_escape_seq(
    bytes: &[u8],
    esc_pos: usize,
) -> Result<(char, usize), WgslPipelineError> {
    if esc_pos + 1 >= bytes.len() {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "unterminated JSON string literal",
        )));
    }
    match bytes[esc_pos + 1] {
        b'n' => Ok(('\n', 2)),
        b'r' => Ok(('\r', 2)),
        b't' => Ok(('\t', 2)),
        b'b' => Ok(('\x08', 2)),
        b'f' => Ok(('\x0c', 2)),
        b'"' => Ok(('"', 2)),
        b'\\' => Ok(('\\', 2)),
        b'/' => Ok(('/', 2)),
        b'u' => {
            let high = parse_hex4(bytes, esc_pos + 2).ok_or_else(|| {
                WgslPipelineError::InvalidRequest(String::from("invalid \\uXXXX escape"))
            })?;
            let mut consumed = 6usize;
            let scalar = if (0xD800..=0xDBFF).contains(&high) {
                if bytes.get(esc_pos + 6..esc_pos + 8) != Some(b"\\u") {
                    return Err(WgslPipelineError::InvalidRequest(String::from(
                        "unpaired UTF-16 high surrogate",
                    )));
                }
                let low = parse_hex4(bytes, esc_pos + 8).ok_or_else(|| {
                    WgslPipelineError::InvalidRequest(String::from("invalid low surrogate escape"))
                })?;
                if !(0xDC00..=0xDFFF).contains(&low) {
                    return Err(WgslPipelineError::InvalidRequest(String::from(
                        "invalid UTF-16 low surrogate range",
                    )));
                }
                consumed = 12;
                0x10000 + (((high as u32 - 0xD800) << 10) | (low as u32 - 0xDC00))
            } else {
                high as u32
            };
            let ch = char::from_u32(scalar).ok_or_else(|| {
                WgslPipelineError::InvalidRequest(String::from("invalid Unicode scalar"))
            })?;
            Ok((ch, consumed))
        }
        _ => Err(WgslPipelineError::InvalidRequest(String::from(
            "invalid JSON string escape",
        ))),
    }
}

fn decode_json_string_stack<'a>(
    s: &str,
    start: usize,
    end: usize,
    stack: &'a mut [u8; 128],
) -> Result<Option<&'a str>, WgslPipelineError> {
    let raw = &s[start..end];
    let bytes = raw.as_bytes();
    if bytes.len() > stack.len() {
        return Ok(None);
    }
    let mut out_len = 0usize;
    let mut chunk_start = 0usize;
    while chunk_start < bytes.len() {
        let Some(rel) = find_backslash(&bytes[chunk_start..]) else {
            let tail = &bytes[chunk_start..];
            stack[out_len..out_len + tail.len()].copy_from_slice(tail);
            out_len += tail.len();
            break;
        };
        let pos = chunk_start + rel;
        if pos > chunk_start {
            let span = &bytes[chunk_start..pos];
            stack[out_len..out_len + span.len()].copy_from_slice(span);
            out_len += span.len();
        }
        let (ch, step) = decode_json_escape_seq(bytes, pos)?;
        let mut utf8 = [0u8; 4];
        let enc = ch.encode_utf8(&mut utf8).as_bytes();
        if out_len + enc.len() > stack.len() {
            return Ok(None);
        }
        stack[out_len..out_len + enc.len()].copy_from_slice(enc);
        out_len += enc.len();
        chunk_start = pos + step;
    }
    Ok(core::str::from_utf8(&stack[..out_len]).ok())
}

fn decode_json_string_into(
    s: &str,
    start: usize,
    end: usize,
    has_escape: bool,
    out: &mut String,
) -> Result<(), WgslPipelineError> {
    out.clear();
    let raw = &s[start..end];
    if !has_escape {
        out.push_str(raw);
        return Ok(());
    }
    let bytes = raw.as_bytes();
    if out.capacity() < bytes.len() {
        out.reserve(bytes.len() - out.capacity());
    }
    let mut chunk_start = 0usize;
    while chunk_start < bytes.len() {
        let Some(rel) = find_backslash(&bytes[chunk_start..]) else {
            out.push_str(&raw[chunk_start..]);
            break;
        };
        let pos = chunk_start + rel;
        if chunk_start < pos {
            out.push_str(&raw[chunk_start..pos]);
        }
        let (ch, step) = decode_json_escape_seq(bytes, pos)?;
        out.push(ch);
        chunk_start = pos + step;
    }
    Ok(())
}

fn skip_json_nested(bytes: &[u8], start: usize) -> Result<usize, WgslPipelineError> {
    let open = bytes[start];
    let close = if open == b'{' { b'}' } else { b']' };
    let mut inner_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut j = start;
    while j < bytes.len() {
        let b = bytes[j];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            j += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else {
            if b == b'{' {
                brace_depth += 1;
            } else if b == b'}' {
                if brace_depth == 0 {
                    return Err(WgslPipelineError::InvalidRequest(String::from(
                        "malformed JSON object braces",
                    )));
                }
                brace_depth -= 1;
            }
            if b == open {
                inner_depth += 1;
            } else if b == close {
                inner_depth -= 1;
                if inner_depth == 0 {
                    if brace_depth != 0 {
                        return Err(WgslPipelineError::InvalidRequest(String::from(
                            "unterminated JSON string or object",
                        )));
                    }
                    return Ok(j + 1);
                }
            }
        }
        j += 1;
    }
    Err(WgslPipelineError::InvalidRequest(String::from(
        "unterminated JSON string or object",
    )))
}

fn parse_json_fields_single_pass(trimmed: &str) -> Result<ParsedJsonFields, WgslPipelineError> {
    let tbytes = trimmed.as_bytes();
    if !tbytes.starts_with(b"{") || !tbytes.ends_with(b"}") {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "JSON request body must be an object {...}",
        )));
    }
    let mut fields = ParsedJsonFields::default();
    let mut key_scratch = String::new();
    let mut i = 1usize;
    let mut closed = false;
    while i < tbytes.len() {
        while i < tbytes.len() && (tbytes[i].is_ascii_whitespace() || tbytes[i] == b',') {
            i += 1;
        }
        if i >= tbytes.len() {
            break;
        }
        if tbytes[i] == b'}' {
            closed = true;
            i += 1;
            if i != tbytes.len() {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "trailing characters after JSON object",
                )));
            }
            break;
        }
        if tbytes[i] != b'"' {
            return Err(WgslPipelineError::InvalidRequest(String::from(
                "expected quoted JSON object key",
            )));
        }
        let (k_start, k_end, k_esc, next_i) = scan_json_string_span(tbytes, i)?;
        let mut key_stack = [0u8; 128];
        let key_str: &str = if !k_esc {
            &trimmed[k_start..k_end]
        } else if let Some(s) = decode_json_string_stack(trimmed, k_start, k_end, &mut key_stack)? {
            s
        } else {
            decode_json_string_into(trimmed, k_start, k_end, true, &mut key_scratch)?;
            key_scratch.as_str()
        };
        i = next_i;
        while i < tbytes.len() && tbytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= tbytes.len() || tbytes[i] != b':' {
            return Err(WgslPipelineError::InvalidRequest(String::from(
                "expected ':' after JSON key",
            )));
        }
        i += 1;
        while i < tbytes.len() && tbytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= tbytes.len() {
            return Err(WgslPipelineError::InvalidRequest(String::from(
                "missing JSON field value",
            )));
        }
        let (val, end_i) = if tbytes[i] == b'"' {
            let (s, e, has_escape, next) = scan_json_string_span(tbytes, i)?;
            (
                JsonSpan::Str {
                    start: s,
                    end: e,
                    has_escape,
                },
                next,
            )
        } else if tbytes[i] == b'{' || tbytes[i] == b'[' {
            let next = skip_json_nested(tbytes, i)?;
            (JsonSpan::Other, next)
        } else {
            let start = i;
            while i < tbytes.len()
                && !matches!(tbytes[i], b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            (JsonSpan::Prim { start, end: i }, i)
        };
        match key_str {
            "surface_id" if fields.surface_id.is_none() => fields.surface_id = Some(val),
            "stage" if fields.stage.is_none() => fields.stage = Some(val),
            "entry" if fields.entry.is_none() => fields.entry = Some(val),
            "sm" if fields.sm.is_none() => fields.sm = Some(val),
            "policy" if fields.policy.is_none() => fields.policy = Some(val),
            "wgsl" if fields.wgsl.is_none() => fields.wgsl = Some(val),
            "source" if fields.source.is_none() => fields.source = Some(val),
            _ => {}
        }
        i = end_i;
    }
    if !closed {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "unterminated JSON string or object",
        )));
    }
    Ok(fields)
}

#[cold]
fn err_invalid_int(field: &str, raw: &str) -> WgslPipelineError {
    let mut msg = String::with_capacity(20 + field.len() + raw.len());
    msg.push_str("invalid ");
    msg.push_str(field);
    msg.push_str(" integer '");
    msg.push_str(raw);
    msg.push('\'');
    WgslPipelineError::InvalidRequest(msg)
}

fn parse_u64_strict(raw: &str, field: &str) -> Result<u64, WgslPipelineError> {
    let t = raw.trim();
    let parsed = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16)
    } else {
        t.parse::<u64>()
    };
    parsed.map_err(|_| err_invalid_int(field, t))
}

fn parse_u32_strict(raw: &str, field: &str) -> Result<u32, WgslPipelineError> {
    let t = raw.trim();
    t.parse::<u32>().map_err(|_| err_invalid_int(field, t))
}

fn with_json_str_or_prim<R>(
    trimmed: &str,
    start: usize,
    end: usize,
    has_escape: bool,
    f: impl FnOnce(&str) -> Result<R, WgslPipelineError>,
) -> Result<R, WgslPipelineError> {
    if !has_escape {
        return f(&trimmed[start..end]);
    }
    let mut stack = [0u8; 128];
    if let Some(decoded) = decode_json_string_stack(trimmed, start, end, &mut stack)? {
        return f(decoded);
    }
    let mut tmp = String::new();
    decode_json_string_into(trimmed, start, end, true, &mut tmp)?;
    f(&tmp)
}

/// Parses HTTP query string and request body (either JSON object or raw WGSL source) for
/// `POST /gpu/compile_wgsl` cleanly and fail-closed.
pub fn parse_compile_wgsl_http_input(
    path_or_query: &str,
    body: &str,
) -> Result<ParsedWgslHttpInput, WgslPipelineError> {
    let mut out = ParsedWgslHttpInput {
        surface_id: 0,
        wgsl: String::new(),
        stage: String::new(),
        entry: String::new(),
        sm: None,
        policy: ShaderCompilePolicy::Standard,
    };
    parse_compile_wgsl_http_input_into(path_or_query, body, &mut out)?;
    Ok(out)
}

/// Parses HTTP query string and request body for `POST /gpu/compile_wgsl` into `out`,
/// reusing its `String` buffers for zero-allocation steady-state parsing.
pub fn parse_compile_wgsl_http_input_into(
    path_or_query: &str,
    body: &str,
    out: &mut ParsedWgslHttpInput,
) -> Result<(), WgslPipelineError> {
    let is_json = body.trim_start().starts_with('{');
    let trimmed = if is_json {
        if body.len() > MAX_JSON_REQUEST_BYTES {
            return Err(WgslPipelineError::WgslSourceTooLarge {
                bytes: body.len(),
                max: MAX_JSON_REQUEST_BYTES,
            });
        }
        body.trim()
    } else {
        body
    };
    let fields = if is_json {
        Some(parse_json_fields_single_pass(trimmed)?)
    } else {
        None
    };

    let q = parse_query_params(path_or_query);
    let mut url_stack = [0u8; 256];

    let surface_id = if let Some(raw) = q.surface_id {
        if let Some(decoded) = url_decode_bytes_to_slice(raw, &mut url_stack) {
            parse_u64_strict(decoded, "surface_id")?
        } else {
            let mut tmp = String::new();
            url_decode_into(raw, &mut tmp);
            parse_u64_strict(&tmp, "surface_id")?
        }
    } else if let Some(ref f) = fields {
        match f.surface_id {
            Some(JsonSpan::Prim { start, end }) => {
                parse_u64_strict(&trimmed[start..end], "surface_id")?
            }
            Some(JsonSpan::Str {
                start,
                end,
                has_escape,
            }) => with_json_str_or_prim(trimmed, start, end, has_escape, |s| {
                parse_u64_strict(s, "surface_id")
            })?,
            Some(JsonSpan::Other) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "surface_id must be an integer",
                )));
            }
            None => 0,
        }
    } else {
        0
    };
    if surface_id == 0 {
        return Err(WgslPipelineError::SurfaceIdRequired);
    }

    if let Some(raw) = q.stage {
        url_decode_into(raw, &mut out.stage);
    } else if let Some(ref f) = fields {
        match f.stage {
            Some(JsonSpan::Str {
                start,
                end,
                has_escape,
            }) => decode_json_string_into(trimmed, start, end, has_escape, &mut out.stage)?,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "stage must be a JSON string",
                )));
            }
            None => out.stage.clear(),
        }
    } else {
        out.stage.clear();
    }

    if let Some(raw) = q.entry {
        url_decode_into(raw, &mut out.entry);
    } else if let Some(ref f) = fields {
        match f.entry {
            Some(JsonSpan::Str {
                start,
                end,
                has_escape,
            }) => decode_json_string_into(trimmed, start, end, has_escape, &mut out.entry)?,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "entry must be a JSON string",
                )));
            }
            None => {
                out.entry.clear();
                out.entry.push_str("main");
            }
        }
    } else {
        out.entry.clear();
        out.entry.push_str("main");
    }

    let sm = if let Some(raw) = q.sm {
        if let Some(decoded) = url_decode_bytes_to_slice(raw, &mut url_stack) {
            Some(parse_u32_strict(decoded, "sm")?)
        } else {
            let mut tmp = String::new();
            url_decode_into(raw, &mut tmp);
            Some(parse_u32_strict(&tmp, "sm")?)
        }
    } else if let Some(ref f) = fields {
        match f.sm {
            Some(JsonSpan::Prim { start, end }) => {
                let raw = &trimmed[start..end];
                if raw == "null" {
                    None
                } else {
                    Some(parse_u32_strict(raw, "sm")?)
                }
            }
            Some(JsonSpan::Str {
                start,
                end,
                has_escape,
            }) => Some(with_json_str_or_prim(
                trimmed,
                start,
                end,
                has_escape,
                |s| parse_u32_strict(s, "sm"),
            )?),
            Some(JsonSpan::Other) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "sm must be an integer",
                )));
            }
            None => None,
        }
    } else {
        None
    };

    let policy = if let Some(raw) = q.policy {
        if let Some(decoded) = url_decode_bytes_to_slice(raw, &mut url_stack) {
            ShaderCompilePolicy::parse(Some(decoded))?
        } else {
            let mut tmp = String::new();
            url_decode_into(raw, &mut tmp);
            ShaderCompilePolicy::parse(Some(&tmp))?
        }
    } else if let Some(ref f) = fields {
        match f.policy {
            Some(JsonSpan::Str {
                start,
                end,
                has_escape,
            }) => with_json_str_or_prim(trimmed, start, end, has_escape, |s| {
                ShaderCompilePolicy::parse(Some(s))
            })?,
            Some(JsonSpan::Prim { start, end }) if &trimmed[start..end] == "null" => {
                ShaderCompilePolicy::Standard
            }
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "policy must be a JSON string",
                )));
            }
            None => ShaderCompilePolicy::Standard,
        }
    } else {
        ShaderCompilePolicy::Standard
    };

    if let Some(ref f) = fields {
        match f.wgsl.or(f.source) {
            Some(JsonSpan::Str {
                start,
                end,
                has_escape,
            }) => decode_json_string_into(trimmed, start, end, has_escape, &mut out.wgsl)?,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "wgsl source must be a JSON string",
                )));
            }
            None => return Err(WgslPipelineError::EmptyWgslSource),
        }
    } else {
        out.wgsl.clear();
        out.wgsl.push_str(body);
    }

    out.surface_id = surface_id;
    out.sm = sm;
    out.policy = policy;
    Ok(())
}

struct JsonEscapeWriter<'a>(&'a mut String);

impl fmt::Write for JsonEscapeWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        json_escape_into(s, self.0);
        Ok(())
    }
}

/// Appends the JSON-escaped form of `s` into `out` without intermediate allocations.
pub fn json_escape_into(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = s.as_bytes();
    let mut chunk_start = 0usize;
    while chunk_start < bytes.len() {
        let Some(rel) = find_json_escape_needed(&bytes[chunk_start..]) else {
            out.push_str(&s[chunk_start..]);
            break;
        };
        let pos = chunk_start + rel;
        if chunk_start < pos {
            out.push_str(&s[chunk_start..pos]);
        }
        match bytes[pos] {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            c => {
                let buf = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0x0F) as usize],
                ];
                if let Ok(escaped) = core::str::from_utf8(&buf) {
                    out.push_str(escaped);
                }
            }
        }
        chunk_start = pos + 1;
    }
}

/// Escapes a string value for inclusion inside a JSON string literal.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    json_escape_into(s, &mut out);
    out
}
