//! Host-testable live `WGSL -> SPIR-V` request validation, capability policy enforcement,
//! structural SPIR-V inspection, HTTP 422 JSON error formatting, and surface-scoped session
//! shader binding.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero raw pointer arithmetic or unverified
//! shortcuts so identical enforcement runs inside `cranos-kernel` and host integration tests.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::shader_handles::{
    CrnpStageKey, CrnvBlob, OpaqueShaderHandle, ShaderHandleAttribution, ShaderHandleRegistry,
    ShaderPackId, ShaderPackScope, ShaderRegistryError, ShaderSourceKind, SurfaceId, SurfaceScope,
    encode_crnp_v2_pack, fnv1a64, is_supported_sm, parse_crnv, wgsl_source_hash,
};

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
    WgslSourceTooLarge { bytes: usize, max: usize },
    WgslContainsNulByte,
    InvalidStage(String),
    InvalidEntryIdentifier(String),
    UnsupportedSm(u32),
    SmMismatch { expected: u32, got: u32 },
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
    InvalidSpirvLength { bytes: usize },
    MisalignedSpirvBytes { bytes: usize },
    SpirvTooLarge { bytes: usize, max: usize },
    InvalidSpirvMagic(u32),
    UnsupportedSpirvVersion { major: u8, minor: u8 },
    InvalidSpirvBound,
    InvalidSpirvSchema(u32),
    MalformedSpirvInstruction { word_offset: usize },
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
        let msg = format!("{self}");
        format!(
            "{{\"ok\":false,\"code\":\"{}\",\"error\":\"{}\"}}\n",
            self.code(),
            json_escape(&msg),
        )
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
                write!(f, "WGSL source size {bytes} bytes exceeds cap of {max} bytes")
            }
            Self::WgslContainsNulByte => f.write_str("WGSL source must not contain NUL bytes"),
            Self::InvalidStage(raw) => {
                write!(f, "stage '{raw}' must be one of vs/vertex, fs/fragment, cs/compute")
            }
            Self::InvalidEntryIdentifier(raw) => {
                write!(f, "entry '{raw}' must be a valid non-empty ASCII identifier")
            }
            Self::UnsupportedSm(sm) => write!(f, "unsupported NVIDIA SM target sm_{sm}"),
            Self::SmMismatch { expected, got } => {
                write!(f, "requested SM {got} does not match active GPU SM {expected}")
            }
            Self::InvalidPolicy(raw) => {
                write!(f, "unknown shader policy '{raw}' (expected standard or restricted)")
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
                write!(f, "invalid SPIR-V byte length {bytes} (minimum {MIN_SPIRV_BYTES})")
            }
            Self::MisalignedSpirvBytes { bytes } => {
                write!(f, "SPIR-V byte length {bytes} is not 4-byte word aligned")
            }
            Self::SpirvTooLarge { bytes, max } => {
                write!(f, "SPIR-V size {bytes} bytes exceeds cap of {max} bytes")
            }
            Self::InvalidSpirvMagic(magic) => {
                write!(f, "invalid SPIR-V magic header {magic:#010x} (expected {SPIRV_MAGIC:#010x})")
            }
            Self::UnsupportedSpirvVersion { major, minor } => {
                write!(f, "unsupported SPIR-V version {major}.{minor}")
            }
            Self::InvalidSpirvBound => f.write_str("invalid SPIR-V ID bound 0"),
            Self::InvalidSpirvSchema(schema) => {
                write!(f, "invalid non-zero SPIR-V instruction schema {schema}")
            }
            Self::MalformedSpirvInstruction { word_offset } => {
                write!(f, "malformed SPIR-V instruction at word offset {word_offset}")
            }
            Self::SpirvMissingEntryPoint {
                entry,
                execution_model,
            } => write!(
                f,
                "SPIR-V module missing OpEntryPoint '{entry}' for execution model {execution_model}"
            ),
            Self::InvalidRequest(msg) => write!(f, "invalid WGSL compile request: {msg}"),
            Self::BuilderCompilationFailed(msg) => write!(f, "NAK builder compilation failed: {msg}"),
            Self::Registry(err) => write!(f, "{err}"),
        }
    }
}

/// Validates that `entry` is a non-empty ASCII WGSL identifier within [`MAX_ENTRY_POINT_LEN`].
pub fn validate_entry_identifier(entry: &str) -> Result<(), WgslPipelineError> {
    let bytes = entry.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_ENTRY_POINT_LEN {
        return Err(WgslPipelineError::InvalidEntryIdentifier(String::from(entry)));
    }
    let first = bytes[0];
    let valid_first = first.is_ascii_alphabetic() || first == b'_';
    let valid_rest = bytes
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid_first || !valid_rest || entry == "_" {
        return Err(WgslPipelineError::InvalidEntryIdentifier(String::from(entry)));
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
    if source.as_bytes().contains(&0) {
        return Err(WgslPipelineError::WgslContainsNulByte);
    }
    Ok(wgsl_source_hash(source))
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

fn spirv_word_at(spirv: &[u8], word_idx: usize) -> Option<u32> {
    let byte_off = word_idx.checked_mul(4)?;
    let end = byte_off.checked_add(4)?;
    let slice = spirv.get(byte_off..end)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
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
        SPIRV_CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES => Err(WgslPipelineError::DisallowedCapability {
            policy,
            reason: String::from("SPIR-V PhysicalStorageBufferAddresses is disallowed"),
        }),
        SPIRV_CAP_FLOAT64 | SPIRV_CAP_INT64 if !policy.allows_64bit_types() => {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from("64-bit SPIR-V numeric types disallowed under restricted policy"),
            })
        }
        SPIRV_CAP_INT64_ATOMICS | SPIRV_CAP_ATOMIC_STORAGE_OPS if !policy.allows_atomics() => {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from("SPIR-V atomic capabilities disallowed under restricted policy"),
            })
        }
        c if (SPIRV_CAP_GROUP_NON_UNIFORM_MIN..=SPIRV_CAP_GROUP_NON_UNIFORM_MAX).contains(&c)
            && !policy.allows_subgroups() =>
        {
            Err(WgslPipelineError::DisallowedCapability {
                policy,
                reason: String::from("SPIR-V subgroup operations disallowed under restricted policy"),
            })
        }
        _ => Ok(()),
    }
}

fn decode_spirv_entry_name(spirv: &[u8], first_word: usize, end_word: usize) -> Option<&str> {
    let start_byte = first_word.checked_mul(4)?;
    let end_byte = end_word.checked_mul(4)?;
    let raw = spirv.get(start_byte..end_byte)?;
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

    let magic = spirv_word_at(spirv, 0).ok_or(WgslPipelineError::InvalidSpirvLength {
        bytes: spirv.len(),
    })?;
    if magic != SPIRV_MAGIC {
        return Err(WgslPipelineError::InvalidSpirvMagic(magic));
    }

    let version = spirv_word_at(spirv, 1).unwrap_or(0);
    let version_major = ((version >> 16) & 0xFF) as u8;
    let version_minor = ((version >> 8) & 0xFF) as u8;
    if (version & 0xFF00_00FF) != 0 || version_major != 1 || version_minor > 6 {
        return Err(WgslPipelineError::UnsupportedSpirvVersion {
            major: version_major,
            minor: version_minor,
        });
    }

    let bound = spirv_word_at(spirv, 3).unwrap_or(0);
    if bound == 0 {
        return Err(WgslPipelineError::InvalidSpirvBound);
    }

    let schema = spirv_word_at(spirv, 4).unwrap_or(0);
    if schema != 0 {
        return Err(WgslPipelineError::InvalidSpirvSchema(schema));
    }

    let word_count = spirv.len() / 4;
    let mut idx = 5usize;
    let mut entry_point_count = 0usize;
    let mut matched_expected = expected_stage.is_none() && expected_entry.is_none();

    while idx < word_count {
        let word0 = spirv_word_at(spirv, idx)
            .ok_or(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx })?;
        let op = (word0 & 0xFFFF) as u16;
        let wc = (word0 >> 16) as usize;
        if wc == 0 || idx + wc > word_count {
            return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
        }

        if op == SPIRV_OP_CAPABILITY {
            if wc < 2 {
                return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
            }
            let cap = spirv_word_at(spirv, idx + 1)
                .ok_or(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx })?;
            check_spirv_capability(cap, policy)?;
        } else if op == SPIRV_OP_ENTRY_POINT {
            if wc < 4 {
                return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
            }
            let exec_model = spirv_word_at(spirv, idx + 1)
                .ok_or(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx })?;
            let fn_id = spirv_word_at(spirv, idx + 2)
                .ok_or(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx })?;
            if fn_id == 0 || fn_id >= bound {
                return Err(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx });
            }
            let name = decode_spirv_entry_name(spirv, idx + 3, idx + wc)
                .ok_or(WgslPipelineError::MalformedSpirvInstruction { word_offset: idx })?;
            entry_point_count += 1;

            let stage_ok = expected_stage
                .is_none_or(|stage| exec_model == stage.spirv_execution_model());
            let entry_ok = expected_entry.is_none_or(|entry| name == entry);
            if stage_ok && entry_ok {
                matched_expected = true;
            }
        }

        idx += wc;
    }

    if !matched_expected {
        return Err(WgslPipelineError::SpirvMissingEntryPoint {
            entry: String::from(expected_entry.unwrap_or("")),
            execution_model: expected_stage.map_or(u32::MAX, ShaderStage::spirv_execution_model),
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

/// Registers a compiled `CRNV` stage into `ShaderPackScope::Session` owned by `req.owner`,
/// indexing both the WGSL source digest and optional Naga IR structural digest under the active
/// pinned `compiler_id`, and immediately mints a surface-scoped opaque handle.
pub fn bind_session_shader<P, F>(
    registry: &mut ShaderHandleRegistry<P>,
    req: &ValidatedWgslRequest<'_>,
    naga_hash: Option<u64>,
    crnv: &[u8],
    mut build_payload: F,
) -> Result<(SessionShaderBinding, Vec<(ShaderHandleAttribution, P)>), WgslPipelineError>
where
    F: FnMut(&CrnvBlob<'_>) -> Result<P, WgslPipelineError>,
{
    let blob = parse_crnv(crnv).ok_or(ShaderRegistryError::InvalidCrnvBlob)?;
    if blob.sm != req.target_sm {
        return Err(WgslPipelineError::Registry(ShaderRegistryError::CrnvSmMismatch {
            expected: req.target_sm,
            got: blob.sm,
        }));
    }
    let entry_hash = fnv1a64(req.entry.as_bytes());
    let primary_key = CrnpStageKey {
        source_hash: req.wgsl_hash,
        overrides_hash: 0,
        entry_hash,
    };
    let mut entries = Vec::with_capacity(2);
    entries.push((primary_key, crnv));
    if let Some(nh) = naga_hash
        && nh != req.wgsl_hash
    {
        entries.push((
            CrnpStageKey {
                source_hash: nh,
                overrides_hash: 0,
                entry_hash,
            },
            crnv,
        ));
    }
    let compiler_id = registry.expected_compiler_id();
    let pack = encode_crnp_v2_pack(req.target_sm, compiler_id, &entries);
    let (pack_id, _, reclaimed) =
        registry.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(req.owner), &pack)?;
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

fn url_decode(raw: &str) -> String {
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let Ok(hs) = core::str::from_utf8(&b[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hs, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        if b[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(b[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(path_or_query: &str, key: &str) -> Option<String> {
    let query = match path_or_query.split_once('?') {
        Some((_, q)) => q,
        None => path_or_query,
    };
    if query.is_empty() || query.starts_with('/') {
        return None;
    }
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(url_decode(v));
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum JsonFieldValue {
    String(String),
    Primitive(String),
    Other,
}

fn validate_json_object_envelope(json: &str) -> Result<(), WgslPipelineError> {
    let trimmed = json.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "JSON request body must be an object {...}",
        )));
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in trimmed.as_bytes().iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                if depth == 0 {
                    return Err(WgslPipelineError::InvalidRequest(String::from(
                        "malformed JSON object braces",
                    )));
                }
                depth -= 1;
                if depth == 0 && i + 1 != trimmed.len() {
                    return Err(WgslPipelineError::InvalidRequest(String::from(
                        "trailing characters after JSON object",
                    )));
                }
            }
            _ => {}
        }
    }
    if in_str || depth != 0 {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "unterminated JSON string or object",
        )));
    }
    Ok(())
}

fn find_json_field(json: &str, key: &str) -> Result<Option<JsonFieldValue>, WgslPipelineError> {
    let trimmed = json.trim();
    let tbytes = trimmed.as_bytes();
    if !tbytes.starts_with(b"{") {
        return Ok(None);
    }
    let mut i = 1usize;
    while i < tbytes.len() {
        while i < tbytes.len() && (tbytes[i].is_ascii_whitespace() || tbytes[i] == b',') {
            i += 1;
        }
        if i >= tbytes.len() || tbytes[i] == b'}' {
            break;
        }
        if tbytes[i] != b'"' {
            return Err(WgslPipelineError::InvalidRequest(String::from(
                "expected quoted JSON object key",
            )));
        }
        let (field_name, next_i) = decode_json_string(trimmed, i)?;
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
            let (s, end) = decode_json_string(trimmed, i)?;
            (JsonFieldValue::String(s), end)
        } else if tbytes[i] == b'{' || tbytes[i] == b'[' {
            let open = tbytes[i];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut inner_depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            let mut j = i;
            while j < tbytes.len() {
                let b = tbytes[j];
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else if b == b'"' {
                    in_str = true;
                } else if b == open {
                    inner_depth += 1;
                } else if b == close {
                    inner_depth -= 1;
                    if inner_depth == 0 {
                        j += 1;
                        break;
                    }
                }
                j += 1;
            }
            (JsonFieldValue::Other, j)
        } else {
            let start = i;
            while i < tbytes.len()
                && !matches!(tbytes[i], b',' | b'}' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            (
                JsonFieldValue::Primitive(String::from(&trimmed[start..i])),
                i,
            )
        };
        if field_name == key {
            return Ok(Some(val));
        }
        i = end_i;
    }
    Ok(None)
}

fn decode_json_string(s: &str, quote_pos: usize) -> Result<(String, usize), WgslPipelineError> {
    let bytes = s.as_bytes();
    if bytes.get(quote_pos) != Some(&b'"') {
        return Err(WgslPipelineError::InvalidRequest(String::from(
            "expected opening quote in JSON string",
        )));
    }
    let mut i = quote_pos + 1;
    let mut out = String::new();
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            match b {
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'u' => {
                    let parse_hex = |start: usize| {
                        s.get(start..start + 4)
                            .and_then(|h| u16::from_str_radix(h, 16).ok())
                    };
                    let high = parse_hex(i + 1).ok_or_else(|| {
                        WgslPipelineError::InvalidRequest(String::from("invalid \\uXXXX escape"))
                    })?;
                    i += 4;
                    let scalar = if (0xD800..=0xDBFF).contains(&high) {
                        if s.get(i + 1..i + 3) != Some("\\u") {
                            return Err(WgslPipelineError::InvalidRequest(String::from(
                                "unpaired UTF-16 high surrogate",
                            )));
                        }
                        let low = parse_hex(i + 3).ok_or_else(|| {
                            WgslPipelineError::InvalidRequest(String::from(
                                "invalid low surrogate escape",
                            ))
                        })?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(WgslPipelineError::InvalidRequest(String::from(
                                "invalid UTF-16 low surrogate range",
                            )));
                        }
                        i += 6;
                        0x10000 + (((high as u32 - 0xD800) << 10) | (low as u32 - 0xDC00))
                    } else {
                        high as u32
                    };
                    let ch = char::from_u32(scalar).ok_or_else(|| {
                        WgslPipelineError::InvalidRequest(String::from("invalid Unicode scalar"))
                    })?;
                    out.push(ch);
                }
                _ => {
                    return Err(WgslPipelineError::InvalidRequest(String::from(
                        "invalid JSON string escape",
                    )));
                }
            }
            escaped = false;
            i += 1;
            continue;
        }
        if b == b'\\' {
            escaped = true;
            i += 1;
            continue;
        }
        if b == b'"' {
            return Ok((out, i + 1));
        }
        let ch = s[i..].chars().next().ok_or_else(|| {
            WgslPipelineError::InvalidRequest(String::from("invalid UTF-8 in JSON string"))
        })?;
        out.push(ch);
        i += ch.len_utf8();
    }
    Err(WgslPipelineError::InvalidRequest(String::from(
        "unterminated JSON string literal",
    )))
}

fn parse_u64_strict(raw: &str, field: &str) -> Result<u64, WgslPipelineError> {
    let t = raw.trim();
    let parsed = if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(h, 16)
    } else {
        t.parse::<u64>()
    };
    parsed.map_err(|_| WgslPipelineError::InvalidRequest(format!("invalid {field} integer '{t}'")))
}

fn parse_u32_strict(raw: &str, field: &str) -> Result<u32, WgslPipelineError> {
    let t = raw.trim();
    t.parse::<u32>()
        .map_err(|_| WgslPipelineError::InvalidRequest(format!("invalid {field} integer '{t}'")))
}

/// Parses HTTP query string and request body (either JSON object or raw WGSL source) for
/// `POST /gpu/compile_wgsl` cleanly and fail-closed.
pub fn parse_compile_wgsl_http_input(
    path_or_query: &str,
    body: &str,
) -> Result<ParsedWgslHttpInput, WgslPipelineError> {
    let is_json = body.trim_start().starts_with('{');
    if is_json {
        if body.len() > MAX_JSON_REQUEST_BYTES {
            return Err(WgslPipelineError::WgslSourceTooLarge {
                bytes: body.len(),
                max: MAX_JSON_REQUEST_BYTES,
            });
        }
        validate_json_object_envelope(body)?;
    }

    let q_surface = query_param(path_or_query, "surface_id");
    let q_stage = query_param(path_or_query, "stage");
    let q_entry = query_param(path_or_query, "entry");
    let q_sm = query_param(path_or_query, "sm");
    let q_policy = query_param(path_or_query, "policy");

    let surface_id = if let Some(raw) = q_surface {
        parse_u64_strict(&raw, "surface_id")?
    } else if is_json {
        match find_json_field(body, "surface_id")? {
            Some(JsonFieldValue::Primitive(raw)) | Some(JsonFieldValue::String(raw)) => {
                parse_u64_strict(&raw, "surface_id")?
            }
            Some(JsonFieldValue::Other) => {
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

    let stage = if let Some(s) = q_stage {
        s
    } else if is_json {
        match find_json_field(body, "stage")? {
            Some(JsonFieldValue::String(s)) => s,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "stage must be a JSON string",
                )));
            }
            None => String::new(),
        }
    } else {
        String::new()
    };

    let entry = if let Some(e) = q_entry {
        e
    } else if is_json {
        match find_json_field(body, "entry")? {
            Some(JsonFieldValue::String(e)) => e,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "entry must be a JSON string",
                )));
            }
            None => String::from("main"),
        }
    } else {
        String::from("main")
    };

    let sm = if let Some(raw) = q_sm {
        Some(parse_u32_strict(&raw, "sm")?)
    } else if is_json {
        match find_json_field(body, "sm")? {
            Some(JsonFieldValue::Primitive(raw)) => {
                if raw == "null" {
                    None
                } else {
                    Some(parse_u32_strict(&raw, "sm")?)
                }
            }
            Some(JsonFieldValue::String(raw)) => Some(parse_u32_strict(&raw, "sm")?),
            Some(JsonFieldValue::Other) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "sm must be an integer",
                )));
            }
            None => None,
        }
    } else {
        None
    };

    let policy_raw = if let Some(p) = q_policy {
        Some(p)
    } else if is_json {
        match find_json_field(body, "policy")? {
            Some(JsonFieldValue::String(p)) => Some(p),
            Some(JsonFieldValue::Primitive(ref p)) if p == "null" => None,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "policy must be a JSON string",
                )));
            }
            None => None,
        }
    } else {
        None
    };
    let policy = ShaderCompilePolicy::parse(policy_raw.as_deref())?;

    let wgsl = if is_json {
        let field = match find_json_field(body, "wgsl")? {
            Some(v) => Some(v),
            None => find_json_field(body, "source")?,
        };
        match field {
            Some(JsonFieldValue::String(s)) => s,
            Some(_) => {
                return Err(WgslPipelineError::InvalidRequest(String::from(
                    "wgsl source must be a JSON string",
                )));
            }
            None => return Err(WgslPipelineError::EmptyWgslSource),
        }
    } else {
        String::from(body)
    };

    Ok(ParsedWgslHttpInput {
        surface_id,
        wgsl,
        stage,
        entry,
        sm,
        policy,
    })
}

/// Escapes a string value for inclusion inside a JSON string literal.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = core::fmt::write(&mut out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}
