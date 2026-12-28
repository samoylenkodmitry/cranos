#![forbid(unsafe_code)]
#![deny(missing_docs)]

//! CranOS build-time NVIDIA NAK shader precompiler built on
//! [`cranpose_shader_precompile`]'s pluggable external compiler callback.
//!
//! Replaces ad-hoc WGSL scraping scripts by letting Cranpose own module assembly,
//! override specialization, constant folding, and stage key derivation, then
//! lowering each validated Naga IR stage to SPIR-V 1.3 and invoking the pinned
//! Mesa NAK compiler (`cranos-nak-compile`) to emit deduplicated `CRNP` v2 archives.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::shader_handles::{
    CRNV_MAGIC, CrnpStageKey, crnp_header, encode_crnp_v2_pack, fnv1a64, is_supported_sm,
    lookup_crnp_key, parse_pinned_mesa_version, pinned_nak_provenance_compiler_id,
};
use cranpose_shader_precompile::{
    CompiledStageKind, ExternalShaderInput, ExternalShaderOutput, ExternalStageInput,
    ExternalStageOutput, ExternalStageTarget, ManifestBundleConfig, ModulePrecompileReport,
    PrecompileTarget, RuntimeShaderBundle, ShaderModuleBundle, load_shader_manifest,
    prepare_manifest_bundles,
};
use cranpose_ui_graphics::{
    GRADIENT_BLUR_WGSL, GRADIENT_CUT_MASK_WGSL, GRADIENT_FADE_DST_OUT_WGSL,
    LIQUID_CONTROL_CONTENT_WGSL, LIQUID_FLOATING_LIGHTING_WGSL, LIQUID_GLASS_WGSL,
    LIQUID_TAB_LIGHTING_WGSL, LIQUID_VIBRANCY_WGSL, PrecompiledStagePayload, PrecompiledWords,
    ROUNDED_ALPHA_MASK_WGSL, framework_shaders,
};
use naga::ShaderStage;
use naga::back::spv;

/// Default Mesa `MESA_VER` fallback when `scripts/build_nak_compiler.sh` is absent.
const DEFAULT_PINNED_MESA_VER: &str = "26.0.1";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Configuration for an offline NVIDIA NAK precompilation run.
#[derive(Clone, Debug)]
pub struct NakCompileConfig {
    /// Target NVIDIA SM generation (e.g. `75` for Turing RTX 2070, `89` for Ada).
    pub sm: u32,
    /// Deterministic 64-bit compiler provenance ID stamped into `CRNP` v2 headers.
    pub compiler_id: u64,
    /// Optional directory where individual `.crnv` blobs and `manifest.json` are written.
    pub out_dir: Option<PathBuf>,
}

/// Validated metadata decoded from a `CRNV` v1 binary emitted by `cranos-nak-compile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrnvHeaderSummary {
    /// Target NVIDIA SM generation stored in the blob.
    pub sm: u32,
    /// Mesa stage enum stored in the blob (`0` = VS, `4` = FS, `5` = CS).
    pub mesa_stage: u32,
    /// Allocated general-purpose register count.
    pub num_gprs: u32,
    /// Shared local memory bytes.
    pub slm_size: u32,
    /// SPH header bytes (`128` for graphics, `0` for compute).
    pub hdr_bytes: u32,
    /// SASS machine-code bytes (non-zero, 16-byte aligned).
    pub code_bytes: u32,
    /// Constant buffer bytes.
    pub const_bytes: u32,
}

/// Compilation metrics returned by a [`NakBackend`] invocation for one shader stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NakCompiledStage {
    /// Raw `CRNV` v1 binary bytes (40-byte header + optional 128-byte SPH + SASS + constants).
    pub crnv_bytes: Vec<u8>,
    /// Memory spill count reported by Mesa NAK (0 when unavailable).
    pub spills_mem: u32,
}

/// Per-stage summary recorded during precompilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageCompileSummary {
    /// Logical shader module name.
    pub module: String,
    /// Pipeline stage (`"vs"`, `"fs"`, or `"cs"`).
    pub stage: &'static str,
    /// WGSL entry-point identifier.
    pub entry: String,
    /// Unified `CRNP` v2 lookup key.
    pub key: CrnpStageKey,
    /// Validated `CRNV` blob metadata.
    pub crnv: CrnvHeaderSummary,
    /// Memory spill count reported by the backend.
    pub spills_mem: u32,
    /// Total `CRNV` byte length.
    pub total_bytes: usize,
}

/// Aggregate summary of a `CRNP` v2 precompilation run.
#[derive(Clone, Debug)]
pub struct PrecompileSummary {
    /// Target NVIDIA SM generation.
    pub sm: u32,
    /// Stamped 64-bit compiler provenance ID.
    pub compiler_id: u64,
    /// Total compiled `(source_hash, overrides_hash, entry_hash)` entries in the pack.
    pub stage_count: usize,
    /// Count of distinct `CRNV` payload blobs after deduplication.
    pub unique_blobs: usize,
    /// Total encoded `CRNP` v2 archive bytes.
    pub crnp_bytes: usize,
    /// Aggregate memory spills across all compiled stages.
    pub total_spills: u32,
    /// Per-stage compilation details in deterministic order.
    pub stages: Vec<StageCompileSummary>,
}

/// Pluggable backend compiling one SPIR-V 1.3 entry point into an NVIDIA `CRNV` v1 blob.
///
/// Production builds use [`PinnedNakProcess`] to execute the pinned Mesa NAK binary;
/// host tests can supply a deterministic in-memory backend without building Mesa.
pub trait NakBackend {
    /// Compiles `spv_bytes` for `(sm, stage, entry)` into a validated `CRNV` v1 payload.
    fn compile_spirv(
        &mut self,
        sm: u32,
        stage: CompiledStageKind,
        entry: &str,
        spv_bytes: &[u8],
    ) -> Result<NakCompiledStage, String>;
}

/// Production [`NakBackend`] invoking the pinned Mesa `cranos-nak-compile` executable.
#[derive(Clone, Debug)]
pub struct PinnedNakProcess {
    nak_bin: PathBuf,
    scratch_dir: PathBuf,
}

impl PinnedNakProcess {
    /// Creates a backend pointing at `nak_bin` and using `scratch_dir` for temporary files.
    pub fn new(nak_bin: impl Into<PathBuf>, scratch_dir: impl Into<PathBuf>) -> Self {
        Self {
            nak_bin: nak_bin.into(),
            scratch_dir: scratch_dir.into(),
        }
    }

    /// Returns the default `cranos-nak-compile` path from `CRANOS_NAK_COMPILE` or
    /// `$HOME/develop/tools/mesa-nak/mesa/build/src/nouveau/compiler/cranos-nak-compile`.
    pub fn default_binary_path() -> PathBuf {
        if let Ok(env_path) = env::var("CRANOS_NAK_COMPILE") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        let home = env::var("HOME").unwrap_or_else(|_| String::from("."));
        PathBuf::from(home)
            .join("develop/tools/mesa-nak/mesa/build/src/nouveau/compiler/cranos-nak-compile")
    }
}

impl NakBackend for PinnedNakProcess {
    fn compile_spirv(
        &mut self,
        sm: u32,
        stage: CompiledStageKind,
        entry: &str,
        spv_bytes: &[u8],
    ) -> Result<NakCompiledStage, String> {
        if !self.nak_bin.is_file() {
            return Err(format!(
                "pinned NAK compiler binary not found at `{}`",
                self.nak_bin.display()
            ));
        }
        fs::create_dir_all(&self.scratch_dir).map_err(|err| {
            format!(
                "create NAK scratch dir `{}` failed: {err}",
                self.scratch_dir.display()
            )
        })?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let spv_path = self.scratch_dir.join(format!("stage_{pid}_{seq}.spv"));
        let crnv_path = self.scratch_dir.join(format!("stage_{pid}_{seq}.crnv"));
        fs::write(&spv_path, spv_bytes)
            .map_err(|err| format!("write `{}` failed: {err}", spv_path.display()))?;

        let output = Command::new(&self.nak_bin)
            .arg("--sm")
            .arg(sm.to_string())
            .arg("--stage")
            .arg(stage_cli_tag(stage))
            .arg("--entry")
            .arg(entry)
            .arg("--crnv")
            .arg(&crnv_path)
            .arg(&spv_path)
            .output()
            .map_err(|err| {
                let _ = fs::remove_file(&spv_path);
                let _ = fs::remove_file(&crnv_path);
                format!("spawn `{}` failed: {err}", self.nak_bin.display())
            })?;

        let _ = fs::remove_file(&spv_path);
        if !output.status.success() {
            let _ = fs::remove_file(&crnv_path);
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "cranos-nak-compile failed for `{entry}` ({}, sm_{sm}): {}",
                stage_cli_tag(stage),
                stderr.trim()
            ));
        }

        let crnv_bytes = fs::read(&crnv_path).map_err(|err| {
            let _ = fs::remove_file(&crnv_path);
            format!("read `{}` failed: {err}", crnv_path.display())
        })?;
        let _ = fs::remove_file(&crnv_path);

        let spills_mem = parse_spills_from_nak_stdout(&output.stdout);
        Ok(NakCompiledStage {
            crnv_bytes,
            spills_mem,
        })
    }
}

fn parse_spills_from_nak_stdout(stdout: &[u8]) -> u32 {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(stdout) else {
        return 0;
    };
    val.get("spills_mem")
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0)
}

/// Maps Cranpose's [`CompiledStageKind`] to `cranos-nak-compile --stage`.
pub const fn stage_cli_tag(stage: CompiledStageKind) -> &'static str {
    match stage {
        CompiledStageKind::Vertex => "vs",
        CompiledStageKind::Fragment => "fs",
        CompiledStageKind::Compute => "cs",
    }
}

/// Maps Cranpose's [`CompiledStageKind`] to Mesa's numeric `mesa_shader_stage` tag.
pub const fn expected_mesa_stage(stage: CompiledStageKind) -> u32 {
    match stage {
        CompiledStageKind::Vertex => 0,
        CompiledStageKind::Fragment => 4,
        CompiledStageKind::Compute => 5,
    }
}

const fn naga_stage(stage: CompiledStageKind) -> ShaderStage {
    match stage {
        CompiledStageKind::Vertex => ShaderStage::Vertex,
        CompiledStageKind::Fragment => ShaderStage::Fragment,
        CompiledStageKind::Compute => ShaderStage::Compute,
    }
}

/// Resolves the pinned 64-bit Mesa NAK `compiler_id` using the exact priority order
/// shared with `crates/cranos-kernel/build.rs`:
/// 1. Explicit `--compiler-id` or `CRANOS_NAK_COMPILER_ID` (hex `0x...` or decimal),
/// 2. FNV-1a-64 of the `cranos-nak-compile` executable bytes when present,
/// 3. Deterministic provenance hash of pinned `MESA_VER` + `scripts/cranos_nak_compile.c`.
pub fn resolve_compiler_id(
    explicit_id: Option<&str>,
    nak_path: Option<&Path>,
    repo_root: &Path,
) -> Result<u64, String> {
    let env_id = env::var("CRANOS_NAK_COMPILER_ID").ok();
    let raw = explicit_id.or(env_id.as_deref());
    if let Some(raw_str) = raw {
        let trimmed = raw_str.trim();
        if !trimmed.is_empty() {
            let parsed = if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                u64::from_str_radix(hex, 16)
            } else {
                trimmed.parse::<u64>()
            }
            .map_err(|err| format!("invalid compiler_id `{trimmed}`: {err}"))?;
            if parsed == 0 {
                return Err(String::from("compiler_id must be non-zero"));
            }
            return Ok(parsed);
        }
    }

    if let Some(path) = nak_path
        && path.is_file()
    {
        let data = fs::read(path)
            .map_err(|err| format!("read NAK binary `{}` failed: {err}", path.display()))?;
        if !data.is_empty() {
            let digest = fnv1a64(&data);
            return Ok(if digest == 0 { 1 } else { digest });
        }
    }

    let build_sh_path = repo_root.join("scripts/build_nak_compiler.sh");
    let build_sh = fs::read_to_string(&build_sh_path).unwrap_or_default();
    let mesa_ver = parse_pinned_mesa_version(&build_sh).unwrap_or(DEFAULT_PINNED_MESA_VER);
    let nak_c_path = repo_root.join("scripts/cranos_nak_compile.c");
    let nak_c = fs::read(&nak_c_path).unwrap_or_default();
    Ok(pinned_nak_provenance_compiler_id(mesa_ver, &nak_c))
}

/// Validates a `CRNV` v1 blob emitted by `cranos-nak-compile` (supporting both
/// graphics stages with 128-byte SPH v4 headers and compute stages with 0-byte headers).
pub fn validate_crnv_bytes(
    bytes: &[u8],
    expected_sm: u32,
    stage: CompiledStageKind,
) -> Result<CrnvHeaderSummary, String> {
    if bytes.len() < 40 {
        return Err(format!(
            "CRNV blob too short ({} bytes, need >= 40)",
            bytes.len()
        ));
    }
    let rd = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let magic = rd(0);
    if magic != CRNV_MAGIC {
        return Err(format!(
            "invalid CRNV magic {magic:#010x} (expected {CRNV_MAGIC:#010x})"
        ));
    }
    let version = rd(4);
    if version != 1 {
        return Err(format!("unsupported CRNV version {version} (expected 1)"));
    }
    let sm = rd(8);
    if sm != expected_sm || !is_supported_sm(sm) {
        return Err(format!(
            "CRNV SM mismatch: got sm_{sm}, expected supported sm_{expected_sm}"
        ));
    }
    let mesa_stage = rd(12);
    let want_stage = expected_mesa_stage(stage);
    if mesa_stage != want_stage {
        return Err(format!(
            "CRNV stage mismatch: got {mesa_stage}, expected {want_stage} ({})",
            stage_cli_tag(stage)
        ));
    }
    let num_gprs = rd(16);
    let slm_size = rd(20);
    let hdr_bytes = rd(24);
    let code_bytes = rd(28);
    let const_bytes = rd(32);

    let expected_hdr = if matches!(stage, CompiledStageKind::Compute) {
        0u32
    } else {
        128u32
    };
    if hdr_bytes != expected_hdr {
        return Err(format!(
            "unexpected CRNV hdr_bytes {hdr_bytes} for {} (expected {expected_hdr})",
            stage_cli_tag(stage)
        ));
    }
    if code_bytes == 0 || !code_bytes.is_multiple_of(16) {
        return Err(format!(
            "invalid CRNV SASS code_bytes {code_bytes} (must be non-zero 16-byte aligned)"
        ));
    }
    let expected_len = 40usize
        .checked_add(hdr_bytes as usize)
        .and_then(|n| n.checked_add(code_bytes as usize))
        .and_then(|n| n.checked_add(const_bytes as usize))
        .ok_or_else(|| String::from("CRNV blob size overflow"))?;
    if bytes.len() < expected_len || !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "CRNV blob length {} invalid (expected >= {expected_len}, 4-byte aligned)",
            bytes.len()
        ));
    }

    Ok(CrnvHeaderSummary {
        sm,
        mesa_stage,
        num_gprs,
        slm_size,
        hdr_bytes,
        code_bytes,
        const_bytes,
    })
}

/// Lowers one already override-specialized, folded, validated [`ExternalStageInput`]
/// from `cranpose-shader-precompile::external` directly into SPIR-V 1.3 little-endian bytes.
pub fn lower_stage_to_spirv(input: &ExternalStageInput<'_>) -> Result<Vec<u8>, String> {
    lower_naga_entry_to_spirv(
        input.name,
        input.module,
        input.info,
        input.stage,
        &input.key.entry,
    )
}

/// Lowers a validated [`ExternalShaderInput`] entry point (`fullscreen_vs` or `effect_fs`)
/// directly into SPIR-V 1.3 little-endian bytes.
pub fn lower_runtime_shader_entry_to_spirv(
    input: &ExternalShaderInput<'_>,
    stage: CompiledStageKind,
    entry: &str,
) -> Result<Vec<u8>, String> {
    lower_naga_entry_to_spirv(input.name, input.module, input.info, stage, entry)
}

fn lower_naga_entry_to_spirv(
    name: &str,
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    stage: CompiledStageKind,
    entry: &str,
) -> Result<Vec<u8>, String> {
    let opts = spv::Options {
        lang_version: (1, 3),
        flags: spv::WriterFlags::LABEL_VARYINGS,
        ..spv::Options::default()
    };
    let pipe = spv::PipelineOptions {
        shader_stage: naga_stage(stage),
        entry_point: entry.to_owned(),
    };
    let words = spv::write_vec(module, info, &opts, Some(&pipe))
        .map_err(|err| format!("SPIR-V lowering failed for `{name}::{entry}`: {err:?}"))?;
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    Ok(bytes)
}

/// Builds a [`ShaderModuleBundle`] containing Cranpose's canonical framework fixed
/// core shaders, fixed shaders (including `SHAPE`), and optionally Cranpose's built-in
/// framework `RuntimeShader` modules and override variants.
pub fn build_framework_bundle(include_runtime_shaders: bool) -> ShaderModuleBundle {
    let mut bundle =
        ShaderModuleBundle::new("cranos_framework").with_target(PrecompileTarget::External);
    bundle.add_framework_fixed_core_shaders();

    // `add_framework_fixed_core_shaders` covers the specialized core modules (IMAGE,
    // GLYPH_ATLAS, RRECT_SHADOW, OFFSET, OUTPUT_CONVERSION, MESH_FALLBACK, INSTANT,
    // MESH_SURFACE, LIQUID_GLASS_INTERIOR, BLIT, PROJECTIVE_BLIT, BLUR). Add any
    // remaining entries from `framework_shaders::MODULES` (notably `SHAPE`) without
    // duplicating the already-specialized variants.
    const CORE_COVERED: &[&str] = &[
        "IMAGE",
        "GLYPH_ATLAS",
        "RRECT_SHADOW",
        "OFFSET",
        "OUTPUT_CONVERSION",
        "MESH_FALLBACK",
        "MESH_SURFACE",
        "LIQUID_GLASS_INTERIOR",
        "BLIT",
        "PROJECTIVE_BLIT",
        "BLUR",
    ];
    for (name, wgsl) in framework_shaders::MODULES {
        if !CORE_COVERED.contains(&name) {
            bundle.add(name, wgsl);
        }
    }

    if include_runtime_shaders {
        add_framework_runtime_modules(&mut bundle);
    }
    bundle
}

fn add_framework_runtime_modules(bundle: &mut ShaderModuleBundle) {
    for &(name, wgsl) in &[
        ("GRADIENT_BLUR", GRADIENT_BLUR_WGSL),
        ("GRADIENT_CUT_MASK", GRADIENT_CUT_MASK_WGSL),
        ("ROUNDED_ALPHA_MASK", ROUNDED_ALPHA_MASK_WGSL),
        ("GRADIENT_FADE_DST_OUT", GRADIENT_FADE_DST_OUT_WGSL),
        ("LIQUID_GLASS", LIQUID_GLASS_WGSL),
        ("LIQUID_VIBRANCY", LIQUID_VIBRANCY_WGSL),
        ("LIQUID_CONTROL_CONTENT", LIQUID_CONTROL_CONTENT_WGSL),
        ("LIQUID_TAB_LIGHTING", LIQUID_TAB_LIGHTING_WGSL),
        ("LIQUID_FLOATING_LIGHTING", LIQUID_FLOATING_LIGHTING_WGSL),
        (
            "GPU_TEXT_BRUSH_EFFECT",
            framework_shaders::GPU_TEXT_BRUSH_EFFECT_WGSL,
        ),
    ] {
        bundle.add(name, wgsl);
    }
    for &(name, wgsl, constant) in &[
        ("GRADIENT_BLUR_DIM", GRADIENT_BLUR_WGSL, ("HAS_DIM", 1.0)),
        (
            "GRADIENT_BLUR_SHARP_AND_WIDE",
            GRADIENT_BLUR_WGSL,
            ("SHARP_AND_WIDE", 1.0),
        ),
        (
            "LIQUID_VIBRANCY_INK",
            LIQUID_VIBRANCY_WGSL,
            ("VIBRANCY_MASK", 0.0),
        ),
        (
            "LIQUID_VIBRANCY_MASK",
            LIQUID_VIBRANCY_WGSL,
            ("VIBRANCY_MASK", 1.0),
        ),
        (
            "LIQUID_CONTROL_CONTENT_BODY",
            LIQUID_CONTROL_CONTENT_WGSL,
            ("CONTROL_FOREGROUND", 0.0),
        ),
        (
            "LIQUID_CONTROL_CONTENT_FOREGROUND",
            LIQUID_CONTROL_CONTENT_WGSL,
            ("CONTROL_FOREGROUND", 1.0),
        ),
    ] {
        bundle.add_specialized(name, wgsl, &[constant]);
    }
}

/// Builds the [`ExternalStageTarget`] descriptor stamping `compiler_id` and `sm`.
pub fn external_stage_target(config: &NakCompileConfig) -> ExternalStageTarget {
    ExternalStageTarget::new(
        format!("crnp-v2-{:#018x}", config.compiler_id),
        format!("nv-sm{}", config.sm),
    )
}

/// Compiles `bundle` through [`ShaderModuleBundle::compile_with_external`] using
/// `backend` and encodes every deduplicated stage into a verified `CRNP` v2 archive.
pub fn compile_bundle_to_crnp_v2(
    bundle: &ShaderModuleBundle,
    config: &NakCompileConfig,
    backend: &mut impl NakBackend,
) -> Result<(Vec<u8>, PrecompileSummary), String> {
    compile_bundles_to_crnp_v2(&[bundle], None, config, backend)
}

/// Compiles a Cranpose `ShaderManifest` JSON file (emitted by a Cranpose app's
/// `build.rs` with `shader-manifest`), optionally merged with the built-in Cranpose
/// framework bundle, through `cranpose-shader-precompile::external` into `CRNP` v2.
pub fn compile_manifest_to_crnp_v2(
    manifest_path: &Path,
    include_framework: bool,
    config: &NakCompileConfig,
    backend: &mut impl NakBackend,
) -> Result<(Vec<u8>, PrecompileSummary), String> {
    let manifest = load_shader_manifest(manifest_path)?;
    let cfg = ManifestBundleConfig {
        target: PrecompileTarget::External,
        strict: false,
        ..ManifestBundleConfig::default()
    };
    let prepared = prepare_manifest_bundles(
        &manifest,
        "cranos_manifest_runtime",
        "cranos_manifest_modules",
        &cfg,
    )?;

    let framework = include_framework.then(|| build_framework_bundle(true));
    let mut module_bundles: Vec<&ShaderModuleBundle> = Vec::with_capacity(2);
    if let Some(ref fw) = framework {
        module_bundles.push(fw);
    }
    module_bundles.push(&prepared.module_bundle);

    compile_bundles_to_crnp_v2(
        &module_bundles,
        Some(&prepared.runtime_bundle),
        config,
        backend,
    )
}

/// Invokes [`ShaderModuleBundle::build_into_with_external`] with the pinned NAK backend
/// so build scripts can directly embed precompiled `CRNV` stage artifacts.
pub fn build_bundle_rust_with_external(
    bundle: &ShaderModuleBundle,
    out_dir: &Path,
    config: &NakCompileConfig,
    backend: &mut impl NakBackend,
) -> Result<ModulePrecompileReport, String> {
    if !is_supported_sm(config.sm) {
        return Err(format!("unsupported NVIDIA SM target sm_{}", config.sm));
    }
    let target = external_stage_target(config);
    bundle.build_into_with_external(out_dir, &target, |input| {
        let spv_bytes = lower_stage_to_spirv(input)?;
        let compiled =
            backend.compile_spirv(config.sm, input.stage, &input.key.entry, &spv_bytes)?;
        let _ = validate_crnv_bytes(&compiled.crnv_bytes, config.sm, input.stage)?;
        Ok(ExternalStageOutput::BinaryWords {
            compiled_entry: input.key.entry.to_string(),
            bytes: compiled.crnv_bytes,
        })
    })
}

/// Compiles one or more [`ShaderModuleBundle`]s plus an optional [`RuntimeShaderBundle`]
/// through `cranpose-shader-precompile::external` into a single verified `CRNP` v2 archive.
pub fn compile_bundles_to_crnp_v2(
    module_bundles: &[&ShaderModuleBundle],
    runtime_bundle: Option<&RuntimeShaderBundle>,
    config: &NakCompileConfig,
    backend: &mut impl NakBackend,
) -> Result<(Vec<u8>, PrecompileSummary), String> {
    if !is_supported_sm(config.sm) {
        return Err(format!("unsupported NVIDIA SM target sm_{}", config.sm));
    }
    if config.compiler_id == 0 {
        return Err(String::from("compiler_id must be non-zero"));
    }

    let target = external_stage_target(config);
    let mut entries_by_key: BTreeMap<CrnpStageKey, Vec<u8>> = BTreeMap::new();
    let mut stages_summary: Vec<StageCompileSummary> = Vec::new();
    let mut total_spills = 0u32;

    if let Some(ref dir) = config.out_dir {
        fs::create_dir_all(dir)
            .map_err(|err| format!("create output dir `{}` failed: {err}", dir.display()))?;
    }

    for bundle in module_bundles {
        let mut stage_meta: Vec<(String, CompiledStageKind, CrnvHeaderSummary, u32)> = Vec::new();
        let compiled_stages = bundle.compile_with_external(&target, |input| {
            let spv_bytes = lower_stage_to_spirv(input)?;
            let compiled =
                backend.compile_spirv(config.sm, input.stage, &input.key.entry, &spv_bytes)?;
            let header = validate_crnv_bytes(&compiled.crnv_bytes, config.sm, input.stage)?;
            stage_meta.push((
                input.name.to_owned(),
                input.stage,
                header,
                compiled.spills_mem,
            ));
            Ok(ExternalStageOutput::BinaryWords {
                compiled_entry: input.key.entry.to_string(),
                bytes: compiled.crnv_bytes,
            })
        })?;

        if compiled_stages.len() != stage_meta.len() {
            return Err(String::from(
                "external stage metadata count drifted from compiled stages",
            ));
        }

        for ((stage_key, stage_data), (module_name, kind, header, spills)) in
            compiled_stages.into_iter().zip(stage_meta)
        {
            let bytes = match stage_data.payload {
                PrecompiledStagePayload::BinaryWords(PrecompiledWords::Plain(words)) => {
                    words.into_owned()
                }
                PrecompiledStagePayload::BinaryWords(PrecompiledWords::Packed(packed)) => {
                    return Err(format!(
                        "unexpected packed binary words ({} B) for `{module_name}::{}`",
                        packed.len(),
                        stage_key.entry
                    ));
                }
                other => {
                    return Err(format!(
                        "unexpected non-binary external payload for `{module_name}::{}`: {other:?}",
                        stage_key.entry
                    ));
                }
            };
            let crnp_key = CrnpStageKey {
                source_hash: stage_key.source_hash,
                overrides_hash: stage_key.overrides_hash,
                entry_hash: fnv1a64(stage_key.entry.as_bytes()),
            };
            record_stage_blob(
                &mut entries_by_key,
                &mut stages_summary,
                &mut total_spills,
                config.out_dir.as_deref(),
                StageRecord {
                    module: module_name,
                    kind,
                    entry: stage_key.entry.into_owned(),
                    key: crnp_key,
                    crnv: header,
                    spills_mem: spills,
                    bytes,
                },
            )?;
        }
    }

    if let Some(rt_bundle) = runtime_bundle {
        let mut rt_meta: Vec<(String, CrnpStageKey, CrnvHeaderSummary, u32, Vec<u8>)> = Vec::new();
        let _compiled = rt_bundle.compile_with_external(|input| {
            for (kind, entry) in [
                (CompiledStageKind::Vertex, "fullscreen_vs"),
                (CompiledStageKind::Fragment, "effect_fs"),
            ] {
                let spv_bytes = lower_runtime_shader_entry_to_spirv(input, kind, entry)?;
                let compiled = backend.compile_spirv(config.sm, kind, entry, &spv_bytes)?;
                let header = validate_crnv_bytes(&compiled.crnv_bytes, config.sm, kind)?;
                let crnp_key = CrnpStageKey {
                    source_hash: input.source_hash,
                    overrides_hash: input.overrides_hash,
                    entry_hash: fnv1a64(entry.as_bytes()),
                };
                rt_meta.push((
                    input.name.to_owned(),
                    crnp_key,
                    header,
                    compiled.spills_mem,
                    compiled.crnv_bytes,
                ));
            }
            // Return the fragment stage CRNV as the RuntimeShaderBundle external payload.
            let frag_bytes = rt_meta
                .last()
                .map(|(_, _, _, _, b)| b.clone())
                .ok_or_else(|| String::from("missing fragment stage output"))?;
            Ok(ExternalShaderOutput::BinaryWords {
                vertex_entry: String::from("fullscreen_vs"),
                fragment_entry: String::from("effect_fs"),
                bytes: frag_bytes,
            })
        })?;

        for (module_name, crnp_key, header, spills, bytes) in rt_meta {
            let (kind, entry) =
                if header.mesa_stage == expected_mesa_stage(CompiledStageKind::Vertex) {
                    (CompiledStageKind::Vertex, String::from("fullscreen_vs"))
                } else {
                    (CompiledStageKind::Fragment, String::from("effect_fs"))
                };
            record_stage_blob(
                &mut entries_by_key,
                &mut stages_summary,
                &mut total_spills,
                config.out_dir.as_deref(),
                StageRecord {
                    module: module_name,
                    kind,
                    entry,
                    key: crnp_key,
                    crnv: header,
                    spills_mem: spills,
                    bytes,
                },
            )?;
        }
    }

    let pack_refs: Vec<(CrnpStageKey, &[u8])> = entries_by_key
        .iter()
        .map(|(&k, v)| (k, v.as_slice()))
        .collect();
    let unique_blobs: BTreeSet<&[u8]> = entries_by_key.values().map(Vec::as_slice).collect();
    let pack = encode_crnp_v2_pack(config.sm, config.compiler_id, &pack_refs);

    let parsed_hdr = crnp_header(&pack)
        .ok_or_else(|| String::from("internal error: generated CRNP v2 failed header check"))?;
    if parsed_hdr.version != 2
        || parsed_hdr.sm != config.sm
        || parsed_hdr.compiler_id != config.compiler_id
        || parsed_hdr.entry_count != entries_by_key.len()
    {
        return Err(String::from(
            "internal error: generated CRNP v2 header mismatch",
        ));
    }
    for (&key, expected) in &entries_by_key {
        let found = lookup_crnp_key(&pack, key)
            .ok_or_else(|| format!("internal error: missing key {key:?} in generated CRNP v2"))?;
        if found != expected.as_slice() {
            return Err(format!(
                "internal error: payload mismatch for key {key:?} in generated CRNP v2"
            ));
        }
    }

    let summary = PrecompileSummary {
        sm: config.sm,
        compiler_id: config.compiler_id,
        stage_count: entries_by_key.len(),
        unique_blobs: unique_blobs.len(),
        crnp_bytes: pack.len(),
        total_spills,
        stages: stages_summary,
    };
    if let Some(ref dir) = config.out_dir {
        write_summary_manifest(dir, &summary)?;
    }
    Ok((pack, summary))
}

struct StageRecord {
    module: String,
    kind: CompiledStageKind,
    entry: String,
    key: CrnpStageKey,
    crnv: CrnvHeaderSummary,
    spills_mem: u32,
    bytes: Vec<u8>,
}

fn record_stage_blob(
    entries_by_key: &mut BTreeMap<CrnpStageKey, Vec<u8>>,
    stages_summary: &mut Vec<StageCompileSummary>,
    total_spills: &mut u32,
    out_dir: Option<&Path>,
    record: StageRecord,
) -> Result<(), String> {
    if let Some(dir) = out_dir {
        let filename = format!(
            "{}__{}__{}__{:016x}.crnv",
            sanitize_filename(&record.module),
            stage_cli_tag(record.kind),
            sanitize_filename(&record.entry),
            record.key.overrides_hash
        );
        let path = dir.join(filename);
        fs::write(&path, &record.bytes)
            .map_err(|err| format!("write `{}` failed: {err}", path.display()))?;
    }
    if let Some(existing) = entries_by_key.get(&record.key)
        && existing == &record.bytes
    {
        return Ok(());
    }
    let total_bytes = record.bytes.len();
    *total_spills = total_spills.saturating_add(record.spills_mem);
    entries_by_key.insert(record.key, record.bytes);
    stages_summary.push(StageCompileSummary {
        module: record.module,
        stage: stage_cli_tag(record.kind),
        entry: record.entry,
        key: record.key,
        crnv: record.crnv,
        spills_mem: record.spills_mem,
        total_bytes,
    });
    Ok(())
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn write_summary_manifest(out_dir: &Path, summary: &PrecompileSummary) -> Result<(), String> {
    let entries: Vec<serde_json::Value> = summary
        .stages
        .iter()
        .map(|s| {
            serde_json::json!({
                "module": s.module,
                "stage": s.stage,
                "entry": s.entry,
                "source_hash": format!("{:#018x}", s.key.source_hash),
                "overrides_hash": format!("{:#018x}", s.key.overrides_hash),
                "entry_hash": format!("{:#018x}", s.key.entry_hash),
                "sm": s.crnv.sm,
                "num_gprs": s.crnv.num_gprs,
                "hdr_bytes": s.crnv.hdr_bytes,
                "code_bytes": s.crnv.code_bytes,
                "const_bytes": s.crnv.const_bytes,
                "spills_mem": s.spills_mem,
                "total_bytes": s.total_bytes,
            })
        })
        .collect();
    let manifest = serde_json::json!({
        "format": "crnp-v2",
        "sm": summary.sm,
        "compiler_id": format!("{:#018x}", summary.compiler_id),
        "stage_count": summary.stage_count,
        "unique_blobs": summary.unique_blobs,
        "crnp_bytes": summary.crnp_bytes,
        "total_spills": summary.total_spills,
        "stages": entries,
    });
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|err| format!("serialize manifest failed: {err}"))?;
    let path = out_dir.join("manifest.json");
    fs::write(&path, json).map_err(|err| format!("write `{}` failed: {err}", path.display()))
}
