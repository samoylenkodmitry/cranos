use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    WgslHttpResponseView, WgslSessionCompileResponseView, format_display_err,
    write_wgsl_session_response_into,
};
use cranos_runtime::shader_handles::{SurfaceId, fnv1a64};
use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, ValidatedWgslRequest, WgslCompileRequest, WgslPipelineError,
    parse_compile_wgsl_http_input, resolve_target_sm, validate_entry_identifier,
    validate_spirv_binary, validate_wgsl_request,
};

use super::super::shader_pack::{MAX_SHADER_PACK_BYTES, read_volume_or_esp};
use super::super::wgsl_compiler;
use super::backend::{bind_crnv_session_stage, compile_spirv_via_trusted_backend};

/// Result metadata from compiling live WGSL source via SPIR-V and Mesa NAK into a
/// surface-scoped `ShaderPackScope::Session` archive and opaque handle.
#[derive(Clone, Debug)]
pub struct CompiledWgslSessionShader {
    pub pack_id: u64,
    pub handle_id: u64,
    pub surface_id: u64,
    pub sm: u32,
    pub wgsl_hash: u64,
    pub naga_hash: u64,
    pub compiler_id: u64,
    pub spirv_bytes: usize,
    pub crnv_bytes: usize,
    pub crnv_fnv1a64: u64,
    pub crnp_fnv1a64: u64,
    pub stage: ShaderStage,
    pub entry: String,
    pub policy: ShaderCompilePolicy,
    pub guest_backend: &'static str,
    pub guest_reclaimed: bool,
    pub guest_arena_before: u64,
    pub guest_arena_after: u64,
    pub active_builders_after: usize,
    pub linux_guest_boots: u64,
    pub ring3_bytes_before: u64,
    pub ring3_bytes_after: u64,
}

/// Validates WGSL source and lowers it to verified SPIR-V 1.3 bytes via in-kernel `naga`.
#[allow(dead_code)]
pub fn wgsl_to_spirv(
    source: &str,
    stage: &str,
    entry: &str,
    policy: ShaderCompilePolicy,
) -> Result<(Vec<u8>, u64), WgslPipelineError> {
    let parsed_stage = ShaderStage::parse(stage)?;
    let lowered = wgsl_compiler::compile_wgsl_to_spirv(source, parsed_stage, entry, policy)?;
    Ok((lowered.spirv, lowered.naga_hash))
}

/// Compiles live WGSL shader source through in-kernel `naga` validation/policy checking,
/// lowers it to SPIR-V 1.3, compiles SPIR-V inside the ephemeral Linux SVM builder guest via
/// `cranos-nak-compile`, stamps `expected_compiler_id()`, and binds the resulting `CRNP` v2 pack
/// and opaque handle exclusively to `surface_id`.
pub fn compile_wgsl_in_builder_guest(
    surface_id: u64,
    source: &str,
    stage: &str,
    entry: &str,
    requested_sm: Option<u32>,
    policy: ShaderCompilePolicy,
) -> Result<CompiledWgslSessionShader, WgslPipelineError> {
    let active_sm = crate::gpu_hal::active_nvidia_sm();
    let req = validate_wgsl_request(
        WgslCompileRequest {
            surface_id,
            source,
            stage,
            entry,
            requested_sm,
            policy,
        },
        active_sm,
    )?;
    let lowering =
        wgsl_compiler::compile_wgsl_to_spirv(req.source, req.stage, req.entry, req.policy)?;
    let compiled =
        compile_spirv_via_trusted_backend(req.target_sm, req.stage, req.entry, &lowering.spirv)?;
    let crnv_fnv1a64 = fnv1a64(&compiled.crnv);
    let (pack_id, handle_id, compiler_id, crnp_fnv1a64) = bind_crnv_session_stage(
        &req,
        Some(lowering.naga_hash),
        &compiled.crnv,
        lowering.shadow_frag,
    )?;
    Ok(CompiledWgslSessionShader {
        pack_id,
        handle_id,
        surface_id: req.owner.get(),
        sm: req.target_sm,
        wgsl_hash: req.wgsl_hash,
        naga_hash: lowering.naga_hash,
        compiler_id,
        spirv_bytes: lowering.spirv.len(),
        crnv_bytes: compiled.crnv.len(),
        crnv_fnv1a64,
        crnp_fnv1a64,
        stage: req.stage,
        entry: String::from(req.entry),
        policy: req.policy,
        guest_backend: compiled.backend,
        guest_reclaimed: compiled.reclaimed,
        guest_arena_before: compiled.guest_arena_before,
        guest_arena_after: compiled.guest_arena_after,
        active_builders_after: compiled.active_builders_after,
        linux_guest_boots: compiled.linux_guest_boots,
        ring3_bytes_before: compiled.ring3_bytes_before,
        ring3_bytes_after: compiled.ring3_bytes_after,
    })
}

/// Parses and executes a `POST /gpu/compile_wgsl` HTTP request, formatting the HTTP 200 JSON body
/// or returning a fail-closed [`WgslPipelineError`] for HTTP 422 JSON error serialization.
pub fn compile_wgsl_http_request(
    path_or_query: &str,
    body: &str,
) -> Result<String, WgslPipelineError> {
    let input = parse_compile_wgsl_http_input(path_or_query, body)?;
    let compiled = compile_wgsl_in_builder_guest(
        input.surface_id,
        &input.wgsl,
        &input.stage,
        &input.entry,
        input.sm,
        input.policy,
    )?;
    let mut out = String::with_capacity(560);
    write_wgsl_session_response_into(
        &mut out,
        &WgslSessionCompileResponseView {
            base: WgslHttpResponseView {
                pack_id: compiled.pack_id,
                surface_id: compiled.surface_id,
                sm: compiled.sm,
                stage_arg: compiled.stage.nak_arg(),
                entry: &compiled.entry,
                policy_str: compiled.policy.as_str(),
                wgsl_hash: compiled.wgsl_hash,
                naga_hash: compiled.naga_hash,
                compiler_id: compiled.compiler_id,
                spirv_bytes: compiled.spirv_bytes,
                crnv_bytes: compiled.crnv_bytes,
            },
            handle_id: compiled.handle_id,
            guest_backend: compiled.guest_backend,
            guest_reclaimed: compiled.guest_reclaimed,
            guest_arena_before: compiled.guest_arena_before,
            guest_arena_after: compiled.guest_arena_after,
            active_builders_after: compiled.active_builders_after,
            linux_guest_boots: compiled.linux_guest_boots,
            ring3_bytes_before: compiled.ring3_bytes_before,
            ring3_bytes_after: compiled.ring3_bytes_after,
            crnv_fnv1a64: compiled.crnv_fnv1a64,
            crnp_fnv1a64: compiled.crnp_fnv1a64,
        },
    );
    Ok(out)
}

/// Compiles one SPIR-V shader binary via the standalone Ring-3 NAK compiler process
/// (falling back to the ephemeral Linux guest only when no Ring-3 compiler ELF is installed),
/// verifies the returned `CRNV` header and SM target, wraps it into a `CRNP` v2 archive bound to
/// `expected_compiler_id()`, and registers it strictly in `ShaderPackScope::Session` owned by
/// `surface_id`.
pub fn compile_spirv_in_builder_guest(
    surface_id: u64,
    wgsl_hash: u64,
    stage: &str,
    entry: &str,
    requested_sm: Option<u32>,
    spirv: &[u8],
) -> Result<(u64, u32, usize), String> {
    let owner = SurfaceId::new(surface_id)
        .ok_or_else(|| String::from("session shader compilation requires a non-zero surface_id"))?;
    let parsed_stage = ShaderStage::parse(stage).map_err(|e| format_display_err("", &e))?;
    validate_entry_identifier(entry).map_err(|e| format_display_err("", &e))?;
    let target_sm = resolve_target_sm(requested_sm, crate::gpu_hal::active_nvidia_sm())
        .map_err(|e| format_display_err("", &e))?;
    validate_spirv_binary(spirv, None, None, ShaderCompilePolicy::Standard)
        .map_err(|e| format_display_err("", &e))?;
    let compiled = compile_spirv_via_trusted_backend(target_sm, parsed_stage, entry, spirv)
        .map_err(|e| format_display_err("", &e))?;
    let validated = ValidatedWgslRequest {
        owner,
        source: "",
        wgsl_hash,
        stage: parsed_stage,
        entry,
        target_sm,
        policy: ShaderCompilePolicy::Standard,
    };
    let (pack_id, _, _, _) = bind_crnv_session_stage(&validated, None, &compiled.crnv, None)
        .map_err(|e| format_display_err("", &e))?;
    Ok((pack_id, target_sm, compiled.crnv.len()))
}

/// Reads a SPIR-V shader file from ext4 or ESP and compiles it for `surface_id` in the
/// ephemeral builder guest.
pub fn compile_spirv_from_path(
    surface_id: u64,
    path: &str,
    wgsl_hash: u64,
    stage: &str,
    entry: &str,
    requested_sm: Option<u32>,
) -> Result<(u64, u32, usize), String> {
    if SurfaceId::new(surface_id).is_none() {
        return Err(String::from(
            "session shader compilation requires a non-zero surface_id",
        ));
    }
    ShaderStage::parse(stage).map_err(|e| format_display_err("", &e))?;
    validate_entry_identifier(entry).map_err(|e| format_display_err("", &e))?;
    let target_sm = resolve_target_sm(requested_sm, crate::gpu_hal::active_nvidia_sm())
        .map_err(|e| format_display_err("", &e))?;
    let spirv = read_volume_or_esp(path, MAX_SHADER_PACK_BYTES)?;
    compile_spirv_in_builder_guest(surface_id, wgsl_hash, stage, entry, Some(target_sm), &spirv)
}
