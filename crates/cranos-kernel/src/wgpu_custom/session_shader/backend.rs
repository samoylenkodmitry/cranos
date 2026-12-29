use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::write_nak_sm_mismatch_err_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_nak_compile_script_into;
use cranos_runtime::ring3_shader_compiler::Ring3CompilerPolicy;
use cranos_runtime::shader_handles::{ShaderRegistryError, fnv1a64};
use cranos_runtime::wgsl_pipeline::{
    ShaderStage, ValidatedWgslRequest, WgslPipelineError, bind_session_shader_into,
};

use crate::nvgpu_3d;
use crate::nvgpu_exec;

use super::super::shader_pack::{
    RegistryStagePayload, reclaim_uploaded_stage, reclaim_uploaded_stages, upload_crnv_blob_parsed,
    with_shader_registry,
};
use super::super::wgsl_compiler;

pub(super) struct CompileOutput {
    pub(super) crnv: Vec<u8>,
    pub(super) backend: &'static str,
    pub(super) guest_arena_before: u64,
    pub(super) guest_arena_after: u64,
    pub(super) active_builders_after: usize,
    pub(super) linux_guest_boots: u64,
    pub(super) ring3_bytes_before: u64,
    pub(super) ring3_bytes_after: u64,
    pub(super) reclaimed: bool,
}

pub(super) fn compile_spirv_via_trusted_backend(
    target_sm: u32,
    stage: ShaderStage,
    entry: &str,
    spirv: &[u8],
) -> Result<CompileOutput, WgslPipelineError> {
    if crate::shader_compiler_ring3::is_installed() {
        let guest_arena_before = crate::mem::vm_arena_used_bytes() as u64;
        let boots_before = crate::build_service::linux_guest_boots();
        let ring3 = crate::shader_compiler_ring3::compile_spirv_ring3(
            target_sm,
            stage,
            entry,
            spirv,
            Ring3CompilerPolicy::default(),
        )?;
        let guest_arena_after = crate::mem::vm_arena_used_bytes() as u64;
        let active_builders_after = crate::build_service::active_linux_builders();
        let linux_guest_boots = crate::build_service::linux_guest_boots();
        let reclaimed = ring3.ring3_bytes_after == ring3.ring3_bytes_before
            && guest_arena_after == guest_arena_before
            && active_builders_after == 0
            && linux_guest_boots == boots_before;
        return Ok(CompileOutput {
            crnv: ring3.crnv,
            backend: "ring3_nak",
            guest_arena_before,
            guest_arena_after,
            active_builders_after,
            linux_guest_boots,
            ring3_bytes_before: ring3.ring3_bytes_before,
            ring3_bytes_after: ring3.ring3_bytes_after,
            reclaimed,
        });
    }
    let guest_arena_before = crate::mem::vm_arena_used_bytes() as u64;
    let ring3_bytes_before = crate::process::allocated() as u64;
    let backend = crate::build_service::active_linux_guest_backend().unwrap_or("none");
    let crnv = run_nak_builder_guest(target_sm, stage, entry, spirv)?;
    let guest_arena_after = crate::mem::vm_arena_used_bytes() as u64;
    let ring3_bytes_after = crate::process::allocated() as u64;
    let active_builders_after = crate::build_service::active_linux_builders();
    let linux_guest_boots = crate::build_service::linux_guest_boots();
    let reclaimed = guest_arena_after == guest_arena_before && active_builders_after == 0;
    Ok(CompileOutput {
        crnv,
        backend,
        guest_arena_before,
        guest_arena_after,
        active_builders_after,
        linux_guest_boots,
        ring3_bytes_before,
        ring3_bytes_after,
        reclaimed,
    })
}

fn run_nak_builder_guest(
    target_sm: u32,
    stage: ShaderStage,
    entry: &str,
    spirv: &[u8],
) -> Result<Vec<u8>, WgslPipelineError> {
    let stage_arg = stage.nak_arg();
    let mut script = String::new();
    write_nak_compile_script_into(&mut script, target_sm, stage_arg, entry);
    let files = [(".cmd.sh", script.as_bytes()), ("stage.spv", spirv)];
    let output = crate::build_service::run_workspace_sync(
        crate::build_service::WorkspaceRequest::with_defaults(
            cranos_runtime::builder::BuildBackend::LinuxGuest,
            &files,
        ),
    )
    .map_err(WgslPipelineError::BuilderCompilationFailed)?;
    let crnv = cranos_runtime::builder::select_named_output(&output.out_files, "stage.crnv")
        .map_err(|_| {
            WgslPipelineError::BuilderCompilationFailed(String::from(
                "builder guest did not emit stage.crnv",
            ))
        })?;
    let parsed = nvgpu_3d::parse_crnv(crnv).ok_or_else(|| {
        WgslPipelineError::BuilderCompilationFailed(String::from(
            "builder guest emitted malformed CRNV binary",
        ))
    })?;
    if parsed.sm != target_sm {
        let mut msg = String::with_capacity(64);
        write_nak_sm_mismatch_err_into(&mut msg, parsed.sm, target_sm);
        return Err(WgslPipelineError::BuilderCompilationFailed(msg));
    }
    Ok(crnv.to_vec())
}

pub(super) fn bind_crnv_session_stage(
    validated: &ValidatedWgslRequest<'_>,
    naga_hash: Option<u64>,
    crnv: &[u8],
    shadow_frag: Option<wgsl_compiler::CompiledFragmentShadow>,
) -> Result<(u64, u64, u64, u64), WgslPipelineError> {
    let parsed = nvgpu_3d::parse_crnv(crnv).ok_or(WgslPipelineError::Registry(
        ShaderRegistryError::InvalidCrnvBlob,
    ))?;
    let uploaded = if nvgpu_exec::is_compute_ready() {
        upload_crnv_blob_parsed(&parsed)
    } else {
        None
    };
    let mut stage_slot = Some(uploaded);
    let mut shadow_slot = shadow_frag.map(Arc::new);
    let crnv_len = crnv.len();
    let validated = ValidatedWgslRequest {
        source: "",
        ..*validated
    };
    let mut pack_scratch = Vec::new();
    let bind_res = with_shader_registry(|reg| {
        bind_session_shader_into(reg, &validated, naga_hash, crnv, &mut pack_scratch, |_| {
            Ok::<RegistryStagePayload, WgslPipelineError>(RegistryStagePayload {
                uploaded: stage_slot.take().flatten(),
                shadow_frag: shadow_slot.take(),
                crnv_bytes: crnv_len,
            })
        })
    });
    if let Some(Some(unused_stage)) = stage_slot {
        reclaim_uploaded_stage(unused_stage);
    }
    let (binding, reclaimed) = match bind_res {
        Ok(Ok(pair)) => pair,
        Ok(Err(err)) => return Err(err),
        Err(msg) => {
            return Err(WgslPipelineError::BuilderCompilationFailed(String::from(
                msg,
            )));
        }
    };
    reclaim_uploaded_stages(reclaimed);
    let crnp_fnv1a64 = fnv1a64(&pack_scratch);
    Ok((
        binding.pack_id.raw(),
        binding.handle.id(),
        binding.compiler_id,
        crnp_fnv1a64,
    ))
}
