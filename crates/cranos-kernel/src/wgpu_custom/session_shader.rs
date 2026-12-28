// WGSL/SPIR-V trusted Ring-3/NAK session shader compiler bridge and surface execution.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d;
use crate::nvgpu_exec;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::write_nak_sm_mismatch_err_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    WgslHttpResponseView, WgslSessionCompileResponseView, format_debug_err, format_display_err,
    write_nak_compile_script_into, write_wgsl_session_response_into,
};
use cranos_runtime::ring3_shader_compiler::Ring3CompilerPolicy;
use cranos_runtime::shader_handles::{
    OpaqueShaderHandle, ShaderRegistryError, SurfaceId, SurfaceScope, fnv1a64,
};
use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, WgslCompileRequest, WgslPipelineError,
    bind_session_shader_into, parse_compile_wgsl_http_input, resolve_target_sm,
    validate_entry_identifier, validate_spirv_binary, validate_wgsl_request,
};

use super::device::create_gpu_context_for_surface;
use super::encoder::PassCmd;
use super::resources::{CranosRenderPipeline, TextureInner};
use super::shader_pack::{
    MAX_SHADER_PACK_BYTES, RegistryStagePayload, authorize_shadow_fragment, read_volume_or_esp,
    reclaim_uploaded_stage, reclaim_uploaded_stages, registry_err_msg, upload_crnv_blob_parsed,
    with_shader_registry,
};
use super::state::{GLOBAL_STATS, record_cross_surface_denial};
use super::wgsl_compiler;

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

struct TrustedCompilerResult {
    crnv: Vec<u8>,
    backend: &'static str,
    guest_arena_before: u64,
    guest_arena_after: u64,
    active_builders_after: usize,
    linux_guest_boots: u64,
    ring3_bytes_before: u64,
    ring3_bytes_after: u64,
    reclaimed: bool,
}

fn compile_spirv_via_trusted_backend(
    target_sm: u32,
    stage: ShaderStage,
    entry: &str,
    spirv: &[u8],
) -> Result<TrustedCompilerResult, WgslPipelineError> {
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
        return Ok(TrustedCompilerResult {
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
    Ok(TrustedCompilerResult {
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

fn bind_crnv_session_stage(
    validated: &cranos_runtime::wgsl_pipeline::ValidatedWgslRequest<'_>,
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
    let validated = cranos_runtime::wgsl_pipeline::ValidatedWgslRequest {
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
    let validated = cranos_runtime::wgsl_pipeline::ValidatedWgslRequest {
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

pub(super) fn execute_session_shader_shadow_pass(
    device_surface: SurfaceScope,
    rt: &TextureInner,
    cmds: &[PassCmd],
) {
    let mut cur_fs_handle: Option<OpaqueShaderHandle> = None;
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                cur_fs_handle = if p.owner_surface == device_surface {
                    p.fs_handle
                } else {
                    None
                };
            }
            PassCmd::Draw { .. } | PassCmd::DrawIndexed { .. } => {
                if let Some(fs_h) = cur_fs_handle
                    && let Some(frag) = authorize_shadow_fragment(fs_h, device_surface)
                    && let Ok(mut sh) = rt.shadow.lock()
                {
                    frag.render_rgba8(rt.width, rt.height, &mut sh, rt.pitch_bytes as usize);
                }
            }
            _ => {}
        }
    }
}

pub struct SessionShaderRenderResult {
    pub surface_id: u64,
    pub handle_id: u64,
    pub compiler_id: u64,
    pub sm: u32,
    pub crnv_bytes: usize,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub non_blank_px: usize,
    pub unique_colors: usize,
    pub corner: [u8; 4],
    pub center: [u8; 4],
    pub frame_fnv1a64: u64,
    pub hw_0xc597: bool,
    pub render_passes: u64,
    pub draws: u64,
}

const SESSION_FULLSCREEN_VS_WGSL: &str = "\
@vertex fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {\n\
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;\n\
    let y = f32(idx & 2u) * 2.0 - 1.0;\n\
    return vec4<f32>(x, y, 0.0, 1.0);\n\
}\n";

pub fn render_session_shader_for_surface(
    surface_id: u64,
    handle_id: u64,
    width: u32,
    height: u32,
) -> Result<SessionShaderRenderResult, String> {
    let sid = SurfaceId::new(surface_id)
        .ok_or_else(|| String::from("session shader render requires a non-zero surface_id"))?;
    let w = width.clamp(1, 512);
    let h = height.clamp(1, 512);

    let (handle, attr, shadow_frag, crnv_bytes) = match with_shader_registry(|reg| {
        reg.lookup_owned_handle(handle_id, SurfaceScope::Surface(sid))
            .map(|(h, &a, p)| (h, a, p.shadow_frag.clone(), p.crnv_bytes))
    }) {
        Ok(Ok(quad)) => quad,
        Ok(Err(err)) => {
            if matches!(
                err,
                ShaderRegistryError::CrossSurfaceAccessDenied { .. }
                    | ShaderRegistryError::InvalidOrRevokedHandle
            ) {
                record_cross_surface_denial();
            }
            return Err(String::from(registry_err_msg(err)));
        }
        Err(msg) => return Err(String::from(msg)),
    };

    let Some(frag) = shadow_frag else {
        return Err(String::from(
            "session shader render requires a compiled fragment shader handle",
        ));
    };

    let (_inst, _adp, device, queue) = create_gpu_context_for_surface(surface_id)?;
    let vs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cranos_session_fullscreen_vs"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(SESSION_FULLSCREEN_VS_WGSL)),
    });
    let fs_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cranos_session_wgsl_fs"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(frag.wgsl_source())),
    });
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("cranos_session_shader_pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs_mod,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_mod,
            entry_point: Some(frag.entry()),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let bound_fs = pipe
        .as_custom::<CranosRenderPipeline>()
        .and_then(|p| p.fs_handle);
    if bound_fs != Some(handle) {
        return Err(String::from(
            "session shader pipeline did not bind the authorized opaque handle",
        ));
    }

    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cranos_session_shader_rt"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = rt.create_view(&wgpu::TextureViewDescriptor::default());
    let bpr = (w * 4).div_ceil(256) * 256;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cranos_session_shader_readback"),
        size: u64::from(bpr) * u64::from(h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let passes_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let draws_before = GLOBAL_STATS.draws.load(Ordering::Relaxed);
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cranos_session_shader_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &rt,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc.finish()]);
    let render_passes = GLOBAL_STATS
        .render_passes
        .load(Ordering::Relaxed)
        .saturating_sub(passes_before);
    let draws = GLOBAL_STATS
        .draws
        .load(Ordering::Relaxed)
        .saturating_sub(draws_before);

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("session shader readback map: ", &e))?;
    let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
    let row_bytes = (w as usize) * 4;
    for y in 0..(h as usize) {
        let src_off = y * (bpr as usize);
        let dst_off = y * row_bytes;
        if let Some(src) = mapped.get(src_off..src_off + row_bytes) {
            rgba[dst_off..dst_off + row_bytes].copy_from_slice(src);
        }
    }
    drop(mapped);
    staging.unmap();

    let mut non_blank_px = 0usize;
    let mut palette_seen: Vec<u32> = Vec::with_capacity(64);
    for px in rgba.as_chunks::<4>().0 {
        if px[0] != 0 || px[1] != 0 || px[2] != 0 {
            non_blank_px += 1;
        }
        let packed = u32::from_le_bytes(*px);
        if palette_seen.len() < 4096
            && let Err(pos) = palette_seen.binary_search(&packed)
        {
            palette_seen.insert(pos, packed);
        }
    }
    let corner = [
        rgba.first().copied().unwrap_or(0),
        rgba.get(1).copied().unwrap_or(0),
        rgba.get(2).copied().unwrap_or(0),
        rgba.get(3).copied().unwrap_or(0),
    ];
    let center_idx = ((h as usize / 2) * (w as usize) + (w as usize / 2)) * 4;
    let center = [
        rgba.get(center_idx).copied().unwrap_or(0),
        rgba.get(center_idx + 1).copied().unwrap_or(0),
        rgba.get(center_idx + 2).copied().unwrap_or(0),
        rgba.get(center_idx + 3).copied().unwrap_or(0),
    ];
    let frame_fnv1a64 = nvgpu_3d::fnv1a64(&rgba);
    let hw_0xc597 = nvgpu_exec::is_compute_ready();
    Ok(SessionShaderRenderResult {
        surface_id,
        handle_id,
        compiler_id: attr.compiler_id,
        sm: attr.target_sm,
        crnv_bytes,
        width: w,
        height: h,
        rgba,
        non_blank_px,
        unique_colors: palette_seen.len(),
        corner,
        center,
        frame_fnv1a64,
        hw_0xc597,
        render_passes,
        draws,
    })
}
