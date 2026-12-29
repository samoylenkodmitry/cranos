use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d;
use crate::nvgpu_3d_shaders;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_display_err;
use cranos_runtime::shader_handles::{ShaderPackScope, SurfaceScope};

use super::super::device::create_gpu_context_for_surface;
use super::super::resources::CranosRenderPipeline;
use super::super::shader_pack::{
    SurfaceShaderGuard, allocate_probe_surface_id, authorize_stage_handle, expected_compiler_id,
    register_shader_pack_for_surface, revoke_surface_shaders, with_shader_registry,
};
use super::super::state::{GLOBAL_STATS, clear_last_render_err};
use super::denied_vectors::{BackdropProbeRefs, run_denied_vector_checks};
use super::report::WgpuBackdropIsolationReport;
use super::texture::create_scoped_backdrop_texture;
use super::wgsl_fixtures::{VALID_PASS0_WGSL, VALID_PASS1_WGSL, run_wgsl_validation_checks};

fn create_backdrop_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    frag_entry: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("bd_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(frag_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn register_backdrop_shader_pack(
    surface_id: u64,
    pass0_hash: u64,
    pass1_hash: u64,
) -> Result<(), String> {
    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let vs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let fs_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        active_sm,
        4,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
    );
    let pack_entries = [
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass0_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_vs"),
            },
            vs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass0_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_tint_fs"),
            },
            fs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass1_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_vs"),
            },
            vs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass1_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_offset_fs"),
            },
            fs_crnv.as_slice(),
        ),
    ];
    let pack = nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &pack_entries);
    let _ = register_shader_pack_for_surface(ShaderPackScope::Session, surface_id, &pack)
        .map_err(String::from)?;
    Ok(())
}

/// Exercises real in-kernel `naga` trusted-WGSL backdrop validation (<= 256 B uniform cap,
/// zero storage writes/atomics/compute) and `wgpu::custom` scoped-backdrop texture isolation
/// (denied `copy_texture_to_buffer`, denied texture laundering, denied compute exfiltration,
/// denied GPU timestamp/occlusion queries, and per-surface opaque handle revocation).
pub fn run_wgpu_backdrop_isolation_checks() -> Result<WgpuBackdropIsolationReport, String> {
    let wgsl = run_wgsl_validation_checks()?;

    let surface_a = allocate_probe_surface_id();
    let surface_b = allocate_probe_surface_id();
    let _guard_a = SurfaceShaderGuard(surface_a.get());
    let _guard_b = SurfaceShaderGuard(surface_b.get());
    let handles_baseline = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);

    register_backdrop_shader_pack(surface_a.get(), wgsl.pass0_hash, wgsl.pass1_hash)?;

    let (_inst_a, _adp_a, device_a, queue_a) = create_gpu_context_for_surface(surface_a.get())?;
    let mod0 = naga::front::wgsl::parse_str(VALID_PASS0_WGSL)
        .map_err(|e| format_display_err("parse pass0: ", &e))?;
    let mod1 = naga::front::wgsl::parse_str(VALID_PASS1_WGSL)
        .map_err(|e| format_display_err("parse pass1: ", &e))?;
    let sh0 = device_a.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bd-pass0"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod0)),
    });
    let sh1 = device_a.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bd-pass1"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod1)),
    });

    let pipe0 = create_backdrop_pipeline(&device_a, "bd-pipe0", &sh0, "bd_tint_fs");
    let pipe1 = create_backdrop_pipeline(&device_a, "bd-pipe1", &sh1, "bd_offset_fs");

    let ping_tex = create_scoped_backdrop_texture(
        &device_a,
        "scoped-bd-ping",
        32,
        32,
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .map_err(String::from)?;
    let pong_tex = create_scoped_backdrop_texture(
        &device_a,
        "scoped-bd-pong",
        32,
        32,
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .map_err(String::from)?;
    let ping_view = ping_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let pong_view = pong_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bgl = device_a.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bd-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let bg_ping = device_a.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bd-bg-ping"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&ping_view),
        }],
    });

    // Execute 2 valid effect-agnostic scoped backdrop passes (ping -> pong).
    let rp_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let mut enc = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-pass-0"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &ping_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.9,
                        g: 0.1,
                        b: 0.8,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe0);
        p.draw(0..3, 0..1);
    }
    {
        let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-pass-1"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &pong_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.2,
                        g: 0.6,
                        b: 0.9,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe1);
        p.set_bind_group(0, &bg_ping, &[]);
        p.draw(0..3, 0..1);
    }
    let _ = queue_a.submit([enc.finish()]);
    let scoped_passes_executed = GLOBAL_STATS
        .render_passes
        .load(Ordering::Relaxed)
        .saturating_sub(rp_before);

    let denied = run_denied_vector_checks(&BackdropProbeRefs {
        device: &device_a,
        queue: &queue_a,
        ping_tex: &ping_tex,
        pong_view: &pong_view,
        bg_ping: &bg_ping,
        pipe1: &pipe1,
    })?;

    // Cross-surface handle denial + clean teardown revocation.
    let cross_surface_denied = pipe0
        .as_custom::<CranosRenderPipeline>()
        .and_then(|p| p.fs_handle)
        .is_some_and(|h| authorize_stage_handle(h, SurfaceScope::Surface(surface_b)).is_none());
    clear_last_render_err();

    let _ = revoke_surface_shaders(surface_a.get());
    let _ = revoke_surface_shaders(surface_b.get());
    let handles_after = with_shader_registry(|reg| reg.handle_count()).unwrap_or(usize::MAX);
    let leaked_handles = handles_after.saturating_sub(handles_baseline);

    Ok(WgpuBackdropIsolationReport {
        trusted_wgsl_passes_accepted: wgsl.trusted_wgsl_passes_accepted,
        uniform_bytes_measured: wgsl.uniform_bytes,
        storage_write_rejected: wgsl.storage_write_rejected,
        atomics_rejected: wgsl.atomics_rejected,
        compute_rejected: wgsl.compute_rejected,
        oversized_uniform_rejected: wgsl.oversized_uniform_rejected,
        scoped_passes_executed,
        readback_denied: denied.readback_denied,
        laundering_copy_denied: denied.laundering_copy_denied,
        compute_exfil_denied: denied.compute_exfil_denied,
        query_denied: denied.query_denied,
        cross_surface_denied,
        leaked_handles,
    })
}
