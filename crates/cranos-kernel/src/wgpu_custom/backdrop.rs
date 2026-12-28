// Compositor-scoped backdrop textures and readback/query/storage-leak isolation checks.

use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d;
use crate::nvgpu_3d_shaders;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{format_debug_err, format_display_err};
use cranos_runtime::shader_handles::{ShaderPackScope, SurfaceScope};
use cranos_runtime::wgsl_pipeline::{ShaderCompilePolicy, ShaderStage};

use super::device::create_gpu_context_for_surface;
use super::resources::{CranosRenderPipeline, CranosTexture};
use super::shader_pack::{
    SurfaceShaderGuard, allocate_probe_surface_id, authorize_stage_handle, expected_compiler_id,
    register_shader_pack_for_surface, revoke_surface_shaders, with_shader_registry,
};
use super::state::{GLOBAL_STATS, clear_last_render_err};
use super::wgsl_compiler;

/// Allocates a compositor-scoped backdrop texture that forbids `COPY_SRC`, `STORAGE_BINDING`,
/// CPU readback, cross-texture laundering copies, compute pass sampling, and GPU queries.
pub fn create_scoped_backdrop_texture(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> Result<wgpu::Texture, &'static str> {
    if width == 0 || height == 0 {
        return Err("scoped backdrop texture requires non-zero dimensions");
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let ct = tex
        .as_custom::<CranosTexture>()
        .ok_or("texture is not a CranosTexture")?;
    ct.inner.scoped_backdrop.store(true, Ordering::Release);
    Ok(tex)
}

/// Structured live results of the `wgpu::custom` trusted-WGSL scoped backdrop isolation checks.
#[derive(Clone, Copy, Debug)]
pub struct WgpuBackdropIsolationReport {
    pub trusted_wgsl_passes_accepted: bool,
    pub uniform_bytes_measured: usize,
    pub storage_write_rejected: bool,
    pub atomics_rejected: bool,
    pub compute_rejected: bool,
    pub oversized_uniform_rejected: bool,
    pub scoped_passes_executed: u64,
    pub readback_denied: bool,
    pub laundering_copy_denied: bool,
    pub compute_exfil_denied: bool,
    pub query_denied: bool,
    pub cross_surface_denied: bool,
    pub leaked_handles: usize,
}

impl WgpuBackdropIsolationReport {
    /// Returns `true` when every trusted-WGSL and `wgpu::custom` backdrop isolation invariant passed.
    pub const fn all_ok(&self) -> bool {
        self.trusted_wgsl_passes_accepted
            && self.uniform_bytes_measured > 0
            && self.uniform_bytes_measured <= cranos_runtime::backdrop_effect::MAX_UNIFORM_BYTES
            && self.storage_write_rejected
            && self.atomics_rejected
            && self.compute_rejected
            && self.oversized_uniform_rejected
            && self.scoped_passes_executed == 2
            && self.readback_denied
            && self.laundering_copy_denied
            && self.compute_exfil_denied
            && self.query_denied
            && self.cross_surface_denied
            && self.leaked_handles == 0
    }
}

/// Exercises real in-kernel `naga` trusted-WGSL backdrop validation (<= 256 B uniform cap,
/// zero storage writes/atomics/compute) and `wgpu::custom` scoped-backdrop texture isolation
/// (denied `copy_texture_to_buffer`, denied texture laundering, denied compute exfiltration,
/// denied GPU timestamp/occlusion queries, and per-surface opaque handle revocation).
pub fn run_wgpu_backdrop_isolation_checks() -> Result<WgpuBackdropIsolationReport, String> {
    const VALID_PASS0_WGSL: &str = r#"
struct BackdropParams {
    tint: vec4<f32>,
    weights: vec4<f32>,
    bounds: vec4<f32>,
    extra: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: BackdropParams;
@vertex fn bd_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn bd_tint_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy * params.bounds.xy;
    let c = textureSample(backdrop_tex, backdrop_smp, uv);
    return vec4<f32>(mix(c.rgb, params.tint.rgb, params.weights.x), 1.0);
}
"#;
    const VALID_PASS1_WGSL: &str = r#"
struct OffsetParams {
    offset_uv: vec4<f32>,
    mix_coeff: vec4<f32>,
    clamp_box: vec4<f32>,
    pad: vec4<f32>,
};
@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var backdrop_smp: sampler;
@group(0) @binding(2) var<uniform> params: OffsetParams;
@vertex fn bd_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn bd_offset_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = clamp(pos.xy * params.clamp_box.xy + params.offset_uv.xy, vec2<f32>(0.0), vec2<f32>(1.0));
    let c = textureSample(backdrop_tex, backdrop_smp, uv);
    return vec4<f32>(c.rgb * params.mix_coeff.x, 1.0);
}
"#;
    const BAD_STORAGE_BUF_WGSL: &str = r#"
struct LeakBuf { data: array<u32, 4> };
@group(0) @binding(0) var<storage, read_write> leak: LeakBuf;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    leak.data[0] = 42u;
    return vec4<f32>(1.0);
}
"#;
    const BAD_STORAGE_TEX_WGSL: &str = r#"
@group(0) @binding(0) var out_tex: texture_storage_2d<rgba8unorm, write>;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    textureStore(out_tex, vec2<i32>(0, 0), vec4<f32>(1.0));
    return vec4<f32>(1.0);
}
"#;
    const BAD_ATOMIC_WGSL: &str = r#"
struct Counter { v: atomic<u32> };
@group(0) @binding(0) var<storage, read_write> ctr: Counter;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    let _old = atomicAdd(&ctr.v, 1u);
    return vec4<f32>(1.0);
}
"#;
    const BAD_COMPUTE_WGSL: &str = r#"
@compute @workgroup_size(1) fn bad_cs() {}
"#;
    const BAD_BIG_UNIFORM_WGSL: &str = r#"
struct TooBigUniform {
    words: array<vec4<f32>, 17>,
};
@group(0) @binding(0) var<uniform> big: TooBigUniform;
@fragment fn bad_fs() -> @location(0) vec4<f32> {
    return big.words[0];
}
"#;

    let pass0 = wgsl_compiler::validate_backdrop_wgsl_pass(VALID_PASS0_WGSL, "bd_tint_fs")
        .map_err(|e| format_display_err("backdrop pass0: ", &e))?;
    let pass1 = wgsl_compiler::validate_backdrop_wgsl_pass(VALID_PASS1_WGSL, "bd_offset_fs")
        .map_err(|e| format_display_err("backdrop pass1: ", &e))?;
    let trusted_wgsl_passes_accepted = pass0.naga_hash != 0
        && pass1.naga_hash != 0
        && pass0.naga_hash != pass1.naga_hash
        && pass0.uniform_bytes == 64
        && pass1.uniform_bytes == 64;

    let storage_write_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_STORAGE_BUF_WGSL, "bad_fs").is_err()
            && wgsl_compiler::validate_backdrop_wgsl_pass(BAD_STORAGE_TEX_WGSL, "bad_fs").is_err();
    let atomics_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_ATOMIC_WGSL, "bad_fs").is_err();
    let compute_rejected = wgsl_compiler::compile_wgsl_to_spirv(
        BAD_COMPUTE_WGSL,
        ShaderStage::Compute,
        "bad_cs",
        ShaderCompilePolicy::Restricted,
    )
    .is_err();
    let oversized_uniform_rejected =
        wgsl_compiler::validate_backdrop_wgsl_pass(BAD_BIG_UNIFORM_WGSL, "bad_fs").is_err();

    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let surface_a = allocate_probe_surface_id();
    let surface_b = allocate_probe_surface_id();
    let _guard_a = SurfaceShaderGuard(surface_a.get());
    let _guard_b = SurfaceShaderGuard(surface_b.get());
    let handles_baseline = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);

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
                source_hash: pass0.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_vs"),
            },
            vs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass0.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_tint_fs"),
            },
            fs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass1.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_vs"),
            },
            vs_crnv.as_slice(),
        ),
        (
            nvgpu_3d::CrnpStageKey {
                source_hash: pass1.naga_hash,
                overrides_hash: 0,
                entry_hash: nvgpu_3d::fnv1a64(b"bd_offset_fs"),
            },
            fs_crnv.as_slice(),
        ),
    ];
    let pack = nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &pack_entries);
    let _ = register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &pack)
        .map_err(String::from)?;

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

    let pipe0 = device_a.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bd-pipe0"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &sh0,
            entry_point: Some("bd_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sh0,
            entry_point: Some("bd_tint_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let pipe1 = device_a.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bd-pipe1"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &sh1,
            entry_point: Some("bd_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &sh1,
            entry_point: Some("bd_offset_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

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

    // Denied vector 1: direct CPU readback via copy_texture_to_buffer must fail closed.
    let readback_buf = device_a.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bd-readback-attempt"),
        size: 32 * 32 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let rb_denied_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_rb = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc_rb.copy_texture_to_buffer(
        ping_tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(32 * 4),
                rows_per_image: Some(32),
            },
        },
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue_a.submit([enc_rb.finish()]);
    let slice = readback_buf.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let view_bytes = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let all_zero = view_bytes.iter().all(|&b| b == 0);
    drop(view_bytes);
    readback_buf.unmap();
    let readback_denied = all_zero
        && GLOBAL_STATS
            .backdrop_readback_denied
            .load(Ordering::Relaxed)
            > rb_denied_before;

    // Denied vector 2: laundering copy_texture_to_texture into an ordinary texture must fail closed.
    let plain_tex = device_a.create_texture(&wgpu::TextureDescriptor {
        label: Some("bd-launder-target"),
        size: wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let launder_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_l = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc_l.copy_texture_to_texture(
        ping_tex.as_image_copy(),
        plain_tex.as_image_copy(),
        wgpu::Extent3d {
            width: 32,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue_a.submit([enc_l.finish()]);
    let laundering_copy_denied = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed)
        > launder_before;

    // Denied vector 3: compute pass binding a scoped backdrop texture must drop dispatches.
    let comp_before = GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed);
    let comp_den_before = GLOBAL_STATS
        .backdrop_readback_denied
        .load(Ordering::Relaxed);
    let mut enc_c = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut cp = enc_c.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        cp.set_bind_group(0, &bg_ping, &[]);
        cp.dispatch_workgroups(1, 1, 1);
    }
    let _ = queue_a.submit([enc_c.finish()]);
    let compute_exfil_denied = GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed)
        == comp_before
        && GLOBAL_STATS
            .backdrop_readback_denied
            .load(Ordering::Relaxed)
            > comp_den_before;

    // Denied vector 4: timestamp & occlusion queries on passes touching scoped backdrop textures.
    let qset_ts = device_a.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bd-ts-query"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let qset_occ = device_a.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bd-occ-query"),
        ty: wgpu::QueryType::Occlusion,
        count: 1,
    });
    let plain_view = plain_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let q_den_before = GLOBAL_STATS.backdrop_query_denied.load(Ordering::Relaxed);
    let rp_q_before = GLOBAL_STATS.render_passes.load(Ordering::Relaxed);
    let mut enc_q = device_a.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut p = enc_q.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-query-target"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &pong_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &qset_ts,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&pipe1);
        p.draw(0..3, 0..1);
    }
    {
        let mut p = enc_q.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bd-query-sampled"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &plain_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: Some(&qset_occ),
            multiview_mask: None,
        });
        p.set_pipeline(&pipe1);
        p.set_bind_group(0, &bg_ping, &[]);
        p.draw(0..3, 0..1);
    }
    let _ = queue_a.submit([enc_q.finish()]);
    let query_denied = GLOBAL_STATS.render_passes.load(Ordering::Relaxed) == rp_q_before
        && GLOBAL_STATS.backdrop_query_denied.load(Ordering::Relaxed) >= q_den_before + 2;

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
        trusted_wgsl_passes_accepted,
        uniform_bytes_measured: pass0.uniform_bytes,
        storage_write_rejected,
        atomics_rejected,
        compute_rejected,
        oversized_uniform_rejected,
        scoped_passes_executed,
        readback_denied,
        laundering_copy_denied,
        compute_exfil_denied,
        query_denied,
        cross_surface_denied,
        leaked_handles,
    })
}
