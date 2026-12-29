use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::shader_handles::{ShaderRegistryError, SurfaceId, SurfaceScope};

use crate::nvgpu_3d;
use crate::nvgpu_exec;

use super::super::device::create_gpu_context_for_surface;
use super::super::resources::CranosRenderPipeline;
use super::super::shader_pack::{registry_err_msg, with_shader_registry};
use super::super::state::{GLOBAL_STATS, record_cross_surface_denial};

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
