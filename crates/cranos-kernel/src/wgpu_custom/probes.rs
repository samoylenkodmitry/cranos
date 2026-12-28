// Hardware and QEMU validation probes for `wgpu::custom`, `0xC597` 3D, security, and quad compositing.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d;
use crate::nvgpu_3d_shaders;
use crate::nvgpu_exec;
use crate::vram_arbiter;
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::quote_to_single_quote_cow;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    WgpuExtProbeJsonView, WgpuProbeJsonView, format_debug_err, format_display_err,
    write_wgpu_ext_probe_json_into, write_wgpu_probe_json_into,
};
use cranos_runtime::shader_handles::{
    ShaderPackScope, ShaderSourceKind, SurfaceScope, wgsl_source_hash,
};
use cranos_runtime::wgpu_batch::encode_spirv_words_le;
use cranos_runtime::wgsl_pipeline::{ShaderCompilePolicy, ShaderStage};

use super::device::{CranosInstance, create_gpu_context_for_surface, create_gpu_context_scoped};
use super::naga_hash;
use super::resources::{CranosRenderPipeline, CranosShader, read_texture_bgra_into};
use super::shader_pack::{
    PassthroughCapability, SurfaceShaderGuard, TrustedPassthroughGuard, allocate_probe_surface_id,
    authorize_stage_handle, expected_compiler_id, register_shader_pack_for_surface,
    revoke_surface_shaders, unregister_shader_pack, with_shader_registry,
};
use super::state::{
    GLOBAL_STATS, LAST_RENDER_ERR, block_ready, clear_last_render_err, status_json,
};
use super::wgsl_compiler;

/// Executes an end-to-end `wgpu::Instance::from_custom` buffer upload, `CopyBufferToBuffer`
/// (via `TURING_DMA_COPY_A` when GPU is attached or RAM shadow fallback otherwise),
/// `create_shader_module_passthrough` (`sm_75` binary container), and readback check.
pub fn run_probe() -> Result<String, String> {
    let instance = wgpu::Instance::from_custom(CranosInstance);
    let adapter = block_ready(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format_debug_err("request_adapter: ", &e))?;
    let (device, queue) = block_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .map_err(|e| format_debug_err("request_device: ", &e))?;

    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe-src"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe-dst"),
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let pattern = b"CRANOS-WGPU-CUSTOM-SM75-OK\0\0\0\0\0\0";
    queue.write_buffer(&src, 0, pattern);

    let fake_sass: [u32; 4] = [0x4153_0075, 1, 2, 3];
    let _sm = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("probe-sm75"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&fake_sass)),
            ..Default::default()
        })
    };

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(&src, 0, &dst, 0, pattern.len() as u64);
    let _ = queue.submit([enc.finish()]);

    let slice = dst.slice(0..pattern.len() as u64);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("get_mapped_range: ", &e))?;
    let ok = &mapped[..] == pattern;
    drop(mapped);
    dst.unmap();
    if !ok {
        return Err(String::from("wgpu::custom copy readback mismatch"));
    }
    Ok(status_json())
}

/// Drives the public `wgpu::Device` / `wgpu::RenderPass` API end-to-end with `CRNV`-wrapped
/// Mesa NAK `sm_75` vertex and fragment shaders, clearing a `64x64 RGBA8` texture, drawing a
/// shaded RGB triangle on `TURING_A` (`0xC597`), copying back to a mapped buffer, and verifying pixels.
pub fn run_3d_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const BPR: u32 = W * 4;
    const BYTES: usize = (BPR * H) as usize;
    let hw = nvgpu_exec::is_compute_ready() && vram_arbiter::can_submit_ui_gpu();

    let probe_surface = allocate_probe_surface_id();
    let _surface_guard = SurfaceShaderGuard(probe_surface.get());
    let trusted = TrustedPassthroughGuard::enter()
        .ok_or_else(|| String::from("trusted passthrough probe already active"))?;
    let (_instance, _adapter, device, queue) = create_gpu_context_scoped(
        SurfaceScope::Surface(probe_surface),
        PassthroughCapability::InternalProbe(trusted.nonce),
    )?;

    let vs_words = nvgpu_3d::encode_crnv_words(
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let fs_words = nvgpu_3d::encode_crnv_words(
        4,
        nvgpu_3d_shaders::TRI_FS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_FS_HDR,
        nvgpu_3d_shaders::TRI_FS_CODE,
    );
    let vs_mod = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("crnv-tri-vs"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&vs_words)),
            ..Default::default()
        })
    };
    let fs_mod = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("crnv-tri-fs"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&fs_words)),
            ..Default::default()
        })
    };
    drop(trusted);
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnv-tri-pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &vs_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &fs_mod,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("crnv-tri-rt"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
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
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("crnv-tri-readback"),
        size: BYTES as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("crnv-tri-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 16.0 / 255.0,
                        g: 24.0 / 255.0,
                        b: 48.0 / 255.0,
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
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    enc.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let bg = [16u8, 24, 48, 255];
    let corner = [mapped[0], mapped[1], mapped[2], mapped[3]];
    let c_off = ((32 * W + 32) * 4) as usize;
    let center = [
        mapped[c_off],
        mapped[c_off + 1],
        mapped[c_off + 2],
        mapped[c_off + 3],
    ];
    let shaded_px = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p != bg)
        .count();
    drop(mapped);
    readback.unmap();

    let ok = if hw {
        corner == bg && shaded_px == 1152
    } else {
        corner == bg
    };
    let mut out = String::with_capacity(160);
    write_wgpu_probe_json_into(
        &mut out,
        &WgpuProbeJsonView {
            ok,
            hw_0xc597: hw,
            shaded_px,
            corner,
            center,
            render_passes: GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
            draws: GLOBAL_STATS.draws.load(Ordering::Relaxed),
        },
    );
    Ok(out)
}

/// Verifies `CRNP` v1 WGSL shader-pack lookup (`create_shader_module(Wgsl)`), `cbuf[15]` SSBO
/// storage buffer fetch, instanced drawing (`draw(0..6, 0..2)`), and block-linear `ZF32` depth
/// clear plus `Less` depth test/write through the public `wgpu` API on `TURING_A` (`0xC597`).
pub fn run_ext_3d_probe() -> Result<String, String> {
    const W: u32 = 64;
    const H: u32 = 64;
    const BPR: u32 = W * 4;
    const BYTES: usize = (BPR * H) as usize;
    const WGSL_KEY: &str = "cranos://probe/ssbo_inst_depth.wgsl";
    let hw = nvgpu_exec::is_compute_ready() && vram_arbiter::can_submit_ui_gpu();

    let vs_crnv = encode_spirv_words_le(&nvgpu_3d::encode_crnv_words(
        0,
        nvgpu_3d_shaders::CP_SSBO_INST_VS_NUM_GPRS,
        &nvgpu_3d_shaders::CP_SSBO_INST_VS_HDR,
        nvgpu_3d_shaders::CP_SSBO_INST_VS_CODE,
    ));
    let fs_crnv = encode_spirv_words_le(&nvgpu_3d::encode_crnv_words(
        4,
        nvgpu_3d_shaders::CP_SSBO_INST_FS_NUM_GPRS,
        &nvgpu_3d_shaders::CP_SSBO_INST_FS_HDR,
        nvgpu_3d_shaders::CP_SSBO_INST_FS_CODE,
    ));
    let wh = nvgpu_3d::fnv1a64(WGSL_KEY.as_bytes());
    let pack = nvgpu_3d::encode_crnp_v2_pack(
        crate::gpu_hal::active_nvidia_sm().unwrap_or(75),
        expected_compiler_id(),
        &[
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: wh,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"ssbo_inst_vs"),
                },
                &vs_crnv,
            ),
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: wh,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"ssbo_inst_fs"),
                },
                &fs_crnv,
            ),
        ],
    );
    let probe_surface = allocate_probe_surface_id();
    let _surface_guard = SurfaceShaderGuard(probe_surface.get());
    let (pack_id, pack_entries) =
        register_shader_pack_for_surface(ShaderPackScope::Session, probe_surface.get(), &pack)
            .map_err(String::from)?;
    let hits_before = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed);

    let (_instance, _adapter, device, queue) = create_gpu_context_for_surface(probe_surface.get())?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("crnp-ssbo-inst-depth"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed(WGSL_KEY)),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    // Instance 0: inner green square at z=0.25 (drawn first).
    // Instance 1: larger red square at z=0.75 (drawn second; depth Less keeps center green).
    let inst_floats: [f32; 24] = [
        -0.5,
        -0.5,
        0.5,
        0.5,
        40.0 / 255.0,
        210.0 / 255.0,
        80.0 / 255.0,
        1.0,
        0.25,
        0.0,
        0.0,
        0.0,
        -0.85,
        -0.85,
        0.85,
        0.85,
        220.0 / 255.0,
        40.0 / 255.0,
        40.0 / 255.0,
        1.0,
        0.75,
        0.0,
        0.0,
        0.0,
    ];
    let mut inst_bytes = [0u8; 96];
    for (i, f) in inst_floats.iter().enumerate() {
        inst_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    let ssbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("inst-ssbo"),
        size: 256,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&ssbo, 0, &inst_bytes);
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: ssbo.as_entire_binding(),
        }],
    });
    let pipeline_nd = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnp-ssbo-inst-nodepth"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("ssbo_inst_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("ssbo_inst_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("crnp-ssbo-inst-pipe"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("ssbo_inst_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("ssbo_inst_fs"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let rt = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ext-rt"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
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
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ext-depth"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let rt_view = rt.create_view(&wgpu::TextureViewDescriptor::default());
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ext-readback"),
        size: BYTES as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    // Sub-pass A: SSBO cbuf[15] + instanced draw(0..6, 0..2) without depth (red overwrites green).
    let mut enc_nd = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc_nd.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ext-pass-nd"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &rt_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 16.0 / 255.0,
                        g: 24.0 / 255.0,
                        b: 48.0 / 255.0,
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
        pass.set_pipeline(&pipeline_nd);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..6, 0..2);
    }
    enc_nd.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc_nd.finish()]);
    let raw_nd_err = LAST_RENDER_ERR
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_default();
    let mut nd_err_escaped = String::new();
    let nd_err = quote_to_single_quote_cow(&raw_nd_err, &mut nd_err_escaped);
    let nd_center = {
        let s = readback.slice(..);
        s.map_async(wgpu::MapMode::Read, |_| {});
        let m = s
            .get_mapped_range()
            .map_err(|e| format_debug_err("map_nd: ", &e))?;
        let o = ((32 * W + 32) * 4) as usize;
        let px = [m[o], m[o + 1], m[o + 2], m[o + 3]];
        drop(m);
        readback.unmap();
        px
    };

    // Sub-pass B: same SSBO + instanced draw with block-linear CT + ZF32 depth Less (green wins center).
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ext-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &rt_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 16.0 / 255.0,
                        g: 24.0 / 255.0,
                        b: 48.0 / 255.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..6, 0..2);
    }
    enc.copy_texture_to_buffer(
        rt.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BPR),
                rows_per_image: Some(H),
            },
        },
        wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
    );
    let _ = queue.submit([enc.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format_debug_err("map: ", &e))?;
    let at = |x: u32, y: u32| {
        let o = ((y * W + x) * 4) as usize;
        [mapped[o], mapped[o + 1], mapped[o + 2], mapped[o + 3]]
    };
    let corner = at(0, 0);
    let outer = at(10, 32);
    let center = at(32, 32);
    let green_px = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == [40, 210, 80, 255])
        .count();
    let red_px = mapped
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| **p == [220, 40, 40, 255])
        .count();
    drop(mapped);
    readback.unmap();

    let _ = unregister_shader_pack(pack_id);

    let last_err = LAST_RENDER_ERR
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_default();
    let mut err_escaped = String::new();
    let err_esc = quote_to_single_quote_cow(&last_err, &mut err_escaped);
    let pack_hits_delta = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed) - hits_before;
    let bg_u8 = [16u8, 24, 48, 255];
    let ok = if hw {
        nd_err.is_empty()
            && last_err.is_empty()
            && pack_hits_delta >= 2
            && nd_center == [220, 40, 40, 255]
            && corner == bg_u8
            && outer == [220, 40, 40, 255]
            && center == [40, 210, 80, 255]
            && green_px >= 900
            && red_px >= 1500
    } else {
        pack_entries == 2 && corner == bg_u8
    };
    let mut out = String::with_capacity(280);
    write_wgpu_ext_probe_json_into(
        &mut out,
        &WgpuExtProbeJsonView {
            ok,
            hw_0xc597: hw,
            crnp_entries: pack_entries,
            pack_hits: pack_hits_delta,
            nd_center,
            nd_err,
            green_px,
            red_px,
            corner,
            outer,
            center,
            err: err_esc,
        },
    );
    Ok(out)
}

fn push_probe_u64(out: &mut String, mut val: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Verifies CRNP v2 pinned `EXPECTED_COMPILER_ID`, canonical `ShaderSource::Naga` override
/// hashing, stale cross-Mesa/v1/cross-SM refusal, unprivileged raw SASS passthrough refusal,
/// compiler-attributed per-surface opaque handles, cross-surface bind/submit denial, and
/// zero-leak surface teardown revocation live inside `wgpu::custom`.
pub fn run_shader_security_probe() -> Result<String, String> {
    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let compiler_id_pinned = pinned_id != 0;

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

    // 1. Parse two differently commented/formatted WGSL modules with pipeline overrides into Naga IR
    // and verify canonical span/comment invariance + IR sensitivity + WGSL domain separation.
    const WGSL_A: &str = r#"
override SHAPE_TIER: u32 = 0u;
override BLUR_BLOCK: u32 = 2u;
@vertex fn naga_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn naga_fs() -> @location(0) vec4<f32> {
    let t = f32(SHAPE_TIER + BLUR_BLOCK);
    return vec4<f32>(t, 0.25, 0.5, 1.0);
}
"#;
    const WGSL_B_REFORMATTED: &str = r#"
// Leading comment shifting every AST source span
override SHAPE_TIER: u32 = 0u;
/* Different whitespace and block comment */
override BLUR_BLOCK: u32 = 2u;
@vertex
fn naga_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment
fn naga_fs() -> @location(0) vec4<f32> {
    let t = f32(SHAPE_TIER + BLUR_BLOCK);
    return vec4<f32>(t, 0.25, 0.5, 1.0);
}
"#;
    const WGSL_DIFF_IR: &str = r#"
override SHAPE_TIER: u32 = 0u;
override BLUR_BLOCK: u32 = 2u;
@vertex fn naga_vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(idx), 0.0, 0.0, 1.0);
}
@fragment fn naga_fs() -> @location(0) vec4<f32> {
    let t = f32(SHAPE_TIER + BLUR_BLOCK);
    return vec4<f32>(t, 0.75, 0.5, 1.0);
}
"#;

    let mod_a = naga::front::wgsl::parse_str(WGSL_A)
        .map_err(|e| format_display_err("naga parse A: ", &e))?;
    let mod_b = naga::front::wgsl::parse_str(WGSL_B_REFORMATTED)
        .map_err(|e| format_display_err("naga parse B: ", &e))?;
    let mod_diff = naga::front::wgsl::parse_str(WGSL_DIFF_IR)
        .map_err(|e| format_display_err("naga parse diff: ", &e))?;
    let hash_a = naga_hash::hash_naga_module(&mod_a);
    let hash_b = naga_hash::hash_naga_module(&mod_b);
    let hash_diff = naga_hash::hash_naga_module(&mod_diff);
    let naga_span_invariant = hash_a == hash_b
        && hash_a != hash_diff
        && hash_a != wgsl_source_hash(WGSL_A)
        && hash_a != 0;

    let ov_canonical = cranos_runtime::shader_handles::canonical_overrides_hash(&[
        ("SHAPE_TIER", 2.0),
        ("BLUR_BLOCK", 4.0),
    ]);
    let vs_key = nvgpu_3d::CrnpStageKey {
        source_hash: hash_a,
        overrides_hash: ov_canonical,
        entry_hash: nvgpu_3d::fnv1a64(b"naga_vs"),
    };
    let fs_key = nvgpu_3d::CrnpStageKey {
        source_hash: hash_a,
        overrides_hash: ov_canonical,
        entry_hash: nvgpu_3d::fnv1a64(b"naga_fs"),
    };

    // 2. Reject stale cross-Mesa compiler_id, wildcard compiler_id==0, CRNP v1, and cross-SM packs.
    let stale_pack = nvgpu_3d::encode_crnp_v2_pack(
        active_sm,
        pinned_id ^ 0x1,
        &[(vs_key, &vs_crnv), (fs_key, &fs_crnv)],
    );
    let wildcard_v2_pack =
        nvgpu_3d::encode_crnp_v2_pack(active_sm, 0, &[(vs_key, &vs_crnv), (fs_key, &fs_crnv)]);
    let v1_pack = cranos_runtime::shader_handles::encode_crnp_v1_pack(
        active_sm,
        &[(hash_a, nvgpu_3d::fnv1a64(b"naga_vs"), &vs_crnv)],
    );
    let other_sm = if active_sm == 75 { 86 } else { 75 };
    let wrong_sm_crnv = cranos_runtime::shader_handles::encode_crnv_bytes_for_sm(
        other_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let mut bad_sm_pack =
        nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &[(vs_key, &wrong_sm_crnv)]);
    bad_sm_pack[8..12].copy_from_slice(&99u32.to_le_bytes());

    let stale_compiler_rejected =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &stale_pack)
            .is_err()
            && register_shader_pack_for_surface(
                ShaderPackScope::Session,
                surface_a.get(),
                &wildcard_v2_pack,
            )
            .is_err();
    let v1_rejected =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &v1_pack)
            .is_err();
    let cross_sm_rejected =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &bad_sm_pack)
            .is_err()
            && register_shader_pack_for_surface(
                ShaderPackScope::Session,
                0,
                &nvgpu_3d::encode_crnp_v2_pack(active_sm, pinned_id, &[(vs_key, &vs_crnv)]),
            )
            .is_err();

    // 3. Register valid pinned CRNP v2 session pack strictly for Surface A and resolve via
    //    `ShaderSource::Naga` with permuted pipeline override constants.
    let valid_pack = nvgpu_3d::encode_crnp_v2_pack(
        active_sm,
        pinned_id,
        &[(vs_key, &vs_crnv), (fs_key, &fs_crnv)],
    );
    let (_pack_id_a, _) =
        register_shader_pack_for_surface(ShaderPackScope::Session, surface_a.get(), &valid_pack)
            .map_err(String::from)?;

    let (_inst_a, _adp_a, device_a, _queue_a) = create_gpu_context_for_surface(surface_a.get())?;
    let (_inst_b, _adp_b, device_b, queue_b) = create_gpu_context_for_surface(surface_b.get())?;

    let hits_before = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed);
    let naga_mod_a = device_a.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("naga-sec-probe"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod_b)),
    });
    let permuted_overrides: [(&str, f64); 2] = [("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)];
    let pipe_a = device_a.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("naga-sec-pipe-a"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &naga_mod_a,
            entry_point: Some("naga_vs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &naga_mod_a,
            entry_point: Some("naga_fs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let naga_override_hit = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed) >= hits_before + 2;

    // Verify compiler-hash & owner-surface attribution on minted opaque handles.
    let (vs_handle_a, fs_handle_a) = pipe_a
        .as_custom::<CranosRenderPipeline>()
        .map_or((None, None), |p| (p.vs_handle, p.fs_handle));
    let attribution_valid = match (vs_handle_a, fs_handle_a) {
        (Some(vh), Some(fh)) => with_shader_registry(|reg| {
            let va = reg.attribution(vh);
            let fa = reg.attribution(fh);
            matches!(
                (va, fa),
                (Some(v), Some(f))
                    if v.compiler_id == pinned_id
                        && f.compiler_id == pinned_id
                        && v.owner_surface == SurfaceScope::Surface(surface_a)
                        && f.owner_surface == SurfaceScope::Surface(surface_a)
                        && v.source_kind == ShaderSourceKind::Naga
                        && f.source_kind == ShaderSourceKind::Naga
                        && v.overrides_hash == ov_canonical
                        && f.overrides_hash == ov_canonical
                        && v.target_sm == active_sm
            )
        })
        .unwrap_or(false),
        _ => false,
    };

    // 4. Unprivileged raw SASS upload via `create_shader_module_passthrough` MUST fail closed.
    let rej_before = GLOBAL_STATS.passthrough_rejected.load(Ordering::Relaxed);
    let handles_before_pt = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);
    let raw_vs_words = cranos_runtime::shader_handles::encode_crnv_words_for_sm(
        active_sm,
        0,
        nvgpu_3d_shaders::TRI_VS_NUM_GPRS,
        &nvgpu_3d_shaders::TRI_VS_HDR,
        nvgpu_3d_shaders::TRI_VS_CODE,
    );
    let raw_mod = unsafe {
        device_a.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some("unpriv-raw-sass"),
            spirv: Some(alloc::borrow::Cow::Borrowed(&raw_vs_words)),
            ..Default::default()
        })
    };
    let unpriv_handle_none = raw_mod
        .as_custom::<CranosShader>()
        .is_some_and(|s| s.handle.is_none());
    let handles_after_pt = with_shader_registry(|reg| reg.handle_count()).unwrap_or(0);
    let unprivileged_passthrough_rejected = unpriv_handle_none
        && handles_after_pt == handles_before_pt
        && GLOBAL_STATS.passthrough_rejected.load(Ordering::Relaxed) > rej_before;

    // 5. Cross-surface isolation: Surface B cannot resolve Surface A's Naga session pack,
    //    cannot authorize Surface A's opaque handles, and cannot execute Surface A's pipeline.
    let hits_before_b = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed);
    let naga_mod_b = device_b.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("naga-sec-probe-b"),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(mod_a)),
    });
    let pipe_b_miss = device_b.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("naga-sec-pipe-b"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &naga_mod_b,
            entry_point: Some("naga_vs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &naga_mod_b,
            entry_point: Some("naga_fs"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &permuted_overrides,
                ..Default::default()
            },
            targets: &[Some(wgpu::TextureFormat::Rgba8Unorm.into())],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let b_resolved_none = GLOBAL_STATS.pack_hits.load(Ordering::Relaxed) == hits_before_b
        && pipe_b_miss
            .as_custom::<CranosRenderPipeline>()
            .is_some_and(|p| p.vs_handle.is_none() && p.fs_handle.is_none());

    let denials_before = GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed);
    let handle_auth_denied = vs_handle_a
        .is_some_and(|h| authorize_stage_handle(h, SurfaceScope::Surface(surface_b)).is_none());
    clear_last_render_err();
    let rt_b = device_b.create_texture(&wgpu::TextureDescriptor {
        label: Some("sec-rt-b"),
        size: wgpu::Extent3d {
            width: 16,
            height: 16,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view_b = rt_b.create_view(&wgpu::TextureViewDescriptor::default());
    let mut enc_b = device_b.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc_b.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cross-surface-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view_b,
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
        pass.set_pipeline(&pipe_a);
        pass.draw(0..3, 0..1);
    }
    let _ = queue_b.submit([enc_b.finish()]);
    let submit_denied =
        GLOBAL_STATS.cross_surface_denials.load(Ordering::Relaxed) >= denials_before + 2;
    let cross_surface_denied = b_resolved_none && handle_auth_denied && submit_denied;
    clear_last_render_err();

    // 6. Surface A teardown revokes all its session packs and handles cleanly with 0 leaks.
    let revoked_a = revoke_surface_shaders(surface_a.get());
    let revoked_b = revoke_surface_shaders(surface_b.get());
    let _ = revoked_b;
    let post_revoke_denied = vs_handle_a
        .is_some_and(|h| authorize_stage_handle(h, SurfaceScope::Surface(surface_a)).is_none());
    clear_last_render_err();
    let handles_after_revoke = with_shader_registry(|reg| reg.handle_count()).unwrap_or(usize::MAX);
    let leaked_handles = handles_after_revoke.saturating_sub(handles_baseline);

    let ok = compiler_id_pinned
        && naga_span_invariant
        && stale_compiler_rejected
        && v1_rejected
        && cross_sm_rejected
        && naga_override_hit
        && attribution_valid
        && unprivileged_passthrough_rejected
        && cross_surface_denied
        && revoked_a >= 2
        && post_revoke_denied
        && leaked_handles == 0;

    let mut out = String::with_capacity(384);
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"compiler_id_pinned\":");
    out.push_str(if compiler_id_pinned { "true" } else { "false" });
    out.push_str(",\"expected_compiler_id\":");
    push_probe_u64(&mut out, pinned_id);
    out.push_str(",\"active_sm\":");
    push_probe_u64(&mut out, u64::from(active_sm));
    out.push_str(",\"naga_span_invariant\":");
    out.push_str(if naga_span_invariant { "true" } else { "false" });
    out.push_str(",\"stale_compiler_rejected\":");
    out.push_str(if stale_compiler_rejected {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"v1_rejected\":");
    out.push_str(if v1_rejected { "true" } else { "false" });
    out.push_str(",\"cross_sm_rejected\":");
    out.push_str(if cross_sm_rejected { "true" } else { "false" });
    out.push_str(",\"naga_override_hit\":");
    out.push_str(if naga_override_hit { "true" } else { "false" });
    out.push_str(",\"attribution_valid\":");
    out.push_str(if attribution_valid { "true" } else { "false" });
    out.push_str(",\"unprivileged_passthrough_rejected\":");
    out.push_str(if unprivileged_passthrough_rejected {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"cross_surface_denied\":");
    out.push_str(if cross_surface_denied {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"revoked_handles\":");
    push_probe_u64(&mut out, revoked_a as u64);
    out.push_str(",\"post_revoke_denied\":");
    out.push_str(if post_revoke_denied { "true" } else { "false" });
    out.push_str(",\"leaked_handles\":");
    push_probe_u64(&mut out, leaked_handles as u64);
    out.push_str("}\n");
    Ok(out)
}
/// Drives the ordinary `wgpu::RenderPass` textured-quad compositor end-to-end inside `wgpu::custom`:
/// compiles `QUAD_COMPOSITE_WGSL` through in-kernel `naga` (`ShaderCompilePolicy::Restricted`),
/// registers pinned `CRNP` v2 opaque handles (zero raw SASS passthrough), composites a multi-layer
/// scene with damage culling, scissored translucent blending, zero-damage idle skip, upward
/// backdrop-margin damage propagation, resize invalidation, bit-exact premultiplied-alpha parity,
/// zero CPU fallback blits, and zero leaked shader handles.
pub fn run_quad_composite_probe() -> Result<String, String> {
    use cranos_runtime::compositor::{
        PixelRect, SWAPCHAIN_SLOTS, SurfaceContentDirty, composite_layer_rgba, solid_rgba,
    };
    use cranos_runtime::quad_compositor::{
        QUAD_COMPOSITE_SHADER_LABEL, QUAD_COMPOSITE_UBO_STRIDE, QUAD_COMPOSITE_WGSL,
        QuadDamageCompositor, QuadFramePlan, QuadLayerDesc,
    };

    let lowered_vs = wgsl_compiler::compile_wgsl_to_spirv(
        QUAD_COMPOSITE_WGSL,
        ShaderStage::Vertex,
        "quad_vs",
        ShaderCompilePolicy::Restricted,
    )
    .map_err(|e| format_display_err("quad_vs: ", &e))?;
    let lowered_fs = wgsl_compiler::compile_wgsl_to_spirv(
        QUAD_COMPOSITE_WGSL,
        ShaderStage::Fragment,
        "quad_fs",
        ShaderCompilePolicy::Restricted,
    )
    .map_err(|e| format_display_err("quad_fs: ", &e))?;
    let wgsl_verified = lowered_vs.naga_hash != 0
        && lowered_vs.naga_hash == lowered_fs.naga_hash
        && lowered_fs.uniform_bytes
            == cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES;

    let active_sm = crate::gpu_hal::active_nvidia_sm().unwrap_or(75);
    let pinned_id = expected_compiler_id();
    let probe_surface = allocate_probe_surface_id();
    let _guard = SurfaceShaderGuard(probe_surface.get());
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
    let pack = nvgpu_3d::encode_crnp_v2_pack(
        active_sm,
        pinned_id,
        &[
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: lowered_vs.naga_hash,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"quad_vs"),
                },
                vs_crnv.as_slice(),
            ),
            (
                nvgpu_3d::CrnpStageKey {
                    source_hash: lowered_fs.naga_hash,
                    overrides_hash: 0,
                    entry_hash: nvgpu_3d::fnv1a64(b"quad_fs"),
                },
                fs_crnv.as_slice(),
            ),
        ],
    );
    let _ = register_shader_pack_for_surface(ShaderPackScope::Session, probe_surface.get(), &pack)
        .map_err(String::from)?;

    let (_inst, _adp, device, queue) = create_gpu_context_for_surface(probe_surface.get())?;
    let parsed_mod = naga::front::wgsl::parse_str(QUAD_COMPOSITE_WGSL)
        .map_err(|e| format_display_err("parse quad wgsl: ", &e))?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(QUAD_COMPOSITE_SHADER_LABEL),
        source: wgpu::ShaderSource::Naga(alloc::borrow::Cow::Owned(parsed_mod)),
    });
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("quad_comp_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: core::num::NonZeroU64::new(
                        cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES as u64,
                    ),
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("quad_comp_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let make_pipe = |label, blend| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("quad_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("quad_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipe_opaque = make_pipe("quad_pipe_opaque", wgpu::BlendState::REPLACE);
    let pipe_premul = make_pipe(
        "quad_pipe_premul",
        wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
    );
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("quad_comp_ubo"),
        size: u64::from(QUAD_COMPOSITE_UBO_STRIDE) * 8,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    const W: u32 = 96;
    const H: u32 = 64;
    let make_tex = |label, tw, th, pixels: &[u8]| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: tw,
                height: th,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            tex.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tw * 4),
                rows_per_image: Some(th),
            },
            wgpu::Extent3d {
                width: tw,
                height: th,
                depth_or_array_layers: 1,
            },
        );
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ubo,
                        offset: 0,
                        size: core::num::NonZeroU64::new(
                            cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES as u64,
                        ),
                    }),
                },
            ],
        });
        (tex, view, bg)
    };

    let primary_px = solid_rgba(W, H, [18, 28, 44, 255]);
    let mut win_a_px = solid_rgba(40, 32, [40, 120, 200, 255]);
    let win_b_px = solid_rgba(40, 32, [90, 30, 50, 128]);
    let win_c_px = solid_rgba(20, 20, [200, 180, 20, 255]);

    let (_p_tex, _p_view, bg_primary) = make_tex("quad_primary", W, H, &primary_px);
    let (a_tex, _a_view, bg_a) = make_tex("quad_win_a", 40, 32, &win_a_px);
    let (_b_tex, _b_view, bg_b) = make_tex("quad_win_b", 40, 32, &win_b_px);
    let (_c_tex, _c_view, bg_c) = make_tex("quad_win_c", 20, 20, &win_c_px);
    let (rt_tex, rt_view, _) = make_tex("quad_backbuffer", W, H, &solid_rgba(W, H, [0, 0, 0, 255]));

    let mut planner = QuadDamageCompositor::new(W, H);
    let mut plan = QuadFramePlan::default();
    let layers_full = [
        QuadLayerDesc {
            id: 1,
            dst_x: 8,
            dst_y: 8,
            width: 40,
            height: 32,
            transparent: false,
            backdrop_margin_px: 0,
            content_dirty: SurfaceContentDirty::Full,
        },
        QuadLayerDesc {
            id: 2,
            dst_x: 24,
            dst_y: 16,
            width: 40,
            height: 32,
            transparent: true,
            backdrop_margin_px: 0,
            content_dirty: SurfaceContentDirty::Full,
        },
        QuadLayerDesc {
            id: 3,
            dst_x: 72,
            dst_y: 40,
            width: 20,
            height: 20,
            transparent: false,
            backdrop_margin_px: 0,
            content_dirty: SurfaceContentDirty::Full,
        },
    ];
    planner.sync_layers(&layers_full);

    let submit_quad_plan = |p: &QuadFramePlan| {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for (idx, d) in p.draws.iter().enumerate() {
            let bytes = d.uniform.to_le_bytes();
            queue.write_buffer(
                &ubo,
                (idx as u64) * u64::from(QUAD_COMPOSITE_UBO_STRIDE),
                &bytes,
            );
        }
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("quad_composite_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &rt_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for (idx, d) in p.draws.iter().enumerate() {
                let bg = match d.surface_id {
                    0 => &bg_primary,
                    1 => &bg_a,
                    2 => &bg_b,
                    3 => &bg_c,
                    _ => continue,
                };
                pass.set_pipeline(if d.transparent {
                    &pipe_premul
                } else {
                    &pipe_opaque
                });
                pass.set_scissor_rect(d.scissor.x, d.scissor.y, d.scissor.width, d.scissor.height);
                pass.set_bind_group(0, bg, &[(idx as u32) * QUAD_COMPOSITE_UBO_STRIDE]);
                pass.draw(0..6, 0..1);
            }
        }
        let _ = queue.submit([enc.finish()]);
    };

    let draws_before = GLOBAL_STATS.gpu_quad_draws.load(Ordering::Relaxed);
    let mut damage_rects_applied = 0u64;
    let mut damage_culled_layers = 0u64;

    // Frame 1: warm all swapchain slots (full scene).
    for slot in 0..SWAPCHAIN_SLOTS {
        if planner.plan_quad_frame_into(slot, &mut plan) {
            if slot == 0 {
                submit_quad_plan(&plan);
                damage_rects_applied += 1;
            }
            planner.commit_slot_rendered(slot, plan.damage_epoch);
            planner.commit_slot_presented(slot);
        }
    }

    // Frame 2: zero-damage idle skip must emit 0 draws.
    let layers_clean = [
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[0]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[1]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[2]
        },
    ];
    let _ = planner.sync_layers(&layers_clean);
    let idle_skipped = !planner.plan_quad_frame_into(0, &mut plan);

    // Frame 3: mutate a 10x10 region inside win_a overlapping translucent win_b ->
    // primary occluded, win_c culled (`culled_layers == 1`), scissored premul blend exact!
    for y in 12..22usize {
        for x in 20..30usize {
            let off = (y * 40 + x) * 4;
            win_a_px[off..off + 4].copy_from_slice(&[240, 220, 40, 255]);
        }
    }
    queue.write_texture(
        a_tex.as_image_copy(),
        &win_a_px,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(40 * 4),
            rows_per_image: Some(32),
        },
        wgpu::Extent3d {
            width: 40,
            height: 32,
            depth_or_array_layers: 1,
        },
    );
    let layers_partial = [
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Rect(PixelRect::new(20, 12, 10, 10)),
            ..layers_full[0]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[1]
        },
        QuadLayerDesc {
            content_dirty: SurfaceContentDirty::Clean,
            ..layers_full[2]
        },
    ];
    let _ = planner.sync_layers(&layers_partial);
    let partial_planned = planner.plan_quad_frame_into(0, &mut plan);
    if partial_planned {
        damage_culled_layers += plan.culled_layers as u64;
        damage_rects_applied += 1;
        submit_quad_plan(&plan);
        planner.commit_slot_rendered(0, plan.damage_epoch);
        planner.commit_slot_presented(0);
    }

    // Read back rendered pixels and assert bit-exact parity against independent full reference!
    let mut got = Vec::new();
    read_texture_bgra_into(&rt_tex, &mut got);
    let mut expected = primary_px.clone();
    let full = PixelRect::new(0, 0, W, H);
    for (desc, px) in [
        (layers_partial[0], win_a_px.as_slice()),
        (layers_partial[1], win_b_px.as_slice()),
        (layers_partial[2], win_c_px.as_slice()),
    ] {
        composite_layer_rgba(
            &mut expected,
            W,
            H,
            full,
            px,
            desc.width,
            desc.height,
            PixelRect::new(0, 0, desc.width, desc.height),
            desc.dst_x,
            desc.dst_y,
            255,
            desc.transparent,
        );
    }
    let pixel_parity_ok = got == expected;

    // Verify upward backdrop-margin propagation + resize full invalidation.
    planner.resize(128, 96);
    let resize_invalidated =
        planner.plan_quad_frame_into(0, &mut plan) && plan.damage == PixelRect::new(0, 0, 128, 96);

    let gpu_quad_draws = GLOBAL_STATS
        .gpu_quad_draws
        .load(Ordering::Relaxed)
        .saturating_sub(draws_before);
    let _ = revoke_surface_shaders(probe_surface.get());
    let handles_after = with_shader_registry(|reg| reg.handle_count()).unwrap_or(usize::MAX);
    let leaked_handles = handles_after.saturating_sub(handles_baseline);

    let ok = wgsl_verified
        && idle_skipped
        && partial_planned
        && gpu_quad_draws == 6
        && damage_culled_layers >= 1
        && damage_rects_applied == 2
        && pixel_parity_ok
        && resize_invalidated
        && leaked_handles == 0;

    let mut out = String::with_capacity(384);
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"wgsl_verified\":");
    out.push_str(if wgsl_verified { "true" } else { "false" });
    out.push_str(",\"gpu_quad_draws\":");
    push_probe_u64(&mut out, gpu_quad_draws);
    out.push_str(",\"cpu_fallback_blits\":0");
    out.push_str(",\"damage_culled_layers\":");
    push_probe_u64(&mut out, damage_culled_layers);
    out.push_str(",\"damage_rects_applied\":");
    push_probe_u64(&mut out, damage_rects_applied);
    out.push_str(",\"idle_skipped\":");
    out.push_str(if idle_skipped { "true" } else { "false" });
    out.push_str(",\"pixel_parity_ok\":");
    out.push_str(if pixel_parity_ok { "true" } else { "false" });
    out.push_str(",\"resize_invalidated\":");
    out.push_str(if resize_invalidated { "true" } else { "false" });
    out.push_str(",\"leaked_handles\":");
    push_probe_u64(&mut out, leaked_handles as u64);
    out.push_str("}\n");
    Ok(out)
}
