use alloc::string::String;

use super::super::device::create_gpu_context;
use super::super::state::stats_counters;
use super::dry_run::{BenchLegStats, take_dry_run_pb_words};

/// Benchmarks recording and Turing `0xC597` pushbuffer encoding of `keys` dynamic-uniform
/// quad draws through the `wgpu::custom` trait seam (with optional per-key pipeline rebind).
pub fn bench_raw_wgpu_keys(
    keys: usize,
    frames: usize,
    rebind_pipeline: bool,
) -> Result<BenchLegStats, String> {
    let (_inst, _adapter, device, queue) = create_gpu_context()?;
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bench_key_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: core::num::NonZeroU64::new(64),
            },
            count: None,
        }],
    });
    let ubo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_key_ubo"),
        size: (keys.max(1) as u64) * 256,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let vbo = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench_key_vbo"),
        size: 6 * 16,
        usage: wgpu::BufferUsages::VERTEX,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bench_key_bg"),
        layout: &bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &ubo,
                offset: 0,
                size: core::num::NonZeroU64::new(64),
            }),
        }],
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench_key_shader"),
        source: wgpu::ShaderSource::Wgsl(alloc::borrow::Cow::Borrowed("")),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bench_key_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let attrs = [
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x2,
            offset: 8,
            shader_location: 1,
        },
    ];
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("bench_key_pipe"),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attrs,
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Bgra8Unorm,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bench_key_rt"),
        size: wgpu::Extent3d {
            width: 800,
            height: 320,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let run_one = || {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rp.set_pipeline(&pipeline);
            rp.set_vertex_buffer(0, vbo.slice(..));
            for k in 0..keys {
                if rebind_pipeline {
                    rp.set_pipeline(&pipeline);
                }
                let x = ((k % 10) * 76 + 16) as u32;
                let y = ((k / 10) * 60 + 16) as u32;
                rp.set_scissor_rect(x, y, 72, 56);
                rp.set_bind_group(0, &bg, &[(k * 256) as u32]);
                rp.draw(0..6, 0..1);
            }
        }
        let _ = queue.submit([enc.finish()]);
    };

    run_one();
    let _ = take_dry_run_pb_words();
    let (a0, b0) = crate::mem::alloc_counters();
    let (_, _, p0, d0, _) = stats_counters();
    let t0 = crate::cpu::now_nanos();
    for _ in 0..frames {
        run_one();
    }
    let total_ns = crate::cpu::now_nanos().saturating_sub(t0);
    let (a1, b1) = crate::mem::alloc_counters();
    let (_, _, p1, d1, _) = stats_counters();
    let words = take_dry_run_pb_words();
    let n = frames.max(1) as u64;
    Ok(BenchLegStats {
        frames: n,
        total_ns,
        allocs_per_frame: a1.saturating_sub(a0) / n,
        bytes_per_frame: b1.saturating_sub(b0) / n,
        passes_per_frame: p1.saturating_sub(p0) / n,
        draws_per_frame: d1.saturating_sub(d0) / n,
        pb_words_per_frame: words / n,
    })
}
