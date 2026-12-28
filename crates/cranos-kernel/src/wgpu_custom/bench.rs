// Dry-run `0xC597` pushbuffer encoder and raw `wgpu` vs direct `0xC597` keyframe benchmarks.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::nvgpu_3d::{
    self, BEGIN_OP_TRIANGLES, BIND_GROUP_PIXEL, BIND_GROUP_VERTEX, GraphicsPipelineState,
    SHADER_TYPE_PIXEL, SHADER_TYPE_VERTEX,
};
use cranos_runtime::wgpu_batch::{CbufBindingCache, resolve_buffer_binding};

use super::device::create_gpu_context;
use super::encoder::PassCmd;
use super::resources::{BoundResource, CranosRenderPipeline, UploadedStage};
use super::state::{recycle_pb_vec, stats_counters, take_pb_vec};

pub(super) static DRY_RUN_PB_ENCODE: AtomicBool = AtomicBool::new(false);
pub(super) static DRY_RUN_PB_WORDS: AtomicU64 = AtomicU64::new(0);

pub fn set_dry_run_pb_encode(enabled: bool) {
    DRY_RUN_PB_WORDS.store(0, Ordering::Relaxed);
    DRY_RUN_PB_ENCODE.store(enabled, Ordering::Release);
}

pub fn take_dry_run_pb_words() -> u64 {
    DRY_RUN_PB_WORDS.swap(0, Ordering::AcqRel)
}

/// Per-frame CPU encoding telemetry collected for one synthetic shader benchmark leg.
#[derive(Clone, Copy, Debug)]
pub struct BenchLegStats {
    pub frames: u64,
    pub total_ns: u64,
    pub allocs_per_frame: u64,
    pub bytes_per_frame: u64,
    pub passes_per_frame: u64,
    pub draws_per_frame: u64,
    pub pb_words_per_frame: u64,
}

pub(super) fn emit_pass_dry_run_0xc597(
    pass_w: u32,
    pass_h: u32,
    clear_rgba: Option<[f32; 4]>,
    cmds: &[PassCmd],
) -> usize {
    let mut pb = take_pb_vec();
    nvgpu_3d::emit_init_3d_context(&mut pb);
    nvgpu_3d::emit_bind_color_target_pitch_bpp(
        &mut pb,
        0x3000_0000,
        pass_w,
        pass_h,
        pass_w.saturating_mul(4),
        4,
        true,
    );
    if let Some(rgba) = clear_rgba {
        nvgpu_3d::emit_clear_color(&mut pb, rgba);
    }
    nvgpu_3d::emit_invalidate_shaders(&mut pb);
    let mut streams: &[(u32, bool)] = &[];
    let mut topology = BEGIN_OP_TRIANGLES;
    let mut bound_vbs: [Option<(u64, u32)>; 16] = [None; 16];
    let mut cbuf_cache = CbufBindingCache::new();
    let mut cur_viewport: Option<(f32, f32, f32, f32, f32, f32)> = None;
    let mut cur_scissor: Option<(u32, u32, u32, u32)> = None;
    let mut cur_pipe: Option<&CranosRenderPipeline> = None;
    let stub = UploadedStage {
        hdr_va: 0x2000_0000,
        code_bytes: 64,
        num_gprs: 16,
        slm_size: 0,
        const_va: 0,
        const_size: 0,
        hdr_slice: None,
        const_slice: None,
    };
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                if cur_pipe.is_some_and(|prev| Arc::ptr_eq(&prev.0, &p.0)) {
                    continue;
                }
                cur_pipe = Some(p);
                topology = p.topology;
                streams = p.vertex_streams.as_slice();
                GraphicsPipelineState {
                    width: pass_w,
                    height: pass_h,
                    alpha_blend: false,
                    depth_test: p.depth_test,
                    depth_write: p.depth_write,
                    msaa_mode: 0,
                }
                .emit_pushbuffer(&mut pb);
                if let Some((x, y, w, h, min_d, max_d)) = cur_viewport {
                    nvgpu_3d::emit_viewport(&mut pb, x, y, w, h, min_d, max_d);
                }
                if let Some((x, y, w, h)) = cur_scissor {
                    nvgpu_3d::emit_scissor(&mut pb, x, y, w, h);
                }
                nvgpu_3d::emit_blend_state(&mut pb, p.blend);
                nvgpu_3d::emit_depth_func(&mut pb, p.depth_func);
                let mut active_mask = 0u32;
                for &(loc, enc) in p.vertex_attrs.iter() {
                    if loc < 32 {
                        active_mask |= 1u32 << loc;
                    }
                    nvgpu_3d::emit_vertex_attr(&mut pb, loc, enc);
                }
                for loc in 0..16u32 {
                    if (active_mask & (1u32 << loc)) == 0 {
                        nvgpu_3d::emit_vertex_attr(
                            &mut pb,
                            loc,
                            nvgpu_3d::encode_vertex_attr_inactive(),
                        );
                    }
                }
                let vs = p.vs.unwrap_or(stub);
                let fs = p.fs.unwrap_or(stub);
                if cbuf_cache.bind_vs(0, 0x2001_0000, 256) {
                    nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, 0x2001_0000, 256);
                }
                nvgpu_3d::emit_bind_shader_stage(
                    &mut pb,
                    SHADER_TYPE_VERTEX,
                    BIND_GROUP_VERTEX,
                    vs.hdr_va,
                    vs.num_gprs,
                );
                if cbuf_cache.bind_fs(0, 0x2001_0000, 256) {
                    nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, 0x2001_0000, 256);
                }
                nvgpu_3d::emit_bind_shader_stage(
                    &mut pb,
                    SHADER_TYPE_PIXEL,
                    BIND_GROUP_PIXEL,
                    fs.hdr_va,
                    fs.num_gprs,
                );
                for (slot, vb) in bound_vbs.iter().enumerate() {
                    if let (Some(&(stride, per_inst)), Some((va, size))) = (streams.get(slot), *vb)
                    {
                        nvgpu_3d::emit_bind_vertex_stream_ex(
                            &mut pb,
                            slot as u32,
                            va,
                            size,
                            stride,
                            per_inst,
                        );
                    } else {
                        nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot as u32);
                    }
                }
            }
            PassCmd::SetBindGroup {
                group,
                entries,
                dyn_offsets,
            } => {
                let mut dyn_cur = 0usize;
                let offs = dyn_offsets.as_slice();
                for e in entries.iter() {
                    match e {
                        BoundResource::Buffer {
                            binding,
                            va,
                            buf_end,
                            size,
                            explicit_size,
                            uniform: true,
                            dynamic_offset,
                            ..
                        } => {
                            let (rva, rsz) = resolve_buffer_binding(
                                *va,
                                *buf_end,
                                *size,
                                *explicit_size,
                                *dynamic_offset,
                                offs,
                                &mut dyn_cur,
                            );
                            let cbuf_slot = (2 + group * 3 + binding) % 14;
                            if cbuf_cache.bind_vs(cbuf_slot, rva, rsz) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_VERTEX,
                                    cbuf_slot,
                                    rva,
                                    rsz,
                                );
                            }
                            if cbuf_cache.bind_fs(cbuf_slot, rva, rsz) {
                                nvgpu_3d::emit_bind_cbuf(
                                    &mut pb,
                                    BIND_GROUP_PIXEL,
                                    cbuf_slot,
                                    rva,
                                    rsz,
                                );
                            }
                        }
                        BoundResource::Buffer {
                            dynamic_offset: true,
                            ..
                        } => {
                            dyn_cur += 1;
                        }
                        _ => {}
                    }
                }
            }
            PassCmd::SetVertexBuffer { slot, va, size } => {
                if (*slot as usize) < bound_vbs.len() {
                    bound_vbs[*slot as usize] = Some((*va, *size));
                }
                if let Some(&(stride, per_inst)) = streams.get(*slot as usize) {
                    nvgpu_3d::emit_bind_vertex_stream_ex(
                        &mut pb, *slot, *va, *size, stride, per_inst,
                    );
                }
            }
            PassCmd::SetIndexBuffer { va, size, is_u32 } => {
                nvgpu_3d::emit_bind_index_buffer(&mut pb, *va, *size, *is_u32);
            }
            PassCmd::SetScissor { x, y, w, h } => {
                cur_scissor = Some((*x, *y, *w, *h));
                nvgpu_3d::emit_scissor(&mut pb, *x, *y, *w, *h);
            }
            PassCmd::SetViewport {
                x,
                y,
                w,
                h,
                min_d,
                max_d,
            } => {
                cur_viewport = Some((*x, *y, *w, *h, *min_d, *max_d));
                nvgpu_3d::emit_viewport(&mut pb, *x, *y, *w, *h, *min_d, *max_d);
            }
            PassCmd::Draw {
                first,
                count,
                first_inst,
                inst_count,
            } => {
                nvgpu_3d::emit_draw_arrays_instanced(
                    &mut pb,
                    topology,
                    *first,
                    *count,
                    *first_inst,
                    *inst_count,
                );
            }
            PassCmd::DrawIndexed {
                first,
                count,
                base_vertex,
                first_inst,
                inst_count,
            } => {
                nvgpu_3d::emit_draw_indexed_instanced(
                    &mut pb,
                    topology,
                    *first,
                    *count,
                    *base_vertex,
                    *first_inst,
                    *inst_count,
                );
            }
        }
    }
    nvgpu_3d::emit_flush_wfi(&mut pb);
    let len = pb.len();
    core::hint::black_box(&pb);
    recycle_pb_vec(pb);
    len
}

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

/// Benchmarks direct inline Turing `0xC597` pushbuffer emission for `keys` dynamic-uniform
/// quad draws into one reused buffer (zero `wgpu::custom` or `PassCmd` indirection).
pub fn bench_direct_0xc597_keys(keys: usize, frames: usize) -> BenchLegStats {
    let mut pb = Vec::<u32>::with_capacity(4096);
    let attr0 = nvgpu_3d::encode_vertex_attr(0, 0, 0x04, 0x07);
    let attr1 = nvgpu_3d::encode_vertex_attr(0, 8, 0x04, 0x07);
    let inactive = nvgpu_3d::encode_vertex_attr_inactive();
    let mut emit_one = || -> usize {
        pb.clear();
        nvgpu_3d::emit_init_3d_context(&mut pb);
        nvgpu_3d::emit_bind_color_target_pitch_bpp(
            &mut pb,
            0x3000_0000,
            800,
            320,
            800 * 4,
            4,
            true,
        );
        nvgpu_3d::emit_clear_color(&mut pb, [0.0, 0.0, 0.0, 0.0]);
        nvgpu_3d::emit_invalidate_shaders(&mut pb);
        GraphicsPipelineState {
            width: 800,
            height: 320,
            alpha_blend: false,
            depth_test: false,
            depth_write: false,
            msaa_mode: 0,
        }
        .emit_pushbuffer(&mut pb);
        nvgpu_3d::emit_blend_state(&mut pb, None);
        nvgpu_3d::emit_depth_func(&mut pb, 0x0207);
        nvgpu_3d::emit_vertex_attr(&mut pb, 0, attr0);
        nvgpu_3d::emit_vertex_attr(&mut pb, 1, attr1);
        for loc in 2..16u32 {
            nvgpu_3d::emit_vertex_attr(&mut pb, loc, inactive);
        }
        nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 0, 0x2001_0000, 256);
        nvgpu_3d::emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_VERTEX,
            BIND_GROUP_VERTEX,
            0x2000_0000,
            16,
        );
        nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 0, 0x2001_0000, 256);
        nvgpu_3d::emit_bind_shader_stage(
            &mut pb,
            SHADER_TYPE_PIXEL,
            BIND_GROUP_PIXEL,
            0x2000_0000,
            16,
        );
        nvgpu_3d::emit_bind_vertex_stream_ex(&mut pb, 0, 0x1000_0000, 96, 16, false);
        for slot in 1..16u32 {
            nvgpu_3d::emit_disable_vertex_stream(&mut pb, slot);
        }
        for k in 0..keys {
            let x = ((k % 10) * 76 + 16) as u32;
            let y = ((k / 10) * 60 + 16) as u32;
            let va = 0x1000_0000u64 + (k as u64) * 256;
            nvgpu_3d::emit_scissor(&mut pb, x, y, 72, 56);
            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_VERTEX, 2, va, 64);
            nvgpu_3d::emit_bind_cbuf(&mut pb, BIND_GROUP_PIXEL, 2, va, 64);
            nvgpu_3d::emit_draw_arrays_instanced(&mut pb, BEGIN_OP_TRIANGLES, 0, 6, 0, 1);
        }
        nvgpu_3d::emit_flush_wfi(&mut pb);
        core::hint::black_box(&pb);
        pb.len()
    };

    let _ = emit_one();
    let (a0, b0) = crate::mem::alloc_counters();
    let t0 = crate::cpu::now_nanos();
    let mut words = 0u64;
    for _ in 0..frames {
        words += emit_one() as u64;
    }
    let total_ns = crate::cpu::now_nanos().saturating_sub(t0);
    let (a1, b1) = crate::mem::alloc_counters();
    let n = frames.max(1) as u64;
    BenchLegStats {
        frames: n,
        total_ns,
        allocs_per_frame: a1.saturating_sub(a0) / n,
        bytes_per_frame: b1.saturating_sub(b0) / n,
        passes_per_frame: 1,
        draws_per_frame: keys as u64,
        pb_words_per_frame: words / n,
    }
}
