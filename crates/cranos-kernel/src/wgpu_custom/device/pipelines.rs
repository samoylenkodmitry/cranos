use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use wgpu::custom::{
    DispatchBindGroup, DispatchBindGroupLayout, DispatchComputePipeline, DispatchRenderPipeline,
};

use crate::nvgpu_3d::{self, BEGIN_OP_TRIANGLES, BlendState};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_stage_entry_key;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::{
    InlineCopyList, InlineItemList,
};
use cranos_runtime::shader_handles::OpaqueShaderHandle;

use super::super::render_pass::{map_blend_factor, map_blend_op, map_compare, map_vertex_format};
use super::super::resources::{
    BoundResource, CranosBindGroup, CranosBindGroupLayout, CranosBuffer, CranosRenderPipeline,
    CranosSampler, CranosShader, CranosTextureView, RenderPipelineData, StubHandle, UploadedStage,
    buffer_gpu_span,
};
use super::super::shader_pack::{
    authorize_stage_handle, resolve_packed_stage_with_key_for_surface,
};
use super::super::state::GLOBAL_STATS;
use super::backend::CranosDevice;

impl CranosDevice {
    pub(super) fn build_bind_group_layout(
        &self,
        desc: &wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> DispatchBindGroupLayout {
        let mut dyn_bindings = InlineCopyList::new(0u32);
        for e in desc.entries {
            if let wgpu::BindingType::Buffer {
                has_dynamic_offset: true,
                ..
            } = e.ty
            {
                dyn_bindings.push(e.binding);
            }
        }
        dyn_bindings.sort_unstable();
        DispatchBindGroupLayout::custom(CranosBindGroupLayout(dyn_bindings))
    }

    pub(super) fn build_bind_group(
        &self,
        desc: &wgpu::BindGroupDescriptor<'_>,
    ) -> DispatchBindGroup {
        let dyn_bindings = desc
            .layout
            .as_custom::<CranosBindGroupLayout>()
            .map(|l| l.0.as_slice())
            .unwrap_or(&[]);
        const MAX_INLINE_BG_ENTRIES: usize = 16;
        let entry_count = desc.entries.len();
        let mut entries = InlineItemList::new();
        let mut sorted_idx = InlineCopyList::<usize, MAX_INLINE_BG_ENTRIES>::new(0);
        sorted_idx.extend(0..entry_count);
        sorted_idx.sort_unstable_by_key(|&i| desc.entries[i].binding);
        for &idx in sorted_idx.iter() {
            let e = &desc.entries[idx];
            match &e.resource {
                wgpu::BindingResource::Buffer(bb) => {
                    if let Some(b) = bb.buffer.as_custom::<CranosBuffer>() {
                        let (va, buf_end) = buffer_gpu_span(b.0.vram, b.0.size)
                            .map_or((0, 0), |(base_va, span_size)| {
                                (base_va + bb.offset, base_va + span_size)
                            });
                        let sz = bb
                            .size
                            .map_or_else(|| b.0.size.saturating_sub(bb.offset), |s| s.get())
                            as u32;
                        let uniform = b.0.usage.contains(wgpu::BufferUsages::UNIFORM);
                        let storage = b.0.usage.contains(wgpu::BufferUsages::STORAGE);
                        let dynamic_offset = dyn_bindings.binary_search(&e.binding).is_ok();
                        let keep_shadow = uniform
                            && sz as usize
                                >= cranos_runtime::quad_compositor::QUAD_COMPOSITE_UNIFORM_BYTES;
                        if va != 0 || keep_shadow {
                            entries.push(BoundResource::Buffer {
                                binding: e.binding,
                                va,
                                buf_end,
                                size: sz,
                                explicit_size: bb.size.is_some(),
                                uniform: uniform || !storage,
                                storage,
                                dynamic_offset,
                                shadow_buf: keep_shadow.then(|| (Arc::clone(&b.0), bb.offset)),
                            });
                        }
                    }
                }
                wgpu::BindingResource::TextureView(tv) => {
                    if let Some(v) = tv.as_custom::<CranosTextureView>() {
                        entries.push(BoundResource::Texture {
                            binding: e.binding,
                            tex: Arc::clone(&v.0),
                        });
                    }
                }
                wgpu::BindingResource::Sampler(s) => {
                    if let Some(cs) = s.as_custom::<CranosSampler>() {
                        entries.push(BoundResource::Sampler {
                            binding: e.binding,
                            tsc: cs.0,
                        });
                    }
                }
                _ => {}
            }
        }
        DispatchBindGroup::custom(CranosBindGroup(Arc::new(entries)))
    }

    pub(super) fn build_render_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> DispatchRenderPipeline {
        GLOBAL_STATS
            .render_pipelines
            .fetch_add(1, Ordering::Relaxed);
        let resolve_and_tag =
            |m: &wgpu::ShaderModule,
             ep: Option<&str>,
             constants: &[(&str, f64)],
             entry_key_buf: &mut String|
             -> (String, Option<(OpaqueShaderHandle, Option<UploadedStage>)>) {
                let s = m.as_custom::<CranosShader>();
                let lbl = s.map_or("?", |sh| sh.label.as_str());
                let entry_key = match ep {
                    Some(entry) => resolve_stage_entry_key(entry, constants, entry_key_buf),
                    None => "?",
                };
                let mut tag = String::with_capacity(lbl.len() + 1 + entry_key.len());
                tag.push_str(lbl);
                tag.push(':');
                tag.push_str(entry_key);
                let resolved = s.and_then(|sh| {
                    if let Some(handle) = sh.handle {
                        return authorize_stage_handle(handle, self.owner_surface)
                            .map(|stage| (handle, stage));
                    }
                    let (kind, source_hash) = sh.source?;
                    resolve_packed_stage_with_key_for_surface(
                        self.owner_surface,
                        &sh.label,
                        kind,
                        source_hash,
                        ep?,
                        entry_key,
                        constants,
                    )
                });
                (tag, resolved)
            };
        let mut entry_key_buf = String::new();
        let (vs_tag, vs_resolved) = resolve_and_tag(
            desc.vertex.module,
            desc.vertex.entry_point,
            desc.vertex.compilation_options.constants,
            &mut entry_key_buf,
        );
        let (fs_tag, fs_resolved) = match desc.fragment.as_ref() {
            Some(f) => resolve_and_tag(
                f.module,
                f.entry_point,
                f.compilation_options.constants,
                &mut entry_key_buf,
            ),
            None => (String::new(), None),
        };
        let (vs_handle, vs) = match vs_resolved {
            Some((h, st)) => (Some(h), st),
            None => (None, None),
        };
        let (fs_handle, fs) = match fs_resolved {
            Some((h, st)) => (Some(h), st),
            None => (None, None),
        };
        let mut vertex_streams = InlineCopyList::new((0u32, false));
        let mut vertex_attrs = InlineCopyList::new((0u32, 0u32));
        for (slot, layout) in desc.vertex.buffers.iter().enumerate() {
            let Some(layout) = layout.as_ref() else {
                vertex_streams.push((0, false));
                continue;
            };
            vertex_streams.push((
                layout.array_stride as u32,
                layout.step_mode == wgpu::VertexStepMode::Instance,
            ));
            for a in layout.attributes {
                if let Some((bw, nt)) = map_vertex_format(a.format) {
                    vertex_attrs.push((
                        a.shader_location,
                        nvgpu_3d::encode_vertex_attr(slot as u32, a.offset as u32, bw, nt),
                    ));
                }
            }
        }
        let blend = desc
            .fragment
            .as_ref()
            .and_then(|f| f.targets.first())
            .and_then(|t| t.as_ref())
            .and_then(|t| t.blend)
            .map(|b| BlendState {
                color_op: map_blend_op(b.color.operation),
                color_src: map_blend_factor(b.color.src_factor),
                color_dst: map_blend_factor(b.color.dst_factor),
                alpha_op: map_blend_op(b.alpha.operation),
                alpha_src: map_blend_factor(b.alpha.src_factor),
                alpha_dst: map_blend_factor(b.alpha.dst_factor),
            });
        let (depth_test, depth_write, depth_func) =
            desc.depth_stencil
                .as_ref()
                .map_or((false, false, 0x0207), |d| {
                    let cmp = d.depth_compare.unwrap_or(wgpu::CompareFunction::Always);
                    (
                        cmp != wgpu::CompareFunction::Always,
                        d.depth_write_enabled.unwrap_or(false),
                        map_compare(cmp),
                    )
                });
        let topology = match desc.primitive.topology {
            wgpu::PrimitiveTopology::PointList => 0,
            wgpu::PrimitiveTopology::LineList => 1,
            wgpu::PrimitiveTopology::LineStrip => 3,
            wgpu::PrimitiveTopology::TriangleStrip => 5,
            _ => BEGIN_OP_TRIANGLES,
        };
        let quad_composite_blend = desc
            .fragment
            .as_ref()
            .and_then(|f| f.module.as_custom::<CranosShader>())
            .filter(|s| s.label == cranos_runtime::quad_compositor::QUAD_COMPOSITE_SHADER_LABEL)
            .map(|_| {
                desc.fragment
                    .as_ref()
                    .and_then(|f| f.targets.first())
                    .and_then(|t| t.as_ref())
                    .and_then(|t| t.blend)
                    .is_some_and(|b| b != wgpu::BlendState::REPLACE)
            });
        DispatchRenderPipeline::custom(CranosRenderPipeline(Arc::new(RenderPipelineData {
            owner_surface: self.owner_surface,
            vs_handle,
            fs_handle,
            vs,
            fs,
            vs_tag,
            fs_tag,
            vertex_streams,
            vertex_attrs,
            blend,
            depth_test,
            depth_write,
            depth_func,
            topology,
            quad_composite_blend,
        })))
    }

    pub(super) fn build_compute_pipeline(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> DispatchComputePipeline {
        GLOBAL_STATS
            .compute_pipelines
            .fetch_add(1, Ordering::Relaxed);
        if let Some(sh) = desc.module.as_custom::<CranosShader>()
            && let Some(handle) = sh.handle
        {
            let _ = authorize_stage_handle(handle, self.owner_surface);
        }
        DispatchComputePipeline::custom(StubHandle)
    }
}
