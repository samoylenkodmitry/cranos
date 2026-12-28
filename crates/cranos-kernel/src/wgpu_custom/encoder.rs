// Command recording (`PassCmd`, `RecordedOp`, `CommandEncoder`, `RenderPass`, `ComputePass`).

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::Ordering;
use std::sync::Mutex;

use wgpu::custom::{
    CommandBufferInterface, CommandEncoderInterface, ComputePassInterface, DispatchBindGroup,
    DispatchBuffer, DispatchCommandBuffer, DispatchComputePass, DispatchComputePipeline,
    DispatchQuerySet, DispatchRayTracingPass, DispatchRayTracingPipeline, DispatchRenderBundle,
    DispatchRenderPass, DispatchRenderPipeline, DispatchTexture, DispatchTextureView,
    RayTracingPassInterface, RenderBundleEncoderInterface, RenderPassInterface,
};

use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::InlineItemList;
use cranos_runtime::wgpu_batch::{DynOffsets, RenderPassStateTracker};

use super::resources::{
    BoundResource, BufferInner, CranosBindGroup, CranosBuffer, CranosRenderPipeline, CranosTexture,
    CranosTextureView, StubHandle, TextureInner, buffer_gpu_span,
};
use super::state::{
    record_backdrop_query_denial, record_backdrop_readback_denial, recycle_cmd_vec, take_cmd_vec,
};

#[derive(Debug, Clone)]
pub(super) enum PassCmd {
    SetPipeline(CranosRenderPipeline),
    SetBindGroup {
        group: u32,
        entries: Arc<InlineItemList<BoundResource, 8>>,
        dyn_offsets: DynOffsets,
    },
    SetVertexBuffer {
        slot: u32,
        va: u64,
        size: u32,
    },
    SetIndexBuffer {
        va: u64,
        size: u32,
        is_u32: bool,
    },
    SetScissor {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    SetViewport {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        min_d: f32,
        max_d: f32,
    },
    Draw {
        first: u32,
        count: u32,
        first_inst: u32,
        inst_count: u32,
    },
    DrawIndexed {
        first: u32,
        count: u32,
        base_vertex: i32,
        first_inst: u32,
        inst_count: u32,
    },
}

#[derive(Debug)]
pub(super) enum RecordedOp {
    CopyBuf {
        src: Arc<BufferInner>,
        src_off: u64,
        dst: Arc<BufferInner>,
        dst_off: u64,
        len: usize,
    },
    CopyBufToTex {
        src: Arc<BufferInner>,
        src_off: u64,
        src_bpr: u32,
        dst: Arc<TextureInner>,
        rows: u32,
    },
    CopyTexToBuf {
        src: Arc<TextureInner>,
        dst: Arc<BufferInner>,
        dst_off: u64,
        dst_bpr: u32,
        rows: u32,
    },
    CopyTexToTex {
        src: Arc<TextureInner>,
        src_x: u32,
        src_y: u32,
        dst: Arc<TextureInner>,
        dst_x: u32,
        dst_y: u32,
        width: u32,
        rows: u32,
    },
    ComputeDispatch,
    RenderPass {
        target: Option<Arc<TextureInner>>,
        clear_rgba: Option<[f32; 4]>,
        depth_target: Option<Arc<TextureInner>>,
        clear_depth: Option<f32>,
        clear_stencil: Option<u32>,
        cmds: Vec<PassCmd>,
        draws: u64,
    },
}

#[derive(Debug, Default)]
pub(super) struct CranosCommandBuffer(pub(super) Mutex<Vec<RecordedOp>>);
impl CommandBufferInterface for CranosCommandBuffer {}

#[derive(Debug, Default)]
pub(super) struct CranosCommandEncoder {
    pub(super) ops: Arc<Mutex<Vec<RecordedOp>>>,
}

#[derive(Debug)]
struct CranosComputePass {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    denied_backdrop_access: bool,
}
impl Drop for CranosComputePass {
    fn drop(&mut self) {}
}
impl ComputePassInterface for CranosComputePass {
    fn set_pipeline(&mut self, _: &DispatchComputePipeline) {}
    fn set_bind_group(&mut self, _: u32, bind_group: Option<&DispatchBindGroup>, _: &[u32]) {
        if let Some(bg) = bind_group.and_then(|g| g.as_custom::<CranosBindGroup>())
            && bg.0.iter().any(|e| {
                matches!(e, BoundResource::Texture { tex, .. } if tex.scoped_backdrop.load(Ordering::Acquire))
            })
        {
            self.denied_backdrop_access = true;
            record_backdrop_readback_denial();
        }
    }
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {
        if self.denied_backdrop_access {
            record_backdrop_query_denial();
        }
    }
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {
        if self.denied_backdrop_access {
            record_backdrop_query_denial();
        }
    }
    fn end_pipeline_statistics_query(&mut self) {}
    fn dispatch_workgroups(&mut self, _x: u32, _y: u32, _z: u32) {
        if self.denied_backdrop_access {
            record_backdrop_readback_denial();
            return;
        }
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::ComputeDispatch);
        }
    }
    fn dispatch_workgroups_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        if self.denied_backdrop_access {
            record_backdrop_readback_denial();
        }
    }
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTextureView>>,
    ) {
    }
}

#[derive(Debug)]
struct CranosRenderPass {
    ops: Arc<Mutex<Vec<RecordedOp>>>,
    target: Option<Arc<TextureInner>>,
    clear_rgba: Option<[f32; 4]>,
    depth_target: Option<Arc<TextureInner>>,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
    cmds: Vec<PassCmd>,
    draws: u64,
    state: RenderPassStateTracker,
    touches_scoped_backdrop: bool,
    has_queries: bool,
    denied: bool,
}
impl Drop for CranosRenderPass {
    fn drop(&mut self) {
        if self.denied {
            recycle_cmd_vec(core::mem::take(&mut self.cmds));
            return;
        }
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::RenderPass {
                target: self.target.take(),
                clear_rgba: self.clear_rgba,
                depth_target: self.depth_target.take(),
                clear_depth: self.clear_depth,
                clear_stencil: self.clear_stencil,
                cmds: core::mem::take(&mut self.cmds),
                draws: self.draws,
            });
        }
    }
}

impl RenderPassInterface for CranosRenderPass {
    fn set_pipeline(&mut self, pipeline: &DispatchRenderPipeline) {
        if self.denied {
            return;
        }
        if let Some(p) = pipeline.as_custom::<CranosRenderPipeline>() {
            let ptr = Arc::as_ptr(&p.0) as usize;
            if self.state.update_pipeline(ptr) {
                self.cmds
                    .push(PassCmd::SetPipeline(CranosRenderPipeline(Arc::clone(&p.0))));
            }
        }
    }
    fn set_bind_group(
        &mut self,
        index: u32,
        bind_group: Option<&DispatchBindGroup>,
        offsets: &[u32],
    ) {
        if let Some(bg) = bind_group.and_then(|g| g.as_custom::<CranosBindGroup>()) {
            let binds_backdrop = bg.0.iter().any(|e| {
                matches!(e, BoundResource::Texture { tex, .. } if tex.scoped_backdrop.load(Ordering::Acquire))
            });
            let binds_storage =
                bg.0.iter()
                    .any(|e| matches!(e, BoundResource::Buffer { storage: true, .. }));
            if binds_backdrop {
                self.touches_scoped_backdrop = true;
                if self.has_queries {
                    self.denied = true;
                    record_backdrop_query_denial();
                    return;
                }
            }
            if self.touches_scoped_backdrop && binds_storage {
                self.denied = true;
                record_backdrop_readback_denial();
                return;
            }
            if self.denied {
                return;
            }
            let ptr = Arc::as_ptr(&bg.0).cast::<()>() as usize;
            if let Some(dyn_offsets) = self.state.update_bind_group(index, ptr, offsets) {
                self.cmds.push(PassCmd::SetBindGroup {
                    group: index,
                    entries: Arc::clone(&bg.0),
                    dyn_offsets,
                });
            }
        }
    }
    fn set_index_buffer(
        &mut self,
        buffer: &DispatchBuffer,
        format: wgpu::IndexFormat,
        offset: u64,
        size: Option<u64>,
    ) {
        if let Some(b) = buffer.as_custom::<CranosBuffer>()
            && let Some((va, _)) = buffer_gpu_span(b.0.vram, b.0.size)
        {
            let bytes = size.unwrap_or_else(|| b.0.size.saturating_sub(offset)) as u32;
            let resolved_va = va + offset;
            let is_u32 = format == wgpu::IndexFormat::Uint32;
            if self.state.update_index_buffer(resolved_va, bytes, is_u32) {
                self.cmds.push(PassCmd::SetIndexBuffer {
                    va: resolved_va,
                    size: bytes,
                    is_u32,
                });
            }
        }
    }
    fn set_vertex_buffer(
        &mut self,
        slot: u32,
        buffer: Option<&DispatchBuffer>,
        offset: u64,
        size: Option<u64>,
    ) {
        if let Some(b) = buffer.and_then(|buf| buf.as_custom::<CranosBuffer>())
            && let Some((va, _)) = buffer_gpu_span(b.0.vram, b.0.size)
        {
            let bytes = size.unwrap_or_else(|| b.0.size.saturating_sub(offset)) as u32;
            let resolved_va = va + offset;
            if self.state.update_vertex_buffer(slot, resolved_va, bytes) {
                self.cmds.push(PassCmd::SetVertexBuffer {
                    slot,
                    va: resolved_va,
                    size: bytes,
                });
            }
        }
    }
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn set_blend_constant(&mut self, _: wgpu::Color) {}
    fn set_scissor_rect(&mut self, x: u32, y: u32, w: u32, h: u32) {
        if self.state.update_scissor(x, y, w, h) {
            self.cmds.push(PassCmd::SetScissor { x, y, w, h });
        }
    }
    fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, min_d: f32, max_d: f32) {
        if self.state.update_viewport(x, y, w, h, min_d, max_d) {
            self.cmds.push(PassCmd::SetViewport {
                x,
                y,
                w,
                h,
                min_d,
                max_d,
            });
        }
    }
    fn set_stencil_reference(&mut self, _: u32) {}
    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.draws += 1;
        self.cmds.push(PassCmd::Draw {
            first: vertices.start,
            count: vertices.end.saturating_sub(vertices.start),
            first_inst: instances.start,
            inst_count: instances.end.saturating_sub(instances.start),
        });
    }
    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.draws += 1;
        self.cmds.push(PassCmd::DrawIndexed {
            first: indices.start,
            count: indices.end.saturating_sub(indices.start),
            base_vertex,
            first_inst: instances.start,
            inst_count: instances.end.saturating_sub(instances.start),
        });
    }
    fn draw_mesh_tasks(&mut self, _: u32, _: u32, _: u32) {
        self.draws += 1;
    }
    fn draw_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn draw_mesh_tasks_indirect(&mut self, _: &DispatchBuffer, _: u64) {
        self.draws += 1;
    }
    fn multi_draw_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indirect_count(
        &mut self,
        _: &DispatchBuffer,
        _: u64,
        _: &DispatchBuffer,
        _: u64,
        c: u32,
    ) {
        self.draws += c as u64;
    }
    fn multi_draw_mesh_tasks_indirect(&mut self, _: &DispatchBuffer, _: u64, c: u32) {
        self.draws += c as u64;
    }
    fn multi_draw_indexed_indirect_count(
        &mut self,
        _: &DispatchBuffer,
        _: u64,
        _: &DispatchBuffer,
        _: u64,
        c: u32,
    ) {
        self.draws += c as u64;
    }
    fn multi_draw_mesh_tasks_indirect_count(
        &mut self,
        _: &DispatchBuffer,
        _: u64,
        _: &DispatchBuffer,
        _: u64,
        c: u32,
    ) {
        self.draws += c as u64;
    }
    fn write_timestamp(&mut self, _: &DispatchQuerySet, _: u32) {
        self.has_queries = true;
        if self.touches_scoped_backdrop {
            self.denied = true;
            record_backdrop_query_denial();
        }
    }
    fn begin_occlusion_query(&mut self, _: u32) {
        self.has_queries = true;
        if self.touches_scoped_backdrop {
            self.denied = true;
            record_backdrop_query_denial();
        }
    }
    fn end_occlusion_query(&mut self) {}
    fn begin_pipeline_statistics_query(&mut self, _: &DispatchQuerySet, _: u32) {
        self.has_queries = true;
        if self.touches_scoped_backdrop {
            self.denied = true;
            record_backdrop_query_denial();
        }
    }
    fn end_pipeline_statistics_query(&mut self) {}
    fn execute_bundles(&mut self, _: &mut dyn Iterator<Item = &DispatchRenderBundle>) {}
}

#[derive(Debug)]
pub(super) struct CranosBundleEncoder;
impl RenderBundleEncoderInterface for CranosBundleEncoder {
    fn set_pipeline(&mut self, _: &DispatchRenderPipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_index_buffer(
        &mut self,
        _: &DispatchBuffer,
        _: wgpu::IndexFormat,
        _: u64,
        _: Option<u64>,
    ) {
    }
    fn set_vertex_buffer(&mut self, _: u32, _: Option<&DispatchBuffer>, _: u64, _: Option<u64>) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn draw(&mut self, _: Range<u32>, _: Range<u32>) {}
    fn draw_indexed(&mut self, _: Range<u32>, _: i32, _: Range<u32>) {}
    fn draw_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn draw_indexed_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
    fn finish(self, _: &wgpu::RenderBundleDescriptor<'_>) -> DispatchRenderBundle {
        DispatchRenderBundle::custom(StubHandle)
    }
    fn finish_boxed(
        self: Box<Self>,
        desc: &wgpu::RenderBundleDescriptor<'_>,
    ) -> DispatchRenderBundle {
        (*self).finish(desc)
    }
}

#[derive(Debug)]
struct CranosRayPass;
impl Drop for CranosRayPass {
    fn drop(&mut self) {}
}
impl RayTracingPassInterface for CranosRayPass {
    fn set_pipeline(&mut self, _: &DispatchRayTracingPipeline) {}
    fn set_bind_group(&mut self, _: u32, _: Option<&DispatchBindGroup>, _: &[u32]) {}
    fn set_immediates(&mut self, _: u32, _: &[u8]) {}
    fn insert_debug_marker(&mut self, _: &str) {}
    fn push_debug_group(&mut self, _: &str) {}
    fn pop_debug_group(&mut self) {}
    fn trace_rays(&mut self, _: u32, _: u32, _: u32) {}
    fn trace_rays_indirect(&mut self, _: &DispatchBuffer, _: u64) {}
}

impl CommandEncoderInterface for CranosCommandEncoder {
    fn copy_buffer_to_buffer(
        &self,
        source: &DispatchBuffer,
        source_offset: u64,
        destination: &DispatchBuffer,
        destination_offset: u64,
        copy_size: Option<u64>,
    ) {
        let Some(sb) = source.as_custom::<CranosBuffer>() else {
            return;
        };
        let Some(db) = destination.as_custom::<CranosBuffer>() else {
            return;
        };
        let len = copy_size
            .unwrap_or_else(|| sb.0.size.saturating_sub(source_offset))
            .min(db.0.size.saturating_sub(destination_offset)) as usize;
        if let Ok(mut ops) = self.ops.lock() {
            ops.push(RecordedOp::CopyBuf {
                src: Arc::clone(&sb.0),
                src_off: source_offset,
                dst: Arc::clone(&db.0),
                dst_off: destination_offset,
                len,
            });
        }
    }
    fn copy_buffer_to_texture(
        &self,
        src: wgpu::TexelCopyBufferInfo<'_>,
        dst: wgpu::TexelCopyTextureInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        if let (Some(sb), Some(dt)) = (
            src.buffer.as_custom::<CranosBuffer>(),
            dst.texture.as_custom::<CranosTexture>(),
        ) && let Ok(mut ops) = self.ops.lock()
        {
            ops.push(RecordedOp::CopyBufToTex {
                src: Arc::clone(&sb.0),
                src_off: src.layout.offset,
                src_bpr: src.layout.bytes_per_row.unwrap_or(dt.inner.pitch_bytes),
                dst: Arc::clone(&dt.inner),
                rows: size.height.min(dt.inner.height),
            });
        }
    }
    fn copy_texture_to_buffer(
        &self,
        src: wgpu::TexelCopyTextureInfo<'_>,
        dst: wgpu::TexelCopyBufferInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        if let (Some(st), Some(db)) = (
            src.texture.as_custom::<CranosTexture>(),
            dst.buffer.as_custom::<CranosBuffer>(),
        ) {
            if st.inner.scoped_backdrop.load(Ordering::Acquire) {
                record_backdrop_readback_denial();
                return;
            }
            if let Ok(mut ops) = self.ops.lock() {
                ops.push(RecordedOp::CopyTexToBuf {
                    src: Arc::clone(&st.inner),
                    dst: Arc::clone(&db.0),
                    dst_off: dst.layout.offset,
                    dst_bpr: dst.layout.bytes_per_row.unwrap_or(st.inner.pitch_bytes),
                    rows: size.height.min(st.inner.height),
                });
            }
        }
    }
    fn copy_texture_to_texture(
        &self,
        src: wgpu::TexelCopyTextureInfo<'_>,
        dst: wgpu::TexelCopyTextureInfo<'_>,
        size: wgpu::Extent3d,
    ) {
        if let (Some(st), Some(dt)) = (
            src.texture.as_custom::<CranosTexture>(),
            dst.texture.as_custom::<CranosTexture>(),
        ) {
            if st.inner.scoped_backdrop.load(Ordering::Acquire)
                && !dt.inner.scoped_backdrop.load(Ordering::Acquire)
            {
                record_backdrop_readback_denial();
                return;
            }
            if let Ok(mut ops) = self.ops.lock() {
                let w = size
                    .width
                    .min(st.inner.width.saturating_sub(src.origin.x))
                    .min(dt.inner.width.saturating_sub(dst.origin.x));
                let rows = size
                    .height
                    .min(st.inner.height.saturating_sub(src.origin.y))
                    .min(dt.inner.height.saturating_sub(dst.origin.y));
                if w > 0 && rows > 0 && st.inner.bpp == dt.inner.bpp {
                    ops.push(RecordedOp::CopyTexToTex {
                        src: Arc::clone(&st.inner),
                        src_x: src.origin.x,
                        src_y: src.origin.y,
                        dst: Arc::clone(&dt.inner),
                        dst_x: dst.origin.x,
                        dst_y: dst.origin.y,
                        width: w,
                        rows,
                    });
                }
            }
        }
    }
    fn begin_compute_pass(&self, _: &wgpu::ComputePassDescriptor<'_>) -> DispatchComputePass {
        DispatchComputePass::custom(CranosComputePass {
            ops: Arc::clone(&self.ops),
            denied_backdrop_access: false,
        })
    }
    fn begin_render_pass(&self, desc: &wgpu::RenderPassDescriptor<'_>) -> DispatchRenderPass {
        let first = desc.color_attachments.first().and_then(|a| a.as_ref());
        let target = first
            .and_then(|a| a.view.as_custom::<CranosTextureView>())
            .map(|v| Arc::clone(&v.0));
        let clear_rgba = first.and_then(|a| match a.ops.load {
            wgpu::LoadOp::Clear(c) => Some([c.r as f32, c.g as f32, c.b as f32, c.a as f32]),
            wgpu::LoadOp::Load => None,
            _ => None,
        });
        let ds = desc.depth_stencil_attachment.as_ref();
        let depth_target = ds
            .and_then(|d| d.view.as_custom::<CranosTextureView>())
            .map(|v| Arc::clone(&v.0));
        let clear_depth = ds.and_then(|d| {
            d.depth_ops.as_ref().and_then(|ops| match ops.load {
                wgpu::LoadOp::Clear(v) => Some(v),
                _ => None,
            })
        });
        let clear_stencil = ds.and_then(|d| {
            d.stencil_ops.as_ref().and_then(|ops| match ops.load {
                wgpu::LoadOp::Clear(v) => Some(v),
                _ => None,
            })
        });
        let touches_scoped_backdrop = target
            .as_ref()
            .is_some_and(|t| t.scoped_backdrop.load(Ordering::Acquire));
        let has_queries = desc.timestamp_writes.is_some() || desc.occlusion_query_set.is_some();
        let denied = touches_scoped_backdrop && has_queries;
        if denied {
            record_backdrop_query_denial();
        }
        DispatchRenderPass::custom(CranosRenderPass {
            ops: Arc::clone(&self.ops),
            target,
            clear_rgba,
            depth_target,
            clear_depth,
            clear_stencil,
            cmds: take_cmd_vec(),
            draws: 0,
            state: RenderPassStateTracker::new(),
            touches_scoped_backdrop,
            has_queries,
            denied,
        })
    }
    fn begin_ray_tracing_pass(
        &self,
        _: &wgpu::RayTracingPassDescriptor<'_>,
    ) -> DispatchRayTracingPass {
        DispatchRayTracingPass::custom(CranosRayPass)
    }
    fn finish(&mut self) -> DispatchCommandBuffer {
        let taken = self
            .ops
            .lock()
            .map(|mut g| core::mem::take(&mut *g))
            .unwrap_or_default();
        DispatchCommandBuffer::custom(CranosCommandBuffer(Mutex::new(taken)))
    }
    fn clear_texture(&self, _: &DispatchTexture, _: &wgpu::ImageSubresourceRange) {}
    fn clear_buffer(&self, buffer: &DispatchBuffer, offset: u64, size: Option<u64>) {
        if let Some(b) = buffer.as_custom::<CranosBuffer>()
            && let Ok(mut sh) = b.0.shadow.lock()
        {
            let s = (offset as usize).min(sh.len());
            let e = size.map_or(sh.len(), |n| s.saturating_add(n as usize).min(sh.len()));
            sh[s..e].fill(0);
        }
    }
    fn insert_debug_marker(&self, _: &str) {}
    fn push_debug_group(&self, _: &str) {}
    fn pop_debug_group(&self) {}
    fn write_timestamp(&self, _: &DispatchQuerySet, _: u32) {}
    fn resolve_query_set(&self, _: &DispatchQuerySet, _: u32, _: u32, _: &DispatchBuffer, _: u64) {}
    fn mark_acceleration_structures_built<'a>(
        &self,
        _: &mut dyn Iterator<Item = &'a wgpu::Blas>,
        _: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
    }
    fn build_acceleration_structures<'a>(
        &self,
        _: &mut dyn Iterator<Item = &'a wgpu::BlasBuildEntry<'a>>,
        _: &mut dyn Iterator<Item = &'a wgpu::Tlas>,
    ) {
    }
    fn transition_resources<'a>(
        &mut self,
        _: &mut dyn Iterator<Item = wgpu::wgt::BufferTransition<&'a DispatchBuffer>>,
        _: &mut dyn Iterator<Item = wgpu::wgt::TextureTransition<&'a DispatchTexture>>,
    ) {
    }
}
