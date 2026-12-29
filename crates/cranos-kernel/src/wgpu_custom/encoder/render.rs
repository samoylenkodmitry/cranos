use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::Ordering;
use std::sync::Mutex;

use wgpu::custom::{
    DispatchBindGroup, DispatchBuffer, DispatchQuerySet, DispatchRenderBundle,
    DispatchRenderPipeline, RenderPassInterface,
};

use cranos_runtime::wgpu_batch::RenderPassStateTracker;

use super::super::resources::{
    BoundResource, CranosBindGroup, CranosBuffer, CranosRenderPipeline, TextureInner,
    buffer_gpu_span,
};
use super::super::state::{
    record_backdrop_query_denial, record_backdrop_readback_denial, recycle_cmd_vec,
};
use super::commands::{PassCmd, RecordedOp};

#[derive(Debug)]
pub(super) struct CranosRenderPass {
    pub(super) ops: Arc<Mutex<Vec<RecordedOp>>>,
    pub(super) target: Option<Arc<TextureInner>>,
    pub(super) clear_rgba: Option<[f32; 4]>,
    pub(super) depth_target: Option<Arc<TextureInner>>,
    pub(super) clear_depth: Option<f32>,
    pub(super) clear_stencil: Option<u32>,
    pub(super) cmds: Vec<PassCmd>,
    pub(super) draws: u64,
    pub(super) state: RenderPassStateTracker,
    pub(super) touches_scoped_backdrop: bool,
    pub(super) has_queries: bool,
    pub(super) denied: bool,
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
