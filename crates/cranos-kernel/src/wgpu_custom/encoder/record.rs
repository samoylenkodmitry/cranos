use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use std::sync::Mutex;

use wgpu::custom::{
    CommandEncoderInterface, DispatchBuffer, DispatchCommandBuffer, DispatchComputePass,
    DispatchQuerySet, DispatchRayTracingPass, DispatchRenderPass, DispatchTexture,
};

use cranos_runtime::wgpu_batch::RenderPassStateTracker;

use super::super::resources::{CranosBuffer, CranosTexture, CranosTextureView};
use super::super::state::{
    record_backdrop_query_denial, record_backdrop_readback_denial, take_cmd_vec,
};
use super::commands::{CranosCommandBuffer, RecordedOp};
use super::compute_bundle::{CranosComputePass, CranosRayPass};
use super::render::CranosRenderPass;

#[derive(Debug, Default)]
pub(in crate::wgpu_custom) struct CranosCommandEncoder {
    pub(in crate::wgpu_custom) ops: Arc<Mutex<Vec<RecordedOp>>>,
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
