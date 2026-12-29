use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::Range;
use core::sync::atomic::Ordering;
use std::sync::Mutex;

use wgpu::custom::{
    ComputePassInterface, DispatchBindGroup, DispatchBuffer, DispatchComputePipeline,
    DispatchQuerySet, DispatchRayTracingPipeline, DispatchRenderBundle, DispatchRenderPipeline,
    DispatchTextureView, RayTracingPassInterface, RenderBundleEncoderInterface,
};

use super::super::resources::{BoundResource, CranosBindGroup, StubHandle};
use super::super::state::{record_backdrop_query_denial, record_backdrop_readback_denial};
use super::commands::RecordedOp;

#[derive(Debug)]
pub(super) struct CranosComputePass {
    pub(super) ops: Arc<Mutex<Vec<RecordedOp>>>,
    pub(super) denied_backdrop_access: bool,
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
pub(in crate::wgpu_custom) struct CranosBundleEncoder;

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
pub(super) struct CranosRayPass;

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
