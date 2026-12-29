use alloc::vec::Vec;

use wgpu::custom::{
    BindGroupInterface, BindGroupLayoutInterface, BlasCompactCallback, BlasInterface,
    ComputePipelineInterface, DispatchBindGroupLayout, ExternalTextureInterface,
    PipelineCacheInterface, PipelineLayoutInterface, RayTracingPipelineInterface,
    RenderBundleInterface, RenderPipelineInterface, SamplerInterface, SurfaceOutputDetailInterface,
    TextureViewInterface, TlasInterface,
};

#[derive(Debug, Clone)]
pub(in crate::wgpu_custom) struct StubHandle;

impl BindGroupLayoutInterface for StubHandle {}
impl BindGroupInterface for StubHandle {}
impl TextureViewInterface for StubHandle {}
impl SamplerInterface for StubHandle {}
impl PipelineLayoutInterface for StubHandle {}
impl RenderBundleInterface for StubHandle {}
impl TlasInterface for StubHandle {}
impl SurfaceOutputDetailInterface for StubHandle {
    fn texture_discard(&self) {}
    fn texture_release(&self) {}
}
impl ExternalTextureInterface for StubHandle {
    fn destroy(&self) {}
}
impl PipelineCacheInterface for StubHandle {
    fn get_data(&self) -> Option<Vec<u8>> {
        None
    }
}
impl BlasInterface for StubHandle {
    fn prepare_compact_async(&self, _cb: BlasCompactCallback) {}
    fn ready_for_compaction(&self) -> bool {
        false
    }
}
impl RenderPipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}
impl ComputePipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
    fn get_subgroup_size(&self) -> Option<u32> {
        Some(32)
    }
}
impl RayTracingPipelineInterface for StubHandle {
    fn get_bind_group_layout(&self, _: u32) -> DispatchBindGroupLayout {
        DispatchBindGroupLayout::custom(StubHandle)
    }
}
