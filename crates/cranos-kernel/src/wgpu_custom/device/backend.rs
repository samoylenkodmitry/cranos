use alloc::boxed::Box;
use alloc::sync::Arc;
use core::future::ready;
use core::pin::Pin;
use core::sync::atomic::Ordering;
use std::sync::Mutex;

use wgpu::custom::{
    BoxDeviceLostCallback, DeviceInterface, DispatchBindGroup, DispatchBindGroupLayout,
    DispatchBlas, DispatchBuffer, DispatchCommandEncoder, DispatchComputePipeline,
    DispatchExternalTexture, DispatchPipelineCache, DispatchPipelineLayout, DispatchQuerySet,
    DispatchQueue, DispatchRayTracingPipeline, DispatchRenderBundleEncoder, DispatchRenderPipeline,
    DispatchSampler, DispatchShaderModule, DispatchSurface, DispatchTexture, DispatchTlas,
    PopErrorScopeFuture,
};

use cranos_runtime::shader_handles::SurfaceScope;

use super::super::encoder::{CranosBundleEncoder, CranosCommandEncoder};
use super::super::resources::{CranosQuerySet, StubHandle};
use super::super::shader_pack::PassthroughCapability;
use super::super::state::{GLOBAL_STATS, take_ops_vec};
use super::queue::CranosQueue;

#[derive(Debug, Clone)]
pub(super) struct CranosDevice {
    pub(super) info: wgpu::AdapterInfo,
    pub(super) features: wgpu::Features,
    pub(super) owner_surface: SurfaceScope,
    pub(super) passthrough_cap: PassthroughCapability,
}

impl DeviceInterface for CranosDevice {
    fn features(&self) -> wgpu::Features {
        self.features
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits::default()
    }
    fn adapter_info(&self) -> wgpu::AdapterInfo {
        self.info.clone()
    }
    fn is_surface_supported(&self, _: &DispatchSurface) -> bool {
        false
    }
    fn queue(&self) -> DispatchQueue {
        DispatchQueue::custom(CranosQueue {
            owner_surface: self.owner_surface,
        })
    }
    fn create_shader_module(
        &self,
        desc: wgpu::ShaderModuleDescriptor<'_>,
        _: wgpu::ShaderRuntimeChecks,
    ) -> DispatchShaderModule {
        self.build_shader_module(desc)
    }
    unsafe fn create_shader_module_passthrough(
        &self,
        desc: &wgpu::ShaderModuleDescriptorPassthrough<'_>,
    ) -> DispatchShaderModule {
        self.build_shader_module_passthrough(desc)
    }
    fn create_bind_group_layout(
        &self,
        desc: &wgpu::BindGroupLayoutDescriptor<'_>,
    ) -> DispatchBindGroupLayout {
        self.build_bind_group_layout(desc)
    }
    fn create_bind_group(&self, desc: &wgpu::BindGroupDescriptor<'_>) -> DispatchBindGroup {
        self.build_bind_group(desc)
    }
    fn create_pipeline_layout(
        &self,
        _: &wgpu::PipelineLayoutDescriptor<'_>,
    ) -> DispatchPipelineLayout {
        DispatchPipelineLayout::custom(StubHandle)
    }
    fn create_render_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> DispatchRenderPipeline {
        self.build_render_pipeline(desc)
    }
    fn create_mesh_pipeline(&self, _: &wgpu::MeshPipelineDescriptor<'_>) -> DispatchRenderPipeline {
        GLOBAL_STATS
            .render_pipelines
            .fetch_add(1, Ordering::Relaxed);
        DispatchRenderPipeline::custom(StubHandle)
    }
    fn create_compute_pipeline(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> DispatchComputePipeline {
        self.build_compute_pipeline(desc)
    }
    fn create_ray_tracing_pipeline(
        &self,
        _: &wgpu::RayTracingPipelineDescriptor<'_>,
    ) -> DispatchRayTracingPipeline {
        DispatchRayTracingPipeline::custom(StubHandle)
    }
    unsafe fn create_pipeline_cache(
        &self,
        _: &wgpu::PipelineCacheDescriptor<'_>,
    ) -> DispatchPipelineCache {
        DispatchPipelineCache::custom(StubHandle)
    }
    fn create_buffer(&self, desc: &wgpu::BufferDescriptor<'_>) -> DispatchBuffer {
        self.build_buffer(desc)
    }
    fn create_texture(&self, desc: &wgpu::TextureDescriptor<'_>) -> DispatchTexture {
        self.build_texture(desc)
    }
    fn create_external_texture(
        &self,
        _: &wgpu::ExternalTextureDescriptor<'_>,
        _: &[&wgpu::TextureView],
    ) -> DispatchExternalTexture {
        DispatchExternalTexture::custom(StubHandle)
    }
    fn create_blas(
        &self,
        _: &wgpu::CreateBlasDescriptor<'_>,
        _: wgpu::BlasGeometrySizeDescriptors,
    ) -> (Option<u64>, DispatchBlas) {
        (None, DispatchBlas::custom(StubHandle))
    }
    fn create_tlas(&self, _: &wgpu::CreateTlasDescriptor<'_>) -> DispatchTlas {
        DispatchTlas::custom(StubHandle)
    }
    fn create_sampler(&self, desc: &wgpu::SamplerDescriptor<'_>) -> DispatchSampler {
        self.build_sampler(desc)
    }
    fn create_query_set(&self, desc: &wgpu::QuerySetDescriptor<'_>) -> DispatchQuerySet {
        DispatchQuerySet::custom(CranosQuerySet {
            ty: desc.ty,
            count: desc.count,
        })
    }
    fn create_command_encoder(
        &self,
        _: &wgpu::CommandEncoderDescriptor<'_>,
    ) -> DispatchCommandEncoder {
        DispatchCommandEncoder::custom(CranosCommandEncoder {
            ops: Arc::new(Mutex::new(take_ops_vec())),
        })
    }
    fn create_render_bundle_encoder(
        &self,
        _: &wgpu::RenderBundleEncoderDescriptor<'_>,
    ) -> DispatchRenderBundleEncoder {
        DispatchRenderBundleEncoder::custom(CranosBundleEncoder)
    }
    fn set_device_lost_callback(&self, _: BoxDeviceLostCallback) {}
    fn on_uncaptured_error(&self, _: Arc<dyn wgpu::UncapturedErrorHandler>) {}
    fn push_error_scope(&self, _: wgpu::ErrorFilter) -> u32 {
        0
    }
    fn pop_error_scope(&self, _: u32) -> Pin<Box<dyn PopErrorScopeFuture>> {
        Box::pin(ready(None))
    }
    unsafe fn start_graphics_debugger_capture(&self) {}
    unsafe fn stop_graphics_debugger_capture(&self) {}
    fn poll(&self, _: wgpu::wgt::PollType<u64>) -> Result<wgpu::PollStatus, wgpu::PollError> {
        Ok(wgpu::PollStatus::QueueEmpty)
    }
    fn get_internal_counters(&self) -> wgpu::InternalCounters {
        Default::default()
    }
    fn generate_allocator_report(&self) -> Option<wgpu::AllocatorReport> {
        None
    }
    fn destroy(&self) {}
}
