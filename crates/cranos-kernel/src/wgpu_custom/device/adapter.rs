use alloc::boxed::Box;
use alloc::vec::Vec;
use core::future::ready;
use core::pin::Pin;

use wgpu::custom::{
    AdapterInterface, DispatchDevice, DispatchQueue, DispatchSurface, RequestDeviceFuture,
};

use cranos_runtime::shader_handles::SurfaceScope;

use super::super::shader_pack::PassthroughCapability;
use super::backend::CranosDevice;
use super::queue::CranosQueue;

#[derive(Debug, Clone)]
pub(super) struct CranosAdapter {
    pub(super) info: wgpu::AdapterInfo,
    pub(super) owner_surface: SurfaceScope,
    pub(super) passthrough_cap: PassthroughCapability,
}

impl AdapterInterface for CranosAdapter {
    fn request_device(
        &self,
        desc: &wgpu::DeviceDescriptor<'_>,
    ) -> Pin<Box<dyn RequestDeviceFuture>> {
        let dev = CranosDevice {
            info: self.info.clone(),
            features: desc.required_features | wgpu::Features::PASSTHROUGH_SHADERS,
            owner_surface: self.owner_surface,
            passthrough_cap: self.passthrough_cap,
        };
        let queue = CranosQueue {
            owner_surface: self.owner_surface,
        };
        Box::pin(ready(Ok((
            DispatchDevice::custom(dev),
            DispatchQueue::custom(queue),
        ))))
    }
    fn is_surface_supported(&self, _: &DispatchSurface) -> bool {
        false
    }
    fn features(&self) -> wgpu::Features {
        wgpu::Features::PASSTHROUGH_SHADERS
    }
    fn limits(&self) -> wgpu::Limits {
        wgpu::Limits::default()
    }
    fn downlevel_capabilities(&self) -> wgpu::DownlevelCapabilities {
        let mut caps = wgpu::DownlevelCapabilities::default();
        // Keep vertex shaders on inline `arc_trig` until `CranosComputePass` dispatches on `0xC5C0`.
        caps.flags.remove(wgpu::DownlevelFlags::COMPUTE_SHADERS);
        caps
    }
    fn get_info(&self) -> wgpu::AdapterInfo {
        self.info.clone()
    }
    fn get_texture_format_features(
        &self,
        format: wgpu::TextureFormat,
    ) -> wgpu::TextureFormatFeatures {
        wgpu::TextureFormatFeatures {
            allowed_usages: format
                .guaranteed_format_features(wgpu::Features::empty())
                .allowed_usages
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            flags: wgpu::TextureFormatFeatureFlags::FILTERABLE,
        }
    }
    fn get_presentation_timestamp(&self) -> wgpu::PresentationTimestamp {
        wgpu::PresentationTimestamp::INVALID_TIMESTAMP
    }
    fn cooperative_matrix_properties(&self) -> Vec<wgpu::wgt::CooperativeMatrixProperties> {
        Vec::new()
    }
    fn ray_tracing_invocation_reorder_mode(&self) -> wgpu::wgt::RayTracingInvocationReorderMode {
        wgpu::wgt::RayTracingInvocationReorderMode::None
    }
}
