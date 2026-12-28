use alloc::string::String;
use alloc::sync::Arc;

use crate::nvgpu_exec;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::shader_handles::{SurfaceId, SurfaceScope};

use super::super::shader_pack::PassthroughCapability;
use super::super::state::{acquire_pass_scratch, block_ready};
use super::instance::CranosScopedInstance;

/// Creates a `wgpu` instance, adapter, device, and queue wired to CranOS's custom backend
/// with `Global` shared base/app shader visibility (raw caller passthrough SASS is disabled).
pub fn create_gpu_context() -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    create_gpu_context_scoped(SurfaceScope::Global, PassthroughCapability::Denied)
}

/// Creates a surface-scoped `wgpu` context so session-compiled shaders and opaque handles
/// remain strictly isolated to `surface_id` until surface teardown.
pub fn create_gpu_context_for_surface(
    surface_id: u64,
) -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    let sid = SurfaceId::new(surface_id)
        .ok_or_else(|| String::from("surface GPU context requires non-zero surface_id"))?;
    create_gpu_context_scoped(SurfaceScope::Surface(sid), PassthroughCapability::Denied)
}

pub(in crate::wgpu_custom) fn create_gpu_context_scoped(
    owner_surface: SurfaceScope,
    passthrough_cap: PassthroughCapability,
) -> Result<
    (
        wgpu::Instance,
        wgpu::Adapter,
        Arc<wgpu::Device>,
        Arc<wgpu::Queue>,
    ),
    String,
> {
    let instance = wgpu::Instance::from_custom(CranosScopedInstance {
        owner_surface,
        passthrough_cap,
    });
    let adapter = block_ready(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .map_err(|e| format_debug_err("request_adapter: ", &e))?;
    let (device, queue) = block_ready(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .map_err(|e| format_debug_err("request_device: ", &e))?;
    if nvgpu_exec::is_compute_ready() {
        let _ = acquire_pass_scratch();
    }
    Ok((instance, adapter, Arc::new(device), Arc::new(queue)))
}
