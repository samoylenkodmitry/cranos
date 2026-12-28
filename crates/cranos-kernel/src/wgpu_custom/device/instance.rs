use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use core::future::ready;
use core::pin::Pin;

use wgpu::custom::{
    DispatchAdapter, DispatchSurface, EnumerateAdapterFuture, InstanceInterface,
    RequestAdapterFuture,
};

use crate::gpu_hal;
use cranos_runtime::shader_handles::SurfaceScope;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    write_nvidia_adapter_name_into, write_nvidia_driver_info_into, write_pci_bus_id_into,
    write_virtio_adapter_name_into,
};

use super::super::shader_pack::PassthroughCapability;
use super::adapter::CranosAdapter;

#[derive(Debug)]
pub struct CranosInstance;

impl CranosInstance {
    fn detect_info() -> wgpu::AdapterInfo {
        let devs = gpu_hal::pci_probe_nvidia();
        if let Some(d) = devs.first() {
            let arch_name = d.arch.name();
            let mut name = String::with_capacity(32 + arch_name.len());
            write_nvidia_adapter_name_into(&mut name, arch_name, d.vendor_id, d.device_id);
            let mut pci_bus_id = String::with_capacity(14);
            write_pci_bus_id_into(&mut pci_bus_id, d.bus, d.dev, d.func);
            let mut driver_info = String::with_capacity(24 + arch_name.len());
            write_nvidia_driver_info_into(&mut driver_info, arch_name);
            wgpu::AdapterInfo {
                name,
                vendor: d.vendor_id as u32,
                device: d.device_id as u32,
                device_type: wgpu::DeviceType::DiscreteGpu,
                device_pci_bus_id: pci_bus_id,
                driver: String::from("cranos-nvgpu-gsp-570.144"),
                driver_info,
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 32,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        } else if let Some((bus, dev, func, device_id)) = gpu_hal::pci_probe_virtio_gpu()
            .into_iter()
            .find(|&(b, d, f, _)| !crate::iommu::is_pci_function_reserved_or_quarantined(b, d, f))
        {
            let mut name = String::with_capacity(32);
            write_virtio_adapter_name_into(&mut name, device_id);
            let mut pci_bus_id = String::with_capacity(14);
            write_pci_bus_id_into(&mut pci_bus_id, bus, dev, func);
            wgpu::AdapterInfo {
                name,
                vendor: 0x1AF4,
                device: device_id as u32,
                device_type: wgpu::DeviceType::VirtualGpu,
                device_pci_bus_id: pci_bus_id,
                driver: String::from("cranos-virtio-gpu-shadow"),
                driver_info: String::from("virtio-gpu-pci detected; shadow queue fallback"),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 1,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        } else {
            wgpu::AdapterInfo {
                name: String::from("CranOS Software Shadow Fallback"),
                vendor: 0,
                device: 0,
                device_type: wgpu::DeviceType::Cpu,
                device_pci_bus_id: String::new(),
                driver: String::from("cranos-wgpu-shadow"),
                driver_info: String::from("no Turing PCIe GPU"),
                backend: wgpu::Backend::Noop,
                subgroup_min_size: 1,
                subgroup_max_size: 32,
                transient_saves_memory: Some(false),
                limit_bucket: None,
            }
        }
    }
}

#[derive(Debug)]
pub(super) struct CranosScopedInstance {
    pub(super) owner_surface: SurfaceScope,
    pub(super) passthrough_cap: PassthroughCapability,
}

impl InstanceInterface for CranosScopedInstance {
    fn new(_: wgpu::InstanceDescriptor) -> Self {
        Self {
            owner_surface: SurfaceScope::Global,
            passthrough_cap: PassthroughCapability::Denied,
        }
    }
    unsafe fn create_surface(
        &self,
        _: wgpu::SurfaceTargetUnsafe,
    ) -> Result<DispatchSurface, wgpu::CreateSurfaceError> {
        unreachable!("CranOS uses headless offscreen/GOP targets")
    }
    fn request_adapter(
        &self,
        _: &wgpu::RequestAdapterOptions<'_, '_>,
    ) -> Pin<Box<dyn RequestAdapterFuture>> {
        Box::pin(ready(Ok(DispatchAdapter::custom(CranosAdapter {
            info: CranosInstance::detect_info(),
            owner_surface: self.owner_surface,
            passthrough_cap: self.passthrough_cap,
        }))))
    }
    fn poll_all_devices(&self, _: bool) -> bool {
        true
    }
    fn wgsl_language_features(&self) -> wgpu::WgslLanguageFeatures {
        wgpu::WgslLanguageFeatures::empty()
    }
    fn enumerate_adapters(&self, _: wgpu::Backends) -> Pin<Box<dyn EnumerateAdapterFuture>> {
        Box::pin(ready(vec![DispatchAdapter::custom(CranosAdapter {
            info: CranosInstance::detect_info(),
            owner_surface: self.owner_surface,
            passthrough_cap: self.passthrough_cap,
        })]))
    }
}

impl InstanceInterface for CranosInstance {
    fn new(_: wgpu::InstanceDescriptor) -> Self {
        Self
    }
    unsafe fn create_surface(
        &self,
        _: wgpu::SurfaceTargetUnsafe,
    ) -> Result<DispatchSurface, wgpu::CreateSurfaceError> {
        unreachable!("CranOS uses headless offscreen/GOP targets")
    }
    fn request_adapter(
        &self,
        _: &wgpu::RequestAdapterOptions<'_, '_>,
    ) -> Pin<Box<dyn RequestAdapterFuture>> {
        Box::pin(ready(Ok(DispatchAdapter::custom(CranosAdapter {
            info: Self::detect_info(),
            owner_surface: SurfaceScope::Global,
            passthrough_cap: PassthroughCapability::Denied,
        }))))
    }
    fn poll_all_devices(&self, _: bool) -> bool {
        true
    }
    fn wgsl_language_features(&self) -> wgpu::WgslLanguageFeatures {
        wgpu::WgslLanguageFeatures::empty()
    }
    fn enumerate_adapters(&self, _: wgpu::Backends) -> Pin<Box<dyn EnumerateAdapterFuture>> {
        Box::pin(ready(vec![DispatchAdapter::custom(CranosAdapter {
            info: Self::detect_info(),
            owner_surface: SurfaceScope::Global,
            passthrough_cap: PassthroughCapability::Denied,
        })]))
    }
}
