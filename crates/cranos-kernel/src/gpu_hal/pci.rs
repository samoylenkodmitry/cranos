use alloc::vec::Vec;
use core::ops::ControlFlow;

use cranos_runtime::gpu_hal_arch::{
    GpuArch, GpuClassIds, NVIDIA_VENDOR_ID, VIRTIO_GPU_DEVICE_ID, VIRTIO_VENDOR_ID,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    gpu_hal_pci_is_display_class, gpu_hal_pci_max_functions, gpu_hal_pci_vendor_device,
};

use crate::ring0;

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct GpuDeviceProbe {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor_id: u16,
    pub device_id: u16,
    pub arch: GpuArch,
    pub classes: Option<GpuClassIds>,
    pub compute_driver_ready: bool,
}

pub(super) fn scan_pci(mut visit: impl FnMut(u8, u8, u8, u16, u16) -> ControlFlow<()>) {
    for bus in 0u8..=255 {
        for dev in 0u8..32 {
            let id0 = ring0::pci_read32(bus, dev, 0, 0x00);
            if id0 == 0xFFFF_FFFF {
                continue;
            }
            let max_fn = gpu_hal_pci_max_functions(ring0::pci_read32(bus, dev, 0, 0x0C));
            for func in 0u8..max_fn {
                let id = ring0::pci_read32(bus, dev, func, 0x00);
                let (vendor, device) = gpu_hal_pci_vendor_device(id);
                if visit(bus, dev, func, vendor, device).is_break() {
                    return;
                }
            }
        }
    }
}

/// Scans PCIe buses for QEMU/KVM `virtio-gpu-pci` (`0x1AF4:0x1050`) display devices.
pub fn pci_probe_virtio_gpu() -> Vec<(u8, u8, u8, u16)> {
    let mut out = Vec::with_capacity(1);
    scan_pci(|bus, dev, func, vendor, device| {
        if vendor == VIRTIO_VENDOR_ID && device == VIRTIO_GPU_DEVICE_ID {
            out.push((bus, dev, func, device));
        }
        ControlFlow::Continue(())
    });
    out
}

/// Scans PCIe buses for NVIDIA display/3D accelerators and reports GSP-RM `570.144` class tables.
pub fn pci_probe_nvidia() -> Vec<GpuDeviceProbe> {
    let mut found = Vec::with_capacity(2);
    scan_pci(|bus, dev, func, vendor_id, device_id| {
        if vendor_id != NVIDIA_VENDOR_ID {
            return ControlFlow::Continue(());
        }
        if !gpu_hal_pci_is_display_class(ring0::pci_read32(bus, dev, func, 0x08)) {
            return ControlFlow::Continue(());
        }
        let arch = GpuArch::from_pci_device(device_id);
        found.push(GpuDeviceProbe {
            bus,
            dev,
            func,
            vendor_id,
            device_id,
            arch,
            classes: arch.classes(),
            compute_driver_ready: arch == GpuArch::TuringSm75,
        });
        ControlFlow::Continue(())
    });
    found
}

/// Returns the SM architecture number (e.g. `75`, `86`, `89`) of the first supported PCIe NVIDIA GPU.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn active_nvidia_sm() -> Option<u32> {
    let mut found = None;
    scan_pci(|bus, dev, func, vendor_id, device_id| {
        if vendor_id != NVIDIA_VENDOR_ID {
            return ControlFlow::Continue(());
        }
        if !gpu_hal_pci_is_display_class(ring0::pci_read32(bus, dev, func, 0x08)) {
            return ControlFlow::Continue(());
        }
        if let Some(sm) = GpuArch::from_pci_device(device_id).sm_number() {
            found = Some(sm);
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    });
    found
}
