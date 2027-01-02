//! Non-blocking VirtIO 1.2 `virtio-gpu` Venus (`capset 4`) MMIO device (`0xD000_3000`, IRQ 7).
//!
//! Advertises `VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_RESOURCE_BLOB | VIRTIO_GPU_F_CONTEXT_INIT`,
//! VirtIO 1.2 `SHM` (`VIRTIO_GPU_SHM_ID_HOST_VISIBLE = 1`), and [`VirtioGpuConfig::for_venus_client`].
//! Descriptors complete asynchronously once the GPU-service micro-VM replies and any associated
//! [`GuestNptAction`] has been applied to this app guest's own `NptTable`.

mod chain;
mod completions;
mod device;
mod mmio;

pub(super) use device::VenusDevice;
