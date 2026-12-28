mod devices;
mod mmio_bus;
mod probe;
mod real_ovmf;
mod uefi_probe;
mod uefi_vcpu;
mod vcpu_loop;

pub(super) use devices::{
    VTX_OVMF_FB_CHUNKS, VTX_OVMF_MAX_EXITS, VTX_OVMF_RAM_CHUNKS, VTX_OVMF_WALL_TIMEOUT_NS,
    VtxOvmfDevices, read_ovmf_firmware_from_esp,
};
pub use probe::run_vtx_ovmf_platform_probe;
pub use uefi_probe::run_vtx_uefi_ovmf_probe;
pub(super) use uefi_vcpu::{VTX_UEFI_LFB_CHUNKS, VTX_UEFI_RAM_CHUNKS};
