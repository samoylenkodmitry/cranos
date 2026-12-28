//! Bare-metal NVIDIA GPU architecture descriptors and precompiled Turing (`sm_75`)
//! SASS compute/3D shader libraries for CranOS.
//!
//! Extracted from `crates/cranos-kernel` as a dependency-free `#![no_std]` crate so
//! static SASS shader payloads compile once and stay cached across kernel and runtime
//! iterations.

#![no_std]
#![forbid(unsafe_code)]

pub mod arch;
pub mod kernels;
pub mod qwen4_b_kernels;
pub mod qwen4_v2_kernels;
pub mod shaders_3d;
pub mod ui_kernels;

pub use arch::{
    ALL_SUPPORTED_ARCHES, GSP_RM_VERSION, GpuAllocation, GpuLaunchDesc, GpuTelemetry,
    NVIDIA_VENDOR_ID, NvArch, NvClassIds, NvGspFirmwareProfile, SUBCH_COMPUTE, SUBCH_DMA_COPY,
    VIRTIO_GPU_DEVICE_ID, VIRTIO_VENDOR_ID,
};
pub use kernels::NvKernelBlob;
pub use shaders_3d::{ALL_3D_SHADERS, Nv3dShaderDesc};

/// Named groups of every precompiled `sm_75` compute kernel shipped in `cranos-nv`.
pub static ALL_COMPUTE_KERNEL_GROUPS: &[(&str, &[&NvKernelBlob])] = &[
    ("base", kernels::ALL_BASE_KERNELS),
    ("ui", ui_kernels::ALL_UI_KERNELS),
    ("qwen4_v2", qwen4_v2_kernels::ALL_QWEN4_V2_KERNELS),
    ("qwen4_b", qwen4_b_kernels::ALL_QWEN4_B_KERNELS),
];
