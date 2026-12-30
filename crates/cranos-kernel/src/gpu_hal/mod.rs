//! Compact bare-metal GPU hardware abstraction layer (HAL) isolating Turing (`sm_75`)
//! channel/memory operations while delegating GSP-RM `570.144` class metadata,
//! `QMD v03_00` (`sm_86`/`sm_89`), compute/DMA pushbuffers, and GPFIFO codecs to pure-safe
//! [`cranos_runtime::gpu_hal_arch`].

mod diagnostics;
mod pci;
mod qmd;
mod turing;

pub use diagnostics::{arch_selftest_json, status_json};
pub use pci::pci_probe_virtio_gpu;
#[cfg_attr(not(feature = "wgpu-custom"), allow(unused_imports))]
pub use pci::{active_nvidia_sm, pci_probe_nvidia};
pub use qmd::fill_qmd_v03_00_with_release;
