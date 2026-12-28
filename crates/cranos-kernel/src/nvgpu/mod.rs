//! Direct bare-metal NVIDIA TU106M (GeForce RTX 2070 Mobile, PCI 10DE:1F14, chip 0x166)
//! hardware driver using raw BAR0 MMIO and NVIDIA's signed `tu106` `570.144` firmware blobs.
//! Zero Linux, zero `nvidia.ko`, zero `libcuda.so`.
//!
//! Preserves VRAM `[0 .. 16 MiB)` untouched so the UEFI GOP framebuffer at BAR1 (`0xE000_0000`)
//! remains live for Cranpose UI, VNC, and KVM streaming.

mod falcon;
mod lifecycle;
mod mmio;
mod rpc;
mod types;
mod vbios;

pub(crate) use lifecycle::wait_gfw_boot_ok;
pub use lifecycle::{
    GspInitJob, has_supported_gpu, init_gsp, is_initializing, is_ready, probe_report,
    shutdown_if_active, summary_line, unload_gsp,
};
pub(crate) use mmio::{
    find_tu106m_pci_bar0, flush_dma_pub, gpu_bar0, gpu_bar1_phys, gpu_temp_c, pci_gpu_bar0,
    probed_nv_arch, rd32_pub, sensor_c, vram_size_mib, wr32_pub,
};
pub use mmio::{pramin_read, pramin_write};
pub(crate) use rpc::{
    drain_gsp_events, rpc_free_client, rpc_rm_alloc, rpc_rm_alloc_resp, rpc_rm_control,
    rpc_set_page_directory,
};
pub use types::DEFAULT_VRAM_TOTAL_BYTES;
