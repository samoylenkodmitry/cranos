//! Bare-metal PCIe passthrough runtime bridging [`cranos_runtime::pci_passthrough`] and
//! [`cranos_runtime::npt_plan`] into CranOS's AMD `SVM` hypervisor (`svm/`, `npt/`).
//!
//! Responsibilities:
//! - Quiesced physical GPU slot discovery (`07:00.0..3` -> virtual `00:01.0..3`) with interrupts
//!   masked across the brief BAR size-probe window and immediate BAR/ROM restoration.
//! - Live NPT synchronization via [`crate::npt::NptTable::apply_diff`] whenever guest PCI `COMMAND`
//!   or BAR registers change, carving 4 KiB MSI-X trap holes and excluding reserved/ECAM windows.
//! - Virtual PCI Type-1 (`0xCF8`/`0xCFC..=0xCFF`) and virtual ECAM (`0xF800_0000..0xF810_0000`,
//!   advertised via AMD `MSR_FAM10H_MMIO_CONF_BASE = 0xC001_0058`) config-space access.
//! - Physical MSI / MSI-X reprogramming to host BSP LAPIC vectors (`idt::GPU_MSI_VECTOR_BASE`)
//!   and host-to-guest interrupt forwarding via `VMCB_EVENTINJ`.

mod access;
mod aperture;
mod discover;
mod irq;
mod runtime;
mod types;

pub use aperture::{
    read_func0_bar1_base_and_max_size, snapshot_host_bar1_block,
    verify_and_restore_host_bar1_aperture,
};
pub use runtime::GpuPassthroughRuntime;
pub use types::{
    MSR_FAM10H_MMIO_CONF_BASE, VIRTUAL_ECAM_BASE, VIRTUAL_ECAM_MSR_VALUE, VIRTUAL_ECAM_SIZE,
};
