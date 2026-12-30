//! Bare-metal VirtIO 1.0 modern PCI (`0x1AF4:0x1050`) 2D GPU `controlq` driver.
//!
//! Enables hardware-style 2D resource creation, backing attachment, scanout setup,
//! host transfer, and flush under QEMU/KVM when no NVIDIA Turing PCIe GPU is present.

mod controlq;
mod init;
mod pci_mmio;

#[cfg_attr(
    not(all(feature = "desktop-demo", feature = "wgpu-custom")),
    allow(unused_imports)
)]
pub use init::present_2d;
pub use init::{claimed_pci_bdf, run_probe};
