//! Pure bare-metal read-only PCIe SATA AHCI 1.3 driver for CranOS.
//!
//! Discovers every PCI class `01:06:01` AHCI controller (including AMD 400-series / FCH
//! and QEMU ICH9), attaches active SATA drives without resetting UEFI-trained links,
//! reads arbitrary 48-bit LBAs (`READ DMA EXT`, supporting >2 TiB drives), and audits
//! ATA SMART health/temperature attributes.

mod controller;
mod dma;
mod port;
mod probe;
mod regs;

pub use controller::{
    claimed_pci_bdfs, disk_count, disk_info, init, read_bytes, read_bytes_phys, resume_after_s3,
    shutdown, smart_report, summary_line,
};
