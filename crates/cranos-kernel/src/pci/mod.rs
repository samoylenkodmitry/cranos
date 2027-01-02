//! The boot inventory covers segment zero in bus, device and function order.
//! Drivers can still read live configuration registers after discovery.

mod config;
mod inventory;
mod msi;
mod s3;
mod scan;

pub(crate) use config::{
    inl, inw, outl, outw, pci_disable_bus_master, pci_read8, pci_read16, pci_read32, pci_write8,
    pci_write16, pci_write32,
};
pub(crate) use inventory::{devices, discover};
pub(crate) use msi::{disable_msi, enable_msi, find_capability};
pub(crate) use s3::{restore_state_after_s3, save_state_for_s3};
pub use scan::Device;
