//! Kernel-managed PCI MSI and MSI-X interrupt bindings for IOMMU-isolated Ring-3 PCI drivers.

mod attach;
mod io;
mod lease;

pub use lease::DriverMsiLease;
