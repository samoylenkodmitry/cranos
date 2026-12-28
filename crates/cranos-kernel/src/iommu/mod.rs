//! Bare-metal AMD-Vi (`IVRS`) and Intel VT-d (`DMAR`) IOMMU isolation, per-driver PCI DMA/MSI
//! confinement, and exclusive PCIe Function-Level Reset (FLR) handoff.

mod amd_vi;
mod domains;
mod msi;
mod pci_access;
mod probes;
mod state;
mod vtd;

pub use amd_vi::probe_ivrs;
pub use cranos_x86::iommu::{IommuInfo, PciFuncInfo, PciMsixCapability};
pub use domains::{
    DriverPciIsolationGuard, GpuIsolationGuard, active_gpu_read_window, close_gpu_read_window,
    open_gpu_read_window, shutdown_for_warm_handoff,
};
pub use msi::DriverMsiLease;
pub use pci_access::{
    PciFunctionLease, pci_has_pcie_cap, pcie_flr, probe_pci_msix_capability,
    probe_unclaimed_pci_bar_mmio, probe_unclaimed_pci_device, read_leased_pci_cfg32,
    set_pci_driver_mmio_only, verify_legacy_pci_dma_idle,
};
pub use probes::{driver_domain_roundtrip_probe, handoff_gpu_roundtrip};
pub use state::{
    active_driver_domain_bdf, driver_msi_slot_counts, hw_present, is_busy, is_gpu_assigned,
    is_pci_function_reserved_or_quarantined, is_quarantined, pci_isolatable, status_json,
};
