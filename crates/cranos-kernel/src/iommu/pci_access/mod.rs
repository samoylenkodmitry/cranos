//! PCI configuration-space helpers, FLR, BAR sizing, claimed-device validation, and exclusive
//! `PciFunctionLease` ownership for Ring-3 drivers and IOMMU isolation domains.

mod bar;
mod cfg;
mod flr;
mod lease;
mod validate;

pub use bar::probe_unclaimed_pci_bar_mmio;
pub(super) use bar::read_pci_bar0_mmio;
pub(super) use cfg::{
    discover_nvidia_slot_funcs, pci_bridge_bus_range, pci_read16, pci_write16, read_pci_cfg_header,
    read_pci_target,
};
pub use cfg::{pci_has_pcie_cap, probe_pci_msix_capability, read_leased_pci_cfg32};
pub use flr::{pcie_flr, verify_legacy_pci_dma_idle};
pub(super) use flr::{pcie_flr_silenced, quiesce_pci_dma};
pub use lease::{PciFunctionLease, probe_unclaimed_pci_device, set_pci_driver_mmio_only};
pub(super) use validate::validate_host_driver_pci_target;
