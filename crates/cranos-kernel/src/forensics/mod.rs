//! Bare-metal silicon forensics, crash analysis, and firmware inventory for CranOS.
//!
//! - Machine Check Architecture (MCA / AMD SMCA) crash-bank MSR decoder
//! - PCIe link speed/width degradation & Extended Config Space (MCFG ECAM) AER error audit
//! - SMBIOS 2.1 / 3.0 hardware & DIMM slot inventory (Type 0, 1, 2, 4, 17)
//! - Multi-core SMP full-arena DDR torture test with exact physical error address reporting
//! - UEFI BootOrder / BootXXXX inventory and optional RuntimeServices `BootNext` setter
//! - Unified prioritized triage report and JSON diagnostic bundle export

mod boot_inventory;
mod mca;
mod pcie_audit;
mod ram_torture;
mod smbios;
mod thermal;
mod triage;

pub use boot_inventory::{
    gop_framebuffer_info, init, is_from_loader, memory_map_snapshot, set_uefi_boot_next,
    smbios_phys, uefi_boot_entries_json, uefi_boot_entries_report,
};
pub use mca::mca_report;
pub use pcie_audit::pcie_audit_report;
pub use ram_torture::ram_torture_report;
pub use smbios::smbios_report;
pub use triage::{bundle_json_later, triage_report, triage_report_later};
