mod host;
mod queries;
mod report;
mod store;

pub(crate) use host::MAX_DRIVER_ELF_BYTES;
pub(super) use host::{
    BootProbeResult, BootProbeTarget, DEFAULT_DRIVER_TIME_BUDGET_NS, HOST, MAX_FAULT_ROUNDS,
    SimFaultResetGuard,
};
pub(crate) use queries::{
    completed_trial_summary, installed_driver_is_pci, installed_driver_sha256, pending_trial_info,
};
pub use queries::{
    iommu_driver_domain_active, iommu_hw_present, iommu_pci_isolatable, push_hid_report,
};
pub(super) use report::{DriverJobReport, NEXT_JOB_ID, driver_slot};
pub(super) use store::{
    Fat32DriverStoreIo, SyscallRxScratch, bytes_into_utf8_string, hex_decode_32, hex_encode,
    persist_staged_registry,
};
