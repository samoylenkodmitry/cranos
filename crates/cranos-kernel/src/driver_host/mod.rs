//! Kernel Ring-3 driver host, capability mediation, fault recovery, and persistent two-bank
//! registry (Track F Stage 4, extends #2).
//!
//! Drivers execute inside isolated Ring-3 `HeadlessProcess` address spaces with private PML4 page
//! tables and LAPIC preemption. Device authority is mediated exclusively through `INT 0x81`
//! `SYS_DRV_OP` against a kernel-owned [`cranos_runtime::driver_sdk::GrantTable`], unconditionally
//! revoked on exit, fault, timeout, or cancellation. PCI DMA capabilities fail closed unless an
//! active per-driver hardware IOMMU isolation domain exists.

mod lifecycle;
mod pci_binding;
mod state;
mod status;
mod syscalls;

pub use lifecycle::{
    cancel_json, fault_json, install_json, poll, restore, rollback_json, trial_json, uninstall_json,
};
pub(crate) use lifecycle::{install_from_dev_op, rollback_by_name};
pub use pci_binding::{PciDriverBinding, PciTeardownTelemetry};
pub(crate) use pci_binding::{
    UsbInterfaceQuiesceGuard, check_trial_usb_free, installed_manifest_for_service,
    record_service_receipt,
};
pub(crate) use state::{
    MAX_DRIVER_ELF_BYTES, completed_trial_summary, installed_driver_is_pci,
    installed_driver_sha256, pending_trial_info,
};
pub use state::{
    iommu_driver_domain_active, iommu_hw_present, iommu_pci_isolatable, push_hid_report,
};
pub use status::{
    camera_replay_attach_json, camera_replay_detach_json, camera_replay_disconnect_json,
    camera_replay_reconnect_json, camera_status_json, job_status_json, receipts_json, status_json,
};
pub use syscalls::handle_syscall;
