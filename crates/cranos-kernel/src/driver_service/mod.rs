//! Persistent long-lived Ring-3 driver service daemon supervisor (Track F Stage 4h, extends #2
//! and #173).
//!
//! Supervises installed [`cranos_runtime::driver_sdk::DriverLaunchMode::Service`] drivers as
//! long-lived isolated Ring-3 [`crate::worker::HeadlessProcess`] daemons with bounded cooperative
//! CPU slices, live kernel-mediated IPC (`DRV_OP_SVC_POLL_REQ` / `DRV_OP_SVC_REPLY`), symmetric
//! USB/PCI hardware exclusivity, hardware IOMMU fault detection, and bounded crash-restart backoff.
//!
//! Safety invariants:
//! - Lock order is strictly `SERVICES -> HOST` (never reversed, never nested with `DRIVER_SLOT`).
//! - Every termination (stop, crash, IOMMU fault, upgrade, rollback, or uninstall) ALWAYS aborts
//!   waiting IPC callers, revokes every capability grant (`active_grants_after == 0`), tears down
//!   PCI/IOMMU/MSI and quiesces USB interfaces, and frees every Ring-3 page (`leaked_bytes == 0`)
//!   BEFORE scheduling any backoff restart or mutating persistent registry state.
//! - Hardware/IOMMU quarantine transitions the service permanently to
//!   [`cranos_runtime::driver_service::ServiceRunState::Quarantined`] with zero automatic or manual
//!   restarts until reboot.

mod ipc;
mod lifecycle;
mod poll;
mod spawn;
mod state;

pub use ipc::{call_json, cancel_call_json, reply_json};
pub(crate) use ipc::{running_count_snapshot, status_snapshot_into};
pub(crate) use lifecycle::{
    check_usb_interfaces_available, queue_boot_services, stop_for_lifecycle_change,
};
pub use lifecycle::{start_json, stop_json};
pub(crate) use poll::poll;
