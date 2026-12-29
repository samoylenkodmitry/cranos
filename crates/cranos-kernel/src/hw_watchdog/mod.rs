//! Kernel driver for hardware-backed watchdogs armed by `cranos-boot`.
//!
//! Supports both Intel 6300ESB (`8086:25ab`) PCI watchdogs and firmware ACPI `WDAT` v1.0
//! platform watchdogs (MMIO or x86 I/O ports). Tracks explicit ESP unattended watchdog policy
//! separately from disposable Slot B trial deadlines, keeps the hardware timer fed from the
//! healthy desktop main loop, exposes whether the previous boot ended via hardware watchdog
//! expiry, and ends only the trial deadline on promotion while preserving any explicit unattended
//! policy.

mod backend;
mod init;
mod io;
mod state;
mod transitions;

pub use init::init;
pub use state::{active_timeout_secs, check_elapsed, claimed_pci_bdf, pet, status};
pub use transitions::{
    on_trial_promoted, prepare_for_warm_handoff, resume_after_s3, suspend_for_s3,
};
