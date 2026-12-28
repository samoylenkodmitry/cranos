//! Bare-metal Intel Wi-Fi 6 AX200 driver, firmware loader, private credential store,
//! and Layer 1/2 wireless interface service for CranOS.

mod ax200;
mod firmware;
mod regs;
mod rings;
mod service;
mod store;

pub(crate) use service::wants_immediate_poll;
pub use service::{
    WifiInterfaceInfo, WifiSavedProfileSummary, WifiScanEntry, begin_init, connect_open,
    connect_saved, connect_wpa2, disconnect, forget_profile, poll_tick, request_scan,
    resume_after_s3, saved_profiles, scan_results, shutdown_for_reboot, status_info, status_json,
    step_init, suspend_for_s3, ui_revision,
};
pub use store::{is_restricted_secret_path, is_restricted_secret_write_path};
