//! Structured System Configuration, Storage/Container Persistence, Network, Displays & Hardware Triage view.
//!
//! Keeps system-wide hardware storage, per-container persistence defaults, network/Wi-Fi,
//! connected physical & virtual displays, and bare-metal hardware triage in one clean surface.
//! CranVR headset streaming, runtime, playspace, and capture controls live in the standalone
//! `CranVR` app (`AppId::CranVr`) sharing `cranvr-menu-ui` with macOS.

mod apps;
mod general;
mod hardware;
mod input;
mod installer;
mod shell;
mod storage;

pub use general::{DIAGNOSTICS, INSTALLER, TIME_ZONE};
pub use shell::{
    SystemTab, SystemViewProps, SystemWindowView, open_choice_of, select_tab, show_setting,
};
