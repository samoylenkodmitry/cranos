//! Kernel bridge for app-agnostic system tray registry, global hotkey conflict broker,
//! and CSD/SSD window decoration negotiation.
//!
//! Exposes `/desktop/tray` (`GET`), `/desktop/tray/invoke` (`POST`), and
//! `/desktop/hotkeys` (`GET`) cleanly without hardcoding application identities.

mod api;
mod menu_map;
mod state;
mod sync;

pub use api::{hotkeys_json, invoke_tray_json, tray_status_json};
