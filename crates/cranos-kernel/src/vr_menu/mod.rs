//! Unified CranVR menu model, ESP settings persistence, and `cranvr-host-core::pages` bridge.
//!
//! Ensures the Quest 3 VR hand console and the standalone CranOS `CranVR` desktop window execute
//! the exact same canonical pages, 3D hologram `ChoiceShape`s, per-game options, Steam tab, and
//! hardware recommendation presets as macOS `cranvr-app`.

mod json_pages;
mod model;
mod settings;

pub use json_pages::{build_menu_json, build_pages};
pub use model::{SessionMenuView, build_app_model, build_link_snapshot};
pub use settings::{
    load_vr_settings, save_vr_settings, sync_audio_config_to_settings,
    sync_settings_to_stream_prefs, sync_stream_prefs_to_settings,
};
