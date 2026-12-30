//! Direct Steam VR game library discovery and OpenXR launch bridge for CranOS CranVR.
//!
//! Scans mounted NTFS/ext4 Windows Steam libraries (`appmanifest_*.acf`, matching macOS
//! `cranvr/app/src/steam.rs`) so installed VR games such as Beat Saber and Half-Life: Alyx
//! appear directly in CranVR's `Play` tab (both Quest 3 hand menu and local CranVR window)
//! and launch straight into OpenXR Direct / OpenComposite without clicking through Steam UI.

mod discovery;
mod launch;
mod state;

pub use discovery::find;
pub use launch::{
    clear_staged_launch, launch_vr_game, launch_vr_game_with_options, open_steam_container,
    steam_container_status, stop_vr_container,
};
pub use state::{DiscoveredVrGame, list, show};
