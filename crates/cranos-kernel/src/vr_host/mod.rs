//! Bare-metal Protocol v26 CranVR host running directly inside `cranos-kernel`.
//!
//! Operates directly on CranOS's bare-metal Ethernet (`net.rs`) and USB 3.0 CDC-NCM IPv6
//! (`net::usb` + `cranos_runtime::usb_ipv6`) transports, CranOS's native desktop and isolated
//! windows (`desktop_bridge.rs`), and the on-demand stateless `gpu-service` RTX 2070 NVENC
//! co-processor (`gpu_bridge.rs` channels `0..4`).
//!
//! Zero Linux networking, zero guest VM hypercalls, and zero Quest keys ever cross into any VM.
//! When no desktop display, lifted window, or crop recording is active, no `gpu-service` VM runs.

mod api;
mod capture;
mod helpers;
mod protocol;
mod state;
mod streaming;
mod windows_menu;

pub use api::{
    LocalVrMenuSnapshot, VirtualDisplaySummary, apply_local_controls, apply_local_menu_request,
    apply_menu_request_json, approve_pending_pairing, deny_pending_pairing, is_busy,
    local_menu_snapshot, menu_json, open_local_headset_menu, poll, respond_local_pairing,
    status_json, stream_config_json, sync_from_system_config, toggle_local_game_options,
    trigger_local_recording, trigger_local_screenshot, update_stream_config,
    virtual_displays_summary,
};
