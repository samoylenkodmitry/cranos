//! Universal bare-metal VR session bus for CranOS.
//!
//! Decouples the persistent bare-metal Meta Quest 3 link (`vr_host.rs`) from individual VR
//! applications — whether native CranOS/Cranpose spatial apps or containerized Linux/SteamVR
//! games attached through `0xD000_6000` (`cranos_runtime::vr_bus`). Starting or closing any VR
//! app attaches to or detaches from this bus without ever disconnecting the headset or
//! interrupting CranOS Virtual Desktop panels.

mod app_bus;
mod input;
mod outbound;
mod session;
mod state;

pub use app_bus::{
    on_game_attached, on_game_detached, push_host_pcm_s16le, push_mixed_audio_s16le,
    set_game_screen, set_mic_wanted, set_tracking_wish, stop_host_pcm,
    submit_eye_config_if_changed, submit_eye_frame, submit_game_audio_pcm, submit_haptics,
};
pub use input::{
    confirm_eye_frame, push_floor, push_focus, push_input_hold, push_microphone, push_recenter,
    push_tracking, push_tracking_offer, push_views, request_eye_keyframe, request_eye_recovery_at,
    request_mandatory_eye_keyframe,
};
pub use outbound::{
    initial_sync, recycle_audio_bufs, snapshot_for_bus, summary, take_outbound_into,
};
pub use session::{
    on_session_connected, on_session_disconnected, update_adaptive_bitrate, update_base_stream,
};
pub use state::{SubmittedEyeFrame, VrOutboundBatch, is_connected, is_game_running};
