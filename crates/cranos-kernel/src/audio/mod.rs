//! Unified CranOS Audio Subsystem (Master Mixer, Output Routing, Microphone Capture, UI/HTTP API).
//!
//! Owns system-wide volume, mute, output sink selection (`Auto`, `Speakers`, `Headset`, `Both`),
//! and unified microphone capture across native CranOS apps, Linux/Windows containers, Intel HDA,
//! and CranVR headsets so no subsystem duplicates or hardcodes audio controls.

mod http;
mod mic;
mod routing;
mod status;

pub use http::{apply_http_json, disconnect_output_http_json, restart_output_http_json};
pub use mic::{
    push_mic_pcm, read_mic_pcm, read_native_mic_pcm, register_mic_consumer, unregister_mic_consumer,
};
#[cfg_attr(not(feature = "desktop-demo"), allow(unused_imports))]
pub use routing::play_test_chime;
pub use routing::{
    amplifier_config, apply_config, config, effective_sinks, on_headset_connection_changed,
    on_vr_audio_output_choice, route, sync_from_system_config, try_route,
};
#[cfg_attr(not(feature = "desktop-demo"), allow(unused_imports))]
pub use status::AudioUiSnapshot;
pub use status::{snapshot, status_json};
