use alloc::string::String;

use cranos_runtime::audio::{AudioConfig, OutputSink};
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    vr_floor_height_cm_from_offset_mm, vr_scale_pct_from_f32, write_prefixed_err_into,
};
use cranos_runtime::system_config::VrConfig;
use cranos_runtime::vr_bus::Codec as BusCodec;
use cranos_runtime::vr_presentation::{REFRESH_PRESETS, StreamPreferences};
use cranvr_common::audio::AudioOutput;
use cranvr_common::codec::StreamCodec;
use cranvr_host_core::app_model::AppSettings;

use crate::{fat32, kprintln};

/// Crash-safe JSON settings file on ESP matching macOS `app.json` field-for-field.
pub const VR_SETTINGS_ESP_PATH: &str = "/esp/CRANVR.JSN";
const MAX_VR_SETTINGS_BYTES: usize = 64 * 1024;

/// Loads `/esp/CRANVR.JSN` via `AppSettings::read()`, falling back to defaults hydrated from
/// `system_config::VrConfig` when first upgrading an installation.
pub fn load_vr_settings(sys_vr: &VrConfig) -> AppSettings {
    if let Ok(raw) = fat32::read_file(VR_SETTINGS_ESP_PATH, MAX_VR_SETTINGS_BYTES)
        && let Ok(text) = core::str::from_utf8(&raw)
    {
        let reading = AppSettings::read(text);
        if reading.broken.is_none() {
            if !reading.unreadable.is_empty() {
                kprintln!(
                    "[vr] Restored {} with {} fallback field(s)",
                    VR_SETTINGS_ESP_PATH,
                    reading.unreadable.len()
                );
            }
            return reading.settings;
        }
        kprintln!(
            "[vr] Ignoring unreadable {} ({:?}); using defaults",
            VR_SETTINGS_ESP_PATH,
            reading.broken
        );
    }
    let mut settings = AppSettings::default();
    sync_stream_prefs_to_settings(sys_vr.stream, &mut settings);
    if sys_vr.floor_offset_mm != 0 {
        settings.floor_height_cm = Some(vr_floor_height_cm_from_offset_mm(sys_vr.floor_offset_mm));
    }
    settings
}

/// Persists `settings` to `/esp/CRANVR.JSN` in the background and keeps unknown and unreadable entries.
pub fn save_vr_settings(settings: &AppSettings) -> Result<(), String> {
    let existing = fat32::read_file(VR_SETTINGS_ESP_PATH, MAX_VR_SETTINGS_BYTES)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok());
    let text = settings.file_text(existing.as_deref())?;
    fat32::save(VR_SETTINGS_ESP_PATH, text.as_bytes()).map_err(|e| {
        let mut msg = String::with_capacity(34 + e.len());
        write_prefixed_err_into(&mut msg, "ESP CranVR settings write failed: ", e);
        msg
    })
}

/// Maps `AppSettings` stream preferences into CranOS's bare-metal `StreamPreferences`.
pub fn sync_settings_to_stream_prefs(settings: &AppSettings, prefs: &mut StreamPreferences) {
    prefs.refresh_hz = if REFRESH_PRESETS.contains(&settings.fps) {
        settings.fps
    } else {
        120
    };
    let pct = vr_scale_pct_from_f32(settings.game_scale);
    prefs.scale_pct = StreamPreferences::snap_scale_pct(pct);
    prefs.bitrate_mbps = if settings.mbps == 0 {
        None
    } else {
        Some(StreamPreferences::snap_bitrate_mbps(settings.mbps))
    };
    match settings.stream_codec {
        StreamCodec::Hevc | StreamCodec::Eac => {
            prefs.preferred_codec = BusCodec::Hevc;
        }
        StreamCodec::Auto => {}
    }
    prefs.predict_poses = settings.predict_poses;
}

/// Syncs CranOS system audio routing/mute state back into CranVR menu [`AppSettings`].
pub fn sync_audio_config_to_settings(audio: &AudioConfig, settings: &mut AppSettings) {
    settings.audio_output = if audio.muted || (audio.speakers_muted && audio.headset_muted) {
        AudioOutput::Muted
    } else {
        match audio.output_sink {
            OutputSink::Headset => AudioOutput::HeadsetOnly,
            OutputSink::Speakers => AudioOutput::MacOnly,
            OutputSink::Both => {
                if audio.speakers_muted {
                    AudioOutput::HeadsetOnly
                } else if audio.headset_muted {
                    AudioOutput::MacOnly
                } else {
                    AudioOutput::Both
                }
            }
            OutputSink::Auto => {
                if audio.speakers_muted && !audio.headset_muted {
                    AudioOutput::HeadsetOnly
                } else if audio.headset_muted && !audio.speakers_muted {
                    AudioOutput::MacOnly
                } else {
                    settings.audio_output
                }
            }
        }
    };
}

/// Maps CranOS's `StreamPreferences` back into `AppSettings` (e.g. after `/vr/stream` HTTP updates).
pub fn sync_stream_prefs_to_settings(prefs: StreamPreferences, settings: &mut AppSettings) {
    settings.fps = prefs.refresh_hz;
    settings.game_scale = f32::from(prefs.scale_pct) / 100.0;
    settings.mbps = prefs.bitrate_mbps.unwrap_or(0);
    settings.stream_codec = match prefs.preferred_codec {
        BusCodec::Hevc => StreamCodec::Hevc,
        BusCodec::H264 => StreamCodec::Auto,
    };
    settings.predict_poses = prefs.predict_poses;
}
