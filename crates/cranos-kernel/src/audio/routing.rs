use alloc::string::String;

use cranos_runtime::audio::{AudioConfig, MicSource, OutputSink, mic::MicBuffer, player::Route};
use cranos_runtime::kernel_audio_acpi_native_hotpath::audio_peak_to_pct;

use crate::sync::SpinMutex;
use crate::{hda, kprintln, system_config, vr_runtime};

pub(super) struct AudioState {
    pub(super) cfg: AudioConfig,
    pub(super) mic: MicBuffer,
    pub(super) mic_consumers: u32,
}

pub(super) static AUDIO: SpinMutex<AudioState> = SpinMutex::new(AudioState {
    cfg: AudioConfig::default_const(),
    mic: MicBuffer::new(),
    mic_consumers: 0,
});

pub fn config() -> AudioConfig {
    AUDIO.lock().cfg
}

pub(super) fn mic_telemetry_snapshot() -> (AudioConfig, u8, u64, usize) {
    let st = AUDIO.lock();
    (
        st.cfg,
        audio_peak_to_pct(st.mic.peak),
        st.mic.packets_in,
        st.mic.buffered_bytes(),
    )
}

pub fn route() -> Route {
    route_with(&config())
}

/// The route for a core that must not wait for the settings.
pub fn try_route() -> Option<Route> {
    AUDIO.try_lock().map(|state| route_with(&state.cfg))
}

fn route_with(cfg: &AudioConfig) -> Route {
    Route::new(cfg, vr_runtime::is_connected(), hda::is_usable())
}

pub fn effective_sinks() -> (bool, bool) {
    let route = route();
    (route.speakers, route.headset)
}

/// Settings for local Intel HDA DAC amplifiers: software mixing owns attenuation (`volume_pct`
/// and `speakers_volume_pct`), so hardware codecs run either unmuted at 0 dB or hardware-muted.
pub fn amplifier_config() -> AudioConfig {
    let cfg = config();
    // Resolve against `hda::is_ready()` rather than `hda::is_usable()` so hardware restoration
    // does not leave DAC amplifiers muted while the controller transitions out of `LOST`.
    let (to_speakers, _) = cfg.sink_route(vr_runtime::is_connected(), hda::is_ready());
    let spk_vol = cfg.effective_speakers_volume_pct();
    let spk_muted = !to_speakers || spk_vol == 0;
    AudioConfig {
        muted: spk_muted,
        volume_pct: 100,
        speakers_volume_pct: 100,
        speakers_muted: spk_muted,
        ..cfg
    }
}

/// Applies a persisted or updated [`AudioConfig`] live to Intel HDA hardware amps and VR mic state.
pub fn sync_from_system_config(cfg: AudioConfig) {
    let want_mic = {
        let mut st = AUDIO.lock();
        st.cfg = cfg;
        if !cfg.mic_enabled || cfg.mic_source == MicSource::Off {
            st.mic.clear();
        }
        cfg.mic_enabled && cfg.mic_source != MicSource::Off && st.mic_consumers > 0
    };
    let amplifier = amplifier_config();
    hda::set_hw_volume(amplifier);
    if amplifier.muted {
        hda::stop_speakers_only();
    }
    vr_runtime::set_mic_wanted(want_mic);
}

/// Applies `cfg` live and persists it to `/esp/CRANCFG.DAT`.
pub fn apply_config(cfg: AudioConfig) -> Result<AudioConfig, String> {
    cfg.validate().map_err(String::from)?;
    sync_from_system_config(cfg);
    if let Err(err) = system_config::save_audio_config(cfg) {
        kprintln!(
            "[audio] live audio config applied (ESP save deferred: {})",
            err
        );
    }
    Ok(cfg)
}

/// Syncs CranOS system audio when the CranVR headset connects or disconnects (`Auto` route).
pub fn on_headset_connection_changed() {
    let cfg = config();
    sync_from_system_config(cfg);
}

/// Maps CranVR's canonical `AudioOutput` selection directly onto CranOS's unified audio router.
pub fn on_vr_audio_output_choice(choice: cranvr_common::audio::AudioOutput) {
    let mut cfg = config();
    match choice {
        cranvr_common::audio::AudioOutput::HeadsetOnly => {
            cfg.output_sink = OutputSink::Headset;
            cfg.muted = false;
            cfg.headset_muted = false;
        }
        cranvr_common::audio::AudioOutput::Both => {
            cfg.output_sink = OutputSink::Both;
            cfg.muted = false;
            cfg.speakers_muted = false;
            cfg.headset_muted = false;
        }
        cranvr_common::audio::AudioOutput::MacOnly => {
            cfg.output_sink = OutputSink::Speakers;
            cfg.muted = false;
            cfg.speakers_muted = false;
        }
        cranvr_common::audio::AudioOutput::Muted => {
            cfg.muted = true;
        }
    }
    let _ = apply_config(cfg);
}

pub fn play_test_chime() -> bool {
    hda::play_chord_async("C5+E5+G5", 220, hda::WaveKind::Sine)
}
