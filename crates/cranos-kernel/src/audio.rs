//! Unified CranOS Audio Subsystem (Master Mixer, Output Routing, Microphone Capture, UI/HTTP API).
//!
//! Owns system-wide volume, mute, output sink selection (`Auto`, `Speakers`, `Headset`, `Both`),
//! and unified microphone capture across native CranOS apps, Linux/Windows containers, Intel HDA,
//! and CranVR headsets so no subsystem duplicates or hardcodes audio controls.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::audio::{
    AudioConfig, MicSource, OutputSink,
    gaps::Causes,
    mic::MicBuffer,
    mixer::{ActiveSource, Source},
    player::Route,
};
use cranos_runtime::gpu_audio_session_hotpath::{
    AudioStatusView, AudioStreamView, write_audio_status_json_into,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    AudioOutputAction, AudioStreamGainKind, audio_peak_to_pct, parse_audio_http_patch,
};

use crate::sync::SpinMutex;
use crate::{hda, kprintln, system_config, vr_runtime};

struct AudioState {
    cfg: AudioConfig,
    mic: MicBuffer,
    mic_consumers: u32,
}

static AUDIO: SpinMutex<AudioState> = SpinMutex::new(AudioState {
    cfg: AudioConfig::default_const(),
    mic: MicBuffer::new(),
    mic_consumers: 0,
});

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioStreamInfo {
    pub kind: &'static str,
    pub id: u64,
    pub gain_pct: u8,
    pub muted: bool,
    pub queued_frames: usize,
    pub underruns: u64,
    pub causes: Causes,
    pub dropped_frames: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioUiSnapshot {
    pub cfg: AudioConfig,
    pub hda_ready: bool,
    pub hda_summary: String,
    pub headset_connected: bool,
    pub speakers_active: bool,
    pub headset_active: bool,
    pub out_peak_pct: u8,
    pub mic_peak_pct: u8,
    pub mic_packets: u64,
    pub mic_buffered_bytes: usize,
    pub underruns: u64,
    pub causes: Causes,
    pub dropped_frames: u64,
    pub start_ahead: Option<i64>,
    /// `none`, `lost`, `idle` or `playing`.
    pub output: &'static str,
    pub output_restarts: u64,
    pub active_streams: Vec<AudioStreamInfo>,
}

pub fn config() -> AudioConfig {
    AUDIO.lock().cfg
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

/// Feeds 48 kHz S16LE microphone PCM (e.g. from CranVR Quest 3) into CranOS's unified capture ring.
pub fn push_mic_pcm(pcm: &[u8]) {
    let mut st = AUDIO.lock();
    if !st.cfg.mic_enabled || st.cfg.mic_source == MicSource::Off {
        return;
    }
    st.mic.push_pcm(pcm);
}

/// Reads buffered 48 kHz S16LE microphone PCM for the guest with this surface. A program that nobody
/// opened hears nothing.
pub fn read_mic_pcm(surface: u64, dst: &mut [u8]) -> usize {
    if crate::live_window::is_hidden(surface) {
        return 0;
    }
    let mut st = AUDIO.lock();
    if !st.cfg.mic_enabled || st.cfg.mic_source == MicSource::Off {
        return 0;
    }
    st.mic.read_pcm(dst)
}

/// Reads buffered 48 kHz S16LE microphone PCM for a native CranOS host application (such as
/// `cranpose-audio`'s input backend) without guest-window visibility gating.
pub fn read_native_mic_pcm(dst: &mut [u8]) -> usize {
    let mut st = AUDIO.lock();
    if !st.cfg.mic_enabled || st.cfg.mic_source == MicSource::Off {
        return 0;
    }
    st.mic.read_pcm(dst)
}

#[allow(dead_code)]
pub fn register_mic_consumer() {
    let want = {
        let mut st = AUDIO.lock();
        st.mic_consumers = st.mic_consumers.saturating_add(1);
        st.cfg.mic_enabled && st.cfg.mic_source != MicSource::Off
    };
    if want {
        vr_runtime::set_mic_wanted(true);
    }
}

#[allow(dead_code)]
pub fn unregister_mic_consumer() {
    let want = {
        let mut st = AUDIO.lock();
        st.mic_consumers = st.mic_consumers.saturating_sub(1);
        st.cfg.mic_enabled && st.cfg.mic_source != MicSource::Off && st.mic_consumers > 0
    };
    vr_runtime::set_mic_wanted(want);
}

pub fn play_test_chime() -> bool {
    hda::play_chord_async("C5+E5+G5", 220, hda::WaveKind::Sine)
}

fn name(owner: Source) -> (&'static str, u64) {
    match owner {
        Source::Guest(b) => ("container", b.surface),
        Source::Process(id) if id == hda::stream::VR_GAME_SOURCE_ID => ("vr_game", 0),
        Source::Process(id) if id == hda::stream::CHIME_SOURCE_ID => ("system", 0),
        Source::Process(id) => ("native", id),
    }
}

fn map_sources(sources: Vec<ActiveSource>) -> Vec<AudioStreamInfo> {
    let mut out = Vec::with_capacity(sources.len());
    for s in sources {
        let (kind, id) = name(s.owner);
        out.push(AudioStreamInfo {
            kind,
            id,
            gain_pct: s.gain_pct,
            muted: s.muted,
            queued_frames: s.queued_frames,
            underruns: s.underruns,
            causes: s.causes,
            dropped_frames: s.dropped_frames,
        });
    }
    out
}

pub fn snapshot() -> AudioUiSnapshot {
    let hda_ready = hda::is_ready();
    let headset_connected = vr_runtime::is_connected();
    let hda_summary = hda::summary_line();
    let stream = hda::stream::status();
    let (cfg, mic_peak_pct, mic_packets, mic_buffered_bytes) = {
        let st = AUDIO.lock();
        (
            st.cfg,
            audio_peak_to_pct(st.mic.peak),
            st.mic.packets_in,
            st.mic.buffered_bytes(),
        )
    };
    let route = Route::new(&cfg, headset_connected, hda::is_usable());
    let (speakers_active, headset_active) = (route.speakers, route.headset);
    AudioUiSnapshot {
        cfg,
        hda_ready,
        hda_summary,
        headset_connected,
        speakers_active,
        headset_active,
        out_peak_pct: audio_peak_to_pct(stream.peak),
        mic_peak_pct,
        mic_packets,
        mic_buffered_bytes,
        underruns: stream.underruns,
        causes: stream.causes,
        dropped_frames: stream.dropped_frames,
        start_ahead: stream.start_ahead,
        output: hda::state(),
        output_restarts: hda::restarts(),
        active_streams: map_sources(stream.sources),
    }
}

pub fn status_json() -> String {
    // Each listed gap is in the counters, because the counters are read later.
    let gaps = hda::stream::gaps();
    let hda_ready = hda::is_ready();
    let headset_connected = vr_runtime::is_connected();
    let hda_summary = hda::summary_line();
    let stream = hda::stream::status();
    let spare = hda::stream::spare_core();
    let (cfg, mic_peak_pct, mic_packets, mic_buffered_bytes) = {
        let st = AUDIO.lock();
        (
            st.cfg,
            audio_peak_to_pct(st.mic.peak),
            st.mic.packets_in,
            st.mic.buffered_bytes(),
        )
    };
    let route = Route::new(&cfg, headset_connected, hda::is_usable());
    let (speakers_active, headset_active) = (route.speakers, route.headset);
    let view = AudioStatusView {
        cfg,
        speakers_active,
        headset_active,
        hda_ready,
        hda_summary: &hda_summary,
        headset_connected,
        mic_packets,
        mic_buffered_bytes,
        out_peak_pct: audio_peak_to_pct(stream.peak),
        mic_peak_pct,
        underruns: stream.underruns,
        causes: stream.causes,
        spare,
        now_us: crate::cpu::now_nanos() / 1_000,
        dropped_frames: stream.dropped_frames,
        start_ahead: stream.start_ahead,
        output: hda::state(),
        output_disconnects: hda::disconnects(),
        output_restarts: hda::restarts(),
        active_sources: stream.active_sources,
        frames_mixed: stream.frames_mixed,
        silence_frames_after_exit: stream.silence_frames_after_exit,
        exit_flushes: stream.exit_flushes,
        post_exit_silent: stream.post_exit_silent,
    };
    let mut out = String::with_capacity(
        768 + hda_summary.len() + gaps.len() * 192 + stream.sources.len() * 144,
    );
    write_audio_status_json_into(
        &mut out,
        &view,
        gaps.iter(),
        name,
        stream.sources.iter().map(|s| {
            let (kind, id) = name(s.owner);
            AudioStreamView {
                kind,
                id,
                gain_pct: s.gain_pct,
                muted: s.muted,
                queued_frames: s.queued_frames,
                underruns: s.underruns,
                causes: s.causes,
                dropped_frames: s.dropped_frames,
            }
        }),
    );
    out
}

pub fn apply_http_json(payload: &str) -> Result<String, String> {
    let patch = parse_audio_http_patch(payload, config()).map_err(String::from)?;

    if patch.cfg_changed {
        apply_config(patch.cfg)?;
    }

    if let Some(sg_res) = patch.stream_gain {
        let sg = sg_res.map_err(String::from)?;
        let updated = match sg.kind {
            AudioStreamGainKind::VrGame => hda::stream::set_source_gain(
                Source::Process(hda::stream::VR_GAME_SOURCE_ID),
                sg.gain_pct,
                sg.muted,
            ),
            AudioStreamGainKind::Native => {
                hda::stream::set_source_gain(Source::Process(sg.id), sg.gain_pct, sg.muted)
            }
            AudioStreamGainKind::Container => {
                hda::stream::set_container_gain(sg.id, sg.gain_pct, sg.muted)
            }
        };
        if !updated {
            return Err(String::from("matching active audio stream not found"));
        }
    }

    if let Some(action) = patch.output_action {
        match action {
            AudioOutputAction::Disconnect => {
                hda::disconnect_output().map_err(String::from)?;
            }
            AudioOutputAction::Restart => {
                hda::restart_output().map_err(String::from)?;
            }
        }
    }

    if patch.test_tone {
        let _ = play_test_chime();
    }

    Ok(status_json())
}

pub fn disconnect_output_http_json() -> Result<String, String> {
    hda::disconnect_output().map_err(String::from)?;
    Ok(status_json())
}

pub fn restart_output_http_json() -> Result<String, String> {
    hda::restart_output().map_err(String::from)?;
    Ok(status_json())
}
