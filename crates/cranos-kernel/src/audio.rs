//! Unified CranOS Audio Subsystem (Master Mixer, Output Routing, Microphone Capture, UI/HTTP API).
//!
//! Owns system-wide volume, mute, output sink selection (`Auto`, `Speakers`, `Headset`, `Both`),
//! and unified microphone capture across native CranOS apps, Linux/Windows containers, Intel HDA,
//! and CranVR headsets so no subsystem duplicates or hardcodes audio controls.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::audio::{
    AudioConfig, MicSource, OutputSink,
    mic::MicBuffer,
    mixer::{ActiveSource, Source},
    player::Route,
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
    pub dropped_frames: u64,
    /// `none`, `lost`, `idle` or `playing`.
    pub output: &'static str,
    pub output_restarts: u64,
    pub active_streams: Vec<AudioStreamInfo>,
}

impl AudioUiSnapshot {
    pub fn top_bar_label(&self) -> String {
        if self.cfg.muted || self.cfg.volume_pct == 0 {
            return String::from("Audio: Muted");
        }
        let route = match (self.speakers_active, self.headset_active) {
            (true, true) => "Spk+VR",
            (false, true) => "VR",
            (true, false) => "Spk",
            (false, false) => self.cfg.output_sink.short_label(),
        };
        format!("Vol {}% · {}", self.cfg.volume_pct, route)
    }
}

pub fn config() -> AudioConfig {
    AUDIO.lock().cfg
}

pub fn route() -> Route {
    Route::new(&config(), vr_runtime::is_connected(), hda::is_usable())
}

pub fn effective_sinks() -> (bool, bool) {
    let route = route();
    (route.speakers, route.headset)
}

/// The settings of the local amplifiers. A route without speakers mutes them.
pub fn amplifier_config() -> AudioConfig {
    let cfg = config();
    let (to_speakers, _) = cfg.output_sink.resolve(vr_runtime::is_connected(), hda::is_ready());
    AudioConfig {
        muted: cfg.muted || !to_speakers,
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
        kprintln!("[audio] live audio config applied (ESP save deferred: {})", err);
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
        }
        cranvr_common::audio::AudioOutput::Both => {
            cfg.output_sink = OutputSink::Both;
            cfg.muted = false;
        }
        cranvr_common::audio::AudioOutput::MacOnly => {
            cfg.output_sink = OutputSink::Speakers;
            cfg.muted = false;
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

/// Reads buffered 48 kHz S16LE microphone PCM for a native app or container guest hypercall.
pub fn read_mic_pcm(dst: &mut [u8]) -> usize {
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

fn peak_to_pct(peak: u16) -> u8 {
    ((u32::from(peak) * 100) / 32_767).min(100) as u8
}

fn map_sources(sources: Vec<ActiveSource>) -> Vec<AudioStreamInfo> {
    sources
        .into_iter()
        .map(|s| match s.owner {
            Source::Guest(b) => AudioStreamInfo {
                kind: "container",
                id: b.surface,
                gain_pct: s.gain_pct,
                muted: s.muted,
                queued_frames: s.queued_frames,
                underruns: s.underruns,
                dropped_frames: s.dropped_frames,
            },
            Source::Process(id) => AudioStreamInfo {
                kind: "native",
                id,
                gain_pct: s.gain_pct,
                muted: s.muted,
                queued_frames: s.queued_frames,
                underruns: s.underruns,
                dropped_frames: s.dropped_frames,
            },
        })
        .collect()
}

pub fn snapshot() -> AudioUiSnapshot {
    let hda_ready = hda::is_ready();
    let headset_connected = vr_runtime::is_connected();
    let hda_summary = hda::summary_line();
    let stream = hda::stream::status();
    let (speakers_active, headset_active) = effective_sinks();
    let st = AUDIO.lock();
    AudioUiSnapshot {
        cfg: st.cfg,
        hda_ready,
        hda_summary,
        headset_connected,
        speakers_active,
        headset_active,
        out_peak_pct: peak_to_pct(stream.peak),
        mic_peak_pct: peak_to_pct(st.mic.peak),
        mic_packets: st.mic.packets_in,
        mic_buffered_bytes: st.mic.buffered_bytes(),
        underruns: stream.underruns,
        dropped_frames: stream.dropped_frames,
        output: hda::state(),
        output_restarts: hda::restarts(),
        active_streams: map_sources(stream.sources),
    }
}

pub fn status_json() -> String {
    let snap = snapshot();
    let streams: Vec<serde_json::Value> = snap
        .active_streams
        .iter()
        .map(|s| {
            serde_json::json!({
                "kind": s.kind,
                "id": s.id,
                "gain_pct": s.gain_pct,
                "muted": s.muted,
                "queued_frames": s.queued_frames,
                "underruns": s.underruns,
                "dropped_frames": s.dropped_frames,
            })
        })
        .collect();
    serde_json::json!({
        "ok": true,
        "volume_pct": snap.cfg.volume_pct,
        "muted": snap.cfg.muted,
        "output_sink": snap.cfg.output_sink.as_str(),
        "speakers_active": snap.speakers_active,
        "headset_active": snap.headset_active,
        "hda_ready": snap.hda_ready,
        "hda_summary": snap.hda_summary,
        "headset_connected": snap.headset_connected,
        "mic_enabled": snap.cfg.mic_enabled,
        "mic_source": snap.cfg.mic_source.as_str(),
        "mic_packets": snap.mic_packets,
        "mic_buffered_bytes": snap.mic_buffered_bytes,
        "out_peak_pct": snap.out_peak_pct,
        "mic_peak_pct": snap.mic_peak_pct,
        "underruns": snap.underruns,
        "dropped_frames": snap.dropped_frames,
        "output": snap.output,
        "output_restarts": snap.output_restarts,
        "active_streams": streams,
    })
    .to_string()
}

pub fn apply_http_json(payload: &str) -> Result<String, String> {
    let obj: serde_json::Value =
        serde_json::from_str(payload).map_err(|_| String::from("invalid JSON payload"))?;
    let mut cfg = config();
    let mut changed = false;

    if let Some(v) = obj.get("volume_pct") {
        let vol = v
            .as_u64()
            .ok_or_else(|| String::from("volume_pct must be 0..=100"))?;
        if vol > 100 {
            return Err(String::from("volume_pct must be 0..=100"));
        }
        cfg.volume_pct = vol as u8;
        changed = true;
    }
    if let Some(v) = obj.get("muted") {
        cfg.muted = v
            .as_bool()
            .ok_or_else(|| String::from("muted must be boolean"))?;
        changed = true;
    }
    if let Some(v) = obj.get("output_sink").or_else(|| obj.get("sink")) {
        let s = v
            .as_str()
            .ok_or_else(|| String::from("output_sink must be string"))?;
        cfg.output_sink = OutputSink::parse(s)
            .ok_or_else(|| String::from("invalid output_sink (auto, speakers, headset, both)"))?;
        changed = true;
    }
    if let Some(v) = obj.get("mic_enabled") {
        cfg.mic_enabled = v
            .as_bool()
            .ok_or_else(|| String::from("mic_enabled must be boolean"))?;
        changed = true;
    }
    if let Some(v) = obj.get("mic_source") {
        let s = v
            .as_str()
            .ok_or_else(|| String::from("mic_source must be string"))?;
        cfg.mic_source = MicSource::parse(s)
            .ok_or_else(|| String::from("invalid mic_source (auto, headset, off)"))?;
        changed = true;
    }

    if changed {
        apply_config(cfg)?;
    }

    if obj
        .get("test_tone")
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
    {
        let _ = play_test_chime();
    }

    Ok(status_json())
}
