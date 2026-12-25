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
    gaps::{Cause, Causes, Gap},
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

fn peak_to_pct(peak: u16) -> u8 {
    ((u32::from(peak) * 100) / 32_767).min(100) as u8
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
    sources
        .into_iter()
        .map(|s| {
            let (kind, id) = name(s.owner);
            AudioStreamInfo {
                kind,
                id,
                gain_pct: s.gain_pct,
                muted: s.muted,
                queued_frames: s.queued_frames,
                underruns: s.underruns,
                causes: s.causes,
                dropped_frames: s.dropped_frames,
            }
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
        causes: stream.causes,
        dropped_frames: stream.dropped_frames,
        start_ahead: stream.start_ahead,
        output: hda::state(),
        output_restarts: hda::restarts(),
        active_streams: map_sources(stream.sources),
    }
}

fn causes_json(causes: &Causes) -> serde_json::Value {
    serde_json::json!({
        "late_alone": causes.late_alone,
        "late_in_mix": causes.late_in_mix,
        "device_empty": causes.device_empty,
    })
}

fn gap_json(gap: &Gap) -> serde_json::Value {
    let micros = |nanos: Option<u64>| nanos.map(|n| n / 1_000);
    let sources: Vec<serde_json::Value> = gap
        .sources
        .iter()
        .flatten()
        .map(|s| {
            let (kind, id) = name(s.owner);
            serde_json::json!({
                "kind": kind,
                "id": id,
                "cause": s.cause.map(Cause::as_str),
                "queued_frames": s.queued_frames,
                "since_packet_us": micros(s.since_packet_ns),
                "pause_us": micros(s.pause_ns),
            })
        })
        .collect();
    serde_json::json!({
        "number": gap.number,
        "at_us": gap.moment.now / 1_000,
        "lead_frames": gap.moment.lead,
        "since_step_us": micros(gap.moment.since_step_ns),
        "device_ahead_frames": gap.moment.device_ahead,
        "sources": sources,
    })
}

pub fn status_json() -> String {
    // Each listed gap is in the counters, because the counters are read later.
    let gaps: Vec<serde_json::Value> = hda::stream::gaps().iter().map(gap_json).collect();
    let snap = snapshot();
    let spare = hda::stream::spare_core();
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
                "causes": causes_json(&s.causes),
                "dropped_frames": s.dropped_frames,
            })
        })
        .collect();
    serde_json::json!({
        "ok": true,
        "volume_pct": snap.cfg.volume_pct,
        "muted": snap.cfg.muted,
        "output_sink": snap.cfg.output_sink.as_str(),
        "speakers_volume_pct": snap.cfg.speakers_volume_pct,
        "speakers_muted": snap.cfg.speakers_muted,
        "headset_volume_pct": snap.cfg.headset_volume_pct,
        "headset_muted": snap.cfg.headset_muted,
        "effective_speakers_volume_pct": snap.cfg.effective_speakers_volume_pct(),
        "effective_headset_volume_pct": snap.cfg.effective_headset_volume_pct(),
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
        "causes": causes_json(&snap.causes),
        "gaps": gaps,
        "spare_core": {
            "turns": spare.turns,
            "refills": spare.refills,
            "locked": spare.locked,
            "missed": spare.missed,
            "longest_us": spare.longest_ns / 1_000,
            "longest_packet_us": spare.longest_packet_ns / 1_000,
        },
        "now_us": crate::cpu::now_nanos() / 1_000,
        "dropped_frames": snap.dropped_frames,
        "start_ahead_frames": snap.start_ahead,
        "output": snap.output,
        "output_restarts": snap.output_restarts,
        "active_streams": streams,
    })
    .to_string()
}

fn parse_pct_field(
    obj: &serde_json::Value,
    key: &str,
    dst: &mut u8,
    changed: &mut bool,
) -> Result<(), String> {
    if let Some(v) = obj.get(key) {
        let vol = v
            .as_u64()
            .filter(|&n| n <= 100)
            .ok_or_else(|| format!("{key} must be 0..=100"))?;
        *dst = vol as u8;
        *changed = true;
    }
    Ok(())
}

fn parse_bool_field(
    obj: &serde_json::Value,
    key: &str,
    dst: &mut bool,
    changed: &mut bool,
) -> Result<(), String> {
    if let Some(v) = obj.get(key) {
        *dst = v.as_bool().ok_or_else(|| format!("{key} must be boolean"))?;
        *changed = true;
    }
    Ok(())
}

pub fn apply_http_json(payload: &str) -> Result<String, String> {
    let obj: serde_json::Value =
        serde_json::from_str(payload).map_err(|_| String::from("invalid JSON payload"))?;
    let mut cfg = config();
    let mut changed = false;

    parse_pct_field(&obj, "volume_pct", &mut cfg.volume_pct, &mut changed)?;
    parse_bool_field(&obj, "muted", &mut cfg.muted, &mut changed)?;
    parse_pct_field(
        &obj,
        "speakers_volume_pct",
        &mut cfg.speakers_volume_pct,
        &mut changed,
    )?;
    parse_bool_field(&obj, "speakers_muted", &mut cfg.speakers_muted, &mut changed)?;
    parse_pct_field(
        &obj,
        "headset_volume_pct",
        &mut cfg.headset_volume_pct,
        &mut changed,
    )?;
    parse_bool_field(&obj, "headset_muted", &mut cfg.headset_muted, &mut changed)?;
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

    if let Some(sg) = obj.get("stream_gain") {
        let sg_obj = sg
            .as_object()
            .ok_or_else(|| String::from("stream_gain must be JSON object"))?;
        let kind = sg_obj
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| String::from("stream_gain.kind required"))?;
        let id = sg_obj.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let gain_pct = sg_obj
            .get("gain_pct")
            .and_then(|v| v.as_u64())
            .filter(|&v| v <= 100)
            .ok_or_else(|| String::from("stream_gain.gain_pct must be 0..=100"))?
            as u8;
        let muted = sg_obj
            .get("muted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let src = match kind {
            "vr_game" => Source::Process(hda::stream::VR_GAME_SOURCE_ID),
            "native" => Source::Process(id),
            "container" => Source::Guest(cranos_runtime::surface::Binding {
                instance: 0,
                surface: id,
            }),
            _ => return Err(String::from("invalid stream_gain.kind")),
        };
        let updated = if kind == "container" {
            hda::stream::set_container_gain(id, gain_pct, muted)
        } else {
            hda::stream::set_source_gain(src, gain_pct, muted)
        };
        if !updated {
            return Err(String::from("matching active audio stream not found"));
        }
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
