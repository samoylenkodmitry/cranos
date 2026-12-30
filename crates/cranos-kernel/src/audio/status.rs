use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::audio::{
    AudioConfig,
    gaps::Causes,
    mixer::{ActiveSource, Source},
    player::Route,
};
use cranos_runtime::gpu_audio_session_hotpath::{
    AudioStatusView, AudioStreamView, write_audio_status_json_into,
};
use cranos_runtime::kernel_audio_acpi_native_hotpath::audio_peak_to_pct;

use crate::{hda, vr_runtime};

use super::routing::mic_telemetry_snapshot;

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
    let (cfg, mic_peak_pct, mic_packets, mic_buffered_bytes) = mic_telemetry_snapshot();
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
    let (cfg, mic_peak_pct, mic_packets, mic_buffered_bytes) = mic_telemetry_snapshot();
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
