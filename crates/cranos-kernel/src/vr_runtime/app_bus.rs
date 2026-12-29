use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::audio::FRAME_BYTES;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::update_cached_payload_if_changed;
use cranos_runtime::surface::Binding;
use cranvr_proto::media::FrameMeta;
use cranvr_proto::message::{Audio, GameScreen, Haptics, MAX_AUDIO_BYTES};
use cranvr_proto::tracking::Features;
use cranvr_proto::wire::Codec;

use super::state::{
    GAME_AUDIO_SUPPRESS_HOST_NS, MAX_PENDING_AUDIO, MAX_PENDING_HAPTICS, SubmittedEyeFrame,
    VR_GAME_RUNS, VrRuntimeState, is_connected, state,
};

/// Mirror a new HDA playback only after the device has started.
pub fn push_host_pcm_s16le(pcm: &[u8], now_ns: u64) {
    if !is_connected() {
        return;
    }
    let mut st = state();
    if !st.connected
        || (st.last_game_audio_ns != 0
            && now_ns.saturating_sub(st.last_game_audio_ns) < GAME_AUDIO_SUPPRESS_HOST_NS)
    {
        return;
    }
    st.host_audio.start(pcm, now_ns);
}

/// HDA cancellation must leave the game's independent audio queue intact.
pub fn stop_host_pcm() {
    if is_connected() {
        state().host_audio.stop();
    }
}

/// Records an attached VR application (native or container over `0xD000_6000`) and updates the
/// Quest eye stream parameters if the app renders at a custom eye resolution, fps, or codec.
pub fn on_game_attached(
    name: String,
    eye_w: u32,
    eye_h: u32,
    fps: u32,
    codec: Codec,
    owner: Option<Binding>,
) {
    let mut st = state();
    if !st.game_runs {
        st.game_runs = true;
        st.game_runs_dirty = true;
        VR_GAME_RUNS.store(true, Ordering::Release);
    }
    st.game_name = Some(name);
    st.game_owner = owner;
    st.last_eye_config = None;
    st.pending_eye_config = None;
    st.eye_idr_gate.request_mandatory(crate::cpu::now_nanos());
    if let Some(ref base) = st.base_stream_params {
        let already_matches = st.active_stream_params.as_ref().is_some_and(|a| {
            a.eye_size == [eye_w, eye_h]
                && a.refresh_hz == fps as f32
                && a.codec == codec
                && a.bitrate_bps == base.bitrate_bps
        });
        if !already_matches {
            let mut updated = base.clone();
            updated.eye_size = [eye_w, eye_h];
            updated.refresh_hz = fps as f32;
            updated.codec = codec;
            if st.active_stream_params.as_ref() != Some(&updated) {
                st.active_stream_params = Some(updated);
                st.eye_stream_update_dirty = true;
                st.refresh_bus_state();
            }
        }
    }
}

/// Detaches the active VR application while keeping the persistent Quest 3 session alive.
pub fn on_game_detached() {
    {
        let mut st = state();
        if st.game_runs {
            st.game_runs = false;
            st.game_runs_dirty = true;
            VR_GAME_RUNS.store(false, Ordering::Release);
        }
        st.game_name = None;
        st.game_owner = None;
        st.last_eye_config = None;
        st.pending_eye_config = None;
        st.pending_eye_frames.clear();
        st.eye_idr_gate.reset();
        st.pending_haptics.clear();
        let VrRuntimeState {
            pending_audio,
            audio_buf_pool,
            ..
        } = &mut *st;
        for aud in pending_audio.drain(..) {
            audio_buf_pool.recycle(aud.pcm);
        }
        st.last_game_audio_ns = 0;
        if st.game_screen.is_some() {
            st.game_screen = None;
            st.game_screen_dirty = true;
        }
        if st.tracking_wish != Features::NONE {
            st.tracking_wish = Features::NONE;
            st.tracking_wish_dirty = true;
        }
        if st.mic_wanted {
            st.mic_wanted = false;
            st.mic_wanted_dirty = true;
        }
        if st.base_stream_params.is_some() && st.active_stream_params != st.base_stream_params {
            st.active_stream_params = st.base_stream_params.clone();
            st.eye_stream_update_dirty = true;
            st.refresh_bus_state();
        }
    }
    crate::hda::stream::release_vr_audio();
}

/// Submits new Annex-B decoder parameter sets for `stream 0` when they differ from the last sent
/// config.
pub fn submit_eye_config_if_changed(codec: Codec, config: Vec<u8>) {
    if config.is_empty() {
        return;
    }
    let mut st = state();
    if !st.connected {
        return;
    }
    if !update_cached_payload_if_changed(&mut st.last_eye_config, codec, &config) {
        return;
    }
    st.pending_eye_config = Some((codec, config));
}

pub fn submit_eye_frame(mut meta: FrameMeta, bitstream: Vec<u8>) {
    let mut st = state();
    if !st.connected {
        return;
    }
    meta.frame = st.eye_frames_submitted as u32;
    let is_key = meta.key;
    let now_ns = crate::cpu::now_nanos();
    let VrRuntimeState {
        pending_eye_frames,
        eye_idr_gate,
        eye_frames_submitted,
        ..
    } = &mut *st;
    let _ = pending_eye_frames.push(
        is_key,
        SubmittedEyeFrame { meta, bitstream },
        now_ns,
        eye_idr_gate,
    );
    *eye_frames_submitted = eye_frames_submitted.wrapping_add(1);
}

pub fn submit_haptics(haptics: Haptics) {
    let mut st = state();
    if !st.connected {
        return;
    }
    if st.pending_haptics.len() >= MAX_PENDING_HAPTICS {
        st.pending_haptics.pop_front();
    }
    st.pending_haptics.push_back(haptics);
}

/// Streams mixed 48 kHz stereo S16LE PCM from CranOS's unified Audio Hub straight to the
/// connected CranVR headset (covering Chrome, Linux containers, native apps, and VR games).
pub fn push_mixed_audio_s16le(pcm: &[u8], now_ns: u64) {
    if pcm.is_empty() || pcm.len() > MAX_AUDIO_BYTES || !is_connected() {
        return;
    }
    let mut st = state();
    if !st.connected {
        return;
    }
    if st.pending_audio.len() >= MAX_PENDING_AUDIO {
        if let Some(evicted) = st.pending_audio.pop_front() {
            st.audio_buf_pool.recycle(evicted.pcm);
        }
        st.game_audio_queue_overflows = st.game_audio_queue_overflows.saturating_add(1);
    }
    st.audio_seq = st.audio_seq.wrapping_add(1);
    let sequence = st.audio_seq;
    let buf = st.audio_buf_pool.take_copy(pcm);
    st.pending_audio.push_back(Audio {
        sequence,
        host_time: now_ns,
        pcm: buf,
    });
}

/// Routes one 48 kHz stereo S16LE PCM chunk from an attached VR game through CranOS's unified
/// Audio Hub (`hda::stream`) so Speakers, Headset, Both, and per-sink volumes apply identically.
pub fn submit_game_audio_pcm(pcm: Vec<u8>, now_ns: u64) {
    if pcm.is_empty() || pcm.len() > MAX_AUDIO_BYTES || !pcm.len().is_multiple_of(FRAME_BYTES) {
        return;
    }
    {
        let mut st = state();
        st.last_game_audio_ns = now_ns;
        st.host_audio.stop();
    }
    crate::hda::stream::submit_vr_audio(now_ns, &pcm);
}

pub fn set_game_screen(screen: Option<GameScreen>) {
    let mut st = state();
    if st.game_screen != screen {
        st.game_screen = screen;
        st.game_screen_dirty = true;
    }
}

pub fn set_tracking_wish(features: Features) {
    let mut st = state();
    if st.tracking_wish != features {
        st.tracking_wish = features;
        st.tracking_wish_dirty = true;
    }
}

pub fn set_mic_wanted(wanted: bool) {
    let mut st = state();
    if st.mic_wanted != wanted {
        st.mic_wanted = wanted;
        st.mic_wanted_dirty = true;
    }
}
