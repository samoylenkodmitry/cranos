use core::sync::atomic::Ordering;

use cranos_runtime::audio::PACKET_BYTES;
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::plan_vr_base_stream_update;
use cranvr_proto::message::{ClientCaps, Focus, StreamParams};
use cranvr_proto::tracking::Features;

use super::state::{
    MAX_MIC_PACKETS, MAX_PENDING_AUDIO, MAX_PENDING_HAPTICS, VR_CONNECTED, VrRuntimeState, state,
};

/// Updates the host's negotiated base stream parameters (refresh rate, target render size,
/// bitrate, codec) and notifies attached VR-bus peers via a bumped session epoch.
///
/// Returns `true` when a VR game is currently running (eye resolution changes apply on the next
/// VR app launch while fps/codec/bitrate trigger an immediate encoder reconfigure).
pub fn update_base_stream(stream: StreamParams) -> bool {
    let mut st = state();
    let base_changed = st.base_stream_params.as_ref() != Some(&stream);
    let active_changed = !st.game_runs && st.active_stream_params.as_ref() != Some(&stream);
    let plan = plan_vr_base_stream_update(st.game_runs, base_changed, active_changed);
    if plan.bump_epoch {
        st.session_epoch = st.session_epoch.wrapping_add(1).max(1);
    }
    if plan.sync_active_bitrate
        && let Some(active) = st.active_stream_params.as_mut()
    {
        active.bitrate_bps = stream.bitrate_bps;
    }
    match (plan.update_base, plan.replace_active) {
        (true, true) => {
            st.active_stream_params = Some(stream.clone());
            st.base_stream_params = Some(stream);
        }
        (false, true) => st.active_stream_params = Some(stream),
        (true, false) => st.base_stream_params = Some(stream),
        (false, false) => {}
    }
    if plan.mark_eye_dirty {
        st.eye_stream_update_dirty = true;
    }
    st.refresh_bus_state();
    st.game_runs
}

/// Applies a live adaptive congestion-control target bitrate from `cranvr_host_core::bitrate::Control`
/// without altering negotiated resolution or refresh rate, bumping `session_epoch` so the guest
/// NVENC encoder immediately retunes on the fly.
pub fn update_adaptive_bitrate(bitrate_bps: u64) {
    let mut st = state();
    let clamped = bitrate_bps.clamp(10_000_000, 500_000_000);
    if let Some(active) = st.active_stream_params.as_mut()
        && active.bitrate_bps != clamped
    {
        active.bitrate_bps = clamped;
        st.session_epoch = st.session_epoch.wrapping_add(1).max(1);
        st.refresh_bus_state();
    }
}

/// Records an active Quest 3 session on the bus and marks initial game state for sync.
pub fn on_session_connected(caps: ClientCaps, stream: StreamParams) {
    let mut st = state();
    st.connected = true;
    st.session_epoch = st.session_epoch.wrapping_add(1).max(1);
    let ep = st.bump_input_epoch();
    st.latest_views = Some((ep, caps.views));
    st.client_caps = Some(caps);
    st.base_stream_params = Some(stream.clone());
    st.active_stream_params = Some(stream);
    st.eye_stream_update_dirty = false;
    st.latest_tracking = None;
    st.latest_input_hold = None;
    st.latest_recenter = None;
    st.floor_y = None;
    st.focus = Focus::Focused;
    st.tracking_offer = Features::NONE;
    st.mic_pcm.clear();
    st.host_audio.stop();
    st.last_eye_config = None;
    st.pending_eye_config = None;
    st.pending_eye_frames.clear();
    // Pre-reserve bounded rings once on connect so 120 Hz streaming avoids ring reallocs.
    st.pending_eye_frames.reserve();
    let mic_rem = MAX_MIC_PACKETS.saturating_sub(st.mic_pcm.len());
    st.mic_pcm.reserve(mic_rem);
    let hap_rem = MAX_PENDING_HAPTICS.saturating_sub(st.pending_haptics.len());
    st.pending_haptics.reserve(hap_rem);
    let aud_rem = MAX_PENDING_AUDIO.saturating_sub(st.pending_audio.len());
    st.pending_audio.reserve(aud_rem);
    st.host_audio.reserve_playback(8 * PACKET_BYTES);
    st.eye_idr_gate.reset();
    st.eye_idr_gate.request_mandatory(crate::cpu::now_nanos());
    st.game_runs_dirty = true;
    st.game_screen_dirty = true;
    st.tracking_wish_dirty = true;
    st.mic_wanted_dirty = true;
    st.refresh_bus_state();
    VR_CONNECTED.store(true, Ordering::Release);
    drop(st);
    crate::audio::on_headset_connection_changed();
}

/// Clears live headset state on disconnect while preserving any registered app flags.
pub fn on_session_disconnected() {
    VR_CONNECTED.store(false, Ordering::Release);
    {
        let mut st = state();
        st.connected = false;
        st.session_epoch = st.session_epoch.wrapping_add(1).max(1);
        st.client_caps = None;
        st.base_stream_params = None;
        st.active_stream_params = None;
        st.eye_stream_update_dirty = false;
        st.latest_tracking = None;
        st.latest_input_hold = None;
        st.latest_views = None;
        st.latest_recenter = None;
        st.floor_y = None;
        st.mic_pcm.clear();
        st.host_audio.stop();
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
        st.refresh_bus_state();
    }
    crate::audio::on_headset_connection_changed();
}
