use alloc::vec::Vec;

use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::DISCONNECTED_VR_BUS_SESSION_STATE;
use cranvr_proto::message::{Audio, GameScreen};
use cranvr_proto::tracking::Features;

use super::state::{VrBusHostSnapshot, VrOutboundBatch, VrRuntimeState, VrRuntimeSummary, state};

/// Populates an existing [`VrBusHostSnapshot`] in place, reusing its `mic_chunks` `Vec`
/// capacity without reallocating across 120 Hz ticks.
pub fn snapshot_for_bus_into(dst: &mut VrBusHostSnapshot) {
    let mut st = state();
    let request_idr = st.eye_idr_gate.take_bus_request();
    dst.connected = st.connected;
    dst.session_epoch = st.session_epoch;
    dst.session_state = st.bus_session_state();
    dst.tracking = st.latest_tracking;
    dst.input_hold = st.latest_input_hold;
    dst.views = st.latest_views;
    dst.recenter = st.latest_recenter;
    dst.floor = st.floor_y;
    dst.request_idr = request_idr;
    dst.mic_chunks.clear();
    if !st.mic_pcm.is_empty() {
        dst.mic_chunks.reserve(st.mic_pcm.len());
        for mic in st.mic_pcm.drain(..) {
            dst.mic_chunks.push(mic.pcm);
        }
    }
}

/// Captures host VR state and latest headset inputs for `gpu_bridge::pump_vr_bus` without
/// holding `VR_RUNTIME` across any other lock.
pub fn snapshot_for_bus() -> VrBusHostSnapshot {
    let mut snap = VrBusHostSnapshot {
        connected: false,
        session_epoch: 0,
        session_state: DISCONNECTED_VR_BUS_SESSION_STATE,
        tracking: None,
        input_hold: None,
        views: None,
        recenter: None,
        floor: None,
        request_idr: false,
        mic_chunks: Vec::new(),
    };
    snapshot_for_bus_into(&mut snap);
    snap
}

/// Drains all outbound VR eye frames, audio (including paced bare-metal HDA PCM), haptics, and
/// state transitions into `batch`, reusing its existing `Vec` capacities.
pub fn take_outbound_into(now_ns: u64, batch: &mut VrOutboundBatch) {
    batch.clear_in_place();

    let mut st = state();
    batch.audio.extend(st.pending_audio.drain(..));

    if st.connected {
        let VrRuntimeState {
            audio_seq,
            host_audio,
            audio_buf_pool,
            ..
        } = &mut *st;
        let mut sequence = *audio_seq;
        host_audio.poll(now_ns, |host_time, pcm| {
            sequence = sequence.wrapping_add(1);
            batch.audio.push(Audio {
                sequence,
                host_time,
                pcm: audio_buf_pool.take_copy(pcm),
            });
        });
        *audio_seq = sequence;
    }

    let VrRuntimeState {
        pending_eye_frames,
        eye_idr_gate,
        ..
    } = &mut *st;
    batch.eye_frames.reserve(pending_eye_frames.len());
    for eye in pending_eye_frames.drain() {
        eye_idr_gate.on_frame_sent(now_ns, eye.meta.frame, eye.meta.key);
        batch.eye_frames.push(eye);
    }

    if st.eye_stream_update_dirty {
        st.eye_stream_update_dirty = false;
        batch.eye_stream_update = st.active_stream_params.clone();
    }
    batch.eye_config = st.pending_eye_config.take();
    batch.haptics.extend(st.pending_haptics.drain(..));

    if st.game_runs_dirty {
        st.game_runs_dirty = false;
        batch.game_runs = Some(st.game_runs);
    }
    if st.game_screen_dirty {
        st.game_screen_dirty = false;
        batch.game_screen = Some(st.game_screen.clone());
    }
    if st.tracking_wish_dirty {
        st.tracking_wish_dirty = false;
        batch.tracking_wish = Some(st.tracking_wish);
    }
    if st.mic_wanted_dirty {
        st.mic_wanted_dirty = false;
        batch.mic_wanted = Some(st.mic_wanted);
    }
}

/// Returns transmitted [`Audio`] PCM buffers to the runtime pool for zero-allocation reuse.
pub fn recycle_audio_bufs(audio: &mut Vec<Audio>) {
    if audio.is_empty() {
        return;
    }
    let mut st = state();
    for aud in audio.drain(..) {
        st.audio_buf_pool.recycle(aud.pcm);
    }
}

pub fn summary() -> VrRuntimeSummary {
    let st = state();
    VrRuntimeSummary {
        game_runs: st.game_runs,
        eye_queue_overflows: st.pending_eye_frames.overflows(),
        idr_requests_issued: st.eye_idr_gate.idr_requests_issued(),
        idr_requests_suppressed: st.eye_idr_gate.idr_requests_suppressed(),
        host_audio_skipped_frames: st.host_audio.skipped_frames,
        game_audio_queue_overflows: st.game_audio_queue_overflows,
        game_name: st.game_name.clone(),
        game_owner: st.game_owner,
        focus: st.focus,
        tracking_samples: st.tracking_samples,
        eye_frames_submitted: st.eye_frames_submitted,
        mic_packets_received: st.mic_packets_received,
    }
}

/// Returns the initial control-plane snapshot needed when a headset finishes `MediaReady`.
pub fn initial_sync() -> (bool, Option<GameScreen>, Features, bool) {
    let mut st = state();
    st.game_runs_dirty = false;
    st.game_screen_dirty = false;
    st.tracking_wish_dirty = false;
    st.mic_wanted_dirty = false;
    (
        st.game_runs,
        st.game_screen.clone(),
        st.tracking_wish,
        st.mic_wanted,
    )
}
