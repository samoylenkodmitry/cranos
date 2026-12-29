use cranvr_proto::message::{Focus, InputHold, Microphone, Recenter, Tracking, Views};
use cranvr_proto::tracking::Features;

use super::state::{MAX_MIC_PACKETS, state};

pub fn push_tracking(sample: Tracking) {
    let mut st = state();
    let ep = st.bump_input_epoch();
    st.latest_tracking = Some((ep, sample));
    st.tracking_samples = st.tracking_samples.wrapping_add(1);
}

pub fn push_input_hold(hold: InputHold) {
    let mut st = state();
    let ep = st.bump_input_epoch();
    st.latest_input_hold = Some((ep, hold));
}

pub fn push_views(views: Views) {
    let mut st = state();
    let ep = st.bump_input_epoch();
    st.latest_views = Some((ep, views));
}

pub fn push_floor(y: f32) {
    if y.is_finite() {
        let mut st = state();
        let ep = st.bump_input_epoch();
        st.floor_y = Some((ep, y));
    }
}

pub fn push_recenter(recenter: Recenter) {
    let mut st = state();
    let ep = st.bump_input_epoch();
    st.latest_recenter = Some((ep, recenter));
}

pub fn push_focus(focus: Focus) {
    let mut st = state();
    if st.focus != focus {
        st.focus = focus;
        st.session_epoch = st.session_epoch.wrapping_add(1).max(1);
        st.refresh_bus_state();
    }
}

pub fn push_tracking_offer(features: Features) {
    state().tracking_offer = features;
}

pub fn push_microphone(mic: Microphone) {
    let mut st = state();
    if st.mic_pcm.len() >= MAX_MIC_PACKETS {
        st.mic_pcm.pop_front();
    }
    st.mic_pcm.push_back(mic);
    st.mic_packets_received = st.mic_packets_received.wrapping_add(1);
}

/// Arms a cooldown-gated recovery keyframe request for `stream 0`, ignoring duplicate/stale requests.
pub fn request_eye_recovery_at(now_ns: u64, missing_frame: Option<u32>) -> bool {
    state().eye_idr_gate.request_recovery(now_ns, missing_frame)
}

/// Arms an immediate keyframe on session resume/focus/recording start without recovery cooldown.
pub fn request_mandatory_eye_keyframe() {
    state()
        .eye_idr_gate
        .request_mandatory(crate::cpu::now_nanos());
}

/// Records headset confirmation (`FrameTiming`) for eye frame `frame`.
pub fn confirm_eye_frame(frame: u32) {
    state().eye_idr_gate.on_frame_confirmed(frame);
}

pub fn request_eye_keyframe() {
    let _ = request_eye_recovery_at(crate::cpu::now_nanos(), None);
}
