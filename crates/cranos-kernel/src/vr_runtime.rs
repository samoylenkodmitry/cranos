//! Universal bare-metal VR session bus for CranOS.
//!
//! Decouples the persistent bare-metal Meta Quest 3 link (`vr_host.rs`) from individual VR
//! applications — whether native CranOS/Cranpose spatial apps or containerized Linux/SteamVR
//! games. Starting or closing any VR app attaches to or detaches from this bus without ever
//! disconnecting the headset or interrupting CranOS Virtual Desktop panels.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::{Mutex, MutexGuard};

use cranvr_proto::media::FrameMeta;
use cranvr_proto::message::{
    Audio, ClientCaps, Focus, GameScreen, Haptics, InputHold, Microphone, Recenter, StreamParams,
    Tracking, Views,
};
use cranvr_proto::tracking::Features;
use cranvr_proto::wire::Codec;

const MAX_PENDING_EYE_FRAMES: usize = 4;
const MAX_PENDING_HAPTICS: usize = 16;
const MAX_PENDING_AUDIO: usize = 32;
const MAX_MIC_PACKETS: usize = 16;

/// One encoded stereoscopic eye frame submitted to the bare-metal Quest 3 eye stream (`stream 0`).
#[derive(Clone, Debug)]
pub struct SubmittedEyeFrame {
    pub meta: FrameMeta,
    pub bitstream: Vec<u8>,
}

/// Outbound eye frames, audio, haptics, and state deltas drained by `vr_host::poll()`.
#[derive(Default)]
pub struct VrOutboundBatch {
    pub eye_config: Option<(Codec, Vec<u8>)>,
    pub eye_frames: Vec<SubmittedEyeFrame>,
    pub haptics: Vec<Haptics>,
    pub audio: Vec<Audio>,
    pub game_runs: Option<bool>,
    pub game_screen: Option<Option<GameScreen>>,
    pub tracking_wish: Option<Features>,
    pub mic_wanted: Option<bool>,
}

/// Snapshot of runtime session telemetry exposed to the VR hand menu and `/vr/status`.
#[derive(Clone, Debug)]
pub struct VrRuntimeSummary {
    pub game_runs: bool,
    pub game_fps: f32,
    pub game_name: Option<String>,
    pub focus: Focus,
    pub tracking_samples: u64,
    pub eye_frames_submitted: u64,
    pub mic_packets_received: u64,
}

struct VrRuntimeState {
    connected: bool,
    client_caps: Option<ClientCaps>,
    stream_params: Option<StreamParams>,
    latest_tracking: Option<Tracking>,
    latest_input_hold: Option<InputHold>,
    latest_views: Option<Views>,
    floor_y: Option<f32>,
    latest_recenter: Option<Recenter>,
    focus: Focus,
    tracking_offer: Features,
    mic_pcm: VecDeque<Microphone>,
    keyframe_requested_eye: bool,

    tracking_samples: u64,
    eye_frames_submitted: u64,
    mic_packets_received: u64,

    eye_config: Option<(Codec, Vec<u8>)>,
    pending_eye_frames: VecDeque<SubmittedEyeFrame>,
    pending_haptics: VecDeque<Haptics>,
    pending_audio: VecDeque<Audio>,

    game_runs: bool,
    game_runs_dirty: bool,
    game_fps: f32,
    game_name: Option<String>,
    game_screen: Option<GameScreen>,
    game_screen_dirty: bool,
    tracking_wish: Features,
    tracking_wish_dirty: bool,
    mic_wanted: bool,
    mic_wanted_dirty: bool,
}

impl VrRuntimeState {
    const fn new() -> Self {
        Self {
            connected: false,
            client_caps: None,
            stream_params: None,
            latest_tracking: None,
            latest_input_hold: None,
            latest_views: None,
            floor_y: None,
            latest_recenter: None,
            focus: Focus::Focused,
            tracking_offer: Features::NONE,
            mic_pcm: VecDeque::new(),
            keyframe_requested_eye: false,
            tracking_samples: 0,
            eye_frames_submitted: 0,
            mic_packets_received: 0,
            eye_config: None,
            pending_eye_frames: VecDeque::new(),
            pending_haptics: VecDeque::new(),
            pending_audio: VecDeque::new(),
            game_runs: false,
            game_runs_dirty: false,
            game_fps: 0.0,
            game_name: None,
            game_screen: None,
            game_screen_dirty: false,
            tracking_wish: Features::NONE,
            tracking_wish_dirty: false,
            mic_wanted: false,
            mic_wanted_dirty: false,
        }
    }
}

static VR_RUNTIME: Mutex<VrRuntimeState> = Mutex::new(VrRuntimeState::new());

fn state() -> MutexGuard<'static, VrRuntimeState> {
    VR_RUNTIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records an active Quest 3 session on the bus and marks initial game state for sync.
pub fn on_session_connected(caps: ClientCaps, stream: StreamParams) {
    let mut st = state();
    st.connected = true;
    st.latest_views = Some(caps.views);
    st.client_caps = Some(caps);
    st.stream_params = Some(stream);
    st.focus = Focus::Focused;
    st.tracking_offer = Features::NONE;
    st.mic_pcm.clear();
    st.keyframe_requested_eye = true;
    st.game_runs_dirty = true;
    st.game_screen_dirty = true;
    st.tracking_wish_dirty = true;
    st.mic_wanted_dirty = true;
}

/// Clears live headset state on disconnect while preserving any registered app flags.
pub fn on_session_disconnected() {
    let mut st = state();
    st.connected = false;
    st.client_caps = None;
    st.stream_params = None;
    st.latest_tracking = None;
    st.latest_input_hold = None;
    st.mic_pcm.clear();
    st.pending_eye_frames.clear();
    st.pending_haptics.clear();
    st.pending_audio.clear();
}

pub fn push_tracking(sample: Tracking) {
    let mut st = state();
    st.latest_tracking = Some(sample);
    st.tracking_samples = st.tracking_samples.wrapping_add(1);
}

pub fn push_input_hold(hold: InputHold) {
    state().latest_input_hold = Some(hold);
}

pub fn push_views(views: Views) {
    state().latest_views = Some(views);
}

pub fn push_floor(y: f32) {
    if y.is_finite() {
        state().floor_y = Some(y);
    }
}

pub fn push_recenter(recenter: Recenter) {
    state().latest_recenter = Some(recenter);
}

pub fn push_focus(focus: Focus) {
    state().focus = focus;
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

pub fn request_eye_keyframe() {
    state().keyframe_requested_eye = true;
}

/// Drains all outbound VR eye frames, audio, haptics, and state transitions for `vr_host`.
pub fn take_outbound() -> VrOutboundBatch {
    let mut st = state();
    let mut batch = VrOutboundBatch {
        eye_config: st.eye_config.take(),
        eye_frames: st.pending_eye_frames.drain(..).collect(),
        haptics: st.pending_haptics.drain(..).collect(),
        audio: st.pending_audio.drain(..).collect(),
        ..VrOutboundBatch::default()
    };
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
    batch
}

pub fn summary() -> VrRuntimeSummary {
    let st = state();
    VrRuntimeSummary {
        game_runs: st.game_runs,
        game_fps: st.game_fps,
        game_name: st.game_name.clone(),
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

// ============================================================================
// Application-Facing Universal VR Bus Entrypoints
// ============================================================================

#[expect(dead_code)]
pub fn is_connected() -> bool {
    state().connected
}

#[expect(dead_code)]
pub fn latest_tracking() -> Option<Tracking> {
    state().latest_tracking
}

#[expect(dead_code)]
pub fn latest_input_hold() -> Option<InputHold> {
    state().latest_input_hold
}

#[expect(dead_code)]
pub fn latest_views() -> Option<Views> {
    state().latest_views
}

#[expect(dead_code)]
pub fn floor_y() -> Option<f32> {
    state().floor_y
}

#[expect(dead_code)]
pub fn take_eye_keyframe_request() -> bool {
    let mut st = state();
    let req = st.keyframe_requested_eye;
    st.keyframe_requested_eye = false;
    req
}

#[expect(dead_code)]
pub fn pop_microphone() -> Option<Microphone> {
    state().mic_pcm.pop_front()
}

#[expect(dead_code)]
pub fn submit_eye_config(codec: Codec, config: Vec<u8>) {
    state().eye_config = Some((codec, config));
}

#[expect(dead_code)]
pub fn submit_eye_frame(meta: FrameMeta, bitstream: Vec<u8>) {
    let mut st = state();
    if !st.connected {
        return;
    }
    if st.pending_eye_frames.len() >= MAX_PENDING_EYE_FRAMES {
        st.pending_eye_frames.pop_front();
    }
    st.pending_eye_frames.push_back(SubmittedEyeFrame { meta, bitstream });
    st.eye_frames_submitted = st.eye_frames_submitted.wrapping_add(1);
}

#[expect(dead_code)]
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

#[expect(dead_code)]
pub fn submit_audio(audio: Audio) {
    let mut st = state();
    if !st.connected {
        return;
    }
    if st.pending_audio.len() >= MAX_PENDING_AUDIO {
        st.pending_audio.pop_front();
    }
    st.pending_audio.push_back(audio);
}

#[expect(dead_code)]
pub fn set_game_running(running: bool, name: Option<String>, fps: f32) {
    let mut st = state();
    if st.game_runs != running {
        st.game_runs = running;
        st.game_runs_dirty = true;
    }
    st.game_name = if running { name } else { None };
    st.game_fps = if running && fps.is_finite() { fps } else { 0.0 };
}

#[expect(dead_code)]
pub fn set_game_screen(screen: Option<GameScreen>) {
    let mut st = state();
    if st.game_screen != screen {
        st.game_screen = screen;
        st.game_screen_dirty = true;
    }
}

#[expect(dead_code)]
pub fn set_tracking_wish(features: Features) {
    let mut st = state();
    if st.tracking_wish != features {
        st.tracking_wish = features;
        st.tracking_wish_dirty = true;
    }
}

#[expect(dead_code)]
pub fn set_mic_wanted(wanted: bool) {
    let mut st = state();
    if st.mic_wanted != wanted {
        st.mic_wanted = wanted;
        st.mic_wanted_dirty = true;
    }
}
