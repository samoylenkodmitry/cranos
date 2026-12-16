//! Universal bare-metal VR session bus for CranOS.
//!
//! Decouples the persistent bare-metal Meta Quest 3 link (`vr_host.rs`) from individual VR
//! applications — whether native CranOS/Cranpose spatial apps or containerized Linux/SteamVR
//! games attached through `0xD000_6000` (`cranos_runtime::vr_bus`). Starting or closing any VR
//! app attaches to or detaches from this bus without ever disconnecting the headset or
//! interrupting CranOS Virtual Desktop panels.

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::vr_bus::{Codec as BusCodec, SessionState as BusSessionState};
use cranvr_proto::media::FrameMeta;
use cranvr_proto::message::{
    Audio, ClientCaps, Focus, GameScreen, Haptics, InputHold, MAX_AUDIO_BYTES, Microphone,
    Recenter, StreamParams, Tracking, Views,
};
use cranvr_proto::tracking::Features;
use cranvr_proto::wire::Codec;

const MAX_PENDING_EYE_FRAMES: usize = 4;
const MAX_PENDING_HAPTICS: usize = 16;
const MAX_PENDING_AUDIO: usize = 32;
const MAX_MIC_PACKETS: usize = 16;

/// 1.0 second of interleaved 48 kHz 16-bit stereo PCM (`48_000 * 4` bytes).
const MAX_HOST_PCM_RING_BYTES: usize = 192_000;
/// Stereo S16Le frame size (left i16 + right i16).
const HOST_PCM_FRAME_BYTES: usize = 4;
/// 48 kHz sample rate matching `AudioFormat::HOST_CAPTURE`.
const HOST_AUDIO_SAMPLE_RATE: u64 = 48_000;
/// Maximum host audio datagrams paced out per `vr_host::poll()` call.
const MAX_HOST_AUDIO_PKTS_PER_POLL: usize = 4;
/// Suppresses host HDA beep loopback while a VR game actively streams its own audio.
const GAME_AUDIO_SUPPRESS_HOST_NS: u64 = 500_000_000;

static VR_CONNECTED: AtomicBool = AtomicBool::new(false);

/// One encoded stereoscopic eye frame submitted to the bare-metal Quest 3 eye stream (`stream 0`).
#[derive(Clone, Debug)]
pub struct SubmittedEyeFrame {
    pub meta: FrameMeta,
    pub bitstream: Vec<u8>,
}

/// Outbound eye frames, audio, haptics, and state deltas drained by `vr_host::poll()`.
#[derive(Default)]
pub struct VrOutboundBatch {
    pub eye_stream_update: Option<StreamParams>,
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
    pub eye_queue_overflows: u64,
    pub game_name: Option<String>,
    pub focus: Focus,
    pub tracking_samples: u64,
    pub eye_frames_submitted: u64,
    pub mic_packets_received: u64,
}

/// Snapshot of host-side VR session state and latest headset inputs for `gpu_bridge::pump_vr_bus`.
pub struct VrBusHostSnapshot {
    pub connected: bool,
    pub session_epoch: u64,
    pub session_state: BusSessionState,
    pub tracking: Option<(u64, Tracking)>,
    pub input_hold: Option<(u64, InputHold)>,
    pub views: Option<(u64, Views)>,
    pub recenter: Option<(u64, Recenter)>,
    pub floor: Option<(u64, f32)>,
    pub request_idr: bool,
    pub mic_chunks: Vec<Vec<u8>>,
}

struct VrRuntimeState {
    connected: bool,
    session_epoch: u64,
    client_caps: Option<ClientCaps>,
    base_stream_params: Option<StreamParams>,
    active_stream_params: Option<StreamParams>,
    eye_stream_update_dirty: bool,
    latest_tracking: Option<(u64, Tracking)>,
    latest_input_hold: Option<(u64, InputHold)>,
    latest_views: Option<(u64, Views)>,
    floor_y: Option<(u64, f32)>,
    latest_recenter: Option<(u64, Recenter)>,
    next_input_epoch: u64,
    focus: Focus,
    tracking_offer: Features,
    mic_pcm: VecDeque<Microphone>,
    keyframe_requested_eye: bool,

    tracking_samples: u64,
    eye_frames_submitted: u64,
    mic_packets_received: u64,

    last_eye_config: Option<(Codec, Vec<u8>)>,
    pending_eye_config: Option<(Codec, Vec<u8>)>,
    pending_eye_frames: VecDeque<SubmittedEyeFrame>,
    pending_haptics: VecDeque<Haptics>,
    pending_audio: VecDeque<Audio>,

    audio_seq: u32,
    last_game_audio_ns: u64,
    host_pcm_ring: VecDeque<u8>,
    host_audio_next_ns: u64,

    game_runs: bool,
    game_runs_dirty: bool,
    eye_queue_overflows: u64,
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
            session_epoch: 0,
            client_caps: None,
            base_stream_params: None,
            active_stream_params: None,
            eye_stream_update_dirty: false,
            latest_tracking: None,
            latest_input_hold: None,
            latest_views: None,
            floor_y: None,
            latest_recenter: None,
            next_input_epoch: 0,
            focus: Focus::Focused,
            tracking_offer: Features::NONE,
            mic_pcm: VecDeque::new(),
            keyframe_requested_eye: false,
            tracking_samples: 0,
            eye_frames_submitted: 0,
            mic_packets_received: 0,
            last_eye_config: None,
            pending_eye_config: None,
            pending_eye_frames: VecDeque::new(),
            pending_haptics: VecDeque::new(),
            pending_audio: VecDeque::new(),
            audio_seq: 0,
            last_game_audio_ns: 0,
            host_pcm_ring: VecDeque::new(),
            host_audio_next_ns: 0,
            game_runs: false,
            game_runs_dirty: false,
            eye_queue_overflows: 0,
            game_name: None,
            game_screen: None,
            game_screen_dirty: false,
            tracking_wish: Features::NONE,
            tracking_wish_dirty: false,
            mic_wanted: false,
            mic_wanted_dirty: false,
        }
    }

    fn bump_input_epoch(&mut self) -> u64 {
        self.next_input_epoch = self.next_input_epoch.wrapping_add(1).max(1);
        self.next_input_epoch
    }

    fn bus_session_state(&self) -> BusSessionState {
        if !self.connected {
            return BusSessionState {
                connected: false,
                eye_w: 0,
                eye_h: 0,
                fps: 0,
                codec: BusCodec::Hevc,
                focus: false,
                max_bitrate_mbps: 0,
            };
        }
        let stream = self.base_stream_params.as_ref();
        let eye_w = stream.map_or(cranos_runtime::vr_bus::DEFAULT_UNFOVEATED_EYE_WIDTH, |s| {
            s.eye_size[0].clamp(64, cranos_runtime::vr_bus::MAX_NVENC_EYE_WIDTH) & !1
        });
        let eye_h = stream.map_or(1796, |s| {
            s.eye_size[1].clamp(64, cranos_runtime::vr_bus::MAX_NVENC_EYE_HEIGHT) & !1
        });
        let fps = stream.map_or(90, |s| (s.refresh_hz as u32).clamp(1, 360));
        let codec = match stream.map(|s| s.codec) {
            Some(Codec::H264) => BusCodec::H264,
            _ => BusCodec::Hevc,
        };
        let max_bitrate_mbps = stream
            .map_or(80, |s| (s.bitrate_bps / 1_000_000) as u32)
            .clamp(1, 500);
        BusSessionState {
            connected: true,
            eye_w,
            eye_h,
            fps,
            codec,
            focus: self.focus == Focus::Focused,
            max_bitrate_mbps,
        }
    }
}

static VR_RUNTIME: Mutex<VrRuntimeState> = Mutex::new(VrRuntimeState::new());

fn state() -> MutexGuard<'static, VrRuntimeState> {
    VR_RUNTIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fast lock-free check for whether a bare-metal Meta Quest 3 session is connected.
#[inline]
pub fn is_connected() -> bool {
    VR_CONNECTED.load(Ordering::Acquire)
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
    st.focus = Focus::Focused;
    st.tracking_offer = Features::NONE;
    st.mic_pcm.clear();
    st.host_pcm_ring.clear();
    st.host_audio_next_ns = 0;
    st.last_eye_config = None;
    st.pending_eye_config = None;
    st.keyframe_requested_eye = true;
    st.game_runs_dirty = true;
    st.game_screen_dirty = true;
    st.tracking_wish_dirty = true;
    st.mic_wanted_dirty = true;
    VR_CONNECTED.store(true, Ordering::Release);
}

/// Clears live headset state on disconnect while preserving any registered app flags.
pub fn on_session_disconnected() {
    VR_CONNECTED.store(false, Ordering::Release);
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
    st.host_pcm_ring.clear();
    st.host_audio_next_ns = 0;
    st.last_eye_config = None;
    st.pending_eye_config = None;
    st.pending_eye_frames.clear();
    st.pending_haptics.clear();
    st.pending_audio.clear();
    st.last_game_audio_ns = 0;
}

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

pub fn request_eye_keyframe() {
    state().keyframe_requested_eye = true;
}

/// Captures host VR state and latest headset inputs for `gpu_bridge::pump_vr_bus` without
/// holding `VR_RUNTIME` across any other lock.
pub fn snapshot_for_bus() -> VrBusHostSnapshot {
    let mut st = state();
    let request_idr = st.keyframe_requested_eye;
    st.keyframe_requested_eye = false;
    let mic_chunks = st.mic_pcm.drain(..).map(|m| m.pcm).collect();
    VrBusHostSnapshot {
        connected: st.connected,
        session_epoch: st.session_epoch,
        session_state: st.bus_session_state(),
        tracking: st.latest_tracking,
        input_hold: st.latest_input_hold,
        views: st.latest_views,
        recenter: st.latest_recenter,
        floor: st.floor_y,
        request_idr,
        mic_chunks,
    }
}

/// Drains all outbound VR eye frames, audio (including paced bare-metal HDA PCM), haptics, and
/// state transitions for `vr_host::poll()`.
pub fn take_outbound(now_ns: u64) -> VrOutboundBatch {
    let mut st = state();
    let mut audio: Vec<Audio> = st.pending_audio.drain(..).collect();

    // Pace buffered bare-metal CranOS HDA audio at real-time 48 kHz stereo S16Le.
    if st.connected && !st.host_pcm_ring.is_empty() {
        if st.host_audio_next_ns == 0 || now_ns > st.host_audio_next_ns + 100_000_000 {
            st.host_audio_next_ns = now_ns;
        }
        let mut emitted = 0usize;
        while emitted < MAX_HOST_AUDIO_PKTS_PER_POLL
            && now_ns >= st.host_audio_next_ns
            && st.host_pcm_ring.len() >= HOST_PCM_FRAME_BYTES
        {
            let avail = st.host_pcm_ring.len().min(MAX_AUDIO_BYTES);
            let take = avail & !(HOST_PCM_FRAME_BYTES - 1);
            if take == 0 {
                break;
            }
            let pcm: Vec<u8> = st.host_pcm_ring.drain(..take).collect();
            let frames = (take / HOST_PCM_FRAME_BYTES) as u64;
            let dur_ns = frames.saturating_mul(1_000_000_000) / HOST_AUDIO_SAMPLE_RATE;
            st.audio_seq = st.audio_seq.wrapping_add(1);
            audio.push(Audio {
                sequence: st.audio_seq,
                host_time: now_ns,
                pcm,
            });
            st.host_audio_next_ns = st.host_audio_next_ns.saturating_add(dur_ns.max(1));
            emitted += 1;
        }
        if st.host_pcm_ring.len() < HOST_PCM_FRAME_BYTES {
            st.host_pcm_ring.clear();
            st.host_audio_next_ns = 0;
        }
    }

    let mut batch = VrOutboundBatch {
        eye_stream_update: if st.eye_stream_update_dirty {
            st.eye_stream_update_dirty = false;
            st.active_stream_params.clone()
        } else {
            None
        },
        eye_config: st.pending_eye_config.take(),
        eye_frames: st.pending_eye_frames.drain(..).collect(),
        haptics: st.pending_haptics.drain(..).collect(),
        audio,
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
        eye_queue_overflows: st.eye_queue_overflows,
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

/// Queues interleaved 48 kHz stereo S16Le PCM generated by CranOS native HDA playback for
/// real-time streaming to Meta Quest 3 headphones and active MP4 recordings.
pub fn push_host_pcm_s16le(pcm: &[u8], now_ns: u64) {
    if !VR_CONNECTED.load(Ordering::Acquire) {
        return;
    }
    let aligned = pcm.len() & !(HOST_PCM_FRAME_BYTES - 1);
    if aligned == 0 {
        return;
    }
    let mut st = state();
    if !st.connected {
        return;
    }
    if st.last_game_audio_ns != 0
        && now_ns.saturating_sub(st.last_game_audio_ns) < GAME_AUDIO_SUPPRESS_HOST_NS
    {
        return;
    }
    let slice = if aligned > MAX_HOST_PCM_RING_BYTES {
        &pcm[aligned - MAX_HOST_PCM_RING_BYTES..aligned]
    } else {
        &pcm[..aligned]
    };
    let overflow = st
        .host_pcm_ring
        .len()
        .saturating_add(slice.len())
        .saturating_sub(MAX_HOST_PCM_RING_BYTES);
    if overflow > 0 {
        let drop_bytes = (overflow + HOST_PCM_FRAME_BYTES - 1) & !(HOST_PCM_FRAME_BYTES - 1);
        let to_drop = drop_bytes.min(st.host_pcm_ring.len());
        st.host_pcm_ring.drain(..to_drop);
    }
    if st.host_pcm_ring.is_empty() {
        st.host_audio_next_ns = now_ns;
    }
    st.host_pcm_ring.extend(slice.iter().copied());
}

/// Records an attached VR application (native or container over `0xD000_6000`) and updates the
/// Quest eye stream parameters if the app renders at a custom eye resolution, fps, or codec.
pub fn on_game_attached(name: String, eye_w: u32, eye_h: u32, fps: u32, codec: Codec) {
    let mut st = state();
    if !st.game_runs {
        st.game_runs = true;
        st.game_runs_dirty = true;
    }
    st.game_name = Some(name);
    st.last_eye_config = None;
    st.pending_eye_config = None;
    st.keyframe_requested_eye = true;
    if let Some(base) = st.base_stream_params.clone() {
        let mut updated = base.clone();
        updated.eye_size = [eye_w, eye_h];
        updated.refresh_hz = fps as f32;
        updated.codec = codec;
        if st.active_stream_params.as_ref() != Some(&updated) {
            st.active_stream_params = Some(updated);
            st.eye_stream_update_dirty = true;
        }
    }
}

/// Detaches the active VR application while keeping the persistent Quest 3 session alive.
pub fn on_game_detached() {
    let mut st = state();
    if st.game_runs {
        st.game_runs = false;
        st.game_runs_dirty = true;
    }
    st.game_name = None;
    st.last_eye_config = None;
    st.pending_eye_config = None;
    st.pending_eye_frames.clear();
    st.pending_haptics.clear();
    st.pending_audio.clear();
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
    if let Some(base) = st.base_stream_params.clone()
        && st.active_stream_params.as_ref() != Some(&base)
    {
        st.active_stream_params = Some(base);
        st.eye_stream_update_dirty = true;
    }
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
    if st
        .last_eye_config
        .as_ref()
        .is_some_and(|(c, b)| *c == codec && *b == config)
    {
        return;
    }
    st.last_eye_config = Some((codec, config.clone()));
    st.pending_eye_config = Some((codec, config));
}

pub fn submit_eye_frame(mut meta: FrameMeta, bitstream: Vec<u8>) {
    let mut st = state();
    if !st.connected {
        return;
    }
    meta.frame = st.eye_frames_submitted as u32;
    if st.pending_eye_frames.len() >= MAX_PENDING_EYE_FRAMES {
        st.pending_eye_frames.pop_front();
        st.eye_queue_overflows = st.eye_queue_overflows.saturating_add(1);
        st.keyframe_requested_eye = true;
    }
    st.pending_eye_frames
        .push_back(SubmittedEyeFrame { meta, bitstream });
    st.eye_frames_submitted = st.eye_frames_submitted.wrapping_add(1);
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

/// Submits one 48 kHz stereo S16Le PCM audio chunk from an attached VR game.
pub fn submit_game_audio_pcm(pcm: Vec<u8>, now_ns: u64) {
    if pcm.is_empty() || pcm.len() > MAX_AUDIO_BYTES {
        return;
    }
    let mut st = state();
    if !st.connected {
        return;
    }
    st.last_game_audio_ns = now_ns;
    st.host_pcm_ring.clear();
    if st.pending_audio.len() >= MAX_PENDING_AUDIO {
        st.pending_audio.pop_front();
    }
    st.audio_seq = st.audio_seq.wrapping_add(1);
    let sequence = st.audio_seq;
    st.pending_audio.push_back(Audio {
        sequence,
        host_time: now_ns,
        pcm,
    });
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
