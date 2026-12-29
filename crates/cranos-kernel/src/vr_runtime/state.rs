use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use cranos_runtime::audio::{Loopback, PACKET_BYTES};
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    DISCONNECTED_VR_BUS_SESSION_STATE, VrStreamParamsSummary, compute_vr_bus_session_state,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vr_bus::SessionState as BusSessionState;
use cranos_runtime::vr_host_hotpath::ByteBufPool;
use cranos_runtime::vr_presentation::{DEFAULT_IDR_COOLDOWN_NS, EyeFrameQueue, IdrGate};
use cranvr_proto::media::FrameMeta;
use cranvr_proto::message::{
    Audio, ClientCaps, Focus, GameScreen, Haptics, InputHold, MAX_AUDIO_BYTES, Microphone,
    Recenter, StreamParams, Tracking, Views,
};
use cranvr_proto::tracking::Features;
use cranvr_proto::wire::Codec;

pub(super) const MAX_PENDING_EYE_FRAMES: usize = 4;
pub(super) const MAX_PENDING_HAPTICS: usize = 16;
pub(super) const MAX_PENDING_AUDIO: usize = 32;
pub(super) const MAX_MIC_PACKETS: usize = 16;

const _: () = assert!(PACKET_BYTES <= MAX_AUDIO_BYTES);
pub(super) const GAME_AUDIO_SUPPRESS_HOST_NS: u64 = 500_000_000;

pub(super) static VR_CONNECTED: AtomicBool = AtomicBool::new(false);
pub(super) static VR_GAME_RUNS: AtomicBool = AtomicBool::new(false);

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

impl VrOutboundBatch {
    /// Clears all queued outbound items while retaining underlying `Vec` capacities.
    #[inline]
    pub fn clear_in_place(&mut self) {
        self.eye_stream_update = None;
        self.eye_config = None;
        self.eye_frames.clear();
        self.haptics.clear();
        self.audio.clear();
        self.game_runs = None;
        self.game_screen = None;
        self.tracking_wish = None;
        self.mic_wanted = None;
    }
}

/// Snapshot of runtime session telemetry exposed to the VR hand menu and `/vr/status`.
#[derive(Clone, Debug)]
pub struct VrRuntimeSummary {
    pub game_runs: bool,
    pub eye_queue_overflows: u64,
    pub idr_requests_issued: u64,
    pub idr_requests_suppressed: u64,
    pub host_audio_skipped_frames: u64,
    pub game_audio_queue_overflows: u64,
    pub game_name: Option<String>,
    pub game_owner: Option<Binding>,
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

pub(super) struct VrRuntimeState {
    pub(super) connected: bool,
    pub(super) session_epoch: u64,
    pub(super) client_caps: Option<ClientCaps>,
    pub(super) base_stream_params: Option<StreamParams>,
    pub(super) active_stream_params: Option<StreamParams>,
    pub(super) eye_stream_update_dirty: bool,
    pub(super) latest_tracking: Option<(u64, Tracking)>,
    pub(super) latest_input_hold: Option<(u64, InputHold)>,
    pub(super) latest_views: Option<(u64, Views)>,
    pub(super) floor_y: Option<(u64, f32)>,
    pub(super) latest_recenter: Option<(u64, Recenter)>,
    pub(super) next_input_epoch: u64,
    pub(super) focus: Focus,
    pub(super) tracking_offer: Features,
    pub(super) mic_pcm: VecDeque<Microphone>,
    pub(super) eye_idr_gate: IdrGate,

    pub(super) tracking_samples: u64,
    pub(super) eye_frames_submitted: u64,
    pub(super) mic_packets_received: u64,

    pub(super) last_eye_config: Option<(Codec, Vec<u8>)>,
    pub(super) pending_eye_config: Option<(Codec, Vec<u8>)>,
    pub(super) pending_eye_frames: EyeFrameQueue<SubmittedEyeFrame>,
    pub(super) pending_haptics: VecDeque<Haptics>,
    pub(super) pending_audio: VecDeque<Audio>,
    pub(super) audio_buf_pool: ByteBufPool,

    pub(super) audio_seq: u32,
    pub(super) last_game_audio_ns: u64,
    pub(super) host_audio: Loopback,
    pub(super) game_audio_queue_overflows: u64,

    pub(super) game_runs: bool,
    pub(super) game_runs_dirty: bool,
    pub(super) game_name: Option<String>,
    pub(super) game_owner: Option<Binding>,
    pub(super) game_screen: Option<GameScreen>,
    pub(super) game_screen_dirty: bool,
    pub(super) tracking_wish: Features,
    pub(super) tracking_wish_dirty: bool,
    pub(super) mic_wanted: bool,
    pub(super) mic_wanted_dirty: bool,
    pub(super) cached_bus_state: BusSessionState,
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
            eye_idr_gate: IdrGate::new(DEFAULT_IDR_COOLDOWN_NS),
            tracking_samples: 0,
            eye_frames_submitted: 0,
            mic_packets_received: 0,
            last_eye_config: None,
            pending_eye_config: None,
            pending_eye_frames: EyeFrameQueue::new(MAX_PENDING_EYE_FRAMES),
            pending_haptics: VecDeque::new(),
            pending_audio: VecDeque::new(),
            audio_buf_pool: ByteBufPool::new(MAX_PENDING_AUDIO, MAX_AUDIO_BYTES),
            audio_seq: 0,
            last_game_audio_ns: 0,
            host_audio: Loopback::new(),
            game_audio_queue_overflows: 0,
            game_runs: false,
            game_runs_dirty: false,
            game_name: None,
            game_owner: None,
            game_screen: None,
            game_screen_dirty: false,
            tracking_wish: Features::NONE,
            tracking_wish_dirty: false,
            mic_wanted: false,
            mic_wanted_dirty: false,
            cached_bus_state: DISCONNECTED_VR_BUS_SESSION_STATE,
        }
    }

    pub(super) fn bump_input_epoch(&mut self) -> u64 {
        self.next_input_epoch = self.next_input_epoch.wrapping_add(1).max(1);
        self.next_input_epoch
    }

    #[inline]
    pub(super) fn refresh_bus_state(&mut self) {
        let base = self
            .base_stream_params
            .as_ref()
            .map(|s| VrStreamParamsSummary {
                eye_w: s.eye_size[0],
                eye_h: s.eye_size[1],
                refresh_hz: s.refresh_hz,
                is_h264: matches!(s.codec, Codec::H264),
                bitrate_bps: s.bitrate_bps,
            });
        let active_bps = self.active_stream_params.as_ref().map(|s| s.bitrate_bps);
        self.cached_bus_state = compute_vr_bus_session_state(
            self.connected,
            self.focus == Focus::Focused,
            base,
            active_bps,
        );
    }

    #[inline]
    pub(super) fn bus_session_state(&self) -> BusSessionState {
        self.cached_bus_state
    }
}

static VR_RUNTIME: Mutex<VrRuntimeState> = Mutex::new(VrRuntimeState::new());

pub(super) fn state() -> MutexGuard<'static, VrRuntimeState> {
    VR_RUNTIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fast lock-free check for whether a bare-metal Meta Quest 3 session is connected.
#[inline]
pub fn is_connected() -> bool {
    VR_CONNECTED.load(Ordering::Acquire)
}

/// Fast lock-free check for whether a VR application is actively attached on the VR bus.
#[inline]
pub fn is_game_running() -> bool {
    VR_GAME_RUNS.load(Ordering::Acquire)
}
