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

use cranos_runtime::audio::{FRAME_BYTES, Loopback, PACKET_BYTES};
use cranos_runtime::kernel_60hz_pass4_ui_clone_hotpath::plan_vr_base_stream_update;
use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::{
    DISCONNECTED_VR_BUS_SESSION_STATE, VrStreamParamsSummary, compute_vr_bus_session_state,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::update_cached_payload_if_changed;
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

const MAX_PENDING_EYE_FRAMES: usize = 4;
const MAX_PENDING_HAPTICS: usize = 16;
const MAX_PENDING_AUDIO: usize = 32;
const MAX_MIC_PACKETS: usize = 16;

const _: () = assert!(PACKET_BYTES <= MAX_AUDIO_BYTES);
/// Suppresses host HDA beep loopback while a VR game actively streams its own audio.
const GAME_AUDIO_SUPPRESS_HOST_NS: u64 = 500_000_000;

static VR_CONNECTED: AtomicBool = AtomicBool::new(false);
static VR_GAME_RUNS: AtomicBool = AtomicBool::new(false);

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
    eye_idr_gate: IdrGate,

    tracking_samples: u64,
    eye_frames_submitted: u64,
    mic_packets_received: u64,

    last_eye_config: Option<(Codec, Vec<u8>)>,
    pending_eye_config: Option<(Codec, Vec<u8>)>,
    pending_eye_frames: EyeFrameQueue<SubmittedEyeFrame>,
    pending_haptics: VecDeque<Haptics>,
    pending_audio: VecDeque<Audio>,
    audio_buf_pool: ByteBufPool,

    audio_seq: u32,
    last_game_audio_ns: u64,
    host_audio: Loopback,
    game_audio_queue_overflows: u64,

    game_runs: bool,
    game_runs_dirty: bool,
    game_name: Option<String>,
    game_owner: Option<Binding>,
    game_screen: Option<GameScreen>,
    game_screen_dirty: bool,
    tracking_wish: Features,
    tracking_wish_dirty: bool,
    mic_wanted: bool,
    mic_wanted_dirty: bool,
    cached_bus_state: BusSessionState,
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

    fn bump_input_epoch(&mut self) -> u64 {
        self.next_input_epoch = self.next_input_epoch.wrapping_add(1).max(1);
        self.next_input_epoch
    }

    #[inline]
    fn refresh_bus_state(&mut self) {
        let base = self.base_stream_params.as_ref().map(|s| VrStreamParamsSummary {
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
    fn bus_session_state(&self) -> BusSessionState {
        self.cached_bus_state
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

/// Fast lock-free check for whether a VR application is actively attached on the VR bus.
#[inline]
pub fn is_game_running() -> bool {
    VR_GAME_RUNS.load(Ordering::Acquire)
}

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

// ============================================================================
// Application-Facing Universal VR Bus Entrypoints
// ============================================================================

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
