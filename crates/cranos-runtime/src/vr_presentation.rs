#![forbid(unsafe_code)]
//! Bare-metal VR presentation tuning, latency telemetry, and late pose prediction.
//!
//! All types operate with fixed-capacity inline storage (zero hot-path heap allocations) so
//! `vr_host.rs` can service 120 Hz tracking, frame timing, and headset console controls without
//! allocator traffic.

use alloc::collections::VecDeque;

use crate::vr_bus::{
    Codec, MAX_NVENC_EYE_HEIGHT, MAX_NVENC_EYE_WIDTH, unfoveated_eye_width,
};

/// Supported unfoveated eye render-scale presets (percent of headset unfoveated width).
pub const SCALE_PRESETS: [u8; 7] = [40, 50, 60, 70, 85, 100, 125];
/// Supported VR refresh-rate presets in Hz.
pub const REFRESH_PRESETS: [u32; 4] = [72, 80, 90, 120];
/// Supported explicit HEVC/H.264 stream bitrate caps in Mbps (`None` selects transport auto).
pub const BITRATE_PRESETS_MBPS: [u32; 10] = [40, 50, 60, 80, 100, 120, 150, 200, 250, 300];
/// Minimum interval between automated recovery IDR requests (500 ms) so queue jitter or client
/// retries cannot lock NVENC into a keyframe storm.
pub const DEFAULT_IDR_COOLDOWN_NS: u64 = 500_000_000;
/// Automatic target bitrate on wired USB CDC-NCM links.
pub const AUTO_CABLE_BITRATE_MBPS: u32 = 120;
/// Automatic target bitrate on Wi-Fi / Ethernet links.
pub const AUTO_WIFI_BITRATE_MBPS: u32 = 80;

/// Maximum head prediction ahead of a tracking sample's display time, in seconds.
pub const HEAD_MAX_HORIZON_S: f32 = 0.060;
/// Maximum controller prediction ahead of a tracking sample's display time, in seconds.
pub const CONTROLLER_MAX_HORIZON_S: f32 = 0.055;

const TIMING_WINDOW: usize = 32;
const MAX_TIMING_POSE_TO_DISPLAY_NS: u64 = 500_000_000;

const SAMPLE_MAP_CAP: usize = 64;
const IN_FLIGHT_CAP: usize = 32;
const HORIZON_WINDOW: usize = 32;
const MAX_MEASURED_HORIZON_NS: u64 = 150_000_000;

const MIN_SAMPLE_GAP_S: f32 = 0.002;
const MAX_SAMPLE_GAP_S: f32 = 0.050;
const MIN_LINEAR_SPEED: f32 = 0.05;
const MIN_ANGULAR_SPEED: f32 = 0.25;
const ACCEL_TAU_S: f32 = 0.0075;
const LIN_ACCEL_DEADBAND: f32 = 3.0;
const ANG_ACCEL_DEADBAND: f32 = 18.0;
const LIN_ACCEL_GAIN: f32 = 0.6;
const ANG_ACCEL_GAIN: f32 = 0.7;
const MAX_LIN_ACCEL_STEP_M: f32 = 0.06;
const MAX_LIN_REST_STEP_M: f32 = 0.03;
const MAX_ANG_ACCEL_STEP_RAD: f32 = 0.22;

/// User-selectable headset stream presentation preferences preserved across reconnects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamPreferences {
    /// Percentage of the headset's unfoveated eye width (`40`, `50`, `60`, `70`, `85`, `100`, or `125`).
    pub scale_pct: u8,
    /// Preferred refresh rate in Hz (`72`, `80`, `90`, or `120`).
    pub refresh_hz: u32,
    /// Optional explicit bitrate cap in Mbps (`None` = transport-based automatic cap).
    pub bitrate_mbps: Option<u32>,
    /// Preferred video codec (falls back to the alternate codec if headset lacks support).
    pub preferred_codec: Codec,
    /// Enables measured-horizon head and braking-damped controller pose prediction for VR games.
    pub predict_poses: bool,
}

impl Default for StreamPreferences {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamPreferences {
    /// Returns default CranOS VR presentation preferences (`100%`, `120 Hz`, auto bitrate, HEVC,
    /// pose prediction opt-in until verified A/B on headset).
    pub const fn new() -> Self {
        Self {
            scale_pct: 100,
            refresh_hz: 120,
            bitrate_mbps: None,
            preferred_codec: Codec::Hevc,
            predict_poses: false,
        }
    }

    /// Snaps an arbitrary scale percentage onto the nearest preset in [`SCALE_PRESETS`].
    pub const fn snap_scale_pct(pct: u8) -> u8 {
        if pct <= 45 {
            40
        } else if pct <= 55 {
            50
        } else if pct <= 65 {
            60
        } else if pct <= 77 {
            70
        } else if pct <= 92 {
            85
        } else if pct <= 112 {
            100
        } else {
            125
        }
    }

    /// Snaps an arbitrary bitrate in Mbps onto the nearest preset in [`BITRATE_PRESETS_MBPS`].
    pub const fn snap_bitrate_mbps(mbps: u32) -> u32 {
        let mut best = BITRATE_PRESETS_MBPS[0];
        let mut best_diff = mbps.abs_diff(best);
        let mut i = 1;
        while i < BITRATE_PRESETS_MBPS.len() {
            let cand = BITRATE_PRESETS_MBPS[i];
            let diff = mbps.abs_diff(cand);
            if diff < best_diff {
                best = cand;
                best_diff = diff;
            }
            i += 1;
        }
        best
    }

    /// Computes an even, NVENC-valid per-eye width scaled from the headset's unfoveated width.
    pub const fn target_eye_width(&self, native_eye: [u32; 2]) -> u32 {
        let base = unfoveated_eye_width(native_eye);
        let pct = if self.scale_pct < 40 {
            40
        } else if self.scale_pct > 125 {
            125
        } else {
            self.scale_pct
        };
        let mut w = ((base as u64 * pct as u64 + 50) / 100) as u32;
        if w > MAX_NVENC_EYE_WIDTH {
            w = MAX_NVENC_EYE_WIDTH;
        }
        let native_w = if native_eye[0] < 64 { 64 } else { native_eye[0] };
        let native_h = if native_eye[1] < 64 { 64 } else { native_eye[1] };
        if (w as u64) * (native_h as u64) > (MAX_NVENC_EYE_HEIGHT as u64) * (native_w as u64) {
            w = (((MAX_NVENC_EYE_HEIGHT as u64) * (native_w as u64)) / (native_h as u64)) as u32;
        }
        let even = w & !1;
        if even < 64 { 64 } else { even }
    }

    /// Returns the effective video bitrate in bits per second for a wired or wireless transport.
    pub const fn effective_bitrate_bps(&self, is_cable: bool) -> u64 {
        let mbps = match self.bitrate_mbps {
            Some(v) => v,
            None if is_cable => AUTO_CABLE_BITRATE_MBPS,
            None => AUTO_WIFI_BITRATE_MBPS,
        };
        (mbps as u64) * 1_000_000
    }

    /// Returns codecs ordered by user preference, always keeping a valid fallback.
    pub const fn codec_priority(&self) -> [Codec; 2] {
        match self.preferred_codec {
            Codec::Hevc => [Codec::Hevc, Codec::H264],
            Codec::H264 => [Codec::H264, Codec::Hevc],
        }
    }

    /// Updates a single setting by headset console menu id (`stream.fps`, `stream.scale`,
    /// `stream.mbps`, `stream.codec`, `stream.predict`). Returns `Ok(true)` when changed.
    pub fn apply_setting(&mut self, id: &str, value: &str) -> Result<bool, &'static str> {
        let prev = *self;
        match id {
            "stream.fps" => {
                let fps = value.parse::<u32>().map_err(|_| "invalid refresh rate")?;
                if !REFRESH_PRESETS.contains(&fps) {
                    return Err("unsupported refresh rate");
                }
                self.refresh_hz = fps;
            }
            "stream.scale" => {
                let pct = value.parse::<u8>().map_err(|_| "invalid render scale")?;
                if !SCALE_PRESETS.contains(&pct) {
                    return Err("unsupported render scale");
                }
                self.scale_pct = pct;
            }
            "stream.mbps" => {
                if value == "auto" {
                    self.bitrate_mbps = None;
                } else {
                    let mbps = value.parse::<u32>().map_err(|_| "invalid bitrate")?;
                    if !BITRATE_PRESETS_MBPS.contains(&mbps) {
                        return Err("unsupported bitrate");
                    }
                    self.bitrate_mbps = Some(mbps);
                }
            }
            "stream.codec" => match value {
                "hevc" => self.preferred_codec = Codec::Hevc,
                "h264" => self.preferred_codec = Codec::H264,
                _ => return Err("unsupported codec"),
            },
            "stream.predict" => match value {
                "on" | "true" | "1" => self.predict_poses = true,
                "off" | "false" | "0" => self.predict_poses = false,
                _ => return Err("invalid pose prediction value"),
            },
            _ => return Err("unknown stream setting"),
        }
        Ok(*self != prev)
    }
}

/// Bounds automated VR eye-stream IDR recovery cadence and coalesces overlapping requests.
///
/// Session transitions (connect, game attach, focus regain) arm an immediate mandatory IDR, while
/// recovery triggers (client loss requests, queue overflow eviction, send backpressure) obey a
/// cooldown window and ignore stale frame requests once a newer keyframe is already in flight or
/// confirmed.
#[derive(Clone, Copy, Debug)]
pub struct IdrGate {
    cooldown_ns: u64,
    pending_mandatory: bool,
    pending_recovery: bool,
    last_request_ns: Option<u64>,
    last_keyframe_sent_ns: Option<u64>,
    last_keyframe_frame: Option<u32>,
    confirmed_frame: Option<u32>,
    idr_requests_issued: u64,
    idr_requests_suppressed: u64,
}

impl Default for IdrGate {
    fn default() -> Self {
        Self::new(DEFAULT_IDR_COOLDOWN_NS)
    }
}

fn wrapped_frame_leq(a: u32, b: u32) -> bool {
    b.wrapping_sub(a) < 0x8000_0000
}

impl IdrGate {
    /// Creates an IDR recovery gate enforcing `cooldown_ns` between automated recovery triggers.
    pub const fn new(cooldown_ns: u64) -> Self {
        Self {
            cooldown_ns,
            pending_mandatory: false,
            pending_recovery: false,
            last_request_ns: None,
            last_keyframe_sent_ns: None,
            last_keyframe_frame: None,
            confirmed_frame: None,
            idr_requests_issued: 0,
            idr_requests_suppressed: 0,
        }
    }

    /// Resets session state on headset disconnect or game attach/detach.
    pub fn reset(&mut self) {
        self.pending_mandatory = false;
        self.pending_recovery = false;
        self.last_request_ns = None;
        self.last_keyframe_sent_ns = None;
        self.last_keyframe_frame = None;
        self.confirmed_frame = None;
    }

    /// Arms an immediate keyframe (connect, attach, focus resume), bypassing recovery cooldowns.
    pub fn request_mandatory(&mut self, now_ns: u64) {
        self.pending_mandatory = true;
        self.pending_recovery = false;
        self.last_request_ns = Some(now_ns);
        self.idr_requests_issued = self.idr_requests_issued.saturating_add(1);
    }

    /// Evaluates an automated recovery IDR trigger (packet loss, queue eviction, or send failure).
    /// Returns `true` only when a new IDR should be scheduled.
    pub fn request_recovery(&mut self, now_ns: u64, missing_frame: Option<u32>) -> bool {
        if self.pending_mandatory || self.pending_recovery {
            self.idr_requests_suppressed = self.idr_requests_suppressed.saturating_add(1);
            return false;
        }
        if let (Some(req_f), Some(kf_f)) = (missing_frame, self.last_keyframe_frame)
            && wrapped_frame_leq(req_f, kf_f)
        {
            self.idr_requests_suppressed = self.idr_requests_suppressed.saturating_add(1);
            return false;
        }
        if self
            .last_request_ns
            .is_some_and(|at| now_ns.saturating_sub(at) < self.cooldown_ns)
            || self
                .last_keyframe_sent_ns
                .is_some_and(|at| now_ns.saturating_sub(at) < self.cooldown_ns)
        {
            self.idr_requests_suppressed = self.idr_requests_suppressed.saturating_add(1);
            return false;
        }
        self.pending_recovery = true;
        self.last_request_ns = Some(now_ns);
        self.idr_requests_issued = self.idr_requests_issued.saturating_add(1);
        true
    }

    /// Clears a pending recovery IDR when a keyframe is already queued for transmission.
    pub fn note_keyframe_queued(&mut self) {
        self.pending_mandatory = false;
        self.pending_recovery = false;
    }

    /// Consumes a queued bus `RequestIdr` pulse if one is pending for the encoder.
    pub fn take_bus_request(&mut self) -> bool {
        let send = self.pending_mandatory || self.pending_recovery;
        self.pending_mandatory = false;
        self.pending_recovery = false;
        send
    }

    /// Notes that a queued frame was dispatched to the headset transport.
    pub fn on_frame_sent(&mut self, now_ns: u64, frame: u32, is_key: bool) {
        if is_key {
            self.pending_mandatory = false;
            self.pending_recovery = false;
            self.last_keyframe_sent_ns = Some(now_ns);
            self.last_keyframe_frame = Some(frame);
        }
    }

    /// Notes that the headset decoded and displayed `frame` (`FrameTiming`).
    pub fn on_frame_confirmed(&mut self, frame: u32) {
        let advance = self
            .confirmed_frame
            .is_none_or(|prev| wrapped_frame_leq(prev, frame));
        if advance {
            self.confirmed_frame = Some(frame);
        }
    }

    /// Total non-suppressed IDR requests scheduled since creation.
    pub const fn idr_requests_issued(&self) -> u64 {
        self.idr_requests_issued
    }

    /// Total duplicate/cooldown IDR requests suppressed since creation.
    pub const fn idr_requests_suppressed(&self) -> u64 {
        self.idr_requests_suppressed
    }
}

struct QueuedEye<T> {
    is_key: bool,
    payload: T,
}

/// Bounded eye-frame buffer that preserves GOP continuity under bursts without IDR storms.
///
/// When full, stale frames preceding a queued or incoming keyframe are evicted with zero IDR
/// recovery cost. If evicting an unreferenced P-frame is unavoidable, recovery requests pass
/// through [`IdrGate`] to keep IDR cadence strictly bounded.
pub struct EyeFrameQueue<T> {
    cap: usize,
    items: VecDeque<QueuedEye<T>>,
    queued_keys: usize,
    overflows: u64,
    coalesced_with_keyframe: u64,
}

impl<T> EyeFrameQueue<T> {
    /// Creates a bounded eye-frame queue with capacity `cap.max(1)`.
    pub const fn new(cap: usize) -> Self {
        Self {
            cap: if cap == 0 { 1 } else { cap },
            items: VecDeque::new(),
            queued_keys: 0,
            overflows: 0,
            coalesced_with_keyframe: 0,
        }
    }

    /// Creates a bounded eye-frame queue with its internal ring pre-allocated to `cap.max(1)`
    /// so subsequent 120 Hz pushes perform zero heap allocations.
    pub fn with_preallocated_capacity(cap: usize) -> Self {
        let cap = cap.max(1);
        Self {
            cap,
            items: VecDeque::with_capacity(cap),
            queued_keys: 0,
            overflows: 0,
            coalesced_with_keyframe: 0,
        }
    }

    /// Pre-reserves storage for up to `cap` queued eye frames to prevent hot-path reallocations.
    pub fn reserve(&mut self) {
        self.items
            .reserve(self.cap.saturating_sub(self.items.len()));
    }

    /// Clears all queued frames without altering overflow counters.
    pub fn clear(&mut self) {
        self.items.clear();
        self.queued_keys = 0;
    }

    /// Returns the number of currently buffered frames.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` when no frames are waiting.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Pops the oldest queued frame in FIFO order without allocating.
    pub fn pop_front(&mut self) -> Option<T> {
        let entry = self.items.pop_front()?;
        if entry.is_key {
            self.queued_keys = self.queued_keys.saturating_sub(1);
        }
        Some(entry.payload)
    }

    /// Enqueues an encoded eye frame. Returns `true` when an overflow forced a recovery IDR.
    pub fn push(&mut self, is_key: bool, payload: T, now_ns: u64, gate: &mut IdrGate) -> bool {
        let mut forced_recovery = false;
        if is_key {
            gate.note_keyframe_queued();
            if self.items.len() >= self.cap {
                self.items.clear();
                self.queued_keys = 0;
                self.overflows = self.overflows.saturating_add(1);
                self.coalesced_with_keyframe = self.coalesced_with_keyframe.saturating_add(1);
            }
            self.queued_keys += 1;
        } else if self.items.len() >= self.cap {
            self.overflows = self.overflows.saturating_add(1);
            let front_is_key = self.items.front().is_some_and(|item| item.is_key);
            let has_later_key = self.queued_keys > usize::from(front_is_key);
            if has_later_key
                && let Some(key_idx) = self
                    .items
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find(|(_, item)| item.is_key)
                    .map(|(idx, _)| idx)
            {
                if front_is_key {
                    self.queued_keys = self.queued_keys.saturating_sub(1);
                }
                self.items.drain(..key_idx);
                gate.note_keyframe_queued();
                self.coalesced_with_keyframe = self.coalesced_with_keyframe.saturating_add(1);
            } else {
                if let Some(evicted) = self.items.pop_front()
                    && evicted.is_key
                {
                    self.queued_keys = self.queued_keys.saturating_sub(1);
                }
                forced_recovery = gate.request_recovery(now_ns, None);
            }
        }
        self.items.push_back(QueuedEye { is_key, payload });
        forced_recovery
    }

    /// Drains all queued frames in FIFO order.
    pub fn drain(&mut self) -> impl Iterator<Item = T> + '_ {
        self.queued_keys = 0;
        self.items.drain(..).map(|entry| entry.payload)
    }

    /// Total frames dropped or superseded at capacity.
    pub const fn overflows(&self) -> u64 {
        self.overflows
    }

    /// Overflows resolved cleanly by an incoming or queued keyframe without issuing a new IDR.
    pub const fn coalesced_with_keyframe(&self) -> u64 {
        self.coalesced_with_keyframe
    }
}

/// Rolling 32-frame headset presentation timing statistics derived from `FrameTiming` datagrams.
#[derive(Clone, Debug)]
pub struct FrameTimingStats {
    decode_us: [u32; TIMING_WINDOW],
    pose_to_decode_us: [u32; TIMING_WINDOW],
    pose_to_display_us: [u32; TIMING_WINDOW],
    sum_decode_us: u64,
    sum_pose_to_decode_us: u64,
    sum_pose_to_display_us: u64,
    write_idx: usize,
    filled: usize,
    samples: u64,
    last_decode_us: u32,
    last_pose_to_decode_us: u32,
    last_pose_to_display_us: u32,
    min_pose_to_display_us: u32,
    max_pose_to_display_us: u32,
}

impl Default for FrameTimingStats {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameTimingStats {
    /// Creates an empty rolling timing accumulator.
    pub const fn new() -> Self {
        Self {
            decode_us: [0; TIMING_WINDOW],
            pose_to_decode_us: [0; TIMING_WINDOW],
            pose_to_display_us: [0; TIMING_WINDOW],
            sum_decode_us: 0,
            sum_pose_to_decode_us: 0,
            sum_pose_to_display_us: 0,
            write_idx: 0,
            filled: 0,
            samples: 0,
            last_decode_us: 0,
            last_pose_to_decode_us: 0,
            last_pose_to_display_us: 0,
            min_pose_to_display_us: u32::MAX,
            max_pose_to_display_us: 0,
        }
    }

    /// Clears all collected timing samples (for example on game start/stop or disconnect).
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Records one headset `FrameTiming` sample in nanoseconds on the headset's clock.
    ///
    /// Enforces monotonic headset-clock ordering (`tracking_sample <= received <= decode_end <=
    /// display_time`) and rejects missing timestamps or >500 ms outliers.
    pub fn record(
        &mut self,
        received_ns: u64,
        decode_end_ns: u64,
        display_time_ns: u64,
        tracking_sample_ns: u64,
    ) {
        if tracking_sample_ns == 0
            || received_ns < tracking_sample_ns
            || decode_end_ns < received_ns
            || display_time_ns < decode_end_ns
        {
            return;
        }
        let pose_to_display_ns = display_time_ns - tracking_sample_ns;
        if pose_to_display_ns > MAX_TIMING_POSE_TO_DISPLAY_NS {
            return;
        }
        let decode_us = ((decode_end_ns - received_ns) / 1000) as u32;
        let pose_to_decode_us = ((decode_end_ns - tracking_sample_ns) / 1000) as u32;
        let pose_to_display_us = (pose_to_display_ns / 1000) as u32;

        let idx = self.write_idx;
        if self.filled == TIMING_WINDOW {
            self.sum_decode_us -= u64::from(self.decode_us[idx]);
            self.sum_pose_to_decode_us -= u64::from(self.pose_to_decode_us[idx]);
            self.sum_pose_to_display_us -= u64::from(self.pose_to_display_us[idx]);
        } else {
            self.filled += 1;
        }
        self.decode_us[idx] = decode_us;
        self.pose_to_decode_us[idx] = pose_to_decode_us;
        self.pose_to_display_us[idx] = pose_to_display_us;
        self.sum_decode_us += u64::from(decode_us);
        self.sum_pose_to_decode_us += u64::from(pose_to_decode_us);
        self.sum_pose_to_display_us += u64::from(pose_to_display_us);
        self.write_idx = (idx + 1) & (TIMING_WINDOW - 1);
        self.samples = self.samples.saturating_add(1);
        self.last_decode_us = decode_us;
        self.last_pose_to_decode_us = pose_to_decode_us;
        self.last_pose_to_display_us = pose_to_display_us;
        if pose_to_display_us < self.min_pose_to_display_us {
            self.min_pose_to_display_us = pose_to_display_us;
        }
        if pose_to_display_us > self.max_pose_to_display_us {
            self.max_pose_to_display_us = pose_to_display_us;
        }
    }

    /// Total accepted timing samples since the last reset.
    pub const fn samples(&self) -> u64 {
        self.samples
    }

    /// Rolling mean decode duration in milliseconds (`decode_end - received`).
    #[inline]
    pub fn mean_decode_ms(&self) -> Option<f32> {
        mean_from_sum_ms(self.sum_decode_us, self.filled)
    }

    /// Rolling mean pose-to-decode latency in milliseconds (`decode_end - tracking_sample`).
    #[inline]
    pub fn mean_pose_to_decode_ms(&self) -> Option<f32> {
        mean_from_sum_ms(self.sum_pose_to_decode_us, self.filled)
    }

    /// Rolling mean pose-to-display latency in milliseconds (`display_time - tracking_sample`).
    #[inline]
    pub fn mean_pose_to_display_ms(&self) -> Option<f32> {
        mean_from_sum_ms(self.sum_pose_to_display_us, self.filled)
    }

    /// Most recent pose-to-display latency in milliseconds.
    pub fn last_pose_to_display_ms(&self) -> Option<f32> {
        (self.samples > 0).then_some(self.last_pose_to_display_us as f32 / 1000.0)
    }

    /// Minimum observed pose-to-display latency in milliseconds since reset.
    pub fn min_pose_to_display_ms(&self) -> Option<f32> {
        (self.samples > 0).then_some(self.min_pose_to_display_us as f32 / 1000.0)
    }

    /// Maximum observed pose-to-display latency in milliseconds since reset.
    pub fn max_pose_to_display_ms(&self) -> Option<f32> {
        (self.samples > 0).then_some(self.max_pose_to_display_us as f32 / 1000.0)
    }
}

#[inline]
fn mean_from_sum_ms(sum_us: u64, count: usize) -> Option<f32> {
    if count == 0 {
        return None;
    }
    Some((sum_us as f64 / count as f64 / 1000.0) as f32)
}

/// Measures the exact gap between a tracking sample's `display_time` and when the VR game frame
/// rendered from that sample appeared on the headset display, on the headset's own clock.
#[derive(Clone, Debug)]
pub struct GameHorizon {
    sample_ids: [u64; SAMPLE_MAP_CAP],
    sample_dts: [u64; SAMPLE_MAP_CAP],
    sample_write: usize,
    sample_filled: usize,
    in_flight_ids: [u64; IN_FLIGHT_CAP],
    in_flight_dts: [u64; IN_FLIGHT_CAP],
    in_flight_head: usize,
    in_flight_len: usize,
    samples_ns: [u64; HORIZON_WINDOW],
    sorted_ns: [u64; HORIZON_WINDOW],
    samples_write: usize,
    samples_len: usize,
}

impl Default for GameHorizon {
    fn default() -> Self {
        Self::new()
    }
}

impl GameHorizon {
    /// Creates an empty game-horizon estimator.
    pub const fn new() -> Self {
        Self {
            sample_ids: [0; SAMPLE_MAP_CAP],
            sample_dts: [0; SAMPLE_MAP_CAP],
            sample_write: 0,
            sample_filled: 0,
            in_flight_ids: [0; IN_FLIGHT_CAP],
            in_flight_dts: [0; IN_FLIGHT_CAP],
            in_flight_head: 0,
            in_flight_len: 0,
            samples_ns: [0; HORIZON_WINDOW],
            sorted_ns: [0; HORIZON_WINDOW],
            samples_write: 0,
            samples_len: 0,
        }
    }

    /// Records the headset-clock `display_time` associated with an incoming tracking `sample_time`.
    pub fn note_tracking_sample(&mut self, sample_time: u64, display_time: u64) {
        if sample_time == 0 || display_time == 0 {
            return;
        }
        self.sample_ids[self.sample_write] = sample_time;
        self.sample_dts[self.sample_write] = display_time;
        self.sample_write = (self.sample_write + 1) & (SAMPLE_MAP_CAP - 1);
        if self.sample_filled < SAMPLE_MAP_CAP {
            self.sample_filled += 1;
        }
    }

    /// Notes an eye frame sent for `sample_id` by looking up its recorded `display_time`.
    pub fn note_eye_frame_sent(&mut self, sample_id: u64) {
        if sample_id == 0 || self.sample_filled == 0 {
            return;
        }
        // Most sent frames match one of the most recently recorded tracking samples, so scanning
        // backward from `sample_write - 1` hits in 1-3 steps on the hot L1 cache line.
        let mut idx = self.sample_write;
        for _ in 0..self.sample_filled {
            idx = idx.wrapping_sub(1) & (SAMPLE_MAP_CAP - 1);
            if self.sample_ids[idx] == sample_id {
                let dt = self.sample_dts[idx];
                if dt != 0 {
                    self.note_sent(sample_id, dt);
                }
                return;
            }
        }
    }

    /// Notes an eye frame sent for `sample_id` whose raw poses were valid at `sample_display_time`.
    pub fn note_sent(&mut self, sample_id: u64, sample_display_time: u64) {
        if sample_id == 0 || sample_display_time == 0 {
            return;
        }
        if self.in_flight_len == IN_FLIGHT_CAP {
            self.in_flight_head = (self.in_flight_head + 1) & (IN_FLIGHT_CAP - 1);
            self.in_flight_len -= 1;
        }
        let tail = (self.in_flight_head + self.in_flight_len) & (IN_FLIGHT_CAP - 1);
        self.in_flight_ids[tail] = sample_id;
        self.in_flight_dts[tail] = sample_display_time;
        self.in_flight_len += 1;
    }

    /// Notes that the headset displayed the frame tagged with `sample_id` at `shown_display_time`.
    pub fn on_frame_shown(&mut self, sample_id: u64, shown_display_time: u64) {
        if sample_id == 0 || self.in_flight_len == 0 {
            return;
        }
        let mut matched_offset = None;
        let mut sample_display_time = 0u64;
        for offset in 0..self.in_flight_len {
            let idx = (self.in_flight_head + offset) & (IN_FLIGHT_CAP - 1);
            if self.in_flight_ids[idx] == sample_id {
                matched_offset = Some(offset);
                sample_display_time = self.in_flight_dts[idx];
                break;
            }
        }
        let Some(offset) = matched_offset else {
            return;
        };
        let advance = offset + 1;
        self.in_flight_head = (self.in_flight_head + advance) & (IN_FLIGHT_CAP - 1);
        self.in_flight_len -= advance;
        if shown_display_time < sample_display_time {
            return;
        }
        let horizon = shown_display_time - sample_display_time;
        if horizon > MAX_MEASURED_HORIZON_NS {
            return;
        }
        let write = self.samples_write;
        if self.samples_len < HORIZON_WINDOW {
            let n = self.samples_len;
            self.samples_ns[write] = horizon;
            let ins = self.sorted_ns[..n].partition_point(|&v| v < horizon);
            if ins < n {
                self.sorted_ns.copy_within(ins..n, ins + 1);
            }
            self.sorted_ns[ins] = horizon;
            self.samples_len = n + 1;
        } else {
            let old = self.samples_ns[write];
            self.samples_ns[write] = horizon;
            if old != horizon {
                let old_pos = self.sorted_ns.partition_point(|&v| v < old);
                if horizon > old {
                    let new_pos =
                        self.sorted_ns[old_pos + 1..].partition_point(|&v| v < horizon) + old_pos;
                    if new_pos > old_pos {
                        self.sorted_ns.copy_within(old_pos + 1..=new_pos, old_pos);
                    }
                    self.sorted_ns[new_pos] = horizon;
                } else {
                    let new_pos = self.sorted_ns[..old_pos].partition_point(|&v| v < horizon);
                    if new_pos < old_pos {
                        self.sorted_ns.copy_within(new_pos..old_pos, new_pos + 1);
                    }
                    self.sorted_ns[new_pos] = horizon;
                }
            }
        }
        self.samples_write = (write + 1) & (HORIZON_WINDOW - 1);
    }

    /// Clears pending mappings and measured horizons (on game attach/detach or disconnect).
    pub fn clear(&mut self) {
        self.in_flight_head = 0;
        self.in_flight_len = 0;
        self.samples_write = 0;
        self.samples_len = 0;
    }

    /// Clears learned horizon samples while keeping in-flight mappings intact (on refresh switch).
    pub fn reset_samples(&mut self) {
        self.samples_write = 0;
        self.samples_len = 0;
    }

    /// Returns the median measured game horizon in seconds, or `None` before any frame reports back.
    #[inline]
    pub fn median_seconds(&self) -> Option<f32> {
        if self.samples_len == 0 {
            return None;
        }
        Some((self.sorted_ns[self.samples_len / 2] as f64 / 1e9) as f32)
    }
}

/// Wire-agnostic 6-DoF rigid-body pose plus linear and angular velocities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionPose {
    /// Unit quaternion `[x, y, z, w]`.
    pub orientation: [f32; 4],
    /// Position `[x, y, z]` in meters.
    pub position: [f32; 3],
    /// Linear velocity `[vx, vy, vz]` in m/s.
    pub linear_velocity: [f32; 3],
    /// Angular velocity `[wx, wy, wz]` in rad/s.
    pub angular_velocity: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct Vec3 {
    x: f32,
    y: f32,
    z: f32,
}

impl Vec3 {
    const fn from_arr(a: [f32; 3]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
        }
    }

    const fn to_arr(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
        }
    }

    fn scale(self, s: f32) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
            z: self.z * s,
        }
    }

    fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    fn cross(self, rhs: Self) -> Self {
        Self {
            x: self.y * rhs.z - self.z * rhs.y,
            y: self.z * rhs.x - self.x * rhs.z,
            z: self.x * rhs.y - self.y * rhs.x,
        }
    }

    fn length_squared(self) -> f32 {
        self.dot(self)
    }

    fn length(self) -> f32 {
        libm::sqrtf(self.length_squared())
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        self.add(other.sub(self).scale(t))
    }
}

#[derive(Clone, Copy, Debug)]
struct Quat {
    x: f32,
    y: f32,
    z: f32,
    w: f32,
}

impl Quat {
    const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    const fn from_arr(a: [f32; 4]) -> Self {
        Self {
            x: a[0],
            y: a[1],
            z: a[2],
            w: a[3],
        }
    }

    const fn to_arr(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    fn normalize(self) -> Self {
        let len_sq = self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w;
        if len_sq <= 1e-12 || !len_sq.is_finite() {
            return Self::IDENTITY;
        }
        let inv = 1.0 / libm::sqrtf(len_sq);
        Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        }
    }

    fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let half = 0.5 * angle;
        let s = libm::sinf(half);
        let c = libm::cosf(half);
        Self {
            x: axis.x * s,
            y: axis.y * s,
            z: axis.z * s,
            w: c,
        }
    }

    fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Vec3 {
            x: self.x,
            y: self.y,
            z: self.z,
        };
        let t = qv.cross(v).scale(2.0);
        v.add(t.scale(self.w)).add(qv.cross(t))
    }
}

fn motion_is_finite(m: &MotionPose) -> bool {
    Quat::from_arr(m.orientation).is_finite()
        && Vec3::from_arr(m.position).is_finite()
        && Vec3::from_arr(m.linear_velocity).is_finite()
        && Vec3::from_arr(m.angular_velocity).is_finite()
}

#[derive(Clone, Copy, Debug)]
struct HandHistory {
    display_time: u64,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
    linear_accel: Option<Vec3>,
    angular_accel: Option<Vec3>,
    last_gap_ns: u64,
    last_alpha: f32,
}

#[derive(Clone, Copy, Debug)]
struct HandAccel {
    raw_lin: Vec3,
    raw_ang: Vec3,
    smooth_lin: Vec3,
    smooth_ang: Vec3,
}

/// Predicts head and controller poses forward across measured game render-to-display latency.
#[derive(Clone, Debug, Default)]
pub struct GamePredictor {
    hands: [Option<HandHistory>; 2],
}

impl GamePredictor {
    /// Creates a fresh predictor with cleared controller velocity history.
    pub const fn new() -> Self {
        Self { hands: [None, None] }
    }

    /// Clears controller velocity history (on disconnect, pause, focus loss, or game switch).
    pub fn reset(&mut self) {
        self.hands = [None, None];
    }

    /// Clears one controller's velocity history when that controller stops tracking.
    pub fn reset_hand(&mut self, hand: usize) {
        if let Some(slot) = self.hands.get_mut(hand) {
            *slot = None;
        }
    }

    /// Predicts the head pose forward by `horizon_s` seconds, clamped to [`HEAD_MAX_HORIZON_S`].
    pub fn predict_head(head: &MotionPose, horizon_s: f32) -> MotionPose {
        if !motion_is_finite(head) || !horizon_s.is_finite() {
            return *head;
        }
        let dt = horizon_s.clamp(0.0, HEAD_MAX_HORIZON_S);
        if dt <= 0.0 {
            return *head;
        }
        let (orientation, position) = extrapolate_pose(
            Quat::from_arr(head.orientation).normalize(),
            Vec3::from_arr(head.position),
            Vec3::from_arr(head.linear_velocity),
            Vec3::from_arr(head.angular_velocity),
            dt,
            dt,
        );
        MotionPose {
            orientation: orientation.to_arr(),
            position: position.to_arr(),
            ..*head
        }
    }

    /// Predicts a controller's grip pose and optional aim pose forward by `horizon_s` seconds,
    /// damped against braking and reversals so fast swings do not overshoot while keeping aim
    /// rigidly attached to grip.
    pub fn predict_controller(
        &mut self,
        hand: usize,
        display_time: u64,
        grip: &MotionPose,
        aim: Option<&MotionPose>,
        horizon_s: f32,
    ) -> (MotionPose, Option<MotionPose>) {
        if !motion_is_finite(grip) || !horizon_s.is_finite() {
            self.reset_hand(hand);
            return (*grip, aim.copied());
        }
        let dt = horizon_s.clamp(0.0, CONTROLLER_MAX_HORIZON_S);
        let accel = self.update_hand(hand, display_time, grip);
        if dt <= 0.0 {
            return (*grip, aim.copied());
        }
        let grip_q = Quat::from_arr(grip.orientation).normalize();
        let grip_p = Vec3::from_arr(grip.position);
        let (pred_q, pred_p) = extrapolate_controller(
            grip_q,
            grip_p,
            Vec3::from_arr(grip.linear_velocity),
            Vec3::from_arr(grip.angular_velocity),
            accel,
            dt,
        );
        let grip_out = MotionPose {
            orientation: pred_q.to_arr(),
            position: pred_p.to_arr(),
            ..*grip
        };
        let aim_out = aim.map(|aim| {
            if !motion_is_finite(aim) {
                return *aim;
            }
            let inv_grip = grip_q.conjugate();
            let aim_q = Quat::from_arr(aim.orientation).normalize();
            let aim_p = Vec3::from_arr(aim.position);
            let rel_q = inv_grip.mul(aim_q);
            let rel_p = inv_grip.rotate(aim_p.sub(grip_p));
            MotionPose {
                orientation: pred_q.mul(rel_q).normalize().to_arr(),
                position: pred_p.add(pred_q.rotate(rel_p)).to_arr(),
                ..*aim
            }
        });
        (grip_out, aim_out)
    }

    fn update_hand(
        &mut self,
        hand: usize,
        display_time: u64,
        grip: &MotionPose,
    ) -> Option<HandAccel> {
        let slot = self.hands.get_mut(hand)?;
        let lin_v = Vec3::from_arr(grip.linear_velocity);
        let ang_v = Vec3::from_arr(grip.angular_velocity);
        let Some(prev) = *slot else {
            *slot = Some(HandHistory {
                display_time,
                linear_velocity: lin_v,
                angular_velocity: ang_v,
                linear_accel: None,
                angular_accel: None,
                last_gap_ns: 0,
                last_alpha: 0.0,
            });
            return None;
        };
        if display_time <= prev.display_time {
            return None;
        }
        let gap_ns = display_time - prev.display_time;
        let gap_s = gap_ns as f64 / 1e9;
        if !(f64::from(MIN_SAMPLE_GAP_S)..=f64::from(MAX_SAMPLE_GAP_S)).contains(&gap_s) {
            *slot = Some(HandHistory {
                display_time,
                linear_velocity: lin_v,
                angular_velocity: ang_v,
                linear_accel: None,
                angular_accel: None,
                last_gap_ns: 0,
                last_alpha: 0.0,
            });
            return None;
        }
        let gap = gap_s as f32;
        let inv_gap = 1.0 / gap;
        let raw_lin = lin_v.sub(prev.linear_velocity).scale(inv_gap);
        let raw_ang = ang_v.sub(prev.angular_velocity).scale(inv_gap);
        let alpha = if gap_ns == prev.last_gap_ns {
            prev.last_alpha
        } else {
            1.0 - libm::expf(-gap / ACCEL_TAU_S)
        };
        let smooth_lin = prev
            .linear_accel
            .map_or(raw_lin, |a| a.lerp(raw_lin, alpha));
        let smooth_ang = prev
            .angular_accel
            .map_or(raw_ang, |a| a.lerp(raw_ang, alpha));
        *slot = Some(HandHistory {
            display_time,
            linear_velocity: lin_v,
            angular_velocity: ang_v,
            linear_accel: Some(smooth_lin),
            angular_accel: Some(smooth_ang),
            last_gap_ns: gap_ns,
            last_alpha: alpha,
        });
        Some(HandAccel {
            raw_lin,
            raw_ang,
            smooth_lin,
            smooth_ang,
        })
    }
}

fn damped_horizon_with_speed(
    dt: f32,
    v: Vec3,
    speed: f32,
    raw_a: Vec3,
    smooth_a: Vec3,
    min_speed: f32,
) -> f32 {
    if dt <= 0.0 || speed < min_speed {
        return dt.max(0.0);
    }
    let decel = (-raw_a.dot(v) / speed).max(-smooth_a.dot(v) / speed);
    if decel <= 0.0 {
        return dt;
    }
    let t_stop = speed / decel;
    let t = dt.min(t_stop);
    t * (1.0 - 0.5 * t / t_stop)
}

fn curved_displacement_with_speeds(
    linear: Vec3,
    lin_speed: f32,
    angular: Vec3,
    omega: f32,
    smooth_lin: Vec3,
    t: f32,
) -> Vec3 {
    if omega <= MIN_ANGULAR_SPEED || lin_speed <= MIN_LINEAR_SPEED {
        return linear.scale(t);
    }
    let centripetal = angular.cross(linear);
    let cent_sq = centripetal.length_squared();
    if cent_sq <= 1e-4 {
        return linear.scale(t);
    }
    let blend = (smooth_lin.dot(centripetal) / cent_sq).clamp(0.0, 1.0);
    let rate = omega * blend;
    let theta = rate * t;
    if theta <= 1e-5 {
        return linear.scale(t);
    }
    let axis = angular.scale(1.0 / omega);
    let parallel = axis.scale(axis.dot(linear));
    let perp = linear.sub(parallel);
    parallel
        .scale(t)
        .add(perp.scale(libm::sinf(theta) / rate))
        .add(axis.cross(perp).scale((1.0 - libm::cosf(theta)) / rate))
}

fn extrapolate_controller(
    q: Quat,
    p: Vec3,
    linear: Vec3,
    angular: Vec3,
    accel: Option<HandAccel>,
    dt: f32,
) -> (Quat, Vec3) {
    let Some(a) = accel else {
        return extrapolate_pose(q, p, linear, angular, dt, dt);
    };
    let lin_speed = linear.length();
    let ang_speed = angular.length();

    let t_lin = damped_horizon_with_speed(
        dt,
        linear,
        lin_speed,
        a.raw_lin,
        a.smooth_lin,
        MIN_LINEAR_SPEED,
    );
    let mut disp =
        curved_displacement_with_speeds(linear, lin_speed, angular, ang_speed, a.smooth_lin, t_lin);
    let lin_accel_sq = a.smooth_lin.length_squared();
    if lin_accel_sq > LIN_ACCEL_DEADBAND * LIN_ACCEL_DEADBAND {
        let lin_len = libm::sqrtf(lin_accel_sq);
        let lin_scale = (lin_len - LIN_ACCEL_DEADBAND) / lin_len;
        if lin_scale > 0.0 {
            let half_dt2 = 0.5 * dt * dt * lin_scale * LIN_ACCEL_GAIN;
            if lin_speed >= MIN_LINEAR_SPEED {
                let along = a.smooth_lin.dot(linear) / lin_speed;
                if along > 0.0 && a.raw_lin.dot(linear) >= 0.0 {
                    disp = disp.add(
                        linear.scale((along * half_dt2).min(MAX_LIN_ACCEL_STEP_M) / lin_speed),
                    );
                }
            } else {
                disp = disp.add(
                    a.smooth_lin
                        .scale((lin_len * half_dt2).min(MAX_LIN_REST_STEP_M) / lin_len),
                );
            }
        }
    }

    let t_rot = damped_horizon_with_speed(
        dt,
        angular,
        ang_speed,
        a.raw_ang,
        a.smooth_ang,
        MIN_ANGULAR_SPEED,
    );
    let mut rot = angular.scale(t_rot);
    let ang_accel_sq = a.smooth_ang.length_squared();
    if ang_accel_sq > ANG_ACCEL_DEADBAND * ANG_ACCEL_DEADBAND {
        let ang_len = libm::sqrtf(ang_accel_sq);
        let ang_scale = (ang_len - ANG_ACCEL_DEADBAND) / ang_len;
        if ang_scale > 0.0 {
            let non_braking = if ang_speed >= MIN_ANGULAR_SPEED {
                let axis = angular.scale(1.0 / ang_speed);
                let along = a.smooth_ang.dot(axis);
                let perp = a.smooth_ang.sub(axis.scale(along));
                let fwd = if a.raw_ang.dot(axis) >= 0.0 {
                    along.max(0.0)
                } else {
                    0.0
                };
                axis.scale(fwd).add(perp)
            } else {
                a.smooth_ang
            };
            let mut step = non_braking.scale(0.5 * dt * dt * ang_scale * ANG_ACCEL_GAIN);
            let step_len_sq = step.length_squared();
            if step_len_sq > MAX_ANG_ACCEL_STEP_RAD * MAX_ANG_ACCEL_STEP_RAD {
                let step_len = libm::sqrtf(step_len_sq);
                if step_len > MAX_ANG_ACCEL_STEP_RAD {
                    step = step.scale(MAX_ANG_ACCEL_STEP_RAD / step_len);
                }
            }
            rot = rot.add(step);
        }
    }

    let orientation = rotate_by_rotvec(q, rot);
    (orientation, p.add(disp))
}

fn rotate_by_rotvec(q: Quat, rot: Vec3) -> Quat {
    let angle_sq = rot.length_squared();
    if angle_sq < 0.99e-18 {
        return q;
    }
    let angle = libm::sqrtf(angle_sq);
    if angle < 1e-9 {
        q
    } else {
        Quat::from_axis_angle(rot.scale(1.0 / angle), angle)
            .mul(q)
            .normalize()
    }
}

fn extrapolate_pose(
    q: Quat,
    p: Vec3,
    linear: Vec3,
    angular: Vec3,
    t_lin: f32,
    t_rot: f32,
) -> (Quat, Vec3) {
    let position = p.add(linear.scale(t_lin));
    let rot = angular.scale(t_rot);
    let orientation = rotate_by_rotvec(q, rot);
    (orientation, position)
}
