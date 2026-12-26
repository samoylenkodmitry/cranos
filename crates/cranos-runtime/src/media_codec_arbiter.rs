//! Hardware video codec engine (NVENC/NVDEC) session & pixel-rate arbiter,
//! 120 Hz VR encode reservation, and architecture-aware fallback policy (`#279`, `#274`, `#1`).

#![forbid(unsafe_code)]

use core::fmt;

use crate::block_volume::crc32_ieee;

/// Magic header for CRC32-authenticated media codec arbiter policy records (`CRNMCD01`).
pub const MEDIA_CODEC_MAGIC: [u8; 8] = *b"CRNMCD01";

/// Binary codec version for `CRNMCD01` records.
pub const MEDIA_CODEC_VERSION: u16 = 1;

/// Exact byte length of an encoded `CRNMCD01` policy record.
pub const ENCODED_POLICY_BYTES: usize = 24;

/// Maximum simultaneous hardware codec sessions tracked in fixed inline storage.
pub const MAX_CODEC_SESSIONS: usize = 32;

/// Minimum supported video dimension (width or height) in pixels.
pub const MIN_VIDEO_DIM: u32 = 64;

/// Maximum supported video dimension (width or height) in pixels (8K).
pub const MAX_VIDEO_DIM: u32 = 8192;

/// Maximum supported frame rate in frames per second.
pub const MAX_VIDEO_FPS: u16 = 240;

const CODEC_BIT_H264: u8 = 1 << 0;
const CODEC_BIT_HEVC: u8 = 1 << 1;
const CODEC_BIT_VP9: u8 = 1 << 2;
const CODEC_BIT_AV1: u8 = 1 << 3;

const FLAG_PREFER_HEVC: u8 = 1 << 0;
const FLAG_ALLOW_SW_FALLBACK: u8 = 1 << 1;

/// Unique identifier for an active hardware media codec session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodecSessionId(pub u32);

/// Unique identifier for the container or host subsystem owning a media session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerId(pub u32);

/// Video compression format requested for hardware encode or decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VideoCodec {
    /// H.264 / AVC.
    H264,
    /// H.265 / HEVC.
    Hevc,
    /// VP9.
    Vp9,
    /// AV1.
    Av1,
}

impl VideoCodec {
    /// Stable lowercase identifier for diagnostics and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Vp9 => "vp9",
            Self::Av1 => "av1",
        }
    }

    const fn bit(self) -> u8 {
        match self {
            Self::H264 => CODEC_BIT_H264,
            Self::Hevc => CODEC_BIT_HEVC,
            Self::Vp9 => CODEC_BIT_VP9,
            Self::Av1 => CODEC_BIT_AV1,
        }
    }
}

/// Hardware media engine direction (`NVENC` encode vs `NVDEC` decode).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EngineDirection {
    /// Hardware video encode (`NVENC`).
    Encode,
    /// Hardware video decode (`NVDEC`).
    Decode,
}

impl EngineDirection {
    /// Stable lowercase identifier for diagnostics and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Decode => "decode",
        }
    }
}

/// GPU microarchitecture generation defining hardware codec silicon capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaSiliconArch {
    /// NVIDIA Turing (`sm_75`, e.g. RTX 2070): H.264/HEVC enc, H.264/HEVC/VP9 dec, no AV1.
    TuringSm75,
    /// NVIDIA Ampere (`sm_86`, e.g. RTX 30 series): adds hardware AV1 decode.
    AmpereSm86,
    /// NVIDIA Ada Lovelace (`sm_89`, e.g. RTX 40 series): adds dual NVENC and hardware AV1 encode/decode.
    AdaSm89,
    /// No hardware NVENC/NVDEC silicon available; all streams use software fallback.
    SoftwareOnly,
}

impl MediaSiliconArch {
    /// Stable lowercase identifier for diagnostics and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TuringSm75 => "turing_sm75",
            Self::AmpereSm86 => "ampere_sm86",
            Self::AdaSm89 => "ada_sm89",
            Self::SoftwareOnly => "software_only",
        }
    }
}

/// Per-architecture hardware NVENC/NVDEC capability profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSiliconProfile {
    /// GPU architecture generation.
    pub arch: MediaSiliconArch,
    /// Maximum simultaneous NVENC encode sessions.
    pub max_nvenc_sessions: u8,
    /// Maximum simultaneous NVDEC decode sessions.
    pub max_nvdec_sessions: u8,
    /// Maximum aggregate NVENC pixel rate in megapixels/second (MP/s).
    pub max_enc_mpps: u32,
    /// Maximum aggregate NVDEC pixel rate in megapixels/second (MP/s).
    pub max_dec_mpps: u32,
    /// Bitmask of supported hardware encode codecs.
    pub encode_codecs_mask: u8,
    /// Bitmask of supported hardware decode codecs.
    pub decode_codecs_mask: u8,
}

impl MediaSiliconProfile {
    /// Turing (`sm_75`) silicon capability profile (RTX 2070 class).
    pub const fn turing_sm75() -> Self {
        Self {
            arch: MediaSiliconArch::TuringSm75,
            max_nvenc_sessions: 5,
            max_nvdec_sessions: 8,
            max_enc_mpps: 960,
            max_dec_mpps: 1400,
            encode_codecs_mask: CODEC_BIT_H264 | CODEC_BIT_HEVC,
            decode_codecs_mask: CODEC_BIT_H264 | CODEC_BIT_HEVC | CODEC_BIT_VP9,
        }
    }

    /// Ampere (`sm_86`) silicon capability profile (adds hardware AV1 decode).
    pub const fn ampere_sm86() -> Self {
        Self {
            arch: MediaSiliconArch::AmpereSm86,
            max_nvenc_sessions: 8,
            max_nvdec_sessions: 12,
            max_enc_mpps: 1440,
            max_dec_mpps: 2000,
            encode_codecs_mask: CODEC_BIT_H264 | CODEC_BIT_HEVC,
            decode_codecs_mask: CODEC_BIT_H264 | CODEC_BIT_HEVC | CODEC_BIT_VP9 | CODEC_BIT_AV1,
        }
    }

    /// Ada Lovelace (`sm_89`) silicon capability profile (dual NVENC + AV1 encode/decode).
    pub const fn ada_sm89() -> Self {
        Self {
            arch: MediaSiliconArch::AdaSm89,
            max_nvenc_sessions: 12,
            max_nvdec_sessions: 16,
            max_enc_mpps: 2400,
            max_dec_mpps: 3000,
            encode_codecs_mask: CODEC_BIT_H264 | CODEC_BIT_HEVC | CODEC_BIT_AV1,
            decode_codecs_mask: CODEC_BIT_H264 | CODEC_BIT_HEVC | CODEC_BIT_VP9 | CODEC_BIT_AV1,
        }
    }

    /// Software-only profile with zero hardware NVENC/NVDEC engines.
    pub const fn software_only() -> Self {
        Self {
            arch: MediaSiliconArch::SoftwareOnly,
            max_nvenc_sessions: 0,
            max_nvdec_sessions: 0,
            max_enc_mpps: 0,
            max_dec_mpps: 0,
            encode_codecs_mask: 0,
            decode_codecs_mask: 0,
        }
    }

    /// Returns `true` when silicon natively supports `(codec, direction)`.
    pub const fn supports(&self, codec: VideoCodec, direction: EngineDirection) -> bool {
        let mask = match direction {
            EngineDirection::Encode => self.encode_codecs_mask,
            EngineDirection::Decode => self.decode_codecs_mask,
        };
        (mask & codec.bit()) != 0
    }

    /// Returns the preferred hardware encode codec for low-latency VR streaming on this silicon.
    pub const fn preferred_vr_hardware_codec(&self, prefer_hevc: bool) -> Option<VideoCodec> {
        if prefer_hevc {
            if self.supports(VideoCodec::Hevc, EngineDirection::Encode) {
                return Some(VideoCodec::Hevc);
            }
            if self.supports(VideoCodec::H264, EngineDirection::Encode) {
                return Some(VideoCodec::H264);
            }
        } else {
            if self.supports(VideoCodec::H264, EngineDirection::Encode) {
                return Some(VideoCodec::H264);
            }
            if self.supports(VideoCodec::Hevc, EngineDirection::Encode) {
                return Some(VideoCodec::Hevc);
            }
        }
        if self.supports(VideoCodec::Av1, EngineDirection::Encode) {
            return Some(VideoCodec::Av1);
        }
        None
    }
}

/// Five-priority hardware media workload class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaWorkloadClass {
    /// Real-time 120 Hz CranVR stereo streaming (highest priority, strictly non-preemptible).
    CranVrLiveStream,
    /// Active desktop or VR screen capture recording.
    ActiveCaptureRecording,
    /// Foreground application video playback (e.g. browser or media player).
    ForegroundAppVideo,
    /// Remote KVM desktop streaming.
    RemoteKvmStream,
    /// Background offline video transcode or thumbnail generation (lowest priority).
    BackgroundTranscode,
}

impl MediaWorkloadClass {
    /// Stable lowercase identifier for diagnostics and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CranVrLiveStream => "cranvr_live_stream",
            Self::ActiveCaptureRecording => "active_capture_recording",
            Self::ForegroundAppVideo => "foreground_app_video",
            Self::RemoteKvmStream => "remote_kvm_stream",
            Self::BackgroundTranscode => "background_transcode",
        }
    }

    /// Strict precedence rank (`4` highest -> `0` lowest).
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::CranVrLiveStream => 4,
            Self::ActiveCaptureRecording => 3,
            Self::ForegroundAppVideo => 2,
            Self::RemoteKvmStream => 1,
            Self::BackgroundTranscode => 0,
        }
    }
}

/// Reason a codec request was routed to software fallback instead of hardware silicon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FallbackReason {
    /// GPU silicon lacks hardware support for the requested `(codec, direction)` pair.
    UnsupportedHardwareCodec,
    /// Host runs under `MediaSiliconArch::SoftwareOnly`.
    SoftwareOnlyProfile,
    /// Hardware session or pixel-rate capacity is saturated by equal/higher-priority streams.
    HardwareCapacitySaturated,
    /// GPU temperature reached or exceeded `thermal_throttle_c` for non-VR encode work.
    ThermalThrottleActive,
}

impl FallbackReason {
    /// Stable lowercase identifier for diagnostics and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedHardwareCodec => "unsupported_hardware_codec",
            Self::SoftwareOnlyProfile => "software_only_profile",
            Self::HardwareCapacitySaturated => "hardware_capacity_saturated",
            Self::ThermalThrottleActive => "thermal_throttle_active",
        }
    }
}

/// Fail-closed validation, quota, capacity, and codec errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaArbiterError {
    /// Video width or height was outside `MIN_VIDEO_DIM..=MAX_VIDEO_DIM`.
    InvalidDimensions,
    /// Video FPS or `min_fps` was zero, out of range, or `min_fps > fps`.
    InvalidFps,
    /// Policy parameter was outside safe bounds.
    InvalidPolicyParameter,
    /// Session ID is already active in the arbiter.
    DuplicateSession,
    /// Session ID is not active in the arbiter.
    UnknownSession,
    /// Fixed session table reached `MAX_CODEC_SESSIONS`.
    SessionTableFull,
    /// Container reached `max_sessions_per_container` active hardware sessions.
    ContainerSessionQuotaExceeded,
    /// Hardware capacity was exhausted and `allow_software_fallback` is disabled.
    HardwareCapacityExhausted,
    /// Serialized `CRNMCD01` policy record failed magic, version, reserved, CRC32, or bounds checks.
    CorruptPolicyRecord,
}

impl fmt::Display for MediaArbiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "video dimensions out of supported range"),
            Self::InvalidFps => write!(f, "video frame rate out of supported range"),
            Self::InvalidPolicyParameter => {
                write!(f, "media codec arbiter policy parameter out of bounds")
            }
            Self::DuplicateSession => write!(f, "duplicate media codec session id"),
            Self::UnknownSession => write!(f, "unknown media codec session id"),
            Self::SessionTableFull => write!(f, "media codec session table is full"),
            Self::ContainerSessionQuotaExceeded => {
                write!(f, "container hardware codec session quota exceeded")
            }
            Self::HardwareCapacityExhausted => {
                write!(
                    f,
                    "hardware media engine capacity exhausted with fallback disabled"
                )
            }
            Self::CorruptPolicyRecord => write!(f, "corrupt or tampered CRNMCD01 policy record"),
        }
    }
}

/// Overflow-safe pixel-rate calculation in megapixels/second (`ceil(width * height * fps / 1e6)`).
pub const fn compute_pixel_rate_mpps(
    width: u32,
    height: u32,
    fps: u16,
) -> Result<u32, MediaArbiterError> {
    if width < MIN_VIDEO_DIM
        || width > MAX_VIDEO_DIM
        || height < MIN_VIDEO_DIM
        || height > MAX_VIDEO_DIM
    {
        return Err(MediaArbiterError::InvalidDimensions);
    }
    if fps == 0 || fps > MAX_VIDEO_FPS {
        return Err(MediaArbiterError::InvalidFps);
    }
    let pixels_per_sec = (width as u128) * (height as u128) * (fps as u128);
    let mpps = pixels_per_sec.div_ceil(1_000_000);
    if mpps > u32::MAX as u128 {
        return Err(MediaArbiterError::InvalidDimensions);
    }
    Ok(mpps as u32)
}

/// Persistent media codec reservation, container quota, fallback, and thermal policy (`CRNMCD01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaCodecPolicy {
    /// NVENC headroom in MP/s reserved from background transcodes for low-latency VR startup.
    pub vr_reserved_mpps: u16,
    /// Maximum simultaneous hardware sessions permitted per non-VR container.
    pub max_sessions_per_container: u8,
    /// Prefer HEVC over H.264 when recommending a hardware codec for VR streaming.
    pub prefer_hevc_over_h264: bool,
    /// Allow clean software fallback when silicon lacks a codec or is saturated.
    pub allow_software_fallback: bool,
    /// GPU temperature (°C) above which background/remote encode sessions throttle or yield.
    pub thermal_throttle_c: u8,
}

impl Default for MediaCodecPolicy {
    fn default() -> Self {
        Self {
            vr_reserved_mpps: 300,
            max_sessions_per_container: 4,
            prefer_hevc_over_h264: true,
            allow_software_fallback: true,
            thermal_throttle_c: 86,
        }
    }
}

impl MediaCodecPolicy {
    /// Validates policy bounds fail-closed.
    pub const fn validate(&self) -> Result<(), MediaArbiterError> {
        if self.vr_reserved_mpps > 2000 {
            return Err(MediaArbiterError::InvalidPolicyParameter);
        }
        if self.max_sessions_per_container < 1 || self.max_sessions_per_container > 16 {
            return Err(MediaArbiterError::InvalidPolicyParameter);
        }
        if self.thermal_throttle_c < 65 || self.thermal_throttle_c > 100 {
            return Err(MediaArbiterError::InvalidPolicyParameter);
        }
        Ok(())
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNMCD01` record into `out`
    /// with zero heap allocations.
    #[inline]
    pub fn encode_into(&self, buf: &mut [u8; ENCODED_POLICY_BYTES]) {
        buf.fill(0);
        buf[0..8].copy_from_slice(&MEDIA_CODEC_MAGIC);
        buf[8..10].copy_from_slice(&MEDIA_CODEC_VERSION.to_le_bytes());
        buf[10..12].copy_from_slice(&self.vr_reserved_mpps.to_le_bytes());
        buf[12] = self.max_sessions_per_container;
        let mut flags = 0u8;
        if self.prefer_hevc_over_h264 {
            flags |= FLAG_PREFER_HEVC;
        }
        if self.allow_software_fallback {
            flags |= FLAG_ALLOW_SW_FALLBACK;
        }
        buf[13] = flags;
        buf[14] = self.thermal_throttle_c;
        // bytes 15..20 reserved zero
        let crc = crc32_ieee(&buf[0..20]);
        buf[20..24].copy_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNMCD01` record.
    #[inline]
    pub fn encode(&self) -> [u8; ENCODED_POLICY_BYTES] {
        let mut buf = [0u8; ENCODED_POLICY_BYTES];
        self.encode_into(&mut buf);
        buf
    }

    /// Decodes and authenticates a `CRNMCD01` record, failing closed on any corruption or tamper.
    pub fn decode(bytes: &[u8]) -> Result<Self, MediaArbiterError> {
        if bytes.len() != ENCODED_POLICY_BYTES {
            return Err(MediaArbiterError::CorruptPolicyRecord);
        }
        if bytes[0..8] != MEDIA_CODEC_MAGIC {
            return Err(MediaArbiterError::CorruptPolicyRecord);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != MEDIA_CODEC_VERSION {
            return Err(MediaArbiterError::CorruptPolicyRecord);
        }
        let allowed_flags = FLAG_PREFER_HEVC | FLAG_ALLOW_SW_FALLBACK;
        if (bytes[13] & !allowed_flags) != 0 || bytes[15..20] != [0, 0, 0, 0, 0] {
            return Err(MediaArbiterError::CorruptPolicyRecord);
        }
        let stored_crc = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if crc32_ieee(&bytes[0..20]) != stored_crc {
            return Err(MediaArbiterError::CorruptPolicyRecord);
        }
        let policy = Self {
            vr_reserved_mpps: u16::from_le_bytes([bytes[10], bytes[11]]),
            max_sessions_per_container: bytes[12],
            prefer_hevc_over_h264: (bytes[13] & FLAG_PREFER_HEVC) != 0,
            allow_software_fallback: (bytes[13] & FLAG_ALLOW_SW_FALLBACK) != 0,
            thermal_throttle_c: bytes[14],
        };
        policy
            .validate()
            .map_err(|_| MediaArbiterError::CorruptPolicyRecord)?;
        Ok(policy)
    }

    /// Decodes a `CRNMCD01` record or falls back cleanly to `Self::default()` on corruption.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_default()
    }
}

/// Hardware codec session admission request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodecSessionRequest {
    /// Caller-assigned unique session identifier.
    pub session_id: CodecSessionId,
    /// Owning container or host subsystem identifier.
    pub container_id: ContainerId,
    /// Workload priority class.
    pub class: MediaWorkloadClass,
    /// Hardware engine direction (`Encode` vs `Decode`).
    pub direction: EngineDirection,
    /// Requested compression codec.
    pub codec: VideoCodec,
    /// Frame width in pixels (`MIN_VIDEO_DIM..=MAX_VIDEO_DIM`).
    pub width: u32,
    /// Frame height in pixels (`MIN_VIDEO_DIM..=MAX_VIDEO_DIM`).
    pub height: u32,
    /// Requested frame rate in FPS (`1..=MAX_VIDEO_FPS`).
    pub fps: u16,
    /// Minimum acceptable FPS when throttled under higher-priority or thermal pressure.
    pub min_fps: u16,
}

/// Active hardware codec session grant held inside [`MediaCodecArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodecSessionGrant {
    /// Active session identifier.
    pub session_id: CodecSessionId,
    /// Owning container identifier.
    pub container_id: ContainerId,
    /// Workload priority class.
    pub class: MediaWorkloadClass,
    /// Hardware engine direction.
    pub direction: EngineDirection,
    /// Active codec format.
    pub codec: VideoCodec,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Currently granted FPS (`min_fps..=original_fps`).
    pub active_fps: u16,
    /// Minimum FPS floor for throttling.
    pub min_fps: u16,
    /// Reserved silicon pixel-rate bandwidth in MP/s.
    pub reserved_mpps: u32,
}

/// Rebalancing action emitted when higher-priority streams or thermal limits reclaim silicon bandwidth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebalanceAction {
    /// Throttled an existing lower-priority session's FPS down toward its `min_fps` floor.
    ThrottleSessionFps {
        /// Throttled session identifier.
        session_id: CodecSessionId,
        /// FPS before throttling.
        previous_fps: u16,
        /// New lower FPS granted.
        target_fps: u16,
        /// Pixel-rate freed in MP/s.
        freed_mpps: u32,
    },
    /// Preempted an existing lower-priority session cleanly to admit a higher-priority stream.
    PreemptSession {
        /// Preempted session identifier.
        session_id: CodecSessionId,
        /// Workload class of the preempted session.
        class: MediaWorkloadClass,
        /// Pixel-rate freed in MP/s.
        freed_mpps: u32,
    },
}

/// Outcome of [`MediaCodecArbiter::request_session_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionDecision {
    /// Admitted on hardware NVENC/NVDEC silicon with `action_count` rebalance actions written.
    AdmittedHardware {
        /// Active hardware session grant.
        grant: CodecSessionGrant,
        /// Number of throttle/preempt actions emitted into the caller's slice.
        action_count: usize,
    },
    /// Routed cleanly to software codec fallback without disturbing existing hardware sessions.
    FallbackSoftware {
        /// Reason hardware admission was declined.
        reason: FallbackReason,
        /// Suggested supported hardware codec for VR/encode workloads, if silicon has one.
        recommended_hw_codec: Option<VideoCodec>,
        /// Requested pixel-rate in MP/s.
        requested_mpps: u32,
    },
}

/// Snapshot of live NVENC/NVDEC utilization and arbiter counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaArbiterTelemetry {
    /// Active silicon architecture.
    pub arch: MediaSiliconArch,
    /// Active NVENC encode sessions.
    pub active_enc_sessions: u8,
    /// Active NVDEC decode sessions.
    pub active_dec_sessions: u8,
    /// Active aggregate NVENC pixel rate in MP/s.
    pub active_enc_mpps: u32,
    /// Active aggregate NVDEC pixel rate in MP/s.
    pub active_dec_mpps: u32,
    /// Cumulative hardware session admissions.
    pub hardware_admissions: u64,
    /// Cumulative clean software fallbacks.
    pub software_fallbacks: u64,
    /// Cumulative lower-priority session preemptions.
    pub preemptions: u64,
    /// Cumulative FPS throttles issued.
    pub fps_throttles: u64,
    /// Cumulative per-container quota rejections.
    pub quota_rejections: u64,
}

/// Zero-allocation hardware NVENC/NVDEC session and pixel-rate arbiter.
#[derive(Clone, Debug)]
pub struct MediaCodecArbiter {
    profile: MediaSiliconProfile,
    policy: MediaCodecPolicy,
    occupied_mask: u32,
    sessions: [Option<CodecSessionGrant>; MAX_CODEC_SESSIONS],
    hardware_admissions: u64,
    software_fallbacks: u64,
    preemptions: u64,
    fps_throttles: u64,
    quota_rejections: u64,
}

impl MediaCodecArbiter {
    /// Creates a new hardware media codec arbiter for `profile` and validated `policy`.
    pub fn new(
        profile: MediaSiliconProfile,
        policy: MediaCodecPolicy,
    ) -> Result<Self, MediaArbiterError> {
        policy.validate()?;
        Ok(Self {
            profile,
            policy,
            occupied_mask: 0,
            sessions: [None; MAX_CODEC_SESSIONS],
            hardware_admissions: 0,
            software_fallbacks: 0,
            preemptions: 0,
            fps_throttles: 0,
            quota_rejections: 0,
        })
    }

    /// Returns the active [`MediaSiliconProfile`].
    pub const fn profile(&self) -> MediaSiliconProfile {
        self.profile
    }

    /// Returns the active [`MediaCodecPolicy`].
    pub const fn policy(&self) -> MediaCodecPolicy {
        self.policy
    }

    /// Returns the active hardware grant for `session_id`, if present.
    pub fn session(&self, session_id: CodecSessionId) -> Option<CodecSessionGrant> {
        self.find_session_idx(session_id)
            .and_then(|idx| self.sessions[idx])
    }

    /// Returns `true` when all NVENC and NVDEC session and pixel-rate conservation invariants hold.
    pub fn conservation_holds(&self) -> bool {
        let (enc_s, enc_m) = self.direction_usage(EngineDirection::Encode);
        let (dec_s, dec_m) = self.direction_usage(EngineDirection::Decode);
        enc_s <= self.profile.max_nvenc_sessions
            && enc_m <= self.profile.max_enc_mpps
            && dec_s <= self.profile.max_nvdec_sessions
            && dec_m <= self.profile.max_dec_mpps
    }

    /// Returns current silicon utilization and arbiter counters.
    pub fn telemetry(&self) -> MediaArbiterTelemetry {
        let (active_enc_sessions, active_enc_mpps) = self.direction_usage(EngineDirection::Encode);
        let (active_dec_sessions, active_dec_mpps) = self.direction_usage(EngineDirection::Decode);
        MediaArbiterTelemetry {
            arch: self.profile.arch,
            active_enc_sessions,
            active_dec_sessions,
            active_enc_mpps,
            active_dec_mpps,
            hardware_admissions: self.hardware_admissions,
            software_fallbacks: self.software_fallbacks,
            preemptions: self.preemptions,
            fps_throttles: self.fps_throttles,
            quota_rejections: self.quota_rejections,
        }
    }

    /// Evaluates a hardware codec request with zero heap allocations, emitting deterministic
    /// lower-priority throttles/preemptions into `out_actions` when needed to admit higher-priority
    /// workloads (such as 120 Hz stereo CranVR) without ever violating silicon caps.
    pub fn request_session_into(
        &mut self,
        req: CodecSessionRequest,
        gpu_temp_c: Option<u8>,
        out_actions: &mut [RebalanceAction],
    ) -> Result<SessionDecision, MediaArbiterError> {
        let req_mpps = compute_pixel_rate_mpps(req.width, req.height, req.fps)?;
        if req.min_fps == 0 || req.min_fps > req.fps {
            return Err(MediaArbiterError::InvalidFps);
        }
        if self.find_session_idx(req.session_id).is_some() {
            return Err(MediaArbiterError::DuplicateSession);
        }

        // Software-only silicon routes cleanly to software fallback.
        if self.profile.arch == MediaSiliconArch::SoftwareOnly {
            return self.fallback_or_err(
                FallbackReason::SoftwareOnlyProfile,
                req.direction,
                req_mpps,
            );
        }

        // Architecture-aware codec capability check (e.g. AV1 on Turing sm_75).
        if !self.profile.supports(req.codec, req.direction) {
            return self.fallback_or_err(
                FallbackReason::UnsupportedHardwareCodec,
                req.direction,
                req_mpps,
            );
        }

        // Thermal protection: block new low-priority BackgroundTranscode encodes while hot.
        if let Some(temp_c) = gpu_temp_c
            && temp_c >= self.policy.thermal_throttle_c
            && req.direction == EngineDirection::Encode
            && req.class == MediaWorkloadClass::BackgroundTranscode
        {
            return self.fallback_or_err(
                FallbackReason::ThermalThrottleActive,
                req.direction,
                req_mpps,
            );
        }

        // Per-container session quota prevents a runaway browser container from exhausting NVDEC/NVENC.
        let mut container_count = 0usize;
        let mut cur_sessions = 0u8;
        let mut cur_mpps = 0u32;
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(grant) = self.sessions[idx] else {
                continue;
            };
            if grant.session_id == req.session_id {
                return Err(MediaArbiterError::DuplicateSession);
            }
            if grant.container_id == req.container_id {
                container_count += 1;
            }
            if grant.direction == req.direction {
                cur_sessions = cur_sessions.saturating_add(1);
                cur_mpps = cur_mpps.saturating_add(grant.reserved_mpps);
            }
        }
        if req.class != MediaWorkloadClass::CranVrLiveStream
            && container_count >= usize::from(self.policy.max_sessions_per_container)
        {
            self.quota_rejections = self.quota_rejections.saturating_add(1);
            return Err(MediaArbiterError::ContainerSessionQuotaExceeded);
        }

        let (max_sessions, max_mpps) = self.direction_limits(req.direction);
        if max_sessions == 0 || req_mpps > max_mpps {
            return self.fallback_or_err(
                FallbackReason::HardwareCapacitySaturated,
                req.direction,
                req_mpps,
            );
        }

        // Effective ceiling: BackgroundTranscode encodes leave vr_reserved_mpps free for VR startup.
        let effective_max_mpps = if req.direction == EngineDirection::Encode
            && req.class == MediaWorkloadClass::BackgroundTranscode
        {
            max_mpps.saturating_sub(u32::from(self.policy.vr_reserved_mpps).min(max_mpps))
        } else {
            max_mpps
        };
        if req_mpps > effective_max_mpps {
            return self.fallback_or_err(
                FallbackReason::HardwareCapacitySaturated,
                req.direction,
                req_mpps,
            );
        }

        let need_slot = cur_sessions >= max_sessions;
        let need_mpps = cur_mpps
            .saturating_add(req_mpps)
            .saturating_sub(effective_max_mpps);

        let mut action_count = 0usize;
        if need_slot || need_mpps > 0 {
            let Some(rank_mask) =
                self.reclaimable_rank_mask(req.direction, req.class, need_slot, need_mpps)
            else {
                return self.fallback_or_err(
                    FallbackReason::HardwareCapacitySaturated,
                    req.direction,
                    req_mpps,
                );
            };
            action_count = self.reclaim_for(
                req.direction,
                req.class,
                rank_mask,
                need_slot,
                need_mpps,
                out_actions,
            );
        }

        if self.occupied_mask == u32::MAX {
            return Err(MediaArbiterError::SessionTableFull);
        }
        let slot_idx = (!self.occupied_mask).trailing_zeros() as usize;
        let min_fps = if req.class == MediaWorkloadClass::CranVrLiveStream {
            req.fps
        } else {
            req.min_fps
        };
        let grant = CodecSessionGrant {
            session_id: req.session_id,
            container_id: req.container_id,
            class: req.class,
            direction: req.direction,
            codec: req.codec,
            width: req.width,
            height: req.height,
            active_fps: req.fps,
            min_fps,
            reserved_mpps: req_mpps,
        };
        self.sessions[slot_idx] = Some(grant);
        self.occupied_mask |= 1u32 << slot_idx;
        self.hardware_admissions = self.hardware_admissions.saturating_add(1);

        Ok(SessionDecision::AdmittedHardware {
            grant,
            action_count,
        })
    }

    /// Releases an active hardware media session cleanly.
    #[inline]
    pub fn release_session(&mut self, session_id: CodecSessionId) -> Result<(), MediaArbiterError> {
        let Some(idx) = self.find_session_idx(session_id) else {
            return Err(MediaArbiterError::UnknownSession);
        };
        self.sessions[idx] = None;
        self.occupied_mask &= !(1u32 << idx);
        Ok(())
    }

    /// Rebalances active hardware sessions under live GPU thermal telemetry with zero allocations:
    /// when `gpu_temp_c >= thermal_throttle_c`, preempts `BackgroundTranscode` encodes and throttles
    /// `RemoteKvmStream` encodes toward `min_fps` while strictly shielding `CranVrLiveStream`.
    pub fn rebalance_into(&mut self, gpu_temp_c: u8, out_actions: &mut [RebalanceAction]) -> usize {
        if gpu_temp_c < self.policy.thermal_throttle_c {
            return 0;
        }
        let mut count = 0usize;
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(grant) = self.sessions[idx] else {
                continue;
            };
            if grant.direction != EngineDirection::Encode
                || grant.class == MediaWorkloadClass::CranVrLiveStream
            {
                continue;
            }
            if grant.class == MediaWorkloadClass::BackgroundTranscode {
                self.sessions[idx] = None;
                self.occupied_mask &= !(1u32 << idx);
                self.preemptions = self.preemptions.saturating_add(1);
                if count < out_actions.len() {
                    out_actions[count] = RebalanceAction::PreemptSession {
                        session_id: grant.session_id,
                        class: grant.class,
                        freed_mpps: grant.reserved_mpps,
                    };
                    count += 1;
                }
            } else if grant.class == MediaWorkloadClass::RemoteKvmStream
                && grant.active_fps > grant.min_fps
            {
                let new_mpps = compute_pixel_rate_mpps(grant.width, grant.height, grant.min_fps)
                    .unwrap_or(grant.reserved_mpps);
                let freed = grant.reserved_mpps.saturating_sub(new_mpps);
                if freed > 0 {
                    let prev_fps = grant.active_fps;
                    if let Some(g) = self.sessions[idx].as_mut() {
                        g.active_fps = g.min_fps;
                        g.reserved_mpps = new_mpps;
                    }
                    self.fps_throttles = self.fps_throttles.saturating_add(1);
                    if count < out_actions.len() {
                        out_actions[count] = RebalanceAction::ThrottleSessionFps {
                            session_id: grant.session_id,
                            previous_fps: prev_fps,
                            target_fps: grant.min_fps,
                            freed_mpps: freed,
                        };
                        count += 1;
                    }
                }
            }
        }
        count
    }

    fn fallback_or_err(
        &mut self,
        reason: FallbackReason,
        direction: EngineDirection,
        requested_mpps: u32,
    ) -> Result<SessionDecision, MediaArbiterError> {
        if !self.policy.allow_software_fallback {
            return Err(MediaArbiterError::HardwareCapacityExhausted);
        }
        self.software_fallbacks = self.software_fallbacks.saturating_add(1);
        let recommended_hw_codec = match direction {
            EngineDirection::Encode => self
                .profile
                .preferred_vr_hardware_codec(self.policy.prefer_hevc_over_h264),
            EngineDirection::Decode => {
                if self
                    .profile
                    .supports(VideoCodec::Hevc, EngineDirection::Decode)
                {
                    Some(VideoCodec::Hevc)
                } else if self
                    .profile
                    .supports(VideoCodec::H264, EngineDirection::Decode)
                {
                    Some(VideoCodec::H264)
                } else {
                    None
                }
            }
        };
        Ok(SessionDecision::FallbackSoftware {
            reason,
            recommended_hw_codec,
            requested_mpps,
        })
    }

    fn direction_limits(&self, dir: EngineDirection) -> (u8, u32) {
        match dir {
            EngineDirection::Encode => (self.profile.max_nvenc_sessions, self.profile.max_enc_mpps),
            EngineDirection::Decode => (self.profile.max_nvdec_sessions, self.profile.max_dec_mpps),
        }
    }

    #[inline]
    fn direction_usage(&self, dir: EngineDirection) -> (u8, u32) {
        let mut sessions = 0u8;
        let mut mpps = 0u32;
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(grant) = self.sessions[idx]
                && grant.direction == dir
            {
                sessions = sessions.saturating_add(1);
                mpps = mpps.saturating_add(grant.reserved_mpps);
            }
        }
        (sessions, mpps)
    }

    #[inline]
    fn find_session_idx(&self, session_id: CodecSessionId) -> Option<usize> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(grant) = self.sessions[idx]
                && grant.session_id == session_id
            {
                return Some(idx);
            }
        }
        None
    }

    fn reclaimable_rank_mask(
        &self,
        dir: EngineDirection,
        requester: MediaWorkloadClass,
        need_slot: bool,
        need_mpps: u32,
    ) -> Option<u8> {
        let req_rank = requester.priority_rank();
        let mut reclaimable_slots = 0u8;
        let mut reclaimable_mpps = 0u32;
        let mut rank_mask = 0u8;

        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(grant) = self.sessions[idx] else {
                continue;
            };
            let r = grant.class.priority_rank();
            if grant.direction != dir
                || grant.class == MediaWorkloadClass::CranVrLiveStream
                || r >= req_rank
            {
                continue;
            }
            rank_mask |= 1u8 << r;
            reclaimable_slots = reclaimable_slots.saturating_add(1);
            reclaimable_mpps = reclaimable_mpps.saturating_add(grant.reserved_mpps);
        }

        if (!need_slot || reclaimable_slots >= 1) && reclaimable_mpps >= need_mpps {
            Some(rank_mask)
        } else {
            None
        }
    }

    fn reclaim_for(
        &mut self,
        dir: EngineDirection,
        requester: MediaWorkloadClass,
        mut rank_mask: u8,
        mut need_slot: bool,
        mut need_mpps: u32,
        out_actions: &mut [RebalanceAction],
    ) -> usize {
        let req_rank = requester.priority_rank();
        let mut action_count = 0usize;

        while rank_mask != 0 && (need_slot || need_mpps > 0) {
            let rank = rank_mask.trailing_zeros() as u8;
            rank_mask &= rank_mask - 1;
            if rank >= req_rank {
                break;
            }

            // Pass A: gentle FPS throttling down to min_fps when only MP/s is needed.
            if !need_slot && need_mpps > 0 {
                let mut m = self.occupied_mask;
                while m != 0 && need_mpps > 0 {
                    let idx = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let Some(grant) = self.sessions[idx] else {
                        continue;
                    };
                    if grant.direction != dir
                        || grant.class == MediaWorkloadClass::CranVrLiveStream
                        || grant.class.priority_rank() != rank
                        || grant.active_fps <= grant.min_fps
                    {
                        continue;
                    }
                    let min_mpps =
                        compute_pixel_rate_mpps(grant.width, grant.height, grant.min_fps)
                            .unwrap_or(grant.reserved_mpps);
                    let freed = grant.reserved_mpps.saturating_sub(min_mpps);
                    if freed == 0 {
                        continue;
                    }
                    let prev_fps = grant.active_fps;
                    if let Some(g) = self.sessions[idx].as_mut() {
                        g.active_fps = g.min_fps;
                        g.reserved_mpps = min_mpps;
                    }
                    need_mpps = need_mpps.saturating_sub(freed);
                    self.fps_throttles = self.fps_throttles.saturating_add(1);
                    if action_count < out_actions.len() {
                        out_actions[action_count] = RebalanceAction::ThrottleSessionFps {
                            session_id: grant.session_id,
                            previous_fps: prev_fps,
                            target_fps: grant.min_fps,
                            freed_mpps: freed,
                        };
                        action_count += 1;
                    }
                }
            }

            // Pass B: preempt sessions at this rank if slot or remaining MP/s still required.
            let mut m = self.occupied_mask;
            while m != 0 && (need_slot || need_mpps > 0) {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                let Some(grant) = self.sessions[idx] else {
                    continue;
                };
                if grant.direction != dir
                    || grant.class == MediaWorkloadClass::CranVrLiveStream
                    || grant.class.priority_rank() != rank
                {
                    continue;
                }
                self.sessions[idx] = None;
                self.occupied_mask &= !(1u32 << idx);
                need_slot = false;
                need_mpps = need_mpps.saturating_sub(grant.reserved_mpps);
                self.preemptions = self.preemptions.saturating_add(1);
                if action_count < out_actions.len() {
                    out_actions[action_count] = RebalanceAction::PreemptSession {
                        session_id: grant.session_id,
                        class: grant.class,
                        freed_mpps: grant.reserved_mpps,
                    };
                    action_count += 1;
                }
            }
        }

        action_count
    }
}

/// Summary report emitted by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaArbiterSelftestReport {
    /// Confirmed AV1 encode on Turing `sm_75` cleanly routed to software fallback with HEVC recommendation.
    pub turing_av1_fallback_verified: bool,
    /// Confirmed 120 Hz stereo CranVR (`3664x1920@120` = 845 MP/s) admitted on Turing `sm_75`
    /// by preempting `BackgroundTranscode` and throttling `RemoteKvmStream`.
    pub vr_120hz_admission_verified: bool,
    /// Confirmed per-container multi-tab NVDEC quota prevented runaway exhaustion.
    pub container_quota_verified: bool,
    /// Confirmed NVENC/NVDEC session and pixel-rate conservation held after every step.
    pub conservation_verified: bool,
    /// Confirmed `CRNMCD01` encode/decode and bit-flip tamper rejection passed.
    pub codec_verified: bool,
}

/// Runs deterministic in-kernel self-verification of Turing `sm_75` codec fallback, 120 Hz stereo
/// VR NVENC preemption/throttling, per-container NVDEC quotas, conservation, and `CRNMCD01` codec.
pub fn run_selftest() -> Result<MediaArbiterSelftestReport, MediaArbiterError> {
    let policy = MediaCodecPolicy::default();
    let mut arb = MediaCodecArbiter::new(MediaSiliconProfile::turing_sm75(), policy)?;
    let mut actions = [RebalanceAction::PreemptSession {
        session_id: CodecSessionId(0),
        class: MediaWorkloadClass::BackgroundTranscode,
        freed_mpps: 0,
    }; 8];

    // 1. AV1 encode on Turing sm_75 must fall back cleanly and recommend HEVC.
    let av1 = arb.request_session_into(
        CodecSessionRequest {
            session_id: CodecSessionId(1),
            container_id: ContainerId(1),
            class: MediaWorkloadClass::CranVrLiveStream,
            direction: EngineDirection::Encode,
            codec: VideoCodec::Av1,
            width: 3664,
            height: 1920,
            fps: 120,
            min_fps: 120,
        },
        Some(65),
        &mut actions,
    )?;
    let turing_av1_fallback_verified = matches!(
        av1,
        SessionDecision::FallbackSoftware {
            reason: FallbackReason::UnsupportedHardwareCodec,
            recommended_hw_codec: Some(VideoCodec::Hevc),
            ..
        }
    );

    // 2. Load BackgroundTranscode (4K60 = 498 MP/s) + RemoteKvmStream (1080p60 = 125 MP/s, min 30fps).
    let _ = arb.request_session_into(
        CodecSessionRequest {
            session_id: CodecSessionId(2),
            container_id: ContainerId(10),
            class: MediaWorkloadClass::BackgroundTranscode,
            direction: EngineDirection::Encode,
            codec: VideoCodec::Hevc,
            width: 3840,
            height: 2160,
            fps: 60,
            min_fps: 60,
        },
        Some(65),
        &mut actions,
    )?;
    let _ = arb.request_session_into(
        CodecSessionRequest {
            session_id: CodecSessionId(3),
            container_id: ContainerId(11),
            class: MediaWorkloadClass::RemoteKvmStream,
            direction: EngineDirection::Encode,
            codec: VideoCodec::H264,
            width: 1920,
            height: 1080,
            fps: 60,
            min_fps: 30,
        },
        Some(65),
        &mut actions,
    )?;

    // 3. Admit 120 Hz stereo CranVR (3664x1920@120 = 845 MP/s) -> preempts BackgroundTranscode
    // and throttles RemoteKvmStream 60->30fps while keeping total <= 960 MP/s!
    let vr = arb.request_session_into(
        CodecSessionRequest {
            session_id: CodecSessionId(4),
            container_id: ContainerId(1),
            class: MediaWorkloadClass::CranVrLiveStream,
            direction: EngineDirection::Encode,
            codec: VideoCodec::Hevc,
            width: 3664,
            height: 1920,
            fps: 120,
            min_fps: 120,
        },
        Some(68),
        &mut actions,
    )?;
    let vr_120hz_admission_verified = match vr {
        SessionDecision::AdmittedHardware {
            grant,
            action_count,
        } => {
            let preempted_bg = actions[..action_count].iter().any(|a| {
                matches!(
                    *a,
                    RebalanceAction::PreemptSession {
                        session_id: CodecSessionId(2),
                        ..
                    }
                )
            });
            let throttled_kvm = actions[..action_count].iter().any(|a| {
                matches!(
                    *a,
                    RebalanceAction::ThrottleSessionFps {
                        session_id: CodecSessionId(3),
                        target_fps: 30,
                        ..
                    }
                )
            });
            grant.reserved_mpps == 845 && preempted_bg && throttled_kvm
        }
        SessionDecision::FallbackSoftware { .. } => false,
    };

    // 4. Per-container NVDEC quota blocks 5th simultaneous tab from container 99.
    for i in 0..4u32 {
        let _ = arb.request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(100 + i),
                container_id: ContainerId(99),
                class: MediaWorkloadClass::ForegroundAppVideo,
                direction: EngineDirection::Decode,
                codec: VideoCodec::Vp9,
                width: 1920,
                height: 1080,
                fps: 60,
                min_fps: 30,
            },
            Some(68),
            &mut actions,
        )?;
    }
    let container_quota_verified = matches!(
        arb.request_session_into(
            CodecSessionRequest {
                session_id: CodecSessionId(104),
                container_id: ContainerId(99),
                class: MediaWorkloadClass::ForegroundAppVideo,
                direction: EngineDirection::Decode,
                codec: VideoCodec::Vp9,
                width: 1920,
                height: 1080,
                fps: 60,
                min_fps: 30,
            },
            Some(68),
            &mut actions,
        ),
        Err(MediaArbiterError::ContainerSessionQuotaExceeded)
    );

    let conservation_verified = arb.conservation_holds();

    // 5. CRNMCD01 codec round-trip + tamper rejection.
    let mut encoded = policy.encode();
    let decoded = MediaCodecPolicy::decode(&encoded)?;
    encoded[12] ^= 0x01;
    let codec_verified = decoded == policy && MediaCodecPolicy::decode(&encoded).is_err();

    let report = MediaArbiterSelftestReport {
        turing_av1_fallback_verified,
        vr_120hz_admission_verified,
        container_quota_verified,
        conservation_verified,
        codec_verified,
    };
    if !report.turing_av1_fallback_verified
        || !report.vr_120hz_admission_verified
        || !report.container_quota_verified
        || !report.conservation_verified
        || !report.codec_verified
    {
        return Err(MediaArbiterError::InvalidPolicyParameter);
    }
    Ok(report)
}
