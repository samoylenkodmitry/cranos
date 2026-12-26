#![forbid(unsafe_code)]
//! Unified audio hotplug endpoint router, per-app/container stream mixer, communication ducking,
//! hardware mic-mute privacy gate, low-latency VR pacing, and `CRNAUD01` codec.
//!
//! All hot-path state uses fixed-capacity inline storage so steady-state mix planning and PCM
//! filtering perform zero heap allocations.

use alloc::{string::String, vec::Vec};
use core::fmt::{self, Write as _};

use crate::block_volume::{crc32_ieee, crc32_ieee_update};

/// Magic header for serialized CranOS audio router configuration (`CRNAUD01`).
pub const AUDIO_ROUTER_CODEC_MAGIC: &[u8; 8] = b"CRNAUD01";
/// Wire format version for [`AUDIO_ROUTER_CODEC_MAGIC`].
pub const AUDIO_ROUTER_CODEC_VERSION: u16 = 1;
/// Default PCM sample rate in Hz (`48 kHz`).
pub const DEFAULT_SAMPLE_RATE_HZ: u32 = 48_000;
/// Maximum allowed per-stream gain percentage (`150%`, protected by soft clipping).
pub const MAX_STREAM_GAIN_PCT: u16 = 150;
/// Maximum clock drift compensation in parts-per-million (`±5000 ppm` = `±0.5%`).
pub const MAX_DRIFT_PPM: i32 = 5_000;
/// Default communication ducking attenuation applied to background `Media`/`GameVr` streams.
pub const DEFAULT_DUCK_PCT: u8 = 25;
/// Maximum allowed communication ducking attenuation percentage (`0..=95`).
pub const MAX_DUCK_PCT: u8 = 95;
/// Default allowed glitch rate per 1,000 audio quanta before pacing budget fails.
pub const DEFAULT_GLITCH_BUDGET_PER_1000: u16 = 5;
/// Fixed capacity of audio endpoints tracked by [`AudioRouter`].
pub const MAX_ENDPOINTS: usize = 32;
/// Fixed capacity of concurrent audio streams tracked by [`AudioRouter`].
pub const MAX_STREAMS: usize = 32;
/// Fixed capacity of playback mix routes in one [`MixPlan`].
pub const MAX_MIX_ROUTES: usize = 64;
/// Fixed capacity of output sinks summarized in one [`MixPlan`].
pub const MAX_MIX_SINKS: usize = 8;
/// Fixed capacity of capture routes in one [`MixPlan`].
pub const MAX_CAPTURE_ROUTES: usize = 16;

const CODEC_HEADER_LEN: usize = 44;
const CODEC_ENDPOINT_LEN: usize = 16;
const CODEC_CRC_LEN: usize = 4;
const SOFT_CLIP_KNEE_Q15: i32 = 24_576;
const SOFT_CLIP_MAX_INPUT: i32 = 49_152;
const PCM_MIN_SAMPLE: i32 = -32_767;
const PCM_MAX_SAMPLE: i32 = 32_767;

/// Stable non-zero identifier for an [`AudioEndpoint`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EndpointId(pub u32);

/// Stable non-zero identifier for an [`AudioStream`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u64);

/// Signal direction of an audio endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndpointDirection {
    /// Playback endpoint (speakers, headphones, HDMI, USB DAC, VR sink).
    Output,
    /// Capture endpoint (internal mic, VR headset mic, USB mic).
    Input,
}

/// Hardware-independent endpoint class used for role-based target preferences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndpointClass {
    /// Built-in analog/HDA speakers.
    InternalSpeakers,
    /// Wired 3.5 mm headphones jack.
    HeadphonesJack,
    /// Digital HDMI/DisplayPort display audio output.
    HdmiDisplayAudio,
    /// External USB Audio Class DAC output.
    UsbAudioDac,
    /// Connected VR headset playback sink.
    VrHeadsetSink,
    /// Built-in microphone ADC.
    InternalMic,
    /// Connected VR headset microphone.
    VrHeadsetMic,
    /// External USB microphone input.
    UsbMic,
}

impl EndpointClass {
    /// Returns the signal direction for this endpoint class.
    pub const fn direction(self) -> EndpointDirection {
        match self {
            Self::InternalSpeakers
            | Self::HeadphonesJack
            | Self::HdmiDisplayAudio
            | Self::UsbAudioDac
            | Self::VrHeadsetSink => EndpointDirection::Output,
            Self::InternalMic | Self::VrHeadsetMic | Self::UsbMic => EndpointDirection::Input,
        }
    }

    /// Stable machine-readable identifier for status/telemetry output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InternalSpeakers => "internal_speakers",
            Self::HeadphonesJack => "headphones_jack",
            Self::HdmiDisplayAudio => "hdmi_display_audio",
            Self::UsbAudioDac => "usb_audio_dac",
            Self::VrHeadsetSink => "vr_headset_sink",
            Self::InternalMic => "internal_mic",
            Self::VrHeadsetMic => "vr_headset_mic",
            Self::UsbMic => "usb_mic",
        }
    }
}

/// Concrete hotplug audio endpoint kind with device identity parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndpointKind {
    /// Built-in HDA/SoC speakers.
    InternalSpeakers,
    /// Wired analog headphones jack.
    HeadphonesJack,
    /// Display audio tied to a logical `display_id`.
    HdmiDisplayAudio { display_id: u32 },
    /// USB Audio DAC at `(bus, addr)`.
    UsbAudioDac { bus: u8, addr: u8 },
    /// VR headset playback endpoint tied to a session ID.
    VrHeadsetSink { session_id: u32 },
    /// Built-in microphone.
    InternalMic,
    /// VR headset microphone tied to a session ID.
    VrHeadsetMic { session_id: u32 },
    /// USB microphone at `(bus, addr)`.
    UsbMic { bus: u8, addr: u8 },
}

impl EndpointKind {
    /// Returns the device class without instance parameters.
    pub const fn class(self) -> EndpointClass {
        match self {
            Self::InternalSpeakers => EndpointClass::InternalSpeakers,
            Self::HeadphonesJack => EndpointClass::HeadphonesJack,
            Self::HdmiDisplayAudio { .. } => EndpointClass::HdmiDisplayAudio,
            Self::UsbAudioDac { .. } => EndpointClass::UsbAudioDac,
            Self::VrHeadsetSink { .. } => EndpointClass::VrHeadsetSink,
            Self::InternalMic => EndpointClass::InternalMic,
            Self::VrHeadsetMic { .. } => EndpointClass::VrHeadsetMic,
            Self::UsbMic { .. } => EndpointClass::UsbMic,
        }
    }

    /// Returns whether this endpoint renders output audio or captures microphone input.
    pub const fn direction(self) -> EndpointDirection {
        self.class().direction()
    }

    /// Returns `true` for output sinks.
    pub const fn is_output(self) -> bool {
        matches!(self.direction(), EndpointDirection::Output)
    }

    /// Returns `true` for input microphones.
    pub const fn is_input(self) -> bool {
        matches!(self.direction(), EndpointDirection::Input)
    }

    /// Deterministic default selection priority when multiple endpoints are routable.
    pub const fn default_priority(self) -> u16 {
        match self {
            Self::VrHeadsetSink { .. } => 500,
            Self::UsbAudioDac { .. } => 400,
            Self::HeadphonesJack => 300,
            Self::HdmiDisplayAudio { .. } => 200,
            Self::InternalSpeakers => 100,
            Self::VrHeadsetMic { .. } => 300,
            Self::UsbMic { .. } => 200,
            Self::InternalMic => 100,
        }
    }

    /// Stable machine-readable label.
    pub const fn as_str(self) -> &'static str {
        self.class().as_str()
    }
}

/// Live availability and health state of an audio endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndpointState {
    /// Explicitly promoted by user/policy as the preferred device when healthy.
    Preferred,
    /// Online and ready to carry audio.
    Available,
    /// Temporarily suspended (e.g., display off or power sleep).
    Suspended,
    /// Hardware/driver fault detected; ineligible until reset or replaced.
    Faulted,
    /// Unplugged or offline; never selected for active routing.
    Disconnected,
}

impl EndpointState {
    /// Returns `true` when the endpoint can actively carry audio.
    pub const fn is_routable(self) -> bool {
        matches!(self, Self::Preferred | Self::Available)
    }

    const fn selection_rank(self) -> u8 {
        match self {
            Self::Preferred => 2,
            Self::Available => 1,
            Self::Suspended | Self::Faulted | Self::Disconnected => 0,
        }
    }

    /// Stable string name for status reporting.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Preferred => "preferred",
            Self::Available => "available",
            Self::Suspended => "suspended",
            Self::Faulted => "faulted",
            Self::Disconnected => "disconnected",
        }
    }
}

/// Registered physical or virtual audio endpoint in [`AudioRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioEndpoint {
    /// Unique non-zero endpoint ID.
    pub id: EndpointId,
    /// Hardware/virtual device kind and identity parameters.
    pub kind: EndpointKind,
    /// Current hotplug/health state.
    pub state: EndpointState,
    /// Deterministic priority used alongside `state` when breaking ties.
    pub priority: u16,
    /// Endpoint volume percentage (`0..=100`).
    pub volume_pct: u8,
    /// Endpoint mute switch.
    pub muted: bool,
    /// Maximum supported channels (`1..=8`).
    pub max_channels: u8,
    /// Preferred device sample rate in Hz.
    pub preferred_sample_rate_hz: u32,
}

impl AudioEndpoint {
    /// Creates an [`Available`](EndpointState::Available) stereo endpoint at 48 kHz and 100% volume.
    pub const fn new(id: EndpointId, kind: EndpointKind) -> Self {
        Self {
            id,
            kind,
            state: EndpointState::Available,
            priority: kind.default_priority(),
            volume_pct: 100,
            muted: false,
            max_channels: 2,
            preferred_sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
        }
    }

    /// Sets initial [`EndpointState`].
    pub const fn with_state(mut self, state: EndpointState) -> Self {
        self.state = state;
        self
    }

    /// Overrides default priority.
    pub const fn with_priority(mut self, priority: u16) -> Self {
        self.priority = priority;
        self
    }

    /// Sets endpoint volume percentage (`0..=100`, validated at registration).
    pub const fn with_volume_pct(mut self, volume_pct: u8) -> Self {
        self.volume_pct = volume_pct;
        self
    }

    /// Sets initial mute state.
    pub const fn with_muted(mut self, muted: bool) -> Self {
        self.muted = muted;
        self
    }

    /// Sets channel count (`1..=8`, validated at registration).
    pub const fn with_max_channels(mut self, max_channels: u8) -> Self {
        self.max_channels = max_channels;
        self
    }
}

/// System-wide output routing topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputRouteMode {
    /// Route default streams to one active output sink.
    SingleActive(EndpointId),
    /// Mirror default and `primary`-targeted streams simultaneously to two output sinks.
    DualMirror {
        /// Primary output sink receiving full configured gain.
        primary: EndpointId,
        /// Secondary output sink (e.g., local speakers / monitor) receiving scaled mirror gain.
        secondary: EndpointId,
        /// Additional scale (`0..=100`%) applied to `secondary`.
        secondary_gain_pct: u8,
    },
}

/// Per-stream output routing preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamTarget {
    /// Follow the router's active [`OutputRouteMode`] (`SingleActive` or `DualMirror`).
    Default,
    /// Prefer a specific output endpoint when routable, failing over cleanly to the default route.
    Endpoint(EndpointId),
    /// Prefer any routable output matching [`EndpointClass`], failing over cleanly to default.
    PreferClass(EndpointClass),
}

/// Stream signal direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamDirection {
    /// Application or container audio playback into output sinks.
    Playback,
    /// Microphone capture delivered to an application or container.
    Capture,
}

/// Trust boundary owner of an audio stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerKind {
    /// Native Ring-3 CranOS application.
    NativeApp(u32),
    /// Isolated Linux or Windows container guest.
    Container(u32),
    /// Privileged CranOS system service or UI control plane.
    System,
}

/// Semantic role driving ducking and default target selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamRole {
    /// General music/video playback.
    Media,
    /// Low-latency VR or 3D game audio.
    GameVr,
    /// Interactive voice/video call audio (triggers communication ducking).
    VoiceCall,
    /// Short desktop/OS alerts (unaffected by communication ducking).
    SystemNotification,
    /// Screen reader / accessibility speech (unaffected by ducking).
    Accessibility,
}

/// Automatic attenuation parameters applied when an active unmuted `VoiceCall` runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuckingConfig {
    /// Master enable switch for communication ducking.
    pub enabled: bool,
    /// Attenuation percentage (`0..=95`, e.g. `25` reduces `Media`/`GameVr` gain by 25%).
    pub duck_pct: u8,
    /// Attenuation percentage gained per quantum while a call is active (`1..=100`).
    pub attack_step_pct: u8,
    /// Attenuation percentage released per quantum after all calls end (`1..=100`).
    pub release_step_pct: u8,
}

impl DuckingConfig {
    /// Default balanced ducking (`25%` attenuation, single-step `25%` transitions).
    pub const fn default_const() -> Self {
        Self {
            enabled: true,
            duck_pct: DEFAULT_DUCK_PCT,
            attack_step_pct: 25,
            release_step_pct: 25,
        }
    }
}

impl Default for DuckingConfig {
    fn default() -> Self {
        Self::default_const()
    }
}

/// Registered playback or capture stream in [`AudioRouter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStream {
    /// Unique non-zero stream identifier.
    pub id: StreamId,
    /// Owning app, container, or system component.
    pub owner: OwnerKind,
    /// Playback or capture direction.
    pub direction: StreamDirection,
    /// Semantic role used for ducking and priority policy.
    pub role: StreamRole,
    /// Per-stream linear gain percentage clamped to `0..=MAX_STREAM_GAIN_PCT` (`150%`).
    pub gain_pct: u16,
    /// Stream-local mute toggle.
    pub muted: bool,
    /// Whether the stream is currently producing/consuming frames.
    pub active: bool,
    /// Output sink target policy (for playback streams).
    pub target: StreamTarget,
    /// Optional explicit capture input endpoint override (fails back to active input).
    pub capture_endpoint: Option<EndpointId>,
}

impl AudioStream {
    /// Constructs an active, unmuted playback or capture stream with 100% gain.
    pub const fn new(
        id: StreamId,
        owner: OwnerKind,
        direction: StreamDirection,
        role: StreamRole,
    ) -> Self {
        Self {
            id,
            owner,
            direction,
            role,
            gain_pct: 100,
            muted: false,
            active: true,
            target: StreamTarget::Default,
            capture_endpoint: None,
        }
    }

    /// Sets per-stream gain percentage (clamped on registration to `0..=MAX_STREAM_GAIN_PCT`).
    pub const fn with_gain_pct(mut self, gain_pct: u16) -> Self {
        self.gain_pct = gain_pct;
        self
    }

    /// Sets initial muted state.
    pub const fn with_muted(mut self, muted: bool) -> Self {
        self.muted = muted;
        self
    }

    /// Sets active/idle status.
    pub const fn with_active(mut self, active: bool) -> Self {
        self.active = active;
        self
    }

    /// Sets explicit playback routing target override.
    pub const fn with_target(mut self, target: StreamTarget) -> Self {
        self.target = target;
        self
    }

    /// Sets explicit capture input endpoint override.
    pub const fn with_capture_endpoint(mut self, endpoint: EndpointId) -> Self {
        self.capture_endpoint = Some(endpoint);
        self
    }
}

/// Low-latency pacing quantum presets (in frames per period).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioQuantum {
    /// 128 frames (~2.67 ms at 48 kHz) for VR & low-latency interactive audio.
    VrLowLatency128,
    /// 256 frames (~5.33 ms at 48 kHz) for balanced desktop playback.
    Balanced256,
    /// 512 frames (~10.67 ms at 48 kHz) for background/power-save audio.
    PowerSave512,
}

impl AudioQuantum {
    /// Number of stereo frames per pacing period.
    pub const fn frames(self) -> u16 {
        match self {
            Self::VrLowLatency128 => 128,
            Self::Balanced256 => 256,
            Self::PowerSave512 => 512,
        }
    }

    /// Period duration in microseconds at `sample_rate_hz`.
    pub const fn period_us(self, sample_rate_hz: u32) -> u32 {
        if sample_rate_hz == 0 {
            return 0;
        }
        ((self.frames() as u64 * 1_000_000) / sample_rate_hz as u64) as u32
    }

    const fn wire_tag(self) -> u8 {
        match self {
            Self::VrLowLatency128 => 1,
            Self::Balanced256 => 2,
            Self::PowerSave512 => 3,
        }
    }

    const fn from_wire_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::VrLowLatency128),
            2 => Some(Self::Balanced256),
            3 => Some(Self::PowerSave512),
            _ => None,
        }
    }
}

/// Low-latency clock, underrun, and glitch budget telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacingTelemetry {
    /// Configured sample rate in Hz (`44_100`, `48_000`, or `96_000`).
    pub sample_rate_hz: u32,
    /// Active period quantum.
    pub quantum: AudioQuantum,
    /// Clock drift compensation in ppm (`-5000..=5000`).
    pub drift_ppm: i32,
    /// Total processed audio quanta.
    pub total_quanta: u64,
    /// Total buffer underruns observed.
    pub underruns: u64,
    /// Total audible glitches (underruns or jitter exceeding half the quantum period).
    pub glitches: u64,
    /// Current streak of consecutive underrun quanta (resets on a clean quantum).
    pub consecutive_underruns: u32,
    /// Number of times pacing recovered cleanly from an underrun streak.
    pub recovery_count: u64,
    /// Peak observed scheduling jitter in microseconds.
    pub max_observed_jitter_us: u32,
    /// Glitch ceiling per 1,000 quanta before [`within_budget`](Self::within_budget) fails.
    pub glitch_budget_per_1000: u16,
}

impl PacingTelemetry {
    /// Initializes clean pacing telemetry at 48 kHz and balanced 256-frame quantum.
    pub const fn new() -> Self {
        Self {
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            quantum: AudioQuantum::Balanced256,
            drift_ppm: 0,
            total_quanta: 0,
            underruns: 0,
            glitches: 0,
            consecutive_underruns: 0,
            recovery_count: 0,
            max_observed_jitter_us: 0,
            glitch_budget_per_1000: DEFAULT_GLITCH_BUDGET_PER_1000,
        }
    }

    /// Current observed glitches per 1,000 quanta (rounded up to catch single early glitches).
    pub const fn glitches_per_1000(&self) -> u32 {
        if self.total_quanta == 0 {
            return 0;
        }
        let scaled = (self.glitches as u128)
            .saturating_mul(1_000)
            .saturating_add(self.total_quanta as u128 - 1)
            / (self.total_quanta as u128);
        if scaled > u32::MAX as u128 {
            u32::MAX
        } else {
            scaled as u32
        }
    }

    /// Returns `true` while consecutive underruns have cleared and glitch density stays within budget.
    pub const fn within_budget(&self) -> bool {
        self.consecutive_underruns == 0
            && self.glitches_per_1000() <= self.glitch_budget_per_1000 as u32
    }
}

impl Default for PacingTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

/// Reason explaining the most recent active route transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteChangeReason {
    /// Router initialized with no transitions yet.
    Initial,
    /// Newly connected higher-priority or preferred endpoint promoted automatically.
    HotplugConnect,
    /// Active endpoint unplugged; switched seamlessly to highest-ranked backup.
    HotplugDisconnect,
    /// Active endpoint entered `Faulted` or `Suspended`; failed over cleanly.
    EndpointFault,
    /// Explicit route or preferred endpoint selection by host/user policy.
    UserSelect,
    /// Failover from an explicit or dual-mirror endpoint loss.
    Failover,
    /// Configuration restored from serialized `CRNAUD01` state.
    CodecRestore,
}

impl RouteChangeReason {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::HotplugConnect => "hotplug_connect",
            Self::HotplugDisconnect => "hotplug_disconnect",
            Self::EndpointFault => "endpoint_fault",
            Self::UserSelect => "user_select",
            Self::Failover => "failover",
            Self::CodecRestore => "codec_restore",
        }
    }
}

/// One resolved playback mixing route from a stream to an output endpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixRouteEntry {
    /// Source playback stream ID.
    pub stream_id: StreamId,
    /// Target output endpoint ID.
    pub endpoint_id: EndpointId,
    /// Effective route gain percentage (`0..=MAX_STREAM_GAIN_PCT`) including endpoint & ducking.
    pub effective_gain_pct: u16,
    /// `true` when this route delivers the mirrored secondary copy in [`OutputRouteMode::DualMirror`].
    pub is_mirror_secondary: bool,
    /// `true` when communication ducking attenuated this stream's gain.
    pub ducked: bool,
}

/// Per-sink summary inside a computed [`MixPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SinkMixSummary {
    /// Output endpoint ID.
    pub endpoint_id: EndpointId,
    /// Endpoint class.
    pub class: EndpointClass,
    /// Number of unmuted active streams mixed into this sink.
    pub active_stream_count: u8,
    /// Effective sink gain ceiling percentage (`0..=100`).
    pub sink_gain_pct: u8,
    /// `true` if sink is receiving the secondary mirror leg.
    pub mirror_secondary: bool,
}

/// One resolved capture route from an input endpoint to a capture stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureRouteEntry {
    /// Destination capture stream ID.
    pub stream_id: StreamId,
    /// Owning trust domain (`NativeApp`, `Container`, `System`).
    pub owner: OwnerKind,
    /// Selected input endpoint ID (if any routable input exists).
    pub endpoint_id: Option<EndpointId>,
    /// Effective capture gain percentage (strictly `0` whenever `hardware_mic_mute` is engaged).
    pub effective_gain_pct: u16,
    /// Strictly `true` if silenced by stream mute, hardware mic-mute switch, or missing mic.
    pub silenced: bool,
    /// `true` when silenced specifically because the hardware mic-mute privacy switch is on.
    pub silenced_by_hardware_switch: bool,
}

/// Fixed-capacity mix plan generated with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixPlan {
    /// Configured sample rate in Hz.
    pub sample_rate_hz: u32,
    /// Pacing quantum in frames.
    pub quantum_frames: u16,
    /// Current clock drift compensation in ppm.
    pub drift_ppm: i32,
    /// Live hardware mic-mute privacy switch status.
    pub hardware_mic_mute: bool,
    /// Whether an active unmuted `VoiceCall` stream is triggering ducking.
    pub ducking_active: bool,
    /// Current ramped duck attenuation percentage (`0..=95`).
    pub current_duck_attenuation_pct: u8,
    /// Active default playback route mode (always points only to routable endpoints).
    pub active_output_mode: Option<OutputRouteMode>,
    /// Active default input endpoint.
    pub active_input: Option<EndpointId>,
    /// Number of valid entries in `routes`.
    pub route_count: usize,
    /// Fixed buffer of playback stream-to-sink routes.
    pub routes: [MixRouteEntry; MAX_MIX_ROUTES],
    /// Number of valid entries in `sinks`.
    pub sink_count: usize,
    /// Fixed buffer of per-sink aggregate summaries.
    pub sinks: [SinkMixSummary; MAX_MIX_SINKS],
    /// Number of valid entries in `captures`.
    pub capture_count: usize,
    /// Fixed buffer of capture stream routes.
    pub captures: [CaptureRouteEntry; MAX_CAPTURE_ROUTES],
}

const EMPTY_MIX_ROUTE: MixRouteEntry = MixRouteEntry {
    stream_id: StreamId(0),
    endpoint_id: EndpointId(0),
    effective_gain_pct: 0,
    is_mirror_secondary: false,
    ducked: false,
};

const EMPTY_SINK_SUMMARY: SinkMixSummary = SinkMixSummary {
    endpoint_id: EndpointId(0),
    class: EndpointClass::InternalSpeakers,
    active_stream_count: 0,
    sink_gain_pct: 0,
    mirror_secondary: false,
};

const EMPTY_CAPTURE_ROUTE: CaptureRouteEntry = CaptureRouteEntry {
    stream_id: StreamId(0),
    owner: OwnerKind::System,
    endpoint_id: None,
    effective_gain_pct: 0,
    silenced: true,
    silenced_by_hardware_switch: false,
};

impl MixPlan {
    /// Constructs an empty reusable mix plan on the stack with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            quantum_frames: 256,
            drift_ppm: 0,
            hardware_mic_mute: false,
            ducking_active: false,
            current_duck_attenuation_pct: 0,
            active_output_mode: None,
            active_input: None,
            route_count: 0,
            routes: [EMPTY_MIX_ROUTE; MAX_MIX_ROUTES],
            sink_count: 0,
            sinks: [EMPTY_SINK_SUMMARY; MAX_MIX_SINKS],
            capture_count: 0,
            captures: [EMPTY_CAPTURE_ROUTE; MAX_CAPTURE_ROUTES],
        }
    }

    /// Resets plan entry counts without deallocating or reallocating memory.
    pub fn clear(&mut self) {
        self.route_count = 0;
        self.sink_count = 0;
        self.capture_count = 0;
    }

    /// Slice of resolved playback stream-to-sink routes.
    pub fn routes(&self) -> &[MixRouteEntry] {
        &self.routes[..self.route_count]
    }

    /// Slice of resolved per-sink aggregate summaries.
    pub fn sinks(&self) -> &[SinkMixSummary] {
        &self.sinks[..self.sink_count]
    }

    /// Slice of resolved capture stream routes.
    pub fn captures(&self) -> &[CaptureRouteEntry] {
        &self.captures[..self.capture_count]
    }

    /// Finds the route entry for `(stream_id, endpoint_id)`, if present.
    pub fn route_for(
        &self,
        stream_id: StreamId,
        endpoint_id: EndpointId,
    ) -> Option<&MixRouteEntry> {
        self.routes()
            .iter()
            .find(|r| r.stream_id == stream_id && r.endpoint_id == endpoint_id)
    }

    fn push_route(&mut self, entry: MixRouteEntry, class: EndpointClass, sink_gain_pct: u8) {
        if self.route_count >= MAX_MIX_ROUTES {
            return;
        }
        self.routes[self.route_count] = entry;
        self.route_count += 1;

        for idx in 0..self.sink_count {
            let sink = &mut self.sinks[idx];
            if sink.endpoint_id == entry.endpoint_id {
                if entry.effective_gain_pct > 0 {
                    sink.active_stream_count = sink.active_stream_count.saturating_add(1);
                }
                sink.mirror_secondary |= entry.is_mirror_secondary;
                return;
            }
        }
        if self.sink_count < MAX_MIX_SINKS {
            self.sinks[self.sink_count] = SinkMixSummary {
                endpoint_id: entry.endpoint_id,
                class,
                active_stream_count: u8::from(entry.effective_gain_pct > 0),
                sink_gain_pct,
                mirror_secondary: entry.is_mirror_secondary,
            };
            self.sink_count += 1;
        }
    }

    fn push_capture(&mut self, entry: CaptureRouteEntry) {
        if self.capture_count < MAX_CAPTURE_ROUTES {
            self.captures[self.capture_count] = entry;
            self.capture_count += 1;
        }
    }
}

impl Default for MixPlan {
    fn default() -> Self {
        Self::new()
    }
}

/// Errors returned by [`AudioRouter`] operations and codec decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioRouterError {
    /// Endpoint or stream ID was zero.
    InvalidId,
    /// Endpoint parameters (volume, channels, priority) are out of range.
    InvalidEndpoint,
    /// Route configuration is invalid (unknown, non-routable, wrong direction, or duplicate mirror IDs).
    InvalidRoute,
    /// Stream parameters or direction do not match the requested operation.
    InvalidStream,
    /// Supported endpoint or stream capacity reached.
    CapacityExceeded,
    /// Requested endpoint ID was not found.
    EndpointNotFound,
    /// Requested stream ID was not found.
    StreamNotFound,
    /// Attempted to register an endpoint ID with a mismatched [`EndpointKind`], or duplicate [`StreamId`].
    AlreadyExists,
    /// Caller does not own the target stream and lacks [`OwnerKind::System`] privilege.
    PermissionDenied,
    /// Hardware mic-mute privacy switch forbids capture unmute.
    HardwareMicMuted,
    /// Unsupported sample rate, ducking configuration, or clock parameter.
    InvalidConfig,
    /// Serialized `CRNAUD01` buffer is truncated or has trailing bytes.
    InvalidCodecLength,
    /// Serialized header does not start with `CRNAUD01`.
    BadMagic,
    /// Unsupported wire format version.
    UnsupportedVersion,
    /// CRC32 mismatch in serialized payload.
    ChecksumMismatch,
    /// Reserved byte/bit was non-zero or a decoded enum/value failed range checks.
    CorruptPayload,
}

impl fmt::Display for AudioRouterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId => f.write_str("invalid zero identifier"),
            Self::InvalidEndpoint => f.write_str("invalid audio endpoint configuration"),
            Self::InvalidRoute => f.write_str("invalid or unroutable audio output route"),
            Self::InvalidStream => f.write_str("invalid audio stream configuration"),
            Self::CapacityExceeded => f.write_str("audio router fixed capacity exceeded"),
            Self::EndpointNotFound => f.write_str("audio endpoint not found"),
            Self::StreamNotFound => f.write_str("audio stream not found"),
            Self::AlreadyExists => f.write_str("audio endpoint or stream id conflict"),
            Self::PermissionDenied => f.write_str("caller lacks permission for audio stream"),
            Self::HardwareMicMuted => f.write_str("hardware mic-mute privacy switch engaged"),
            Self::InvalidConfig => f.write_str("invalid audio pacing or ducking configuration"),
            Self::InvalidCodecLength => f.write_str("invalid CRNAUD01 payload length"),
            Self::BadMagic => f.write_str("bad CRNAUD01 codec magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNAUD01 version"),
            Self::ChecksumMismatch => f.write_str("CRNAUD01 CRC32 checksum mismatch"),
            Self::CorruptPayload => f.write_str("corrupt or out-of-range CRNAUD01 payload"),
        }
    }
}

/// Decoded mirror intent persisted alongside endpoint preferences in `CRNAUD01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PersistedMirrorConfig {
    /// Intended primary output sink ID (`0` when unset).
    pub primary: EndpointId,
    /// Intended secondary output sink ID (`0` when unset).
    pub secondary: EndpointId,
    /// Mirror attenuation scale on secondary (`0..=100`).
    pub secondary_gain_pct: u8,
}

/// Snapshot of system router policy suitable for status endpoints and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouterStatusSnapshot {
    /// Count of registered endpoints currently routable (`Preferred` or `Available`).
    pub routable_endpoints: usize,
    /// Total registered endpoints.
    pub total_endpoints: usize,
    /// Count of registered active streams.
    pub active_streams: usize,
    /// Currently selected output topology.
    pub active_output_mode: Option<OutputRouteMode>,
    /// Currently selected primary output endpoint ID.
    pub active_output: Option<EndpointId>,
    /// Currently selected input endpoint ID.
    pub active_input: Option<EndpointId>,
    /// Hardware mic-mute privacy switch state.
    pub hardware_mic_mute: bool,
    /// Current ramped ducking attenuation percentage (`0..=95`).
    pub duck_attenuation_pct: u8,
    /// Cumulative seamless failovers triggered by disconnect/fault events.
    pub failover_count: u64,
    /// Reason for the most recent route transition.
    pub last_route_reason: RouteChangeReason,
    /// Pacing and underrun telemetry.
    pub pacing: PacingTelemetry,
}

/// Unified hotplug audio router, per-app stream mixer, and VR/speakers sink arbiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioRouter {
    endpoints: [Option<AudioEndpoint>; MAX_ENDPOINTS],
    streams: [Option<AudioStream>; MAX_STREAMS],
    ep_used_mask: u32,
    stream_used_mask: u32,
    voice_call_active_mask: u32,
    preferred_output: Option<EndpointId>,
    preferred_input: Option<EndpointId>,
    active_output_mode: Option<OutputRouteMode>,
    active_input: Option<EndpointId>,
    desired_mirror: Option<PersistedMirrorConfig>,
    ducking_cfg: DuckingConfig,
    duck_attenuation_pct: u8,
    hardware_mic_mute: bool,
    pacing: PacingTelemetry,
    failover_count: u64,
    last_route_reason: RouteChangeReason,
}

impl AudioRouter {
    /// Creates an empty [`AudioRouter`] with fixed inline capacity and zero heap allocations.
    pub const fn new() -> Self {
        Self {
            endpoints: [None; MAX_ENDPOINTS],
            streams: [None; MAX_STREAMS],
            ep_used_mask: 0,
            stream_used_mask: 0,
            voice_call_active_mask: 0,
            preferred_output: None,
            preferred_input: None,
            active_output_mode: None,
            active_input: None,
            desired_mirror: None,
            ducking_cfg: DuckingConfig::default_const(),
            duck_attenuation_pct: 0,
            hardware_mic_mute: false,
            pacing: PacingTelemetry::new(),
            failover_count: 0,
            last_route_reason: RouteChangeReason::Initial,
        }
    }

    #[inline]
    fn refresh_ep_mask(&mut self, slot: usize) {
        let bit = 1u32 << slot;
        if self.endpoints[slot].is_some() {
            self.ep_used_mask |= bit;
        } else {
            self.ep_used_mask &= !bit;
        }
    }

    #[inline]
    fn refresh_stream_masks(&mut self, slot: usize) {
        let bit = 1u32 << slot;
        match self.streams[slot] {
            Some(s) => {
                self.stream_used_mask |= bit;
                if s.active && !s.muted && matches!(s.role, StreamRole::VoiceCall) {
                    self.voice_call_active_mask |= bit;
                } else {
                    self.voice_call_active_mask &= !bit;
                }
            }
            None => {
                self.stream_used_mask &= !bit;
                self.voice_call_active_mask &= !bit;
            }
        }
    }

    /// Registers a newly attached endpoint, updates a matching ID, or replaces a disconnected
    /// endpoint slot of the same direction.
    pub fn connect_endpoint(&mut self, ep: AudioEndpoint) -> Result<(), AudioRouterError> {
        validate_endpoint(&ep)?;
        let prev_output = self.active_output();
        if let Some(slot) = self.find_endpoint_slot(ep.id) {
            let existing = self.endpoints[slot]
                .as_mut()
                .ok_or(AudioRouterError::EndpointNotFound)?;
            let same_kind = existing.kind == ep.kind;
            let replacing_disconnected = existing.state == EndpointState::Disconnected
                && existing.kind.direction() == ep.kind.direction();
            if !same_kind && !replacing_disconnected {
                return Err(AudioRouterError::AlreadyExists);
            }
            let preserved_preferred = existing.state == EndpointState::Preferred
                || self.preferred_output == Some(ep.id)
                || self.preferred_input == Some(ep.id);
            *existing = ep;
            if ep.state == EndpointState::Preferred {
                let id = ep.id;
                let dir = ep.kind.direction();
                self.clear_preferred_flag_for_direction(dir);
                self.endpoints[slot]
                    .as_mut()
                    .ok_or(AudioRouterError::EndpointNotFound)?
                    .state = EndpointState::Preferred;
                self.mark_preferred_id(id, dir);
            } else if preserved_preferred && existing.state == EndpointState::Available {
                existing.state = EndpointState::Preferred;
            }
            self.reconcile_routes(RouteChangeReason::HotplugConnect, prev_output);
            return Ok(());
        }

        let free_mask = !self.ep_used_mask;
        if free_mask == 0 {
            return Err(AudioRouterError::CapacityExceeded);
        }
        let free = free_mask.trailing_zeros() as usize;
        let mut stored = ep;
        if ep.state == EndpointState::Preferred {
            self.clear_preferred_flag_for_direction(ep.kind.direction());
            self.mark_preferred_id(ep.id, ep.kind.direction());
        } else if (self.preferred_output == Some(ep.id) || self.preferred_input == Some(ep.id))
            && stored.state == EndpointState::Available
        {
            stored.state = EndpointState::Preferred;
        }
        self.endpoints[free] = Some(stored);
        self.refresh_ep_mask(free);
        self.reconcile_routes(RouteChangeReason::HotplugConnect, prev_output);
        Ok(())
    }

    /// Marks an endpoint `Disconnected` and seamlessly fails over active playback/capture routes.
    pub fn disconnect_endpoint(&mut self, id: EndpointId) -> Result<(), AudioRouterError> {
        self.set_endpoint_state(id, EndpointState::Disconnected)
    }

    /// Removes a disconnected endpoint entry completely from the registry.
    pub fn remove_endpoint(&mut self, id: EndpointId) -> Result<(), AudioRouterError> {
        let prev_output = self.active_output();
        let slot = self
            .find_endpoint_slot(id)
            .ok_or(AudioRouterError::EndpointNotFound)?;
        self.endpoints[slot] = None;
        self.refresh_ep_mask(slot);
        if self.preferred_output == Some(id) {
            self.preferred_output = None;
        }
        if self.preferred_input == Some(id) {
            self.preferred_input = None;
        }
        self.reconcile_routes(RouteChangeReason::HotplugDisconnect, prev_output);
        Ok(())
    }

    /// Updates endpoint live state (`Preferred`, `Available`, `Suspended`, `Faulted`, `Disconnected`)
    /// and reconciles active routes cleanly with zero dangling sink IDs.
    pub fn set_endpoint_state(
        &mut self,
        id: EndpointId,
        state: EndpointState,
    ) -> Result<(), AudioRouterError> {
        let prev_output = self.active_output();
        let slot = self
            .find_endpoint_slot(id)
            .ok_or(AudioRouterError::EndpointNotFound)?;
        let direction = self.endpoints[slot]
            .as_ref()
            .ok_or(AudioRouterError::EndpointNotFound)?
            .kind
            .direction();
        match state {
            EndpointState::Preferred => {
                self.clear_preferred_flag_for_direction(direction);
                self.mark_preferred_id(id, direction);
            }
            EndpointState::Available => {
                if self.preferred_output == Some(id) {
                    self.preferred_output = None;
                }
                if self.preferred_input == Some(id) {
                    self.preferred_input = None;
                }
            }
            EndpointState::Suspended | EndpointState::Faulted | EndpointState::Disconnected => {}
        }
        self.endpoints[slot]
            .as_mut()
            .ok_or(AudioRouterError::EndpointNotFound)?
            .state = state;
        let reason = match state {
            EndpointState::Preferred => RouteChangeReason::UserSelect,
            EndpointState::Available => RouteChangeReason::HotplugConnect,
            EndpointState::Disconnected => RouteChangeReason::HotplugDisconnect,
            EndpointState::Faulted | EndpointState::Suspended => RouteChangeReason::EndpointFault,
        };
        self.reconcile_routes(reason, prev_output);
        Ok(())
    }

    /// Updates endpoint linear volume (`0..=100`) and mute flag.
    pub fn set_endpoint_volume(
        &mut self,
        id: EndpointId,
        volume_pct: u8,
        muted: bool,
    ) -> Result<(), AudioRouterError> {
        if volume_pct > 100 {
            return Err(AudioRouterError::InvalidEndpoint);
        }
        let ep = self.endpoint_mut(id)?;
        ep.volume_pct = volume_pct;
        ep.muted = muted;
        Ok(())
    }

    /// Returns a read-only view of an endpoint by ID.
    pub fn endpoint(&self, id: EndpointId) -> Option<&AudioEndpoint> {
        self.find_endpoint_slot(id)
            .and_then(|idx| self.endpoints[idx].as_ref())
    }

    /// Explicitly configures [`OutputRouteMode`] (`SingleActive` or `DualMirror`), validating
    /// that all referenced sinks exist, are outputs, and are currently routable.
    pub fn set_route_mode(&mut self, mode: OutputRouteMode) -> Result<(), AudioRouterError> {
        match mode {
            OutputRouteMode::SingleActive(id) => {
                let ep = self.endpoint(id).ok_or(AudioRouterError::InvalidRoute)?;
                if !ep.kind.is_output() || !ep.state.is_routable() {
                    return Err(AudioRouterError::InvalidRoute);
                }
                self.desired_mirror = None;
                self.set_endpoint_state(id, EndpointState::Preferred)?;
                self.active_output_mode = Some(OutputRouteMode::SingleActive(id));
                self.last_route_reason = RouteChangeReason::UserSelect;
                Ok(())
            }
            OutputRouteMode::DualMirror {
                primary,
                secondary,
                secondary_gain_pct,
            } => {
                if primary == secondary || secondary_gain_pct > 100 {
                    return Err(AudioRouterError::InvalidRoute);
                }
                let p_ep = self
                    .endpoint(primary)
                    .ok_or(AudioRouterError::InvalidRoute)?;
                let s_ep = self
                    .endpoint(secondary)
                    .ok_or(AudioRouterError::InvalidRoute)?;
                if !p_ep.kind.is_output()
                    || !p_ep.state.is_routable()
                    || !s_ep.kind.is_output()
                    || !s_ep.state.is_routable()
                {
                    return Err(AudioRouterError::InvalidRoute);
                }
                self.desired_mirror = Some(PersistedMirrorConfig {
                    primary,
                    secondary,
                    secondary_gain_pct,
                });
                self.active_output_mode = Some(mode);
                self.last_route_reason = RouteChangeReason::UserSelect;
                Ok(())
            }
        }
    }

    /// Actively resolved output route mode (`None` only when zero output endpoints are routable).
    pub const fn route_mode(&self) -> Option<OutputRouteMode> {
        self.active_output_mode
    }

    /// Currently active primary output endpoint ID.
    pub const fn active_output(&self) -> Option<EndpointId> {
        match self.active_output_mode {
            Some(OutputRouteMode::SingleActive(id)) => Some(id),
            Some(OutputRouteMode::DualMirror { primary, .. }) => Some(primary),
            None => None,
        }
    }

    /// Currently active input microphone endpoint ID.
    pub const fn active_input(&self) -> Option<EndpointId> {
        self.active_input
    }

    /// Explicitly selects a preferred routable input microphone endpoint.
    pub fn set_preferred_input(&mut self, id: EndpointId) -> Result<(), AudioRouterError> {
        let ep = self.endpoint(id).ok_or(AudioRouterError::InvalidRoute)?;
        if !ep.kind.is_input() || !ep.state.is_routable() {
            return Err(AudioRouterError::InvalidRoute);
        }
        self.set_endpoint_state(id, EndpointState::Preferred)
    }

    /// Registers a playback or capture stream, clamping gain to `0..=MAX_STREAM_GAIN_PCT` (`150%`).
    ///
    /// Non-system callers opening an unmuted `Capture` stream while `hardware_mic_mute` is engaged
    /// fail closed with [`AudioRouterError::HardwareMicMuted`].
    pub fn register_stream(&mut self, mut stream: AudioStream) -> Result<(), AudioRouterError> {
        if stream.id.0 == 0 {
            return Err(AudioRouterError::InvalidId);
        }
        if self.find_stream_slot(stream.id).is_some() {
            return Err(AudioRouterError::AlreadyExists);
        }
        if stream.direction == StreamDirection::Capture
            && !stream.muted
            && self.hardware_mic_mute
            && !matches!(stream.owner, OwnerKind::System)
        {
            return Err(AudioRouterError::HardwareMicMuted);
        }
        stream.gain_pct = stream.gain_pct.min(MAX_STREAM_GAIN_PCT);
        if stream.direction == StreamDirection::Capture && self.hardware_mic_mute {
            stream.muted = true;
        }
        let free_mask = !self.stream_used_mask;
        if free_mask == 0 {
            return Err(AudioRouterError::CapacityExceeded);
        }
        let free = free_mask.trailing_zeros() as usize;
        self.streams[free] = Some(stream);
        self.refresh_stream_masks(free);
        Ok(())
    }

    /// Unregisters a stream by ID.
    pub fn unregister_stream(&mut self, id: StreamId) -> Result<(), AudioRouterError> {
        let slot = self
            .find_stream_slot(id)
            .ok_or(AudioRouterError::StreamNotFound)?;
        self.streams[slot] = None;
        self.refresh_stream_masks(slot);
        Ok(())
    }

    /// Returns a read-only view of a stream by ID.
    pub fn stream(&self, id: StreamId) -> Option<&AudioStream> {
        self.find_stream_slot(id)
            .and_then(|idx| self.streams[idx].as_ref())
    }

    /// Updates stream gain percentage (clamped `0..=150%`), enforcing owner access control.
    pub fn set_stream_gain_as(
        &mut self,
        caller: OwnerKind,
        id: StreamId,
        gain_pct: u16,
    ) -> Result<u16, AudioRouterError> {
        let (_, stream) = self.stream_slot_mut_checked(caller, id)?;
        stream.gain_pct = gain_pct.min(MAX_STREAM_GAIN_PCT);
        Ok(stream.gain_pct)
    }

    /// Updates stream mute state, enforcing ownership and hardware mic-mute privacy invariant.
    pub fn set_stream_muted_as(
        &mut self,
        caller: OwnerKind,
        id: StreamId,
        muted: bool,
    ) -> Result<(), AudioRouterError> {
        let hw_mic_mute = self.hardware_mic_mute;
        let (slot, stream) = self.stream_slot_mut_checked(caller, id)?;
        if stream.direction == StreamDirection::Capture && !muted && hw_mic_mute {
            return Err(AudioRouterError::HardwareMicMuted);
        }
        stream.muted = muted;
        self.refresh_stream_masks(slot);
        Ok(())
    }

    /// Updates stream active/idle state, enforcing ownership.
    pub fn set_stream_active_as(
        &mut self,
        caller: OwnerKind,
        id: StreamId,
        active: bool,
    ) -> Result<(), AudioRouterError> {
        let (slot, stream) = self.stream_slot_mut_checked(caller, id)?;
        stream.active = active;
        self.refresh_stream_masks(slot);
        Ok(())
    }

    /// Updates stream routing target override, enforcing ownership.
    pub fn set_stream_target_as(
        &mut self,
        caller: OwnerKind,
        id: StreamId,
        target: StreamTarget,
    ) -> Result<(), AudioRouterError> {
        let (_, stream) = self.stream_slot_mut_checked(caller, id)?;
        stream.target = target;
        Ok(())
    }

    /// Toggles the privileged hardware mic-mute privacy switch.
    ///
    /// When enabled, every capture stream is forcibly silenced at the router boundary and all
    /// guest/container unmute attempts fail closed until hardware mute is cleared.
    pub fn set_hardware_mic_mute(&mut self, muted: bool) {
        self.hardware_mic_mute = muted;
    }

    /// Returns whether the hardware mic-mute privacy switch is currently engaged.
    pub const fn hardware_mic_mute(&self) -> bool {
        self.hardware_mic_mute
    }

    /// Configures communication ducking parameters.
    pub fn set_ducking_config(&mut self, cfg: DuckingConfig) -> Result<(), AudioRouterError> {
        if cfg.duck_pct > MAX_DUCK_PCT || cfg.attack_step_pct == 0 || cfg.release_step_pct == 0 {
            return Err(AudioRouterError::InvalidConfig);
        }
        self.ducking_cfg = cfg;
        if !cfg.enabled {
            self.duck_attenuation_pct = 0;
        } else if self.duck_attenuation_pct > cfg.duck_pct {
            self.duck_attenuation_pct = cfg.duck_pct;
        }
        Ok(())
    }

    /// Current communication ducking configuration.
    pub const fn ducking_config(&self) -> DuckingConfig {
        self.ducking_cfg
    }

    /// Current ramped duck attenuation percentage (`0..=MAX_DUCK_PCT`).
    pub const fn duck_attenuation_pct(&self) -> u8 {
        self.duck_attenuation_pct
    }

    /// Returns `true` when at least one active, unmuted `VoiceCall` playback/capture stream exists.
    #[inline]
    pub fn voice_call_active(&self) -> bool {
        self.voice_call_active_mask != 0
    }

    /// Sets sample rate (`44_100`, `48_000`, `96_000`), quantum, and clamped drift ppm.
    pub fn configure_pacing(
        &mut self,
        sample_rate_hz: u32,
        quantum: AudioQuantum,
        drift_ppm: i32,
    ) -> Result<(), AudioRouterError> {
        if !matches!(sample_rate_hz, 44_100 | 48_000 | 96_000) {
            return Err(AudioRouterError::InvalidConfig);
        }
        self.pacing.sample_rate_hz = sample_rate_hz;
        self.pacing.quantum = quantum;
        self.pacing.drift_ppm = drift_ppm.clamp(-MAX_DRIFT_PPM, MAX_DRIFT_PPM);
        Ok(())
    }

    /// Sets active audio quantum preset (`128`, `256`, or `512` frames).
    pub fn set_quantum(&mut self, quantum: AudioQuantum) {
        self.pacing.quantum = quantum;
    }

    /// Advances one pacing quantum: ramps communication ducking attack/release and updates
    /// underrun/glitch recovery telemetry with zero heap allocations.
    pub fn tick_quantum(&mut self, had_underrun: bool, jitter_us: u32) {
        self.pacing.total_quanta = self.pacing.total_quanta.saturating_add(1);
        if jitter_us > self.pacing.max_observed_jitter_us {
            self.pacing.max_observed_jitter_us = jitter_us;
        }
        let half_period_us = self.pacing.quantum.period_us(self.pacing.sample_rate_hz) / 2;
        if had_underrun {
            self.pacing.underruns = self.pacing.underruns.saturating_add(1);
            self.pacing.glitches = self.pacing.glitches.saturating_add(1);
            self.pacing.consecutive_underruns = self.pacing.consecutive_underruns.saturating_add(1);
        } else {
            if jitter_us > half_period_us && half_period_us > 0 {
                self.pacing.glitches = self.pacing.glitches.saturating_add(1);
            }
            if self.pacing.consecutive_underruns > 0 {
                self.pacing.consecutive_underruns = 0;
                self.pacing.recovery_count = self.pacing.recovery_count.saturating_add(1);
            }
        }
        self.step_ducking();
    }

    /// Advances only communication ducking attack/release by one step without advancing quantum counters.
    pub fn step_ducking(&mut self) {
        if !self.ducking_cfg.enabled {
            self.duck_attenuation_pct = 0;
            return;
        }
        if self.voice_call_active() {
            let next = self
                .duck_attenuation_pct
                .saturating_add(self.ducking_cfg.attack_step_pct);
            self.duck_attenuation_pct = next.min(self.ducking_cfg.duck_pct);
        } else {
            self.duck_attenuation_pct = self
                .duck_attenuation_pct
                .saturating_sub(self.ducking_cfg.release_step_pct);
        }
    }

    /// Populates `plan` in place with zero heap allocations.
    pub fn plan_mix_into(&self, plan: &mut MixPlan) {
        plan.clear();
        plan.sample_rate_hz = self.pacing.sample_rate_hz;
        plan.quantum_frames = self.pacing.quantum.frames();
        plan.drift_ppm = self.pacing.drift_ppm;
        plan.hardware_mic_mute = self.hardware_mic_mute;
        plan.ducking_active = self.ducking_cfg.enabled && self.voice_call_active();
        plan.current_duck_attenuation_pct = self.duck_attenuation_pct;
        plan.active_output_mode = self.active_output_mode;
        plan.active_input = self.active_input;

        let default_out_id = self.active_output();
        let default_out_ep = default_out_id.and_then(|id| self.endpoint(id));
        let mirror_secondary_ep = match self.active_output_mode {
            Some(OutputRouteMode::DualMirror { secondary, .. }) => self.endpoint(secondary),
            _ => None,
        };
        let default_in_ep = self.active_input.and_then(|id| self.endpoint(id));

        let mut smask = self.stream_used_mask;
        while smask != 0 {
            let slot = smask.trailing_zeros() as usize;
            smask &= smask - 1;
            let Some(stream) = self.streams[slot].as_ref() else {
                continue;
            };
            match stream.direction {
                StreamDirection::Playback => {
                    self.plan_playback_stream(stream, default_out_ep, mirror_secondary_ep, plan)
                }
                StreamDirection::Capture => self.plan_capture_stream(stream, default_in_ep, plan),
            }
        }
    }

    /// Convenience wrapper returning a stack-allocated [`MixPlan`] (zero heap allocations).
    pub fn plan_mix(&self) -> MixPlan {
        let mut plan = MixPlan::new();
        self.plan_mix_into(&mut plan);
        plan
    }

    /// Filters a capture S16LE slice in place, zeroing every sample if `hardware_mic_mute` is engaged
    /// or no routable input endpoint exists. Performs zero heap allocations.
    pub fn filter_capture_s16le(&self, samples: &mut [i16]) {
        if self.hardware_mic_mute {
            samples.fill(0);
            return;
        }
        let Some(input_id) = self.active_input else {
            samples.fill(0);
            return;
        };
        let Some(ep) = self.endpoint(input_id) else {
            samples.fill(0);
            return;
        };
        if ep.muted || ep.volume_pct == 0 || !ep.state.is_routable() {
            samples.fill(0);
            return;
        }
        if ep.volume_pct < 100 {
            let pct = i32::from(ep.volume_pct);
            for s in samples.iter_mut() {
                *s = ((i32::from(*s) * pct + 50) / 100) as i16;
            }
        }
    }

    /// Returns a point-in-time [`RouterStatusSnapshot`].
    pub fn snapshot(&self) -> RouterStatusSnapshot {
        let total_endpoints = self.ep_used_mask.count_ones() as usize;
        let mut routable_endpoints = 0usize;
        let mut emask = self.ep_used_mask;
        while emask != 0 {
            let idx = emask.trailing_zeros() as usize;
            emask &= emask - 1;
            if let Some(ep) = &self.endpoints[idx]
                && ep.state.is_routable()
            {
                routable_endpoints += 1;
            }
        }
        let mut active_streams = 0usize;
        let mut smask = self.stream_used_mask;
        while smask != 0 {
            let idx = smask.trailing_zeros() as usize;
            smask &= smask - 1;
            if let Some(s) = &self.streams[idx]
                && s.active
            {
                active_streams += 1;
            }
        }
        RouterStatusSnapshot {
            routable_endpoints,
            total_endpoints,
            active_streams,
            active_output_mode: self.active_output_mode,
            active_output: self.active_output(),
            active_input: self.active_input,
            hardware_mic_mute: self.hardware_mic_mute,
            duck_attenuation_pct: self.duck_attenuation_pct,
            failover_count: self.failover_count,
            last_route_reason: self.last_route_reason,
            pacing: self.pacing,
        }
    }

    /// Current pacing and underrun telemetry.
    pub const fn pacing(&self) -> PacingTelemetry {
        self.pacing
    }

    /// Number of seamless failover events recorded over this router's lifetime.
    pub const fn failover_count(&self) -> u64 {
        self.failover_count
    }

    /// Exact encoded `CRNAUD01` wire byte length for the current endpoint configuration.
    pub fn encoded_codec_len(&self) -> usize {
        let ep_count = self.ep_used_mask.count_ones() as usize;
        CODEC_HEADER_LEN + ep_count * CODEC_ENDPOINT_LEN + CODEC_CRC_LEN
    }

    fn emit_codec_body(&self, mut sink: impl FnMut(&[u8])) {
        let ep_count = self.ep_used_mask.count_ones() as u16;
        let (mirror_p, mirror_s, mirror_gain, mirror_flag) = match self.desired_mirror {
            Some(m) => (m.primary.0, m.secondary.0, m.secondary_gain_pct, 1u16 << 2),
            None => (0, 0, 0, 0),
        };
        let flags: u16 = u16::from(self.hardware_mic_mute)
            | (u16::from(self.ducking_cfg.enabled) << 1)
            | mirror_flag;

        let mut hdr = [0u8; CODEC_HEADER_LEN];
        hdr[0..8].copy_from_slice(AUDIO_ROUTER_CODEC_MAGIC);
        hdr[8..10].copy_from_slice(&AUDIO_ROUTER_CODEC_VERSION.to_le_bytes());
        hdr[10..12].copy_from_slice(&flags.to_le_bytes());
        hdr[12..16].copy_from_slice(&self.preferred_output.map_or(0, |id| id.0).to_le_bytes());
        hdr[16..20].copy_from_slice(&self.preferred_input.map_or(0, |id| id.0).to_le_bytes());
        hdr[20..24].copy_from_slice(&mirror_p.to_le_bytes());
        hdr[24..28].copy_from_slice(&mirror_s.to_le_bytes());
        hdr[28] = mirror_gain;
        hdr[29] = self.ducking_cfg.duck_pct;
        hdr[30] = self.ducking_cfg.attack_step_pct;
        hdr[31] = self.ducking_cfg.release_step_pct;
        hdr[32] = self.pacing.quantum.wire_tag();
        hdr[33] = 0;
        hdr[34..36].copy_from_slice(&ep_count.to_le_bytes());
        hdr[36..40].copy_from_slice(&self.pacing.sample_rate_hz.to_le_bytes());
        hdr[40..44].copy_from_slice(&(self.pacing.drift_ppm as u32).to_le_bytes());
        sink(&hdr);

        let mut emask = self.ep_used_mask;
        while emask != 0 {
            let idx = emask.trailing_zeros() as usize;
            emask &= emask - 1;
            let Some(ep) = &self.endpoints[idx] else {
                continue;
            };
            let (kind_tag, bus, param) = encode_endpoint_kind(ep.kind);
            let pref_flags: u8 =
                u8::from(ep.muted) | (u8::from(ep.state == EndpointState::Preferred) << 1);
            let mut rec = [0u8; CODEC_ENDPOINT_LEN];
            rec[0..4].copy_from_slice(&ep.id.0.to_le_bytes());
            rec[4] = kind_tag;
            rec[5] = ep.volume_pct;
            rec[6] = pref_flags;
            rec[7] = bus;
            rec[8..12].copy_from_slice(&param.to_le_bytes());
            sink(&rec);
        }
    }

    /// Computes the `CRNAUD01` IEEE CRC32 digest on the stack with zero heap allocations.
    pub fn codec_crc32(&self) -> u32 {
        let mut crc = 0u32;
        self.emit_codec_body(|chunk| {
            crc = crc32_ieee_update(crc, chunk);
        });
        crc
    }

    /// Encodes persistent preferences directly into caller-owned `out` (`out.clear()` first)
    /// with zero heap allocations when `out` has capacity for [`Self::encoded_codec_len`].
    pub fn encode_codec_into(&self, out: &mut Vec<u8>) {
        let total = self.encoded_codec_len();
        out.clear();
        out.reserve(total);
        self.emit_codec_body(|chunk| out.extend_from_slice(chunk));
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        debug_assert_eq!(out.len(), total);
    }

    /// Encodes persistent preferences and per-endpoint levels into a `CRNAUD01` frame with CRC32.
    pub fn encode_codec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_codec_len());
        self.encode_codec_into(&mut out);
        out
    }

    /// Validates and restores settings from a serialized `CRNAUD01` payload atomically.
    ///
    /// Rejects truncated, overlong, corrupt, bad-magic, bad-version, bad-CRC, or out-of-range
    /// inputs without mutating existing router state.
    pub fn apply_codec(
        &mut self,
        bytes: &[u8],
    ) -> Result<Option<PersistedMirrorConfig>, AudioRouterError> {
        let decoded = decode_codec_payload(bytes)?;
        let prev_output = self.active_output();

        self.hardware_mic_mute = decoded.hardware_mic_mute;
        self.ducking_cfg = decoded.ducking_cfg;
        if !self.ducking_cfg.enabled {
            self.duck_attenuation_pct = 0;
        }
        self.pacing.sample_rate_hz = decoded.sample_rate_hz;
        self.pacing.quantum = decoded.quantum;
        self.pacing.drift_ppm = decoded.drift_ppm;
        self.preferred_output = decoded.preferred_output;
        self.preferred_input = decoded.preferred_input;
        self.desired_mirror = decoded.mirror;

        for pref in decoded.records.iter().flatten() {
            if let Some(ep) = self.endpoint_mut_opt(pref.id)
                && ep.kind == pref.kind
            {
                ep.volume_pct = pref.volume_pct;
                ep.muted = pref.muted;
                if pref.preferred && ep.state == EndpointState::Available {
                    ep.state = EndpointState::Preferred;
                }
            }
        }
        self.reconcile_routes(RouteChangeReason::CodecRestore, prev_output);
        Ok(self.desired_mirror)
    }

    fn plan_playback_stream(
        &self,
        stream: &AudioStream,
        default_out_ep: Option<&AudioEndpoint>,
        mirror_secondary_ep: Option<&AudioEndpoint>,
        plan: &mut MixPlan,
    ) {
        if !stream.active || stream.muted || stream.gain_pct == 0 {
            return;
        }
        let ducked = self.duck_attenuation_pct > 0
            && matches!(stream.role, StreamRole::Media | StreamRole::GameVr);
        let stream_pct = if ducked {
            let retain = u32::from(100u8.saturating_sub(self.duck_attenuation_pct));
            (u32::from(stream.gain_pct) * retain + 50) / 100
        } else {
            u32::from(stream.gain_pct)
        };
        if stream_pct == 0 {
            return;
        }

        let chosen_ep = self.resolve_stream_sink_ep(stream.target, default_out_ep);
        match (chosen_ep, self.active_output_mode) {
            (
                Some(primary_ep),
                Some(OutputRouteMode::DualMirror {
                    primary,
                    secondary_gain_pct,
                    ..
                }),
            ) if primary_ep.id == primary => {
                emit_playback_leg(
                    primary_ep,
                    PlaybackLeg {
                        stream_id: stream.id,
                        stream_pct,
                        mirror_scale_pct: 100,
                        is_mirror_secondary: false,
                        ducked,
                    },
                    plan,
                );
                if let Some(sec_ep) = mirror_secondary_ep {
                    emit_playback_leg(
                        sec_ep,
                        PlaybackLeg {
                            stream_id: stream.id,
                            stream_pct,
                            mirror_scale_pct: secondary_gain_pct,
                            is_mirror_secondary: true,
                            ducked,
                        },
                        plan,
                    );
                }
            }
            (Some(ep), _) => {
                emit_playback_leg(
                    ep,
                    PlaybackLeg {
                        stream_id: stream.id,
                        stream_pct,
                        mirror_scale_pct: 100,
                        is_mirror_secondary: false,
                        ducked,
                    },
                    plan,
                );
            }
            (None, _) => {}
        }
    }

    fn plan_capture_stream(
        &self,
        stream: &AudioStream,
        default_in_ep: Option<&AudioEndpoint>,
        plan: &mut MixPlan,
    ) {
        if !stream.active {
            return;
        }
        let input_ep = stream
            .capture_endpoint
            .and_then(|id| self.endpoint(id))
            .filter(|ep| ep.kind.is_input() && ep.state.is_routable())
            .or(default_in_ep);

        let ep_id = input_ep.map(|ep| ep.id);
        let ep_gain = input_ep.map_or(0, |ep| if ep.muted { 0 } else { ep.volume_pct });

        if self.hardware_mic_mute {
            plan.push_capture(CaptureRouteEntry {
                stream_id: stream.id,
                owner: stream.owner,
                endpoint_id: ep_id,
                effective_gain_pct: 0,
                silenced: true,
                silenced_by_hardware_switch: true,
            });
            return;
        }
        let silenced = stream.muted || stream.gain_pct == 0 || ep_gain == 0 || ep_id.is_none();
        let eff = if silenced {
            0
        } else {
            ((u32::from(stream.gain_pct) * u32::from(ep_gain) + 50) / 100)
                .clamp(1, u32::from(MAX_STREAM_GAIN_PCT)) as u16
        };
        plan.push_capture(CaptureRouteEntry {
            stream_id: stream.id,
            owner: stream.owner,
            endpoint_id: ep_id,
            effective_gain_pct: eff,
            silenced,
            silenced_by_hardware_switch: false,
        });
    }

    fn resolve_stream_sink_ep<'a>(
        &'a self,
        target: StreamTarget,
        default_out_ep: Option<&'a AudioEndpoint>,
    ) -> Option<&'a AudioEndpoint> {
        let override_match = match target {
            StreamTarget::Default => None,
            StreamTarget::Endpoint(id) => self
                .endpoint(id)
                .filter(|ep| ep.kind.is_output() && ep.state.is_routable()),
            StreamTarget::PreferClass(class) => self
                .best_output_of_class(class)
                .and_then(|id| self.endpoint(id)),
        };
        override_match.or(default_out_ep)
    }

    fn best_output_of_class(&self, class: EndpointClass) -> Option<EndpointId> {
        self.best_endpoint(EndpointDirection::Output, Some(class))
    }

    fn best_endpoint(
        &self,
        dir: EndpointDirection,
        filter_class: Option<EndpointClass>,
    ) -> Option<EndpointId> {
        let mut best: Option<(u8, u16, u32)> = None;
        let mut emask = self.ep_used_mask;
        while emask != 0 {
            let idx = emask.trailing_zeros() as usize;
            emask &= emask - 1;
            let Some(ep) = &self.endpoints[idx] else {
                continue;
            };
            if ep.kind.direction() != dir || !ep.state.is_routable() {
                continue;
            }
            if let Some(cls) = filter_class
                && ep.kind.class() != cls
            {
                continue;
            }
            let key = (ep.state.selection_rank(), ep.priority, ep.id.0);
            let better = match best {
                None => true,
                Some(cur) => {
                    (key.0, key.1) > (cur.0, cur.1)
                        || ((key.0, key.1) == (cur.0, cur.1) && key.2 < cur.2)
                }
            };
            if better {
                best = Some(key);
            }
        }
        best.map(|(_, _, id)| EndpointId(id))
    }

    fn reconcile_routes(&mut self, reason: RouteChangeReason, prev_output: Option<EndpointId>) {
        // Restore DualMirror if desired mirror pair is healthy and routable.
        if let Some(mirror) = self.desired_mirror
            && self.is_routable_output(mirror.primary)
            && self.is_routable_output(mirror.secondary)
        {
            self.active_output_mode = Some(OutputRouteMode::DualMirror {
                primary: mirror.primary,
                secondary: mirror.secondary,
                secondary_gain_pct: mirror.secondary_gain_pct,
            });
        } else {
            // Preserve healthy mirror leg when one half disconnects/faults, else pick best output.
            let next_output = match self.active_output_mode {
                Some(OutputRouteMode::DualMirror {
                    primary, secondary, ..
                }) => {
                    if self.is_routable_output(primary) {
                        Some(primary)
                    } else if self.is_routable_output(secondary) {
                        Some(secondary)
                    } else {
                        self.best_endpoint(EndpointDirection::Output, None)
                    }
                }
                _ => self.best_endpoint(EndpointDirection::Output, None),
            };
            self.active_output_mode = next_output.map(OutputRouteMode::SingleActive);
        }

        let new_output = self.active_output();
        if prev_output.is_some()
            && prev_output != new_output
            && matches!(
                reason,
                RouteChangeReason::HotplugDisconnect
                    | RouteChangeReason::EndpointFault
                    | RouteChangeReason::Failover
            )
            && new_output.is_some()
        {
            self.failover_count = self.failover_count.saturating_add(1);
            self.last_route_reason = RouteChangeReason::Failover;
        } else if prev_output != new_output || matches!(reason, RouteChangeReason::CodecRestore) {
            self.last_route_reason = reason;
        }

        self.active_input = self.best_endpoint(EndpointDirection::Input, None);
    }

    fn is_routable_output(&self, id: EndpointId) -> bool {
        self.endpoint(id)
            .is_some_and(|ep| ep.kind.is_output() && ep.state.is_routable())
    }

    fn find_endpoint_slot(&self, id: EndpointId) -> Option<usize> {
        let mut emask = self.ep_used_mask;
        while emask != 0 {
            let idx = emask.trailing_zeros() as usize;
            emask &= emask - 1;
            if self.endpoints[idx].is_some_and(|ep| ep.id == id) {
                return Some(idx);
            }
        }
        None
    }

    fn endpoint_mut(&mut self, id: EndpointId) -> Result<&mut AudioEndpoint, AudioRouterError> {
        let slot = self
            .find_endpoint_slot(id)
            .ok_or(AudioRouterError::EndpointNotFound)?;
        self.endpoints[slot]
            .as_mut()
            .ok_or(AudioRouterError::EndpointNotFound)
    }

    fn endpoint_mut_opt(&mut self, id: EndpointId) -> Option<&mut AudioEndpoint> {
        let slot = self.find_endpoint_slot(id)?;
        self.endpoints[slot].as_mut()
    }

    fn clear_preferred_flag_for_direction(&mut self, dir: EndpointDirection) {
        let mut emask = self.ep_used_mask;
        while emask != 0 {
            let idx = emask.trailing_zeros() as usize;
            emask &= emask - 1;
            if let Some(ep) = &mut self.endpoints[idx]
                && ep.kind.direction() == dir
                && ep.state == EndpointState::Preferred
            {
                ep.state = EndpointState::Available;
            }
        }
    }

    fn mark_preferred_id(&mut self, id: EndpointId, dir: EndpointDirection) {
        match dir {
            EndpointDirection::Output => self.preferred_output = Some(id),
            EndpointDirection::Input => self.preferred_input = Some(id),
        }
    }

    fn find_stream_slot(&self, id: StreamId) -> Option<usize> {
        let mut smask = self.stream_used_mask;
        while smask != 0 {
            let idx = smask.trailing_zeros() as usize;
            smask &= smask - 1;
            if self.streams[idx].is_some_and(|s| s.id == id) {
                return Some(idx);
            }
        }
        None
    }

    fn stream_slot_mut_checked(
        &mut self,
        caller: OwnerKind,
        id: StreamId,
    ) -> Result<(usize, &mut AudioStream), AudioRouterError> {
        let slot = self
            .find_stream_slot(id)
            .ok_or(AudioRouterError::StreamNotFound)?;
        let stream = self.streams[slot]
            .as_mut()
            .ok_or(AudioRouterError::StreamNotFound)?;
        if !matches!(caller, OwnerKind::System) && stream.owner != caller {
            return Err(AudioRouterError::PermissionDenied);
        }
        Ok((slot, stream))
    }
}

fn emit_playback_leg(ep: &AudioEndpoint, leg: PlaybackLeg, plan: &mut MixPlan) {
    if !ep.kind.is_output() || !ep.state.is_routable() {
        return;
    }
    let sink_gain_pct = if ep.muted {
        0
    } else {
        ((u32::from(ep.volume_pct) * u32::from(leg.mirror_scale_pct) + 50) / 100).min(100) as u8
    };
    let eff = if sink_gain_pct == 0 {
        0
    } else {
        ((leg.stream_pct * u32::from(sink_gain_pct) + 50) / 100)
            .clamp(1, u32::from(MAX_STREAM_GAIN_PCT)) as u16
    };
    plan.push_route(
        MixRouteEntry {
            stream_id: leg.stream_id,
            endpoint_id: ep.id,
            effective_gain_pct: eff,
            is_mirror_secondary: leg.is_mirror_secondary,
            ducked: leg.ducked,
        },
        ep.kind.class(),
        sink_gain_pct,
    );
}

impl Default for AudioRouter {
    fn default() -> Self {
        Self::new()
    }
}

/// Applies smooth integer soft-clipping to a fixed-point summed PCM sample.
///
/// Signals within `±24_576` (`75%` full scale) pass bit-exact; signals between `24_576` and
/// `49_152` saturate monotonically toward `±32_767` with zero wrap-around.
pub const fn apply_soft_clip_s16(sample: i32) -> i16 {
    let abs = sample.unsigned_abs() as i64;
    if abs <= SOFT_CLIP_KNEE_Q15 as i64 {
        return sample as i16;
    }
    let out_abs = if abs >= SOFT_CLIP_MAX_INPUT as i64 {
        PCM_MAX_SAMPLE
    } else {
        // Compress [24_576 .. 49_152] cleanly into [24_576 .. 32_767] using symmetric overshoot curve.
        let over = abs - SOFT_CLIP_KNEE_Q15 as i64;
        let span = (SOFT_CLIP_MAX_INPUT - SOFT_CLIP_KNEE_Q15) as i64; // 24_576
        let head = (PCM_MAX_SAMPLE - SOFT_CLIP_KNEE_Q15) as i64; // 8_191
        let rem = span - over;
        let shaped = span * span - rem * rem;
        let add = (head * shaped) / (span * span);
        SOFT_CLIP_KNEE_Q15 + add as i32
    };
    if sample < 0 {
        if -out_abs < PCM_MIN_SAMPLE {
            PCM_MIN_SAMPLE as i16
        } else {
            (-out_abs) as i16
        }
    } else {
        out_abs as i16
    }
}

/// Mixes all routes targeting `sink` from `stream_pcms` into `out` with zero heap allocations.
pub fn mix_s16le_for_sink(
    plan: &MixPlan,
    sink: EndpointId,
    stream_pcms: &[(StreamId, &[i16])],
    out: &mut [i16],
) {
    let mut pcms: [&[i16]; MAX_MIX_ROUTES] = [&[]; MAX_MIX_ROUTES];
    let mut gains: [i32; MAX_MIX_ROUTES] = [0i32; MAX_MIX_ROUTES];
    let mut matched = 0usize;

    for route in plan.routes() {
        if route.endpoint_id != sink || route.effective_gain_pct == 0 {
            continue;
        }
        if let Some((_, pcm)) = stream_pcms.iter().find(|(id, _)| *id == route.stream_id)
            && !pcm.is_empty()
            && matched < MAX_MIX_ROUTES
        {
            pcms[matched] = pcm;
            gains[matched] = i32::from(route.effective_gain_pct);
            matched += 1;
        }
    }

    if matched == 0 {
        out.fill(0);
        return;
    }

    if matched == 1 {
        let src = pcms[0];
        let gain = gains[0];
        let copy_len = out.len().min(src.len());
        if gain == 100 {
            for (dst, &s) in out[..copy_len].iter_mut().zip(src[..copy_len].iter()) {
                *dst = apply_soft_clip_s16(i32::from(s));
            }
        } else {
            for (dst, &s) in out[..copy_len].iter_mut().zip(src[..copy_len].iter()) {
                *dst = apply_soft_clip_s16((i32::from(s) * gain) / 100);
            }
        }
        if copy_len < out.len() {
            out[copy_len..].fill(0);
        }
        return;
    }

    const CHUNK: usize = 256;
    let mut acc = [0i32; CHUNK];
    let mut base = 0usize;
    while base < out.len() {
        let clen = (out.len() - base).min(CHUNK);
        acc[..clen].fill(0);
        for r in 0..matched {
            let src = pcms[r];
            if base >= src.len() {
                continue;
            }
            let slen = clen.min(src.len() - base);
            let gain = gains[r];
            if gain == 100 {
                for (a, &s) in acc[..slen].iter_mut().zip(src[base..base + slen].iter()) {
                    *a = a.saturating_add(i32::from(s));
                }
            } else {
                for (a, &s) in acc[..slen].iter_mut().zip(src[base..base + slen].iter()) {
                    *a = a.saturating_add((i32::from(s) * gain) / 100);
                }
            }
        }
        for (dst, &a) in out[base..base + clen].iter_mut().zip(acc[..clen].iter()) {
            *dst = apply_soft_clip_s16(a);
        }
        base += clen;
    }
}

struct PlaybackLeg {
    stream_id: StreamId,
    stream_pct: u32,
    mirror_scale_pct: u8,
    is_mirror_secondary: bool,
    ducked: bool,
}

/// Summary of the built-in kernel/runtime selftest (`audio_router::run_selftest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioRouterSelftestReport {
    /// Overall pass/fail verdict (`true` iff all subchecks passed).
    pub ok: bool,
    /// Verified hotplug connect + disconnect failover chain.
    pub hotplug_failover_ok: bool,
    /// Verified `DualMirror` primary + secondary sink fan-out.
    pub dual_mirror_ok: bool,
    /// Verified communication ducking attack/release and exact gain restore.
    pub ducking_ok: bool,
    /// Verified hardware mic-mute denied adversarial capture unmute attempts.
    pub mic_privacy_ok: bool,
    /// Verified underrun recovery and `CRNAUD01` round-trip + corruption rejection.
    pub pacing_and_codec_ok: bool,
}

impl AudioRouterSelftestReport {
    /// Serializes this report directly into caller-owned `out` (`out.clear()` first) with zero
    /// heap allocations when `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        let _ = writeln!(
            out,
            "{{\"ok\":{},\"hotplug_failover_ok\":{},\"dual_mirror_ok\":{},\"ducking_ok\":{},\"mic_privacy_ok\":{},\"pacing_and_codec_ok\":{}}}",
            self.ok,
            self.hotplug_failover_ok,
            self.dual_mirror_ok,
            self.ducking_ok,
            self.mic_privacy_ok,
            self.pacing_and_codec_ok,
        );
    }

    /// Serializes this report as deterministic compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(192);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs a deterministic offline verification suite over [`AudioRouter`] invariants.
pub fn run_selftest() -> AudioRouterSelftestReport {
    let spk = EndpointId(1);
    let vr = EndpointId(2);
    let mic = EndpointId(3);
    let mut router = AudioRouter::new();
    let mut plan = MixPlan::new();

    let setup_ok = router
        .connect_endpoint(AudioEndpoint::new(spk, EndpointKind::InternalSpeakers))
        .is_ok()
        && router
            .connect_endpoint(AudioEndpoint::new(mic, EndpointKind::InternalMic))
            .is_ok();
    let vr_connect_ok = router
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 9 },
        ))
        .is_ok()
        && router.active_output() == Some(vr);
    let failover_ok = router.disconnect_endpoint(vr).is_ok()
        && router.active_output() == Some(spk)
        && router.failover_count() == 1;
    let hotplug_failover_ok = setup_ok && vr_connect_ok && failover_ok;

    let vr_reconnect = router
        .connect_endpoint(AudioEndpoint::new(
            vr,
            EndpointKind::VrHeadsetSink { session_id: 10 },
        ))
        .is_ok()
        && router
            .set_route_mode(OutputRouteMode::DualMirror {
                primary: vr,
                secondary: spk,
                secondary_gain_pct: 50,
            })
            .is_ok();
    let game_id = StreamId(11);
    let call_id = StreamId(12);
    let cap_id = StreamId(13);
    let reg_ok = router
        .register_stream(
            AudioStream::new(
                game_id,
                OwnerKind::Container(1),
                StreamDirection::Playback,
                StreamRole::GameVr,
            )
            .with_target(StreamTarget::PreferClass(EndpointClass::VrHeadsetSink)),
        )
        .is_ok()
        && router
            .register_stream(AudioStream::new(
                cap_id,
                OwnerKind::Container(1),
                StreamDirection::Capture,
                StreamRole::Media,
            ))
            .is_ok();
    router.plan_mix_into(&mut plan);
    let dual_mirror_ok = vr_reconnect
        && reg_ok
        && plan
            .route_for(game_id, vr)
            .is_some_and(|r| r.effective_gain_pct == 100)
        && plan
            .route_for(game_id, spk)
            .is_some_and(|r| r.effective_gain_pct == 50 && r.is_mirror_secondary);

    let call_added = router
        .register_stream(AudioStream::new(
            call_id,
            OwnerKind::NativeApp(2),
            StreamDirection::Playback,
            StreamRole::VoiceCall,
        ))
        .is_ok();
    router.tick_quantum(false, 200);
    router.plan_mix_into(&mut plan);
    let ducked = plan
        .route_for(game_id, vr)
        .is_some_and(|r| r.effective_gain_pct == 75 && r.ducked);
    let call_ended = router.unregister_stream(call_id).is_ok();
    router.tick_quantum(false, 100);
    router.plan_mix_into(&mut plan);
    let restored = plan
        .route_for(game_id, vr)
        .is_some_and(|r| r.effective_gain_pct == 100 && !r.ducked);
    let ducking_ok = call_added && ducked && call_ended && restored;

    router.set_hardware_mic_mute(true);
    let denied = router.set_stream_muted_as(OwnerKind::Container(1), cap_id, false)
        == Err(AudioRouterError::HardwareMicMuted);
    router.plan_mix_into(&mut plan);
    let capture_zeroed = plan
        .captures()
        .iter()
        .all(|c| c.silenced && c.silenced_by_hardware_switch && c.effective_gain_pct == 0);
    let mic_privacy_ok = denied && capture_zeroed;

    router.set_quantum(AudioQuantum::VrLowLatency128);
    router.tick_quantum(true, 1_500);
    router.tick_quantum(false, 150);
    let mut blob = router.encode_codec();
    let roundtrip = AudioRouter::new().apply_codec(&blob).is_ok();
    blob[0] ^= 0xFF;
    let corrupt_rejected = router.apply_codec(&blob) == Err(AudioRouterError::BadMagic);
    let pacing_and_codec_ok = router.pacing().consecutive_underruns == 0
        && router.pacing().recovery_count == 1
        && roundtrip
        && corrupt_rejected;

    AudioRouterSelftestReport {
        ok: hotplug_failover_ok
            && dual_mirror_ok
            && ducking_ok
            && mic_privacy_ok
            && pacing_and_codec_ok,
        hotplug_failover_ok,
        dual_mirror_ok,
        ducking_ok,
        mic_privacy_ok,
        pacing_and_codec_ok,
    }
}

fn validate_endpoint(ep: &AudioEndpoint) -> Result<(), AudioRouterError> {
    if ep.id.0 == 0 || ep.volume_pct > 100 || ep.max_channels == 0 || ep.max_channels > 8 {
        return Err(AudioRouterError::InvalidEndpoint);
    }
    if !matches!(ep.preferred_sample_rate_hz, 44_100 | 48_000 | 96_000) {
        return Err(AudioRouterError::InvalidEndpoint);
    }
    Ok(())
}

fn encode_endpoint_kind(kind: EndpointKind) -> (u8, u8, u32) {
    match kind {
        EndpointKind::InternalSpeakers => (1, 0, 0),
        EndpointKind::HeadphonesJack => (2, 0, 0),
        EndpointKind::HdmiDisplayAudio { display_id } => (3, 0, display_id),
        EndpointKind::UsbAudioDac { bus, addr } => (4, bus, u32::from(addr)),
        EndpointKind::VrHeadsetSink { session_id } => (5, 0, session_id),
        EndpointKind::InternalMic => (6, 0, 0),
        EndpointKind::VrHeadsetMic { session_id } => (7, 0, session_id),
        EndpointKind::UsbMic { bus, addr } => (8, bus, u32::from(addr)),
    }
}

fn decode_endpoint_kind(tag: u8, bus: u8, param: u32) -> Result<EndpointKind, AudioRouterError> {
    match tag {
        1 | 2 | 6 if bus == 0 && param == 0 => Ok(match tag {
            1 => EndpointKind::InternalSpeakers,
            2 => EndpointKind::HeadphonesJack,
            _ => EndpointKind::InternalMic,
        }),
        3 if bus == 0 => Ok(EndpointKind::HdmiDisplayAudio { display_id: param }),
        4 if param <= u32::from(u8::MAX) => Ok(EndpointKind::UsbAudioDac {
            bus,
            addr: param as u8,
        }),
        5 if bus == 0 => Ok(EndpointKind::VrHeadsetSink { session_id: param }),
        7 if bus == 0 => Ok(EndpointKind::VrHeadsetMic { session_id: param }),
        8 if param <= u32::from(u8::MAX) => Ok(EndpointKind::UsbMic {
            bus,
            addr: param as u8,
        }),
        _ => Err(AudioRouterError::CorruptPayload),
    }
}

#[derive(Clone, Copy)]
struct DecodedEndpointPref {
    id: EndpointId,
    kind: EndpointKind,
    volume_pct: u8,
    muted: bool,
    preferred: bool,
}

struct DecodedCodec {
    hardware_mic_mute: bool,
    ducking_cfg: DuckingConfig,
    preferred_output: Option<EndpointId>,
    preferred_input: Option<EndpointId>,
    mirror: Option<PersistedMirrorConfig>,
    quantum: AudioQuantum,
    sample_rate_hz: u32,
    drift_ppm: i32,
    records: [Option<DecodedEndpointPref>; MAX_ENDPOINTS],
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, AudioRouterError> {
    bytes
        .get(off..off + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or(AudioRouterError::InvalidCodecLength)
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, AudioRouterError> {
    bytes
        .get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(AudioRouterError::InvalidCodecLength)
}

fn decode_codec_payload(bytes: &[u8]) -> Result<DecodedCodec, AudioRouterError> {
    if bytes.len() < CODEC_HEADER_LEN + CODEC_CRC_LEN {
        return Err(AudioRouterError::InvalidCodecLength);
    }
    if &bytes[..8] != AUDIO_ROUTER_CODEC_MAGIC {
        return Err(AudioRouterError::BadMagic);
    }
    if read_u16_le(bytes, 8)? != AUDIO_ROUTER_CODEC_VERSION {
        return Err(AudioRouterError::UnsupportedVersion);
    }

    let ep_count = read_u16_le(bytes, 34)? as usize;
    if ep_count > MAX_ENDPOINTS {
        return Err(AudioRouterError::CorruptPayload);
    }
    let expected_len = CODEC_HEADER_LEN + ep_count * CODEC_ENDPOINT_LEN + CODEC_CRC_LEN;
    if bytes.len() != expected_len {
        return Err(AudioRouterError::InvalidCodecLength);
    }

    let expected_crc = read_u32_le(bytes, bytes.len() - CODEC_CRC_LEN)?;
    let actual_crc = crc32_ieee(&bytes[..bytes.len() - CODEC_CRC_LEN]);
    if expected_crc != actual_crc {
        return Err(AudioRouterError::ChecksumMismatch);
    }

    let flags = read_u16_le(bytes, 10)?;
    if flags & !0b111 != 0 {
        return Err(AudioRouterError::CorruptPayload);
    }
    let hardware_mic_mute = (flags & 1) != 0;
    let duck_enabled = (flags & (1 << 1)) != 0;
    let mirror_enabled = (flags & (1 << 2)) != 0;

    let pref_out_raw = read_u32_le(bytes, 12)?;
    let pref_in_raw = read_u32_le(bytes, 16)?;
    let mirror_p = read_u32_le(bytes, 20)?;
    let mirror_s = read_u32_le(bytes, 24)?;
    let mirror_gain = bytes[28];
    let duck_pct = bytes[29];
    let attack_step = bytes[30];
    let release_step = bytes[31];
    let quantum = AudioQuantum::from_wire_tag(bytes[32]).ok_or(AudioRouterError::CorruptPayload)?;
    if bytes[33] != 0 {
        return Err(AudioRouterError::CorruptPayload);
    }

    let sample_rate_hz = read_u32_le(bytes, 36)?;
    if !matches!(sample_rate_hz, 44_100 | 48_000 | 96_000) {
        return Err(AudioRouterError::CorruptPayload);
    }
    let drift_ppm = read_u32_le(bytes, 40)? as i32;
    if !(-MAX_DRIFT_PPM..=MAX_DRIFT_PPM).contains(&drift_ppm) {
        return Err(AudioRouterError::CorruptPayload);
    }
    if duck_pct > MAX_DUCK_PCT
        || attack_step == 0
        || attack_step > 100
        || release_step == 0
        || release_step > 100
    {
        return Err(AudioRouterError::CorruptPayload);
    }
    if mirror_gain > 100 {
        return Err(AudioRouterError::CorruptPayload);
    }
    let mirror = if mirror_enabled {
        if mirror_p == 0 || mirror_s == 0 || mirror_p == mirror_s {
            return Err(AudioRouterError::CorruptPayload);
        }
        Some(PersistedMirrorConfig {
            primary: EndpointId(mirror_p),
            secondary: EndpointId(mirror_s),
            secondary_gain_pct: mirror_gain,
        })
    } else {
        if mirror_p != 0 || mirror_s != 0 || mirror_gain != 0 {
            return Err(AudioRouterError::CorruptPayload);
        }
        None
    };

    let mut records = [None; MAX_ENDPOINTS];
    for (idx, dst) in records[..ep_count].iter_mut().enumerate() {
        let base = CODEC_HEADER_LEN + idx * CODEC_ENDPOINT_LEN;
        let id = read_u32_le(bytes, base)?;
        if id == 0 {
            return Err(AudioRouterError::CorruptPayload);
        }
        let kind_tag = bytes[base + 4];
        let volume_pct = bytes[base + 5];
        let pref_flags = bytes[base + 6];
        let bus = bytes[base + 7];
        let param = read_u32_le(bytes, base + 8)?;
        let reserved = read_u32_le(bytes, base + 12)?;
        if volume_pct > 100 || (pref_flags & !0b11) != 0 || reserved != 0 {
            return Err(AudioRouterError::CorruptPayload);
        }
        let kind = decode_endpoint_kind(kind_tag, bus, param)?;
        *dst = Some(DecodedEndpointPref {
            id: EndpointId(id),
            kind,
            volume_pct,
            muted: (pref_flags & 1) != 0,
            preferred: (pref_flags & (1 << 1)) != 0,
        });
    }

    Ok(DecodedCodec {
        hardware_mic_mute,
        ducking_cfg: DuckingConfig {
            enabled: duck_enabled,
            duck_pct,
            attack_step_pct: attack_step,
            release_step_pct: release_step,
        },
        preferred_output: (pref_out_raw != 0).then_some(EndpointId(pref_out_raw)),
        preferred_input: (pref_in_raw != 0).then_some(EndpointId(pref_in_raw)),
        mirror,
        quantum,
        sample_rate_hz,
        drift_ppm,
        records,
    })
}
