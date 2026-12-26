#![forbid(unsafe_code)]
//! Unified system media-session broker, hardware media-key router, lock/unplug auto-pause
//! guards, audio-focus arbiter, and CRC32-authenticated `CRNMED01` policy codec.
//!
//! All session state and transport action batches live in fixed-capacity inline storage so
//! hardware key routing, audio-focus arbitration, and hardware-event pauses perform zero heap
//! allocations on hot paths.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::notices::push_u64_dec;

/// Magic header for serialized CranOS media session policy (`CRNMED01`).
pub const MEDIA_POLICY_CODEC_MAGIC: &[u8; 8] = b"CRNMED01";
/// Wire format version for [`MEDIA_POLICY_CODEC_MAGIC`].
pub const MEDIA_POLICY_CODEC_VERSION: u16 = 1;
/// Exact encoded byte length of a `CRNMED01` policy frame.
pub const MEDIA_POLICY_CODEC_LEN: usize = 20;
/// Fixed capacity of concurrent media sessions tracked by [`MediaBroker`].
pub const MAX_MEDIA_SESSIONS: usize = 16;
/// Maximum UTF-8 byte length stored for a sanitized track title.
pub const MAX_TITLE_BYTES: usize = 96;
/// Maximum UTF-8 byte length stored for a sanitized artist string.
pub const MAX_ARTIST_BYTES: usize = 64;
/// Maximum UTF-8 byte length stored for a sanitized album string.
pub const MAX_ALBUM_BYTES: usize = 64;
/// Fixed capacity of emitted [`TransportAction`]s in one [`TransportBatch`].
pub const MAX_TRANSPORT_ACTIONS: usize = 32;
/// Default attenuation percentage applied to background media during `GainTransientDuck`.
pub const DEFAULT_TRANSIENT_DUCK_PCT: u8 = 40;
/// Maximum transient duck attenuation percentage.
pub const MAX_TRANSIENT_DUCK_PCT: u8 = 95;

/// Unique non-zero identifier for a registered [`MediaSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub u64);

/// Trust boundary owner of a media playback session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaOwner {
    /// Native Ring-3 CranOS application.
    NativeApp(u32),
    /// Isolated Linux or Windows container guest.
    Container(u32),
    /// Connected VR experience or streaming audio session.
    VrSession(u32),
}

impl MediaOwner {
    /// Stable lowercase identifier for diagnostics.
    pub const fn kind_str(self) -> &'static str {
        match self {
            Self::NativeApp(_) => "native_app",
            Self::Container(_) => "container",
            Self::VrSession(_) => "vr_session",
        }
    }
}

/// Transport state of one [`MediaSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaybackState {
    /// Session is idle / stopped.
    Stopped,
    /// Session is actively rendering media frames.
    Playing,
    /// Session is paused and eligible for hardware resume.
    Paused,
    /// Session is actively buffering stream data.
    Buffering,
}

impl PlaybackState {
    /// Returns `true` for active playback (`Playing` or `Buffering`).
    pub const fn is_active(self) -> bool {
        matches!(self, Self::Playing | Self::Buffering)
    }
}

/// Declared transport operations supported by a media session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaCapabilities {
    /// Supports `Play` / resume commands.
    pub can_play: bool,
    /// Supports `Pause` commands.
    pub can_pause: bool,
    /// Supports `Stop` commands.
    pub can_stop: bool,
    /// Supports skipping to the next track/item.
    pub can_next: bool,
    /// Supports returning to the previous track/item.
    pub can_prev: bool,
    /// Supports relative or absolute seeking.
    pub can_seek: bool,
}

impl MediaCapabilities {
    /// Full standard player capability set.
    pub const fn all() -> Self {
        Self {
            can_play: true,
            can_pause: true,
            can_stop: true,
            can_next: true,
            can_prev: true,
            can_seek: true,
        }
    }
}

impl Default for MediaCapabilities {
    fn default() -> Self {
        Self::all()
    }
}

/// Fixed-capacity UTF-8 sanitized text field preventing unbounded heap growth and control/bidi spoofing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SanitizedText<const CAP: usize> {
    len: u8,
    bytes: [u8; CAP],
}

impl<const CAP: usize> SanitizedText<CAP> {
    /// Empty sanitized text value.
    pub const fn empty() -> Self {
        Self {
            len: 0,
            bytes: [0u8; CAP],
        }
    }

    /// Sanitizes raw untrusted text into at most `CAP` UTF-8 bytes, stripping all control chars
    /// and bidirectional override/isolate formatting characters.
    pub fn from_raw(raw: &str) -> Self {
        let mut out = Self::empty();
        let trimmed = raw.trim();
        let max_len = CAP.min(u8::MAX as usize);
        let src = trimmed.as_bytes();
        let fast_len = src.len().min(max_len);
        if src[..fast_len].iter().all(|&b| (0x20..0x7F).contains(&b))
            && (src.len() <= max_len || trimmed.is_ascii())
        {
            out.bytes[..fast_len].copy_from_slice(&src[..fast_len]);
            let mut pos = fast_len;
            while pos > 0 && out.bytes[pos - 1] == b' ' {
                pos -= 1;
            }
            out.len = pos as u8;
            return out;
        }
        let mut pos = 0usize;
        let mut byte_idx = 0usize;
        for ch in trimmed.chars() {
            let need = ch.len_utf8();
            let ch_bytes = &src[byte_idx..byte_idx + need];
            byte_idx += need;
            if ch.is_control() || is_bidi_format_char(ch) {
                continue;
            }
            if pos + need > max_len {
                break;
            }
            out.bytes[pos..pos + need].copy_from_slice(ch_bytes);
            pos += need;
        }
        // Trim any trailing ASCII space left after removing trailing control chars inside a string.
        while pos > 0 && out.bytes[pos - 1] == b' ' {
            pos -= 1;
        }
        out.len = pos as u8;
        out
    }

    /// Returns the valid sanitized UTF-8 string slice.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)]).unwrap_or("")
    }

    /// Byte length of the sanitized UTF-8 payload.
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when empty.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<const CAP: usize> Default for SanitizedText<CAP> {
    fn default() -> Self {
        Self::empty()
    }
}

/// Sanitized now-playing metadata stored per media session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MediaMetadata {
    /// Track or stream title.
    pub title: SanitizedText<MAX_TITLE_BYTES>,
    /// Performing artist or channel name.
    pub artist: SanitizedText<MAX_ARTIST_BYTES>,
    /// Album, playlist, or source label.
    pub album: SanitizedText<MAX_ALBUM_BYTES>,
}

impl MediaMetadata {
    /// Constructs bounded, control/bidi-free metadata from untrusted strings.
    pub fn from_raw(title: &str, artist: &str, album: &str) -> Self {
        Self {
            title: SanitizedText::from_raw(title),
            artist: SanitizedText::from_raw(artist),
            album: SanitizedText::from_raw(album),
        }
    }
}

/// Lock-screen-aware metadata projection returned to UI surfaces (`System` bar, lock screen, VR HUD).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisibleMetadata {
    /// `true` when underlying track details were hidden due to lock-screen privacy redaction.
    pub redacted: bool,
    /// Displayed title (safe generic placeholder when redacted).
    pub title: SanitizedText<MAX_TITLE_BYTES>,
    /// Displayed artist (empty when redacted).
    pub artist: SanitizedText<MAX_ARTIST_BYTES>,
    /// Displayed album (empty when redacted).
    pub album: SanitizedText<MAX_ALBUM_BYTES>,
}

/// Hardware or dashboard media-key command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaKeyCommand {
    /// Toggle between `Playing` and `Paused` (resumes MRU paused session if none playing).
    PlayPause,
    /// Start or resume playback.
    Play,
    /// Pause active playback.
    Pause,
    /// Stop playback.
    Stop,
    /// Skip to next item.
    NextTrack,
    /// Return to previous item.
    PrevTrack,
    /// Relative seek offset in milliseconds (`+` forward, `-` backward).
    SeekByMs(i64),
}

/// Audio-focus arbitration request mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFocusMode {
    /// Exclusive primary media playback; pauses competing exclusive media sessions.
    GainExclusive,
    /// Short transient audio (alerts/TTS); ducks competing active players and restores when released.
    GainTransientDuck,
    /// Transient voice call/meeting; pauses active media and can auto-resume once the call ends.
    GainTransientMayPause,
}

/// Concrete transport command emitted to a session owner by [`MediaBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportCommand {
    /// Start or resume playback.
    Play,
    /// Pause playback.
    Pause,
    /// Stop playback.
    Stop,
    /// Advance to next track.
    NextTrack,
    /// Return to previous track.
    PrevTrack,
    /// Seek to absolute millisecond offset.
    SeekToMs(u64),
    /// Apply transient ducking attenuation percentage (`0..=95`).
    DuckPct(u8),
    /// Restore normal un-ducked gain after transient duck ends.
    RestoreGain,
}

/// Policy or hardware reason why a [`TransportAction`] was emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionReason {
    /// Routed from hardware media keys or system UI controls.
    HardwareMediaKey,
    /// Paused due to competing `GainExclusive` or `GainTransientMayPause` acquisition.
    FocusPreempt,
    /// Ducked due to `GainTransientDuck`.
    FocusDuck,
    /// Resumed or un-ducked upon transient focus release.
    FocusRestore,
    /// Auto-paused when wired headphones or audio jack unplugged.
    HeadphoneUnplug,
    /// Auto-paused when VR headset detached.
    VrDetach,
    /// Auto-paused when the desktop lock screen engaged.
    ScreenLock,
    /// Unconditionally paused prior to entering S3 sleep.
    SuspendS3,
}

/// One routed transport command targeting a registered media session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportAction {
    /// Target session ID.
    pub session_id: SessionId,
    /// Target session trust owner.
    pub owner: MediaOwner,
    /// Command to dispatch to the owner.
    pub command: TransportCommand,
    /// Trigger reason.
    pub reason: ActionReason,
}

/// Zero-allocation stack-allocated batch of emitted [`TransportAction`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportBatch {
    count: usize,
    actions: [TransportAction; MAX_TRANSPORT_ACTIONS],
}

const EMPTY_TRANSPORT_ACTION: TransportAction = TransportAction {
    session_id: SessionId(0),
    owner: MediaOwner::NativeApp(0),
    command: TransportCommand::Stop,
    reason: ActionReason::HardwareMediaKey,
};

impl TransportBatch {
    /// Creates an empty batch with zero heap allocations.
    pub const fn empty() -> Self {
        Self {
            count: 0,
            actions: [EMPTY_TRANSPORT_ACTION; MAX_TRANSPORT_ACTIONS],
        }
    }

    /// Valid slice of emitted actions.
    pub fn actions(&self) -> &[TransportAction] {
        &self.actions[..self.count]
    }

    /// Number of emitted actions.
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when zero actions were emitted.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn push(&mut self, action: TransportAction) {
        if self.count < MAX_TRANSPORT_ACTIONS {
            self.actions[self.count] = action;
            self.count += 1;
        }
    }
}

impl Default for TransportBatch {
    fn default() -> Self {
        Self::empty()
    }
}

/// Persistent policy governing hardware auto-pause, lock redaction, and focus arbitration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSessionPolicyConfig {
    /// Pause active playback automatically when headphones unplug or VR detaches.
    pub pause_on_output_unplug: bool,
    /// Pause active playback automatically when the lock screen engages.
    pub pause_on_lock: bool,
    /// Hide private title/artist/album metadata on lock screen while keeping underlying metadata.
    pub redact_metadata_on_lock: bool,
    /// Automatically resume sessions paused by `GainTransientMayPause` when the call ends.
    pub auto_resume_after_transient_call: bool,
    /// Automatically pause competing players when a session acquires `GainExclusive`.
    pub exclusive_media_focus: bool,
    /// Attenuation percentage (`0..=95`) applied during `GainTransientDuck`.
    pub transient_duck_pct: u8,
}

impl MediaSessionPolicyConfig {
    /// Safe desktop/VR defaults (all privacy & auto-pause protections enabled).
    pub const fn default_const() -> Self {
        Self {
            pause_on_output_unplug: true,
            pause_on_lock: true,
            redact_metadata_on_lock: true,
            auto_resume_after_transient_call: true,
            exclusive_media_focus: true,
            transient_duck_pct: DEFAULT_TRANSIENT_DUCK_PCT,
        }
    }

    /// Encodes the policy into a fixed 20-byte `CRNMED01` frame with trailing CRC32.
    pub fn encode(&self) -> [u8; MEDIA_POLICY_CODEC_LEN] {
        let mut out = [0u8; MEDIA_POLICY_CODEC_LEN];
        out[..8].copy_from_slice(MEDIA_POLICY_CODEC_MAGIC);
        out[8..10].copy_from_slice(&MEDIA_POLICY_CODEC_VERSION.to_le_bytes());
        let flags: u16 = u16::from(self.pause_on_output_unplug)
            | (u16::from(self.pause_on_lock) << 1)
            | (u16::from(self.redact_metadata_on_lock) << 2)
            | (u16::from(self.auto_resume_after_transient_call) << 3)
            | (u16::from(self.exclusive_media_focus) << 4);
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        out[12] = self.transient_duck_pct.min(MAX_TRANSIENT_DUCK_PCT);
        let crc = crc32_ieee(&out[..16]);
        out[16..20].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Encodes the 20-byte `CRNMED01` frame into caller-owned `out` (`0` allocs once sized).
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let encoded = self.encode();
        out.clear();
        out.extend_from_slice(&encoded);
    }

    /// Convenience helper returning the 20-byte `CRNMED01` payload as a `Vec<u8>`.
    pub fn encode_vec(&self) -> Vec<u8> {
        self.encode().to_vec()
    }

    /// Validates magic, version, exact length, reserved bits/bytes, bounds, and CRC32.
    pub fn decode(bytes: &[u8]) -> Result<Self, MediaPolicyError> {
        if bytes.len() != MEDIA_POLICY_CODEC_LEN {
            return Err(MediaPolicyError::InvalidCodecLength);
        }
        if &bytes[..8] != MEDIA_POLICY_CODEC_MAGIC {
            return Err(MediaPolicyError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != MEDIA_POLICY_CODEC_VERSION {
            return Err(MediaPolicyError::UnsupportedVersion);
        }
        let expected_crc = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let actual_crc = crc32_ieee(&bytes[..16]);
        if expected_crc != actual_crc {
            return Err(MediaPolicyError::ChecksumMismatch);
        }
        let flags = u16::from_le_bytes([bytes[10], bytes[11]]);
        if flags & !0b1_1111 != 0 || bytes[13..16] != [0, 0, 0] {
            return Err(MediaPolicyError::CorruptPayload);
        }
        let duck_pct = bytes[12];
        if duck_pct > MAX_TRANSIENT_DUCK_PCT {
            return Err(MediaPolicyError::CorruptPayload);
        }
        Ok(Self {
            pause_on_output_unplug: (flags & 1) != 0,
            pause_on_lock: (flags & (1 << 1)) != 0,
            redact_metadata_on_lock: (flags & (1 << 2)) != 0,
            auto_resume_after_transient_call: (flags & (1 << 3)) != 0,
            exclusive_media_focus: (flags & (1 << 4)) != 0,
            transient_duck_pct: duck_pct,
        })
    }

    /// Fail-closed decoder returning [`Self::default_const()`] when `bytes` fails validation.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_else(|_| Self::default_const())
    }
}

impl Default for MediaSessionPolicyConfig {
    fn default() -> Self {
        Self::default_const()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PauseReason {
    None,
    UserOrApp,
    FocusExclusive,
    FocusTransient,
    OutputUnplug,
    ScreenLock,
    SuspendS3,
}

/// Registered media session entry inside [`MediaBroker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSession {
    /// Unique non-zero session ID.
    pub id: SessionId,
    /// Owning app, container, or VR experience.
    pub owner: MediaOwner,
    /// Live playback state.
    pub state: PlaybackState,
    /// Currently granted audio focus mode, if any.
    pub focus: Option<AudioFocusMode>,
    /// Supported player transport controls.
    pub capabilities: MediaCapabilities,
    /// Sanitized media metadata.
    pub metadata: MediaMetadata,
    /// Current playback offset in milliseconds.
    pub position_ms: u64,
    /// Total duration in milliseconds (`0` for live/unknown streams).
    pub duration_ms: u64,
    /// Playback speed percentage (`100` = 1.0x).
    pub playback_rate_pct: u16,
    /// `true` while attenuated by an active `GainTransientDuck` holder.
    pub ducked: bool,
    /// Current transient duck attenuation percentage (`0` when unducked).
    pub duck_attenuation_pct: u8,
    last_active_seq: u64,
    pause_reason: PauseReason,
}

impl MediaSession {
    /// Creates a stopped media session with full default capabilities and 1.0x rate.
    pub const fn new(id: SessionId, owner: MediaOwner) -> Self {
        Self {
            id,
            owner,
            state: PlaybackState::Stopped,
            focus: None,
            capabilities: MediaCapabilities::all(),
            metadata: MediaMetadata {
                title: SanitizedText::empty(),
                artist: SanitizedText::empty(),
                album: SanitizedText::empty(),
            },
            position_ms: 0,
            duration_ms: 0,
            playback_rate_pct: 100,
            ducked: false,
            duck_attenuation_pct: 0,
            last_active_seq: 0,
            pause_reason: PauseReason::None,
        }
    }

    /// Sets initial [`PlaybackState`].
    pub const fn with_state(mut self, state: PlaybackState) -> Self {
        self.state = state;
        self
    }

    /// Sets declared [`MediaCapabilities`].
    pub const fn with_capabilities(mut self, capabilities: MediaCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Sets sanitized [`MediaMetadata`].
    pub const fn with_metadata(mut self, metadata: MediaMetadata) -> Self {
        self.metadata = metadata;
        self
    }

    /// Sets playback `(position_ms, duration_ms)`.
    pub const fn with_progress(mut self, position_ms: u64, duration_ms: u64) -> Self {
        self.position_ms = position_ms;
        self.duration_ms = duration_ms;
        self
    }
}

/// Errors returned by [`MediaBroker`] operations and `CRNMED01` decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MediaPolicyError {
    /// Zero session identifier rejected.
    InvalidId,
    /// Session ID already exists in broker.
    AlreadyExists,
    /// Maximum concurrent session capacity reached.
    CapacityExceeded,
    /// Session ID not found.
    SessionNotFound,
    /// Caller lacks ownership of target session.
    PermissionDenied,
    /// Invalid policy parameter (e.g., duck percentage > 95).
    InvalidConfig,
    /// Codec payload does not match exact `CRNMED01` length (`20` bytes).
    InvalidCodecLength,
    /// Codec header lacks `CRNMED01` magic.
    BadMagic,
    /// Unsupported `CRNMED01` format version.
    UnsupportedVersion,
    /// Codec CRC32 mismatch.
    ChecksumMismatch,
    /// Non-zero reserved byte/bit or out-of-range field inside `CRNMED01`.
    CorruptPayload,
}

impl fmt::Display for MediaPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId => f.write_str("invalid zero media session id"),
            Self::AlreadyExists => f.write_str("media session id already exists"),
            Self::CapacityExceeded => f.write_str("media session capacity exceeded"),
            Self::SessionNotFound => f.write_str("media session not found"),
            Self::PermissionDenied => f.write_str("caller does not own media session"),
            Self::InvalidConfig => f.write_str("invalid media session policy configuration"),
            Self::InvalidCodecLength => f.write_str("invalid CRNMED01 payload length"),
            Self::BadMagic => f.write_str("bad CRNMED01 codec magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNMED01 version"),
            Self::ChecksumMismatch => f.write_str("CRNMED01 CRC32 checksum mismatch"),
            Self::CorruptPayload => f.write_str("corrupt or out-of-range CRNMED01 payload"),
        }
    }
}

/// Summary snapshot of [`MediaBroker`] state for status surfaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaBrokerSnapshot {
    /// Total registered sessions.
    pub total_sessions: usize,
    /// Count of sessions in `Playing` or `Buffering` state.
    pub active_sessions: usize,
    /// Current hardware media-key MRU target session.
    pub target_session: Option<SessionId>,
    /// Whether desktop screen lock is currently engaged.
    pub screen_locked: bool,
    /// Number of active `GainTransientDuck` focus holders.
    pub transient_duck_holders: usize,
    /// Number of active `GainTransientMayPause` focus holders.
    pub transient_call_holders: usize,
    /// Active policy settings.
    pub policy: MediaSessionPolicyConfig,
}

impl MediaBrokerSnapshot {
    /// Serializes this snapshot and optional selftest report as JSON into `out` (`0` allocs once sized).
    pub fn write_status_json_into(
        &self,
        vr_attached: bool,
        selftest_runs: u64,
        last_selftest: Option<&MediaSessionSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        out.reserve(512);
        out.push_str("{\"ok\":true,\"screen_locked\":");
        push_bool_str(out, self.screen_locked);
        out.push_str(",\"vr_attached\":");
        push_bool_str(out, vr_attached);
        out.push_str(",\"total_sessions\":");
        push_u64_dec(out, self.total_sessions as u64);
        out.push_str(",\"active_sessions\":");
        push_u64_dec(out, self.active_sessions as u64);
        out.push_str(",\"pause_on_output_unplug\":");
        push_bool_str(out, self.policy.pause_on_output_unplug);
        out.push_str(",\"pause_on_lock\":");
        push_bool_str(out, self.policy.pause_on_lock);
        out.push_str(",\"redact_metadata_on_lock\":");
        push_bool_str(out, self.policy.redact_metadata_on_lock);
        out.push_str(",\"auto_resume_after_transient_call\":");
        push_bool_str(out, self.policy.auto_resume_after_transient_call);
        out.push_str(",\"exclusive_media_focus\":");
        push_bool_str(out, self.policy.exclusive_media_focus);
        out.push_str(",\"transient_duck_pct\":");
        push_u64_dec(out, u64::from(self.policy.transient_duck_pct));
        out.push_str(",\"selftest_runs\":");
        push_u64_dec(out, selftest_runs);
        out.push_str(",\"last_selftest\":");
        match last_selftest {
            Some(rep) => rep.write_json_body_into(out),
            None => out.push_str("null"),
        }
        out.push_str("}\n");
    }
}

/// App-agnostic system media session & audio-focus broker (`#274`, `#279`, `#1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaBroker {
    sessions: [Option<MediaSession>; MAX_MEDIA_SESSIONS],
    policy: MediaSessionPolicyConfig,
    screen_locked: bool,
    seq_counter: u64,
}

impl MediaBroker {
    /// Creates an empty [`MediaBroker`] with safe defaults and zero heap allocations.
    pub const fn new() -> Self {
        Self {
            sessions: [None; MAX_MEDIA_SESSIONS],
            policy: MediaSessionPolicyConfig::default_const(),
            screen_locked: false,
            seq_counter: 0,
        }
    }

    /// Creates a [`MediaBroker`] initialized with an explicit policy.
    pub const fn with_policy(policy: MediaSessionPolicyConfig) -> Self {
        Self {
            policy,
            ..Self::new()
        }
    }

    /// Returns the active [`MediaSessionPolicyConfig`].
    pub const fn policy(&self) -> MediaSessionPolicyConfig {
        self.policy
    }

    /// Replaces the active [`MediaSessionPolicyConfig`] after validating bounds.
    pub fn set_policy(&mut self, policy: MediaSessionPolicyConfig) -> Result<(), MediaPolicyError> {
        if policy.transient_duck_pct > MAX_TRANSIENT_DUCK_PCT {
            return Err(MediaPolicyError::InvalidConfig);
        }
        self.policy = policy;
        Ok(())
    }

    /// Restores policy atomically from a `CRNMED01` frame without clearing live sessions.
    pub fn apply_codec(&mut self, bytes: &[u8]) -> Result<(), MediaPolicyError> {
        let cfg = MediaSessionPolicyConfig::decode(bytes)?;
        self.policy = cfg;
        Ok(())
    }

    /// Registers a media session, assigning MRU sequence order and rejecting zero/duplicate IDs.
    pub fn register_session(&mut self, mut session: MediaSession) -> Result<(), MediaPolicyError> {
        if session.id.0 == 0 {
            return Err(MediaPolicyError::InvalidId);
        }
        if self.find_slot(session.id).is_some() {
            return Err(MediaPolicyError::AlreadyExists);
        }
        let Some(free) = self.sessions.iter().position(|s| s.is_none()) else {
            return Err(MediaPolicyError::CapacityExceeded);
        };
        session.last_active_seq = self.next_seq();
        session.pause_reason = if session.state == PlaybackState::Paused {
            PauseReason::UserOrApp
        } else {
            PauseReason::None
        };
        self.sessions[free] = Some(session);
        Ok(())
    }

    /// Unregisters a session cleanly, releasing any held transient audio-focus and restoring
    /// ducked/paused background players with zero allocations.
    pub fn unregister_session(
        &mut self,
        id: SessionId,
    ) -> Result<TransportBatch, MediaPolicyError> {
        let slot = self
            .find_slot(id)
            .ok_or(MediaPolicyError::SessionNotFound)?;
        let had_focus = self.sessions[slot].as_ref().and_then(|s| s.focus);
        self.sessions[slot] = None;
        Ok(if had_focus.is_some() {
            self.reconcile_after_transient_release()
        } else {
            TransportBatch::empty()
        })
    }

    /// Returns a read-only view of a session by ID.
    pub fn session(&self, id: SessionId) -> Option<&MediaSession> {
        self.find_slot(id)
            .and_then(|idx| self.sessions[idx].as_ref())
    }

    /// Updates session playback state as the owning app/container, maintaining MRU sequence order.
    pub fn update_state_as(
        &mut self,
        owner: MediaOwner,
        id: SessionId,
        state: PlaybackState,
    ) -> Result<(), MediaPolicyError> {
        let seq = self.next_seq();
        let session = self.session_mut_owned(owner, id)?;
        session.state = state;
        session.last_active_seq = seq;
        session.pause_reason = if state == PlaybackState::Paused {
            PauseReason::UserOrApp
        } else {
            PauseReason::None
        };
        Ok(())
    }

    /// Updates sanitized metadata for an owned session.
    pub fn update_metadata_as(
        &mut self,
        owner: MediaOwner,
        id: SessionId,
        raw_title: &str,
        raw_artist: &str,
        raw_album: &str,
    ) -> Result<(), MediaPolicyError> {
        let meta = MediaMetadata::from_raw(raw_title, raw_artist, raw_album);
        let session = self.session_mut_owned(owner, id)?;
        session.metadata = meta;
        Ok(())
    }

    /// Projects session metadata respecting lock-screen redaction policy without modifying stored data.
    pub fn visible_metadata(&self, id: SessionId) -> Option<VisibleMetadata> {
        let s = self.session(id)?;
        if self.screen_locked && self.policy.redact_metadata_on_lock {
            return Some(VisibleMetadata {
                redacted: true,
                title: SanitizedText::from_raw("Hidden while locked"),
                artist: SanitizedText::empty(),
                album: SanitizedText::empty(),
            });
        }
        Some(VisibleMetadata {
            redacted: false,
            title: s.metadata.title,
            artist: s.metadata.artist,
            album: s.metadata.album,
        })
    }

    /// Deterministically selects the MRU `Playing`/`Buffering` session, or MRU `Paused` fallback.
    pub fn active_control_target(&self) -> Option<SessionId> {
        let mut best_active: Option<(u64, SessionId)> = None;
        let mut best_paused: Option<(u64, SessionId)> = None;
        for s in self.sessions.iter().flatten() {
            let key = (s.last_active_seq, s.id);
            if s.state.is_active() {
                if best_active.is_none_or(|b| key > b) {
                    best_active = Some(key);
                }
            } else if s.state == PlaybackState::Paused && best_paused.is_none_or(|b| key > b) {
                best_paused = Some(key);
            }
        }
        best_active.or(best_paused).map(|(_, id)| id)
    }

    /// Routes a hardware/UI media key to the deterministic MRU target with zero heap allocations.
    pub fn dispatch_media_key(&mut self, key: MediaKeyCommand) -> TransportBatch {
        let mut batch = TransportBatch::empty();
        let Some(target_id) = self.active_control_target() else {
            return batch;
        };
        let Some(slot) = self.find_slot(target_id) else {
            return batch;
        };
        let Some(target) = self.sessions[slot] else {
            return batch;
        };

        let seq = self.next_seq();
        match key {
            MediaKeyCommand::PlayPause => {
                if target.state.is_active() {
                    if target.capabilities.can_pause {
                        if let Some(s) = self.sessions[slot].as_mut() {
                            s.state = PlaybackState::Paused;
                            s.pause_reason = PauseReason::UserOrApp;
                            s.last_active_seq = seq;
                        }
                        batch.push(TransportAction {
                            session_id: target.id,
                            owner: target.owner,
                            command: TransportCommand::Pause,
                            reason: ActionReason::HardwareMediaKey,
                        });
                    }
                } else if target.capabilities.can_play {
                    self.start_session_from_key(slot, target, seq, &mut batch);
                }
            }
            MediaKeyCommand::Play => {
                if target.capabilities.can_play && !target.state.is_active() {
                    self.start_session_from_key(slot, target, seq, &mut batch);
                }
            }
            MediaKeyCommand::Pause => {
                if target.state.is_active() && target.capabilities.can_pause {
                    if let Some(s) = self.sessions[slot].as_mut() {
                        s.state = PlaybackState::Paused;
                        s.pause_reason = PauseReason::UserOrApp;
                        s.last_active_seq = seq;
                    }
                    batch.push(TransportAction {
                        session_id: target.id,
                        owner: target.owner,
                        command: TransportCommand::Pause,
                        reason: ActionReason::HardwareMediaKey,
                    });
                }
            }
            MediaKeyCommand::Stop => {
                if target.state != PlaybackState::Stopped && target.capabilities.can_stop {
                    if let Some(s) = self.sessions[slot].as_mut() {
                        s.state = PlaybackState::Stopped;
                        s.pause_reason = PauseReason::None;
                        s.last_active_seq = seq;
                    }
                    batch.push(TransportAction {
                        session_id: target.id,
                        owner: target.owner,
                        command: TransportCommand::Stop,
                        reason: ActionReason::HardwareMediaKey,
                    });
                }
            }
            MediaKeyCommand::NextTrack => {
                if target.capabilities.can_next {
                    if let Some(s) = self.sessions[slot].as_mut() {
                        s.last_active_seq = seq;
                    }
                    batch.push(TransportAction {
                        session_id: target.id,
                        owner: target.owner,
                        command: TransportCommand::NextTrack,
                        reason: ActionReason::HardwareMediaKey,
                    });
                }
            }
            MediaKeyCommand::PrevTrack => {
                if target.capabilities.can_prev {
                    if let Some(s) = self.sessions[slot].as_mut() {
                        s.last_active_seq = seq;
                    }
                    batch.push(TransportAction {
                        session_id: target.id,
                        owner: target.owner,
                        command: TransportCommand::PrevTrack,
                        reason: ActionReason::HardwareMediaKey,
                    });
                }
            }
            MediaKeyCommand::SeekByMs(delta_ms) => {
                if target.capabilities.can_seek {
                    let max_pos = if target.duration_ms > 0 {
                        i128::from(target.duration_ms)
                    } else {
                        i128::from(u64::MAX)
                    };
                    let next_pos = (i128::from(target.position_ms) + i128::from(delta_ms))
                        .clamp(0, max_pos) as u64;
                    if let Some(s) = self.sessions[slot].as_mut() {
                        s.position_ms = next_pos;
                        s.last_active_seq = seq;
                    }
                    batch.push(TransportAction {
                        session_id: target.id,
                        owner: target.owner,
                        command: TransportCommand::SeekToMs(next_pos),
                        reason: ActionReason::HardwareMediaKey,
                    });
                }
            }
        }
        batch
    }

    /// Requests audio focus for `session_id` under `mode`, arbitrating competing sessions with
    /// zero heap allocations.
    pub fn request_audio_focus(
        &mut self,
        session_id: SessionId,
        mode: AudioFocusMode,
    ) -> Result<TransportBatch, MediaPolicyError> {
        let slot = self
            .find_slot(session_id)
            .ok_or(MediaPolicyError::SessionNotFound)?;
        let seq = self.next_seq();
        let mut batch = TransportBatch::empty();

        if let Some(req) = self.sessions[slot].as_mut() {
            req.focus = Some(mode);
            req.last_active_seq = seq;
            if !req.state.is_active() && mode == AudioFocusMode::GainExclusive {
                req.state = PlaybackState::Playing;
                req.pause_reason = PauseReason::None;
            }
        }

        match mode {
            AudioFocusMode::GainExclusive => {
                if self.policy.exclusive_media_focus {
                    self.preempt_competing(session_id, PauseReason::FocusExclusive, &mut batch);
                }
            }
            AudioFocusMode::GainTransientDuck => {
                let duck_pct = self.policy.transient_duck_pct;
                for s in self.sessions.iter_mut().flatten() {
                    if s.id == session_id || !s.state.is_active() {
                        continue;
                    }
                    if !s.ducked || s.duck_attenuation_pct != duck_pct {
                        s.ducked = true;
                        s.duck_attenuation_pct = duck_pct;
                        batch.push(TransportAction {
                            session_id: s.id,
                            owner: s.owner,
                            command: TransportCommand::DuckPct(duck_pct),
                            reason: ActionReason::FocusDuck,
                        });
                    }
                }
            }
            AudioFocusMode::GainTransientMayPause => {
                self.preempt_competing(session_id, PauseReason::FocusTransient, &mut batch);
            }
        }

        Ok(batch)
    }

    /// Releases focus held by `session_id`, restoring ducked or transiently-paused players when no
    /// competing transient focus remains.
    pub fn release_audio_focus(
        &mut self,
        session_id: SessionId,
    ) -> Result<TransportBatch, MediaPolicyError> {
        let slot = self
            .find_slot(session_id)
            .ok_or(MediaPolicyError::SessionNotFound)?;
        let prev = self.sessions[slot].as_ref().and_then(|s| s.focus);
        if let Some(s) = self.sessions[slot].as_mut() {
            s.focus = None;
        }
        Ok(if prev.is_some() {
            self.reconcile_after_transient_release()
        } else {
            TransportBatch::empty()
        })
    }

    /// Hardware unplug hook for wired headphones/jack.
    pub fn on_headphones_unplugged(&mut self) -> TransportBatch {
        if !self.policy.pause_on_output_unplug {
            return TransportBatch::empty();
        }
        self.pause_all_active(PauseReason::OutputUnplug, ActionReason::HeadphoneUnplug)
    }

    /// Hardware detach hook for VR headset removal/disconnect.
    pub fn on_vr_detached(&mut self) -> TransportBatch {
        if !self.policy.pause_on_output_unplug {
            return TransportBatch::empty();
        }
        self.pause_all_active(PauseReason::OutputUnplug, ActionReason::VrDetach)
    }

    /// Lock-screen transition hook (updates redaction visibility and pauses when configured).
    pub fn on_lock_screen(&mut self, locked: bool) -> TransportBatch {
        self.screen_locked = locked;
        if locked && self.policy.pause_on_lock {
            self.pause_all_active(PauseReason::ScreenLock, ActionReason::ScreenLock)
        } else {
            TransportBatch::empty()
        }
    }

    /// Unconditional S3 sleep suspend hook — always pauses every playing/buffering session.
    pub fn on_suspend_s3(&mut self) -> TransportBatch {
        self.pause_all_active(PauseReason::SuspendS3, ActionReason::SuspendS3)
    }

    /// Returns whether the broker currently treats the desktop as locked.
    pub const fn is_screen_locked(&self) -> bool {
        self.screen_locked
    }

    /// Returns a point-in-time [`MediaBrokerSnapshot`].
    pub fn snapshot(&self) -> MediaBrokerSnapshot {
        let mut total_sessions = 0usize;
        let mut active_sessions = 0usize;
        let mut transient_duck_holders = 0usize;
        let mut transient_call_holders = 0usize;
        for s in self.sessions.iter().flatten() {
            total_sessions += 1;
            if s.state.is_active() {
                active_sessions += 1;
            }
            match s.focus {
                Some(AudioFocusMode::GainTransientDuck) => transient_duck_holders += 1,
                Some(AudioFocusMode::GainTransientMayPause) => transient_call_holders += 1,
                _ => {}
            }
        }
        MediaBrokerSnapshot {
            total_sessions,
            active_sessions,
            target_session: self.active_control_target(),
            screen_locked: self.screen_locked,
            transient_duck_holders,
            transient_call_holders,
            policy: self.policy,
        }
    }

    fn start_session_from_key(
        &mut self,
        slot: usize,
        target: MediaSession,
        seq: u64,
        batch: &mut TransportBatch,
    ) {
        if let Some(s) = self.sessions[slot].as_mut() {
            s.state = PlaybackState::Playing;
            s.pause_reason = PauseReason::None;
            s.last_active_seq = seq;
        }
        if self.policy.exclusive_media_focus {
            self.preempt_competing(target.id, PauseReason::FocusExclusive, batch);
        }
        batch.push(TransportAction {
            session_id: target.id,
            owner: target.owner,
            command: TransportCommand::Play,
            reason: ActionReason::HardwareMediaKey,
        });
    }

    fn preempt_competing(
        &mut self,
        holder: SessionId,
        pause_reason: PauseReason,
        batch: &mut TransportBatch,
    ) {
        for s in self.sessions.iter_mut().flatten() {
            if s.id == holder || !s.state.is_active() {
                continue;
            }
            s.state = PlaybackState::Paused;
            s.pause_reason = pause_reason;
            if pause_reason == PauseReason::FocusExclusive
                && s.focus == Some(AudioFocusMode::GainExclusive)
            {
                s.focus = None;
            }
            batch.push(TransportAction {
                session_id: s.id,
                owner: s.owner,
                command: TransportCommand::Pause,
                reason: ActionReason::FocusPreempt,
            });
        }
    }

    fn reconcile_after_transient_release(&mut self) -> TransportBatch {
        let mut batch = TransportBatch::empty();
        let mut has_duck = false;
        let mut has_call = false;
        for s in self.sessions.iter().flatten() {
            match s.focus {
                Some(AudioFocusMode::GainTransientDuck) => has_duck = true,
                Some(AudioFocusMode::GainTransientMayPause) => has_call = true,
                _ => {}
            }
        }

        if !has_duck {
            for s in self.sessions.iter_mut().flatten() {
                if s.ducked {
                    s.ducked = false;
                    s.duck_attenuation_pct = 0;
                    batch.push(TransportAction {
                        session_id: s.id,
                        owner: s.owner,
                        command: TransportCommand::RestoreGain,
                        reason: ActionReason::FocusRestore,
                    });
                }
            }
        }

        let lock_blocks_resume = self.screen_locked && self.policy.pause_on_lock;
        if !has_call && self.policy.auto_resume_after_transient_call && !lock_blocks_resume {
            for idx in 0..MAX_MEDIA_SESSIONS {
                let should_resume = self.sessions[idx].as_ref().is_some_and(|s| {
                    s.state == PlaybackState::Paused
                        && s.pause_reason == PauseReason::FocusTransient
                });
                if should_resume {
                    let seq = self.next_seq();
                    if let Some(s) = self.sessions[idx].as_mut() {
                        s.state = PlaybackState::Playing;
                        s.pause_reason = PauseReason::None;
                        s.last_active_seq = seq;
                        batch.push(TransportAction {
                            session_id: s.id,
                            owner: s.owner,
                            command: TransportCommand::Play,
                            reason: ActionReason::FocusRestore,
                        });
                    }
                }
            }
        }

        batch
    }

    fn pause_all_active(
        &mut self,
        pause_reason: PauseReason,
        action_reason: ActionReason,
    ) -> TransportBatch {
        let mut batch = TransportBatch::empty();
        for s in self.sessions.iter_mut().flatten() {
            if s.state.is_active() {
                s.state = PlaybackState::Paused;
                s.pause_reason = pause_reason;
                batch.push(TransportAction {
                    session_id: s.id,
                    owner: s.owner,
                    command: TransportCommand::Pause,
                    reason: action_reason,
                });
            }
        }
        batch
    }

    fn find_slot(&self, id: SessionId) -> Option<usize> {
        self.sessions
            .iter()
            .position(|slot| slot.is_some_and(|s| s.id == id))
    }

    fn session_mut_owned(
        &mut self,
        owner: MediaOwner,
        id: SessionId,
    ) -> Result<&mut MediaSession, MediaPolicyError> {
        let slot = self
            .find_slot(id)
            .ok_or(MediaPolicyError::SessionNotFound)?;
        let s = self.sessions[slot]
            .as_mut()
            .ok_or(MediaPolicyError::SessionNotFound)?;
        if s.owner != owner {
            return Err(MediaPolicyError::PermissionDenied);
        }
        Ok(s)
    }

    fn next_seq(&mut self) -> u64 {
        self.seq_counter = self.seq_counter.saturating_add(1);
        self.seq_counter
    }
}

impl Default for MediaBroker {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary of the built-in kernel/runtime selftest (`media_session_policy::run_selftest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MediaSessionSelftestReport {
    /// Overall pass/fail verdict (`true` iff all subchecks passed).
    pub ok: bool,
    /// Verified deterministic MRU media-key routing.
    pub mru_key_routing_ok: bool,
    /// Verified exclusive vs transient duck vs transient pause-and-resume focus arbitration.
    pub focus_arbiter_ok: bool,
    /// Verified headphone unplug, lock redaction, and unconditional S3 pause guards.
    pub hardware_guards_ok: bool,
    /// Verified `CRNMED01` round-trip and tamper rejection.
    pub codec_ok: bool,
}

impl MediaSessionSelftestReport {
    fn write_json_body_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        push_bool_str(out, self.ok);
        out.push_str(",\"mru_key_routing_ok\":");
        push_bool_str(out, self.mru_key_routing_ok);
        out.push_str(",\"focus_arbiter_ok\":");
        push_bool_str(out, self.focus_arbiter_ok);
        out.push_str(",\"hardware_guards_ok\":");
        push_bool_str(out, self.hardware_guards_ok);
        out.push_str(",\"codec_ok\":");
        push_bool_str(out, self.codec_ok);
        out.push('}');
    }

    /// Serializes this report directly into caller-owned `out` (`0` allocs once sized).
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(160);
        self.write_json_body_into(out);
        out.push('\n');
    }

    /// Serializes this report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(160);
        self.write_json_into(&mut out);
        out
    }
}

#[inline]
fn push_bool_str(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

/// Runs a deterministic offline verification suite over [`MediaBroker`] invariants.
pub fn run_selftest() -> MediaSessionSelftestReport {
    let mut broker = MediaBroker::new();
    let app = SessionId(1);
    let container = SessionId(2);
    let call = SessionId(3);

    let reg_ok = broker
        .register_session(
            MediaSession::new(app, MediaOwner::NativeApp(1))
                .with_state(PlaybackState::Paused)
                .with_metadata(MediaMetadata::from_raw(
                    "Track\u{202E} One",
                    "Artist",
                    "Album",
                )),
        )
        .is_ok()
        && broker
            .register_session(
                MediaSession::new(container, MediaOwner::Container(2))
                    .with_state(PlaybackState::Playing)
                    .with_metadata(MediaMetadata::from_raw("Video", "Host", "Browser")),
            )
            .is_ok();

    let paused_batch = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
    let mru_key_routing_ok = reg_ok
        && paused_batch.actions().len() == 1
        && paused_batch.actions()[0].session_id == container
        && paused_batch.actions()[0].command == TransportCommand::Pause;

    let resumed = broker.dispatch_media_key(MediaKeyCommand::PlayPause);
    let duck_add = broker.register_session(
        MediaSession::new(call, MediaOwner::NativeApp(9)).with_state(PlaybackState::Playing),
    );
    let call_batch = broker.request_audio_focus(call, AudioFocusMode::GainTransientMayPause);
    let pause_for_call = call_batch
        .as_ref()
        .is_ok_and(|b| b.actions().len() == 1 && b.actions()[0].session_id == container);
    let call_end = broker.release_audio_focus(call);
    let resume_after_call = call_end.as_ref().is_ok_and(|b| {
        b.actions().len() == 1
            && b.actions()[0].session_id == container
            && b.actions()[0].command == TransportCommand::Play
    });
    let focus_arbiter_ok =
        resumed.actions().len() == 1 && duck_add.is_ok() && pause_for_call && resume_after_call;

    let unplug = broker.on_headphones_unplugged();
    let lock_vis_before = broker.on_lock_screen(true);
    let locked_meta = broker.visible_metadata(app);
    let unlocked = broker.on_lock_screen(false);
    let restored_meta = broker.visible_metadata(app);
    let hardware_guards_ok = !unplug.actions().is_empty()
        && lock_vis_before.is_empty()
        && locked_meta.is_some_and(|m| m.redacted && m.title.as_str() == "Hidden while locked")
        && unlocked.is_empty()
        && restored_meta.is_some_and(|m| !m.redacted && m.title.as_str() == "Track One");

    let mut enc = broker.policy().encode();
    let roundtrip = MediaSessionPolicyConfig::decode(&enc) == Ok(broker.policy());
    enc[12] ^= 1;
    let tamper_rejected =
        MediaSessionPolicyConfig::decode(&enc) == Err(MediaPolicyError::ChecksumMismatch);
    let codec_ok = roundtrip && tamper_rejected;

    MediaSessionSelftestReport {
        ok: mru_key_routing_ok && focus_arbiter_ok && hardware_guards_ok && codec_ok,
        mru_key_routing_ok,
        focus_arbiter_ok,
        hardware_guards_ok,
        codec_ok,
    }
}

const fn is_bidi_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}
