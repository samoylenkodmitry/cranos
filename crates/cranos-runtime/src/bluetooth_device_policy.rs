//! Bluetooth peripheral pairing security, automatic `A2DP`/`HFP` profile switching,
//! low-latency gamepad prioritization, and 2.4 GHz radio coexistence policy.
//!
//! Pure `#![no_std]` + `alloc` module with `#![forbid(unsafe_code)]` and zero hot-path
//! heap allocations during steady-state policy evaluation.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Binary magic header for persisted Bluetooth policy envelopes.
pub const BT_POLICY_MAGIC: &[u8; 8] = b"CRNBLU01";
/// Wire format version for `CRNBLU01`.
pub const BT_POLICY_VERSION: u32 = 1;
/// Fixed header byte length of a `CRNBLU01` payload.
pub const BT_POLICY_HEADER_LEN: usize = 8 + 4 + 8 + 4 + 2 + 2;
/// Fixed per-bonded-device wire record length in bytes.
pub const BT_BONDED_RECORD_WIRE_LEN: usize = 10;
/// Hard upper bound on Bluetooth discoverable visibility window (seconds).
pub const MAX_DISCOVERABLE_TIMEOUT_SECS: u16 = 180;
/// Default Bluetooth discoverable window (seconds).
pub const DEFAULT_DISCOVERABLE_TIMEOUT_SECS: u16 = 60;
/// Maximum persisted trusted bonded device records per `CRNBLU01` payload.
pub const MAX_BONDED_DEVICES: usize = 32;
/// Standard polling interval (ms) when a low-latency gamepad is active.
pub const GAMEPAD_POLL_INTERVAL_MS: u16 = 8;
/// Balanced polling interval (ms) for Bluetooth audio media streaming.
pub const AUDIO_MEDIA_POLL_INTERVAL_MS: u16 = 20;
/// Idle/low-power polling interval (ms) when no audio or gamepad is active.
pub const IDLE_POLL_INTERVAL_MS: u16 = 40;

/// Bluetooth peripheral device classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BtDeviceClass {
    AudioHeadphones = 0,
    AudioSpeaker = 1,
    HidKeyboard = 2,
    HidPointer = 3,
    Gamepad = 4,
    PhoneOrHost = 5,
    GenericBle = 6,
}

impl BtDeviceClass {
    /// Decodes a wire byte tag into [`BtDeviceClass`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::AudioHeadphones),
            1 => Some(Self::AudioSpeaker),
            2 => Some(Self::HidKeyboard),
            3 => Some(Self::HidPointer),
            4 => Some(Self::Gamepad),
            5 => Some(Self::PhoneOrHost),
            6 => Some(Self::GenericBle),
            _ => None,
        }
    }

    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AudioHeadphones => "audio_headphones",
            Self::AudioSpeaker => "audio_speaker",
            Self::HidKeyboard => "hid_keyboard",
            Self::HidPointer => "hid_pointer",
            Self::Gamepad => "gamepad",
            Self::PhoneOrHost => "phone_or_host",
            Self::GenericBle => "generic_ble",
        }
    }
}

/// Bluetooth Secure Simple Pairing / LE authentication method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PairingMethod {
    NumericComparison = 0,
    PasskeyEntry = 1,
    OutOfBand = 2,
    JustWorks = 3,
}

impl PairingMethod {
    /// Returns true if this pairing method authenticates against MITM keystroke/link attacks.
    pub const fn is_mitm_authenticated(self) -> bool {
        matches!(
            self,
            Self::NumericComparison | Self::PasskeyEntry | Self::OutOfBand
        )
    }

    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NumericComparison => "numeric_comparison",
            Self::PasskeyEntry => "passkey_entry",
            Self::OutOfBand => "out_of_band",
            Self::JustWorks => "just_works",
        }
    }
}

/// Preferred Bluetooth audio codec stored alongside a trusted device record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BtAudioCodec {
    Auto = 0,
    Sbc = 1,
    Aac = 2,
    Ldac = 3,
    MsbcWideband = 4,
}

impl BtAudioCodec {
    /// Decodes a wire byte tag into [`BtAudioCodec`].
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Auto),
            1 => Some(Self::Sbc),
            2 => Some(Self::Aac),
            3 => Some(Self::Ldac),
            4 => Some(Self::MsbcWideband),
            _ => None,
        }
    }

    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Sbc => "sbc",
            Self::Aac => "aac",
            Self::Ldac => "ldac",
            Self::MsbcWideband => "msbc_wideband",
        }
    }
}

/// Active Bluetooth audio output/voice profile selected by [`BtPolicyEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtAudioProfile {
    Disconnected,
    A2dpHighQuality,
    HfpWideband,
}

impl BtAudioProfile {
    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disconnected => "disconnected",
            Self::A2dpHighQuality => "a2dp_high_quality",
            Self::HfpWideband => "hfp_wideband",
        }
    }
}

/// Radio latency scheduling mode computed from connected wireless peripherals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtLatencyMode {
    Disabled,
    StandardPowerSave,
    AudioMediaBalanced,
    GamepadLowLatency,
}

impl BtLatencyMode {
    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::StandardPowerSave => "standard_power_save",
            Self::AudioMediaBalanced => "audio_media_balanced",
            Self::GamepadLowLatency => "gamepad_low_latency",
        }
    }
}

/// 2.4 GHz radio coexistence diagnostic emitted alongside Wi-Fi / VR streaming state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadioCoexWarning {
    None,
    Shared24GhzCongestion,
}

impl RadioCoexWarning {
    /// Returns canonical ASCII identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Shared24GhzCongestion => "shared_24ghz_congestion",
        }
    }
}

/// Caller identity requesting a Bluetooth control-plane operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtCaller {
    HostSystem,
    LockScreenUi,
    ContainerApp(u32),
    UntrustedRemote,
}

impl BtCaller {
    const fn is_host_authorized(self) -> bool {
        matches!(self, Self::HostSystem)
    }
}

/// Errors returned by Bluetooth pairing, discoverability, bond management, and `CRNBLU01` codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtError {
    InvalidBdAddr,
    PairingBlockedWhileLocked,
    AirgapRadioDisabled,
    RadioDisabled,
    WeakPairingForHidKeyboard,
    UnauthorizedCaller,
    InvalidDiscoverableWindow,
    DeviceNotTrustedOrBonded,
    BondedTableFull,
    DuplicateBdAddr,
    BondDecisionMismatch,
    Truncated,
    TrailingBytes,
    BadMagic,
    UnsupportedVersion(u32),
    CorruptCrc,
    MalformedField(&'static str),
}

impl fmt::Display for BtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBdAddr => f.write_str("invalid zero or broadcast Bluetooth address"),
            Self::PairingBlockedWhileLocked => {
                f.write_str("Bluetooth pairing blocked while lock screen is active")
            }
            Self::AirgapRadioDisabled => f.write_str("Bluetooth disabled by hardware/net airgap"),
            Self::RadioDisabled => f.write_str("Bluetooth radio disabled by policy"),
            Self::WeakPairingForHidKeyboard => {
                f.write_str("HID keyboard strictly rejects unauthenticated JustWorks pairing")
            }
            Self::UnauthorizedCaller => {
                f.write_str("caller lacks host privilege for Bluetooth policy control")
            }
            Self::InvalidDiscoverableWindow => {
                f.write_str("discoverable timeout must be within 1..=180 seconds")
            }
            Self::DeviceNotTrustedOrBonded => {
                f.write_str("device is not an auto-connect trusted bonded peripheral")
            }
            Self::BondedTableFull => f.write_str("bonded Bluetooth device table full"),
            Self::DuplicateBdAddr => f.write_str("duplicate Bluetooth device address"),
            Self::BondDecisionMismatch => {
                f.write_str("bond record does not match approved pairing decision")
            }
            Self::Truncated => f.write_str("CRNBLU01 payload truncated"),
            Self::TrailingBytes => f.write_str("CRNBLU01 payload has trailing bytes"),
            Self::BadMagic => f.write_str("invalid CRNBLU01 magic header"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported CRNBLU01 version {v}"),
            Self::CorruptCrc => f.write_str("CRNBLU01 CRC32 mismatch"),
            Self::MalformedField(name) => write!(f, "malformed CRNBLU01 field: {name}"),
        }
    }
}

/// Validated 48-bit Bluetooth MAC address (`BD_ADDR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BdAddr(pub [u8; 6]);

impl BdAddr {
    /// Returns true if `bytes` is neither all-zero nor all-ones broadcast.
    pub const fn is_valid(bytes: [u8; 6]) -> bool {
        let all_zero = bytes[0] == 0
            && bytes[1] == 0
            && bytes[2] == 0
            && bytes[3] == 0
            && bytes[4] == 0
            && bytes[5] == 0;
        let all_ff = bytes[0] == 0xff
            && bytes[1] == 0xff
            && bytes[2] == 0xff
            && bytes[3] == 0xff
            && bytes[4] == 0xff
            && bytes[5] == 0xff;
        !all_zero && !all_ff
    }

    /// Validates and constructs a [`BdAddr`], rejecting `00:00:00:00:00:00` and `FF:FF:FF:FF:FF:FF`.
    pub const fn new(bytes: [u8; 6]) -> Result<Self, BtError> {
        if Self::is_valid(bytes) {
            Ok(Self(bytes))
        } else {
            Err(BtError::InvalidBdAddr)
        }
    }

    /// Formats colon-delimited lowercase hex (`aa:bb:cc:dd:ee:ff`) into `out` without
    /// formatting-dispatch overhead.
    pub fn write_str_into(&self, out: &mut String) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [b':'; 17];
        for i in 0..6 {
            let b = self.0[i];
            buf[i * 3] = HEX[(b >> 4) as usize];
            buf[i * 3 + 1] = HEX[(b & 0x0f) as usize];
        }
        if let Ok(s) = core::str::from_utf8(&buf) {
            out.push_str(s);
        }
    }
}

#[inline]
const fn bd_addr_key(bytes: [u8; 6]) -> u64 {
    (bytes[0] as u64)
        | ((bytes[1] as u64) << 8)
        | ((bytes[2] as u64) << 16)
        | ((bytes[3] as u64) << 24)
        | ((bytes[4] as u64) << 32)
        | ((bytes[5] as u64) << 40)
}

impl fmt::Display for BdAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02x}:{:02x}:{:02x}:{:02x}:{:02x}:{:02x}",
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5]
        )
    }
}

/// Persisted bonded peripheral metadata (strictly stores zero plaintext link keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BondedDeviceRecord {
    pub bd_addr: BdAddr,
    pub class: BtDeviceClass,
    pub trusted: bool,
    pub auto_connect: bool,
    pub preferred_codec: BtAudioCodec,
}

/// Persistent Bluetooth security, audio-switching, and discoverability configuration (`CRNBLU01`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BtPolicyConfig {
    pub generation: u64,
    pub radio_enabled: bool,
    pub auto_reconnect: bool,
    pub auto_switch_hfp_on_call: bool,
    pub require_mitm_for_hid: bool,
    pub discoverable_timeout_secs: u16,
    pub bonded_devices: Vec<BondedDeviceRecord>,
}

impl Default for BtPolicyConfig {
    fn default() -> Self {
        Self {
            generation: 1,
            radio_enabled: true,
            auto_reconnect: true,
            auto_switch_hfp_on_call: true,
            require_mitm_for_hid: true,
            discoverable_timeout_secs: DEFAULT_DISCOVERABLE_TIMEOUT_SECS,
            bonded_devices: Vec::new(),
        }
    }
}

impl BtPolicyConfig {
    /// Validates bounds, bounded discoverable window, and uniqueness of bonded device addresses.
    pub fn validate(&self) -> Result<(), BtError> {
        if self.discoverable_timeout_secs == 0
            || self.discoverable_timeout_secs > MAX_DISCOVERABLE_TIMEOUT_SECS
        {
            return Err(BtError::InvalidDiscoverableWindow);
        }
        if self.bonded_devices.len() > MAX_BONDED_DEVICES {
            return Err(BtError::BondedTableFull);
        }
        for (i, rec) in self.bonded_devices.iter().enumerate() {
            if !BdAddr::is_valid(rec.bd_addr.0) {
                return Err(BtError::InvalidBdAddr);
            }
            let key = bd_addr_key(rec.bd_addr.0);
            if self.bonded_devices[..i]
                .iter()
                .any(|other| bd_addr_key(other.bd_addr.0) == key)
            {
                return Err(BtError::DuplicateBdAddr);
            }
        }
        Ok(())
    }

    /// Encodes this configuration directly into caller-owned `out` with zero allocations once
    /// `out` holds sufficient capacity (`<= 28 + 32 * 10 + 4 = 352` bytes).
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), BtError> {
        self.validate()?;
        out.clear();
        out.reserve(
            BT_POLICY_HEADER_LEN + self.bonded_devices.len() * BT_BONDED_RECORD_WIRE_LEN + 4,
        );
        out.extend_from_slice(BT_POLICY_MAGIC);
        out.extend_from_slice(&BT_POLICY_VERSION.to_le_bytes());
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.push(u8::from(self.radio_enabled));
        out.push(u8::from(self.auto_reconnect));
        out.push(u8::from(self.auto_switch_hfp_on_call));
        out.push(u8::from(self.require_mitm_for_hid));
        out.extend_from_slice(&self.discoverable_timeout_secs.to_le_bytes());
        out.extend_from_slice(&(self.bonded_devices.len() as u16).to_le_bytes());
        for rec in &self.bonded_devices {
            out.extend_from_slice(&rec.bd_addr.0);
            out.push(rec.class as u8);
            out.push(u8::from(rec.trusted));
            out.push(u8::from(rec.auto_connect));
            out.push(rec.preferred_codec as u8);
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes this configuration into a CRC32-authenticated `CRNBLU01` payload (never stores
    /// raw Bluetooth link keys).
    pub fn encode(&self) -> Result<Vec<u8>, BtError> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Strictly decodes and CRC32-authenticates a `CRNBLU01` payload in-place into `self`,
    /// reusing `self.bonded_devices` capacity (`0` allocations once sized) and leaving `self`
    /// unmodified on error.
    pub fn decode_into(&mut self, raw: &[u8]) -> Result<(), BtError> {
        const MIN_LEN: usize = BT_POLICY_HEADER_LEN + 4;
        if raw.len() < MIN_LEN {
            return Err(BtError::Truncated);
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(BtError::CorruptCrc);
        }

        let mut cur = PolicyCursor::new(body);
        if cur.take(8)? != BT_POLICY_MAGIC {
            return Err(BtError::BadMagic);
        }
        let version = cur.u32()?;
        if version != BT_POLICY_VERSION {
            return Err(BtError::UnsupportedVersion(version));
        }
        let generation = cur.u64()?;
        let radio_enabled = cur.bool("radio_enabled")?;
        let auto_reconnect = cur.bool("auto_reconnect")?;
        let auto_switch_hfp_on_call = cur.bool("auto_switch_hfp_on_call")?;
        let require_mitm_for_hid = cur.bool("require_mitm_for_hid")?;
        let discoverable_timeout_secs = cur.u16()?;
        let bonded_count = usize::from(cur.u16()?);
        if bonded_count > MAX_BONDED_DEVICES {
            return Err(BtError::BondedTableFull);
        }
        let expected_body_len = BT_POLICY_HEADER_LEN + bonded_count * BT_BONDED_RECORD_WIRE_LEN;
        if body.len() < expected_body_len {
            return Err(BtError::Truncated);
        }
        if body.len() > expected_body_len {
            return Err(BtError::TrailingBytes);
        }
        if discoverable_timeout_secs == 0
            || discoverable_timeout_secs > MAX_DISCOVERABLE_TIMEOUT_SECS
        {
            return Err(BtError::InvalidDiscoverableWindow);
        }

        // Validate every record in-place on the wire slice first so errors leave `self` untouched
        // without copying or zero-initializing large temporary stack arrays.
        let recs_wire = &body[BT_POLICY_HEADER_LEN..];
        for i in 0..bonded_count {
            let off = i * BT_BONDED_RECORD_WIRE_LEN;
            let rec = &recs_wire[off..off + BT_BONDED_RECORD_WIRE_LEN];
            let mac: [u8; 6] = rec[0..6].try_into().unwrap();
            if !BdAddr::is_valid(mac) {
                return Err(BtError::InvalidBdAddr);
            }
            if BtDeviceClass::from_u8(rec[6]).is_none() {
                return Err(BtError::MalformedField("bonded_device.class"));
            }
            if rec[7] > 1 {
                return Err(BtError::MalformedField("bonded_device.trusted"));
            }
            if rec[8] > 1 {
                return Err(BtError::MalformedField("bonded_device.auto_connect"));
            }
            if BtAudioCodec::from_u8(rec[9]).is_none() {
                return Err(BtError::MalformedField("bonded_device.preferred_codec"));
            }
            for j in 0..i {
                let prev_off = j * BT_BONDED_RECORD_WIRE_LEN;
                if recs_wire[prev_off..prev_off + 6] == mac {
                    return Err(BtError::DuplicateBdAddr);
                }
            }
        }

        self.generation = generation;
        self.radio_enabled = radio_enabled;
        self.auto_reconnect = auto_reconnect;
        self.auto_switch_hfp_on_call = auto_switch_hfp_on_call;
        self.require_mitm_for_hid = require_mitm_for_hid;
        self.discoverable_timeout_secs = discoverable_timeout_secs;
        self.bonded_devices.clear();
        for i in 0..bonded_count {
            let off = i * BT_BONDED_RECORD_WIRE_LEN;
            let rec = &recs_wire[off..off + BT_BONDED_RECORD_WIRE_LEN];
            self.bonded_devices.push(BondedDeviceRecord {
                bd_addr: BdAddr(rec[0..6].try_into().unwrap()),
                class: BtDeviceClass::from_u8(rec[6]).unwrap(),
                trusted: rec[7] == 1,
                auto_connect: rec[8] == 1,
                preferred_codec: BtAudioCodec::from_u8(rec[9]).unwrap(),
            });
        }
        Ok(())
    }

    /// Strictly decodes and CRC32-authenticates a `CRNBLU01` payload fail-closed.
    pub fn decode(raw: &[u8]) -> Result<Self, BtError> {
        let mut cfg = Self::default();
        cfg.decode_into(raw)?;
        Ok(cfg)
    }

    /// Decodes `raw`, returning safe default policy fail-closed on any error.
    pub fn decode_or_default(raw: &[u8]) -> (Self, Option<BtError>) {
        match Self::decode(raw) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

struct PolicyCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PolicyCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BtError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(BtError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, BtError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self, field: &'static str) -> Result<bool, BtError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BtError::MalformedField(field)),
        }
    }

    fn u16(&mut self) -> Result<u16, BtError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, BtError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, BtError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Bluetooth discoverable advertising visibility state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscoverableState {
    Off,
    Active { expires_at_secs: u64 },
}

/// Incoming peripheral pairing evaluation request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairingRequest {
    pub caller: BtCaller,
    pub bd_addr: [u8; 6],
    pub class: BtDeviceClass,
    pub method: PairingMethod,
}

/// Approved pairing decision returned by [`BtPolicyEngine::evaluate_pairing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairingDecision {
    pub bd_addr: BdAddr,
    pub class: BtDeviceClass,
    pub method: PairingMethod,
    pub mitm_protected: bool,
}

/// Live audio & wireless topology snapshot consumed without allocation by profile/coex arbiter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioCoexInput {
    pub airgap_enabled: bool,
    pub radio_enabled: bool,
    pub headphones_connected: bool,
    pub speaker_connected: bool,
    pub gamepad_connected: bool,
    pub active_voice_call: bool,
    pub voice_call_needs_bt_mic: bool,
    pub hardware_mic_muted: bool,
    pub wifi_band_ghz: u8,
    pub vr_streaming_active: bool,
}

/// Profile, polling interval, and 2.4 GHz coexistence output computed in one zero-alloc step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioCoexDecision {
    pub audio_profile: BtAudioProfile,
    pub latency_mode: BtLatencyMode,
    pub polling_interval_ms: u16,
    pub coex_warning: RadioCoexWarning,
    pub prioritize_low_latency_gamepad: bool,
    pub hfp_suppressed_by_mic_mute: bool,
}

/// Evaluates audio profile switching and 2.4 GHz Wi-Fi/VR coexistence with zero heap allocation.
pub const fn evaluate_audio_and_coex(
    config_radio_enabled: bool,
    auto_switch_hfp_on_call: bool,
    input: &AudioCoexInput,
) -> AudioCoexDecision {
    if input.airgap_enabled || !config_radio_enabled || !input.radio_enabled {
        return AudioCoexDecision {
            audio_profile: BtAudioProfile::Disconnected,
            latency_mode: BtLatencyMode::Disabled,
            polling_interval_ms: 0,
            coex_warning: RadioCoexWarning::None,
            prioritize_low_latency_gamepad: false,
            hfp_suppressed_by_mic_mute: false,
        };
    }

    let hfp_wanted =
        auto_switch_hfp_on_call && input.active_voice_call && input.voice_call_needs_bt_mic;
    let hfp_suppressed_by_mic_mute =
        input.headphones_connected && hfp_wanted && input.hardware_mic_muted;

    let audio_profile = if input.headphones_connected {
        if hfp_wanted && !input.hardware_mic_muted {
            BtAudioProfile::HfpWideband
        } else {
            BtAudioProfile::A2dpHighQuality
        }
    } else if input.speaker_connected {
        BtAudioProfile::A2dpHighQuality
    } else {
        BtAudioProfile::Disconnected
    };

    let has_bt_audio = input.headphones_connected || input.speaker_connected;
    let (latency_mode, polling_interval_ms, prioritize_low_latency_gamepad) =
        if input.gamepad_connected {
            (
                BtLatencyMode::GamepadLowLatency,
                GAMEPAD_POLL_INTERVAL_MS,
                true,
            )
        } else if has_bt_audio {
            (
                BtLatencyMode::AudioMediaBalanced,
                AUDIO_MEDIA_POLL_INTERVAL_MS,
                false,
            )
        } else {
            (
                BtLatencyMode::StandardPowerSave,
                IDLE_POLL_INTERVAL_MS,
                false,
            )
        };

    let active_24ghz_bt_or_vr =
        has_bt_audio || input.gamepad_connected || input.vr_streaming_active;
    let coex_warning = if input.wifi_band_ghz == 2 && active_24ghz_bt_or_vr {
        RadioCoexWarning::Shared24GhzCongestion
    } else {
        RadioCoexWarning::None
    };

    AudioCoexDecision {
        audio_profile,
        latency_mode,
        polling_interval_ms,
        coex_warning,
        prioritize_low_latency_gamepad,
        hfp_suppressed_by_mic_mute,
    }
}

/// Maps a Wi-Fi center frequency (MHz) to coarse radio band (`2`, `5`, `6`, or `0` when inactive).
pub const fn wifi_band_from_freq_mhz(freq_mhz: u64) -> u8 {
    match freq_mhz {
        2400..=2500 => 2,
        5000..=5920 => 5,
        5925..=7125 => 6,
        _ => 0,
    }
}

/// Stateful host-owned Bluetooth security, discoverability, bond, and audio policy engine.
#[derive(Clone, Debug)]
pub struct BtPolicyEngine {
    config: BtPolicyConfig,
    discoverable: DiscoverableState,
}

impl BtPolicyEngine {
    /// Initializes a validated [`BtPolicyEngine`] with discoverability initially off.
    pub fn new(config: BtPolicyConfig) -> Result<Self, BtError> {
        config.validate()?;
        Ok(Self {
            config,
            discoverable: DiscoverableState::Off,
        })
    }

    /// Returns a read-only reference to the active configuration.
    pub fn config(&self) -> &BtPolicyConfig {
        &self.config
    }

    /// Returns current discoverability state.
    pub const fn discoverable_state(&self) -> DiscoverableState {
        self.discoverable
    }

    /// Advances discoverability expiry and enforces immediate shutdown on lock screen, airgap,
    /// or radio-off transitions without allocating memory.
    pub fn tick(&mut self, now_secs: u64, lock_screen_active: bool, airgap_enabled: bool) {
        if lock_screen_active || airgap_enabled || !self.config.radio_enabled {
            self.discoverable = DiscoverableState::Off;
            return;
        }
        if let DiscoverableState::Active { expires_at_secs } = self.discoverable
            && now_secs >= expires_at_secs
        {
            self.discoverable = DiscoverableState::Off;
        }
    }

    /// Starts or stops bounded Bluetooth discoverability; blocked fail-closed on lock screen,
    /// airgap, or non-host callers.
    pub fn set_discoverable(
        &mut self,
        caller: BtCaller,
        enable: bool,
        requested_secs: Option<u16>,
        now_secs: u64,
        lock_screen_active: bool,
        airgap_enabled: bool,
    ) -> Result<DiscoverableState, BtError> {
        self.tick(now_secs, lock_screen_active, airgap_enabled);
        if !caller.is_host_authorized() {
            return Err(BtError::UnauthorizedCaller);
        }
        if !enable {
            self.discoverable = DiscoverableState::Off;
            return Ok(self.discoverable);
        }
        if airgap_enabled {
            return Err(BtError::AirgapRadioDisabled);
        }
        if !self.config.radio_enabled {
            return Err(BtError::RadioDisabled);
        }
        if lock_screen_active {
            return Err(BtError::PairingBlockedWhileLocked);
        }
        let secs = requested_secs.unwrap_or(self.config.discoverable_timeout_secs);
        if secs == 0 || secs > MAX_DISCOVERABLE_TIMEOUT_SECS {
            return Err(BtError::InvalidDiscoverableWindow);
        }
        let capped = secs.min(self.config.discoverable_timeout_secs);
        self.discoverable = DiscoverableState::Active {
            expires_at_secs: now_secs.saturating_add(u64::from(capped)),
        };
        Ok(self.discoverable)
    }

    /// Evaluates a new Bluetooth pairing request fail-closed with zero heap allocation.
    pub fn evaluate_pairing(
        &mut self,
        req: &PairingRequest,
        now_secs: u64,
        lock_screen_active: bool,
        airgap_enabled: bool,
    ) -> Result<PairingDecision, BtError> {
        self.tick(now_secs, lock_screen_active, airgap_enabled);

        if airgap_enabled {
            return Err(BtError::AirgapRadioDisabled);
        }
        if !self.config.radio_enabled {
            return Err(BtError::RadioDisabled);
        }
        if !req.caller.is_host_authorized() {
            return Err(BtError::UnauthorizedCaller);
        }
        if lock_screen_active {
            return Err(BtError::PairingBlockedWhileLocked);
        }
        let bd_addr = BdAddr::new(req.bd_addr)?;
        if req.class == BtDeviceClass::HidKeyboard && !req.method.is_mitm_authenticated() {
            return Err(BtError::WeakPairingForHidKeyboard);
        }

        Ok(PairingDecision {
            bd_addr,
            class: req.class,
            method: req.method,
            mitm_protected: req.method.is_mitm_authenticated(),
        })
    }

    /// Stores or updates a trusted bonded peripheral strictly from an approved [`PairingDecision`].
    pub fn commit_bond(
        &mut self,
        caller: BtCaller,
        decision: &PairingDecision,
        trusted: bool,
        auto_connect: bool,
        preferred_codec: BtAudioCodec,
    ) -> Result<(), BtError> {
        if !caller.is_host_authorized() {
            return Err(BtError::UnauthorizedCaller);
        }
        if !BdAddr::is_valid(decision.bd_addr.0) {
            return Err(BtError::InvalidBdAddr);
        }
        if decision.class == BtDeviceClass::HidKeyboard && !decision.mitm_protected {
            return Err(BtError::WeakPairingForHidKeyboard);
        }
        let new_rec = BondedDeviceRecord {
            bd_addr: decision.bd_addr,
            class: decision.class,
            trusted,
            auto_connect,
            preferred_codec,
        };
        if let Some(existing) = self
            .config
            .bonded_devices
            .iter_mut()
            .find(|r| r.bd_addr == decision.bd_addr)
        {
            *existing = new_rec;
            return Ok(());
        }
        if self.config.bonded_devices.len() >= MAX_BONDED_DEVICES {
            return Err(BtError::BondedTableFull);
        }
        self.config.bonded_devices.push(new_rec);
        Ok(())
    }

    /// Removes a bonded device record on host authorization.
    pub fn remove_bond(&mut self, caller: BtCaller, bd_addr: [u8; 6]) -> Result<bool, BtError> {
        if !caller.is_host_authorized() {
            return Err(BtError::UnauthorizedCaller);
        }
        let addr = BdAddr::new(bd_addr)?;
        let before = self.config.bonded_devices.len();
        self.config.bonded_devices.retain(|r| r.bd_addr != addr);
        Ok(self.config.bonded_devices.len() != before)
    }

    /// Evaluates auto-reconnect eligibility for a previously bonded peripheral without allocating.
    pub fn evaluate_bonded_reconnect(
        &self,
        bd_addr: [u8; 6],
        airgap_enabled: bool,
    ) -> Result<BondedDeviceRecord, BtError> {
        if airgap_enabled {
            return Err(BtError::AirgapRadioDisabled);
        }
        if !self.config.radio_enabled || !self.config.auto_reconnect {
            return Err(BtError::RadioDisabled);
        }
        let addr = BdAddr::new(bd_addr)?;
        self.config
            .bonded_devices
            .iter()
            .copied()
            .find(|r| r.bd_addr == addr && r.trusted && r.auto_connect)
            .ok_or(BtError::DeviceNotTrustedOrBonded)
    }

    /// Updates software radio enable state on host authority, stopping discoverability immediately
    /// when disabled.
    pub fn set_radio_enabled(&mut self, caller: BtCaller, enabled: bool) -> Result<(), BtError> {
        if !caller.is_host_authorized() {
            return Err(BtError::UnauthorizedCaller);
        }
        self.config.radio_enabled = enabled;
        if !enabled {
            self.discoverable = DiscoverableState::Off;
        }
        Ok(())
    }

    /// Applies host configuration atomically without modifying live state if validation fails.
    pub fn apply_config(
        &mut self,
        caller: BtCaller,
        config: BtPolicyConfig,
    ) -> Result<(), BtError> {
        if !caller.is_host_authorized() {
            return Err(BtError::UnauthorizedCaller);
        }
        config.validate()?;
        self.config = config;
        if !self.config.radio_enabled {
            self.discoverable = DiscoverableState::Off;
        }
        Ok(())
    }

    /// Evaluates audio profile switching, gamepad low-latency mode, and 2.4 GHz coexistence.
    pub fn evaluate_audio_and_coex(&self, input: &AudioCoexInput) -> AudioCoexDecision {
        evaluate_audio_and_coex(
            self.config.radio_enabled,
            self.config.auto_switch_hfp_on_call,
            input,
        )
    }
}

/// Deterministic self-test report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BtPolicySelftestReport {
    pub passed: bool,
    pub discoverable_lock_airgap_verified: bool,
    pub hid_keyboard_mitm_verified: bool,
    pub a2dp_hfp_lifecycle_verified: bool,
    pub gamepad_coex_verified: bool,
    pub codec_crc_verified: bool,
    pub detail: String,
}

impl BtPolicySelftestReport {
    /// Streams this self-test report as compact JSON directly into `out` without allocating
    /// intermediate strings.
    pub fn write_json_into(&self, out: &mut String) {
        out.reserve(240 + self.detail.len());
        out.push_str("{\"ok\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"discoverable_lock_airgap_verified\":");
        out.push_str(if self.discoverable_lock_airgap_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"hid_keyboard_mitm_verified\":");
        out.push_str(if self.hid_keyboard_mitm_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"a2dp_hfp_lifecycle_verified\":");
        out.push_str(if self.a2dp_hfp_lifecycle_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"gamepad_coex_verified\":");
        out.push_str(if self.gamepad_coex_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"codec_crc_verified\":");
        out.push_str(if self.codec_crc_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"detail\":\"");
        crate::print_spool_policy::push_detail_escaped(out, &self.detail);
        out.push_str("\"}");
    }

    /// Serializes this self-test report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json_into(&mut out);
        out
    }
}

/// Executes deterministic verification of discoverability expiration & lock/airgap blocks,
/// `HidKeyboard` `JustWorks` rejection, `A2DP <-> HFP` call/mic-mute transitions, gamepad 2.4 GHz
/// coexistence diagnostics, and `CRNBLU01` CRC32 round-trip tampering rejection.
pub fn run_selftest() -> BtPolicySelftestReport {
    let mut engine = match BtPolicyEngine::new(BtPolicyConfig::default()) {
        Ok(e) => e,
        Err(_) => {
            return BtPolicySelftestReport {
                passed: false,
                discoverable_lock_airgap_verified: false,
                hid_keyboard_mitm_verified: false,
                a2dp_hfp_lifecycle_verified: false,
                gamepad_coex_verified: false,
                codec_crc_verified: false,
                detail: String::from("default policy engine initialization failed"),
            };
        }
    };

    let disc_on = engine.set_discoverable(BtCaller::HostSystem, true, Some(60), 100, false, false)
        == Ok(DiscoverableState::Active {
            expires_at_secs: 160,
        });
    engine.tick(160, false, false);
    let disc_expired = engine.discoverable_state() == DiscoverableState::Off;
    let _ = engine.set_discoverable(BtCaller::HostSystem, true, Some(60), 200, false, false);
    engine.tick(205, true, false);
    let lock_killed_disc = engine.discoverable_state() == DiscoverableState::Off
        && engine.set_discoverable(BtCaller::HostSystem, true, Some(60), 206, true, false)
            == Err(BtError::PairingBlockedWhileLocked)
        && engine.set_discoverable(BtCaller::HostSystem, true, Some(60), 206, false, true)
            == Err(BtError::AirgapRadioDisabled);
    let invalid_addr_denied = engine.evaluate_pairing(
        &PairingRequest {
            caller: BtCaller::HostSystem,
            bd_addr: [0u8; 6],
            class: BtDeviceClass::AudioHeadphones,
            method: PairingMethod::JustWorks,
        },
        300,
        false,
        false,
    ) == Err(BtError::InvalidBdAddr);
    let discoverable_lock_airgap_verified =
        disc_on && disc_expired && lock_killed_disc && invalid_addr_denied;

    let weak_kbd = engine.evaluate_pairing(
        &PairingRequest {
            caller: BtCaller::HostSystem,
            bd_addr: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
            class: BtDeviceClass::HidKeyboard,
            method: PairingMethod::JustWorks,
        },
        310,
        false,
        false,
    ) == Err(BtError::WeakPairingForHidKeyboard);
    let mitm_kbd = engine
        .evaluate_pairing(
            &PairingRequest {
                caller: BtCaller::HostSystem,
                bd_addr: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
                class: BtDeviceClass::HidKeyboard,
                method: PairingMethod::PasskeyEntry,
            },
            310,
            false,
            false,
        )
        .is_ok();
    let container_denied = engine.evaluate_pairing(
        &PairingRequest {
            caller: BtCaller::ContainerApp(7),
            bd_addr: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
            class: BtDeviceClass::AudioHeadphones,
            method: PairingMethod::NumericComparison,
        },
        310,
        false,
        false,
    ) == Err(BtError::UnauthorizedCaller);
    let hid_keyboard_mitm_verified = weak_kbd && mitm_kbd && container_denied;

    let base_audio = AudioCoexInput {
        airgap_enabled: false,
        radio_enabled: true,
        headphones_connected: true,
        speaker_connected: false,
        gamepad_connected: false,
        active_voice_call: false,
        voice_call_needs_bt_mic: false,
        hardware_mic_muted: false,
        wifi_band_ghz: 5,
        vr_streaming_active: false,
    };
    let idle_a2dp = engine.evaluate_audio_and_coex(&base_audio).audio_profile
        == BtAudioProfile::A2dpHighQuality;
    let call_hfp = engine
        .evaluate_audio_and_coex(&AudioCoexInput {
            active_voice_call: true,
            voice_call_needs_bt_mic: true,
            ..base_audio
        })
        .audio_profile
        == BtAudioProfile::HfpWideband;
    let muted_restores_a2dp = {
        let dec = engine.evaluate_audio_and_coex(&AudioCoexInput {
            active_voice_call: true,
            voice_call_needs_bt_mic: true,
            hardware_mic_muted: true,
            ..base_audio
        });
        dec.audio_profile == BtAudioProfile::A2dpHighQuality && dec.hfp_suppressed_by_mic_mute
    };
    let end_call_a2dp = engine.evaluate_audio_and_coex(&base_audio).audio_profile
        == BtAudioProfile::A2dpHighQuality;
    let a2dp_hfp_lifecycle_verified = idle_a2dp && call_hfp && muted_restores_a2dp && end_call_a2dp;

    let gamepad_coex = engine.evaluate_audio_and_coex(&AudioCoexInput {
        gamepad_connected: true,
        wifi_band_ghz: 2,
        ..base_audio
    });
    let clean_5ghz = engine.evaluate_audio_and_coex(&AudioCoexInput {
        gamepad_connected: true,
        wifi_band_ghz: 5,
        ..base_audio
    });
    let gamepad_coex_verified = gamepad_coex.prioritize_low_latency_gamepad
        && gamepad_coex.latency_mode == BtLatencyMode::GamepadLowLatency
        && gamepad_coex.coex_warning == RadioCoexWarning::Shared24GhzCongestion
        && clean_5ghz.coex_warning == RadioCoexWarning::None;

    let cfg = BtPolicyConfig {
        generation: 9,
        radio_enabled: true,
        auto_reconnect: true,
        auto_switch_hfp_on_call: true,
        require_mitm_for_hid: true,
        discoverable_timeout_secs: 90,
        bonded_devices: alloc::vec![BondedDeviceRecord {
            bd_addr: BdAddr([0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01]),
            class: BtDeviceClass::AudioHeadphones,
            trusted: true,
            auto_connect: true,
            preferred_codec: BtAudioCodec::Aac,
        }],
    };
    let codec_crc_verified = match cfg.encode() {
        Ok(mut raw) => {
            let roundtrip = BtPolicyConfig::decode(&raw) == Ok(cfg);
            raw[10] ^= 0x01;
            let (fallback, err) = BtPolicyConfig::decode_or_default(&raw);
            roundtrip && err == Some(BtError::CorruptCrc) && fallback == BtPolicyConfig::default()
        }
        Err(_) => false,
    };

    let passed = discoverable_lock_airgap_verified
        && hid_keyboard_mitm_verified
        && a2dp_hfp_lifecycle_verified
        && gamepad_coex_verified
        && codec_crc_verified;
    let detail = if passed {
        String::from(
            "all Bluetooth pairing security, A2DP/HFP switching, 2.4 GHz coex, and CRNBLU01 checks passed",
        )
    } else {
        use core::fmt::Write;
        let mut msg = String::with_capacity(96);
        let _ = write!(
            &mut msg,
            "selftest failed: disc={discoverable_lock_airgap_verified} hid={hid_keyboard_mitm_verified} a2dp={a2dp_hfp_lifecycle_verified} coex={gamepad_coex_verified} codec={codec_crc_verified}"
        );
        msg
    };

    BtPolicySelftestReport {
        passed,
        discoverable_lock_airgap_verified,
        hid_keyboard_mitm_verified,
        a2dp_hfp_lifecycle_verified,
        gamepad_coex_verified,
        codec_crc_verified,
        detail,
    }
}
