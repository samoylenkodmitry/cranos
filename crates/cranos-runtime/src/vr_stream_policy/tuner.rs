use core::fmt::{Display, Formatter};

use crate::vr_bus::Codec;

use super::transport::VrTransportKind;

/// Video compression codec negotiated between CranOS host NVENC and Quest headset decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum VrCodec {
    /// H.264 / AVC (broad compatibility fallback).
    H264 = 0,
    /// H.265 / HEVC (default low-latency high-detail stereo codec).
    #[default]
    Hevc = 1,
    /// AV1 hardware encode/decode (selected when bandwidth efficiency wins at mid bitrates).
    Av1 = 2,
}

impl VrCodec {
    /// Wire-string representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Av1 => "av1",
        }
    }

    /// Wire byte representation.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::H264),
            1 => Some(Self::Hevc),
            2 => Some(Self::Av1),
            _ => None,
        }
    }

    /// Maps cleanly onto existing `vr_bus::Codec` transports (`Av1` maps to `Codec::Hevc`).
    pub const fn to_bus_codec(self) -> Codec {
        match self {
            Self::H264 => Codec::H264,
            Self::Hevc | Self::Av1 => Codec::Hevc,
        }
    }
}

impl From<Codec> for VrCodec {
    fn from(value: Codec) -> Self {
        match value {
            Codec::H264 => Self::H264,
            Codec::Hevc => Self::Hevc,
        }
    }
}

/// Errors returned by VR link probe tuning, stream profile validation, and persistence codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolicyError {
    /// Measured link/encode probe parameter is zero or out of range.
    InvalidProbe(&'static str),
    /// Recommended or persisted stream setting falls outside supported bounds.
    InvalidProfile(&'static str),
    /// Binary `CRNVRS01` policy ledger failed magic, version, length, or CRC32 authentication.
    CorruptLedger(&'static str),
}

impl Display for PolicyError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidProbe(msg) | Self::InvalidProfile(msg) | Self::CorruptLedger(msg) => {
                write!(f, "{msg}")
            }
        }
    }
}

/// Host + transport measurement collected during "Test for Recommended Settings".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrLinkProbe {
    /// Active transport under test.
    pub transport: VrTransportKind,
    /// Measured host NVENC encode duration per stereo frame, in microseconds.
    pub encode_us: u32,
    /// Measured or nominal headset hardware decode budget, in microseconds.
    pub decode_us: u32,
    /// Sustained measured transport throughput in kbps.
    pub throughput_kbps: u32,
    /// Measured round-trip latency in microseconds.
    pub rtt_us: u32,
    /// Measured packet loss in parts per million (`0..=1_000_000`).
    pub loss_ppm: u32,
    /// Whether headset advertises HEVC decode support.
    pub supports_hevc: bool,
    /// Whether host+headset both advertise AV1 hardware support.
    pub supports_av1: bool,
}

/// Tuned CranVR streaming profile emitted by [`recommend_settings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrRecommendedProfile {
    /// Target headset refresh rate (`72`, `90`, or `120` Hz).
    pub refresh_hz: u32,
    /// Render resolution scale percentage (`70..=130`).
    pub resolution_scale_pct: u8,
    /// Selected compression codec.
    pub codec: VrCodec,
    /// Target video stream bitrate in kbps.
    pub target_bitrate_kbps: u32,
    /// Enables sliced NVENC low-latency pipeline overlapping encode/TX/decode.
    pub sliced_encoding: bool,
    /// Headroom safety margin applied to throughput cap, in percent.
    pub safety_margin_pct: u8,
}

impl Default for VrRecommendedProfile {
    fn default() -> Self {
        Self {
            refresh_hz: 120,
            resolution_scale_pct: 100,
            codec: VrCodec::Hevc,
            target_bitrate_kbps: 120_000,
            sliced_encoding: true,
            safety_margin_pct: 30,
        }
    }
}

impl VrRecommendedProfile {
    /// Validates refresh rate (`72 | 90 | 120`), scale (`70..=130`), and bitrate bounds.
    pub fn validate(&self) -> Result<(), PolicyError> {
        if !matches!(self.refresh_hz, 72 | 90 | 120) {
            return Err(PolicyError::InvalidProfile(
                "refresh_hz must be 72, 90, or 120",
            ));
        }
        if !(70..=130).contains(&self.resolution_scale_pct) {
            return Err(PolicyError::InvalidProfile(
                "resolution_scale_pct must be within 70..=130",
            ));
        }
        if !(15_000..=300_000).contains(&self.target_bitrate_kbps) {
            return Err(PolicyError::InvalidProfile(
                "target_bitrate_kbps must be within 15_000..=300_000",
            ));
        }
        Ok(())
    }
}

/// Computes deterministic recommended VR stream settings from a measured [`VrLinkProbe`].
///
/// Mirrors CranVR's "Test for Recommended Settings" pipeline so healthy USB/Wi-Fi 6E setups lock
/// cleanly at `120 Hz` while congested or slower links gracefully step down to `90`/`72 Hz`.
pub fn recommend_settings(probe: &VrLinkProbe) -> Result<VrRecommendedProfile, PolicyError> {
    if probe.encode_us == 0 || probe.decode_us == 0 || probe.throughput_kbps == 0 {
        return Err(PolicyError::InvalidProbe(
            "encode_us, decode_us, and throughput_kbps must be non-zero",
        ));
    }
    if probe.loss_ppm > 1_000_000 {
        return Err(PolicyError::InvalidProbe("loss_ppm must be <= 1_000_000"));
    }

    let refresh_hz = if probe.encode_us <= 4_200
        && probe.decode_us <= 5_500
        && probe.throughput_kbps >= 90_000
        && probe.rtt_us <= 14_000
        && probe.loss_ppm <= 5_000
    {
        120
    } else if probe.encode_us <= 6_500
        && probe.decode_us <= 7_500
        && probe.throughput_kbps >= 45_000
        && probe.rtt_us <= 22_000
        && probe.loss_ppm <= 15_000
    {
        90
    } else {
        72
    };

    let codec = if probe.supports_av1
        && ((probe.throughput_kbps < 110_000 && probe.encode_us <= 4_500) || !probe.supports_hevc)
    {
        VrCodec::Av1
    } else if probe.supports_hevc {
        VrCodec::Hevc
    } else {
        VrCodec::H264
    };

    let (safety_margin_pct, max_bitrate_kbps) = match probe.transport {
        VrTransportKind::UsbTunnel => (28u8, 250_000u32),
        VrTransportKind::WiredEthernetBridge => (30u8, 180_000u32),
        VrTransportKind::WifiLan => (35u8, 140_000u32),
    };

    let usable_pct = 100u64.saturating_sub(u64::from(safety_margin_pct));
    let loss_factor_num = 1_000_000u64.saturating_sub(u64::from(probe.loss_ppm) * 4);
    let raw_kbps =
        (u64::from(probe.throughput_kbps) * usable_pct / 100) * loss_factor_num / 1_000_000;
    let target_bitrate_kbps = raw_kbps.clamp(20_000, u64::from(max_bitrate_kbps)) as u32;

    let resolution_scale_pct = if refresh_hz == 120
        && probe.encode_us <= 2_600
        && probe.throughput_kbps >= 160_000
        && probe.loss_ppm <= 1_000
    {
        120
    } else if refresh_hz == 120 {
        100
    } else if refresh_hz == 90 && probe.throughput_kbps >= 65_000 {
        90
    } else if refresh_hz == 90 {
        85
    } else {
        75
    };

    let sliced_encoding =
        refresh_hz == 120 || probe.rtt_us <= 12_000 || probe.encode_us + probe.decode_us >= 4_500;

    let profile = VrRecommendedProfile {
        refresh_hz,
        resolution_scale_pct,
        codec,
        target_bitrate_kbps,
        sliced_encoding,
        safety_margin_pct,
    };
    profile.validate()?;
    Ok(profile)
}
