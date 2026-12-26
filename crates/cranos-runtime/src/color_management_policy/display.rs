use core::fmt::{Display, Formatter};

/// Hard blackout floor on every RGB channel gain (`250` permille = `25%`).
pub const MIN_SAFE_GAIN_PERMILLE: u16 = 250;
/// Unity maximum RGB channel gain (`1_000` permille = `100%`).
pub const MAX_GAIN_PERMILLE: u16 = 1_000;
/// Minimum safe gamma exponent in thousandths (`1.80`).
pub const MIN_GAMMA_MILLI: u16 = 1_800;
/// Standard desktop/sRGB gamma exponent in thousandths (`2.20`).
pub const DEFAULT_GAMMA_MILLI: u16 = 2_200;
/// Maximum safe gamma exponent in thousandths (`2.60`).
pub const MAX_GAMMA_MILLI: u16 = 2_600;
/// Minimum SDR paper-white luminance in nits.
pub const MIN_SDR_WHITE_NITS: u16 = 80;
/// Default comfortable SDR paper-white luminance in nits.
pub const DEFAULT_SDR_WHITE_NITS: u16 = 200;
/// Maximum SDR paper-white luminance in nits.
pub const MAX_SDR_WHITE_NITS: u16 = 500;
/// Minimum peak display luminance in nits.
pub const MIN_MAX_LUMINANCE_NITS: u16 = 100;
/// Default peak SDR/portable panel luminance in nits.
pub const DEFAULT_MAX_LUMINANCE_NITS: u16 = 400;
/// Maximum peak HDR display luminance in nits.
pub const MAX_MAX_LUMINANCE_NITS: u16 = 4_000;
/// Fixed capacity of simultaneously managed displays (zero hot-path heap allocation).
pub const MAX_MANAGED_DISPLAYS: usize = 8;

/// Errors raised by blackout-prevention guards, color profile bounds, and `CRNCLR01` decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorError {
    /// RGB channel gain fell below `250` permille (`25%`) or exceeded `1_000`, risking blackout.
    BlackoutGainForbidden(&'static str),
    /// Gamma exponent fell outside `1_800..=2_600` (`1.80..=2.60`).
    InvalidGammaMilli(u16),
    /// SDR paper-white or peak luminance exceeded valid bounds or `sdr_white > max_luminance`.
    InvalidLuminance(&'static str),
    /// Night-Light schedule, ramp duration, or Kelvin target failed bounds validation.
    InvalidNightLight(&'static str),
    /// Managed display table reached `MAX_MANAGED_DISPLAYS`.
    DisplayTableFull,
    /// Evaluation requested for an unregistered `DisplayId`.
    UnknownDisplay(u32),
    /// Binary `CRNCLR01` ledger failed magic, version, length, reserved-bits, or CRC32 check.
    CorruptLedger(&'static str),
}

impl Display for ColorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::BlackoutGainForbidden(msg)
            | Self::InvalidLuminance(msg)
            | Self::InvalidNightLight(msg)
            | Self::CorruptLedger(msg) => write!(f, "{msg}"),
            Self::InvalidGammaMilli(g) => write!(f, "gamma_milli {g} outside 1800..=2600"),
            Self::DisplayTableFull => write!(f, "managed display capacity exhausted"),
            Self::UnknownDisplay(id) => write!(f, "unknown display id {id}"),
        }
    }
}

/// Logical display identifier used across CranOS display policy engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DisplayId(pub u32);

/// Physical display role governing bypass defaults (desktop panels vs VR headsets).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DisplayKind {
    /// Built-in laptop eDP / OLED panel with backlight control.
    #[default]
    InternalLaptopPanel = 0,
    /// External HDMI / DisplayPort / USB-C monitor.
    ExternalMonitor = 1,
    /// Head-mounted VR optical display (never tinted by desktop Night-Light).
    VrHeadset = 2,
}

impl DisplayKind {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InternalLaptopPanel => "internal_laptop_panel",
            Self::ExternalMonitor => "external_monitor",
            Self::VrHeadset => "vr_headset",
        }
    }

    /// Encodes kind into wire byte.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes kind from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::InternalLaptopPanel),
            1 => Some(Self::ExternalMonitor),
            2 => Some(Self::VrHeadset),
            _ => None,
        }
    }
}

/// Target colorimetry space configured for a display output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ColorSpace {
    /// Standard sRGB / Rec.709 gamut.
    #[default]
    Srgb = 0,
    /// Wide-gamut Display P3.
    DisplayP3 = 1,
    /// HDR10 BT.2020 wide gamut with SDR paper-white scaling.
    Bt2020Hdr = 2,
}

impl ColorSpace {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::DisplayP3 => "display_p3",
            Self::Bt2020Hdr => "bt2020_hdr",
        }
    }

    /// Encodes color space into wire byte.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes color space from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Srgb),
            1 => Some(Self::DisplayP3),
            2 => Some(Self::Bt2020Hdr),
            _ => None,
        }
    }
}

/// Per-channel fixed-point RGB multiplier in permille (`250..=1_000`) preventing blackouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RgbGainPermille {
    /// Red channel gain in permille (`250..=1_000`).
    pub r: u16,
    /// Green channel gain in permille (`250..=1_000`).
    pub g: u16,
    /// Blue channel gain in permille (`250..=1_000`).
    pub b: u16,
}

impl Default for RgbGainPermille {
    fn default() -> Self {
        Self::neutral()
    }
}

impl RgbGainPermille {
    /// Neutral unity white-point gain `(1000, 1000, 1000)`.
    pub const fn neutral() -> Self {
        Self {
            r: MAX_GAIN_PERMILLE,
            g: MAX_GAIN_PERMILLE,
            b: MAX_GAIN_PERMILLE,
        }
    }

    /// Constructs validated gain matrix, failing closed on blackout-risk channels `< 250`.
    pub const fn new(r: u16, g: u16, b: u16) -> Result<Self, ColorError> {
        let gset = Self { r, g, b };
        match gset.validate() {
            Ok(()) => Ok(gset),
            Err(e) => Err(e),
        }
    }

    /// Validates all three channels sit strictly inside `250..=1_000`.
    pub const fn validate(self) -> Result<(), ColorError> {
        if self.r < MIN_SAFE_GAIN_PERMILLE
            || self.g < MIN_SAFE_GAIN_PERMILLE
            || self.b < MIN_SAFE_GAIN_PERMILLE
        {
            return Err(ColorError::BlackoutGainForbidden(
                "RGB gain channel below 250 permille risks screen blackout",
            ));
        }
        if self.r > MAX_GAIN_PERMILLE || self.g > MAX_GAIN_PERMILLE || self.b > MAX_GAIN_PERMILLE {
            return Err(ColorError::BlackoutGainForbidden(
                "RGB gain channel above 1000 permille causes clipping",
            ));
        }
        Ok(())
    }

    /// Multiplies user calibration gain by circadian Night-Light gain, enforcing the hard `250`
    /// permille anti-blackout floor on every output channel.
    #[inline]
    pub const fn compose_safe(self, warmth: Self) -> Self {
        const fn clamp_gain(v: u16) -> u16 {
            if v < MIN_SAFE_GAIN_PERMILLE {
                MIN_SAFE_GAIN_PERMILLE
            } else if v > MAX_GAIN_PERMILLE {
                MAX_GAIN_PERMILLE
            } else {
                v
            }
        }
        const fn scale(a: u16, b: u16) -> u16 {
            if b == MAX_GAIN_PERMILLE {
                return clamp_gain(a);
            }
            if a == MAX_GAIN_PERMILLE {
                return clamp_gain(b);
            }
            let v = ((a as u32) * (b as u32) + 500) / 1_000;
            if v < MIN_SAFE_GAIN_PERMILLE as u32 {
                MIN_SAFE_GAIN_PERMILLE
            } else if v > MAX_GAIN_PERMILLE as u32 {
                MAX_GAIN_PERMILLE
            } else {
                v as u16
            }
        }
        Self {
            r: scale(self.r, warmth.r),
            g: scale(self.g, warmth.g),
            b: scale(self.b, warmth.b),
        }
    }
}

/// Complete color management and HDR luminance configuration for one display output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayColorConfig {
    /// Target display handle.
    pub display_id: DisplayId,
    /// Display hardware category.
    pub kind: DisplayKind,
    /// Colorimetry space.
    pub color_space: ColorSpace,
    /// Target gamma curve in thousandths (`1_800..=2_600`).
    pub gamma_milli: u16,
    /// Reference SDR paper-white luminance in nits (`80..=500`).
    pub sdr_white_nits: u16,
    /// Peak display luminance in nits (`100..=4_000`, `>= sdr_white_nits`).
    pub max_luminance_nits: u16,
    /// Blackout-guarded per-channel user calibration gain (`250..=1_000`).
    pub user_gain: RgbGainPermille,
    /// FNV-1a / CRC fingerprint of attached ICC profile (`0` when using built-in gamut).
    pub icc_profile_hash: u64,
}

impl Default for DisplayColorConfig {
    fn default() -> Self {
        Self {
            display_id: DisplayId(0),
            kind: DisplayKind::InternalLaptopPanel,
            color_space: ColorSpace::Srgb,
            gamma_milli: DEFAULT_GAMMA_MILLI,
            sdr_white_nits: DEFAULT_SDR_WHITE_NITS,
            max_luminance_nits: DEFAULT_MAX_LUMINANCE_NITS,
            user_gain: RgbGainPermille::neutral(),
            icc_profile_hash: 0,
        }
    }
}

impl DisplayColorConfig {
    /// Validates gamma, luminance ordering, and blackout-safe RGB gain channels.
    pub const fn validate(&self) -> Result<(), ColorError> {
        if self.gamma_milli < MIN_GAMMA_MILLI || self.gamma_milli > MAX_GAMMA_MILLI {
            return Err(ColorError::InvalidGammaMilli(self.gamma_milli));
        }
        if self.sdr_white_nits < MIN_SDR_WHITE_NITS || self.sdr_white_nits > MAX_SDR_WHITE_NITS {
            return Err(ColorError::InvalidLuminance(
                "sdr_white_nits must be within 80..=500",
            ));
        }
        if self.max_luminance_nits < MIN_MAX_LUMINANCE_NITS
            || self.max_luminance_nits > MAX_MAX_LUMINANCE_NITS
        {
            return Err(ColorError::InvalidLuminance(
                "max_luminance_nits must be within 100..=4000",
            ));
        }
        if self.sdr_white_nits > self.max_luminance_nits {
            return Err(ColorError::InvalidLuminance(
                "sdr_white_nits cannot exceed max_luminance_nits",
            ));
        }
        self.user_gain.validate()
    }

    /// Computes SDR-in-HDR content white scale in permille (`1_000` for SDR, `(sdr * 1000) / max`
    /// for `Bt2020Hdr`).
    #[inline]
    pub const fn sdr_white_scale_permille(&self) -> u16 {
        match self.color_space {
            ColorSpace::Srgb | ColorSpace::DisplayP3 => MAX_GAIN_PERMILLE,
            ColorSpace::Bt2020Hdr => {
                if self.max_luminance_nits == 0 {
                    return MAX_GAIN_PERMILLE;
                }
                let scaled =
                    ((self.sdr_white_nits as u32) * 1_000) / (self.max_luminance_nits as u32);
                if scaled < 100 {
                    100
                } else if scaled > 1_000 {
                    1_000
                } else {
                    scaled as u16
                }
            }
        }
    }
}
