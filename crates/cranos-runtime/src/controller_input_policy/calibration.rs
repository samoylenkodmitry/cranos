use core::fmt::{Display, Formatter};

/// Full signed 16-bit symmetric travel magnitude used by stick/curve shaping.
pub const STICK_FULL_SCALE: i16 = 32_767;
/// Maximum configurable radial inner deadzone in permille (`40%`).
pub const MAX_INNER_DEADZONE_PERMILLE: u16 = 400;
/// Minimum configurable outer saturation ring in permille (`70%`).
pub const MIN_OUTER_SATURATION_PERMILLE: u16 = 700;
/// Maximum configurable outer saturation ring in permille (`100%`).
pub const MAX_OUTER_SATURATION_PERMILLE: u16 = 1_000;
/// Maximum center drift bias allowed on an axis while leaving full travel reachable.
pub const MAX_CENTER_BIAS: i16 = 6_000;
/// Maximum logical controller buttons supported in fixed remap masks (`u16` bitmask).
pub const MAX_BUTTONS: usize = 16;
/// Maximum distinct per-app controller profiles stored inline without heap allocation.
pub const MAX_APP_PROFILES: usize = 8;

/// Errors raised by controller calibration, pointer dwell, haptics bounds, and `CRNCTL01` codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerError {
    /// Stick inner deadzone or outer saturation bounds were invalid or inverted.
    InvalidDeadzone(&'static str),
    /// Stick center bias exceeded safe `[-6000, 6000]` drift range.
    InvalidCenterBias(&'static str),
    /// Haptics duty-cycle, pulse cap, or battery threshold violated safety limits.
    InvalidHapticsConfig(&'static str),
    /// VR dominant-hand anti-flap dwell exceeded valid bounds.
    InvalidPointerDwell(u16),
    /// Controller slot table (`MAX_CONTROLLERS`) exhausted.
    ControllerTableFull,
    /// Per-app profile table (`MAX_APP_PROFILES`) exhausted.
    AppProfileTableFull,
    /// Remap target button fell outside `0..16`.
    InvalidButtonId(u8),
    /// Binary `CRNCTL01` policy record failed magic, version, length, padding, or CRC32 check.
    CorruptLedger(&'static str),
}

impl Display for ControllerError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDeadzone(msg)
            | Self::InvalidCenterBias(msg)
            | Self::InvalidHapticsConfig(msg)
            | Self::CorruptLedger(msg) => write!(f, "{msg}"),
            Self::InvalidPointerDwell(ms) => write!(f, "handoff_dwell_ms {ms} exceeds 5000 ms"),
            Self::ControllerTableFull => write!(f, "controller slot capacity exhausted"),
            Self::AppProfileTableFull => write!(f, "app controller profile table full"),
            Self::InvalidButtonId(b) => write!(f, "invalid ButtonId {b}"),
        }
    }
}

/// Hardware controller family attached locally or tunneled via CranVR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ControllerKind {
    /// Left Quest Touch / Touch Plus VR hand controller.
    QuestTouchLeft = 0,
    /// Right Quest Touch / Touch Plus VR hand controller.
    QuestTouchRight = 1,
    /// Standard XInput / Xbox wireless or USB gamepad.
    #[default]
    XboxGamepad = 2,
    /// Sony DualSense / PlayStation gamepad.
    DualSenseGamepad = 3,
    /// Generic HID game controller.
    GenericHidGamepad = 4,
}

impl ControllerKind {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QuestTouchLeft => "quest_touch_left",
            Self::QuestTouchRight => "quest_touch_right",
            Self::XboxGamepad => "xbox_gamepad",
            Self::DualSenseGamepad => "dualsense_gamepad",
            Self::GenericHidGamepad => "generic_hid_gamepad",
        }
    }

    /// Encodes kind into wire byte.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes kind from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::QuestTouchLeft),
            1 => Some(Self::QuestTouchRight),
            2 => Some(Self::XboxGamepad),
            3 => Some(Self::DualSenseGamepad),
            4 => Some(Self::GenericHidGamepad),
            _ => None,
        }
    }
}

/// Deterministic integer response curve shaping analog stick travel from deadzone to outer edge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ResponseCurve {
    /// Linear 1:1 rescaling after deadzone removal.
    #[default]
    Linear = 0,
    /// Soft center cubic blend (`0.75 * t^3 + 0.25 * t`) for fine micro-aim control.
    PrecisionCubic = 1,
    /// Responsive fast-ramp curve (`1 - (1 - t)^2`) reaching action quickly off-center.
    FastSnap = 2,
}

impl ResponseCurve {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::PrecisionCubic => "precision_cubic",
            Self::FastSnap => "fast_snap",
        }
    }

    /// Encodes curve into wire byte.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes curve from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Linear),
            1 => Some(Self::PrecisionCubic),
            2 => Some(Self::FastSnap),
            _ => None,
        }
    }
}

const fn isqrt_u64(mut n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = (63 - n.leading_zeros()) & !1;
    let mut bit = 1u64 << shift;
    let mut res = 0u64;
    while bit != 0 {
        let t = res + bit;
        res >>= 1;
        if n >= t {
            n -= t;
            res += bit;
        }
        bit >>= 2;
    }
    res
}

/// Anti-drift radial deadzone, center bias offset, and integer curve configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StickCalibration {
    /// Radial inner deadzone in permille (`0..=400`, default `120` = `12%`).
    pub inner_deadzone_permille: u16,
    /// Radial outer saturation edge in permille (`700..=1_000`, default `950` = `95%`).
    pub outer_saturation_permille: u16,
    /// Static X rest bias subtracted before deadzone evaluation (`-6_000..=6_000`).
    pub center_bias_x: i16,
    /// Static Y rest bias subtracted before deadzone evaluation (`-6_000..=6_000`).
    pub center_bias_y: i16,
    /// Cardinal axial deadband permille preventing small off-axis bleed (`0..=200`).
    pub axial_clamp_permille: u16,
    /// Selected integer response curve.
    pub curve: ResponseCurve,
}

impl Default for StickCalibration {
    fn default() -> Self {
        Self {
            inner_deadzone_permille: 120,
            outer_saturation_permille: 950,
            center_bias_x: 0,
            center_bias_y: 0,
            axial_clamp_permille: 30,
            curve: ResponseCurve::Linear,
        }
    }
}

impl StickCalibration {
    /// Validates deadzone ordering, center bias safety, and axial clamp bounds.
    pub const fn validate(&self) -> Result<(), ControllerError> {
        if self.inner_deadzone_permille > MAX_INNER_DEADZONE_PERMILLE {
            return Err(ControllerError::InvalidDeadzone(
                "inner_deadzone_permille must be <= 400",
            ));
        }
        if self.outer_saturation_permille < MIN_OUTER_SATURATION_PERMILLE
            || self.outer_saturation_permille > MAX_OUTER_SATURATION_PERMILLE
        {
            return Err(ControllerError::InvalidDeadzone(
                "outer_saturation_permille must be within 700..=1000",
            ));
        }
        if self.inner_deadzone_permille >= self.outer_saturation_permille {
            return Err(ControllerError::InvalidDeadzone(
                "inner_deadzone_permille must be < outer_saturation_permille",
            ));
        }
        if self.center_bias_x < -MAX_CENTER_BIAS || self.center_bias_x > MAX_CENTER_BIAS {
            return Err(ControllerError::InvalidCenterBias(
                "center_bias_x must be within -6000..=6000",
            ));
        }
        if self.center_bias_y < -MAX_CENTER_BIAS || self.center_bias_y > MAX_CENTER_BIAS {
            return Err(ControllerError::InvalidCenterBias(
                "center_bias_y must be within -6000..=6000",
            ));
        }
        if self.axial_clamp_permille > 200 {
            return Err(ControllerError::InvalidDeadzone(
                "axial_clamp_permille must be <= 200",
            ));
        }
        Ok(())
    }

    /// Evaluates radial anti-drift deadzone, outer saturation, curve shaping, and axial clamp
    /// using purely deterministic overflow-safe integer math across full `i16::MIN..=i16::MAX`.
    #[inline]
    pub const fn shape_stick(&self, raw_x: i16, raw_y: i16) -> (i16, i16) {
        if raw_x == self.center_bias_x && raw_y == self.center_bias_y {
            return (0, 0);
        }
        let bx = (raw_x as i64) - (self.center_bias_x as i64);
        let by = (raw_y as i64) - (self.center_bias_y as i64);
        let r2 = (bx * bx) as u64 + (by * by) as u64;

        let full = STICK_FULL_SCALE as u64;
        let inner_r = (full * (self.inner_deadzone_permille as u64)) / 1_000;
        let outer_r = (full * (self.outer_saturation_permille as u64)) / 1_000;
        // floor(sqrt(r2)) <= inner_r iff r2 < (inner_r + 1)^2, avoiding isqrt inside deadzones.
        if outer_r <= inner_r || r2 < (inner_r + 1) * (inner_r + 1) {
            return (0, 0);
        }

        let r = isqrt_u64(r2);
        let shaped_q15 = if r >= outer_r {
            full
        } else {
            let span = outer_r - inner_r;
            let num = r - inner_r;
            let t_q15 = (num * full) / span;

            match self.curve {
                ResponseCurve::Linear => t_q15,
                ResponseCurve::PrecisionCubic => {
                    let t2 = (t_q15 * t_q15) / full;
                    let t3 = (t2 * t_q15) / full;
                    (3 * t3 + t_q15 + 2) / 4
                }
                ResponseCurve::FastSnap => {
                    let inv = full - t_q15;
                    let inv2 = (inv * inv) / full;
                    full - inv2
                }
            }
        };

        let r_i = r as i64;
        let s_i = shaped_q15 as i64;
        const fn clamp_axis(v: i64) -> i64 {
            let max = STICK_FULL_SCALE as i64;
            if v < -max {
                -max
            } else if v > max {
                max
            } else {
                v
            }
        }
        let mut out_x = clamp_axis((bx * s_i) / r_i);
        let mut out_y = clamp_axis((by * s_i) / r_i);

        let axial_lim = ((full * (self.axial_clamp_permille as u64)) / 1_000) as i64;
        if axial_lim > 0 {
            if out_x.abs() <= axial_lim && out_y.abs() > axial_lim {
                out_x = 0;
            }
            if out_y.abs() <= axial_lim && out_x.abs() > axial_lim {
                out_y = 0;
            }
        }
        (out_x as i16, out_y as i16)
    }
}

/// Logical application identifier switching per-app remap/stick profiles (`0` = desktop default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AppId(pub u32);

/// Standardized logical gamepad/touch button slot index (`0..16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ButtonId(pub u8);

impl ButtonId {
    /// Validates button index sits within `0..16`.
    pub const fn validate(self) -> Result<(), ControllerError> {
        if (self.0 as usize) >= MAX_BUTTONS {
            Err(ControllerError::InvalidButtonId(self.0))
        } else {
            Ok(())
        }
    }
}

/// Fixed 16-button inline remap array (`0..16 -> 0..16`) with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ButtonRemapTable {
    map: [u8; MAX_BUTTONS],
}

impl Default for ButtonRemapTable {
    fn default() -> Self {
        Self::identity()
    }
}

impl ButtonRemapTable {
    /// Identity mapping where button `i` maps cleanly to `i`.
    pub const fn identity() -> Self {
        Self {
            map: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        }
    }

    /// Reconstructs from validated wire bytes.
    pub const fn from_bytes(bytes: [u8; MAX_BUTTONS]) -> Result<Self, ControllerError> {
        let mut i = 0usize;
        while i < MAX_BUTTONS {
            if (bytes[i] as usize) >= MAX_BUTTONS {
                return Err(ControllerError::InvalidButtonId(bytes[i]));
            }
            i += 1;
        }
        Ok(Self { map: bytes })
    }

    /// Raw byte array slice for deterministic persistence.
    pub const fn as_bytes(&self) -> &[u8; MAX_BUTTONS] {
        &self.map
    }

    /// Remaps physical `from` button to emit logical `to` button.
    pub fn set_remap(&mut self, from: ButtonId, to: ButtonId) -> Result<(), ControllerError> {
        from.validate()?;
        to.validate()?;
        self.map[usize::from(from.0)] = to.0;
        Ok(())
    }

    /// Maps raw pressed bitmask `raw_mask` through this remap table with zero allocations.
    #[inline]
    pub const fn apply_mask(&self, raw_mask: u16) -> u16 {
        if raw_mask == 0 {
            return 0;
        }
        let mut out = 0u16;
        let mut rem = raw_mask;
        while rem != 0 {
            let i = rem.trailing_zeros() as usize;
            let target = self.map[i];
            if (target as usize) < MAX_BUTTONS {
                out |= 1u16 << target;
            }
            rem &= rem - 1;
        }
        out
    }
}

/// Complete stick calibration and button remap override bound to one application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppControlProfile {
    /// Owning focused application ID.
    pub app_id: AppId,
    /// Per-app stick curve and deadzone override.
    pub stick: StickCalibration,
    /// Per-app 16-button remap table.
    pub remap: ButtonRemapTable,
}

impl Default for AppControlProfile {
    fn default() -> Self {
        Self {
            app_id: AppId(0),
            stick: StickCalibration::default(),
            remap: ButtonRemapTable::identity(),
        }
    }
}

impl AppControlProfile {
    /// Validates stick bounds cleanly.
    pub const fn validate(&self) -> Result<(), ControllerError> {
        self.stick.validate()
    }
}
