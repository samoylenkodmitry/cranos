#![forbid(unsafe_code)]

use alloc::string::String;
use core::fmt::{Display, Formatter};

/// Minimum valid standing eye height in millimeters (`1.10 m`).
pub const MIN_STANDING_EYE_MM: u16 = 1_100;
/// Maximum valid standing eye height in millimeters (`2.30 m`).
pub const MAX_STANDING_EYE_MM: u16 = 2_300;
/// Default standing eye height in millimeters (`1.65 m`).
pub const DEFAULT_STANDING_EYE_MM: u16 = 1_650;
/// Minimum valid seated eye height in millimeters (`0.70 m`).
pub const MIN_SEATED_EYE_MM: u16 = 700;
/// Maximum valid seated eye height in millimeters (`1.70 m`).
pub const MAX_SEATED_EYE_MM: u16 = 1_700;
/// Default seated eye height in millimeters (`1.20 m`).
pub const DEFAULT_SEATED_EYE_MM: u16 = 1_200;
/// Minimum valid persistent floor calibration offset in millimeters.
pub const MIN_FLOOR_OFFSET_MM: i32 = -2_000;
/// Maximum valid persistent floor calibration offset in millimeters.
pub const MAX_FLOOR_OFFSET_MM: i32 = 2_000;

/// User posture calibration mode governing valid eye-height bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PlayspaceMode {
    /// Standing roomscale playspace (`1_100..=2_300 mm`).
    #[default]
    Standing = 0,
    /// Seated desk/cockpit playspace (`700..=1_700 mm`).
    Seated = 1,
}

impl PlayspaceMode {
    /// Lowercase mode string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standing => "standing",
            Self::Seated => "seated",
        }
    }

    /// Wire byte representation.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes mode from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Standing),
            1 => Some(Self::Seated),
            _ => None,
        }
    }

    /// Inclusive valid eye height `[min_mm, max_mm]` for this posture mode.
    pub const fn valid_range_mm(self) -> (u16, u16) {
        match self {
            Self::Standing => (MIN_STANDING_EYE_MM, MAX_STANDING_EYE_MM),
            Self::Seated => (MIN_SEATED_EYE_MM, MAX_SEATED_EYE_MM),
        }
    }

    /// Default calibrated eye height in millimeters for this mode.
    pub const fn default_eye_mm(self) -> u16 {
        match self {
            Self::Standing => DEFAULT_STANDING_EYE_MM,
            Self::Seated => DEFAULT_SEATED_EYE_MM,
        }
    }

    /// Returns `true` when `mm` lies cleanly within this mode's valid range.
    pub const fn is_valid_eye_mm(self, mm: u16) -> bool {
        let (lo, hi) = self.valid_range_mm();
        mm >= lo && mm <= hi
    }
}

/// Calibration anomaly rejected by [`VrPlayspaceCalibration`] to prevent floor-level heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationError {
    /// Head height collapsed near/below the floor plane (zero, negative, or `<= 400 mm`).
    EyeHeightCollapsedToFloor {
        /// Active posture mode.
        mode: PlayspaceMode,
        /// Rejected raw eye-above-floor height in millimeters.
        raw_eye_mm: i32,
        /// Floor Y coordinate active during the invalid reading.
        applied_floor_y_mm: i32,
    },
    /// Eye height fell outside standing/seated physiological range.
    EyeHeightOutOfBounds {
        /// Active posture mode.
        mode: PlayspaceMode,
        /// Out-of-bounds reading in millimeters.
        raw_eye_mm: i32,
    },
    /// Floor offset exceeded `MIN_FLOOR_OFFSET_MM..=MAX_FLOOR_OFFSET_MM`.
    InvalidFloorOffset(i32),
}

impl Display for CalibrationError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EyeHeightCollapsedToFloor {
                mode,
                raw_eye_mm,
                applied_floor_y_mm,
            } => write!(
                f,
                "rejected {} eye height {raw_eye_mm} mm (floor {applied_floor_y_mm} mm): collapsed to floor",
                mode.as_str()
            ),
            Self::EyeHeightOutOfBounds { mode, raw_eye_mm } => write!(
                f,
                "rejected {} eye height {raw_eye_mm} mm outside valid range",
                mode.as_str()
            ),
            Self::InvalidFloorOffset(off) => {
                write!(f, "rejected out-of-range floor offset {off} mm")
            }
        }
    }
}

/// Result returned by [`VrPlayspaceCalibration::apply_head_floor_reading`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationUpdateResult {
    /// Validated effective eye height above floor always guaranteed `>= 700 mm`.
    pub effective_eye_height_mm: u16,
    /// Validated effective floor coordinate in millimeters.
    pub floor_y_mm: i32,
    /// `true` when invalid input was intercepted and substituted with last valid calibration.
    pub guard_triggered: bool,
    /// Diagnostic warning emitted whenever guard substitution occurred.
    pub warning: Option<String>,
    /// Detailed calibration error variant when `guard_triggered == true`.
    pub error: Option<CalibrationError>,
}

/// Zero-allocation outcome returned by [`VrPlayspaceCalibration::apply_head_floor_reading_into`]
/// and [`VrPlayspaceCalibration::apply_float_pose_reading_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalibrationOutcome {
    /// Validated effective eye height above floor always guaranteed `>= 700 mm`.
    pub effective_eye_height_mm: u16,
    /// Validated effective floor coordinate in millimeters.
    pub floor_y_mm: i32,
    /// `true` when invalid input was intercepted and substituted with last valid calibration.
    pub guard_triggered: bool,
    /// Detailed calibration error variant when `guard_triggered == true`.
    pub error: Option<CalibrationError>,
}

/// Playspace calibration guard ensuring a game launch never places the player's head on the floor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VrPlayspaceCalibration {
    mode: PlayspaceMode,
    eye_height_mm: u16,
    floor_y_mm: i32,
    last_valid_standing_mm: u16,
    last_valid_seated_mm: u16,
    guard_triggers: u64,
    last_warning: Option<String>,
}

impl Default for VrPlayspaceCalibration {
    fn default() -> Self {
        Self::new(PlayspaceMode::Standing, DEFAULT_STANDING_EYE_MM, 0)
            .expect("default standing calibration must be valid")
    }
}

impl VrPlayspaceCalibration {
    /// Creates calibrated playspace state, failing closed if initial heights are out of range.
    pub fn new(
        mode: PlayspaceMode,
        eye_height_mm: u16,
        floor_y_mm: i32,
    ) -> Result<Self, CalibrationError> {
        if !(MIN_FLOOR_OFFSET_MM..=MAX_FLOOR_OFFSET_MM).contains(&floor_y_mm) {
            return Err(CalibrationError::InvalidFloorOffset(floor_y_mm));
        }
        if i32::from(eye_height_mm) <= 400 {
            return Err(CalibrationError::EyeHeightCollapsedToFloor {
                mode,
                raw_eye_mm: i32::from(eye_height_mm),
                applied_floor_y_mm: floor_y_mm,
            });
        }
        if !mode.is_valid_eye_mm(eye_height_mm) {
            return Err(CalibrationError::EyeHeightOutOfBounds {
                mode,
                raw_eye_mm: i32::from(eye_height_mm),
            });
        }
        let (last_valid_standing_mm, last_valid_seated_mm) = match mode {
            PlayspaceMode::Standing => (eye_height_mm, DEFAULT_SEATED_EYE_MM),
            PlayspaceMode::Seated => (DEFAULT_STANDING_EYE_MM, eye_height_mm),
        };
        Ok(Self {
            mode,
            eye_height_mm,
            floor_y_mm,
            last_valid_standing_mm,
            last_valid_seated_mm,
            guard_triggers: 0,
            last_warning: None,
        })
    }

    /// Active posture mode (`Standing` or `Seated`).
    pub const fn mode(&self) -> PlayspaceMode {
        self.mode
    }

    /// Guaranteed valid eye height above floor in millimeters.
    pub const fn eye_height_mm(&self) -> u16 {
        self.eye_height_mm
    }

    /// Guaranteed finite floor coordinate in millimeters.
    pub const fn floor_y_mm(&self) -> i32 {
        self.floor_y_mm
    }

    /// Last known valid standing eye height in millimeters.
    pub const fn last_valid_standing_mm(&self) -> u16 {
        self.last_valid_standing_mm
    }

    /// Last known valid seated eye height in millimeters.
    pub const fn last_valid_seated_mm(&self) -> u16 {
        self.last_valid_seated_mm
    }

    /// Total times the calibration guard blocked floor-collapsed or invalid readings.
    pub const fn guard_triggers(&self) -> u64 {
        self.guard_triggers
    }

    /// Most recent warning string emitted when invalid calibration was intercepted.
    pub fn last_warning(&self) -> Option<&str> {
        self.last_warning.as_deref()
    }

    /// Switches mode cleanly to `mode`, restoring its last valid calibrated eye height.
    pub fn set_mode(&mut self, mode: PlayspaceMode) {
        self.mode = mode;
        self.eye_height_mm = match mode {
            PlayspaceMode::Standing => self.last_valid_standing_mm,
            PlayspaceMode::Seated => self.last_valid_seated_mm,
        };
    }

    /// Applies an incoming `(head_y_mm, floor_y_mm)` tracking measurement into caller-supplied
    /// optional warning buffer `warning_out` with zero heap allocations when `warning_out` is
    /// `None` (or already holds capacity).
    pub fn apply_head_floor_reading_into(
        &mut self,
        mode: PlayspaceMode,
        head_y_mm: i32,
        floor_y_mm: i32,
        warning_out: Option<&mut String>,
    ) -> CalibrationOutcome {
        self.mode = mode;
        let fallback_eye = match mode {
            PlayspaceMode::Standing => self.last_valid_standing_mm,
            PlayspaceMode::Seated => self.last_valid_seated_mm,
        };

        if !(MIN_FLOOR_OFFSET_MM..=MAX_FLOOR_OFFSET_MM).contains(&floor_y_mm) {
            self.eye_height_mm = fallback_eye;
            self.guard_triggers = self.guard_triggers.saturating_add(1);
            record_warning(
                &mut self.last_warning,
                warning_out,
                format_args!(
                    "floor offset {floor_y_mm} mm out of range; keeping floor {} mm and eye {fallback_eye} mm",
                    self.floor_y_mm
                ),
            );
            return CalibrationOutcome {
                effective_eye_height_mm: fallback_eye,
                floor_y_mm: self.floor_y_mm,
                guard_triggered: true,
                error: Some(CalibrationError::InvalidFloorOffset(floor_y_mm)),
            };
        }

        let raw_eye_mm = head_y_mm.saturating_sub(floor_y_mm);
        if raw_eye_mm <= 400 {
            self.eye_height_mm = fallback_eye;
            self.guard_triggers = self.guard_triggers.saturating_add(1);
            let err = CalibrationError::EyeHeightCollapsedToFloor {
                mode,
                raw_eye_mm,
                applied_floor_y_mm: floor_y_mm,
            };
            record_warning(
                &mut self.last_warning,
                warning_out,
                format_args!("{err}; substituted calibrated eye height {fallback_eye} mm"),
            );
            return CalibrationOutcome {
                effective_eye_height_mm: fallback_eye,
                floor_y_mm: self.floor_y_mm,
                guard_triggered: true,
                error: Some(err),
            };
        }

        let Ok(eye_u16) = u16::try_from(raw_eye_mm) else {
            self.eye_height_mm = fallback_eye;
            self.guard_triggers = self.guard_triggers.saturating_add(1);
            let err = CalibrationError::EyeHeightOutOfBounds { mode, raw_eye_mm };
            record_warning(
                &mut self.last_warning,
                warning_out,
                format_args!("{err}; keeping calibrated eye height {fallback_eye} mm"),
            );
            return CalibrationOutcome {
                effective_eye_height_mm: fallback_eye,
                floor_y_mm: self.floor_y_mm,
                guard_triggered: true,
                error: Some(err),
            };
        };

        if !mode.is_valid_eye_mm(eye_u16) {
            self.eye_height_mm = fallback_eye;
            self.guard_triggers = self.guard_triggers.saturating_add(1);
            let err = CalibrationError::EyeHeightOutOfBounds { mode, raw_eye_mm };
            record_warning(
                &mut self.last_warning,
                warning_out,
                format_args!("{err}; keeping calibrated eye height {fallback_eye} mm"),
            );
            return CalibrationOutcome {
                effective_eye_height_mm: fallback_eye,
                floor_y_mm: self.floor_y_mm,
                guard_triggered: true,
                error: Some(err),
            };
        }

        self.floor_y_mm = floor_y_mm;
        self.eye_height_mm = eye_u16;
        match mode {
            PlayspaceMode::Standing => self.last_valid_standing_mm = eye_u16,
            PlayspaceMode::Seated => self.last_valid_seated_mm = eye_u16,
        }
        CalibrationOutcome {
            effective_eye_height_mm: eye_u16,
            floor_y_mm,
            guard_triggered: false,
            error: None,
        }
    }

    /// Zero-allocation float-meter pose calibration guard updating state cleanly against NaN/Inf.
    pub fn apply_float_pose_reading_into(
        &mut self,
        mode: PlayspaceMode,
        head_y_m: f32,
        floor_y_m: f32,
        warning_out: Option<&mut String>,
    ) -> CalibrationOutcome {
        if !head_y_m.is_finite() || !floor_y_m.is_finite() {
            let fallback_eye = match mode {
                PlayspaceMode::Standing => self.last_valid_standing_mm,
                PlayspaceMode::Seated => self.last_valid_seated_mm,
            };
            self.mode = mode;
            self.eye_height_mm = fallback_eye;
            self.guard_triggers = self.guard_triggers.saturating_add(1);
            record_warning(
                &mut self.last_warning,
                warning_out,
                format_args!("non-finite head/floor pose; kept last calibrated eye height"),
            );
            return CalibrationOutcome {
                effective_eye_height_mm: fallback_eye,
                floor_y_mm: self.floor_y_mm,
                guard_triggered: true,
                error: Some(CalibrationError::EyeHeightCollapsedToFloor {
                    mode,
                    raw_eye_mm: 0,
                    applied_floor_y_mm: self.floor_y_mm,
                }),
            };
        }
        let head_mm = libm::roundf((head_y_m * 1000.0).clamp(-100_000.0, 100_000.0)) as i32;
        let floor_mm = libm::roundf((floor_y_m * 1000.0).clamp(-100_000.0, 100_000.0)) as i32;
        self.apply_head_floor_reading_into(mode, head_mm, floor_mm, warning_out)
    }

    /// Applies an incoming `(head_y_mm, floor_y_mm)` tracking measurement under `mode`.
    ///
    /// Rejects zero/negative/floor-collapsed eye heights and non-physiological extremes while
    /// substituting the last valid calibrated eye height and recording a diagnostic warning.
    pub fn apply_head_floor_reading(
        &mut self,
        mode: PlayspaceMode,
        head_y_mm: i32,
        floor_y_mm: i32,
    ) -> CalibrationUpdateResult {
        let mut msg = String::new();
        let res = self.apply_head_floor_reading_into(mode, head_y_mm, floor_y_mm, Some(&mut msg));
        CalibrationUpdateResult {
            effective_eye_height_mm: res.effective_eye_height_mm,
            floor_y_mm: res.floor_y_mm,
            guard_triggered: res.guard_triggered,
            warning: if res.guard_triggered { Some(msg) } else { None },
            error: res.error,
        }
    }

    /// Float-meter convenience wrapper converting `(head_y_m, floor_y_m)` safely against NaN/Inf.
    pub fn apply_float_pose_reading(
        &mut self,
        mode: PlayspaceMode,
        head_y_m: f32,
        floor_y_m: f32,
    ) -> CalibrationUpdateResult {
        let mut msg = String::new();
        let res = self.apply_float_pose_reading_into(mode, head_y_m, floor_y_m, Some(&mut msg));
        CalibrationUpdateResult {
            effective_eye_height_mm: res.effective_eye_height_mm,
            floor_y_mm: res.floor_y_mm,
            guard_triggered: res.guard_triggered,
            warning: if res.guard_triggered { Some(msg) } else { None },
            error: res.error,
        }
    }
}

fn record_warning(
    slot: &mut Option<String>,
    warning_out: Option<&mut String>,
    args: core::fmt::Arguments<'_>,
) {
    let Some(out) = warning_out else {
        return;
    };
    out.clear();
    if out.capacity() < 128 {
        out.reserve(128);
    }
    let _ = core::fmt::write(out, args);
    assign_opt_str(slot, out);
}

fn assign_opt_str(slot: &mut Option<String>, val: &str) {
    match slot {
        Some(existing) => {
            existing.clear();
            existing.push_str(val);
        }
        None => {
            let mut s = String::with_capacity(val.len().max(128));
            s.push_str(val);
            *slot = Some(s);
        }
    }
}
