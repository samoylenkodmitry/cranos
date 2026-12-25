#![forbid(unsafe_code)]

//! Per-display color space management, circadian Night-Light ramp with smart VR/color-critical
//! bypasses, blackout-safe brightness & gamma floors, and CRC32-authenticated `CRNCLR01` policy
//! persistence.

mod brightness;
mod display;
mod night_light;
mod persistence;
mod policy;

pub use brightness::{
    BrightnessSmoother, DEFAULT_BACKLIGHT_PCT, DEFAULT_DEADBAND_PERMILLE,
    DEFAULT_SLEW_PERMILLE_PER_SEC, DisplayPowerState, MAX_BACKLIGHT_PCT,
    MIN_READABLE_BACKLIGHT_PCT,
};
pub use display::{
    ColorError, ColorSpace, DEFAULT_GAMMA_MILLI, DEFAULT_MAX_LUMINANCE_NITS,
    DEFAULT_SDR_WHITE_NITS, DisplayColorConfig, DisplayId, DisplayKind, MAX_GAIN_PERMILLE,
    MAX_GAMMA_MILLI, MAX_MANAGED_DISPLAYS, MAX_MAX_LUMINANCE_NITS, MAX_SDR_WHITE_NITS,
    MIN_GAMMA_MILLI, MIN_MAX_LUMINANCE_NITS, MIN_SAFE_GAIN_PERMILLE, MIN_SDR_WHITE_NITS,
    RgbGainPermille,
};
pub use night_light::{
    DEFAULT_RAMP_MINS, DEFAULT_WARM_KELVIN, MAX_RAMP_MINS, MAX_WARM_KELVIN, MIN_RAMP_MINS,
    MIN_WARM_KELVIN, MINUTES_PER_DAY, NEUTRAL_KELVIN, NightLightBypassReason, NightLightConfig,
    kelvin_to_rgb_permille,
};
pub use persistence::{
    COLOR_POLICY_MAGIC, COLOR_POLICY_VERSION, COLOR_POLICY_WIRE_BYTES,
    ColorManagementPersistedPolicy, ColorManagementSelftestReport, decode_color_policy,
    decode_color_policy_or_default, encode_color_policy, run_selftest,
};
pub use policy::{ColorEvaluationContext, ColorManagementEngine, DisplayColorOutput};
