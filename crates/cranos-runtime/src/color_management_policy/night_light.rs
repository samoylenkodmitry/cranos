use super::display::{ColorError, DisplayKind, RgbGainPermille};

/// Daylight neutral reference color temperature (`6_500 K`).
pub const NEUTRAL_KELVIN: u16 = 6_500;
/// Warmest configurable Night-Light temperature (`2_700 K`).
pub const MIN_WARM_KELVIN: u16 = 2_700;
/// Coolest configurable Night-Light target temperature (`5_500 K`).
pub const MAX_WARM_KELVIN: u16 = 5_500;
/// Default comfortable Night-Light warmth (`3_400 K`).
pub const DEFAULT_WARM_KELVIN: u16 = 3_400;
/// Minimum sunset/sunrise ramp duration in minutes (`1` min).
pub const MIN_RAMP_MINS: u16 = 1;
/// Default sunset/sunrise transition ramp duration in minutes (`30` min).
pub const DEFAULT_RAMP_MINS: u16 = 30;
/// Maximum configurable sunset/sunrise transition duration (`180` min).
pub const MAX_RAMP_MINS: u16 = 180;
/// Minutes in one 24-hour circadian day (`0..1440`).
pub const MINUTES_PER_DAY: u16 = 1_440;

const KELVIN_ANCHORS: [(u16, u16, u16); 9] = [
    (2_700, 745, 440),
    (3_000, 785, 505),
    (3_400, 830, 585),
    (4_000, 885, 690),
    (4_500, 920, 770),
    (5_000, 950, 845),
    (5_500, 975, 910),
    (6_000, 990, 960),
    (6_500, 1_000, 1_000),
];

/// Converts calibrated color temperature `kelvin` (`2_700..=6_500 K`) into deterministic
/// integer RGB permille gains, strictly monotonic and always `>= MIN_SAFE_GAIN_PERMILLE`.
pub const fn kelvin_to_rgb_permille(kelvin: u16) -> RgbGainPermille {
    let k = if kelvin < MIN_WARM_KELVIN {
        MIN_WARM_KELVIN
    } else if kelvin > NEUTRAL_KELVIN {
        NEUTRAL_KELVIN
    } else {
        kelvin
    };

    let mut idx = 0usize;
    while idx + 1 < KELVIN_ANCHORS.len() {
        let (k0, g0, b0) = KELVIN_ANCHORS[idx];
        let (k1, g1, b1) = KELVIN_ANCHORS[idx + 1];
        if k <= k1 {
            let span = (k1 - k0) as u32;
            let pos = (k - k0) as u32;
            let g = (g0 as u32) + ((g1 as u32 - g0 as u32) * pos + span / 2) / span;
            let b = (b0 as u32) + ((b1 as u32 - b0 as u32) * pos + span / 2) / span;
            return RgbGainPermille {
                r: 1_000,
                g: g as u16,
                b: b as u16,
            };
        }
        idx += 1;
    }
    RgbGainPermille::neutral()
}

/// Reason circadian Night-Light tint was temporarily suspended or inactive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NightLightBypassReason {
    /// Night-Light tint is actively applied according to schedule/ramp.
    #[default]
    None,
    /// Night-Light feature disabled or currently inside daylight window.
    Disabled,
    /// Display is a VR headset optical path (`DisplayKind::VrHeadset`).
    VrHeadset,
    /// Foreground app requires unshifted color accuracy (photo/video/CAD grading).
    ColorAccurateApp,
    /// Fullscreen direct-scanout game/media with `bypass_on_fullscreen_game` active.
    FullscreenDirectScanout,
}

impl NightLightBypassReason {
    /// Stable lowercase diagnostic label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Disabled => "disabled",
            Self::VrHeadset => "vr_headset",
            Self::ColorAccurateApp => "color_accurate_app",
            Self::FullscreenDirectScanout => "fullscreen_direct_scanout",
        }
    }
}

/// Daily Night-Light schedule, smooth transition ramp, target warmth, and smart bypass flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NightLightConfig {
    /// Master Night-Light enable toggle.
    pub enabled: bool,
    /// Minute of day when sunset warm transition starts (`0..1440`, default `21:00` = `1260`).
    pub sunset_minute_of_day: u16,
    /// Minute of day when sunrise transition finishes returning to `6500 K` (`0..1440`, default `07:00` = `420`).
    pub sunrise_minute_of_day: u16,
    /// Sunset and sunrise ramp length in minutes (`1..=180`, default `30`).
    pub ramp_mins: u16,
    /// Full-night warm target temperature in Kelvin (`2_700..=5_500`, default `3_400`).
    pub target_kelvin: u16,
    /// Automatically suspend warm tint when a fullscreen game/video uses direct scanout.
    pub bypass_on_fullscreen_game: bool,
}

impl Default for NightLightConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sunset_minute_of_day: 21 * 60,
            sunrise_minute_of_day: 7 * 60,
            ramp_mins: DEFAULT_RAMP_MINS,
            target_kelvin: DEFAULT_WARM_KELVIN,
            bypass_on_fullscreen_game: true,
        }
    }
}

impl NightLightConfig {
    /// Validates schedule bounds, ramp bounds, and safe warm Kelvin range (`2_700..=5_500 K`).
    pub const fn validate(&self) -> Result<(), ColorError> {
        if self.sunset_minute_of_day >= MINUTES_PER_DAY
            || self.sunrise_minute_of_day >= MINUTES_PER_DAY
        {
            return Err(ColorError::InvalidNightLight(
                "sunset and sunrise minutes must be < 1440",
            ));
        }
        if self.enabled && self.sunset_minute_of_day == self.sunrise_minute_of_day {
            return Err(ColorError::InvalidNightLight(
                "enabled Night-Light schedule requires distinct sunset and sunrise minutes",
            ));
        }
        if self.ramp_mins < MIN_RAMP_MINS || self.ramp_mins > MAX_RAMP_MINS {
            return Err(ColorError::InvalidNightLight(
                "ramp_mins must be within 1..=180",
            ));
        }
        if self.target_kelvin < MIN_WARM_KELVIN || self.target_kelvin > MAX_WARM_KELVIN {
            return Err(ColorError::InvalidNightLight(
                "target_kelvin must be within 2700..=5500",
            ));
        }
        Ok(())
    }

    /// Computes normalized Night-Light blend fraction `0..=1_000` at `minute_of_day` (`0..1440`),
    /// handling overnight wraparound (`21:00 -> 07:00`) and bounded linear ramps cleanly.
    pub const fn warmth_fraction_permille(&self, minute_of_day: u16) -> u16 {
        if !self.enabled
            || self.sunset_minute_of_day >= MINUTES_PER_DAY
            || self.sunrise_minute_of_day >= MINUTES_PER_DAY
            || minute_of_day >= MINUTES_PER_DAY
            || self.sunset_minute_of_day == self.sunrise_minute_of_day
        {
            return 0;
        }
        let night_len = (self.sunrise_minute_of_day + MINUTES_PER_DAY - self.sunset_minute_of_day)
            % MINUTES_PER_DAY;
        if night_len == 0 {
            return 0;
        }
        let half_night = if night_len / 2 == 0 { 1 } else { night_len / 2 };
        let ramp = if self.ramp_mins == 0 {
            1
        } else if self.ramp_mins > half_night {
            half_night
        } else {
            self.ramp_mins
        };

        let elapsed =
            (minute_of_day + MINUTES_PER_DAY - self.sunset_minute_of_day) % MINUTES_PER_DAY;
        if elapsed >= night_len {
            return 0;
        }
        let remaining = night_len - elapsed;
        if elapsed < ramp {
            ((elapsed as u32 * 1_000) / (ramp as u32)) as u16
        } else if remaining < ramp {
            ((remaining as u32 * 1_000) / (ramp as u32)) as u16
        } else {
            1_000
        }
    }

    /// Resolves effective color temperature and smart bypass reason for the active display/app state.
    pub const fn effective_kelvin(
        &self,
        kind: DisplayKind,
        minute_of_day: u16,
        color_accurate_app_focused: bool,
        fullscreen_direct_scanout: bool,
    ) -> (u16, NightLightBypassReason) {
        if matches!(kind, DisplayKind::VrHeadset) {
            return (NEUTRAL_KELVIN, NightLightBypassReason::VrHeadset);
        }
        if color_accurate_app_focused {
            return (NEUTRAL_KELVIN, NightLightBypassReason::ColorAccurateApp);
        }
        if fullscreen_direct_scanout && self.bypass_on_fullscreen_game {
            return (
                NEUTRAL_KELVIN,
                NightLightBypassReason::FullscreenDirectScanout,
            );
        }
        let frac = self.warmth_fraction_permille(minute_of_day);
        if frac == 0 {
            return (NEUTRAL_KELVIN, NightLightBypassReason::Disabled);
        }
        let delta = (NEUTRAL_KELVIN - self.target_kelvin) as u32;
        let shift = (delta * (frac as u32) + 500) / 1_000;
        (
            NEUTRAL_KELVIN.saturating_sub(shift as u16),
            NightLightBypassReason::None,
        )
    }
}
