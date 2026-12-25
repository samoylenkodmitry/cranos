use super::brightness::{BrightnessSmoother, DisplayPowerState};
use super::display::{
    ColorError, ColorSpace, DisplayColorConfig, DisplayId, MAX_MANAGED_DISPLAYS, RgbGainPermille,
};
use super::night_light::{NightLightBypassReason, NightLightConfig, kelvin_to_rgb_permille};

/// Per-frame context evaluated with zero heap allocation by [`ColorManagementEngine::evaluate_display_color`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorEvaluationContext {
    /// Target display identifier.
    pub display_id: DisplayId,
    /// Local wall-clock minute of day (`0..1440`).
    pub minute_of_day: u16,
    /// Foreground window belongs to a color-critical creative workload (photo/video/CAD).
    pub color_accurate_app_focused: bool,
    /// Compositor direct scanout is active for a fullscreen game/video window.
    pub fullscreen_direct_scanout: bool,
    /// Display power state (`DisplayBlanked` alone allows `0%` backlight).
    pub power_state: DisplayPowerState,
}

/// Safe evaluated color pipeline parameters ready for display LUT / hardware application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayColorOutput {
    /// Target display identifier.
    pub display_id: DisplayId,
    /// Display colorimetry space.
    pub color_space: ColorSpace,
    /// Effective color temperature after schedule and smart bypass (`2_700..=6_500 K`).
    pub effective_kelvin: u16,
    /// Diagnostic reason if Night-Light warm tint was bypassed or inactive.
    pub bypass_reason: NightLightBypassReason,
    /// Blackout-safe composed RGB channel gains (`>= 250` permille on every channel).
    pub final_gain: RgbGainPermille,
    /// Effective gamma exponent in thousandths (`1_800..=2_600`).
    pub gamma_milli: u16,
    /// SDR-in-HDR content white luminance scale in permille (`100..=1_000`).
    pub sdr_white_scale_permille: u16,
    /// Safe backlight level (`5..=100` while active; `0` only on `DisplayBlanked`).
    pub backlight_pct: u8,
}

/// Zero-allocation per-display color management, circadian Night-Light, and brightness policy engine.
#[derive(Clone, Debug)]
pub struct ColorManagementEngine {
    displays: [Option<DisplayColorConfig>; MAX_MANAGED_DISPLAYS],
    night_light: NightLightConfig,
    brightness: BrightnessSmoother,
    evaluations: u64,
    bypassed_evaluations: u64,
}

impl Default for ColorManagementEngine {
    fn default() -> Self {
        let mut engine = Self {
            displays: [None; MAX_MANAGED_DISPLAYS],
            night_light: NightLightConfig::default(),
            brightness: BrightnessSmoother::default(),
            evaluations: 0,
            bypassed_evaluations: 0,
        };
        let _ = engine.register_or_update_display(DisplayColorConfig::default());
        engine
    }
}

impl ColorManagementEngine {
    /// Creates an empty engine configured with validated `night_light` and `brightness` defaults.
    pub fn new(
        night_light: NightLightConfig,
        brightness: BrightnessSmoother,
    ) -> Result<Self, ColorError> {
        night_light.validate()?;
        Ok(Self {
            displays: [None; MAX_MANAGED_DISPLAYS],
            night_light,
            brightness,
            evaluations: 0,
            bypassed_evaluations: 0,
        })
    }

    /// Registers or updates a validated per-display profile (fails closed on blackout gains,
    /// invalid gamma, or invalid luminance ranges).
    pub fn register_or_update_display(
        &mut self,
        cfg: DisplayColorConfig,
    ) -> Result<(), ColorError> {
        cfg.validate()?;
        if let Some(slot) = self
            .displays
            .iter_mut()
            .find(|s| s.is_some_and(|d| d.display_id == cfg.display_id))
        {
            *slot = Some(cfg);
            return Ok(());
        }
        let Some(empty) = self.displays.iter_mut().find(|s| s.is_none()) else {
            return Err(ColorError::DisplayTableFull);
        };
        *empty = Some(cfg);
        Ok(())
    }

    /// Removes a disconnected display by ID cleanly.
    pub fn remove_display(&mut self, display_id: DisplayId) -> bool {
        if let Some(slot) = self
            .displays
            .iter_mut()
            .find(|s| s.is_some_and(|d| d.display_id == display_id))
        {
            *slot = None;
            true
        } else {
            false
        }
    }

    /// Looks up a registered display profile.
    pub fn display(&self, display_id: DisplayId) -> Option<DisplayColorConfig> {
        self.displays
            .iter()
            .flatten()
            .copied()
            .find(|d| d.display_id == display_id)
    }

    /// Count of currently registered managed displays.
    pub fn display_count(&self) -> usize {
        self.displays.iter().filter(|s| s.is_some()).count()
    }

    /// Returns a copy of all active displays into caller-supplied fixed slice without heap alloc.
    pub fn copy_displays(
        &self,
        out: &mut [Option<DisplayColorConfig>; MAX_MANAGED_DISPLAYS],
    ) -> usize {
        *out = [None; MAX_MANAGED_DISPLAYS];
        let mut n = 0usize;
        for d in self.displays.iter().flatten() {
            out[n] = Some(*d);
            n += 1;
        }
        n
    }

    /// Active Night-Light configuration.
    pub const fn night_light(&self) -> NightLightConfig {
        self.night_light
    }

    /// Updates Night-Light configuration after validating schedule and Kelvin bounds.
    pub fn set_night_light(&mut self, cfg: NightLightConfig) -> Result<(), ColorError> {
        cfg.validate()?;
        self.night_light = cfg;
        Ok(())
    }

    /// Mutable access to the blackout-safe brightness smoother.
    pub fn brightness_mut(&mut self) -> &mut BrightnessSmoother {
        &mut self.brightness
    }

    /// Read-only access to the blackout-safe brightness smoother.
    pub const fn brightness(&self) -> &BrightnessSmoother {
        &self.brightness
    }

    /// Evaluates display color, Night-Light ramp/bypass, and blackout-safe gain/luminance on the
    /// hot path with ZERO heap allocations.
    pub fn evaluate_display_color(
        &mut self,
        ctx: ColorEvaluationContext,
    ) -> Result<DisplayColorOutput, ColorError> {
        let cfg = self
            .display(ctx.display_id)
            .ok_or(ColorError::UnknownDisplay(ctx.display_id.0))?;
        self.evaluations = self.evaluations.saturating_add(1);

        let (effective_kelvin, bypass_reason) = self.night_light.effective_kelvin(
            cfg.kind,
            ctx.minute_of_day,
            ctx.color_accurate_app_focused,
            ctx.fullscreen_direct_scanout,
        );
        if !matches!(
            bypass_reason,
            NightLightBypassReason::None | NightLightBypassReason::Disabled
        ) {
            self.bypassed_evaluations = self.bypassed_evaluations.saturating_add(1);
        }

        let warmth_gain = kelvin_to_rgb_permille(effective_kelvin);
        let final_gain = cfg.user_gain.compose_safe(warmth_gain);
        let backlight_pct = match ctx.power_state {
            DisplayPowerState::DisplayBlanked => 0,
            DisplayPowerState::Active => self.brightness.current_pct(),
        };

        Ok(DisplayColorOutput {
            display_id: cfg.display_id,
            color_space: cfg.color_space,
            effective_kelvin,
            bypass_reason,
            final_gain,
            gamma_milli: cfg.gamma_milli,
            sdr_white_scale_permille: cfg.sdr_white_scale_permille(),
            backlight_pct,
        })
    }

    /// Total `evaluate_display_color` calls executed.
    pub const fn evaluations(&self) -> u64 {
        self.evaluations
    }

    /// Total evaluations where smart Night-Light bypass protected VR, creative, or game color.
    pub const fn bypassed_evaluations(&self) -> u64 {
        self.bypassed_evaluations
    }
}
