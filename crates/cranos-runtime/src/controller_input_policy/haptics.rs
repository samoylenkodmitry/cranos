use super::calibration::ControllerError;

/// Safety configuration governing haptic vibration duration, duty cycle, and low-battery derating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HapticsSafetyConfig {
    /// Master haptic rumble enable flag.
    pub enabled: bool,
    /// Hard ceiling on haptic motor amplitude in permille (`0..=1_000`, default `850`).
    pub max_intensity_permille: u16,
    /// Hard ceiling on any single pulse duration in ms (`1..=2_000`, default `500`).
    pub max_pulse_ms: u16,
    /// Duty-cycle accounting window in milliseconds (`50..=10_000`, default `1_000`).
    pub duty_window_ms: u32,
    /// Maximum cumulative motor-on milliseconds allowed per `duty_window_ms` (`<= duty_window_ms`).
    pub max_active_ms_per_window: u32,
    /// Battery percentage threshold below which rumble intensity derates 50% (`1..=30`, default `15`).
    pub low_battery_threshold_pct: u8,
}

impl Default for HapticsSafetyConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_intensity_permille: 850,
            max_pulse_ms: 500,
            duty_window_ms: 1_000,
            max_active_ms_per_window: 600,
            low_battery_threshold_pct: 15,
        }
    }
}

impl HapticsSafetyConfig {
    /// Validates haptic ceilings and duty-cycle invariants.
    pub const fn validate(&self) -> Result<(), ControllerError> {
        if self.max_intensity_permille > 1_000 {
            return Err(ControllerError::InvalidHapticsConfig(
                "max_intensity_permille must be <= 1000",
            ));
        }
        if self.max_pulse_ms == 0 || self.max_pulse_ms > 2_000 {
            return Err(ControllerError::InvalidHapticsConfig(
                "max_pulse_ms must be within 1..=2000",
            ));
        }
        if self.duty_window_ms < 50 || self.duty_window_ms > 10_000 {
            return Err(ControllerError::InvalidHapticsConfig(
                "duty_window_ms must be within 50..=10000",
            ));
        }
        if self.max_active_ms_per_window == 0 || self.max_active_ms_per_window > self.duty_window_ms
        {
            return Err(ControllerError::InvalidHapticsConfig(
                "max_active_ms_per_window must be within 1..=duty_window_ms",
            ));
        }
        if self.low_battery_threshold_pct == 0 || self.low_battery_threshold_pct > 30 {
            return Err(ControllerError::InvalidHapticsConfig(
                "low_battery_threshold_pct must be within 1..=30",
            ));
        }
        Ok(())
    }
}

/// Safe hardware command emitted to a gamepad or Quest Touch actuator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HapticsCommand {
    /// Drive actuator at bounded `intensity_permille` (`1..=1000`) for `duration_ms`.
    PlayPulse {
        /// Clamped and derated amplitude in permille.
        intensity_permille: u16,
        /// Clamped and duty-budgeted pulse duration in milliseconds.
        duration_ms: u16,
    },
    /// Unconditionally silence rumble actuator immediately (zero latched motor buzz).
    StopAllHaptics,
}

/// Per-controller stuck-safe haptics duty governor and emergency stop tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HapticsSafetyState {
    config: HapticsSafetyConfig,
    window_start_ms: u64,
    active_ms_in_window: u32,
    emergency_stops: u64,
    battery_derated_pulses: u64,
    duty_throttled_pulses: u64,
}

impl Default for HapticsSafetyState {
    fn default() -> Self {
        Self::new(HapticsSafetyConfig::default()).expect("default haptics config valid")
    }
}

impl HapticsSafetyState {
    /// Creates an actuator safety governor configured with `config`.
    pub const fn new(config: HapticsSafetyConfig) -> Result<Self, ControllerError> {
        match config.validate() {
            Ok(()) => Ok(Self {
                config,
                window_start_ms: 0,
                active_ms_in_window: 0,
                emergency_stops: 0,
                battery_derated_pulses: 0,
                duty_throttled_pulses: 0,
            }),
            Err(e) => Err(e),
        }
    }

    /// Configured haptics safety bounds.
    pub const fn config(&self) -> HapticsSafetyConfig {
        self.config
    }

    /// Updates safety limits after validation.
    pub fn set_config(&mut self, config: HapticsSafetyConfig) -> Result<(), ControllerError> {
        config.validate()?;
        self.config = config;
        self.active_ms_in_window = self
            .active_ms_in_window
            .min(config.max_active_ms_per_window);
        Ok(())
    }

    /// Processes a requested pulse at `now_ms`, unconditionally emitting [`HapticsCommand::StopAllHaptics`]
    /// on disconnect, lock screen, VR pause, app exit, or exhausted duty cycle.
    #[expect(
        clippy::too_many_arguments,
        reason = "public haptics policy gate preserves flat safety and pulse inputs"
    )]
    pub fn evaluate_pulse(
        &mut self,
        now_ms: u64,
        battery_pct: u8,
        connected: bool,
        lock_screen: bool,
        vr_paused: bool,
        app_exiting: bool,
        requested_intensity_permille: u16,
        requested_duration_ms: u16,
    ) -> HapticsCommand {
        if !connected || lock_screen || vr_paused || app_exiting || !self.config.enabled {
            self.active_ms_in_window = 0;
            self.window_start_ms = now_ms;
            self.emergency_stops = self.emergency_stops.saturating_add(1);
            return HapticsCommand::StopAllHaptics;
        }

        if requested_intensity_permille == 0 || requested_duration_ms == 0 {
            return HapticsCommand::StopAllHaptics;
        }

        if now_ms.saturating_sub(self.window_start_ms) >= u64::from(self.config.duty_window_ms) {
            self.window_start_ms = now_ms;
            self.active_ms_in_window = 0;
        }

        let remaining_budget = self
            .config
            .max_active_ms_per_window
            .saturating_sub(self.active_ms_in_window);
        if remaining_budget == 0 {
            self.duty_throttled_pulses = self.duty_throttled_pulses.saturating_add(1);
            return HapticsCommand::StopAllHaptics;
        }

        let mut intensity = requested_intensity_permille.min(self.config.max_intensity_permille);
        if battery_pct < self.config.low_battery_threshold_pct {
            let cap_half = (self.config.max_intensity_permille / 2).max(1);
            intensity = (intensity / 2).min(cap_half).max(1);
            self.battery_derated_pulses = self.battery_derated_pulses.saturating_add(1);
        }

        let duration = requested_duration_ms
            .min(self.config.max_pulse_ms)
            .min(remaining_budget as u16);
        if duration == 0 {
            self.duty_throttled_pulses = self.duty_throttled_pulses.saturating_add(1);
            return HapticsCommand::StopAllHaptics;
        }

        self.active_ms_in_window = self.active_ms_in_window.saturating_add(u32::from(duration));
        HapticsCommand::PlayPulse {
            intensity_permille: intensity,
            duration_ms: duration,
        }
    }

    /// Unconditionally zeroes duty accounting and emits `StopAllHaptics`.
    pub fn force_stop(&mut self, now_ms: u64) -> HapticsCommand {
        self.active_ms_in_window = 0;
        self.window_start_ms = now_ms;
        self.emergency_stops = self.emergency_stops.saturating_add(1);
        HapticsCommand::StopAllHaptics
    }

    /// Total safety emergency stops emitted across disconnects/locks/pauses/exits.
    pub const fn emergency_stops(&self) -> u64 {
        self.emergency_stops
    }

    /// Total pulses derated 50% due to low controller battery.
    pub const fn battery_derated_pulses(&self) -> u64 {
        self.battery_derated_pulses
    }

    /// Total continuous-vibration requests throttled by duty-cycle protection.
    pub const fn duty_throttled_pulses(&self) -> u64 {
        self.duty_throttled_pulses
    }
}
