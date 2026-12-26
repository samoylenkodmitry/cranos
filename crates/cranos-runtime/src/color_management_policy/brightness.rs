/// Hard readable minimum backlight percentage while the display is powered on (`5%`).
pub const MIN_READABLE_BACKLIGHT_PCT: u8 = 5;
/// Maximum interactive backlight percentage (`100%`).
pub const MAX_BACKLIGHT_PCT: u8 = 100;
/// Default desktop panel brightness (`75%`).
pub const DEFAULT_BACKLIGHT_PCT: u8 = 75;
/// Default ambient light deadband (`30` permille = `3.0%`) avoiding backlight pumping.
pub const DEFAULT_DEADBAND_PERMILLE: u16 = 30;
/// Default slew rate (`250` permille/s = `25%/s`) for smooth brightness ramps.
pub const DEFAULT_SLEW_PERMILLE_PER_SEC: u16 = 250;

/// Panel power state gating whether `0%` off output is legal (`DisplayBlanked` only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplayPowerState {
    /// Display is powered and active (`backlight_pct` strictly clamped `>= 5%`).
    #[default]
    Active,
    /// Display explicitly blanked for lock-screen sleep / DPMS off (`0%` allowed).
    DisplayBlanked,
}

/// Anti-pumping adaptive backlight smoother with deadband hysteresis, bounded slew rate,
/// and a hard `5%` readable floor preventing accidental blackout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrightnessSmoother {
    current_permille: u16,
    target_permille: u16,
    deadband_permille: u16,
    max_slew_permille_per_sec: u16,
    slew_accum: u64,
    user_pct: u8,
}

impl Default for BrightnessSmoother {
    fn default() -> Self {
        Self::new(
            DEFAULT_BACKLIGHT_PCT,
            DEFAULT_DEADBAND_PERMILLE,
            DEFAULT_SLEW_PERMILLE_PER_SEC,
        )
    }
}

impl BrightnessSmoother {
    /// Creates a smoother initialized cleanly at `initial_pct` clamped to `5..=100`.
    pub const fn new(
        initial_pct: u8,
        deadband_permille: u16,
        max_slew_permille_per_sec: u16,
    ) -> Self {
        let clamped = if initial_pct < MIN_READABLE_BACKLIGHT_PCT {
            MIN_READABLE_BACKLIGHT_PCT
        } else if initial_pct > MAX_BACKLIGHT_PCT {
            MAX_BACKLIGHT_PCT
        } else {
            initial_pct
        };
        let permille = (clamped as u16) * 10;
        let deadband = if deadband_permille > 200 {
            200
        } else {
            deadband_permille
        };
        let slew = if max_slew_permille_per_sec < 20 {
            20
        } else if max_slew_permille_per_sec > 2_000 {
            2_000
        } else {
            max_slew_permille_per_sec
        };
        Self {
            current_permille: permille,
            target_permille: permille,
            deadband_permille: deadband,
            max_slew_permille_per_sec: slew,
            slew_accum: 0,
            user_pct: clamped,
        }
    }

    /// Clamps an interactive brightness setting to `[5, 100]` and updates target immediately.
    pub fn set_user_target_pct(&mut self, pct: u8) -> u8 {
        let clamped = pct.clamp(MIN_READABLE_BACKLIGHT_PCT, MAX_BACKLIGHT_PCT);
        self.user_pct = clamped;
        self.target_permille = u16::from(clamped) * 10;
        self.slew_accum = 0;
        clamped
    }

    /// Returns stored safe user brightness percentage (`5..=100`).
    pub const fn user_target_pct(&self) -> u8 {
        self.user_pct
    }

    /// Active smoother target percentage (`5..=100`).
    pub const fn target_pct(&self) -> u8 {
        (self.target_permille / 10) as u8
    }

    /// Current smoothed brightness percentage (`5..=100`) assuming `Active` display power.
    pub const fn current_pct(&self) -> u8 {
        let pct = (self.current_permille + 5) / 10;
        if pct < MIN_READABLE_BACKLIGHT_PCT as u16 {
            MIN_READABLE_BACKLIGHT_PCT
        } else if pct > MAX_BACKLIGHT_PCT as u16 {
            MAX_BACKLIGHT_PCT
        } else {
            pct as u8
        }
    }

    /// Applies an ambient light suggestion clamped to `[5, 100]`, ignoring small oscillations
    /// inside `deadband_permille`. Returns `true` if `target_permille` updated.
    pub fn suggest_ambient_pct(&mut self, suggested_pct: u8) -> bool {
        let clamped = suggested_pct.clamp(MIN_READABLE_BACKLIGHT_PCT, MAX_BACKLIGHT_PCT);
        let candidate = u16::from(clamped) * 10;
        let diff = self.target_permille.abs_diff(candidate);
        if diff >= self.deadband_permille {
            self.target_permille = candidate;
            self.user_pct = clamped;
            true
        } else {
            false
        }
    }

    /// Advances brightness smoothly by `dt_us` microseconds with bounded slew rate and zero
    /// allocations. Outputs `0` ONLY when `power == DisplayPowerState::DisplayBlanked`.
    pub fn step_us(&mut self, dt_us: u64, power: DisplayPowerState) -> u8 {
        if matches!(power, DisplayPowerState::DisplayBlanked) {
            return 0;
        }
        let min_p = u16::from(MIN_READABLE_BACKLIGHT_PCT) * 10;
        let max_p = u16::from(MAX_BACKLIGHT_PCT) * 10;
        self.target_permille = self.target_permille.clamp(min_p, max_p);
        self.current_permille = self.current_permille.clamp(min_p, max_p);

        if self.current_permille != self.target_permille && dt_us > 0 {
            self.slew_accum = self
                .slew_accum
                .saturating_add(u64::from(self.max_slew_permille_per_sec).saturating_mul(dt_us));
            let max_delta = (self.slew_accum / 1_000_000).min(u64::from(max_p)) as u16;
            self.slew_accum %= 1_000_000;
            if max_delta > 0 {
                if self.current_permille < self.target_permille {
                    self.current_permille = self
                        .current_permille
                        .saturating_add(max_delta)
                        .min(self.target_permille);
                } else {
                    self.current_permille = self
                        .current_permille
                        .saturating_sub(max_delta)
                        .max(self.target_permille);
                }
            }
            if self.current_permille == self.target_permille {
                self.slew_accum = 0;
            }
        } else if self.current_permille == self.target_permille {
            self.slew_accum = 0;
        }
        self.current_pct()
    }
}
