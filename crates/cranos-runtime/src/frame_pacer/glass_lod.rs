/// Adaptive glass backdrop quality tier traded smoothly against frame-budget pressure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum GlassLodTier {
    /// Full multi-pass frosted Liquid Glass backdrop blur.
    #[default]
    FullBackdropBlur = 0,
    /// Single half-resolution blur pass cutting backdrop shader bandwidth cleanly.
    HalfResBlur = 1,
    /// Reuses cached static backdrop texture with pure pixel translation during fast drags.
    CachedBackdropTranslate = 2,
    /// Opaque/translucent solid tint fallback reserving GPU/CPU headroom under heavy load.
    SolidTint = 3,
}

impl GlassLodTier {
    /// Steps one tier lighter (`FullBackdropBlur -> ... -> SolidTint`).
    pub const fn step_down(self) -> Self {
        match self {
            Self::FullBackdropBlur => Self::HalfResBlur,
            Self::HalfResBlur => Self::CachedBackdropTranslate,
            Self::CachedBackdropTranslate | Self::SolidTint => Self::SolidTint,
        }
    }

    /// Steps one tier richer (`SolidTint -> ... -> FullBackdropBlur`).
    pub const fn step_up(self) -> Self {
        match self {
            Self::FullBackdropBlur | Self::HalfResBlur => Self::FullBackdropBlur,
            Self::CachedBackdropTranslate => Self::HalfResBlur,
            Self::SolidTint => Self::CachedBackdropTranslate,
        }
    }

    /// Lowercase wire string identifying this LOD tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullBackdropBlur => "full_backdrop_blur",
            Self::HalfResBlur => "half_res_blur",
            Self::CachedBackdropTranslate => "cached_backdrop_translate",
            Self::SolidTint => "solid_tint",
        }
    }
}

/// Hysteresis thresholds governing adaptive glass-LOD transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlassLodConfig {
    /// Smoothed budget percentage triggering a protective downgrade (`default: 80%`).
    pub downgrade_budget_pct: u8,
    /// Immediate single-frame spike percentage triggering fast downgrade (`default: 95%`).
    pub critical_budget_pct: u8,
    /// Smoothed headroom percentage required before promoting quality (`default: 55%`).
    pub upgrade_budget_pct: u8,
    /// Consecutive under-budget frames required before each step back up (`default: 12`).
    pub upgrade_stable_frames: u32,
    /// Minimum consecutive frames between upgrades or non-critical downgrades (`default: 3`).
    pub cooldown_frames: u32,
}

impl Default for GlassLodConfig {
    fn default() -> Self {
        Self {
            downgrade_budget_pct: 80,
            critical_budget_pct: 95,
            upgrade_budget_pct: 55,
            upgrade_stable_frames: 12,
            cooldown_frames: 3,
        }
    }
}

/// Stateful glass-LOD scheduler with hysteresis preventing oscillation under fluctuating GPU loads.
#[derive(Clone, Debug)]
pub struct GlassLodController {
    config: GlassLodConfig,
    current_tier: GlassLodTier,
    ema_render_us: u64,
    initialized: bool,
    over_budget_streak: u32,
    under_budget_streak: u32,
    frames_since_change: u32,
    downgrade_count: u64,
    upgrade_count: u64,
}

impl Default for GlassLodController {
    fn default() -> Self {
        Self::new(GlassLodConfig::default())
    }
}

impl GlassLodController {
    /// Creates a glass-LOD controller starting at [`GlassLodTier::FullBackdropBlur`].
    pub const fn new(config: GlassLodConfig) -> Self {
        Self {
            config,
            current_tier: GlassLodTier::FullBackdropBlur,
            ema_render_us: 0,
            initialized: false,
            over_budget_streak: 0,
            under_budget_streak: 0,
            frames_since_change: 0,
            downgrade_count: 0,
            upgrade_count: 0,
        }
    }

    /// Active glass backdrop quality tier.
    pub const fn current_tier(&self) -> GlassLodTier {
        self.current_tier
    }

    /// Exponentially smoothed frame render cost in microseconds.
    pub const fn ema_render_us(&self) -> u64 {
        self.ema_render_us
    }

    /// Total downgrade transitions recorded.
    pub const fn downgrade_count(&self) -> u64 {
        self.downgrade_count
    }

    /// Total upgrade transitions recorded.
    pub const fn upgrade_count(&self) -> u64 {
        self.upgrade_count
    }

    /// Evaluates completed frame cost against `frame_budget_us` and updates [`GlassLodTier`].
    pub fn observe_frame(
        &mut self,
        render_us: u64,
        frame_budget_us: u64,
        is_dragging: bool,
        missed_vblank: bool,
    ) -> GlassLodTier {
        let budget = frame_budget_us.max(1);
        if !self.initialized {
            self.ema_render_us = render_us;
            self.initialized = true;
        } else {
            self.ema_render_us = self
                .ema_render_us
                .saturating_mul(3)
                .saturating_add(render_us)
                / 4;
        }

        let ema_pct = self.ema_render_us.saturating_mul(100) / budget;
        let inst_pct = render_us.saturating_mul(100) / budget;
        self.frames_since_change = self.frames_since_change.saturating_add(1);

        let critical = missed_vblank || inst_pct >= u64::from(self.config.critical_budget_pct);
        if critical {
            self.under_budget_streak = 0;
            self.over_budget_streak = self.over_budget_streak.saturating_add(1);
            let target = if is_dragging && inst_pct >= 120 {
                self.current_tier.step_down().step_down()
            } else {
                self.current_tier.step_down()
            };
            if target != self.current_tier {
                self.current_tier = target;
                self.frames_since_change = 0;
                self.downgrade_count = self.downgrade_count.saturating_add(1);
                return self.current_tier;
            }
            return self.current_tier;
        }

        if ema_pct >= u64::from(self.config.downgrade_budget_pct)
            || (is_dragging
                && ema_pct >= u64::from(self.config.downgrade_budget_pct.saturating_sub(5)))
        {
            self.under_budget_streak = 0;
            self.over_budget_streak = self.over_budget_streak.saturating_add(1);
            if self.over_budget_streak >= 2
                && self.frames_since_change >= self.config.cooldown_frames
            {
                let next = self.current_tier.step_down();
                if next != self.current_tier {
                    self.current_tier = next;
                    self.over_budget_streak = 0;
                    self.frames_since_change = 0;
                    self.downgrade_count = self.downgrade_count.saturating_add(1);
                }
            }
            return self.current_tier;
        }

        self.over_budget_streak = 0;
        if ema_pct <= u64::from(self.config.upgrade_budget_pct)
            && inst_pct <= u64::from(self.config.downgrade_budget_pct)
        {
            self.under_budget_streak = self.under_budget_streak.saturating_add(1);
            if self.under_budget_streak >= self.config.upgrade_stable_frames
                && self.frames_since_change >= self.config.cooldown_frames
            {
                let next = self.current_tier.step_up();
                if next != self.current_tier {
                    self.current_tier = next;
                    self.under_budget_streak = 0;
                    self.frames_since_change = 0;
                    self.upgrade_count = self.upgrade_count.saturating_add(1);
                }
            }
        } else {
            // In the hysteresis deadband between upgrade and downgrade thresholds: hold steady.
            self.under_budget_streak = 0;
        }

        self.current_tier
    }
}
