use alloc::string::String;

use crate::openai_sse::push_u64_dec;

use super::inhibitors::{
    DEFAULT_MAX_INHIBITOR_TTL_SECS, HARD_MAX_INHIBITOR_TTL_SECS, InhibitorHolder, InhibitorLeaseId,
    InhibitorReason, InhibitorRegistry, InhibitorScope,
};
use super::timers::{
    DEFAULT_CRITICAL_BATTERY_OVERRIDE_PCT, IdleError, IdleStage, IdleTimers, PowerSource,
};

/// Persistent configuration governing dual AC/Battery idle ladders, inhibitor bounds,
/// and low-battery override policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdlePolicyConfig {
    /// Staged timeouts applied on AC power.
    pub ac_timers: IdleTimers,
    /// Staged timeouts applied on battery power.
    pub battery_timers: IdleTimers,
    /// Automatically lock session whenever S3 suspend triggers (`default = true`).
    pub lock_on_suspend: bool,
    /// Whether sandboxed containers may acquire `KeepDisplayAwake` leases (`default = true`).
    pub allow_container_display_inhibit: bool,
    /// Maximum TTL allowed on any single wake-inhibitor lease (`60..=3_600 s`).
    pub max_inhibitor_ttl_secs: u32,
    /// Critical battery percentage (`<= 25%`) overriding non-host inhibitors on battery.
    pub critical_battery_override_pct: u8,
}

impl Default for IdlePolicyConfig {
    fn default() -> Self {
        Self {
            ac_timers: IdleTimers::default_ac(),
            battery_timers: IdleTimers::default_battery(),
            lock_on_suspend: true,
            allow_container_display_inhibit: true,
            max_inhibitor_ttl_secs: DEFAULT_MAX_INHIBITOR_TTL_SECS,
            critical_battery_override_pct: DEFAULT_CRITICAL_BATTERY_OVERRIDE_PCT,
        }
    }
}

impl IdlePolicyConfig {
    /// Validates AC timers, battery timers, TTL ceiling, and critical battery threshold.
    pub const fn validate(&self) -> Result<(), IdleError> {
        match self.ac_timers.validate() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match self.battery_timers.validate() {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        if self.max_inhibitor_ttl_secs < 60
            || self.max_inhibitor_ttl_secs > HARD_MAX_INHIBITOR_TTL_SECS
        {
            return Err(IdleError::InvalidMaxTtl(self.max_inhibitor_ttl_secs));
        }
        if self.critical_battery_override_pct == 0 || self.critical_battery_override_pct > 25 {
            return Err(IdleError::InvalidBatteryThreshold(
                self.critical_battery_override_pct,
            ));
        }
        Ok(())
    }
}

/// Per-tick telemetry sampled by [`SessionIdleEngine::evaluate_idle_tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleTickInput {
    /// Current monotonic uptime in seconds.
    pub now_secs: u64,
    /// Active power source (`OnAcPower` or `OnBattery`).
    pub power_source: PowerSource,
    /// Battery charge percentage (`0..=100`).
    pub battery_pct: u8,
}

/// Deterministic idle decision returned by [`SessionIdleEngine::evaluate_idle_tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleTickOutput {
    /// Active session idle stage (`Active`, `Dimmed`, `DisplayBlanked`, `Locked`, `SuspendPending`).
    pub stage: IdleStage,
    /// Seconds elapsed since last real user activity.
    pub effective_idle_secs: u64,
    /// `true` when display dim/blank/idle-lock is currently suppressed by a valid inhibitor.
    pub display_inhibited: bool,
    /// `true` when S3 suspend is currently suppressed by a valid inhibitor.
    pub suspend_inhibited: bool,
    /// `true` when `!on_ac && battery <= critical_battery_override_pct` overrode app locks.
    pub critical_battery_override_active: bool,
    /// `true` when user manually locked or idle lock has engaged and requires unlock.
    pub manually_locked: bool,
    /// Number of non-expired leases currently active across all holders.
    pub active_inhibitors: usize,
    /// Number of expired leases automatically reclaimed on this tick.
    pub expired_leases_pruned: usize,
}

impl IdleTickOutput {
    /// Writes a compact JSON representation of this tick output into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        let push_bool = |buf: &mut String, v: bool| buf.push_str(if v { "true" } else { "false" });
        out.clear();
        out.push_str("{\"stage\":\"");
        out.push_str(self.stage.as_str());
        out.push_str("\",\"effective_idle_secs\":");
        push_u64_dec(out, self.effective_idle_secs);
        out.push_str(",\"display_inhibited\":");
        push_bool(out, self.display_inhibited);
        out.push_str(",\"suspend_inhibited\":");
        push_bool(out, self.suspend_inhibited);
        out.push_str(",\"critical_battery_override_active\":");
        push_bool(out, self.critical_battery_override_active);
        out.push_str(",\"manually_locked\":");
        push_bool(out, self.manually_locked);
        out.push_str(",\"active_inhibitors\":");
        push_u64_dec(out, self.active_inhibitors as u64);
        out.push_str(",\"expired_leases_pruned\":");
        push_u64_dec(out, self.expired_leases_pruned as u64);
        out.push('}');
    }
}

/// Unified desktop session idle ladder, expiring wake-inhibitor manager, and safety override engine.
#[derive(Clone, Debug)]
pub struct SessionIdleEngine {
    config: IdlePolicyConfig,
    inhibitors: InhibitorRegistry,
    last_activity_secs: u64,
    manually_locked: bool,
    idle_locked: bool,
    current_stage: IdleStage,
    ticks_evaluated: u64,
    critical_battery_overrides: u64,
}

impl Default for SessionIdleEngine {
    fn default() -> Self {
        Self::new(IdlePolicyConfig::default(), 0).expect("default idle policy valid")
    }
}

impl SessionIdleEngine {
    /// Initializes the engine at `now_secs` with validated `config`.
    pub fn new(config: IdlePolicyConfig, now_secs: u64) -> Result<Self, IdleError> {
        config.validate()?;
        Ok(Self {
            config,
            inhibitors: InhibitorRegistry::new(),
            last_activity_secs: now_secs,
            manually_locked: false,
            idle_locked: false,
            current_stage: IdleStage::Active,
            ticks_evaluated: 0,
            critical_battery_overrides: 0,
        })
    }

    /// Active idle policy configuration.
    pub const fn config(&self) -> IdlePolicyConfig {
        self.config
    }

    /// Updates idle policy configuration after validation.
    pub fn set_config(&mut self, config: IdlePolicyConfig) -> Result<(), IdleError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Read-only view of the wake-inhibitor registry.
    pub const fn inhibitors(&self) -> &InhibitorRegistry {
        &self.inhibitors
    }

    /// Records authentic user keyboard/pointer/touch input, waking dim/blank immediately while
    /// NEVER clearing `Locked` (manual or idle lock stays latched until `unlock_session`).
    pub fn note_user_activity(&mut self, now_secs: u64) {
        self.last_activity_secs = now_secs;
        if !self.manually_locked && !self.idle_locked {
            self.current_stage = IdleStage::Active;
        }
    }

    /// Unconditionally locks the session immediately regardless of any active media/app/VR lock.
    pub fn lock_now(&mut self) {
        self.manually_locked = true;
        self.current_stage = IdleStage::Locked;
    }

    /// Authenticates unlock, returning cleanly to `Active` and resetting the idle timer at `now_secs`.
    pub fn unlock_session(&mut self, now_secs: u64) {
        self.manually_locked = false;
        self.idle_locked = false;
        self.last_activity_secs = now_secs;
        self.current_stage = IdleStage::Active;
    }

    /// Acquires an expiring wake-inhibitor lease bounded by `config.max_inhibitor_ttl_secs`.
    pub fn acquire_inhibitor(
        &mut self,
        caller: InhibitorHolder,
        holder: InhibitorHolder,
        scope: InhibitorScope,
        reason: InhibitorReason,
        now_secs: u64,
        ttl_secs: u32,
    ) -> Result<InhibitorLeaseId, IdleError> {
        self.inhibitors.acquire(
            caller,
            holder,
            scope,
            reason,
            now_secs,
            ttl_secs,
            self.config.max_inhibitor_ttl_secs,
            self.config.allow_container_display_inhibit,
        )
    }

    /// Renews an existing lease TTL before expiry.
    pub fn renew_inhibitor(
        &mut self,
        caller: InhibitorHolder,
        id: InhibitorLeaseId,
        now_secs: u64,
        ttl_secs: u32,
    ) -> Result<(), IdleError> {
        self.inhibitors.renew(
            caller,
            id,
            now_secs,
            ttl_secs,
            self.config.max_inhibitor_ttl_secs,
        )
    }

    /// Explicitly releases a lease early.
    pub fn release_inhibitor(
        &mut self,
        caller: InhibitorHolder,
        id: InhibitorLeaseId,
    ) -> Result<(), IdleError> {
        self.inhibitors.release(caller, id)
    }

    /// Cleanly reclaims every wake-inhibitor lease owned by an exited/crashed holder.
    pub fn on_holder_exit(
        &mut self,
        caller: InhibitorHolder,
        holder: InhibitorHolder,
    ) -> Result<usize, IdleError> {
        self.inhibitors.on_holder_exit(caller, holder)
    }

    /// Evaluates expired leases, power-source timers, inhibitors, critical-battery override,
    /// and manual/idle lock state on the hot path with ZERO heap allocations.
    #[inline]
    pub fn evaluate_idle_tick(&mut self, input: IdleTickInput) -> IdleTickOutput {
        self.ticks_evaluated = self.ticks_evaluated.saturating_add(1);
        let expired_leases_pruned = self.inhibitors.prune_expired(input.now_secs);

        let critical_battery_override_active = matches!(input.power_source, PowerSource::OnBattery)
            && input.battery_pct <= self.config.critical_battery_override_pct;
        if critical_battery_override_active {
            self.critical_battery_overrides = self.critical_battery_overrides.saturating_add(1);
        }

        let (display_inhibited, suspend_inhibited, active_inhibitors) = self
            .inhibitors
            .effective_flags(input.now_secs, critical_battery_override_active);

        let timers = match input.power_source {
            PowerSource::OnAcPower => self.config.ac_timers,
            PowerSource::OnBattery => self.config.battery_timers,
        };
        let idle_secs = input.now_secs.saturating_sub(self.last_activity_secs);

        let suspend_due = timers.suspend_secs > 0
            && idle_secs >= u64::from(timers.suspend_secs)
            && !suspend_inhibited;
        let blank_due = timers.blank_secs > 0
            && idle_secs >= u64::from(timers.blank_secs)
            && !display_inhibited;
        let auto_lock_due = !display_inhibited
            && timers.blank_secs > 0
            && timers.lock_after_blank_secs > 0
            && idle_secs
                >= u64::from(timers.blank_secs)
                    .saturating_add(u64::from(timers.lock_after_blank_secs));

        if auto_lock_due || (suspend_due && self.config.lock_on_suspend) {
            self.idle_locked = true;
        }
        let locked = self.manually_locked || self.idle_locked;

        let stage = if suspend_due {
            IdleStage::SuspendPending
        } else if locked {
            IdleStage::Locked
        } else if blank_due {
            IdleStage::DisplayBlanked
        } else if !display_inhibited
            && timers.dim_secs > 0
            && idle_secs >= u64::from(timers.dim_secs)
        {
            IdleStage::Dimmed
        } else {
            IdleStage::Active
        };
        self.current_stage = stage;

        IdleTickOutput {
            stage,
            effective_idle_secs: idle_secs,
            display_inhibited,
            suspend_inhibited,
            critical_battery_override_active,
            manually_locked: locked,
            active_inhibitors,
            expired_leases_pruned,
        }
    }

    /// Most recently evaluated idle stage.
    pub const fn current_stage(&self) -> IdleStage {
        self.current_stage
    }

    /// Total idle ticks evaluated.
    pub const fn ticks_evaluated(&self) -> u64 {
        self.ticks_evaluated
    }

    /// Cumulative ticks where critical battery overrode non-host inhibitors.
    pub const fn critical_battery_overrides(&self) -> u64 {
        self.critical_battery_overrides
    }

    /// Writes a compact JSON status snapshot of the idle engine into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"stage\":\"");
        out.push_str(self.current_stage.as_str());
        out.push_str("\",\"locked\":");
        out.push_str(if self.manually_locked || self.idle_locked {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"active_inhibitors\":");
        push_u64_dec(out, self.inhibitors.active_count() as u64);
        out.push_str(",\"ticks_evaluated\":");
        push_u64_dec(out, self.ticks_evaluated);
        out.push_str(",\"critical_battery_overrides\":");
        push_u64_dec(out, self.critical_battery_overrides);
        out.push_str(",\"total_acquired\":");
        push_u64_dec(out, self.inhibitors.total_acquired());
        out.push_str(",\"total_expired\":");
        push_u64_dec(out, self.inhibitors.total_expired());
        out.push_str(",\"spoofed_scope_denied\":");
        push_u64_dec(out, self.inhibitors.spoofed_scope_denied());
        out.push('}');
    }
}
