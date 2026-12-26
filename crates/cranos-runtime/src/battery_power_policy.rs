//! Laptop battery-health charge threshold governor, AC/DC automatic profile switcher,
//! clamshell-aware lid-action state machine, critical-battery save/shutdown ladder, and
//! CRC32-authenticated `CRNPWR01` configuration codec.
//!
//! Pure `#![no_std]` + `alloc` module with `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::fmt::Write as _;

use crate::block_volume::crc32_ieee;
use crate::wgsl_pipeline::json_escape_into;

/// Fixed binary byte length of an encoded `CRNPWR01` envelope.
pub const BATTERY_POLICY_ENCODED_LEN: usize = 52;

/// Magic bytes identifying a persisted `CRNPWR01` battery and power policy blob.
pub const BATTERY_POLICY_MAGIC: &[u8; 8] = b"CRNPWR01";
/// Binary schema version for `CRNPWR01`.
pub const BATTERY_POLICY_VERSION: u32 = 1;

/// Minimum allowed charge-start percentage for custom health thresholds.
pub const MIN_START_CHARGE_PCT: u8 = 40;
/// Maximum allowed charge-start percentage for custom health thresholds.
pub const MAX_START_CHARGE_PCT: u8 = 95;
/// Minimum allowed charge-stop percentage for custom health thresholds.
pub const MIN_STOP_CHARGE_PCT: u8 = 50;
/// Maximum allowed charge-stop percentage.
pub const MAX_STOP_CHARGE_PCT: u8 = 100;
/// Minimum required hysteresis band (`stop_pct - start_pct`) to prevent charger oscillation.
pub const MIN_CHARGE_HYSTERESIS_PCT: u8 = 5;
/// Default anti-flap debounce duration (in milliseconds) across AC/DC transitions.
pub const DEFAULT_AC_DEBOUNCE_MS: u64 = 1_500;
/// Default low-battery warning threshold (%).
pub const DEFAULT_WARN_PCT: u8 = 15;
/// Default emergency snapshot/file flush threshold (%).
pub const DEFAULT_FLUSH_SNAPSHOTS_PCT: u8 = 6;
/// Default emergency suspend/power-off threshold (%).
pub const DEFAULT_EMERGENCY_ACTION_PCT: u8 = 3;

/// External power source state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PowerSource {
    OnBattery = 0,
    AcPlugged = 1,
}

impl PowerSource {
    /// Returns `"ac"` or `"battery"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnBattery => "battery",
            Self::AcPlugged => "ac",
        }
    }

    /// Converts an ACPI AC-plugged boolean into [`PowerSource`].
    pub const fn from_plugged(plugged: bool) -> Self {
        if plugged {
            Self::AcPlugged
        } else {
            Self::OnBattery
        }
    }
}

/// Validated `(start_pct, stop_pct)` battery charge threshold pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChargeThresholds {
    pub start_pct: u8,
    pub stop_pct: u8,
}

impl ChargeThresholds {
    /// Validates threshold range (`40..=95` start, `50..=100` stop) and `>= 5%` hysteresis.
    pub const fn new(start_pct: u8, stop_pct: u8) -> Result<Self, BatteryPolicyError> {
        let pair = Self {
            start_pct,
            stop_pct,
        };
        match pair.validate() {
            Ok(()) => Ok(pair),
            Err(err) => Err(err),
        }
    }

    /// Checks range bounds and hysteresis separation.
    pub const fn validate(&self) -> Result<(), BatteryPolicyError> {
        if self.start_pct < MIN_START_CHARGE_PCT || self.start_pct > MAX_START_CHARGE_PCT {
            return Err(BatteryPolicyError::InvalidChargeThresholds);
        }
        if self.stop_pct < MIN_STOP_CHARGE_PCT || self.stop_pct > MAX_STOP_CHARGE_PCT {
            return Err(BatteryPolicyError::InvalidChargeThresholds);
        }
        if self.stop_pct < self.start_pct + MIN_CHARGE_HYSTERESIS_PCT {
            return Err(BatteryPolicyError::InvalidChargeThresholds);
        }
        Ok(())
    }
}

/// Battery longevity charge ceiling profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChargeProfile {
    /// Charges between `95%` and `100%` for maximum unplugged runtime.
    FullCapacity,
    /// Charges between `75%` and `80%` for daily mixed mobility and longevity.
    BalancedHealth,
    /// Charges between `55%` and `60%` for stationary AC-connected desk operation.
    StationaryDesk,
    /// Custom user-configured threshold pair passing hysteresis validation.
    Custom(ChargeThresholds),
    /// Transient one-shot charge to `100%` that auto-reverts on unplug or completion.
    BoostOnceToFull,
}

impl ChargeProfile {
    /// Returns the static canonical profile name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FullCapacity => "full_capacity",
            Self::BalancedHealth => "balanced_health",
            Self::StationaryDesk => "stationary_desk",
            Self::Custom(_) => "custom",
            Self::BoostOnceToFull => "boost_once_to_full",
        }
    }

    /// Resolves effective `(start_pct, stop_pct)` thresholds for this profile.
    pub const fn thresholds(self) -> ChargeThresholds {
        match self {
            Self::FullCapacity | Self::BoostOnceToFull => ChargeThresholds {
                start_pct: 95,
                stop_pct: 100,
            },
            Self::BalancedHealth => ChargeThresholds {
                start_pct: 75,
                stop_pct: 80,
            },
            Self::StationaryDesk => ChargeThresholds {
                start_pct: 55,
                stop_pct: 60,
            },
            Self::Custom(pair) => pair,
        }
    }

    /// Validates persisted profile rules (custom bounds checked; transient boost is disallowed).
    pub const fn validate_persistent(self) -> Result<(), BatteryPolicyError> {
        match self {
            Self::FullCapacity | Self::BalancedHealth | Self::StationaryDesk => Ok(()),
            Self::Custom(pair) => pair.validate(),
            Self::BoostOnceToFull => Err(BatteryPolicyError::BoostCannotBePersisted),
        }
    }
}

/// Hardware charger actuator directive emitted by [`ChargeGovernor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChargeAction {
    DischargingOnBattery,
    ChargeToLimit,
    HoldHysteresisInhibit,
    InhibitAtCeiling,
}

impl ChargeAction {
    /// Machine-readable charger action string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DischargingOnBattery => "discharging_on_battery",
            Self::ChargeToLimit => "charge_to_limit",
            Self::HoldHysteresisInhibit => "hold_hysteresis_inhibit",
            Self::InhibitAtCeiling => "inhibit_at_ceiling",
        }
    }
}

/// Output of evaluating the battery health charge-threshold governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChargeControlDecision {
    pub active_profile: ChargeProfile,
    pub thresholds: ChargeThresholds,
    pub charge_enabled: bool,
    pub action: ChargeAction,
    pub boost_active: bool,
    pub reverted_from_boost: bool,
}

/// Stateful hysteresis governor enforcing charge ceilings and single-cycle `BoostOnceToFull`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChargeGovernor {
    base_profile: ChargeProfile,
    boost_once_active: bool,
    is_charging: bool,
}

impl ChargeGovernor {
    /// Creates a new governor initialized with a persistent base [`ChargeProfile`].
    pub const fn new(base_profile: ChargeProfile) -> Result<Self, BatteryPolicyError> {
        match base_profile.validate_persistent() {
            Ok(()) => Ok(Self {
                base_profile,
                boost_once_active: false,
                is_charging: false,
            }),
            Err(err) => Err(err),
        }
    }

    /// Updates the configured base health profile while keeping valid hysteresis invariants.
    pub fn set_base_profile(&mut self, profile: ChargeProfile) -> Result<(), BatteryPolicyError> {
        profile.validate_persistent()?;
        self.base_profile = profile;
        Ok(())
    }

    /// Returns the persistent base profile (`BalancedHealth`, `StationaryDesk`, etc.).
    pub const fn base_profile(&self) -> ChargeProfile {
        self.base_profile
    }

    /// Returns the active profile (`BoostOnceToFull` while one-shot boost is engaged).
    pub const fn active_profile(&self) -> ChargeProfile {
        if self.boost_once_active {
            ChargeProfile::BoostOnceToFull
        } else {
            self.base_profile
        }
    }

    /// Enables one-shot full charge (`100%`) which automatically reverts on unplug or completion.
    pub fn trigger_boost_once(&mut self) {
        self.boost_once_active = true;
    }

    /// Evaluates charger enable/inhibit decision for current `ac_plugged` and `battery_pct`.
    pub fn evaluate(&mut self, ac_plugged: bool, raw_battery_pct: u8) -> ChargeControlDecision {
        let pct = raw_battery_pct.min(100);
        let mut reverted_from_boost = false;

        if self.boost_once_active {
            if !ac_plugged || pct >= 100 {
                self.boost_once_active = false;
                self.is_charging = false;
                reverted_from_boost = true;
            } else {
                self.is_charging = true;
                return ChargeControlDecision {
                    active_profile: ChargeProfile::BoostOnceToFull,
                    thresholds: ChargeProfile::BoostOnceToFull.thresholds(),
                    charge_enabled: true,
                    action: ChargeAction::ChargeToLimit,
                    boost_active: true,
                    reverted_from_boost: false,
                };
            }
        }

        let thresh = self.base_profile.thresholds();
        if !ac_plugged {
            self.is_charging = false;
            return ChargeControlDecision {
                active_profile: self.base_profile,
                thresholds: thresh,
                charge_enabled: false,
                action: ChargeAction::DischargingOnBattery,
                boost_active: false,
                reverted_from_boost,
            };
        }

        let action = if pct <= thresh.start_pct {
            self.is_charging = true;
            ChargeAction::ChargeToLimit
        } else if pct >= thresh.stop_pct {
            self.is_charging = false;
            ChargeAction::InhibitAtCeiling
        } else if self.is_charging {
            ChargeAction::ChargeToLimit
        } else {
            ChargeAction::HoldHysteresisInhibit
        };

        ChargeControlDecision {
            active_profile: self.base_profile,
            thresholds: thresh,
            charge_enabled: self.is_charging,
            action,
            boost_active: false,
            reverted_from_boost,
        }
    }
}

/// User-selected AC performance preferences saved losslessly across battery transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcPowerPreferences {
    pub refresh_hz: u16,
    pub brightness_pct: u8,
    pub pause_background_jobs: bool,
    pub gpu_power_cap_watts: u16,
    pub llm_power_cap_watts: u16,
}

impl Default for AcPowerPreferences {
    fn default() -> Self {
        Self {
            refresh_hz: 144,
            brightness_pct: 85,
            pause_background_jobs: false,
            gpu_power_cap_watts: 115,
            llm_power_cap_watts: 90,
        }
    }
}

/// Battery-mode adaptation caps and AC/DC anti-flap debounce settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryPowerAdaptationConfig {
    pub battery_refresh_cap_hz: u16,
    pub battery_brightness_clamp_pct: u8,
    pub battery_pause_background_jobs: bool,
    pub battery_gpu_power_cap_watts: u16,
    pub battery_llm_power_cap_watts: u16,
    pub ac_debounce_ms: u64,
}

impl Default for BatteryPowerAdaptationConfig {
    fn default() -> Self {
        Self {
            battery_refresh_cap_hz: 60,
            battery_brightness_clamp_pct: 55,
            battery_pause_background_jobs: true,
            battery_gpu_power_cap_watts: 35,
            battery_llm_power_cap_watts: 25,
            ac_debounce_ms: DEFAULT_AC_DEBOUNCE_MS,
        }
    }
}

impl BatteryPowerAdaptationConfig {
    /// Validates adaptation caps and anti-flap timing invariants.
    pub const fn validate(&self) -> Result<(), BatteryPolicyError> {
        if self.battery_refresh_cap_hz < 30 || self.battery_refresh_cap_hz > 480 {
            return Err(BatteryPolicyError::InvalidAdaptationConfig);
        }
        if self.battery_brightness_clamp_pct < 10 || self.battery_brightness_clamp_pct > 100 {
            return Err(BatteryPolicyError::InvalidAdaptationConfig);
        }
        if self.battery_gpu_power_cap_watts == 0 || self.battery_llm_power_cap_watts == 0 {
            return Err(BatteryPolicyError::InvalidAdaptationConfig);
        }
        if self.ac_debounce_ms > 60_000 {
            return Err(BatteryPolicyError::InvalidAdaptationConfig);
        }
        Ok(())
    }
}

/// Effective system power settings resolved by [`PowerProfileArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemPowerAdaptation {
    pub committed_source: PowerSource,
    pub display_refresh_hz: u16,
    pub brightness_pct: u8,
    pub pause_background_jobs: bool,
    pub gpu_power_cap_watts: u16,
    pub llm_power_cap_watts: u16,
    pub vr_or_high_refresh_override: bool,
    pub restored_saved_ac_prefs: bool,
    pub debounced_pending_transition: bool,
}

/// Stateful AC/DC profile switcher preserving prior AC preferences and debouncing loose plugs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerProfileArbiter {
    config: BatteryPowerAdaptationConfig,
    committed_source: PowerSource,
    saved_ac_prefs: AcPowerPreferences,
    pending_transition: Option<(PowerSource, u64)>,
}

impl PowerProfileArbiter {
    /// Constructs an arbiter starting in `initial_source` with saved `initial_ac_prefs`.
    pub const fn new(
        config: BatteryPowerAdaptationConfig,
        initial_source: PowerSource,
        initial_ac_prefs: AcPowerPreferences,
    ) -> Result<Self, BatteryPolicyError> {
        match config.validate() {
            Ok(()) => Ok(Self {
                config,
                committed_source: initial_source,
                saved_ac_prefs: initial_ac_prefs,
                pending_transition: None,
            }),
            Err(err) => Err(err),
        }
    }

    /// Updates saved AC preferences when plugged on AC without clobbering them during battery use.
    pub fn set_user_ac_prefs(&mut self, prefs: AcPowerPreferences) {
        if self.committed_source == PowerSource::AcPlugged {
            self.saved_ac_prefs = prefs;
        }
    }

    /// Returns the last committed AC preferences awaiting restoration on AC reconnect.
    pub const fn saved_ac_prefs(&self) -> AcPowerPreferences {
        self.saved_ac_prefs
    }

    /// Evaluates debounced power source transitions and emits effective refresh/brightness/GPU/LLM
    /// ceilings while restoring saved AC preferences losslessly when AC reconnects.
    pub fn evaluate(
        &mut self,
        raw_source: PowerSource,
        now_ms: u64,
        vr_or_high_refresh_override: bool,
    ) -> SystemPowerAdaptation {
        let mut restored_saved_ac_prefs = false;
        let mut debounced_pending_transition = false;

        if raw_source == self.committed_source {
            self.pending_transition = None;
        } else {
            match self.pending_transition {
                Some((pending, since_ms)) if pending == raw_source => {
                    if now_ms.saturating_sub(since_ms) >= self.config.ac_debounce_ms {
                        self.committed_source = raw_source;
                        self.pending_transition = None;
                        if raw_source == PowerSource::AcPlugged {
                            restored_saved_ac_prefs = true;
                        }
                    } else {
                        debounced_pending_transition = true;
                    }
                }
                _ => {
                    if self.config.ac_debounce_ms == 0 {
                        self.committed_source = raw_source;
                        self.pending_transition = None;
                        if raw_source == PowerSource::AcPlugged {
                            restored_saved_ac_prefs = true;
                        }
                    } else {
                        self.pending_transition = Some((raw_source, now_ms));
                        debounced_pending_transition = true;
                    }
                }
            }
        }

        match self.committed_source {
            PowerSource::AcPlugged => SystemPowerAdaptation {
                committed_source: PowerSource::AcPlugged,
                display_refresh_hz: self.saved_ac_prefs.refresh_hz,
                brightness_pct: self.saved_ac_prefs.brightness_pct.clamp(10, 100),
                pause_background_jobs: self.saved_ac_prefs.pause_background_jobs,
                gpu_power_cap_watts: self.saved_ac_prefs.gpu_power_cap_watts,
                llm_power_cap_watts: self.saved_ac_prefs.llm_power_cap_watts,
                vr_or_high_refresh_override,
                restored_saved_ac_prefs,
                debounced_pending_transition,
            },
            PowerSource::OnBattery => {
                let refresh_hz = if vr_or_high_refresh_override {
                    self.saved_ac_prefs.refresh_hz
                } else {
                    self.saved_ac_prefs
                        .refresh_hz
                        .min(self.config.battery_refresh_cap_hz)
                };
                SystemPowerAdaptation {
                    committed_source: PowerSource::OnBattery,
                    display_refresh_hz: refresh_hz,
                    brightness_pct: self
                        .saved_ac_prefs
                        .brightness_pct
                        .min(self.config.battery_brightness_clamp_pct)
                        .clamp(10, 100),
                    pause_background_jobs: self.config.battery_pause_background_jobs
                        || self.saved_ac_prefs.pause_background_jobs,
                    gpu_power_cap_watts: self
                        .saved_ac_prefs
                        .gpu_power_cap_watts
                        .min(self.config.battery_gpu_power_cap_watts),
                    llm_power_cap_watts: self
                        .saved_ac_prefs
                        .llm_power_cap_watts
                        .min(self.config.battery_llm_power_cap_watts),
                    vr_or_high_refresh_override,
                    restored_saved_ac_prefs: false,
                    debounced_pending_transition,
                }
            }
        }
    }
}

/// System response executed when a laptop lid closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LidAction {
    SuspendS3 = 0,
    LockAndBlankInternal = 1,
    ClamshellKeepAwake = 2,
    PowerOff = 3,
    Ignore = 4,
}

impl LidAction {
    /// Human-readable canonical action name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SuspendS3 => "suspend_s3",
            Self::LockAndBlankInternal => "lock_and_blank_internal",
            Self::ClamshellKeepAwake => "clamshell_keep_awake",
            Self::PowerOff => "power_off",
            Self::Ignore => "ignore",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SuspendS3),
            1 => Some(Self::LockAndBlankInternal),
            2 => Some(Self::ClamshellKeepAwake),
            3 => Some(Self::PowerOff),
            4 => Some(Self::Ignore),
            _ => None,
        }
    }
}

/// Independent lid-close actions across battery, AC internal-only, and AC external-display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LidClosePolicy {
    pub on_battery: LidAction,
    pub on_ac_no_external_display: LidAction,
    pub on_ac_with_external_display: LidAction,
    /// Mandatory fail-safe action triggered if an external display unplugs while clamshell is active.
    pub external_unplug_fallback: LidAction,
}

impl Default for LidClosePolicy {
    fn default() -> Self {
        Self {
            on_battery: LidAction::SuspendS3,
            on_ac_no_external_display: LidAction::LockAndBlankInternal,
            on_ac_with_external_display: LidAction::ClamshellKeepAwake,
            external_unplug_fallback: LidAction::SuspendS3,
        }
    }
}

impl LidClosePolicy {
    /// Rejects unsafe configurations (clamshell keep-awake without an external display or unsafe
    /// unplug fallback that could leave a closed laptop hot in a bag).
    pub const fn validate(&self) -> Result<(), BatteryPolicyError> {
        if matches!(self.on_battery, LidAction::ClamshellKeepAwake) {
            return Err(BatteryPolicyError::UnsafeLidPolicy);
        }
        if matches!(
            self.on_ac_no_external_display,
            LidAction::ClamshellKeepAwake
        ) {
            return Err(BatteryPolicyError::UnsafeLidPolicy);
        }
        if !matches!(
            self.external_unplug_fallback,
            LidAction::SuspendS3 | LidAction::LockAndBlankInternal | LidAction::PowerOff
        ) {
            return Err(BatteryPolicyError::UnsafeLidPolicy);
        }
        Ok(())
    }
}

/// Evaluated decision returned by [`LidCloseStateMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LidCloseDecision {
    pub lid_closed: bool,
    pub external_display_connected: bool,
    pub action: LidAction,
    pub internal_panel_blanked: bool,
    pub clamshell_active: bool,
    pub triggered_safety_unplug_suspend: bool,
}

/// Stateful clamshell monitor catching surprise external-display unplugs while the lid stays shut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LidCloseStateMachine {
    was_in_clamshell_keep_awake: bool,
}

impl LidCloseStateMachine {
    /// Creates an idle lid state machine with the lid assumed open.
    pub const fn new() -> Self {
        Self {
            was_in_clamshell_keep_awake: false,
        }
    }

    /// Evaluates current lid/AC/external-display state against `policy`.
    pub fn evaluate(
        &mut self,
        lid_closed: bool,
        source: PowerSource,
        external_display_connected: bool,
        policy: &LidClosePolicy,
    ) -> LidCloseDecision {
        if !lid_closed {
            self.was_in_clamshell_keep_awake = false;
            return LidCloseDecision {
                lid_closed: false,
                external_display_connected,
                action: LidAction::Ignore,
                internal_panel_blanked: false,
                clamshell_active: false,
                triggered_safety_unplug_suspend: false,
            };
        }

        if self.was_in_clamshell_keep_awake && !external_display_connected {
            self.was_in_clamshell_keep_awake = false;
            return LidCloseDecision {
                lid_closed: true,
                external_display_connected: false,
                action: policy.external_unplug_fallback,
                internal_panel_blanked: true,
                clamshell_active: false,
                triggered_safety_unplug_suspend: true,
            };
        }

        let action = match (source, external_display_connected) {
            (PowerSource::OnBattery, _) => policy.on_battery,
            (PowerSource::AcPlugged, false) => policy.on_ac_no_external_display,
            (PowerSource::AcPlugged, true) => policy.on_ac_with_external_display,
        };

        let clamshell_active =
            action == LidAction::ClamshellKeepAwake && external_display_connected;
        self.was_in_clamshell_keep_awake = clamshell_active;
        let internal_panel_blanked = action != LidAction::Ignore;

        LidCloseDecision {
            lid_closed: true,
            external_display_connected,
            action,
            internal_panel_blanked,
            clamshell_active,
            triggered_safety_unplug_suspend: false,
        }
    }
}

/// Terminal hardware transition used when battery reaches [`CriticalBatteryThresholds::emergency_action_pct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EmergencyShutdownMode {
    SuspendS3 = 0,
    PowerOff = 1,
}

impl EmergencyShutdownMode {
    /// Machine-readable shutdown mode tag.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SuspendS3 => "suspend_s3",
            Self::PowerOff => "power_off",
        }
    }

    const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::SuspendS3),
            1 => Some(Self::PowerOff),
            _ => None,
        }
    }
}

/// Monotonic critical low-battery severity stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum BatteryCriticalStage {
    Nominal = 0,
    LowWarning = 1,
    FlushSnapshots = 2,
    EmergencyShutdown = 3,
}

impl BatteryCriticalStage {
    /// Human-readable stage label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::LowWarning => "low_warning",
            Self::FlushSnapshots => "flush_snapshots",
            Self::EmergencyShutdown => "emergency_shutdown",
        }
    }
}

/// Mandatory system directive emitted by [`BatteryCriticalMonitor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CriticalBatteryAction {
    None,
    RescueAbortedOnAc,
    ShowLowBatteryWarning,
    FlushAllContainersAndFiles,
    EmergencySuspendOrPowerOff(EmergencyShutdownMode),
}

/// Threshold configuration governing the `15% -> 6% -> 3%` critical save/shutdown ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CriticalBatteryThresholds {
    pub warn_pct: u8,
    pub flush_snapshots_pct: u8,
    pub emergency_action_pct: u8,
    pub recovery_hysteresis_pct: u8,
}

impl Default for CriticalBatteryThresholds {
    fn default() -> Self {
        Self {
            warn_pct: DEFAULT_WARN_PCT,
            flush_snapshots_pct: DEFAULT_FLUSH_SNAPSHOTS_PCT,
            emergency_action_pct: DEFAULT_EMERGENCY_ACTION_PCT,
            recovery_hysteresis_pct: 2,
        }
    }
}

impl CriticalBatteryThresholds {
    /// Enforces strictly monotonic non-overlapping thresholds (`1 <= emergency < flush < warn <= 50`).
    pub const fn validate(&self) -> Result<(), BatteryPolicyError> {
        if self.emergency_action_pct == 0
            || self.emergency_action_pct >= self.flush_snapshots_pct
            || self.flush_snapshots_pct >= self.warn_pct
            || self.warn_pct > 50
            || self.recovery_hysteresis_pct == 0
            || self.warn_pct + self.recovery_hysteresis_pct > 80
        {
            return Err(BatteryPolicyError::InvalidCriticalThresholds);
        }
        Ok(())
    }
}

/// Stateful monitor guaranteeing `FlushAllContainersAndFiles` precedes emergency shutdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryCriticalMonitor {
    thresholds: CriticalBatteryThresholds,
    mode: EmergencyShutdownMode,
    stage: BatteryCriticalStage,
    flush_completed: bool,
}

impl BatteryCriticalMonitor {
    /// Creates a nominal monitor with validated critical thresholds and emergency mode.
    pub const fn new(
        thresholds: CriticalBatteryThresholds,
        mode: EmergencyShutdownMode,
    ) -> Result<Self, BatteryPolicyError> {
        match thresholds.validate() {
            Ok(()) => Ok(Self {
                thresholds,
                mode,
                stage: BatteryCriticalStage::Nominal,
                flush_completed: false,
            }),
            Err(err) => Err(err),
        }
    }

    /// Returns current stage.
    pub const fn stage(&self) -> BatteryCriticalStage {
        self.stage
    }

    /// Acknowledges that snapshots, home volumes, and unsaved files finished flushing to disk.
    pub fn confirm_flush_complete(&mut self) {
        self.flush_completed = true;
    }

    /// Evaluates current power source and battery percentage, emitting rescue-abort on AC or
    /// strictly ordered flush-before-shutdown actions on discharge.
    pub fn evaluate(&mut self, ac_plugged: bool, raw_battery_pct: u8) -> CriticalBatteryAction {
        let pct = raw_battery_pct.min(100);
        if ac_plugged {
            let aborted = self.stage != BatteryCriticalStage::Nominal;
            self.stage = BatteryCriticalStage::Nominal;
            self.flush_completed = false;
            return if aborted {
                CriticalBatteryAction::RescueAbortedOnAc
            } else {
                CriticalBatteryAction::None
            };
        }

        // Unconditional safety barrier: never enter EmergencyShutdown without first emitting flush!
        if pct <= self.thresholds.emergency_action_pct {
            if !self.flush_completed {
                if self.stage < BatteryCriticalStage::FlushSnapshots {
                    self.stage = BatteryCriticalStage::FlushSnapshots;
                }
                return CriticalBatteryAction::FlushAllContainersAndFiles;
            }
            self.stage = BatteryCriticalStage::EmergencyShutdown;
            return CriticalBatteryAction::EmergencySuspendOrPowerOff(self.mode);
        }

        if pct <= self.thresholds.flush_snapshots_pct {
            self.stage = BatteryCriticalStage::FlushSnapshots;
            return CriticalBatteryAction::FlushAllContainersAndFiles;
        }

        if pct <= self.thresholds.warn_pct {
            if self.stage <= BatteryCriticalStage::LowWarning {
                self.stage = BatteryCriticalStage::LowWarning;
            }
            return CriticalBatteryAction::ShowLowBatteryWarning;
        }

        // Hysteresis clearance only once reading rises cleanly past warn + recovery_hysteresis_pct.
        if pct
            >= self
                .thresholds
                .warn_pct
                .saturating_add(self.thresholds.recovery_hysteresis_pct)
        {
            self.stage = BatteryCriticalStage::Nominal;
            self.flush_completed = false;
            return CriticalBatteryAction::None;
        }
        match self.stage {
            BatteryCriticalStage::Nominal => CriticalBatteryAction::None,
            BatteryCriticalStage::LowWarning
            | BatteryCriticalStage::FlushSnapshots
            | BatteryCriticalStage::EmergencyShutdown => {
                CriticalBatteryAction::ShowLowBatteryWarning
            }
        }
    }
}

/// Fail-closed validation or `CRNPWR01` codec error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatteryPolicyError {
    InvalidChargeThresholds,
    BoostCannotBePersisted,
    InvalidAdaptationConfig,
    UnsafeLidPolicy,
    InvalidCriticalThresholds,
    Truncated,
    BadMagic,
    UnsupportedVersion(u32),
    CorruptCrc,
    MalformedField(&'static str),
    TrailingBytes,
}

impl fmt::Display for BatteryPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidChargeThresholds => f.write_str(
                "invalid charge thresholds (require 40..=95 start, 50..=100 stop, >= 5% hysteresis)",
            ),
            Self::BoostCannotBePersisted => {
                f.write_str("one-shot BoostOnceToFull cannot be persisted as base health profile")
            }
            Self::InvalidAdaptationConfig => f.write_str("invalid AC/DC adaptation parameters"),
            Self::UnsafeLidPolicy => {
                f.write_str("unsafe lid-close policy (clamshell requires external display and valid unplug fallback)")
            }
            Self::InvalidCriticalThresholds => {
                f.write_str("invalid critical battery thresholds (require 1 <= emergency < flush < warn <= 50)")
            }
            Self::Truncated => f.write_str("CRNPWR01 blob truncated"),
            Self::BadMagic => f.write_str("CRNPWR01 magic mismatch"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported CRNPWR01 version {v}"),
            Self::CorruptCrc => f.write_str("CRNPWR01 CRC32 mismatch"),
            Self::MalformedField(msg) => write!(f, "malformed CRNPWR01 field: {msg}"),
            Self::TrailingBytes => f.write_str("trailing bytes in CRNPWR01 payload"),
        }
    }
}

/// Complete persistent battery health, AC/DC adaptation, lid, and critical-battery configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatteryPowerPolicyConfig {
    pub generation: u64,
    pub charge_profile: ChargeProfile,
    pub adaptation: BatteryPowerAdaptationConfig,
    pub lid_policy: LidClosePolicy,
    pub critical_thresholds: CriticalBatteryThresholds,
    pub emergency_mode: EmergencyShutdownMode,
}

impl Default for BatteryPowerPolicyConfig {
    fn default() -> Self {
        Self {
            generation: 0,
            charge_profile: ChargeProfile::BalancedHealth,
            adaptation: BatteryPowerAdaptationConfig::default(),
            lid_policy: LidClosePolicy::default(),
            critical_thresholds: CriticalBatteryThresholds::default(),
            emergency_mode: EmergencyShutdownMode::SuspendS3,
        }
    }
}

impl BatteryPowerPolicyConfig {
    /// Validates every subsystem invariant in this policy bundle.
    pub const fn validate(&self) -> Result<(), BatteryPolicyError> {
        if let Err(err) = self.charge_profile.validate_persistent() {
            return Err(err);
        }
        if let Err(err) = self.adaptation.validate() {
            return Err(err);
        }
        if let Err(err) = self.lid_policy.validate() {
            return Err(err);
        }
        self.critical_thresholds.validate()
    }

    /// Encodes into a fixed 52-byte CRC32-authenticated `CRNPWR01` stack array (`0` heap allocations).
    pub fn encode_array(&self) -> Result<[u8; BATTERY_POLICY_ENCODED_LEN], BatteryPolicyError> {
        self.validate()?;
        let mut out = [0u8; BATTERY_POLICY_ENCODED_LEN];
        out[0..8].copy_from_slice(BATTERY_POLICY_MAGIC);
        out[8..12].copy_from_slice(&BATTERY_POLICY_VERSION.to_le_bytes());
        out[12..20].copy_from_slice(&self.generation.to_le_bytes());

        let (profile_tag, thresholds) = match self.charge_profile {
            ChargeProfile::FullCapacity => (0u8, self.charge_profile.thresholds()),
            ChargeProfile::BalancedHealth => (1u8, self.charge_profile.thresholds()),
            ChargeProfile::StationaryDesk => (2u8, self.charge_profile.thresholds()),
            ChargeProfile::Custom(pair) => (3u8, pair),
            ChargeProfile::BoostOnceToFull => {
                return Err(BatteryPolicyError::BoostCannotBePersisted);
            }
        };
        out[20] = profile_tag;
        out[21] = thresholds.start_pct;
        out[22] = thresholds.stop_pct;

        out[23..25].copy_from_slice(&self.adaptation.battery_refresh_cap_hz.to_le_bytes());
        out[25] = self.adaptation.battery_brightness_clamp_pct;
        out[26] = u8::from(self.adaptation.battery_pause_background_jobs);
        out[27..29].copy_from_slice(&self.adaptation.battery_gpu_power_cap_watts.to_le_bytes());
        out[29..31].copy_from_slice(&self.adaptation.battery_llm_power_cap_watts.to_le_bytes());
        out[31..39].copy_from_slice(&self.adaptation.ac_debounce_ms.to_le_bytes());

        out[39] = self.lid_policy.on_battery as u8;
        out[40] = self.lid_policy.on_ac_no_external_display as u8;
        out[41] = self.lid_policy.on_ac_with_external_display as u8;
        out[42] = self.lid_policy.external_unplug_fallback as u8;

        out[43] = self.critical_thresholds.warn_pct;
        out[44] = self.critical_thresholds.flush_snapshots_pct;
        out[45] = self.critical_thresholds.emergency_action_pct;
        out[46] = self.critical_thresholds.recovery_hysteresis_pct;
        out[47] = self.emergency_mode as u8;

        let crc = crc32_ieee(&out[..48]);
        out[48..52].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Encodes into caller-owned `out` (`out.clear()` first) with `0` steady-state allocations.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), BatteryPolicyError> {
        let encoded = self.encode_array()?;
        out.clear();
        out.extend_from_slice(&encoded);
        Ok(())
    }

    /// Encodes into a CRC32-authenticated `CRNPWR01` binary envelope.
    pub fn encode(&self) -> Result<Vec<u8>, BatteryPolicyError> {
        Ok(self.encode_array()?.to_vec())
    }

    /// Strictly decodes and authenticates a `CRNPWR01` binary envelope.
    pub fn decode(raw: &[u8]) -> Result<Self, BatteryPolicyError> {
        const EXPECTED_LEN: usize = 8 + 4 + 8 + 3 + 16 + 4 + 5 + 4;
        if raw.len() < EXPECTED_LEN {
            return Err(BatteryPolicyError::Truncated);
        }
        if raw.len() > EXPECTED_LEN {
            let body_check = &raw[..raw.len() - 4];
            let crc_check = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
            if crc32_ieee(body_check) != crc_check {
                return Err(BatteryPolicyError::CorruptCrc);
            }
            return Err(BatteryPolicyError::TrailingBytes);
        }
        let body = &raw[..raw.len() - 4];
        let expected_crc = u32::from_le_bytes(raw[raw.len() - 4..].try_into().unwrap());
        if crc32_ieee(body) != expected_crc {
            return Err(BatteryPolicyError::CorruptCrc);
        }
        let mut cur = PolicyCursor::new(body);
        if cur.take(8)? != BATTERY_POLICY_MAGIC {
            return Err(BatteryPolicyError::BadMagic);
        }
        let ver = cur.u32()?;
        if ver != BATTERY_POLICY_VERSION {
            return Err(BatteryPolicyError::UnsupportedVersion(ver));
        }
        let generation = cur.u64()?;
        let profile_tag = cur.u8()?;
        let start_pct = cur.u8()?;
        let stop_pct = cur.u8()?;
        let charge_profile = match profile_tag {
            0 => ChargeProfile::FullCapacity,
            1 => ChargeProfile::BalancedHealth,
            2 => ChargeProfile::StationaryDesk,
            3 => ChargeProfile::Custom(ChargeThresholds::new(start_pct, stop_pct)?),
            _ => return Err(BatteryPolicyError::MalformedField("unknown charge_profile")),
        };

        let adaptation = BatteryPowerAdaptationConfig {
            battery_refresh_cap_hz: cur.u16()?,
            battery_brightness_clamp_pct: cur.u8()?,
            battery_pause_background_jobs: cur.bool()?,
            battery_gpu_power_cap_watts: cur.u16()?,
            battery_llm_power_cap_watts: cur.u16()?,
            ac_debounce_ms: cur.u64()?,
        };

        let lid_policy = LidClosePolicy {
            on_battery: LidAction::from_u8(cur.u8()?)
                .ok_or(BatteryPolicyError::MalformedField("lid on_battery"))?,
            on_ac_no_external_display: LidAction::from_u8(cur.u8()?).ok_or(
                BatteryPolicyError::MalformedField("lid on_ac_no_external_display"),
            )?,
            on_ac_with_external_display: LidAction::from_u8(cur.u8()?).ok_or(
                BatteryPolicyError::MalformedField("lid on_ac_with_external_display"),
            )?,
            external_unplug_fallback: LidAction::from_u8(cur.u8()?).ok_or(
                BatteryPolicyError::MalformedField("lid external_unplug_fallback"),
            )?,
        };

        let critical_thresholds = CriticalBatteryThresholds {
            warn_pct: cur.u8()?,
            flush_snapshots_pct: cur.u8()?,
            emergency_action_pct: cur.u8()?,
            recovery_hysteresis_pct: cur.u8()?,
        };
        let emergency_mode = EmergencyShutdownMode::from_u8(cur.u8()?)
            .ok_or(BatteryPolicyError::MalformedField("emergency_mode"))?;

        let cfg = Self {
            generation,
            charge_profile,
            adaptation,
            lid_policy,
            critical_thresholds,
            emergency_mode,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Decodes `raw`, falling back fail-closed to safe defaults while returning the rejection error.
    pub fn decode_or_default(raw: &[u8]) -> (Self, Option<BatteryPolicyError>) {
        match Self::decode(raw) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

struct PolicyCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> PolicyCursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BatteryPolicyError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(BatteryPolicyError::Truncated)?;
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, BatteryPolicyError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, BatteryPolicyError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(BatteryPolicyError::MalformedField("bool")),
        }
    }

    fn u16(&mut self) -> Result<u16, BatteryPolicyError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, BatteryPolicyError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, BatteryPolicyError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Built-in deterministic self-test result returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatteryPowerSelftestReport {
    pub passed: bool,
    pub charge_hysteresis_verified: bool,
    pub boost_once_revert_verified: bool,
    pub ac_dc_adaptation_verified: bool,
    pub clamshell_unplug_suspend_verified: bool,
    pub critical_flush_ladder_verified: bool,
    pub codec_crc_verified: bool,
    pub detail: String,
}

impl BatteryPowerSelftestReport {
    /// Serializes this self-test report into caller-owned `out` (`out.clear()` first) with `0`
    /// heap allocations when `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"ok\":{},\"passed\":{},\"charge_hysteresis_verified\":{},\"boost_once_revert_verified\":{},\"ac_dc_adaptation_verified\":{},\"clamshell_unplug_suspend_verified\":{},\"critical_flush_ladder_verified\":{},\"codec_crc_verified\":{},\"detail\":\"",
            self.passed,
            self.passed,
            self.charge_hysteresis_verified,
            self.boost_once_revert_verified,
            self.ac_dc_adaptation_verified,
            self.clamshell_unplug_suspend_verified,
            self.critical_flush_ladder_verified,
            self.codec_crc_verified,
        );
        json_escape_into(&self.detail, out);
        out.push_str("\"}");
    }

    /// Serializes this self-test report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256 + self.detail.len());
        self.write_json_into(&mut out);
        out
    }
}

/// Executes deterministic in-memory verification of charge thresholds, `BoostOnceToFull`,
/// AC/DC adaptation & debounce, clamshell + surprise external unplug safety, critical flush
/// before shutdown, and `CRNPWR01` CRC32 tampering detection.
pub fn run_selftest() -> BatteryPowerSelftestReport {
    let charge_hysteresis_verified = match ChargeGovernor::new(ChargeProfile::StationaryDesk) {
        Ok(mut gov) => {
            let c0 = gov.evaluate(true, 55);
            let c1 = gov.evaluate(true, 58);
            let c2 = gov.evaluate(true, 60);
            let c3 = gov.evaluate(true, 57);
            let c4 = gov.evaluate(true, 55);
            c0.charge_enabled
                && c1.charge_enabled
                && !c2.charge_enabled
                && !c3.charge_enabled
                && c4.charge_enabled
                && ChargeThresholds::new(78, 80).is_err()
        }
        Err(_) => false,
    };

    let boost_once_revert_verified = match ChargeGovernor::new(ChargeProfile::BalancedHealth) {
        Ok(mut gov) => {
            gov.trigger_boost_once();
            let b0 = gov.evaluate(true, 96);
            let b1 = gov.evaluate(true, 100);
            b0.charge_enabled
                && b0.boost_active
                && !b1.charge_enabled
                && !b1.boost_active
                && b1.reverted_from_boost
                && gov.active_profile() == ChargeProfile::BalancedHealth
        }
        Err(_) => false,
    };

    let ac_dc_adaptation_verified = match PowerProfileArbiter::new(
        BatteryPowerAdaptationConfig::default(),
        PowerSource::AcPlugged,
        AcPowerPreferences::default(),
    ) {
        Ok(mut arb) => {
            let flap = arb.evaluate(PowerSource::OnBattery, 100, false);
            let bat = arb.evaluate(PowerSource::OnBattery, 1_700, false);
            let _ = arb.evaluate(PowerSource::AcPlugged, 4_000, false);
            let ac_back = arb.evaluate(PowerSource::AcPlugged, 5_600, false);
            flap.committed_source == PowerSource::AcPlugged
                && flap.debounced_pending_transition
                && bat.committed_source == PowerSource::OnBattery
                && bat.display_refresh_hz == 60
                && bat.pause_background_jobs
                && ac_back.committed_source == PowerSource::AcPlugged
                && ac_back.display_refresh_hz == 144
                && ac_back.restored_saved_ac_prefs
        }
        Err(_) => false,
    };

    let clamshell_policy = LidClosePolicy::default();
    let mut lid = LidCloseStateMachine::new();
    let clamshell = lid.evaluate(true, PowerSource::AcPlugged, true, &clamshell_policy);
    let unplugged = lid.evaluate(true, PowerSource::AcPlugged, false, &clamshell_policy);
    let clamshell_unplug_suspend_verified = clamshell.clamshell_active
        && clamshell.action == LidAction::ClamshellKeepAwake
        && unplugged.triggered_safety_unplug_suspend
        && unplugged.action == LidAction::SuspendS3;

    let critical_flush_ladder_verified = match BatteryCriticalMonitor::new(
        CriticalBatteryThresholds::default(),
        EmergencyShutdownMode::SuspendS3,
    ) {
        Ok(mut mon) => {
            let w = mon.evaluate(false, 15);
            let f = mon.evaluate(false, 2); // Direct drop below emergency must flush first!
            mon.confirm_flush_complete();
            let e = mon.evaluate(false, 2);
            let rescue = mon.evaluate(true, 2);
            w == CriticalBatteryAction::ShowLowBatteryWarning
                && f == CriticalBatteryAction::FlushAllContainersAndFiles
                && e == CriticalBatteryAction::EmergencySuspendOrPowerOff(
                    EmergencyShutdownMode::SuspendS3,
                )
                && rescue == CriticalBatteryAction::RescueAbortedOnAc
        }
        Err(_) => false,
    };

    let cfg = BatteryPowerPolicyConfig {
        generation: 7,
        charge_profile: ChargeProfile::StationaryDesk,
        ..BatteryPowerPolicyConfig::default()
    };
    let codec_crc_verified = match cfg.encode() {
        Ok(bytes) => {
            let mut tampered = bytes.clone();
            tampered[15] ^= 0x40;
            let (fallback, err) = BatteryPowerPolicyConfig::decode_or_default(&tampered);
            BatteryPowerPolicyConfig::decode(&bytes) == Ok(cfg)
                && err == Some(BatteryPolicyError::CorruptCrc)
                && fallback == BatteryPowerPolicyConfig::default()
        }
        Err(_) => false,
    };

    let passed = charge_hysteresis_verified
        && boost_once_revert_verified
        && ac_dc_adaptation_verified
        && clamshell_unplug_suspend_verified
        && critical_flush_ladder_verified
        && codec_crc_verified;

    BatteryPowerSelftestReport {
        passed,
        charge_hysteresis_verified,
        boost_once_revert_verified,
        ac_dc_adaptation_verified,
        clamshell_unplug_suspend_verified,
        critical_flush_ladder_verified,
        codec_crc_verified,
        detail: if passed {
            String::from(
                "charge thresholds, AC/DC debounce, clamshell unplug guard, critical flush & CRNPWR01 verified",
            )
        } else {
            String::from("battery power policy selftest failure")
        },
    }
}
