use core::fmt::{Display, Formatter};

/// Maximum idle stage timeout allowed (`24 hours` = `86_400 s`).
pub const MAX_TIMER_SECS: u32 = 86_400;
/// Default critical low-battery threshold (`5%`) overriding app wake inhibitors cleanly.
pub const DEFAULT_CRITICAL_BATTERY_OVERRIDE_PCT: u8 = 5;

/// Errors raised by idle timer ordering, inhibitor leases, and `CRNIDL01` policy validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleError {
    /// Non-zero stage timeout ordering was inverted or exceeded `MAX_TIMER_SECS`.
    InvalidTimers(&'static str),
    /// Inhibitor TTL was `0` or exceeded configured `max_inhibitor_ttl_secs`.
    InvalidTtl(u32),
    /// Configured `max_inhibitor_ttl_secs` exceeded `[60, 3_600]`.
    InvalidMaxTtl(u32),
    /// Critical battery override threshold fell outside `1..=25`.
    InvalidBatteryThreshold(u8),
    /// Untrusted domain attempted to acquire `KeepVrAndDisplayAwake` or a disallowed display inhibit.
    PrivilegedInhibitorScopeDenied,
    /// Caller attempted to acquire, renew, release, or reclaim another holder's lease.
    UnauthorizedLeaseControl,
    /// Referenced inhibitor lease ID does not exist or already expired.
    UnknownLease(u64),
    /// Fixed 32-lease table reached capacity (`MAX_INHIBITOR_LEASES`).
    InhibitorTableFull,
    /// Binary `CRNIDL01` policy blob failed magic, version, length, padding, or CRC32 validation.
    CorruptLedger(&'static str),
}

impl Display for IdleError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidTimers(msg) | Self::CorruptLedger(msg) => write!(f, "{msg}"),
            Self::InvalidTtl(s) => write!(f, "invalid inhibitor TTL {s}s"),
            Self::InvalidMaxTtl(s) => write!(f, "max_inhibitor_ttl_secs {s} outside 60..=3600"),
            Self::InvalidBatteryThreshold(pct) => {
                write!(f, "critical_battery_override_pct {pct} outside 1..=25")
            }
            Self::PrivilegedInhibitorScopeDenied => {
                write!(f, "privileged wake-inhibitor scope denied for caller")
            }
            Self::UnauthorizedLeaseControl => {
                write!(f, "unauthorized wake-inhibitor lease operation")
            }
            Self::UnknownLease(id) => write!(f, "unknown inhibitor lease {id}"),
            Self::InhibitorTableFull => write!(f, "wake-inhibitor registry full"),
        }
    }
}

/// Active power supply state selecting AC vs Battery idle timeout ladders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PowerSource {
    /// Connected to AC mains / USB-PD wall adapter.
    #[default]
    OnAcPower = 0,
    /// Running on internal laptop battery.
    OnBattery = 1,
}

impl PowerSource {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnAcPower => "on_ac_power",
            Self::OnBattery => "on_battery",
        }
    }
}

/// Current stage of the desktop session idle state machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum IdleStage {
    /// User active or display wake-inhibited.
    #[default]
    Active = 0,
    /// Backlight dimmed prior to blanking.
    Dimmed = 1,
    /// Panel turned off cleanly (`0%` DPMS blank).
    DisplayBlanked = 2,
    /// Session locked requiring user credentials; user input cannot bypass this stage.
    Locked = 3,
    /// System S3 suspend threshold reached without active suspend inhibitor.
    SuspendPending = 4,
}

impl IdleStage {
    /// Stable lowercase stage label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Dimmed => "dimmed",
            Self::DisplayBlanked => "display_blanked",
            Self::Locked => "locked",
            Self::SuspendPending => "suspend_pending",
        }
    }
}

/// Staged timeout ladder in seconds (`0` disables that stage cleanly).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdleTimers {
    /// Seconds of inactivity before dimming display (`0` = disabled).
    pub dim_secs: u32,
    /// Seconds of inactivity before blanking display (`0` = disabled).
    pub blank_secs: u32,
    /// Additional seconds after `blank_secs` before auto-locking session (`0` = idle-lock disabled).
    pub lock_after_blank_secs: u32,
    /// Total seconds of inactivity before requesting S3 suspend (`0` = disabled).
    pub suspend_secs: u32,
}

impl IdleTimers {
    /// Default conservative timeouts when plugged into AC power (`10m dim, 15m blank, +1m lock, 60m S3`).
    pub const fn default_ac() -> Self {
        Self {
            dim_secs: 600,
            blank_secs: 900,
            lock_after_blank_secs: 60,
            suspend_secs: 3_600,
        }
    }

    /// Default power-saving timeouts when running on battery (`3m dim, 5m blank, +30s lock, 15m S3`).
    pub const fn default_battery() -> Self {
        Self {
            dim_secs: 180,
            blank_secs: 300,
            lock_after_blank_secs: 30,
            suspend_secs: 900,
        }
    }

    /// Validates non-inverted timer ordering and `<= 86_400 s` bounds.
    pub const fn validate(&self) -> Result<(), IdleError> {
        if self.dim_secs > MAX_TIMER_SECS
            || self.blank_secs > MAX_TIMER_SECS
            || self.lock_after_blank_secs > MAX_TIMER_SECS
            || self.suspend_secs > MAX_TIMER_SECS
        {
            return Err(IdleError::InvalidTimers("idle timeout exceeds 86400s"));
        }
        if self.dim_secs > 0 && self.blank_secs > 0 && self.dim_secs > self.blank_secs {
            return Err(IdleError::InvalidTimers(
                "dim_secs cannot exceed blank_secs",
            ));
        }
        if self.blank_secs == 0 && self.lock_after_blank_secs > 0 {
            return Err(IdleError::InvalidTimers(
                "lock_after_blank_secs requires non-zero blank_secs",
            ));
        }
        if self.blank_secs > 0 && self.suspend_secs > 0 && self.suspend_secs < self.blank_secs {
            return Err(IdleError::InvalidTimers(
                "suspend_secs cannot precede blank_secs",
            ));
        }
        if self.dim_secs > 0 && self.suspend_secs > 0 && self.suspend_secs < self.dim_secs {
            return Err(IdleError::InvalidTimers(
                "suspend_secs cannot precede dim_secs",
            ));
        }
        Ok(())
    }
}
