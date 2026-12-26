#![forbid(unsafe_code)]

//! Staged desktop idle ladder (`Active -> Dimmed -> DisplayBlanked -> Locked -> SuspendPending`),
//! scoped expiring wake-inhibitor leases for VR/media/compiler workloads, manual lock /
//! critical-battery overrides, and CRC32-authenticated `CRNIDL01` policy persistence.

mod inhibitors;
mod persistence;
mod policy;
mod timers;

pub use inhibitors::{
    DEFAULT_MAX_INHIBITOR_TTL_SECS, HARD_MAX_INHIBITOR_TTL_SECS, InhibitorHolder, InhibitorLease,
    InhibitorLeaseId, InhibitorReason, InhibitorRegistry, InhibitorScope, MAX_INHIBITOR_LEASES,
};
pub use persistence::{
    IDLE_POLICY_MAGIC, IDLE_POLICY_VERSION, IDLE_POLICY_WIRE_BYTES, SessionIdlePersistedPolicy,
    SessionIdleSelftestReport, decode_idle_policy, decode_idle_policy_or_default,
    encode_idle_policy, run_selftest,
};
pub use policy::{IdlePolicyConfig, IdleTickInput, IdleTickOutput, SessionIdleEngine};
pub use timers::{
    DEFAULT_CRITICAL_BATTERY_OVERRIDE_PCT, IdleError, IdleStage, IdleTimers, MAX_TIMER_SECS,
    PowerSource,
};
