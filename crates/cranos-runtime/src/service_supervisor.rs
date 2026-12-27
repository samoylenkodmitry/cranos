//! Bare-metal native service supervisor, parallel startup DAG planner,
//! heartbeat watchdog, exponential crash-loop backoff, and circuit-breaker policy.
//!
//! Coordinates CranOS native and micro-VM system services (`storage-service`, `gpu-service`,
//! `cranvr-host`, `llm-worker`, `net-stack`, `wifi-host`, `audio-host`,
//! `native-compiler-host`, `pkg-builder`, peripheral driver hosts) with:
//! - Deterministic minimal parallel startup waves (`ServiceDag::compute_startup_waves`) and
//!   exact reverse topological shutdown order (`ServiceDag::compute_shutdown_order`),
//! - Fail-closed cycle detection, missing-dependency rejection, and `BootCritical` protection
//!   (cannot be disabled or silently quarantined),
//! - `HardRequires` graceful degrade/stop cascading vs `SoftWants` independent survival,
//! - Watchdog heartbeat and startup timeout monitoring with exponential restart backoff
//!   (`base_backoff_ms << min(streak, 6)` clamped to `max_backoff_ms`), sliding-window
//!   crash-loop circuit breaker (`QuarantinedCircuitOpen` vs `EscalateBootCriticalFault`),
//!   and healthy-dwell streak reset,
//! - Zero-allocation steady-state `tick_into` over a topologically sorted service table,
//! - Deterministic CRC32-authenticated binary policy codec (`CRNSVC01`) with fail-closed
//!   fallback (`decode_or_default`) and built-in deterministic `run_selftest()`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::block_volume::crc32_ieee;

const _: () = assert!(MAX_SERVICES <= 64);

/// Binary magic header for persisted service supervisor policy overlays.
pub const POLICY_CODEC_MAGIC: [u8; 8] = *b"CRNSVC01";
/// Binary schema version for persisted service supervisor policy overlays.
pub const POLICY_CODEC_VERSION: u16 = 1;
/// Maximum number of services managed simultaneously by a supervisor instance.
pub const MAX_SERVICES: usize = 64;
/// Maximum number of dependency edges declared by a single service.
pub const MAX_DEPS_PER_SERVICE: usize = 16;
/// Maximum crash timestamps tracked per service inside its sliding crash window.
pub const MAX_RESTART_HISTORY: usize = 16;
/// Maximum exponential backoff shift applied to `base_backoff_ms`.
pub const MAX_BACKOFF_SHIFT: u32 = 6;
/// Maximum ASCII byte length permitted for a service name.
pub const MAX_SERVICE_NAME_BYTES: usize = 48;

const OVERRIDE_FLAG_ENABLED: u8 = 1 << 0;
const OVERRIDE_FLAG_QUARANTINED: u8 = 1 << 1;

/// Unique non-zero identifier for a supervised CranOS service.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ServiceId(pub u16);

/// Operational criticality tier determining quarantine and disable rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ServiceTier {
    /// Mandatory boot infrastructure; cannot be disabled and never silently quarantined.
    BootCritical = 0,
    /// Core OS subsystem service (`net-stack`, `wifi-host`, `audio-host`).
    CoreSystem = 1,
    /// Interactive desktop/VR/AI host (`cranvr-host`, `llm-worker`).
    InteractiveHost = 2,
    /// Optional or on-demand helper (`native-compiler-host`, `pkg-builder`, peripheral drivers).
    OnDemandHelper = 3,
}

/// Strength of a dependency edge from one service to another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DependencyKind {
    /// Target must be `Ready` before dependent starts; losing target cascades degrade/stop.
    HardRequires = 0,
    /// Prefers startup ordering after target when starting, but survives target failure.
    SoftWants = 1,
}

/// Directed dependency edge declared by a service toward `target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DependencyEdge {
    /// Identifier of the dependency service.
    pub target: ServiceId,
    /// Whether the dependency is hard (`HardRequires`) or soft (`SoftWants`).
    pub kind: DependencyKind,
}

impl DependencyEdge {
    /// Constructs a [`DependencyKind::HardRequires`] edge.
    pub const fn hard(target: ServiceId) -> Self {
        Self {
            target,
            kind: DependencyKind::HardRequires,
        }
    }

    /// Constructs a [`DependencyKind::SoftWants`] edge.
    pub const fn soft(target: ServiceId) -> Self {
        Self {
            target,
            kind: DependencyKind::SoftWants,
        }
    }
}

/// Watchdog heartbeat and startup deadline configuration for a service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchdogConfig {
    /// Expected heartbeat interval in milliseconds (must be non-zero).
    pub interval_ms: u64,
    /// Consecutive missed heartbeat intervals before triggering a watchdog timeout (`>= 1`).
    pub max_missed_heartbeats: u8,
    /// Maximum milliseconds allowed in `Starting` before triggering a startup timeout (`>= 1`).
    pub startup_timeout_ms: u64,
}

impl WatchdogConfig {
    /// Computes the total heartbeat deadline (`interval_ms * max_missed_heartbeats`).
    pub const fn deadline_ms(self) -> u64 {
        self.interval_ms
            .saturating_mul(self.max_missed_heartbeats as u64)
    }
}

/// Exponential backoff, crash-window circuit-breaker, and healthy-dwell policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestartPolicy {
    /// Initial backoff delay in milliseconds (`>= 1`).
    pub base_backoff_ms: u64,
    /// Maximum backoff ceiling in milliseconds (`>= base_backoff_ms`).
    pub max_backoff_ms: u64,
    /// Sliding window length in milliseconds for counting repeated faults (`>= 1`).
    pub crash_window_ms: u64,
    /// Faults within `crash_window_ms` that trip the circuit breaker (`1..=MAX_RESTART_HISTORY`).
    pub max_restarts_in_window: u8,
    /// Continuous `Ready` duration in milliseconds required to reset `crash_streak` (`>= 1`).
    pub healthy_reset_ms: u64,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            base_backoff_ms: 50,
            max_backoff_ms: 5_000,
            crash_window_ms: 30_000,
            max_restarts_in_window: 4,
            healthy_reset_ms: 60_000,
        }
    }
}

impl RestartPolicy {
    /// Computes exponential restart backoff `base_backoff_ms << min(streak, 6)` clamped to
    /// `max_backoff_ms`.
    pub const fn backoff_for_streak(self, streak: u32) -> u64 {
        let shift = if streak > MAX_BACKOFF_SHIFT {
            MAX_BACKOFF_SHIFT
        } else {
            streak
        };
        match self.base_backoff_ms.checked_shl(shift) {
            Some(delay) if delay <= self.max_backoff_ms => delay,
            _ => self.max_backoff_ms,
        }
    }
}

/// Static specification of a single supervised CranOS service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceSpec {
    /// Unique non-zero service identifier.
    pub id: ServiceId,
    /// Short ASCII identifier (e.g. `"storage-service"`).
    pub name: String,
    /// Criticality tier governing quarantine and disable enforcement.
    pub tier: ServiceTier,
    /// Whether the service is enabled to run (must be `true` for [`ServiceTier::BootCritical`]).
    pub enabled: bool,
    /// Outgoing dependency edges (`HardRequires` / `SoftWants`).
    pub dependencies: Vec<DependencyEdge>,
    /// Optional heartbeat/startup watchdog parameters.
    pub watchdog: Option<WatchdogConfig>,
    /// Exponential backoff and circuit-breaker policy.
    pub restart: RestartPolicy,
}

/// Runtime lifecycle state of a supervised service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceState {
    /// Not running (initial state, disabled, manually stopped, or completed shutdown).
    Stopped,
    /// Spawned and awaiting readiness notification before `startup_timeout_ms`.
    Starting,
    /// Running and healthy.
    Ready,
    /// Running in degraded state while a `HardRequires` dependency temporarily restarts.
    Degraded,
    /// Waiting to restart after a fault until `retry_at_ms`.
    BackoffWaiting {
        /// Monotonic timestamp in milliseconds when the next start attempt may occur.
        retry_at_ms: u64,
    },
    /// Graceful stop issued; awaiting `report_stopped`.
    Stopping,
    /// Circuit breaker opened after repeated faults within `crash_window_ms`; requires explicit
    /// owner reset via [`ServiceSupervisor::reset_quarantine`].
    QuarantinedCircuitOpen,
}

/// Cause recorded when the supervisor requests stopping a service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Explicit owner stop request.
    RequestedByOwner,
    /// Reverse-topological system shutdown cascade.
    ShutdownCascade,
    /// A `HardRequires` dependency stopped, became disabled, or entered quarantine.
    HardDependencyLost(ServiceId),
    /// Heartbeat watchdog deadline expired.
    WatchdogTimeout,
    /// Service exceeded `startup_timeout_ms` without reporting `Ready`.
    StartupTimeout,
    /// Service was disabled by policy.
    ServiceDisabled,
}

/// Structured fault classification observed by the supervisor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// Service exited unexpectedly with `exit_code`.
    ProcessExited {
        /// Process or worker exit status.
        exit_code: i32,
    },
    /// Service missed `missed_heartbeats` consecutive watchdog intervals.
    WatchdogTimeout {
        /// Configured consecutive missed heartbeat threshold that tripped.
        missed_heartbeats: u8,
    },
    /// Service failed to report `Ready` before `startup_timeout_ms`.
    StartupTimeout,
}

/// Stack-allocated supervisor command emitted by `tick_into` and fault handlers with zero
/// heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupervisorAction {
    /// Spawn or relaunch `service_id`.
    StartService {
        /// Service to launch.
        service_id: ServiceId,
    },
    /// Gracefully stop `service_id` for `reason`.
    StopService {
        /// Service to stop.
        service_id: ServiceId,
        /// Structured stop reason.
        reason: StopReason,
    },
    /// Mark `service_id` degraded because hard dependency `dependency` temporarily left `Ready`.
    DegradeService {
        /// Affected dependent service.
        service_id: ServiceId,
        /// Hard dependency currently restarting or degraded.
        dependency: ServiceId,
    },
    /// Restore `service_id` from `Degraded` back to `Ready` after all hard deps recovered.
    RecoverService {
        /// Recovered dependent service.
        service_id: ServiceId,
    },
    /// Record scheduled exponential backoff retry after a fault.
    ScheduleBackoff {
        /// Faulting service.
        service_id: ServiceId,
        /// Monotonic timestamp when restart becomes eligible.
        retry_at_ms: u64,
        /// Updated consecutive crash streak count.
        streak: u32,
    },
    /// Circuit breaker tripped; non-critical service entered `QuarantinedCircuitOpen`.
    QuarantineService {
        /// Quarantined service.
        service_id: ServiceId,
        /// Fault count observed inside `crash_window_ms`.
        restarts_in_window: u8,
    },
    /// `BootCritical` service hit its crash-window threshold; escalate loudly instead of
    /// silently quarantining.
    EscalateBootCriticalFault {
        /// Critical service experiencing repeated faults.
        service_id: ServiceId,
        /// Triggering fault class.
        fault: FaultKind,
        /// Fault count observed inside `crash_window_ms`.
        restarts_in_window: u8,
    },
}

/// Per-service diagnostic counters and live state snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceStatusSnapshot {
    /// Service identifier.
    pub id: ServiceId,
    /// Criticality tier.
    pub tier: ServiceTier,
    /// Current lifecycle state.
    pub state: ServiceState,
    /// Whether the service is enabled.
    pub enabled: bool,
    /// Whether the circuit breaker quarantine latch is set.
    pub quarantined: bool,
    /// Consecutive crash streak since last healthy dwell reset.
    pub crash_streak: u32,
    /// Fault count currently retained in the sliding crash window.
    pub restarts_in_window: u8,
    /// Cumulative start attempts emitted.
    pub total_starts: u64,
    /// Cumulative faults recorded.
    pub total_faults: u64,
    /// Cumulative watchdog/startup timeouts recorded.
    pub watchdog_timeouts: u64,
    /// Cumulative circuit-breaker quarantines tripped.
    pub quarantine_trips: u64,
    /// Cumulative `BootCritical` escalations emitted.
    pub critical_escalations: u64,
}

/// Fail-closed error returned by DAG validation, lifecycle transitions, or codec decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SupervisorError {
    /// Service identifier was zero.
    InvalidServiceId,
    /// Service name was empty, oversized, or contained non-ASCII-identifier bytes.
    InvalidServiceName,
    /// Duplicate service identifier supplied.
    DuplicateServiceId(ServiceId),
    /// Service count exceeded [`MAX_SERVICES`].
    TooManyServices,
    /// Dependency count for a service exceeded [`MAX_DEPS_PER_SERVICE`].
    TooManyDependencies(ServiceId),
    /// Service declared a dependency on itself.
    SelfDependency(ServiceId),
    /// Service declared duplicate dependency edges toward the same target.
    DuplicateDependency {
        /// Dependent service.
        service: ServiceId,
        /// Duplicated target.
        dependency: ServiceId,
    },
    /// Service declared a dependency not present in the DAG.
    MissingDependency {
        /// Dependent service.
        service: ServiceId,
        /// Missing target service.
        dependency: ServiceId,
    },
    /// Service dependency graph contains a directed cycle involving `ServiceId`.
    DependencyCycle(ServiceId),
    /// Attempted to disable a [`ServiceTier::BootCritical`] service.
    CannotDisableBootCritical(ServiceId),
    /// Attempted to quarantine a [`ServiceTier::BootCritical`] service.
    CannotQuarantineBootCritical(ServiceId),
    /// Watchdog configuration had a zero interval, zero missed limit, or zero startup timeout.
    InvalidWatchdogConfig(ServiceId),
    /// Restart policy had invalid backoff, window, threshold, or healthy-reset parameters.
    InvalidRestartPolicy(ServiceId),
    /// Target service ID is not registered in this supervisor.
    UnknownService(ServiceId),
    /// Event is illegal for the service's current lifecycle state (e.g. heartbeat while
    /// quarantined or stopped).
    InvalidStateTransition {
        /// Target service.
        service: ServiceId,
        /// Current state rejecting the event.
        state: ServiceState,
    },
    /// Persisted `CRNSVC01` policy payload failed magic, version, flags, CRC32, length, or
    /// semantic validation.
    MalformedCodec(&'static str),
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidServiceId => write!(f, "service id must be non-zero"),
            Self::InvalidServiceName => write!(f, "invalid service name"),
            Self::DuplicateServiceId(id) => write!(f, "duplicate service id {}", id.0),
            Self::TooManyServices => write!(f, "service count exceeds maximum"),
            Self::TooManyDependencies(id) => {
                write!(f, "service {} exceeds maximum dependencies", id.0)
            }
            Self::SelfDependency(id) => write!(f, "service {} depends on itself", id.0),
            Self::DuplicateDependency {
                service,
                dependency,
            } => write!(
                f,
                "service {} declares duplicate dependency {}",
                service.0, dependency.0
            ),
            Self::MissingDependency {
                service,
                dependency,
            } => write!(
                f,
                "service {} depends on missing service {}",
                service.0, dependency.0
            ),
            Self::DependencyCycle(id) => {
                write!(f, "dependency cycle detected involving service {}", id.0)
            }
            Self::CannotDisableBootCritical(id) => {
                write!(f, "cannot disable BootCritical service {}", id.0)
            }
            Self::CannotQuarantineBootCritical(id) => {
                write!(f, "cannot quarantine BootCritical service {}", id.0)
            }
            Self::InvalidWatchdogConfig(id) => {
                write!(f, "invalid watchdog configuration for service {}", id.0)
            }
            Self::InvalidRestartPolicy(id) => {
                write!(f, "invalid restart policy for service {}", id.0)
            }
            Self::UnknownService(id) => write!(f, "unknown service {}", id.0),
            Self::InvalidStateTransition { service, state } => write!(
                f,
                "invalid state transition for service {} in state {:?}",
                service.0, state
            ),
            Self::MalformedCodec(msg) => write!(f, "malformed CRNSVC01 policy: {msg}"),
        }
    }
}

impl core::error::Error for SupervisorError {}

/// Validated, acyclic service dependency graph with deterministic wave and shutdown planners.
#[derive(Clone, Debug)]
pub struct ServiceDag {
    ordered_specs: Vec<ServiceSpec>,
    wave_of_slot: Vec<usize>,
    wave_count: usize,
}

impl ServiceDag {
    /// Validates `specs` fail-closed (checking IDs, names, `BootCritical` enabled invariant,
    /// watchdog/restart parameters, missing edges, and cycles) and computes minimal parallel
    /// startup waves.
    pub fn build(specs: &[ServiceSpec]) -> Result<Self, SupervisorError> {
        let n = specs.len();
        if n > MAX_SERVICES {
            return Err(SupervisorError::TooManyServices);
        }

        let mut low_lut = [u8::MAX; ID_LUT_LIMIT];
        let mut high_pairs = [(ServiceId(0), 0u8); MAX_SERVICES];
        let mut high_len = 0usize;

        for (i, spec) in specs.iter().enumerate() {
            validate_spec(spec)?;
            let raw_id = usize::from(spec.id.0);
            if raw_id < ID_LUT_LIMIT {
                if low_lut[raw_id] != u8::MAX {
                    return Err(SupervisorError::DuplicateServiceId(spec.id));
                }
                low_lut[raw_id] = i as u8;
            } else {
                for &(prev_id, _) in &high_pairs[..high_len] {
                    if prev_id == spec.id {
                        return Err(SupervisorError::DuplicateServiceId(spec.id));
                    }
                }
                high_pairs[high_len] = (spec.id, i as u8);
                high_len += 1;
            }
        }
        if high_len > 1 {
            high_pairs[..high_len].sort_unstable_by_key(|&(id, _)| id);
        }

        let mut dependents_mask = [0u64; MAX_SERVICES];
        let mut indegree = [0u8; MAX_SERVICES];

        for (i, spec) in specs.iter().enumerate() {
            let mut dep_mask = 0u64;
            for edge in &spec.dependencies {
                if edge.target == spec.id {
                    return Err(SupervisorError::SelfDependency(spec.id));
                }
                let target_idx = {
                    let raw = usize::from(edge.target.0);
                    if raw < ID_LUT_LIMIT {
                        let s = low_lut[raw];
                        if s == u8::MAX {
                            return Err(SupervisorError::MissingDependency {
                                service: spec.id,
                                dependency: edge.target,
                            });
                        }
                        usize::from(s)
                    } else {
                        let Ok(pos) = high_pairs[..high_len]
                            .binary_search_by_key(&edge.target, |&(id, _)| id)
                        else {
                            return Err(SupervisorError::MissingDependency {
                                service: spec.id,
                                dependency: edge.target,
                            });
                        };
                        usize::from(high_pairs[pos].1)
                    }
                };
                let target_bit = 1u64 << target_idx;
                if (dep_mask & target_bit) != 0 {
                    return Err(SupervisorError::DuplicateDependency {
                        service: spec.id,
                        dependency: edge.target,
                    });
                }
                dep_mask |= target_bit;
                dependents_mask[target_idx] |= 1u64 << i;
                indegree[i] += 1;
            }
        }

        let mut wave_of_input = [0usize; MAX_SERVICES];
        let mut ordered_indices = [0usize; MAX_SERVICES];
        let mut ordered_len = 0usize;
        let mut current_wave = [0usize; MAX_SERVICES];
        let mut current_len = 0usize;
        for (i, &deg) in indegree[..n].iter().enumerate() {
            if deg == 0 {
                current_wave[current_len] = i;
                current_len += 1;
            }
        }
        let mut next_wave = [0usize; MAX_SERVICES];
        let mut wave_idx = 0usize;

        while current_len > 0 {
            current_wave[..current_len].sort_unstable_by_key(|&i| (specs[i].tier, specs[i].id));
            let mut next_len = 0usize;
            for &idx in &current_wave[..current_len] {
                wave_of_input[idx] = wave_idx;
                ordered_indices[ordered_len] = idx;
                ordered_len += 1;
                let mut bits = dependents_mask[idx];
                while bits != 0 {
                    let dep_of = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    indegree[dep_of] -= 1;
                    if indegree[dep_of] == 0 {
                        next_wave[next_len] = dep_of;
                        next_len += 1;
                    }
                }
            }
            current_wave[..next_len].copy_from_slice(&next_wave[..next_len]);
            current_len = next_len;
            wave_idx += 1;
        }

        if ordered_len != n {
            let cycle_idx = indegree[..n].iter().position(|&deg| deg > 0).unwrap_or(0);
            return Err(SupervisorError::DependencyCycle(specs[cycle_idx].id));
        }

        let mut ordered_specs = Vec::with_capacity(n);
        let mut wave_of_slot = Vec::with_capacity(n);
        for &idx in &ordered_indices[..n] {
            ordered_specs.push(specs[idx].clone());
            wave_of_slot.push(wave_of_input[idx]);
        }

        Ok(Self {
            ordered_specs,
            wave_of_slot,
            wave_count: wave_idx,
        })
    }

    /// Returns the validated service specifications in deterministic topological order.
    pub fn ordered_specs(&self) -> &[ServiceSpec] {
        &self.ordered_specs
    }

    /// Returns the number of parallel startup waves.
    pub const fn wave_count(&self) -> usize {
        self.wave_count
    }

    /// Writes deterministic minimal parallel startup waves into caller-owned `out`, reusing inner
    /// and outer vector capacities across repeated calls.
    pub fn compute_startup_waves_into(&self, out: &mut Vec<Vec<ServiceId>>) {
        out.resize_with(self.wave_count, Vec::new);
        for wave in out.iter_mut() {
            wave.clear();
        }
        for (slot_idx, spec) in self.ordered_specs.iter().enumerate() {
            out[self.wave_of_slot[slot_idx]].push(spec.id);
        }
    }

    /// Computes deterministic minimal parallel startup waves; every dependency of any service
    /// in wave `k` appears strictly in a wave `< k`.
    pub fn compute_startup_waves(&self) -> Vec<Vec<ServiceId>> {
        let mut waves = Vec::with_capacity(self.wave_count);
        self.compute_startup_waves_into(&mut waves);
        waves
    }

    /// Writes exact reverse topological shutdown order into caller-owned `out` with zero
    /// steady-state heap allocations once `out` has capacity.
    pub fn compute_shutdown_order_into(&self, out: &mut Vec<ServiceId>) {
        out.clear();
        let n = self.ordered_specs.len();
        if n == 0 {
            return;
        }
        out.reserve(n);
        out.extend(self.ordered_specs.iter().rev().map(|s| s.id));
    }

    /// Computes exact reverse topological shutdown order: every dependent appears strictly
    /// before every dependency it requires or wants.
    pub fn compute_shutdown_order(&self) -> Vec<ServiceId> {
        let mut out = Vec::with_capacity(self.ordered_specs.len());
        self.compute_shutdown_order_into(&mut out);
        out
    }
}

#[derive(Clone, Copy, Debug)]
struct ResolvedDep {
    slot_idx: usize,
    id: ServiceId,
    kind: DependencyKind,
}

#[derive(Clone, Debug)]
struct ServiceSlot {
    id: ServiceId,
    tier: ServiceTier,
    watchdog: Option<WatchdogConfig>,
    restart: RestartPolicy,
    deps: [Option<ResolvedDep>; MAX_DEPS_PER_SERVICE],
    dep_len: usize,
    hard_dep_mask: u64,
    state: ServiceState,
    enabled: bool,
    quarantined: bool,
    manually_stopped: bool,
    state_entered_ms: u64,
    ready_since_ms: u64,
    last_heartbeat_ms: u64,
    crash_streak: u32,
    restart_history: [u64; MAX_RESTART_HISTORY],
    restart_history_len: usize,
    total_starts: u64,
    total_faults: u64,
    watchdog_timeouts: u64,
    quarantine_trips: u64,
    critical_escalations: u64,
}

impl ServiceSlot {
    fn prune_and_record_fault(&mut self, now_ms: u64) -> u8 {
        let window_start = now_ms.saturating_sub(self.restart.crash_window_ms);
        let mut write_idx = 0usize;
        for read_idx in 0..self.restart_history_len {
            let ts = self.restart_history[read_idx];
            if ts >= window_start {
                self.restart_history[write_idx] = ts;
                write_idx += 1;
            }
        }
        if write_idx == MAX_RESTART_HISTORY {
            for idx in 1..MAX_RESTART_HISTORY {
                self.restart_history[idx - 1] = self.restart_history[idx];
            }
            write_idx = MAX_RESTART_HISTORY - 1;
        }
        self.restart_history[write_idx] = now_ms;
        self.restart_history_len = write_idx + 1;
        self.restart_history_len as u8
    }

    fn snapshot(&self) -> ServiceStatusSnapshot {
        ServiceStatusSnapshot {
            id: self.id,
            tier: self.tier,
            state: self.state,
            enabled: self.enabled,
            quarantined: self.quarantined,
            crash_streak: self.crash_streak,
            restarts_in_window: self.restart_history_len as u8,
            total_starts: self.total_starts,
            total_faults: self.total_faults,
            watchdog_timeouts: self.watchdog_timeouts,
            quarantine_trips: self.quarantine_trips,
            critical_escalations: self.critical_escalations,
        }
    }
}

/// Per-service policy override stored inside a `CRNSVC01` payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServicePolicyOverride {
    /// Target service identifier (must be non-zero).
    pub service_id: ServiceId,
    /// Desired enabled flag (forbidden to set `false` on [`ServiceTier::BootCritical`]).
    pub enabled: bool,
    /// Persisted circuit-breaker quarantine latch (forbidden on [`ServiceTier::BootCritical`]).
    pub quarantined: bool,
    /// Watchdog configuration override.
    pub watchdog: Option<WatchdogConfig>,
    /// Restart backoff and circuit-breaker override.
    pub restart: RestartPolicy,
}

/// CRC32-authenticated persistent policy overlay (`CRNSVC01`) for [`ServiceSupervisor`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SupervisorPolicyOverlay {
    /// Per-service overrides ordered by `service_id`.
    pub overrides: Vec<ServicePolicyOverride>,
}

impl SupervisorPolicyOverlay {
    /// Zero-allocation steady-state variant of [`Self::encode`] that clears and writes the
    /// CRC32-authenticated `CRNSVC01` blob into caller-owned `out`.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        const OVERRIDE_WIRE_BYTES: usize = 54;
        out.clear();
        out.reserve(14 + self.overrides.len() * OVERRIDE_WIRE_BYTES + 4);
        out.extend_from_slice(&POLICY_CODEC_MAGIC);
        out.extend_from_slice(&POLICY_CODEC_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.overrides.len() as u16).to_le_bytes());

        for &item in &self.overrides {
            out.extend_from_slice(&encode_override_record(item));
        }

        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the policy overlay into a deterministic CRC32-authenticated `CRNSVC01` blob.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(14 + self.overrides.len() * 54 + 4);
        self.encode_into(&mut out);
        out
    }

    fn parse_and_validate_header(bytes: &[u8]) -> Result<(&[[u8; 54]], usize), SupervisorError> {
        if bytes.len() < 18 {
            return Err(SupervisorError::MalformedCodec("buffer too short"));
        }
        let payload_len = bytes.len() - 4;
        let payload = &bytes[..payload_len];
        let expected_crc = u32::from_le_bytes([
            bytes[payload_len],
            bytes[payload_len + 1],
            bytes[payload_len + 2],
            bytes[payload_len + 3],
        ]);
        if crc32_ieee(payload) != expected_crc {
            return Err(SupervisorError::MalformedCodec("crc32 mismatch"));
        }

        if payload[0..8] != POLICY_CODEC_MAGIC {
            return Err(SupervisorError::MalformedCodec("bad magic"));
        }
        let version = u16::from_le_bytes([payload[8], payload[9]]);
        if version != POLICY_CODEC_VERSION {
            return Err(SupervisorError::MalformedCodec("unsupported version"));
        }
        let header_flags = u16::from_le_bytes([payload[10], payload[11]]);
        if header_flags != 0 {
            return Err(SupervisorError::MalformedCodec("unknown header flags"));
        }
        let count = usize::from(u16::from_le_bytes([payload[12], payload[13]]));
        if count > MAX_SERVICES {
            return Err(SupervisorError::TooManyServices);
        }
        const OVERRIDE_WIRE_BYTES: usize = 54;
        let records = &payload[14..];
        let expected_records_len = count * OVERRIDE_WIRE_BYTES;
        if records.len() != expected_records_len {
            return Err(SupervisorError::MalformedCodec(
                if records.len() < expected_records_len {
                    "unexpected end of buffer"
                } else {
                    "trailing bytes"
                },
            ));
        }
        let (chunks, _) = records.as_chunks::<OVERRIDE_WIRE_BYTES>();
        Ok((chunks, count))
    }

    #[inline]
    fn decode_override_chunk(rec: &[u8; 54]) -> Result<ServicePolicyOverride, SupervisorError> {
        let service_id = ServiceId(u16::from_le_bytes([rec[0], rec[1]]));
        if service_id.0 == 0 {
            return Err(SupervisorError::InvalidServiceId);
        }
        let flags = rec[2];
        if (flags & !(OVERRIDE_FLAG_ENABLED | OVERRIDE_FLAG_QUARANTINED)) != 0 {
            return Err(SupervisorError::MalformedCodec("unknown override flags"));
        }
        let enabled = (flags & OVERRIDE_FLAG_ENABLED) != 0;
        let quarantined = (flags & OVERRIDE_FLAG_QUARANTINED) != 0;

        let has_watchdog = rec[3];
        let interval_ms = u64::from_le_bytes([
            rec[4], rec[5], rec[6], rec[7], rec[8], rec[9], rec[10], rec[11],
        ]);
        let max_missed_heartbeats = rec[12];
        let startup_timeout_ms = u64::from_le_bytes([
            rec[13], rec[14], rec[15], rec[16], rec[17], rec[18], rec[19], rec[20],
        ]);
        let watchdog = match has_watchdog {
            0 => {
                if interval_ms != 0 || max_missed_heartbeats != 0 || startup_timeout_ms != 0 {
                    return Err(SupervisorError::MalformedCodec(
                        "non-zero watchdog fields while disabled",
                    ));
                }
                None
            }
            1 => {
                let wd = WatchdogConfig {
                    interval_ms,
                    max_missed_heartbeats,
                    startup_timeout_ms,
                };
                validate_watchdog(service_id, wd)?;
                Some(wd)
            }
            _ => return Err(SupervisorError::MalformedCodec("invalid watchdog flag")),
        };

        let restart = RestartPolicy {
            base_backoff_ms: u64::from_le_bytes([
                rec[21], rec[22], rec[23], rec[24], rec[25], rec[26], rec[27], rec[28],
            ]),
            max_backoff_ms: u64::from_le_bytes([
                rec[29], rec[30], rec[31], rec[32], rec[33], rec[34], rec[35], rec[36],
            ]),
            crash_window_ms: u64::from_le_bytes([
                rec[37], rec[38], rec[39], rec[40], rec[41], rec[42], rec[43], rec[44],
            ]),
            max_restarts_in_window: rec[45],
            healthy_reset_ms: u64::from_le_bytes([
                rec[46], rec[47], rec[48], rec[49], rec[50], rec[51], rec[52], rec[53],
            ]),
        };
        validate_restart_policy(service_id, restart)?;

        Ok(ServicePolicyOverride {
            service_id,
            enabled,
            quarantined,
            watchdog,
            restart,
        })
    }

    #[inline]
    fn parse_valid_override_chunk(rec: &[u8; 54]) -> ServicePolicyOverride {
        let service_id = ServiceId(u16::from_le_bytes([rec[0], rec[1]]));
        let flags = rec[2];
        let enabled = (flags & OVERRIDE_FLAG_ENABLED) != 0;
        let quarantined = (flags & OVERRIDE_FLAG_QUARANTINED) != 0;
        let watchdog = if rec[3] == 1 {
            Some(WatchdogConfig {
                interval_ms: u64::from_le_bytes([
                    rec[4], rec[5], rec[6], rec[7], rec[8], rec[9], rec[10], rec[11],
                ]),
                max_missed_heartbeats: rec[12],
                startup_timeout_ms: u64::from_le_bytes([
                    rec[13], rec[14], rec[15], rec[16], rec[17], rec[18], rec[19], rec[20],
                ]),
            })
        } else {
            None
        };
        let restart = RestartPolicy {
            base_backoff_ms: u64::from_le_bytes([
                rec[21], rec[22], rec[23], rec[24], rec[25], rec[26], rec[27], rec[28],
            ]),
            max_backoff_ms: u64::from_le_bytes([
                rec[29], rec[30], rec[31], rec[32], rec[33], rec[34], rec[35], rec[36],
            ]),
            crash_window_ms: u64::from_le_bytes([
                rec[37], rec[38], rec[39], rec[40], rec[41], rec[42], rec[43], rec[44],
            ]),
            max_restarts_in_window: rec[45],
            healthy_reset_ms: u64::from_le_bytes([
                rec[46], rec[47], rec[48], rec[49], rec[50], rec[51], rec[52], rec[53],
            ]),
        };
        ServicePolicyOverride {
            service_id,
            enabled,
            quarantined,
            watchdog,
            restart,
        }
    }

    #[inline]
    fn check_unique_id(
        seen_low: &mut [u64; 2],
        seen_high: &mut [ServiceId; MAX_SERVICES],
        seen_high_len: &mut usize,
        service_id: ServiceId,
    ) -> Result<(), SupervisorError> {
        let raw_id = usize::from(service_id.0);
        if raw_id < 128 {
            let word = raw_id >> 6;
            let bit = 1u64 << (raw_id & 63);
            if (seen_low[word] & bit) != 0 {
                return Err(SupervisorError::DuplicateServiceId(service_id));
            }
            seen_low[word] |= bit;
        } else {
            if seen_high[..*seen_high_len].contains(&service_id) {
                return Err(SupervisorError::DuplicateServiceId(service_id));
            }
            seen_high[*seen_high_len] = service_id;
            *seen_high_len += 1;
        }
        Ok(())
    }

    /// Atomically decodes and validates a `CRNSVC01` payload directly into `self`, reusing
    /// `self.overrides` capacity with zero steady-state heap allocations. Leaves `self` untouched
    /// on any validation failure.
    pub fn decode_into(&mut self, bytes: &[u8]) -> Result<(), SupervisorError> {
        let (chunks, count) = Self::parse_and_validate_header(bytes)?;
        let preserve_existing = !self.overrides.is_empty();
        if preserve_existing {
            let mut seen_low = [0u64; 2];
            let mut seen_high = [ServiceId(0); MAX_SERVICES];
            let mut seen_high_len = 0usize;
            for rec in chunks {
                let item = Self::decode_override_chunk(rec)?;
                Self::check_unique_id(
                    &mut seen_low,
                    &mut seen_high,
                    &mut seen_high_len,
                    item.service_id,
                )?;
            }
            let shared = self.overrides.len().min(count);
            for (slot, rec) in self.overrides[..shared].iter_mut().zip(&chunks[..shared]) {
                *slot = Self::parse_valid_override_chunk(rec);
            }
            if count > shared {
                if self.overrides.capacity() < count {
                    self.overrides.reserve(count - shared);
                }
                for rec in &chunks[shared..] {
                    self.overrides.push(Self::parse_valid_override_chunk(rec));
                }
            } else {
                self.overrides.truncate(count);
            }
            return Ok(());
        }

        if self.overrides.capacity() < count {
            self.overrides.reserve(count);
        }
        let mut seen_low = [0u64; 2];
        let mut seen_high = [ServiceId(0); MAX_SERVICES];
        let mut seen_high_len = 0usize;
        for rec in chunks {
            let item = match Self::decode_override_chunk(rec) {
                Ok(v) => v,
                Err(e) => {
                    self.overrides.clear();
                    return Err(e);
                }
            };
            if let Err(e) = Self::check_unique_id(
                &mut seen_low,
                &mut seen_high,
                &mut seen_high_len,
                item.service_id,
            ) {
                self.overrides.clear();
                return Err(e);
            }
            self.overrides.push(item);
        }
        Ok(())
    }

    /// Decodes and validates a `CRNSVC01` payload fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, SupervisorError> {
        let mut out = Self::default();
        out.decode_into(bytes)?;
        Ok(out)
    }

    /// Decodes a `CRNSVC01` blob into `self` or clears `self` to empty default on corruption.
    ///
    /// Returns `true` on clean verification and `false` on error.
    pub fn decode_or_default_into(&mut self, bytes: &[u8]) -> bool {
        if self.decode_into(bytes).is_ok() {
            true
        } else {
            self.overrides.clear();
            false
        }
    }

    /// Decodes a `CRNSVC01` blob or returns an empty default overlay on corruption.
    ///
    /// Returns `(overlay, true)` on clean verification and `(Self::default(), false)` on error.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        let mut out = Self::default();
        let ok = out.decode_or_default_into(bytes);
        (out, ok)
    }
}

const ID_LUT_LIMIT: usize = 128;

/// Bare-metal native service supervisor operating over a pre-validated topological DAG with
/// zero heap allocations on steady-state `tick_into` evaluation.
#[derive(Clone, Debug)]
pub struct ServiceSupervisor {
    dag: ServiceDag,
    slots: Vec<ServiceSlot>,
    id_lut: [u8; ID_LUT_LIMIT],
    id_index: Vec<(ServiceId, u8)>,
    shutting_down: bool,
    total_ticks: u64,
}

impl ServiceSupervisor {
    /// Builds a validated supervisor from `specs`, rejecting cycles, missing dependencies,
    /// invalid watchdogs/policies, or disabled `BootCritical` services.
    pub fn from_specs(specs: &[ServiceSpec]) -> Result<Self, SupervisorError> {
        let dag = ServiceDag::build(specs)?;
        let ordered = dag.ordered_specs();
        let mut id_lut = [u8::MAX; ID_LUT_LIMIT];
        let mut id_index = Vec::with_capacity(ordered.len());
        for (slot_idx, spec) in ordered.iter().enumerate() {
            let slot_u8 = slot_idx as u8;
            if usize::from(spec.id.0) < id_lut.len() {
                id_lut[usize::from(spec.id.0)] = slot_u8;
            }
            id_index.push((spec.id, slot_u8));
        }
        id_index.sort_unstable_by_key(|&(id, _)| id);

        let mut slots = Vec::with_capacity(ordered.len());

        for spec in ordered {
            let mut deps = [None; MAX_DEPS_PER_SERVICE];
            let mut hard_dep_mask = 0u64;
            for (idx, edge) in spec.dependencies.iter().enumerate() {
                let target_slot = if usize::from(edge.target.0) < id_lut.len() {
                    let s = id_lut[usize::from(edge.target.0)];
                    if s == u8::MAX {
                        return Err(SupervisorError::MissingDependency {
                            service: spec.id,
                            dependency: edge.target,
                        });
                    }
                    usize::from(s)
                } else {
                    let pos = id_index
                        .binary_search_by_key(&edge.target, |&(id, _)| id)
                        .map_err(|_| SupervisorError::MissingDependency {
                            service: spec.id,
                            dependency: edge.target,
                        })?;
                    usize::from(id_index[pos].1)
                };
                if edge.kind == DependencyKind::HardRequires {
                    hard_dep_mask |= 1u64 << target_slot;
                }
                deps[idx] = Some(ResolvedDep {
                    slot_idx: target_slot,
                    id: edge.target,
                    kind: edge.kind,
                });
            }
            slots.push(ServiceSlot {
                id: spec.id,
                tier: spec.tier,
                watchdog: spec.watchdog,
                restart: spec.restart,
                deps,
                dep_len: spec.dependencies.len(),
                hard_dep_mask,
                state: ServiceState::Stopped,
                enabled: spec.enabled,
                quarantined: false,
                manually_stopped: false,
                state_entered_ms: 0,
                ready_since_ms: 0,
                last_heartbeat_ms: 0,
                crash_streak: 0,
                restart_history: [0; MAX_RESTART_HISTORY],
                restart_history_len: 0,
                total_starts: 0,
                total_faults: 0,
                watchdog_timeouts: 0,
                quarantine_trips: 0,
                critical_escalations: 0,
            });
        }

        Ok(Self {
            dag,
            slots,
            id_lut,
            id_index,
            shutting_down: false,
            total_ticks: 0,
        })
    }

    /// Returns a reference to the validated [`ServiceDag`].
    pub fn dag(&self) -> &ServiceDag {
        &self.dag
    }

    /// Returns the number of supervised services.
    pub fn service_count(&self) -> usize {
        self.slots.len()
    }

    /// Returns whether graceful reverse-topological shutdown is active.
    pub const fn is_shutting_down(&self) -> bool {
        self.shutting_down
    }

    /// Returns the current lifecycle state of `service_id`, if registered.
    pub fn state(&self, service_id: ServiceId) -> Option<ServiceState> {
        self.find_slot(service_id).map(|idx| self.slots[idx].state)
    }

    /// Returns a diagnostic snapshot of `service_id`, if registered.
    pub fn snapshot(&self, service_id: ServiceId) -> Option<ServiceStatusSnapshot> {
        self.find_slot(service_id)
            .map(|idx| self.slots[idx].snapshot())
    }

    /// Advances the supervisor to `now_ms`, writing emitted [`SupervisorAction`]s into `out`
    /// with strictly zero heap allocations.
    pub fn tick_into(&mut self, now_ms: u64, out: &mut [SupervisorAction]) -> usize {
        self.total_ticks = self.total_ticks.saturating_add(1);
        let mut emitted = 0usize;

        if self.shutting_down {
            self.reconcile_shutdown_into(now_ms, out, &mut emitted);
            return emitted;
        }

        let len = self.slots.len();
        for idx in 0..len {
            let state = self.slots[idx].state;
            match state {
                ServiceState::Starting => {
                    if let Some(wd) = self.slots[idx].watchdog
                        && now_ms.saturating_sub(self.slots[idx].state_entered_ms)
                            >= wd.startup_timeout_ms
                    {
                        self.slots[idx].watchdog_timeouts =
                            self.slots[idx].watchdog_timeouts.saturating_add(1);
                        let sid = self.slots[idx].id;
                        push_action(
                            out,
                            &mut emitted,
                            SupervisorAction::StopService {
                                service_id: sid,
                                reason: StopReason::StartupTimeout,
                            },
                        );
                        self.handle_fault_slot(
                            idx,
                            FaultKind::StartupTimeout,
                            now_ms,
                            out,
                            &mut emitted,
                        );
                    }
                }
                ServiceState::Ready => {
                    if self.slots[idx].crash_streak > 0
                        && now_ms.saturating_sub(self.slots[idx].ready_since_ms)
                            >= self.slots[idx].restart.healthy_reset_ms
                    {
                        self.slots[idx].crash_streak = 0;
                        self.slots[idx].restart_history_len = 0;
                    }
                    if let Some(wd) = self.slots[idx].watchdog {
                        let elapsed = now_ms.saturating_sub(self.slots[idx].last_heartbeat_ms);
                        if elapsed >= wd.deadline_ms() {
                            self.slots[idx].watchdog_timeouts =
                                self.slots[idx].watchdog_timeouts.saturating_add(1);
                            let sid = self.slots[idx].id;
                            push_action(
                                out,
                                &mut emitted,
                                SupervisorAction::StopService {
                                    service_id: sid,
                                    reason: StopReason::WatchdogTimeout,
                                },
                            );
                            self.handle_fault_slot(
                                idx,
                                FaultKind::WatchdogTimeout {
                                    missed_heartbeats: wd.max_missed_heartbeats,
                                },
                                now_ms,
                                out,
                                &mut emitted,
                            );
                        }
                    }
                }
                _ => {}
            }
        }

        self.reconcile_forward_into(now_ms, out, &mut emitted);
        emitted
    }

    /// Reports that a `Starting` service completed initialization and is now `Ready`.
    /// Fails closed if the service is not in `Starting` (including quarantined services).
    pub fn report_ready(
        &mut self,
        service_id: ServiceId,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        if self.slots[idx].state != ServiceState::Starting {
            return Err(SupervisorError::InvalidStateTransition {
                service: service_id,
                state: self.slots[idx].state,
            });
        }
        self.slots[idx].state = ServiceState::Ready;
        self.slots[idx].state_entered_ms = now_ms;
        self.slots[idx].ready_since_ms = now_ms;
        self.slots[idx].last_heartbeat_ms = now_ms;
        Ok(())
    }

    /// Records a liveness heartbeat for a `Ready` or `Degraded` service without heap allocation.
    /// Fails closed for `Stopped`, `Starting`, `Stopping`, `BackoffWaiting`, and
    /// `QuarantinedCircuitOpen`.
    pub fn report_heartbeat(
        &mut self,
        service_id: ServiceId,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        match self.slots[idx].state {
            ServiceState::Ready | ServiceState::Degraded => {
                if now_ms >= self.slots[idx].last_heartbeat_ms {
                    self.slots[idx].last_heartbeat_ms = now_ms;
                }
                Ok(())
            }
            state => Err(SupervisorError::InvalidStateTransition {
                service: service_id,
                state,
            }),
        }
    }

    /// Reports an unexpected process exit for a running (`Starting`, `Ready`, `Degraded`) service,
    /// applying exponential backoff or tripping the circuit breaker and cascading dependents.
    pub fn report_crash(
        &mut self,
        service_id: ServiceId,
        exit_code: i32,
        now_ms: u64,
        out: &mut [SupervisorAction],
    ) -> Result<usize, SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        match self.slots[idx].state {
            ServiceState::Starting | ServiceState::Ready | ServiceState::Degraded => {}
            state => {
                return Err(SupervisorError::InvalidStateTransition {
                    service: service_id,
                    state,
                });
            }
        }
        let mut emitted = 0usize;
        self.handle_fault_slot(
            idx,
            FaultKind::ProcessExited { exit_code },
            now_ms,
            out,
            &mut emitted,
        );
        if !self.shutting_down {
            self.reconcile_forward_into(now_ms, out, &mut emitted);
        }
        Ok(emitted)
    }

    /// Confirms that a `Stopping` service has terminated cleanly.
    pub fn report_stopped(
        &mut self,
        service_id: ServiceId,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        if self.slots[idx].state != ServiceState::Stopping {
            return Err(SupervisorError::InvalidStateTransition {
                service: service_id,
                state: self.slots[idx].state,
            });
        }
        self.slots[idx].state = ServiceState::Stopped;
        self.slots[idx].state_entered_ms = now_ms;
        Ok(())
    }

    /// Requests an orderly stop of `service_id` and cascades to its `HardRequires` dependents.
    pub fn request_stop(
        &mut self,
        service_id: ServiceId,
        now_ms: u64,
        out: &mut [SupervisorAction],
    ) -> Result<usize, SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        let mut emitted = 0usize;
        self.slots[idx].manually_stopped = true;
        match self.slots[idx].state {
            ServiceState::Ready | ServiceState::Starting | ServiceState::Degraded => {
                self.slots[idx].state = ServiceState::Stopping;
                self.slots[idx].state_entered_ms = now_ms;
                push_action(
                    out,
                    &mut emitted,
                    SupervisorAction::StopService {
                        service_id,
                        reason: StopReason::RequestedByOwner,
                    },
                );
            }
            ServiceState::BackoffWaiting { .. } => {
                self.slots[idx].state = ServiceState::Stopped;
                self.slots[idx].state_entered_ms = now_ms;
            }
            ServiceState::Stopped
            | ServiceState::Stopping
            | ServiceState::QuarantinedCircuitOpen => {}
        }
        if !self.shutting_down {
            self.reconcile_forward_into(now_ms, out, &mut emitted);
        }
        Ok(emitted)
    }

    /// Clears a manual stop latch so an enabled non-quarantined service may start on the next tick.
    pub fn request_start(&mut self, service_id: ServiceId) -> Result<(), SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        if self.slots[idx].quarantined {
            return Err(SupervisorError::InvalidStateTransition {
                service: service_id,
                state: self.slots[idx].state,
            });
        }
        self.slots[idx].manually_stopped = false;
        Ok(())
    }

    /// Enables or disables `service_id`, forbidding disabling [`ServiceTier::BootCritical`].
    pub fn set_service_enabled(
        &mut self,
        service_id: ServiceId,
        enabled: bool,
        now_ms: u64,
        out: &mut [SupervisorAction],
    ) -> Result<usize, SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        if !enabled && self.slots[idx].tier == ServiceTier::BootCritical {
            return Err(SupervisorError::CannotDisableBootCritical(service_id));
        }
        let mut emitted = 0usize;
        self.slots[idx].enabled = enabled;
        if enabled {
            self.slots[idx].manually_stopped = false;
        } else {
            match self.slots[idx].state {
                ServiceState::Ready | ServiceState::Starting | ServiceState::Degraded => {
                    self.slots[idx].state = ServiceState::Stopping;
                    self.slots[idx].state_entered_ms = now_ms;
                    push_action(
                        out,
                        &mut emitted,
                        SupervisorAction::StopService {
                            service_id,
                            reason: StopReason::ServiceDisabled,
                        },
                    );
                }
                ServiceState::BackoffWaiting { .. } => {
                    self.slots[idx].state = ServiceState::Stopped;
                    self.slots[idx].state_entered_ms = now_ms;
                }
                ServiceState::Stopped
                | ServiceState::Stopping
                | ServiceState::QuarantinedCircuitOpen => {}
            }
            if !self.shutting_down {
                self.reconcile_forward_into(now_ms, out, &mut emitted);
            }
        }
        Ok(emitted)
    }

    /// Explicitly resets a `QuarantinedCircuitOpen` service after owner intervention,
    /// clearing its crash streak and crash-window history.
    pub fn reset_quarantine(
        &mut self,
        service_id: ServiceId,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let idx = self
            .find_slot(service_id)
            .ok_or(SupervisorError::UnknownService(service_id))?;
        if !self.slots[idx].quarantined
            && self.slots[idx].state != ServiceState::QuarantinedCircuitOpen
        {
            return Err(SupervisorError::InvalidStateTransition {
                service: service_id,
                state: self.slots[idx].state,
            });
        }
        self.slots[idx].quarantined = false;
        self.slots[idx].crash_streak = 0;
        self.slots[idx].restart_history_len = 0;
        self.slots[idx].manually_stopped = false;
        self.slots[idx].state = ServiceState::Stopped;
        self.slots[idx].state_entered_ms = now_ms;
        Ok(())
    }

    /// Initiates graceful reverse-topological shutdown across all supervised services.
    pub fn begin_shutdown(&mut self) {
        self.shutting_down = true;
    }

    fn slot_override(&self, slot: &ServiceSlot) -> ServicePolicyOverride {
        ServicePolicyOverride {
            service_id: slot.id,
            enabled: slot.enabled,
            quarantined: slot.quarantined,
            watchdog: slot.watchdog,
            restart: slot.restart,
        }
    }

    /// Exports all current per-service policy overrides directly into caller-owned `out` with
    /// zero steady-state heap allocations once `out.overrides` has capacity.
    pub fn export_policy_overlay_into(&self, out: &mut SupervisorPolicyOverlay) {
        out.overrides.clear();
        if out.overrides.capacity() < self.slots.len() {
            out.overrides.reserve(self.slots.len());
        }
        for &(_, slot_idx) in &self.id_index {
            out.overrides
                .push(self.slot_override(&self.slots[usize::from(slot_idx)]));
        }
    }

    /// Exports all current per-service policy overrides into a [`SupervisorPolicyOverlay`].
    pub fn export_policy_overlay(&self) -> SupervisorPolicyOverlay {
        let mut out = SupervisorPolicyOverlay {
            overrides: Vec::with_capacity(self.slots.len()),
        };
        self.export_policy_overlay_into(&mut out);
        out
    }

    /// Zero-allocation steady-state encoder that writes the live `CRNSVC01` policy payload directly
    /// into caller-owned `out` without allocating an intermediate [`SupervisorPolicyOverlay`].
    pub fn encode_policy_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(14 + self.slots.len() * 54 + 4);
        out.extend_from_slice(&POLICY_CODEC_MAGIC);
        out.extend_from_slice(&POLICY_CODEC_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(self.slots.len() as u16).to_le_bytes());
        for &(_, slot_idx) in &self.id_index {
            let item = self.slot_override(&self.slots[usize::from(slot_idx)]);
            out.extend_from_slice(&encode_override_record(item));
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the current supervisor policy overrides directly into a `CRNSVC01` payload.
    pub fn encode_policy(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(14 + self.slots.len() * 54 + 4);
        self.encode_policy_into(&mut out);
        out
    }

    /// Validates and atomically applies a [`SupervisorPolicyOverlay`], refusing any attempt to
    /// disable or quarantine a [`ServiceTier::BootCritical`] service without partial mutation.
    pub fn apply_policy_overlay(
        &mut self,
        overlay: &SupervisorPolicyOverlay,
        now_ms: u64,
    ) -> Result<(), SupervisorError> {
        let mut resolved_slots = [u8::MAX; MAX_SERVICES];
        let cache_slots = overlay.overrides.len() <= MAX_SERVICES;
        // Validate every override up front so failed overlays never partially mutate state.
        for (i, item) in overlay.overrides.iter().enumerate() {
            let idx = self
                .find_slot(item.service_id)
                .ok_or(SupervisorError::UnknownService(item.service_id))?;
            if self.slots[idx].tier == ServiceTier::BootCritical {
                if !item.enabled {
                    return Err(SupervisorError::CannotDisableBootCritical(item.service_id));
                }
                if item.quarantined {
                    return Err(SupervisorError::CannotQuarantineBootCritical(
                        item.service_id,
                    ));
                }
            }
            if let Some(wd) = item.watchdog {
                validate_watchdog(item.service_id, wd)?;
            }
            validate_restart_policy(item.service_id, item.restart)?;
            if cache_slots {
                resolved_slots[i] = idx as u8;
            }
        }

        for (i, item) in overlay.overrides.iter().enumerate() {
            let idx = if cache_slots {
                usize::from(resolved_slots[i])
            } else if let Some(found) = self.find_slot(item.service_id) {
                found
            } else {
                continue;
            };
            self.slots[idx].enabled = item.enabled;
            self.slots[idx].watchdog = item.watchdog;
            self.slots[idx].restart = item.restart;
            self.slots[idx].quarantined = item.quarantined;
            if item.quarantined {
                self.slots[idx].state = ServiceState::QuarantinedCircuitOpen;
                self.slots[idx].state_entered_ms = now_ms;
            } else if self.slots[idx].state == ServiceState::QuarantinedCircuitOpen {
                self.slots[idx].state = ServiceState::Stopped;
                self.slots[idx].state_entered_ms = now_ms;
            }
        }
        Ok(())
    }

    /// Appends read-only JSON status object (without trailing newline and without clearing `out`)
    /// so callers can embed it inside a larger JSON payload with zero steady-state allocations.
    pub fn append_status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&SupervisorSelftestReport>,
        out: &mut String,
    ) {
        let mut ready_count = 0usize;
        let mut degraded_count = 0usize;
        let mut quarantined_count = 0usize;
        let mut total_faults = 0u64;
        let mut total_watchdog_timeouts = 0u64;
        let mut total_critical_escalations = 0u64;

        for slot in &self.slots {
            match slot.state {
                ServiceState::Ready => ready_count += 1,
                ServiceState::Degraded => degraded_count += 1,
                ServiceState::QuarantinedCircuitOpen => quarantined_count += 1,
                _ => {}
            }
            total_faults = total_faults.saturating_add(slot.total_faults);
            total_watchdog_timeouts =
                total_watchdog_timeouts.saturating_add(slot.watchdog_timeouts);
            total_critical_escalations =
                total_critical_escalations.saturating_add(slot.critical_escalations);
        }

        out.push_str("{\"ok\":true,\"codec_magic\":\"CRNSVC01\",\"codec_version\":");
        push_dec_u64(out, u64::from(POLICY_CODEC_VERSION));
        out.push_str(",\"service_count\":");
        push_dec_u64(out, self.slots.len() as u64);
        out.push_str(",\"startup_waves\":");
        push_dec_u64(out, self.dag.wave_count() as u64);
        out.push_str(",\"shutting_down\":");
        out.push_str(if self.shutting_down { "true" } else { "false" });
        out.push_str(",\"ready_count\":");
        push_dec_u64(out, ready_count as u64);
        out.push_str(",\"degraded_count\":");
        push_dec_u64(out, degraded_count as u64);
        out.push_str(",\"quarantined_count\":");
        push_dec_u64(out, quarantined_count as u64);
        out.push_str(",\"total_ticks\":");
        push_dec_u64(out, self.total_ticks);
        out.push_str(",\"total_faults\":");
        push_dec_u64(out, total_faults);
        out.push_str(",\"watchdog_timeouts\":");
        push_dec_u64(out, total_watchdog_timeouts);
        out.push_str(",\"critical_escalations\":");
        push_dec_u64(out, total_critical_escalations);
        out.push_str(",\"selftest_runs\":");
        push_dec_u64(out, selftest_runs);
        out.push_str(",\"last_selftest\":");
        match last_selftest {
            Some(rep) => rep.write_json_object(out),
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Zero-allocation steady-state variant of [`Self::status_json`] writing directly into
    /// caller-owned `out` after clearing it.
    pub fn status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&SupervisorSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        out.reserve(320);
        self.append_status_json_into(selftest_runs, last_selftest, out);
        out.push('\n');
    }

    /// Formats read-only JSON status for kernel diagnostics endpoints.
    pub fn status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&SupervisorSelftestReport>,
    ) -> String {
        let mut out = String::with_capacity(384);
        self.status_json_into(selftest_runs, last_selftest, &mut out);
        out
    }

    fn find_slot(&self, service_id: ServiceId) -> Option<usize> {
        let raw = usize::from(service_id.0);
        if raw < self.id_lut.len() {
            let idx = self.id_lut[raw];
            return (idx != u8::MAX).then_some(usize::from(idx));
        }
        self.id_index
            .binary_search_by_key(&service_id, |&(id, _)| id)
            .ok()
            .map(|pos| usize::from(self.id_index[pos].1))
    }

    fn handle_fault_slot(
        &mut self,
        idx: usize,
        fault: FaultKind,
        now_ms: u64,
        out: &mut [SupervisorAction],
        emitted: &mut usize,
    ) {
        let slot = &mut self.slots[idx];
        let service_id = slot.id;
        let tier = slot.tier;
        let restart = slot.restart;
        slot.total_faults = slot.total_faults.saturating_add(1);
        let restarts_in_window = slot.prune_and_record_fault(now_ms);

        if restarts_in_window >= restart.max_restarts_in_window {
            if tier == ServiceTier::BootCritical {
                slot.critical_escalations = slot.critical_escalations.saturating_add(1);
                push_action(
                    out,
                    emitted,
                    SupervisorAction::EscalateBootCriticalFault {
                        service_id,
                        fault,
                        restarts_in_window,
                    },
                );
                let delay = restart.backoff_for_streak(slot.crash_streak);
                slot.crash_streak = slot.crash_streak.saturating_add(1);
                let retry_at_ms = now_ms.saturating_add(delay);
                slot.state = ServiceState::BackoffWaiting { retry_at_ms };
                slot.state_entered_ms = now_ms;
                push_action(
                    out,
                    emitted,
                    SupervisorAction::ScheduleBackoff {
                        service_id,
                        retry_at_ms,
                        streak: slot.crash_streak,
                    },
                );
            } else {
                slot.quarantined = true;
                slot.quarantine_trips = slot.quarantine_trips.saturating_add(1);
                slot.state = ServiceState::QuarantinedCircuitOpen;
                slot.state_entered_ms = now_ms;
                push_action(
                    out,
                    emitted,
                    SupervisorAction::QuarantineService {
                        service_id,
                        restarts_in_window,
                    },
                );
            }
        } else {
            let delay = restart.backoff_for_streak(slot.crash_streak);
            slot.crash_streak = slot.crash_streak.saturating_add(1);
            let retry_at_ms = now_ms.saturating_add(delay);
            slot.state = ServiceState::BackoffWaiting { retry_at_ms };
            slot.state_entered_ms = now_ms;
            push_action(
                out,
                emitted,
                SupervisorAction::ScheduleBackoff {
                    service_id,
                    retry_at_ms,
                    streak: slot.crash_streak,
                },
            );
        }
    }

    fn reconcile_forward_into(
        &mut self,
        now_ms: u64,
        out: &mut [SupervisorAction],
        emitted: &mut usize,
    ) {
        let len = self.slots.len();
        let mut ready_mask = 0u64;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.state == ServiceState::Ready {
                ready_mask |= 1u64 << i;
            }
        }
        for idx in 0..len {
            let hard_mask = self.slots[idx].hard_dep_mask;
            if self.slots[idx].state == ServiceState::Ready && (ready_mask & hard_mask) == hard_mask
            {
                continue;
            }
            let mut permanent_hard_loss: Option<ServiceId> = None;
            let mut temporary_hard_loss: Option<ServiceId> = None;
            let mut soft_dep_starting = false;

            let dep_len = self.slots[idx].dep_len;
            for d_idx in 0..dep_len {
                let Some(dep) = self.slots[idx].deps[d_idx] else {
                    continue;
                };
                let dep_slot = &self.slots[dep.slot_idx];
                match dep.kind {
                    DependencyKind::HardRequires => match dep_slot.state {
                        ServiceState::Ready => {}
                        ServiceState::QuarantinedCircuitOpen | ServiceState::Stopping => {
                            if permanent_hard_loss.is_none() {
                                permanent_hard_loss = Some(dep.id);
                            }
                        }
                        ServiceState::Stopped if !dep_slot.enabled || dep_slot.manually_stopped => {
                            if permanent_hard_loss.is_none() {
                                permanent_hard_loss = Some(dep.id);
                            }
                        }
                        ServiceState::Stopped
                        | ServiceState::Starting
                        | ServiceState::BackoffWaiting { .. }
                        | ServiceState::Degraded => {
                            if temporary_hard_loss.is_none() {
                                temporary_hard_loss = Some(dep.id);
                            }
                        }
                    },
                    DependencyKind::SoftWants => {
                        if dep_slot.state == ServiceState::Starting {
                            soft_dep_starting = true;
                        }
                    }
                }
            }

            let sid = self.slots[idx].id;
            if let Some(lost_dep) = permanent_hard_loss {
                match self.slots[idx].state {
                    ServiceState::Ready | ServiceState::Starting | ServiceState::Degraded => {
                        self.slots[idx].state = ServiceState::Stopping;
                        self.slots[idx].state_entered_ms = now_ms;
                        ready_mask &= !(1u64 << idx);
                        push_action(
                            out,
                            emitted,
                            SupervisorAction::StopService {
                                service_id: sid,
                                reason: StopReason::HardDependencyLost(lost_dep),
                            },
                        );
                    }
                    ServiceState::BackoffWaiting { .. } => {
                        self.slots[idx].state = ServiceState::Stopped;
                        self.slots[idx].state_entered_ms = now_ms;
                    }
                    _ => {}
                }
                continue;
            }

            if let Some(restarting_dep) = temporary_hard_loss {
                if self.slots[idx].state == ServiceState::Ready {
                    self.slots[idx].state = ServiceState::Degraded;
                    self.slots[idx].state_entered_ms = now_ms;
                    ready_mask &= !(1u64 << idx);
                    push_action(
                        out,
                        emitted,
                        SupervisorAction::DegradeService {
                            service_id: sid,
                            dependency: restarting_dep,
                        },
                    );
                }
                continue;
            }

            // All HardRequires dependencies are Ready.
            match self.slots[idx].state {
                ServiceState::Degraded => {
                    self.slots[idx].state = ServiceState::Ready;
                    self.slots[idx].state_entered_ms = now_ms;
                    self.slots[idx].ready_since_ms = now_ms;
                    self.slots[idx].last_heartbeat_ms = now_ms;
                    ready_mask |= 1u64 << idx;
                    push_action(
                        out,
                        emitted,
                        SupervisorAction::RecoverService { service_id: sid },
                    );
                }
                ServiceState::Stopped
                    if self.slots[idx].enabled
                        && !self.slots[idx].quarantined
                        && !self.slots[idx].manually_stopped
                        && !soft_dep_starting =>
                {
                    self.slots[idx].state = ServiceState::Starting;
                    self.slots[idx].state_entered_ms = now_ms;
                    self.slots[idx].last_heartbeat_ms = now_ms;
                    self.slots[idx].total_starts = self.slots[idx].total_starts.saturating_add(1);
                    push_action(
                        out,
                        emitted,
                        SupervisorAction::StartService { service_id: sid },
                    );
                }
                ServiceState::BackoffWaiting { retry_at_ms }
                    if now_ms >= retry_at_ms
                        && self.slots[idx].enabled
                        && !self.slots[idx].quarantined
                        && !self.slots[idx].manually_stopped =>
                {
                    self.slots[idx].state = ServiceState::Starting;
                    self.slots[idx].state_entered_ms = now_ms;
                    self.slots[idx].last_heartbeat_ms = now_ms;
                    self.slots[idx].total_starts = self.slots[idx].total_starts.saturating_add(1);
                    push_action(
                        out,
                        emitted,
                        SupervisorAction::StartService { service_id: sid },
                    );
                }
                _ => {}
            }
        }
    }

    fn reconcile_shutdown_into(
        &mut self,
        now_ms: u64,
        out: &mut [SupervisorAction],
        emitted: &mut usize,
    ) {
        let len = self.slots.len();
        let mut has_active_dependent = 0u64;
        for dep_slot in &self.slots {
            if matches!(
                dep_slot.state,
                ServiceState::Stopped
                    | ServiceState::QuarantinedCircuitOpen
                    | ServiceState::BackoffWaiting { .. }
            ) {
                continue;
            }
            for dep in dep_slot.deps[..dep_slot.dep_len].iter().flatten() {
                has_active_dependent |= 1u64 << dep.slot_idx;
            }
        }

        for idx in (0..len).rev() {
            match self.slots[idx].state {
                ServiceState::BackoffWaiting { .. } => {
                    self.slots[idx].state = ServiceState::Stopped;
                    self.slots[idx].state_entered_ms = now_ms;
                    continue;
                }
                ServiceState::Ready | ServiceState::Starting | ServiceState::Degraded => {}
                _ => continue,
            }

            if (has_active_dependent & (1u64 << idx)) == 0 {
                let sid = self.slots[idx].id;
                self.slots[idx].state = ServiceState::Stopping;
                self.slots[idx].state_entered_ms = now_ms;
                push_action(
                    out,
                    emitted,
                    SupervisorAction::StopService {
                        service_id: sid,
                        reason: StopReason::ShutdownCascade,
                    },
                );
            }
        }
    }
}

fn encode_override_record(item: ServicePolicyOverride) -> [u8; 54] {
    let mut rec = [0u8; 54];
    rec[0..2].copy_from_slice(&item.service_id.0.to_le_bytes());
    let mut flags = 0u8;
    if item.enabled {
        flags |= OVERRIDE_FLAG_ENABLED;
    }
    if item.quarantined {
        flags |= OVERRIDE_FLAG_QUARANTINED;
    }
    rec[2] = flags;
    if let Some(wd) = item.watchdog {
        rec[3] = 1;
        rec[4..12].copy_from_slice(&wd.interval_ms.to_le_bytes());
        rec[12] = wd.max_missed_heartbeats;
        rec[13..21].copy_from_slice(&wd.startup_timeout_ms.to_le_bytes());
    }
    rec[21..29].copy_from_slice(&item.restart.base_backoff_ms.to_le_bytes());
    rec[29..37].copy_from_slice(&item.restart.max_backoff_ms.to_le_bytes());
    rec[37..45].copy_from_slice(&item.restart.crash_window_ms.to_le_bytes());
    rec[45] = item.restart.max_restarts_in_window;
    rec[46..54].copy_from_slice(&item.restart.healthy_reset_ms.to_le_bytes());
    rec
}

fn push_action(out: &mut [SupervisorAction], emitted: &mut usize, action: SupervisorAction) {
    if *emitted < out.len() {
        out[*emitted] = action;
        *emitted += 1;
    }
}

fn validate_spec(spec: &ServiceSpec) -> Result<(), SupervisorError> {
    if spec.id.0 == 0 {
        return Err(SupervisorError::InvalidServiceId);
    }
    if spec.name.is_empty()
        || spec.name.len() > MAX_SERVICE_NAME_BYTES
        || !spec
            .name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(SupervisorError::InvalidServiceName);
    }
    if spec.tier == ServiceTier::BootCritical && !spec.enabled {
        return Err(SupervisorError::CannotDisableBootCritical(spec.id));
    }
    if spec.dependencies.len() > MAX_DEPS_PER_SERVICE {
        return Err(SupervisorError::TooManyDependencies(spec.id));
    }
    if let Some(wd) = spec.watchdog {
        validate_watchdog(spec.id, wd)?;
    }
    validate_restart_policy(spec.id, spec.restart)?;
    Ok(())
}

fn validate_watchdog(id: ServiceId, wd: WatchdogConfig) -> Result<(), SupervisorError> {
    if wd.interval_ms == 0 || wd.max_missed_heartbeats == 0 || wd.startup_timeout_ms == 0 {
        return Err(SupervisorError::InvalidWatchdogConfig(id));
    }
    Ok(())
}

fn validate_restart_policy(id: ServiceId, restart: RestartPolicy) -> Result<(), SupervisorError> {
    if restart.base_backoff_ms == 0
        || restart.max_backoff_ms < restart.base_backoff_ms
        || restart.crash_window_ms == 0
        || restart.max_restarts_in_window == 0
        || usize::from(restart.max_restarts_in_window) > MAX_RESTART_HISTORY
        || restart.healthy_reset_ms == 0
    {
        return Err(SupervisorError::InvalidRestartPolicy(id));
    }
    Ok(())
}

/// Builds the canonical 10-service CranOS dependency topology spanning `BootCritical`,
/// `CoreSystem`, `InteractiveHost`, and `OnDemandHelper` tiers.
pub fn canonical_cranos_services() -> Vec<ServiceSpec> {
    let wd_fast = Some(WatchdogConfig {
        interval_ms: 500,
        max_missed_heartbeats: 3,
        startup_timeout_ms: 2_000,
    });
    let wd_std = Some(WatchdogConfig {
        interval_ms: 1_000,
        max_missed_heartbeats: 3,
        startup_timeout_ms: 5_000,
    });
    let default_restart = RestartPolicy::default();

    vec![
        ServiceSpec {
            id: ServiceId(1),
            name: String::from("storage-service"),
            tier: ServiceTier::BootCritical,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: wd_fast,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(2),
            name: String::from("gpu-service"),
            tier: ServiceTier::BootCritical,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: wd_fast,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(3),
            name: String::from("net-stack"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: wd_std,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(4),
            name: String::from("audio-host"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: wd_std,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(5),
            name: String::from("peripheral-driver-host"),
            tier: ServiceTier::OnDemandHelper,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: wd_std,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(6),
            name: String::from("wifi-host"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(3))],
            watchdog: wd_std,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(7),
            name: String::from("cranvr-host"),
            tier: ServiceTier::InteractiveHost,
            enabled: true,
            dependencies: vec![
                DependencyEdge::hard(ServiceId(2)),
                DependencyEdge::hard(ServiceId(4)),
                DependencyEdge::soft(ServiceId(3)),
            ],
            watchdog: wd_fast,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(8),
            name: String::from("llm-worker"),
            tier: ServiceTier::InteractiveHost,
            enabled: true,
            dependencies: vec![
                DependencyEdge::hard(ServiceId(2)),
                DependencyEdge::hard(ServiceId(1)),
            ],
            watchdog: wd_std,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(9),
            name: String::from("native-compiler-host"),
            tier: ServiceTier::OnDemandHelper,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(1))],
            watchdog: wd_std,
            restart: default_restart,
        },
        ServiceSpec {
            id: ServiceId(10),
            name: String::from("pkg-builder"),
            tier: ServiceTier::OnDemandHelper,
            enabled: true,
            dependencies: vec![
                DependencyEdge::hard(ServiceId(1)),
                DependencyEdge::hard(ServiceId(9)),
                DependencyEdge::soft(ServiceId(3)),
            ],
            watchdog: wd_std,
            restart: default_restart,
        },
    ]
}

/// Summary report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupervisorSelftestReport {
    /// `true` when every deterministic supervisor self-test check passed.
    pub passed: bool,
    /// Number of self-test checks that passed.
    pub checks_passed: u32,
    /// Total number of self-test checks executed.
    pub checks_total: u32,
    /// First failing check identifier, if any.
    pub failed_check: Option<&'static str>,
}

impl SupervisorSelftestReport {
    /// Writes this self-test report as a JSON object without trailing newline into `out`.
    pub fn write_json_object(&self, out: &mut String) {
        out.push_str("{\"passed\":");
        out.push_str(if self.passed { "true" } else { "false" });
        out.push_str(",\"checks_passed\":");
        push_dec_u64(out, u64::from(self.checks_passed));
        out.push_str(",\"checks_total\":");
        push_dec_u64(out, u64::from(self.checks_total));
        out.push_str(",\"failed_check\":");
        match self.failed_check {
            Some(name) => {
                out.push('"');
                out.push_str(name);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push('}');
    }

    /// Renders this report as a compact JSON object string without trailing newline.
    pub fn to_json_object(&self) -> String {
        let mut out = String::with_capacity(96);
        self.write_json_object(&mut out);
        out
    }
}

fn push_dec_u64(out: &mut String, mut val: u64) {
    const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
    if val < 10 {
        out.push((b'0' + val as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while val >= 100 {
        let rem = ((val % 100) as usize) * 2;
        val /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if val >= 10 {
        let rem = (val as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + val as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

type SelftestCheck = (&'static str, fn() -> bool);

/// Executes the built-in deterministic 6-check service supervisor verification suite.
pub fn run_selftest() -> SupervisorSelftestReport {
    let checks: [SelftestCheck; 6] = [
        ("dag_waves_and_reverse_shutdown", selftest_dag_waves),
        ("cycle_and_missing_dep_rejection", selftest_cycle_rejection),
        ("hard_cascade_vs_soft_isolation", selftest_hard_vs_soft),
        (
            "watchdog_backoff_and_healthy_reset",
            selftest_watchdog_backoff,
        ),
        ("circuit_breaker_vs_boot_critical", selftest_circuit_breaker),
        ("codec_crnsvc01_roundtrip_and_tamper", selftest_codec),
    ];

    let mut passed_count = 0u32;
    let mut first_failure = None;
    for (name, check) in checks {
        if check() {
            passed_count += 1;
        } else if first_failure.is_none() {
            first_failure = Some(name);
        }
    }
    let total = checks.len() as u32;
    SupervisorSelftestReport {
        passed: passed_count == total,
        checks_passed: passed_count,
        checks_total: total,
        failed_check: first_failure,
    }
}

fn selftest_dag_waves() -> bool {
    let specs = canonical_cranos_services();
    let Ok(dag) = ServiceDag::build(&specs) else {
        return false;
    };
    let waves = dag.compute_startup_waves();
    let shutdown = dag.compute_shutdown_order();
    let pos = |id: ServiceId| shutdown.iter().position(|&x| x == id);
    waves.len() == 3
        && waves[0].len() == 5
        && waves[1].len() == 4
        && waves[2].as_slice() == [ServiceId(10)]
        && shutdown.len() == 10
        && pos(ServiceId(10)) < pos(ServiceId(9))
        && pos(ServiceId(9)) < pos(ServiceId(1))
        && pos(ServiceId(7)) < pos(ServiceId(2))
        && pos(ServiceId(6)) < pos(ServiceId(3))
}

fn selftest_cycle_rejection() -> bool {
    let a = ServiceSpec {
        id: ServiceId(1),
        name: String::from("svc-a"),
        tier: ServiceTier::CoreSystem,
        enabled: true,
        dependencies: vec![DependencyEdge::hard(ServiceId(2))],
        watchdog: None,
        restart: RestartPolicy::default(),
    };
    let b = ServiceSpec {
        id: ServiceId(2),
        name: String::from("svc-b"),
        tier: ServiceTier::CoreSystem,
        enabled: true,
        dependencies: vec![DependencyEdge::hard(ServiceId(1))],
        watchdog: None,
        restart: RestartPolicy::default(),
    };
    let cycle_err = matches!(
        ServiceDag::build(&[a, b]),
        Err(SupervisorError::DependencyCycle(_))
    );

    let missing = ServiceSpec {
        id: ServiceId(3),
        name: String::from("svc-c"),
        tier: ServiceTier::CoreSystem,
        enabled: true,
        dependencies: vec![DependencyEdge::hard(ServiceId(99))],
        watchdog: None,
        restart: RestartPolicy::default(),
    };
    let missing_err = matches!(
        ServiceDag::build(&[missing]),
        Err(SupervisorError::MissingDependency {
            service: ServiceId(3),
            dependency: ServiceId(99),
        })
    );

    let disabled_crit = ServiceSpec {
        id: ServiceId(4),
        name: String::from("crit"),
        tier: ServiceTier::BootCritical,
        enabled: false,
        dependencies: Vec::new(),
        watchdog: None,
        restart: RestartPolicy::default(),
    };
    let crit_err = matches!(
        ServiceDag::build(&[disabled_crit]),
        Err(SupervisorError::CannotDisableBootCritical(ServiceId(4)))
    );

    cycle_err && missing_err && crit_err
}

fn selftest_hard_vs_soft() -> bool {
    let specs = vec![
        ServiceSpec {
            id: ServiceId(1),
            name: String::from("net"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: None,
            restart: RestartPolicy {
                max_restarts_in_window: 1,
                ..RestartPolicy::default()
            },
        },
        ServiceSpec {
            id: ServiceId(2),
            name: String::from("wifi"),
            tier: ServiceTier::CoreSystem,
            enabled: true,
            dependencies: vec![DependencyEdge::hard(ServiceId(1))],
            watchdog: None,
            restart: RestartPolicy::default(),
        },
        ServiceSpec {
            id: ServiceId(3),
            name: String::from("vr"),
            tier: ServiceTier::InteractiveHost,
            enabled: true,
            dependencies: vec![DependencyEdge::soft(ServiceId(1))],
            watchdog: None,
            restart: RestartPolicy::default(),
        },
    ];
    let Ok(mut sup) = ServiceSupervisor::from_specs(&specs) else {
        return false;
    };
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 16];
    let _ = sup.tick_into(0, &mut actions);
    if sup.report_ready(ServiceId(1), 10).is_err() {
        return false;
    }
    let _ = sup.tick_into(20, &mut actions);
    if sup.report_ready(ServiceId(2), 30).is_err() || sup.report_ready(ServiceId(3), 30).is_err() {
        return false;
    }
    let Ok(_) = sup.report_crash(ServiceId(1), -1, 40, &mut actions) else {
        return false;
    };
    sup.state(ServiceId(1)) == Some(ServiceState::QuarantinedCircuitOpen)
        && sup.state(ServiceId(2)) == Some(ServiceState::Stopping)
        && sup.state(ServiceId(3)) == Some(ServiceState::Ready)
}

fn selftest_watchdog_backoff() -> bool {
    let specs = vec![ServiceSpec {
        id: ServiceId(1),
        name: String::from("audio"),
        tier: ServiceTier::CoreSystem,
        enabled: true,
        dependencies: Vec::new(),
        watchdog: Some(WatchdogConfig {
            interval_ms: 100,
            max_missed_heartbeats: 3,
            startup_timeout_ms: 500,
        }),
        restart: RestartPolicy {
            base_backoff_ms: 50,
            max_backoff_ms: 400,
            crash_window_ms: 10_000,
            max_restarts_in_window: 5,
            healthy_reset_ms: 1_000,
        },
    }];
    let Ok(mut sup) = ServiceSupervisor::from_specs(&specs) else {
        return false;
    };
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 8];
    let _ = sup.tick_into(0, &mut actions);
    if sup.report_ready(ServiceId(1), 10).is_err() {
        return false;
    }
    // Miss 3 intervals (300ms): triggers WatchdogTimeout -> BackoffWaiting(310 + 50 = 360).
    let n = sup.tick_into(310, &mut actions);
    let timed_out = n >= 2
        && sup.state(ServiceId(1)) == Some(ServiceState::BackoffWaiting { retry_at_ms: 360 });
    let _ = sup.tick_into(360, &mut actions);
    if sup.report_ready(ServiceId(1), 370).is_err() {
        return false;
    }
    // Keep heartbeating past healthy_reset_ms (1000ms) -> crash streak resets to 0.
    for step in 1..=6u64 {
        let t = 370 + step * 200;
        if sup.report_heartbeat(ServiceId(1), t).is_err() {
            return false;
        }
        let _ = sup.tick_into(t, &mut actions);
    }
    timed_out
        && sup
            .snapshot(ServiceId(1))
            .is_some_and(|s| s.crash_streak == 0 && s.state == ServiceState::Ready)
}

fn selftest_circuit_breaker() -> bool {
    let specs = vec![
        ServiceSpec {
            id: ServiceId(1),
            name: String::from("storage"),
            tier: ServiceTier::BootCritical,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: None,
            restart: RestartPolicy {
                base_backoff_ms: 10,
                max_backoff_ms: 100,
                crash_window_ms: 5_000,
                max_restarts_in_window: 2,
                healthy_reset_ms: 10_000,
            },
        },
        ServiceSpec {
            id: ServiceId(2),
            name: String::from("helper"),
            tier: ServiceTier::OnDemandHelper,
            enabled: true,
            dependencies: Vec::new(),
            watchdog: None,
            restart: RestartPolicy {
                base_backoff_ms: 10,
                max_backoff_ms: 100,
                crash_window_ms: 5_000,
                max_restarts_in_window: 2,
                healthy_reset_ms: 10_000,
            },
        },
    ];
    let Ok(mut sup) = ServiceSupervisor::from_specs(&specs) else {
        return false;
    };
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 16];
    let _ = sup.tick_into(0, &mut actions);
    if sup.report_ready(ServiceId(1), 5).is_err() || sup.report_ready(ServiceId(2), 5).is_err() {
        return false;
    }
    let _ = sup.report_crash(ServiceId(1), 1, 10, &mut actions);
    let _ = sup.report_crash(ServiceId(2), 1, 10, &mut actions);
    let _ = sup.tick_into(20, &mut actions);
    if sup.report_ready(ServiceId(1), 25).is_err() || sup.report_ready(ServiceId(2), 25).is_err() {
        return false;
    }
    let Ok(n1) = sup.report_crash(ServiceId(1), 2, 30, &mut actions) else {
        return false;
    };
    let crit_escalated = actions[..n1].iter().any(|a| {
        matches!(
            a,
            SupervisorAction::EscalateBootCriticalFault {
                service_id: ServiceId(1),
                ..
            }
        )
    });
    let Ok(_) = sup.report_crash(ServiceId(2), 2, 30, &mut actions) else {
        return false;
    };
    let helper_quarantined = sup.state(ServiceId(2)) == Some(ServiceState::QuarantinedCircuitOpen);
    let bypass_denied = sup.report_ready(ServiceId(2), 35).is_err();
    let crit_not_quarantined =
        sup.state(ServiceId(1)) != Some(ServiceState::QuarantinedCircuitOpen);

    crit_escalated && crit_not_quarantined && helper_quarantined && bypass_denied
}

fn selftest_codec() -> bool {
    let Ok(mut sup) = ServiceSupervisor::from_specs(&canonical_cranos_services()) else {
        return false;
    };
    let mut actions = [SupervisorAction::StartService {
        service_id: ServiceId(1),
    }; 32];
    if sup
        .set_service_enabled(ServiceId(10), false, 10, &mut actions)
        .is_err()
    {
        return false;
    }
    let mut blob = sup.encode_policy();
    let (decoded, ok_good) = SupervisorPolicyOverlay::decode_or_default(&blob);
    let roundtrip = ok_good
        && decoded.overrides.len() == 10
        && decoded
            .overrides
            .iter()
            .any(|o| o.service_id == ServiceId(10) && !o.enabled);

    blob[8] ^= 0x01;
    let (fallback, ok_bad) = SupervisorPolicyOverlay::decode_or_default(&blob);
    roundtrip && !ok_bad && fallback.overrides.is_empty()
}
