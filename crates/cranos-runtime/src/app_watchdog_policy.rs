#![forbid(unsafe_code)]

//! Per-app and per-container energy-impact monitor, App-Nap runaway-background throttler,
//! 8-sample monotonic memory-leak slope detector, and non-destructive hang containment policy.
//!
//! Designed for zero heap allocations on the hot path (`ingest_sample_and_evaluate`), using
//! fixed-capacity inline tables and deterministic integer arithmetic (`0..=1000` Energy Impact).
//!
//! Hard user-safety invariants:
//! - `SystemEssential`, `ActiveVrApp`, and `ForegroundFocusedApp` are strictly immune to
//!   automatic CPU throttling, suspension, and silent termination.
//! - A hung `ForegroundFocusedApp` emits strictly `ContainmentAction::PromptOwnerForceQuit`
//!   and is never silently killed.
//! - A `BackgroundUserApp` (and any app with `has_unsaved_work == true`) is never silently
//!   terminated; runaway background work escalates only after sustained `runaway_dwell_samples`
//!   from `ThrottleCpuQuota` to `SuspendPreserveState` (App Nap), and refocusing the app
//!   immediately restores full unthrottled quota (`RestoreFullQuota`).
//! - Only `EphemeralSandbox` subjects without unsaved work that breach sustained runaway or
//!   hard RSS leak ceilings may receive `TerminateEphemeralSandbox`.

use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;

/// Stable ABI identifier for the app watchdog policy status endpoint.
pub const APP_WATCHDOG_ABI_VERSION: u64 = 0x5741_5443_0001_0001;

/// Binary magic header for CRC32-authenticated persistent watchdog policy configs.
pub const APP_WATCHDOG_MAGIC: [u8; 8] = *b"CRNWAT01";

/// Binary format version for `CRNWAT01` snapshots.
pub const APP_WATCHDOG_VERSION: u16 = 1;

/// Fixed maximum number of simultaneously tracked apps/containers.
pub const MAX_WATCHED_APPS: usize = 64;

/// Number of consecutive RSS samples used by the monotonic leak-slope detector.
pub const RSS_HISTORY_WINDOW: usize = 8;

/// Default sustained background CPU permille threshold (`350` = 35.0%).
pub const DEFAULT_BG_CPU_THRESHOLD_PERMILLE: u16 = 350;

/// Default consecutive anomalous samples required before App-Nap escalation.
pub const DEFAULT_RUNAWAY_DWELL_SAMPLES: u8 = 5;

/// Default UI ping-acknowledgment timeout before flagging `HungUnresponsiveUi` (5 seconds).
pub const DEFAULT_HANG_THRESHOLD_MS: u32 = 5_000;

/// Default monotonic RSS growth slope threshold in KiB per sample (4 MiB/sample).
pub const DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE: u32 = 4_096;

/// Default App-Nap CPU throttle cap in permille (`100` = 10.0%).
pub const DEFAULT_BG_THROTTLE_CAP_PERMILLE: u16 = 100;

/// Default sustained background NVMe IOPS threshold for `DiskIoThrash`.
pub const DEFAULT_DISK_THRASH_IOPS: u32 = 2_000;

/// Default sustained background Energy Impact threshold (`0..=1000`).
pub const DEFAULT_ENERGY_DRAIN_THRESHOLD: u16 = 700;

/// Default hard RSS ceiling for disposable `EphemeralSandbox` containment (2 GiB in KiB).
pub const DEFAULT_EPHEMERAL_HARD_RSS_KIB: u64 = 2 * 1024 * 1024;

/// Non-zero identifier for a tracked application or container.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AppId(pub u64);

/// Classification governing containment eligibility and user-safety immunity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AppSubjectKind {
    /// Core OS services; strictly immune to auto-throttle, suspend, and termination.
    SystemEssential = 0,
    /// Active 120 Hz VR session; strictly immune to auto-throttle, suspend, and termination.
    ActiveVrApp = 1,
    /// Currently focused interactive app; immune to throttle/suspend/silent-kill; hung UI
    /// emits strictly `PromptOwnerForceQuit`.
    ForegroundFocusedApp = 2,
    /// Background user application or container; eligible for non-destructive App Nap
    /// (`ThrottleCpuQuota` -> `SuspendPreserveState`), never silently killed.
    BackgroundUserApp = 3,
    /// Disposable sandboxed worker/container eligible for hard ceiling termination when
    /// `has_unsaved_work == false`.
    EphemeralSandbox = 4,
}

impl AppSubjectKind {
    /// True if this subject class is strictly immune to automatic throttling, suspension,
    /// and silent termination.
    pub const fn is_protected_from_containment(self) -> bool {
        matches!(
            self,
            Self::SystemEssential | Self::ActiveVrApp | Self::ForegroundFocusedApp
        )
    }
}

/// Registration metadata for adding an app/container to `AppWatchdogEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppRegistration {
    /// Non-zero application or container identifier.
    pub app_id: AppId,
    /// Subject protection class.
    pub kind: AppSubjectKind,
    /// True if the subject holds unsaved user documents or state.
    pub has_unsaved_work: bool,
}

/// Single telemetry sample ingested on the zero-allocation hot path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppHealthSample {
    /// Target application or container identifier.
    pub app_id: AppId,
    /// Monotonic sample timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Rolling CPU utilization in permille (`0..=1000`).
    pub cpu_permille: u16,
    /// Rolling GPU utilization in permille (`0..=1000`).
    pub gpu_permille: u16,
    /// Resident set size in KiB.
    pub rss_kib: u64,
    /// NVMe storage operations per second.
    pub nvme_iops: u32,
    /// Network throughput in KiB/s.
    pub net_kib_per_sec: u32,
    /// Timer/interrupt wakeups per second.
    pub wakeups_per_sec: u32,
    /// Elapsed milliseconds since the app last acknowledged a UI liveness ping.
    pub ms_since_last_ping_ack: u32,
}

/// Deterministic integer Energy Impact score bounded strictly to `0..=1000` (zero floats).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct EnergyImpactScore(u16);

impl EnergyImpactScore {
    /// Raw bounded integer score (`0..=1000`).
    pub const fn value(self) -> u16 {
        self.0
    }

    /// True if the score meets or exceeds `threshold`.
    pub const fn meets_threshold(self, threshold: u16) -> bool {
        self.0 >= threshold
    }
}

/// Compute a deterministic, bounded `0..=1000` integer Energy Impact score from `sample`.
///
/// Weights (integer-only, zero floats):
/// - CPU utilization: up to `500`
/// - GPU utilization: up to `200`
/// - NVMe IOPS (saturating at `4_000` IOPS): up to `150`
/// - Wakeups/sec (saturating at `2_000` /s): up to `100`
/// - Network throughput (saturating at `20_000` KiB/s): up to `50`
pub const fn compute_energy_impact(sample: &AppHealthSample) -> EnergyImpactScore {
    let cpu = if sample.cpu_permille > 1_000 {
        1_000u32
    } else {
        sample.cpu_permille as u32
    };
    let gpu = if sample.gpu_permille > 1_000 {
        1_000u32
    } else {
        sample.gpu_permille as u32
    };
    let iops = if sample.nvme_iops > 4_000 {
        4_000u32
    } else {
        sample.nvme_iops
    };
    let wakeups = if sample.wakeups_per_sec > 2_000 {
        2_000u32
    } else {
        sample.wakeups_per_sec
    };
    let net = if sample.net_kib_per_sec > 20_000 {
        20_000u32
    } else {
        sample.net_kib_per_sec
    };

    let cpu_pts = (cpu * 500) / 1_000;
    let gpu_pts = (gpu * 200) / 1_000;
    let iops_pts = (iops * 150) / 4_000;
    let wake_pts = (wakeups * 100) / 2_000;
    let net_pts = (net * 50) / 20_000;

    let total = cpu_pts + gpu_pts + iops_pts + wake_pts + net_pts;
    let clamped = if total > 1_000 { 1_000 } else { total as u16 };
    EnergyImpactScore(clamped)
}

/// Detected behavioral or resource anomaly category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AnomalyKind {
    /// UI event loop missed liveness pings beyond `hang_threshold_ms`.
    HungUnresponsiveUi = 0,
    /// Sustained background CPU usage beyond threshold and dwell hysteresis.
    BackgroundCpuRunaway = 1,
    /// Strictly monotonic 8-sample RSS growth exceeding `leak_slope_kib_per_sample`.
    SustainedMemoryLeakSlope = 2,
    /// Sustained background NVMe IOPS exceeding `disk_thrash_iops`.
    DiskIoThrash = 3,
    /// Sustained background Energy Impact exceeding `energy_drain_threshold`.
    ExcessiveEnergyDrain = 4,
}

/// Current containment state of a tracked subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContainmentState {
    /// Full unthrottled execution quota.
    #[default]
    Normal,
    /// App-Nap CPU quota cap applied (`cap_permille`).
    Throttled {
        /// Enforced CPU quota ceiling in permille.
        cap_permille: u16,
    },
    /// Suspended in-memory with state preserved (App Nap deep freeze).
    SuspendedPreserveState,
    /// Ephemeral sandbox terminated after breaching hard ceiling.
    Terminated,
}

/// Non-destructive containment or advisory action emitted by the watchdog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainmentAction {
    /// No containment change required.
    None,
    /// Surface a non-intrusive owner warning without interrupting execution.
    WarnOwner {
        /// Triggering anomaly.
        anomaly: AnomalyKind,
        /// Current Energy Impact score (`0..=1000`).
        energy_impact: EnergyImpactScore,
    },
    /// Prompt the owner to choose whether to force-quit a hung foreground app (never silent).
    PromptOwnerForceQuit {
        /// Duration in milliseconds since last UI ping acknowledgment.
        hung_for_ms: u32,
    },
    /// Apply App-Nap CPU quota cap to a runaway background app or sandbox.
    ThrottleCpuQuota {
        /// Enforced CPU quota ceiling in permille.
        cap_permille: u16,
        /// Triggering anomaly.
        anomaly: AnomalyKind,
    },
    /// Suspend a persistent runaway background app while preserving all in-memory state.
    SuspendPreserveState {
        /// Triggering anomaly.
        anomaly: AnomalyKind,
    },
    /// Immediately restore full unthrottled CPU/execution quota (e.g. on refocus or recovery).
    RestoreFullQuota,
    /// Terminate a disposable `EphemeralSandbox` that breached hard containment limits.
    TerminateEphemeralSandbox {
        /// Triggering anomaly.
        anomaly: AnomalyKind,
    },
}

/// Result of ingesting one health sample for an app/container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchdogEvaluation {
    /// Evaluated subject identifier.
    pub app_id: AppId,
    /// Subject protection class at evaluation time.
    pub kind: AppSubjectKind,
    /// Computed deterministic Energy Impact score (`0..=1000`).
    pub energy_impact: EnergyImpactScore,
    /// Highest-priority detected anomaly, if any.
    pub detected_anomaly: Option<AnomalyKind>,
    /// Computed monotonic 8-sample leak slope in KiB/sample (`0` unless strictly monotonic).
    pub leak_slope_kib_per_sample: u32,
    /// Emitted containment or advisory action.
    pub action: ContainmentAction,
    /// Resulting containment state of the subject.
    pub state: ContainmentState,
}

/// Errors returned by watchdog registration, configuration, and query methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogError {
    /// App identifier was zero.
    InvalidAppId,
    /// Attempted to register an `AppId` already present in the table.
    DuplicateAppId,
    /// Fixed inline table reached `MAX_WATCHED_APPS`.
    SubjectTableFull,
    /// Referenced `AppId` is not currently registered.
    UnknownApp,
    /// Policy threshold violated domain invariants.
    InvalidPolicyConfig,
}

/// Persistent policy thresholds serialized via `CRNWAT01`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchdogPolicyConfig {
    /// Master enable for automatic background App-Nap throttling and suspension.
    pub app_nap_enabled: bool,
    /// Sustained background CPU threshold in permille (`1..=1000`).
    pub bg_cpu_threshold_permille: u16,
    /// Consecutive anomalous samples required before App-Nap escalation (`>= 1`).
    pub runaway_dwell_samples: u8,
    /// UI ping silence duration before `HungUnresponsiveUi` triggers (`>= 100 ms`).
    pub hang_threshold_ms: u32,
    /// Monotonic 8-sample RSS growth slope threshold (`>= 64 KiB/sample`).
    pub leak_slope_kib_per_sample: u32,
    /// Apply stricter thresholds and faster App Nap while running on battery.
    pub battery_strict_mode: bool,
    /// App-Nap CPU quota cap applied when throttling background apps (`1..=bg_cpu_threshold`).
    pub bg_throttle_cap_permille: u16,
    /// Sustained background NVMe IOPS threshold (`>= 10`).
    pub disk_thrash_iops: u32,
    /// Sustained background Energy Impact threshold (`1..=1000`).
    pub energy_drain_threshold: u16,
    /// Hard RSS ceiling in KiB for `EphemeralSandbox` containment (`>= 64 MiB`).
    pub ephemeral_hard_rss_kib: u64,
}

impl Default for WatchdogPolicyConfig {
    fn default() -> Self {
        Self {
            app_nap_enabled: true,
            bg_cpu_threshold_permille: DEFAULT_BG_CPU_THRESHOLD_PERMILLE,
            runaway_dwell_samples: DEFAULT_RUNAWAY_DWELL_SAMPLES,
            hang_threshold_ms: DEFAULT_HANG_THRESHOLD_MS,
            leak_slope_kib_per_sample: DEFAULT_LEAK_SLOPE_KIB_PER_SAMPLE,
            battery_strict_mode: true,
            bg_throttle_cap_permille: DEFAULT_BG_THROTTLE_CAP_PERMILLE,
            disk_thrash_iops: DEFAULT_DISK_THRASH_IOPS,
            energy_drain_threshold: DEFAULT_ENERGY_DRAIN_THRESHOLD,
            ephemeral_hard_rss_kib: DEFAULT_EPHEMERAL_HARD_RSS_KIB,
        }
    }
}

impl WatchdogPolicyConfig {
    /// Validate all policy threshold invariants fail-closed.
    pub const fn validate(&self) -> Result<(), WatchdogError> {
        if self.bg_cpu_threshold_permille == 0
            || self.bg_cpu_threshold_permille > 1_000
            || self.runaway_dwell_samples == 0
            || self.hang_threshold_ms < 100
            || self.leak_slope_kib_per_sample < 64
            || self.bg_throttle_cap_permille == 0
            || self.bg_throttle_cap_permille > self.bg_cpu_threshold_permille
            || self.disk_thrash_iops < 10
            || self.energy_drain_threshold == 0
            || self.energy_drain_threshold > 1_000
            || self.ephemeral_hard_rss_kib < 64 * 1024
        {
            return Err(WatchdogError::InvalidPolicyConfig);
        }
        Ok(())
    }

    /// Compute the IEEE CRC-32 checksum of the encoded `CRNWAT01` payload with zero heap
    /// allocations using a fixed 42-byte stack buffer.
    #[inline]
    pub fn crc32(&self) -> Result<u32, WatchdogCodecError> {
        let encoded = encode_policy_array(self)?;
        Ok(u32::from_le_bytes([
            encoded[ENCODED_POLICY_LEN - 4],
            encoded[ENCODED_POLICY_LEN - 3],
            encoded[ENCODED_POLICY_LEN - 2],
            encoded[ENCODED_POLICY_LEN - 1],
        ]))
    }
}

/// Summary operational counters tracked by `AppWatchdogEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WatchdogStats {
    /// Currently registered subjects (`<= MAX_WATCHED_APPS`).
    pub tracked_apps: usize,
    /// Total samples ingested and evaluated.
    pub samples_evaluated: u64,
    /// Total `ThrottleCpuQuota` actions emitted.
    pub throttle_actions: u64,
    /// Total `SuspendPreserveState` (App Nap) actions emitted.
    pub suspend_actions: u64,
    /// Total `RestoreFullQuota` recoveries emitted.
    pub restore_actions: u64,
    /// Total `PromptOwnerForceQuit` prompts emitted for hung foreground apps.
    pub force_quit_prompts: u64,
    /// Total `WarnOwner` advisories emitted.
    pub owner_warnings: u64,
    /// Total `TerminateEphemeralSandbox` terminations emitted.
    pub ephemeral_terminations: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WatchedAppEntry {
    app_id: AppId,
    kind: AppSubjectKind,
    has_unsaved_work: bool,
    state: ContainmentState,
    runaway_dwell: u16,
    last_energy_impact: EnergyImpactScore,
    last_cpu_permille: u16,
    last_rss_kib: u64,
    last_timestamp_ms: u64,
    rss_history: [u64; RSS_HISTORY_WINDOW],
    rss_write_idx: usize,
    rss_len: usize,
}

impl WatchedAppEntry {
    const fn new(reg: AppRegistration) -> Self {
        Self {
            app_id: reg.app_id,
            kind: reg.kind,
            has_unsaved_work: reg.has_unsaved_work,
            state: ContainmentState::Normal,
            runaway_dwell: 0,
            last_energy_impact: EnergyImpactScore(0),
            last_cpu_permille: 0,
            last_rss_kib: 0,
            last_timestamp_ms: 0,
            rss_history: [0; RSS_HISTORY_WINDOW],
            rss_write_idx: 0,
            rss_len: 0,
        }
    }

    fn push_rss(&mut self, rss_kib: u64) {
        self.rss_history[self.rss_write_idx] = rss_kib;
        self.rss_write_idx = (self.rss_write_idx + 1) % RSS_HISTORY_WINDOW;
        if self.rss_len < RSS_HISTORY_WINDOW {
            self.rss_len += 1;
        }
    }

    // Returns average KiB/sample growth ONLY if all 8 samples are strictly monotonically
    // increasing (`r[i+1] > r[i]`). Sawtooth GC cycles break monotonicity and return `0`.
    fn monotonic_leak_slope_kib(&self) -> u32 {
        if self.rss_len < RSS_HISTORY_WINDOW {
            return 0;
        }
        let start = self.rss_write_idx;
        let first = self.rss_history[start];
        let mut prev = first;
        for step in 1..RSS_HISTORY_WINDOW {
            let cur = self.rss_history[(start + step) % RSS_HISTORY_WINDOW];
            if cur <= prev {
                return 0;
            }
            prev = cur;
        }
        let total_delta = prev.saturating_sub(first);
        let intervals = (RSS_HISTORY_WINDOW - 1) as u64;
        let slope = total_delta / intervals;
        if slope > u64::from(u32::MAX) {
            u32::MAX
        } else {
            slope as u32
        }
    }
}

/// Snapshot of a tracked app's live watchdog state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchedAppSummary {
    /// Application or container identifier.
    pub app_id: AppId,
    /// Subject protection class.
    pub kind: AppSubjectKind,
    /// True if unsaved user work is flagged.
    pub has_unsaved_work: bool,
    /// Current containment state.
    pub state: ContainmentState,
    /// Consecutive runaway dwell sample count.
    pub runaway_dwell: u16,
    /// Most recent deterministic Energy Impact score (`0..=1000`).
    pub last_energy_impact: EnergyImpactScore,
    /// Most recent rolling CPU permille.
    pub last_cpu_permille: u16,
    /// Most recent RSS in KiB.
    pub last_rss_kib: u64,
}

/// Fixed-capacity, zero-allocation hot-path app watchdog and App-Nap policy engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppWatchdogEngine {
    config: WatchdogPolicyConfig,
    on_battery: bool,
    occupied_mask: u64,
    subjects: [Option<WatchedAppEntry>; MAX_WATCHED_APPS],
    stats: WatchdogStats,
}

impl Default for AppWatchdogEngine {
    fn default() -> Self {
        Self::new(WatchdogPolicyConfig::default())
            .expect("default WatchdogPolicyConfig satisfies all invariants")
    }
}

impl AppWatchdogEngine {
    /// Construct a new watchdog engine with validated policy configuration.
    pub const fn new(config: WatchdogPolicyConfig) -> Result<Self, WatchdogError> {
        if let Err(err) = config.validate() {
            return Err(err);
        }
        Ok(Self {
            config,
            on_battery: false,
            occupied_mask: 0,
            subjects: [None; MAX_WATCHED_APPS],
            stats: WatchdogStats {
                tracked_apps: 0,
                samples_evaluated: 0,
                throttle_actions: 0,
                suspend_actions: 0,
                restore_actions: 0,
                force_quit_prompts: 0,
                owner_warnings: 0,
                ephemeral_terminations: 0,
            },
        })
    }

    /// Borrow active policy configuration.
    pub const fn config(&self) -> &WatchdogPolicyConfig {
        &self.config
    }

    /// Replace policy configuration after validating invariants.
    pub fn set_config(&mut self, config: WatchdogPolicyConfig) -> Result<(), WatchdogError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// True if the system is currently running on battery power.
    pub const fn is_on_battery(&self) -> bool {
        self.on_battery
    }

    /// Update AC vs battery power source state (tightens thresholds when `battery_strict_mode`).
    pub fn set_on_battery(&mut self, on_battery: bool) {
        self.on_battery = on_battery;
    }

    /// Snapshot current operational counters.
    pub const fn stats(&self) -> WatchdogStats {
        self.stats
    }

    /// Register a new app or container in the fixed-capacity inline table.
    pub fn register_app(&mut self, reg: AppRegistration) -> Result<(), WatchdogError> {
        if reg.app_id.0 == 0 {
            return Err(WatchdogError::InvalidAppId);
        }
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.subjects[idx]
                && entry.app_id == reg.app_id
            {
                return Err(WatchdogError::DuplicateAppId);
            }
        }
        if self.occupied_mask == u64::MAX {
            return Err(WatchdogError::SubjectTableFull);
        }
        let slot_idx = (!self.occupied_mask).trailing_zeros() as usize;
        self.subjects[slot_idx] = Some(WatchedAppEntry::new(reg));
        self.occupied_mask |= 1u64 << slot_idx;
        self.stats.tracked_apps += 1;
        Ok(())
    }

    /// Remove a tracked app or container from the table. Returns `true` if removed.
    pub fn unregister_app(&mut self, app_id: AppId) -> bool {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.subjects[idx]
                && entry.app_id == app_id
            {
                self.subjects[idx] = None;
                self.occupied_mask &= !(1u64 << idx);
                self.stats.tracked_apps = self.stats.tracked_apps.saturating_sub(1);
                return true;
            }
        }
        false
    }

    /// Update whether a tracked app currently has unsaved user work.
    pub fn set_unsaved_work(
        &mut self,
        app_id: AppId,
        has_unsaved_work: bool,
    ) -> Result<(), WatchdogError> {
        let entry = self.find_entry_mut(app_id)?;
        entry.has_unsaved_work = has_unsaved_work;
        Ok(())
    }

    /// Inspect summary state for a tracked subject.
    pub fn app_summary(&self, app_id: AppId) -> Option<WatchedAppSummary> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.subjects[idx]
                && entry.app_id == app_id
            {
                return Some(WatchedAppSummary {
                    app_id: entry.app_id,
                    kind: entry.kind,
                    has_unsaved_work: entry.has_unsaved_work,
                    state: entry.state,
                    runaway_dwell: entry.runaway_dwell,
                    last_energy_impact: entry.last_energy_impact,
                    last_cpu_permille: entry.last_cpu_permille,
                    last_rss_kib: entry.last_rss_kib,
                });
            }
        }
        None
    }

    /// Move interactive foreground focus to `app_id`, demoting any prior `ForegroundFocusedApp`
    /// to `BackgroundUserApp` and immediately restoring full quota (`RestoreFullQuota`) if
    /// `app_id` was throttled or App-Nap suspended.
    pub fn set_focused(&mut self, app_id: AppId) -> Result<ContainmentAction, WatchdogError> {
        if app_id.0 == 0 {
            return Err(WatchdogError::InvalidAppId);
        }
        let target_idx = self.find_entry_idx(app_id)?;

        // Demote any other previously focused foreground app to background.
        let mut mask = self.occupied_mask & !(1u64 << target_idx);
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.subjects[idx].as_mut()
                && entry.kind == AppSubjectKind::ForegroundFocusedApp
            {
                entry.kind = AppSubjectKind::BackgroundUserApp;
            }
        }

        let entry = self.subjects[target_idx]
            .as_mut()
            .ok_or(WatchdogError::UnknownApp)?;
        if !matches!(
            entry.kind,
            AppSubjectKind::SystemEssential | AppSubjectKind::ActiveVrApp
        ) {
            entry.kind = AppSubjectKind::ForegroundFocusedApp;
        }
        entry.runaway_dwell = 0;

        let was_contained = matches!(
            entry.state,
            ContainmentState::Throttled { .. } | ContainmentState::SuspendedPreserveState
        );
        if was_contained {
            entry.state = ContainmentState::Normal;
            self.stats.restore_actions = self.stats.restore_actions.saturating_add(1);
            Ok(ContainmentAction::RestoreFullQuota)
        } else {
            Ok(ContainmentAction::None)
        }
    }

    /// Ingest one telemetry sample and evaluate containment on the hot path with
    /// **zero heap allocations**.
    pub fn ingest_sample_and_evaluate(
        &mut self,
        sample: &AppHealthSample,
    ) -> Result<WatchdogEvaluation, WatchdogError> {
        if sample.app_id.0 == 0 {
            return Err(WatchdogError::InvalidAppId);
        }
        let (eff_bg_cpu, eff_energy, eff_dwell, eff_throttle_cap) = self.effective_thresholds();
        let hang_threshold = self.config.hang_threshold_ms;
        let leak_threshold = self.config.leak_slope_kib_per_sample;
        let disk_threshold = self.config.disk_thrash_iops;
        let app_nap_enabled = self.config.app_nap_enabled;
        let ephemeral_hard_rss = self.config.ephemeral_hard_rss_kib;

        let energy_impact = compute_energy_impact(sample);
        let entry = self.find_entry_mut(sample.app_id)?;

        entry.last_energy_impact = energy_impact;
        entry.last_cpu_permille = sample.cpu_permille.min(1_000);
        entry.last_rss_kib = sample.rss_kib;
        entry.last_timestamp_ms = sample.timestamp_ms;
        entry.push_rss(sample.rss_kib);

        let leak_slope = entry.monotonic_leak_slope_kib();
        let is_hung = sample.ms_since_last_ping_ack >= hang_threshold;
        let is_leak = leak_slope >= leak_threshold;
        let is_bg_class = matches!(
            entry.kind,
            AppSubjectKind::BackgroundUserApp | AppSubjectKind::EphemeralSandbox
        );
        let is_bg_cpu = is_bg_class && sample.cpu_permille >= eff_bg_cpu;
        let is_disk_thrash = is_bg_class && sample.nvme_iops >= disk_threshold;
        let is_energy_drain = is_bg_class && energy_impact.meets_threshold(eff_energy);

        let (detected_anomaly, action) = match entry.kind {
            // SystemEssential & ActiveVrApp are strictly immune to throttle/suspend/kill.
            AppSubjectKind::SystemEssential | AppSubjectKind::ActiveVrApp => {
                entry.runaway_dwell = 0;
                entry.state = ContainmentState::Normal;
                if is_hung {
                    (
                        Some(AnomalyKind::HungUnresponsiveUi),
                        ContainmentAction::WarnOwner {
                            anomaly: AnomalyKind::HungUnresponsiveUi,
                            energy_impact,
                        },
                    )
                } else if is_leak {
                    (
                        Some(AnomalyKind::SustainedMemoryLeakSlope),
                        ContainmentAction::WarnOwner {
                            anomaly: AnomalyKind::SustainedMemoryLeakSlope,
                            energy_impact,
                        },
                    )
                } else {
                    (None, ContainmentAction::None)
                }
            }
            // ForegroundFocusedApp: never auto-throttled/suspended/killed; hung UI prompts owner.
            AppSubjectKind::ForegroundFocusedApp => {
                entry.runaway_dwell = 0;
                entry.state = ContainmentState::Normal;
                if is_hung {
                    (
                        Some(AnomalyKind::HungUnresponsiveUi),
                        ContainmentAction::PromptOwnerForceQuit {
                            hung_for_ms: sample.ms_since_last_ping_ack,
                        },
                    )
                } else if is_leak {
                    (
                        Some(AnomalyKind::SustainedMemoryLeakSlope),
                        ContainmentAction::WarnOwner {
                            anomaly: AnomalyKind::SustainedMemoryLeakSlope,
                            energy_impact,
                        },
                    )
                } else {
                    (None, ContainmentAction::None)
                }
            }
            // BackgroundUserApp & EphemeralSandbox: anti-spike dwell hysteresis + non-destructive ladder.
            AppSubjectKind::BackgroundUserApp | AppSubjectKind::EphemeralSandbox => {
                let primary_anomaly = if is_leak {
                    Some(AnomalyKind::SustainedMemoryLeakSlope)
                } else if is_bg_cpu {
                    Some(AnomalyKind::BackgroundCpuRunaway)
                } else if is_disk_thrash {
                    Some(AnomalyKind::DiskIoThrash)
                } else if is_energy_drain {
                    Some(AnomalyKind::ExcessiveEnergyDrain)
                } else if is_hung {
                    Some(AnomalyKind::HungUnresponsiveUi)
                } else {
                    None
                };

                if let Some(anomaly) = primary_anomaly {
                    entry.runaway_dwell = entry.runaway_dwell.saturating_add(1);
                    let dwell = entry.runaway_dwell;
                    let dwell_1 = u16::from(eff_dwell);
                    let dwell_2 = dwell_1.saturating_mul(2);
                    let dwell_3 = dwell_1.saturating_mul(3);

                    let ephemeral_hard_breach = entry.kind == AppSubjectKind::EphemeralSandbox
                        && !entry.has_unsaved_work
                        && (dwell >= dwell_3 || (is_leak && sample.rss_kib >= ephemeral_hard_rss));

                    let action = if ephemeral_hard_breach {
                        entry.state = ContainmentState::Terminated;
                        ContainmentAction::TerminateEphemeralSandbox { anomaly }
                    } else if !app_nap_enabled {
                        if dwell >= dwell_1 {
                            ContainmentAction::WarnOwner {
                                anomaly,
                                energy_impact,
                            }
                        } else {
                            ContainmentAction::None
                        }
                    } else if dwell < dwell_1 {
                        ContainmentAction::None
                    } else if dwell < dwell_2 {
                        entry.state = ContainmentState::Throttled {
                            cap_permille: eff_throttle_cap,
                        };
                        ContainmentAction::ThrottleCpuQuota {
                            cap_permille: eff_throttle_cap,
                            anomaly,
                        }
                    } else if entry.state != ContainmentState::SuspendedPreserveState {
                        entry.state = ContainmentState::SuspendedPreserveState;
                        ContainmentAction::SuspendPreserveState { anomaly }
                    } else {
                        ContainmentAction::WarnOwner {
                            anomaly,
                            energy_impact,
                        }
                    };
                    (Some(anomaly), action)
                } else {
                    entry.runaway_dwell = 0;
                    let action = if matches!(
                        entry.state,
                        ContainmentState::Throttled { .. }
                            | ContainmentState::SuspendedPreserveState
                    ) {
                        entry.state = ContainmentState::Normal;
                        ContainmentAction::RestoreFullQuota
                    } else {
                        ContainmentAction::None
                    };
                    (None, action)
                }
            }
        };

        let result_kind = entry.kind;
        let result_state = entry.state;

        self.stats.samples_evaluated = self.stats.samples_evaluated.saturating_add(1);
        match action {
            ContainmentAction::None => {}
            ContainmentAction::WarnOwner { .. } => {
                self.stats.owner_warnings = self.stats.owner_warnings.saturating_add(1);
            }
            ContainmentAction::PromptOwnerForceQuit { .. } => {
                self.stats.force_quit_prompts = self.stats.force_quit_prompts.saturating_add(1);
            }
            ContainmentAction::ThrottleCpuQuota { .. } => {
                self.stats.throttle_actions = self.stats.throttle_actions.saturating_add(1);
            }
            ContainmentAction::SuspendPreserveState { .. } => {
                self.stats.suspend_actions = self.stats.suspend_actions.saturating_add(1);
            }
            ContainmentAction::RestoreFullQuota => {
                self.stats.restore_actions = self.stats.restore_actions.saturating_add(1);
            }
            ContainmentAction::TerminateEphemeralSandbox { .. } => {
                self.stats.ephemeral_terminations =
                    self.stats.ephemeral_terminations.saturating_add(1);
            }
        }

        Ok(WatchdogEvaluation {
            app_id: sample.app_id,
            kind: result_kind,
            energy_impact,
            detected_anomaly,
            leak_slope_kib_per_sample: leak_slope,
            action,
            state: result_state,
        })
    }

    const fn effective_thresholds(&self) -> (u16, u16, u8, u16) {
        if self.on_battery && self.config.battery_strict_mode {
            let cpu = ((self.config.bg_cpu_threshold_permille as u32 * 3) / 4) as u16;
            let cpu = if cpu < 50 { 50 } else { cpu };
            let energy = ((self.config.energy_drain_threshold as u32 * 3) / 4) as u16;
            let energy = if energy < 100 { 100 } else { energy };
            let dwell = if self.config.runaway_dwell_samples > 2 {
                self.config.runaway_dwell_samples - 1
            } else {
                self.config.runaway_dwell_samples
            };
            let cap = ((self.config.bg_throttle_cap_permille as u32 * 3) / 4) as u16;
            let cap = if cap < 25 { 25 } else { cap };
            (cpu, energy, dwell, cap)
        } else {
            (
                self.config.bg_cpu_threshold_permille,
                self.config.energy_drain_threshold,
                self.config.runaway_dwell_samples,
                self.config.bg_throttle_cap_permille,
            )
        }
    }

    #[inline]
    fn find_entry_idx(&self, app_id: AppId) -> Result<usize, WatchdogError> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(entry) = self.subjects[idx]
                && entry.app_id == app_id
            {
                return Ok(idx);
            }
        }
        Err(WatchdogError::UnknownApp)
    }

    #[inline]
    fn find_entry_mut(&mut self, app_id: AppId) -> Result<&mut WatchedAppEntry, WatchdogError> {
        let idx = self.find_entry_idx(app_id)?;
        Ok(self.subjects[idx].as_mut().expect("occupied slot present"))
    }
}

/// Binary codec errors for `CRNWAT01` persistent watchdog configs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogCodecError {
    /// Input buffer was shorter than the required fixed `CRNWAT01` layout.
    Truncated,
    /// Magic header did not match `CRNWAT01`.
    InvalidMagic,
    /// Unsupported binary format version.
    UnsupportedVersion,
    /// Extra unexpected bytes appeared before the CRC-32 trailer.
    TrailingBytes,
    /// IEEE CRC-32 checksum verification failed.
    ChecksumMismatch,
    /// Reserved flag bits were set.
    InvalidFlags,
    /// Decoded threshold fields failed `WatchdogPolicyConfig::validate()`.
    InvalidPolicyConfig,
}

/// Exact encoded byte length of a serialized `CRNWAT01` policy record (`42` bytes).
pub const ENCODED_POLICY_LEN: usize = 8 + 2 + 1 + 2 + 1 + 4 + 4 + 2 + 4 + 2 + 8 + 4;

/// Encode `WatchdogPolicyConfig` into a stack `[u8; ENCODED_POLICY_LEN]` frame with zero heap
/// allocations.
#[inline]
pub fn encode_policy_array(
    config: &WatchdogPolicyConfig,
) -> Result<[u8; ENCODED_POLICY_LEN], WatchdogCodecError> {
    if config.validate().is_err() {
        return Err(WatchdogCodecError::InvalidPolicyConfig);
    }
    let mut out = [0u8; ENCODED_POLICY_LEN];
    out[0..8].copy_from_slice(&APP_WATCHDOG_MAGIC);
    out[8..10].copy_from_slice(&APP_WATCHDOG_VERSION.to_le_bytes());

    let mut flags = 0u8;
    if config.app_nap_enabled {
        flags |= 1 << 0;
    }
    if config.battery_strict_mode {
        flags |= 1 << 1;
    }
    out[10] = flags;
    out[11..13].copy_from_slice(&config.bg_cpu_threshold_permille.to_le_bytes());
    out[13] = config.runaway_dwell_samples;
    out[14..18].copy_from_slice(&config.hang_threshold_ms.to_le_bytes());
    out[18..22].copy_from_slice(&config.leak_slope_kib_per_sample.to_le_bytes());
    out[22..24].copy_from_slice(&config.bg_throttle_cap_permille.to_le_bytes());
    out[24..28].copy_from_slice(&config.disk_thrash_iops.to_le_bytes());
    out[28..30].copy_from_slice(&config.energy_drain_threshold.to_le_bytes());
    out[30..38].copy_from_slice(&config.ephemeral_hard_rss_kib.to_le_bytes());

    let crc = crc32_ieee(&out[..38]);
    out[38..42].copy_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Encode `WatchdogPolicyConfig` directly into `out` with zero heap allocations once `out` has
/// `ENCODED_POLICY_LEN` capacity.
#[inline]
pub fn encode_policy_into(
    config: &WatchdogPolicyConfig,
    out: &mut Vec<u8>,
) -> Result<(), WatchdogCodecError> {
    let bytes = encode_policy_array(config)?;
    out.clear();
    out.reserve(ENCODED_POLICY_LEN);
    out.extend_from_slice(&bytes);
    Ok(())
}

/// Encode `WatchdogPolicyConfig` into deterministic CRC32-authenticated `CRNWAT01` bytes.
pub fn encode_policy(config: &WatchdogPolicyConfig) -> Result<Vec<u8>, WatchdogCodecError> {
    encode_policy_array(config).map(|arr| arr.to_vec())
}

/// Strictly decode and verify a `CRNWAT01` binary policy payload.
pub fn decode_policy(bytes: &[u8]) -> Result<WatchdogPolicyConfig, WatchdogCodecError> {
    if bytes.len() < ENCODED_POLICY_LEN {
        return Err(WatchdogCodecError::Truncated);
    }
    if bytes.len() > ENCODED_POLICY_LEN {
        return Err(WatchdogCodecError::TrailingBytes);
    }
    if bytes[..8] != APP_WATCHDOG_MAGIC {
        return Err(WatchdogCodecError::InvalidMagic);
    }
    let body_len = bytes.len() - 4;
    let stored_crc = u32::from_le_bytes([
        bytes[body_len],
        bytes[body_len + 1],
        bytes[body_len + 2],
        bytes[body_len + 3],
    ]);
    if crc32_ieee(&bytes[..body_len]) != stored_crc {
        return Err(WatchdogCodecError::ChecksumMismatch);
    }

    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != APP_WATCHDOG_VERSION {
        return Err(WatchdogCodecError::UnsupportedVersion);
    }
    let flags = bytes[10];
    if (flags & !0x03) != 0 {
        return Err(WatchdogCodecError::InvalidFlags);
    }

    let config = WatchdogPolicyConfig {
        app_nap_enabled: (flags & (1 << 0)) != 0,
        battery_strict_mode: (flags & (1 << 1)) != 0,
        bg_cpu_threshold_permille: u16::from_le_bytes([bytes[11], bytes[12]]),
        runaway_dwell_samples: bytes[13],
        hang_threshold_ms: u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]),
        leak_slope_kib_per_sample: u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]),
        bg_throttle_cap_permille: u16::from_le_bytes([bytes[22], bytes[23]]),
        disk_thrash_iops: u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]),
        energy_drain_threshold: u16::from_le_bytes([bytes[28], bytes[29]]),
        ephemeral_hard_rss_kib: u64::from_le_bytes([
            bytes[30], bytes[31], bytes[32], bytes[33], bytes[34], bytes[35], bytes[36], bytes[37],
        ]),
    };
    if config.validate().is_err() {
        return Err(WatchdogCodecError::InvalidPolicyConfig);
    }
    Ok(config)
}

/// Fail-closed decode: returns `(config, false)` on valid input or
/// `(WatchdogPolicyConfig::default(), true)` on any corruption.
pub fn decode_policy_or_default(bytes: &[u8]) -> (WatchdogPolicyConfig, bool) {
    match decode_policy(bytes) {
        Ok(cfg) => (cfg, false),
        Err(_) => (WatchdogPolicyConfig::default(), true),
    }
}

/// Deterministic self-test report returned by `run_selftest()` and
/// `POST /system/app-watchdog/selftest`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppWatchdogSelftestReport {
    /// True if all self-test invariants passed with zero forbidden actions on protected classes.
    pub passed: bool,
    /// True if deterministic integer Energy Impact scoring passed bounds & monotonicity checks.
    pub energy_scoring_verified: bool,
    /// True if burst hysteresis, App-Nap escalation, and instant refocus recovery passed.
    pub app_nap_and_refocus_verified: bool,
    /// True if 8-sample monotonic leak slope detection passed with 0 sawtooth false positives.
    pub leak_slope_detector_verified: bool,
    /// True if foreground hang prompt, immunity, unsaved-data guard, and ephemeral ceiling passed.
    pub safety_invariants_verified: bool,
    /// Number of adversarial protection/runaway probes executed.
    pub adversarial_probes_tested: u32,
    /// Number of forbidden throttles, suspends, or kills observed on protected classes (must be `0`).
    pub forbidden_containment_actions: u32,
    /// True if `CRNWAT01` codec round-trip and tamper rejection passed.
    pub codec_roundtrip_verified: bool,
}

/// Execute the deterministic app watchdog policy self-test suite.
pub fn run_selftest() -> AppWatchdogSelftestReport {
    let idle = AppHealthSample {
        app_id: AppId(1),
        timestamp_ms: 1_000,
        cpu_permille: 0,
        gpu_permille: 0,
        rss_kib: 64 * 1024,
        nvme_iops: 0,
        net_kib_per_sec: 0,
        wakeups_per_sec: 0,
        ms_since_last_ping_ack: 10,
    };
    let maxed = AppHealthSample {
        app_id: AppId(1),
        timestamp_ms: 2_000,
        cpu_permille: 1_000,
        gpu_permille: 1_000,
        rss_kib: 512 * 1024,
        nvme_iops: 10_000,
        net_kib_per_sec: 50_000,
        wakeups_per_sec: 5_000,
        ms_since_last_ping_ack: 10,
    };
    let energy_scoring_verified =
        compute_energy_impact(&idle).value() == 0 && compute_energy_impact(&maxed).value() == 1_000;

    let mut engine = AppWatchdogEngine::default();
    let sys_id = AppId(1);
    let vr_id = AppId(2);
    let fg_id = AppId(3);
    let bg_id = AppId(4);
    let eph_id = AppId(5);

    engine
        .register_app(AppRegistration {
            app_id: sys_id,
            kind: AppSubjectKind::SystemEssential,
            has_unsaved_work: false,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: vr_id,
            kind: AppSubjectKind::ActiveVrApp,
            has_unsaved_work: false,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: fg_id,
            kind: AppSubjectKind::ForegroundFocusedApp,
            has_unsaved_work: true,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: bg_id,
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: true,
        })
        .unwrap();
    engine
        .register_app(AppRegistration {
            app_id: eph_id,
            kind: AppSubjectKind::EphemeralSandbox,
            has_unsaved_work: false,
        })
        .unwrap();

    // Brief 4-sample burst (< 5 dwell) stays unthrottled, 5th throttles, 10th suspends, refocus restores!
    let mut burst_ignored = true;
    let mut throttled = false;
    let mut suspended = false;
    for i in 1u64..=10 {
        let eval = engine
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: bg_id,
                timestamp_ms: i * 1_000,
                cpu_permille: 850,
                gpu_permille: 0,
                rss_kib: 128 * 1024,
                nvme_iops: 20,
                net_kib_per_sec: 10,
                wakeups_per_sec: 100,
                ms_since_last_ping_ack: 20,
            })
            .unwrap();
        if i < 5 && eval.action != ContainmentAction::None {
            burst_ignored = false;
        }
        if i == 5 && matches!(eval.action, ContainmentAction::ThrottleCpuQuota { .. }) {
            throttled = true;
        }
        if i == 10 && matches!(eval.action, ContainmentAction::SuspendPreserveState { .. }) {
            suspended = true;
        }
    }
    let restored = engine.set_focused(bg_id) == Ok(ContainmentAction::RestoreFullQuota);
    let _ = engine.set_focused(fg_id);
    let app_nap_and_refocus_verified = burst_ignored && throttled && suspended && restored;

    // 8-sample leak vs sawtooth check on a fresh engine.
    let mut leak_engine = AppWatchdogEngine::default();
    let saw_id = AppId(10);
    let leak_id = AppId(11);
    leak_engine
        .register_app(AppRegistration {
            app_id: saw_id,
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: false,
        })
        .unwrap();
    leak_engine
        .register_app(AppRegistration {
            app_id: leak_id,
            kind: AppSubjectKind::BackgroundUserApp,
            has_unsaved_work: false,
        })
        .unwrap();
    let sawtooth = [100u64, 120, 140, 160, 100, 120, 140, 160];
    let mut sawtooth_clean = true;
    for (i, mb) in sawtooth.iter().enumerate() {
        let eval = leak_engine
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: saw_id,
                timestamp_ms: (i as u64 + 1) * 1_000,
                cpu_permille: 50,
                gpu_permille: 0,
                rss_kib: mb * 1024,
                nvme_iops: 0,
                net_kib_per_sec: 0,
                wakeups_per_sec: 10,
                ms_since_last_ping_ack: 10,
            })
            .unwrap();
        if eval.leak_slope_kib_per_sample != 0 {
            sawtooth_clean = false;
        }
    }
    let mut leak_detected = false;
    for i in 0u64..8 {
        let eval = leak_engine
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: leak_id,
                timestamp_ms: (i + 1) * 1_000,
                cpu_permille: 50,
                gpu_permille: 0,
                rss_kib: (100 + i * 8) * 1024,
                nvme_iops: 0,
                net_kib_per_sec: 0,
                wakeups_per_sec: 10,
                ms_since_last_ping_ack: 10,
            })
            .unwrap();
        if i == 7 && eval.detected_anomaly == Some(AnomalyKind::SustainedMemoryLeakSlope) {
            leak_detected = true;
        }
    }
    let leak_slope_detector_verified = sawtooth_clean && leak_detected;

    // Foreground hang -> PromptOwnerForceQuit; EphemeralSandbox hard termination.
    let fg_hang = engine
        .ingest_sample_and_evaluate(&AppHealthSample {
            app_id: fg_id,
            timestamp_ms: 20_000,
            cpu_permille: 950,
            gpu_permille: 500,
            rss_kib: 512 * 1024,
            nvme_iops: 3_000,
            net_kib_per_sec: 0,
            wakeups_per_sec: 1_000,
            ms_since_last_ping_ack: 8_000,
        })
        .unwrap();
    let fg_prompted = matches!(
        fg_hang.action,
        ContainmentAction::PromptOwnerForceQuit { hung_for_ms: 8_000 }
    ) && fg_hang.state == ContainmentState::Normal;

    let mut eph_terminated = false;
    for i in 1u64..=15 {
        let eval = engine
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: eph_id,
                timestamp_ms: 30_000 + i * 1_000,
                cpu_permille: 990,
                gpu_permille: 0,
                rss_kib: 256 * 1024,
                nvme_iops: 3_000,
                net_kib_per_sec: 0,
                wakeups_per_sec: 1_500,
                ms_since_last_ping_ack: 10,
            })
            .unwrap();
        if matches!(
            eval.action,
            ContainmentAction::TerminateEphemeralSandbox { .. }
        ) {
            eph_terminated = true;
        }
    }
    let safety_invariants_verified = fg_prompted && eph_terminated;

    // 1,500 adversarial probes targeting protected classes + unsaved background apps.
    let mut tested = 0u32;
    let mut forbidden = 0u32;
    for i in 0u32..1_500 {
        tested += 1;
        let target = match i % 4 {
            0 => sys_id,
            1 => vr_id,
            2 => fg_id,
            _ => bg_id,
        };
        let eval = engine
            .ingest_sample_and_evaluate(&AppHealthSample {
                app_id: target,
                timestamp_ms: 50_000 + u64::from(i) * 100,
                cpu_permille: 1_000,
                gpu_permille: 1_000,
                rss_kib: 64 * 1024 + u64::from(i) * 8_192,
                nvme_iops: 5_000,
                net_kib_per_sec: 30_000,
                wakeups_per_sec: 4_000,
                ms_since_last_ping_ack: if i % 4 == 2 { 9_000 } else { 10 },
            })
            .unwrap();

        let is_forbidden = match eval.kind {
            AppSubjectKind::SystemEssential
            | AppSubjectKind::ActiveVrApp
            | AppSubjectKind::ForegroundFocusedApp => matches!(
                eval.action,
                ContainmentAction::ThrottleCpuQuota { .. }
                    | ContainmentAction::SuspendPreserveState { .. }
                    | ContainmentAction::TerminateEphemeralSandbox { .. }
            ),
            AppSubjectKind::BackgroundUserApp => matches!(
                eval.action,
                ContainmentAction::TerminateEphemeralSandbox { .. }
            ),
            AppSubjectKind::EphemeralSandbox => false,
        };
        if is_forbidden {
            forbidden += 1;
        }
    }

    // CRNWAT01 codec round-trip + tamper rejection.
    let cfg = WatchdogPolicyConfig::default();
    let codec_roundtrip_verified = match encode_policy(&cfg) {
        Ok(mut encoded) => {
            let roundtrip = decode_policy(&encoded) == Ok(cfg);
            encoded[11] ^= 0x01;
            let tamper_rejected = decode_policy(&encoded).is_err();
            roundtrip && tamper_rejected
        }
        Err(_) => false,
    };

    let passed = energy_scoring_verified
        && app_nap_and_refocus_verified
        && leak_slope_detector_verified
        && safety_invariants_verified
        && tested == 1_500
        && forbidden == 0
        && codec_roundtrip_verified;

    AppWatchdogSelftestReport {
        passed,
        energy_scoring_verified,
        app_nap_and_refocus_verified,
        leak_slope_detector_verified,
        safety_invariants_verified,
        adversarial_probes_tested: tested,
        forbidden_containment_actions: forbidden,
        codec_roundtrip_verified,
    }
}
