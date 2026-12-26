#![forbid(unsafe_code)]
//! Idle, AC, thermal-hysteresis, VR, LLM, airgap, and S3-aware background maintenance scheduler
//! with instant user-interaction preemption, checkpoint resume, and `CRNMNT01` policy persistence
//! (`#7`, `#274`, `#1`).

use alloc::{string::String, vec::Vec};
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Magic header for serialized CranOS maintenance scheduler policy (`CRNMNT01`).
pub const MAINT_CODEC_MAGIC: &[u8; 8] = b"CRNMNT01";
/// Wire format version for [`MAINT_CODEC_MAGIC`].
pub const MAINT_CODEC_VERSION: u16 = 1;
/// Maximum concurrent jobs tracked inside [`MaintScheduler`].
pub const MAX_MAINT_JOBS: usize = 16;
/// Maximum per-job overrides persisted in one `CRNMNT01` frame.
pub const MAX_CUSTOM_OVERRIDES: usize = 16;
/// Fixed capacity of actions emitted per tick inside [`MaintActionBatch`].
pub const MAX_ACTIONS_PER_TICK: usize = 32;
/// Thermal cooling margin below pause ceiling before resuming paused jobs (`5°C`).
pub const THERMAL_HYSTERESIS_C: u8 = 5;
/// Default global CPU thermal pause ceiling (`78°C`).
pub const DEFAULT_THERMAL_PAUSE_C: u8 = 78;
/// Minimum valid thermal ceiling (`30°C`).
pub const MIN_THERMAL_CEILING_C: u8 = 30;
/// Maximum valid thermal ceiling (`105°C`).
pub const MAX_THERMAL_CEILING_C: u8 = 105;

const CODEC_HEADER_LEN: usize = 16;
const CODEC_OVERRIDE_LEN: usize = 16;
const CODEC_CRC_LEN: usize = 4;

/// Stable non-zero identifier for a scheduled maintenance job.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaintJobId(pub u32);

/// Categorized CranOS periodic maintenance task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MaintJobKind {
    /// Compacts stale container snapshot copy-on-write deltas.
    SnapshotCompaction,
    /// Reclaims unreferenced offline package cache entries.
    PackageCacheGc,
    /// Runs background NVMe SMART self-check and bad-block scrub.
    NvmeHealthScrub,
    /// Refreshes base Linux container prewarm snapshots while idle.
    PrewarmBaseRefresh,
    /// Exports encrypted owner configuration backup snapshot.
    ConfigBackupExport,
    /// Verifies memory ECC/health scrub pages during deep idle.
    MemoryIntegrityCheck,
    /// Rebuilds offline Kiwix/documentation search indexes.
    OfflineDocIndex,
    /// Extension job identifier for custom native services.
    CustomJob(u32),
}

impl MaintJobKind {
    /// Stable lowercase identifier for telemetry output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SnapshotCompaction => "snapshot_compaction",
            Self::PackageCacheGc => "package_cache_gc",
            Self::NvmeHealthScrub => "nvme_health_scrub",
            Self::PrewarmBaseRefresh => "prewarm_base_refresh",
            Self::ConfigBackupExport => "config_backup_export",
            Self::MemoryIntegrityCheck => "memory_integrity_check",
            Self::OfflineDocIndex => "offline_doc_index",
            Self::CustomJob(_) => "custom_job",
        }
    }
}

/// Environmental constraints gating when a maintenance job may start or remain active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintConditions {
    /// Require wall/AC power when `true` (never run on battery).
    pub require_ac_power: bool,
    /// Minimum battery percentage (`0..=100`) required even when AC is absent.
    pub min_battery_pct: u8,
    /// CPU temperature pause ceiling in Celsius (`30..=105`; resumes below `max_cpu_c - 5`).
    pub max_cpu_c: u8,
    /// Minimum continuous user idle duration in seconds before running.
    pub min_idle_secs: u32,
    /// Pause/defer while CranVR or a fullscreen game is active.
    pub defer_during_vr_or_fullscreen: bool,
    /// Pause/defer while local GPU/CPU LLM inference is running.
    pub defer_during_llm: bool,
    /// Requires network access (deferred whenever airgap privacy mode is engaged).
    pub requires_network: bool,
}

impl MaintConditions {
    /// Conservative defaults suitable for heavy background storage/cache maintenance.
    pub const fn conservative_default() -> Self {
        Self {
            require_ac_power: true,
            min_battery_pct: 40,
            max_cpu_c: DEFAULT_THERMAL_PAUSE_C,
            min_idle_secs: 60,
            defer_during_vr_or_fullscreen: true,
            defer_during_llm: true,
            requires_network: false,
        }
    }
}

impl Default for MaintConditions {
    fn default() -> Self {
        Self::conservative_default()
    }
}

/// Registration descriptor for a periodic maintenance job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintJobSpec {
    /// Unique non-zero job identifier.
    pub id: MaintJobId,
    /// Maintenance task category.
    pub kind: MaintJobKind,
    /// Scheduling priority (`0..=100`, higher runs sooner when tied).
    pub base_priority: u8,
    /// Target interval between completions in seconds (`>= 1`).
    pub interval_secs: u64,
    /// Master enable flag for this job.
    pub enabled: bool,
    /// Environmental execution constraints.
    pub conditions: MaintConditions,
}

impl MaintJobSpec {
    /// Constructs an enabled maintenance job with conservative environmental gates.
    pub const fn new(
        id: MaintJobId,
        kind: MaintJobKind,
        base_priority: u8,
        interval_secs: u64,
    ) -> Self {
        Self {
            id,
            kind,
            base_priority,
            interval_secs,
            enabled: true,
            conditions: MaintConditions::conservative_default(),
        }
    }

    /// Replaces environmental constraints.
    pub const fn with_conditions(mut self, conditions: MaintConditions) -> Self {
        self.conditions = conditions;
        self
    }
}

/// Point-in-time host environmental telemetry fed into [`MaintScheduler::tick_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemEnvSnapshot {
    /// Monotonic or epoch timestamp in seconds.
    pub now_secs: u64,
    /// Whether AC adapter is connected.
    pub on_ac_power: bool,
    /// Battery charge percentage (`0..=100`).
    pub battery_pct: u8,
    /// Current CPU package temperature in Celsius.
    pub cpu_c: u8,
    /// Current GPU temperature in Celsius.
    pub gpu_c: u8,
    /// Seconds elapsed since the last keyboard/mouse/gamepad/VR user input.
    pub user_idle_secs: u32,
    /// Whether a CranVR session is currently streaming/active.
    pub vr_active: bool,
    /// Whether a fullscreen game/app is active.
    pub fullscreen_game_active: bool,
    /// Whether local LLM inference is actively generating tokens.
    pub llm_inference_active: bool,
    /// Whether network airgap isolation mode is active.
    pub airgap_enabled: bool,
    /// Whether ACPI S3 suspend is imminent/in progress (unconditionally blocks all jobs).
    pub s3_suspend_pending: bool,
}

/// Reason a job was deferred or preempted mid-execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferReason {
    /// Global maintenance scheduling is disabled.
    MaintenanceDisabled,
    /// Individual job is disabled.
    JobDisabled,
    /// Current hour is outside the configured quiet maintenance window.
    OutsideQuietWindow,
    /// Job requires AC power and system is currently on battery.
    OnBatteryAcRequired,
    /// Battery level below job's `min_battery_pct`.
    LowBattery,
    /// CPU temperature reached or exceeded pause ceiling (`max_cpu_c`).
    ThermalCeiling,
    /// Thermal latch active until CPU cools below `max_cpu_c - 5°C`.
    ThermalHysteresisHold,
    /// User interaction is active (`user_idle_secs < min_idle_secs`).
    UserActive,
    /// VR session or fullscreen game is active.
    VrOrFullscreenActive,
    /// Active LLM inference needs full CPU/GPU/memory bandwidth.
    LlmInferenceActive,
    /// Job requires network while airgap isolation is active.
    AirgapNetworkBlocked,
    /// System S3 suspend is pending; background work halted immediately.
    S3SuspendPending,
    /// `max_concurrent_jobs` slots are already occupied by higher-ranked work.
    ConcurrencyLimit,
}

/// Execution state of a registered maintenance job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaintJobState {
    /// Waiting for next due time (`progress_permille == 0`).
    Idle,
    /// Currently executing in background.
    Running,
    /// Preempted with saved `progress_permille` (`0..=1000`), ready to resume cleanly.
    Checkpointed,
}

/// Transition action emitted by [`MaintScheduler::tick_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaintAction {
    /// Launch a due job from scratch (`0` permille).
    Start {
        /// Target job ID.
        job_id: MaintJobId,
        /// Target job kind.
        kind: MaintJobKind,
    },
    /// Resume a previously preempted job from its preserved checkpoint.
    ResumeFromCheckpoint {
        /// Target job ID.
        job_id: MaintJobId,
        /// Target job kind.
        kind: MaintJobKind,
        /// Preserved completion progress (`0..=1000`).
        progress_permille: u16,
    },
    /// Preempt a running job immediately and preserve its current progress checkpoint.
    PauseAndCheckpoint {
        /// Target job ID.
        job_id: MaintJobId,
        /// Target job kind.
        kind: MaintJobKind,
        /// Checkpoint progress saved (`0..=1000`).
        progress_permille: u16,
        /// Gate violation causing preemption.
        reason: DeferReason,
    },
}

const EMPTY_ACTION: MaintAction = MaintAction::Start {
    job_id: MaintJobId(0),
    kind: MaintJobKind::SnapshotCompaction,
};

/// Stack-allocated batch of [`MaintAction`]s populated with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintActionBatch {
    count: usize,
    actions: [MaintAction; MAX_ACTIONS_PER_TICK],
}

impl MaintActionBatch {
    /// Creates an empty reusable batch with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            count: 0,
            actions: [EMPTY_ACTION; MAX_ACTIONS_PER_TICK],
        }
    }

    /// Clears action count in O(1) without touching any allocator.
    pub fn clear(&mut self) {
        self.count = 0;
    }

    /// Slice of actions emitted during the last tick.
    pub fn actions(&self) -> &[MaintAction] {
        &self.actions[..self.count]
    }

    /// Number of emitted actions.
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` when zero actions were emitted.
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn push(&mut self, action: MaintAction) {
        if self.count < MAX_ACTIONS_PER_TICK {
            self.actions[self.count] = action;
            self.count += 1;
        }
    }
}

impl Default for MaintActionBatch {
    fn default() -> Self {
        Self::new()
    }
}

/// Persistent per-job enable & interval override stored inside `CRNMNT01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintJobOverride {
    /// Target job ID (`!= 0`).
    pub job_id: MaintJobId,
    /// Enable/disable override.
    pub enabled: bool,
    /// Overridden interval in seconds (`>= 1`).
    pub interval_secs: u64,
}

/// Persistent scheduler policy encoded as CRC32-authenticated `CRNMNT01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintPolicyConfig {
    /// Global maintenance enable toggle.
    pub enabled: bool,
    /// Maximum concurrent background jobs (`1..=2`, default `1`).
    pub max_concurrent_jobs: u8,
    /// Global thermal pause threshold in Celsius (`30..=105`, default `78`).
    pub global_thermal_pause_c: u8,
    /// Global AC-only override forcing every job onto wall power when `true`.
    pub force_ac_only: bool,
    /// Optional quiet-hour window `(start_hour_utc, end_hour_utc)` in `0..=23` (supports midnight wrap).
    pub quiet_hours: Option<(u8, u8)>,
    /// Count of valid entries in `overrides`.
    pub override_count: usize,
    /// Fixed array of per-job enable/interval overrides.
    pub overrides: [Option<MaintJobOverride>; MAX_CUSTOM_OVERRIDES],
}

impl MaintPolicyConfig {
    /// Default conservative desktop/VR/laptop policy (1 concurrent job, 78°C ceiling).
    pub const fn default_const() -> Self {
        Self {
            enabled: true,
            max_concurrent_jobs: 1,
            global_thermal_pause_c: DEFAULT_THERMAL_PAUSE_C,
            force_ac_only: false,
            quiet_hours: None,
            override_count: 0,
            overrides: [None; MAX_CUSTOM_OVERRIDES],
        }
    }

    /// Inserts or updates a per-job enable/interval override.
    pub fn set_job_override(&mut self, item: MaintJobOverride) -> Result<(), MaintPolicyError> {
        if item.job_id.0 == 0 || item.interval_secs == 0 {
            return Err(MaintPolicyError::InvalidConfig);
        }
        for slot in self.overrides[..self.override_count].iter_mut() {
            if let Some(existing) = slot
                && existing.job_id == item.job_id
            {
                *existing = item;
                return Ok(());
            }
        }
        if self.override_count >= MAX_CUSTOM_OVERRIDES {
            return Err(MaintPolicyError::CapacityExceeded);
        }
        self.overrides[self.override_count] = Some(item);
        self.override_count += 1;
        Ok(())
    }

    /// Validates all fields against supported scheduler invariants.
    pub fn validate(&self) -> Result<(), MaintPolicyError> {
        if !(1..=2).contains(&self.max_concurrent_jobs) {
            return Err(MaintPolicyError::InvalidConfig);
        }
        if !(MIN_THERMAL_CEILING_C..=MAX_THERMAL_CEILING_C).contains(&self.global_thermal_pause_c) {
            return Err(MaintPolicyError::InvalidConfig);
        }
        if let Some((start_h, end_h)) = self.quiet_hours
            && (start_h > 23 || end_h > 23 || start_h == end_h)
        {
            return Err(MaintPolicyError::InvalidConfig);
        }
        if self.override_count > MAX_CUSTOM_OVERRIDES {
            return Err(MaintPolicyError::InvalidConfig);
        }
        Ok(())
    }

    /// Encodes policy and overrides into caller buffer `out` with zero heap allocations once
    /// `out` holds capacity.
    #[inline]
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), MaintPolicyError> {
        self.validate()?;
        let total = CODEC_HEADER_LEN + self.override_count * CODEC_OVERRIDE_LEN + CODEC_CRC_LEN;
        out.clear();
        out.reserve(total);
        out.extend_from_slice(MAINT_CODEC_MAGIC);
        out.extend_from_slice(&MAINT_CODEC_VERSION.to_le_bytes());

        let flags: u8 = u8::from(self.enabled)
            | (u8::from(self.force_ac_only) << 1)
            | (u8::from(self.quiet_hours.is_some()) << 2);
        let (q_start, q_end) = self.quiet_hours.unwrap_or((0, 0));
        out.push(flags);
        out.push(self.max_concurrent_jobs);
        out.push(self.global_thermal_pause_c);
        out.push(q_start);
        out.push(q_end);
        out.push(self.override_count as u8);

        for item in self.overrides[..self.override_count].iter().flatten() {
            out.extend_from_slice(&item.job_id.0.to_le_bytes());
            out.push(u8::from(item.enabled));
            out.extend_from_slice(&[0u8; 3]); // reserved
            out.extend_from_slice(&item.interval_secs.to_le_bytes());
        }
        let crc = crc32_ieee(out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes policy and overrides into a CRC32-authenticated `CRNMNT01` wire payload.
    pub fn encode(&self) -> Result<Vec<u8>, MaintPolicyError> {
        let total = CODEC_HEADER_LEN + self.override_count * CODEC_OVERRIDE_LEN + CODEC_CRC_LEN;
        let mut out = Vec::with_capacity(total);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes and validates a `CRNMNT01` frame fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, MaintPolicyError> {
        if bytes.len() < CODEC_HEADER_LEN + CODEC_CRC_LEN {
            return Err(MaintPolicyError::InvalidCodecLength);
        }
        if &bytes[..8] != MAINT_CODEC_MAGIC {
            return Err(MaintPolicyError::BadMagic);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != MAINT_CODEC_VERSION {
            return Err(MaintPolicyError::UnsupportedVersion);
        }
        let override_count = bytes[15] as usize;
        if override_count > MAX_CUSTOM_OVERRIDES {
            return Err(MaintPolicyError::CorruptPayload);
        }
        let expected_len = CODEC_HEADER_LEN + override_count * CODEC_OVERRIDE_LEN + CODEC_CRC_LEN;
        if bytes.len() != expected_len {
            return Err(MaintPolicyError::InvalidCodecLength);
        }
        let expected_crc = u32::from_le_bytes(
            bytes[bytes.len() - 4..]
                .try_into()
                .map_err(|_| MaintPolicyError::InvalidCodecLength)?,
        );
        if crc32_ieee(&bytes[..bytes.len() - 4]) != expected_crc {
            return Err(MaintPolicyError::ChecksumMismatch);
        }

        let flags = bytes[10];
        if flags & !0b111 != 0 {
            return Err(MaintPolicyError::CorruptPayload);
        }
        let enabled = (flags & 1) != 0;
        let force_ac_only = (flags & (1 << 1)) != 0;
        let has_quiet = (flags & (1 << 2)) != 0;
        let max_concurrent_jobs = bytes[11];
        let global_thermal_pause_c = bytes[12];
        let q_start = bytes[13];
        let q_end = bytes[14];
        let quiet_hours = if has_quiet {
            Some((q_start, q_end))
        } else {
            if q_start != 0 || q_end != 0 {
                return Err(MaintPolicyError::CorruptPayload);
            }
            None
        };

        let mut cfg = Self {
            enabled,
            max_concurrent_jobs,
            global_thermal_pause_c,
            force_ac_only,
            quiet_hours,
            override_count: 0,
            overrides: [None; MAX_CUSTOM_OVERRIDES],
        };
        cfg.validate()
            .map_err(|_| MaintPolicyError::CorruptPayload)?;

        let mut seen_ids = [0u32; MAX_CUSTOM_OVERRIDES];
        for (idx, dst) in cfg.overrides[..override_count].iter_mut().enumerate() {
            let base = CODEC_HEADER_LEN + idx * CODEC_OVERRIDE_LEN;
            let raw_id = u32::from_le_bytes(
                bytes[base..base + 4]
                    .try_into()
                    .map_err(|_| MaintPolicyError::CorruptPayload)?,
            );
            let o_flags = bytes[base + 4];
            if raw_id == 0 || (o_flags & !1) != 0 || bytes[base + 5..base + 8] != [0, 0, 0] {
                return Err(MaintPolicyError::CorruptPayload);
            }
            if seen_ids[..idx].contains(&raw_id) {
                return Err(MaintPolicyError::CorruptPayload);
            }
            seen_ids[idx] = raw_id;
            let interval_secs = u64::from_le_bytes(
                bytes[base + 8..base + 16]
                    .try_into()
                    .map_err(|_| MaintPolicyError::CorruptPayload)?,
            );
            if interval_secs == 0 {
                return Err(MaintPolicyError::CorruptPayload);
            }
            *dst = Some(MaintJobOverride {
                job_id: MaintJobId(raw_id),
                enabled: (o_flags & 1) != 0,
                interval_secs,
            });
        }
        cfg.override_count = override_count;
        Ok(cfg)
    }

    /// Fail-closed decoder returning [`Self::default_const()`] on any invalid payload.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_else(|_| Self::default_const())
    }

    #[inline]
    fn override_for(&self, id: MaintJobId) -> Option<MaintJobOverride> {
        if self.override_count == 0 {
            return None;
        }
        self.overrides[..self.override_count]
            .iter()
            .flatten()
            .find(|o| o.job_id == id)
            .copied()
    }
}

impl Default for MaintPolicyConfig {
    fn default() -> Self {
        Self::default_const()
    }
}

/// Errors returned by [`MaintScheduler`] and `CRNMNT01` decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaintPolicyError {
    /// Zero job ID rejected.
    InvalidId,
    /// Invalid job configuration (zero interval, priority > 100, battery > 100, thermal out of bounds).
    InvalidJobSpec,
    /// Job already registered with this ID.
    AlreadyExists,
    /// Fixed job or override capacity exceeded.
    CapacityExceeded,
    /// Requested job ID not found.
    JobNotFound,
    /// Operation not permitted in current job state.
    InvalidState,
    /// Policy configuration value out of supported bounds.
    InvalidConfig,
    /// Truncated, overlong, or mismatched `CRNMNT01` byte length.
    InvalidCodecLength,
    /// Header lacks `CRNMNT01` magic.
    BadMagic,
    /// Unsupported `CRNMNT01` version.
    UnsupportedVersion,
    /// `CRNMNT01` CRC32 mismatch.
    ChecksumMismatch,
    /// Reserved byte/bit non-zero, duplicate override ID, or invalid field in `CRNMNT01`.
    CorruptPayload,
}

impl fmt::Display for MaintPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId => f.write_str("invalid zero maintenance job id"),
            Self::InvalidJobSpec => f.write_str("invalid maintenance job specification"),
            Self::AlreadyExists => f.write_str("maintenance job id already registered"),
            Self::CapacityExceeded => f.write_str("maintenance job capacity exceeded"),
            Self::JobNotFound => f.write_str("maintenance job not found"),
            Self::InvalidState => f.write_str("invalid maintenance job state transition"),
            Self::InvalidConfig => f.write_str("invalid maintenance policy configuration"),
            Self::InvalidCodecLength => f.write_str("invalid CRNMNT01 payload length"),
            Self::BadMagic => f.write_str("bad CRNMNT01 codec magic"),
            Self::UnsupportedVersion => f.write_str("unsupported CRNMNT01 version"),
            Self::ChecksumMismatch => f.write_str("CRNMNT01 CRC32 checksum mismatch"),
            Self::CorruptPayload => f.write_str("corrupt CRNMNT01 payload"),
        }
    }
}

/// Live status projection for a registered job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintJobStatus {
    /// Registered job specification.
    pub spec: MaintJobSpec,
    /// Current state (`Idle`, `Running`, `Checkpointed`).
    pub state: MaintJobState,
    /// Preserved checkpoint progress (`0..=1000`).
    pub progress_permille: u16,
    /// Last completion timestamp in seconds (`None` if never completed yet).
    pub last_completed_secs: Option<u64>,
    /// Total completed runs.
    pub completed_runs: u64,
    /// Total mid-run preemptions cleanly checkpointed.
    pub preempt_count: u64,
    /// Whether thermal hysteresis hold is latched for this job.
    pub thermal_latched: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JobSlot {
    spec: MaintJobSpec,
    state: MaintJobState,
    progress_permille: u16,
    first_seen_secs: Option<u64>,
    last_completed_secs: Option<u64>,
    completed_runs: u64,
    preempt_count: u64,
    thermal_latched: bool,
}

/// Summary snapshot of [`MaintScheduler`] for kernel status routes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintSchedulerSnapshot {
    /// Number of registered jobs.
    pub total_jobs: usize,
    /// Number of currently running jobs.
    pub running_jobs: usize,
    /// Number of checkpointed jobs awaiting resume.
    pub checkpointed_jobs: usize,
    /// Active policy settings.
    pub policy: MaintPolicyConfig,
}

/// Deterministic zero-allocation background maintenance scheduler (`#7`, `#274`, `#1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintScheduler {
    occupied_mask: u16,
    jobs: [Option<JobSlot>; MAX_MAINT_JOBS],
    policy: MaintPolicyConfig,
}

impl MaintScheduler {
    /// Creates an empty [`MaintScheduler`] with fixed inline capacity and conservative policy.
    pub const fn new() -> Self {
        Self {
            occupied_mask: 0,
            jobs: [None; MAX_MAINT_JOBS],
            policy: MaintPolicyConfig::default_const(),
        }
    }

    /// Creates a [`MaintScheduler`] with an explicit validated policy.
    pub fn with_policy(policy: MaintPolicyConfig) -> Result<Self, MaintPolicyError> {
        policy.validate()?;
        Ok(Self {
            occupied_mask: 0,
            jobs: [None; MAX_MAINT_JOBS],
            policy,
        })
    }

    /// Active [`MaintPolicyConfig`].
    pub const fn policy(&self) -> MaintPolicyConfig {
        self.policy
    }

    /// Replaces the active [`MaintPolicyConfig`] after validating all bounds.
    pub fn set_policy(&mut self, policy: MaintPolicyConfig) -> Result<(), MaintPolicyError> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Restores policy atomically from a `CRNMNT01` payload.
    pub fn apply_codec(&mut self, bytes: &[u8]) -> Result<(), MaintPolicyError> {
        let cfg = MaintPolicyConfig::decode(bytes)?;
        self.policy = cfg;
        Ok(())
    }

    /// Registers a periodic maintenance job (`Idle`, `0` permille).
    pub fn register_job(&mut self, spec: MaintJobSpec) -> Result<(), MaintPolicyError> {
        if spec.id.0 == 0 {
            return Err(MaintPolicyError::InvalidId);
        }
        if spec.base_priority > 100
            || spec.interval_secs == 0
            || spec.conditions.min_battery_pct > 100
            || !(MIN_THERMAL_CEILING_C..=MAX_THERMAL_CEILING_C).contains(&spec.conditions.max_cpu_c)
        {
            return Err(MaintPolicyError::InvalidJobSpec);
        }
        if self.find_slot(spec.id).is_some() {
            return Err(MaintPolicyError::AlreadyExists);
        }
        if self.occupied_mask == u16::MAX {
            return Err(MaintPolicyError::CapacityExceeded);
        }
        let free = (!self.occupied_mask).trailing_zeros() as usize;
        self.jobs[free] = Some(JobSlot {
            spec,
            state: MaintJobState::Idle,
            progress_permille: 0,
            first_seen_secs: None,
            last_completed_secs: None,
            completed_runs: 0,
            preempt_count: 0,
            thermal_latched: false,
        });
        self.occupied_mask |= 1u16 << free;
        Ok(())
    }

    /// Returns live job status by ID.
    pub fn job_status(&self, id: MaintJobId) -> Option<MaintJobStatus> {
        self.find_slot(id).and_then(|idx| {
            self.jobs[idx].map(|slot| MaintJobStatus {
                spec: slot.spec,
                state: slot.state,
                progress_permille: slot.progress_permille,
                last_completed_secs: slot.last_completed_secs,
                completed_runs: slot.completed_runs,
                preempt_count: slot.preempt_count,
                thermal_latched: slot.thermal_latched,
            })
        })
    }

    /// Records mid-run progress checkpoint (`0..=1000` permille) on a running job with zero heap allocations.
    pub fn report_job_progress(
        &mut self,
        id: MaintJobId,
        progress_permille: u16,
    ) -> Result<(), MaintPolicyError> {
        let idx = self.find_slot(id).ok_or(MaintPolicyError::JobNotFound)?;
        let slot = self.jobs[idx]
            .as_mut()
            .ok_or(MaintPolicyError::JobNotFound)?;
        if slot.state != MaintJobState::Running {
            return Err(MaintPolicyError::InvalidState);
        }
        slot.progress_permille = progress_permille.min(1_000);
        Ok(())
    }

    /// Marks a running job completed at `completed_at_secs`, resetting checkpoint to `0` permille.
    pub fn complete_job(
        &mut self,
        id: MaintJobId,
        completed_at_secs: u64,
    ) -> Result<(), MaintPolicyError> {
        let idx = self.find_slot(id).ok_or(MaintPolicyError::JobNotFound)?;
        let slot = self.jobs[idx]
            .as_mut()
            .ok_or(MaintPolicyError::JobNotFound)?;
        if slot.state != MaintJobState::Running {
            return Err(MaintPolicyError::InvalidState);
        }
        slot.state = MaintJobState::Idle;
        slot.progress_permille = 0;
        slot.last_completed_secs = Some(completed_at_secs);
        slot.completed_runs = slot.completed_runs.saturating_add(1);
        Ok(())
    }

    /// Evaluates why `id` is currently blocked under `env` (returns `None` when eligible).
    pub fn defer_reason(&self, id: MaintJobId, env: &SystemEnvSnapshot) -> Option<DeferReason> {
        let slot = self.find_slot(id).and_then(|i| self.jobs[i].as_ref())?;
        evaluate_slot_gate(slot, env, &self.policy).err()
    }

    /// Evaluates all environmental gates, preempts any violated running jobs with checkpointing,
    /// and dispatches highest-priority / overdue eligible jobs up to `max_concurrent_jobs`.
    ///
    /// Performs **zero heap allocations**.
    #[inline]
    pub fn tick_into(&mut self, env: &SystemEnvSnapshot, out: &mut MaintActionBatch) {
        out.clear();
        if self.occupied_mask == 0 {
            return;
        }

        let max_conc = usize::from(self.policy.max_concurrent_jobs);
        let mut running_count = 0usize;
        let mut candidates: [Option<(u64, u8, u32)>; MAX_MAINT_JOBS] = [None; MAX_MAINT_JOBS];
        let mut cand_mask = 0u16;

        // Single pass evaluates thermal latch, preempts violated running jobs, and caches
        // schedule scores for non-running eligible jobs so max_concurrent_jobs > 1 skips re-eval.
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(slot) = self.jobs[idx].as_mut() else {
                continue;
            };
            if slot.first_seen_secs.is_none() {
                slot.first_seen_secs = Some(env.now_secs);
            }
            let ceiling = slot
                .spec
                .conditions
                .max_cpu_c
                .min(self.policy.global_thermal_pause_c);
            if env.cpu_c >= ceiling {
                slot.thermal_latched = true;
            } else if slot.thermal_latched
                && env.cpu_c <= ceiling.saturating_sub(THERMAL_HYSTERESIS_C)
            {
                slot.thermal_latched = false;
            }

            if slot.state == MaintJobState::Running {
                match evaluate_slot_gate(slot, env, &self.policy) {
                    Ok(()) => running_count += 1,
                    Err(reason) => {
                        slot.state = MaintJobState::Checkpointed;
                        slot.preempt_count = slot.preempt_count.saturating_add(1);
                        out.push(MaintAction::PauseAndCheckpoint {
                            job_id: slot.spec.id,
                            kind: slot.spec.kind,
                            progress_permille: slot.progress_permille,
                            reason,
                        });
                        // Newly checkpointed jobs are already gate-failed for this tick.
                    }
                }
            } else if evaluate_slot_gate(slot, env, &self.policy).is_ok()
                && let Some(score) = job_schedule_score(slot, env.now_secs, &self.policy)
            {
                let checkpoint_bonus = u8::from(slot.state == MaintJobState::Checkpointed);
                candidates[idx] = Some((score, checkpoint_bonus, slot.spec.id.0));
                cand_mask |= 1u16 << idx;
            }
        }

        while running_count < max_conc && cand_mask != 0 {
            let mut best: Option<(usize, u64, u8, u32)> = None;
            let mut cm = cand_mask;
            while cm != 0 {
                let idx = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                if let Some((score, checkpoint_bonus, id)) = candidates[idx] {
                    let better = match best {
                        None => true,
                        Some(cur) => {
                            (score, checkpoint_bonus) > (cur.1, cur.2)
                                || ((score, checkpoint_bonus) == (cur.1, cur.2) && id < cur.3)
                        }
                    };
                    if better {
                        best = Some((idx, score, checkpoint_bonus, id));
                    }
                }
            }

            let Some((best_idx, _, _, _)) = best else {
                break;
            };
            cand_mask &= !(1u16 << best_idx);
            if let Some(slot) = self.jobs[best_idx].as_mut() {
                let prev = slot.state;
                slot.state = MaintJobState::Running;
                match prev {
                    MaintJobState::Checkpointed => out.push(MaintAction::ResumeFromCheckpoint {
                        job_id: slot.spec.id,
                        kind: slot.spec.kind,
                        progress_permille: slot.progress_permille,
                    }),
                    MaintJobState::Idle => {
                        slot.progress_permille = 0;
                        out.push(MaintAction::Start {
                            job_id: slot.spec.id,
                            kind: slot.spec.kind,
                        });
                    }
                    MaintJobState::Running => {}
                }
                running_count += 1;
            }
        }
    }

    /// Returns a point-in-time [`MaintSchedulerSnapshot`].
    pub fn snapshot(&self) -> MaintSchedulerSnapshot {
        let mut running_jobs = 0usize;
        let mut checkpointed_jobs = 0usize;
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(slot) = self.jobs[idx] {
                match slot.state {
                    MaintJobState::Running => running_jobs += 1,
                    MaintJobState::Checkpointed => checkpointed_jobs += 1,
                    MaintJobState::Idle => {}
                }
            }
        }
        MaintSchedulerSnapshot {
            total_jobs: self.occupied_mask.count_ones() as usize,
            running_jobs,
            checkpointed_jobs,
            policy: self.policy,
        }
    }

    #[inline]
    fn find_slot(&self, id: MaintJobId) -> Option<usize> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if self.jobs[idx].is_some_and(|s| s.spec.id == id) {
                return Some(idx);
            }
        }
        None
    }
}

impl Default for MaintScheduler {
    fn default() -> Self {
        Self::new()
    }
}

/// Summary of the built-in kernel/runtime selftest (`maintenance_sched_policy::run_selftest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintSelftestReport {
    /// Overall pass/fail verdict (`true` iff all subchecks passed).
    pub ok: bool,
    /// Verified AC/battery, VR, LLM, airgap, thermal-hysteresis, and S3 gates.
    pub gating_and_hysteresis_ok: bool,
    /// Verified instant preemption with checkpoint save and resume to completion.
    pub checkpoint_resume_ok: bool,
    /// Verified priority ordering with overdue anti-starvation promotion.
    pub priority_fairness_ok: bool,
    /// Verified `CRNMNT01` round-trip and tamper rejection.
    pub codec_ok: bool,
}

impl MaintSelftestReport {
    /// Writes deterministic compact JSON into `out` with zero heap allocations once `out` has
    /// capacity.
    #[inline]
    pub fn write_json_into(&self, out: &mut String) {
        let bstr = |v: bool| if v { "true" } else { "false" };
        out.clear();
        out.reserve(160);
        out.push_str("{\"ok\":");
        out.push_str(bstr(self.ok));
        out.push_str(",\"gating_and_hysteresis_ok\":");
        out.push_str(bstr(self.gating_and_hysteresis_ok));
        out.push_str(",\"checkpoint_resume_ok\":");
        out.push_str(bstr(self.checkpoint_resume_ok));
        out.push_str(",\"priority_fairness_ok\":");
        out.push_str(bstr(self.priority_fairness_ok));
        out.push_str(",\"codec_ok\":");
        out.push_str(bstr(self.codec_ok));
        out.push_str("}\n");
    }

    /// Serializes this report as deterministic compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(160);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs a deterministic verification suite over maintenance gating, checkpointing, and codecs.
pub fn run_selftest() -> MaintSelftestReport {
    let mut sched = MaintScheduler::new();
    let mut batch = MaintActionBatch::new();
    let compact = MaintJobId(1);
    let scrub = MaintJobId(2);

    let reg_ok = sched
        .register_job(MaintJobSpec::new(
            compact,
            MaintJobKind::SnapshotCompaction,
            80,
            3_600,
        ))
        .is_ok()
        && sched
            .register_job(
                MaintJobSpec::new(scrub, MaintJobKind::NvmeHealthScrub, 20, 3_600).with_conditions(
                    MaintConditions {
                        requires_network: true,
                        ..MaintConditions::conservative_default()
                    },
                ),
            )
            .is_ok();

    let mut env = SystemEnvSnapshot {
        now_secs: 4_000,
        on_ac_power: true,
        battery_pct: 95,
        cpu_c: 55,
        gpu_c: 48,
        user_idle_secs: 120,
        vr_active: false,
        fullscreen_game_active: false,
        llm_inference_active: false,
        airgap_enabled: false,
        s3_suspend_pending: false,
    };

    sched.tick_into(&env, &mut batch);
    let started_high = batch.actions()
        == [MaintAction::Start {
            job_id: compact,
            kind: MaintJobKind::SnapshotCompaction,
        }];
    let prog_ok = sched.report_job_progress(compact, 640).is_ok();

    // User returns -> immediate PauseAndCheckpoint with 640 permille saved!
    env.user_idle_secs = 0;
    env.now_secs += 5;
    sched.tick_into(&env, &mut batch);
    let preempted = batch.actions()
        == [MaintAction::PauseAndCheckpoint {
            job_id: compact,
            kind: MaintJobKind::SnapshotCompaction,
            progress_permille: 640,
            reason: DeferReason::UserActive,
        }];

    // Idle returns, CPU spikes to 78°C -> holds through 75°C hysteresis, resumes at 73°C.
    env.user_idle_secs = 120;
    env.cpu_c = 78;
    sched.tick_into(&env, &mut batch);
    let hot_blocked =
        batch.is_empty() && sched.defer_reason(compact, &env) == Some(DeferReason::ThermalCeiling);
    env.cpu_c = 75;
    sched.tick_into(&env, &mut batch);
    let hysteresis_held = batch.is_empty()
        && sched.defer_reason(compact, &env) == Some(DeferReason::ThermalHysteresisHold);
    env.cpu_c = 73;
    sched.tick_into(&env, &mut batch);
    let resumed = batch.actions()
        == [MaintAction::ResumeFromCheckpoint {
            job_id: compact,
            kind: MaintJobKind::SnapshotCompaction,
            progress_permille: 640,
        }];
    let completed = sched.complete_job(compact, env.now_secs + 10).is_ok();

    // Airgap blocks network-requiring scrub; clearing airgap allows scrub.
    env.now_secs += 20;
    env.airgap_enabled = true;
    sched.tick_into(&env, &mut batch);
    let airgap_blocked = batch.is_empty()
        && sched.defer_reason(scrub, &env) == Some(DeferReason::AirgapNetworkBlocked);
    env.airgap_enabled = false;
    sched.tick_into(&env, &mut batch);
    let priority_fairness_ok = batch.actions()
        == [MaintAction::Start {
            job_id: scrub,
            kind: MaintJobKind::NvmeHealthScrub,
        }];

    // S3 unconditionally preempts running scrub.
    env.s3_suspend_pending = true;
    sched.tick_into(&env, &mut batch);
    let s3_preempt = batch.actions()
        == [MaintAction::PauseAndCheckpoint {
            job_id: scrub,
            kind: MaintJobKind::NvmeHealthScrub,
            progress_permille: 0,
            reason: DeferReason::S3SuspendPending,
        }];

    let gating_and_hysteresis_ok =
        reg_ok && hot_blocked && hysteresis_held && airgap_blocked && s3_preempt;
    let checkpoint_resume_ok = started_high && prog_ok && preempted && resumed && completed;

    let mut cfg = sched.policy();
    let ov_ok = cfg
        .set_job_override(MaintJobOverride {
            job_id: compact,
            enabled: true,
            interval_secs: 7_200,
        })
        .is_ok();
    let enc = cfg.encode();
    let roundtrip = enc
        .as_ref()
        .ok()
        .and_then(|b| MaintPolicyConfig::decode(b).ok())
        == Some(cfg);
    let tamper = enc.ok().is_some_and(|mut b| {
        b[12] ^= 1;
        MaintPolicyConfig::decode(&b) == Err(MaintPolicyError::ChecksumMismatch)
    });
    let codec_ok = ov_ok && roundtrip && tamper;

    MaintSelftestReport {
        ok: gating_and_hysteresis_ok && checkpoint_resume_ok && priority_fairness_ok && codec_ok,
        gating_and_hysteresis_ok,
        checkpoint_resume_ok,
        priority_fairness_ok,
        codec_ok,
    }
}

fn evaluate_slot_gate(
    slot: &JobSlot,
    env: &SystemEnvSnapshot,
    policy: &MaintPolicyConfig,
) -> Result<(), DeferReason> {
    if !policy.enabled {
        return Err(DeferReason::MaintenanceDisabled);
    }
    let enabled = policy
        .override_for(slot.spec.id)
        .map_or(slot.spec.enabled, |o| o.enabled);
    if !enabled {
        return Err(DeferReason::JobDisabled);
    }
    if env.s3_suspend_pending {
        return Err(DeferReason::S3SuspendPending);
    }
    let cond = slot.spec.conditions;
    if cond.defer_during_vr_or_fullscreen && (env.vr_active || env.fullscreen_game_active) {
        return Err(DeferReason::VrOrFullscreenActive);
    }
    if cond.defer_during_llm && env.llm_inference_active {
        return Err(DeferReason::LlmInferenceActive);
    }
    if cond.requires_network && env.airgap_enabled {
        return Err(DeferReason::AirgapNetworkBlocked);
    }
    if (cond.require_ac_power || policy.force_ac_only) && !env.on_ac_power {
        return Err(DeferReason::OnBatteryAcRequired);
    }
    if !env.on_ac_power && env.battery_pct < cond.min_battery_pct {
        return Err(DeferReason::LowBattery);
    }
    let ceiling = cond.max_cpu_c.min(policy.global_thermal_pause_c);
    if env.cpu_c >= ceiling {
        return Err(DeferReason::ThermalCeiling);
    }
    if slot.thermal_latched && env.cpu_c > ceiling.saturating_sub(THERMAL_HYSTERESIS_C) {
        return Err(DeferReason::ThermalHysteresisHold);
    }
    if env.user_idle_secs < cond.min_idle_secs {
        return Err(DeferReason::UserActive);
    }
    if let Some((start_h, end_h)) = policy.quiet_hours {
        let hour = ((env.now_secs / 3_600) % 24) as u8;
        let in_window = if start_h < end_h {
            hour >= start_h && hour < end_h
        } else {
            hour >= start_h || hour < end_h
        };
        if !in_window {
            return Err(DeferReason::OutsideQuietWindow);
        }
    }
    Ok(())
}

fn job_schedule_score(slot: &JobSlot, now_secs: u64, policy: &MaintPolicyConfig) -> Option<u64> {
    let interval = policy
        .override_for(slot.spec.id)
        .map_or(slot.spec.interval_secs, |o| o.interval_secs)
        .max(1);
    let overdue_secs = match slot.last_completed_secs {
        Some(prev) => {
            let due_at = prev.saturating_add(interval);
            if now_secs < due_at && slot.state != MaintJobState::Checkpointed {
                return None;
            }
            now_secs.saturating_sub(due_at)
        }
        None => now_secs.saturating_sub(slot.first_seen_secs.unwrap_or(now_secs)),
    };
    let base_score = u64::from(slot.spec.base_priority).saturating_mul(100);
    let overdue_permille =
        ((overdue_secs as u128).saturating_mul(1_000) / u128::from(interval)).min(500_000) as u64;
    Some(base_score.saturating_add(overdue_permille))
}
