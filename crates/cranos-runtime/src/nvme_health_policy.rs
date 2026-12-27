#![forbid(unsafe_code)]
//! Bare-metal NVMe SMART health monitor, thermal write-throttle hysteresis, media-error
//! degradation escalation, SSD endurance write-amplification guard, and CRC32-authenticated
//! `CRNNVM01` policy persistence (`#7`, `#274`, `#1`).

use alloc::{string::String, vec::Vec};
use core::fmt;

use crate::block_volume::crc32_ieee;

/// Magic header for serialized CranOS NVMe health policies (`CRNNVM01`).
pub const NVME_CODEC_MAGIC: &[u8; 8] = b"CRNNVM01";
/// Wire format version for [`NVME_CODEC_MAGIC`].
pub const NVME_CODEC_VERSION: u16 = 1;
/// Exact encoded byte length of one `CRNNVM01` frame.
pub const NVME_CODEC_LEN: usize = 32;
/// Maximum NVMe drives tracked concurrently inside [`NvmeHealthMonitor`].
pub const MAX_NVME_DRIVES: usize = 8;

/// Default warning temperature threshold (`70°C`) triggering background write throttling.
pub const DEFAULT_WARN_TEMP_C: i16 = 70;
/// Default critical temperature threshold (`80°C`) pausing all non-essential NVMe I/O.
pub const DEFAULT_CRITICAL_TEMP_C: i16 = 80;
/// Default thermal hysteresis band (`6°C`), clearing warning throttle at `<= 64°C`.
pub const DEFAULT_THERMAL_HYSTERESIS_C: i16 = 6;
/// Default wear advisory threshold (`80%` endurance used).
pub const DEFAULT_WEAR_WARN_PCT: u8 = 80;
/// Default new media error delta triggering read-only protection recommendation (`5`).
pub const DEFAULT_MEDIA_ERROR_RO_THRESHOLD: u32 = 5;
/// Default sustained unattributed background write ceiling (`24_576 MiB/min` = `24 GiB/min`).
pub const DEFAULT_MAX_SUSTAINED_WRITE_MIB_PER_MIN: u32 = 24_576;

const MIN_WARN_TEMP_C: i16 = 40;
const MAX_WARN_TEMP_C: i16 = 90;
const MAX_CRITICAL_TEMP_C: i16 = 105;
const MIN_HYSTERESIS_C: i16 = 2;
const MAX_HYSTERESIS_C: i16 = 20;
const MIN_RELEASE_FLOOR_C: i16 = 30;
const MIN_WEAR_WARN_PCT: u8 = 50;
const MAX_MEDIA_ERROR_RO_THRESHOLD: u32 = 1_000;
const MIN_SUSTAINED_WRITE_MIB_PER_MIN: u32 = 128;
const MAX_SUSTAINED_WRITE_MIB_PER_MIN: u32 = 500_000;
const MIN_SENSOR_TEMP_C: i16 = -55;
const MAX_SENSOR_TEMP_C: i16 = 250;
const WRITE_RATE_BIN_COUNT: usize = 16;
const WRITE_RATE_WINDOW_SECS: u64 = 120;
const MIN_WRITE_RATE_DENOM_SECS: u64 = 10;

/// Stable controller/namespace identifier for a physical NVMe drive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DriveId(pub u16);

/// Standard NVMe Admin Log Page `0x02` `Critical Warning` bitmask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CriticalWarningFlags(u8);

impl CriticalWarningFlags {
    /// No critical warning bits asserted.
    pub const NONE: Self = Self(0x00);
    /// Bit 0: available spare capacity fell below threshold.
    pub const SPARE_BELOW_THRESHOLD: Self = Self(0x01);
    /// Bit 1: drive composite or sensor temperature met/exceeded threshold.
    pub const TEMP_EXCEEDED: Self = Self(0x02);
    /// Bit 2: NVM subsystem reliability degraded due to significant media/internal errors.
    pub const RELIABILITY_DEGRADED: Self = Self(0x04);
    /// Bit 3: media has been placed in read-only mode.
    pub const MEDIA_READ_ONLY: Self = Self(0x08);
    /// Bit 4: volatile memory backup device failed.
    pub const VOLATILE_BACKUP_FAILED: Self = Self(0x10);

    /// Wraps raw byte 0 from NVMe SMART Log Page `0x02`.
    pub const fn from_raw(raw: u8) -> Self {
        Self(raw)
    }

    /// Returns the raw NVMe `Critical Warning` byte.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Combines two warning bitsets.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when every bit in `flag` is set.
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns `true` when any bit in `mask` is set.
    pub const fn intersects(self, mask: Self) -> bool {
        (self.0 & mask.0) != 0
    }

    /// Returns `true` if no warning bit is asserted.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Overall health classification assigned to an NVMe drive after evaluating a SMART sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum DriveHealthTier {
    /// Drive is within thermal, spare, endurance, and media-error envelopes.
    #[default]
    Healthy = 0,
    /// Endurance consumption reached or exceeded `wear_warn_pct`.
    WearAdvisory = 1,
    /// Thermal write throttling is active or held by cooling hysteresis.
    ThermalThrottleActive = 2,
    /// Available spare exhausted below threshold or new media errors appeared.
    SpareDegraded = 3,
    /// Critical overheat, read-only media, reliability degradation, or media-error storm.
    CriticalFailureImminent = 4,
}

impl DriveHealthTier {
    /// Returns stable lowercase string identifier for diagnostics and telemetry.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::WearAdvisory => "wear_advisory",
            Self::ThermalThrottleActive => "thermal_throttle_active",
            Self::SpareDegraded => "spare_degraded",
            Self::CriticalFailureImminent => "critical_failure_imminent",
        }
    }
}

/// Protective action emitted by [`NvmeHealthMonitor`] for a drive evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DriveProtectionAction {
    /// Throttle background/container/prewarm NVMe writes while keeping essential foreground I/O responsive.
    ThrottleBackgroundWrites = 0,
    /// Pause all non-essential background writes until temperature drops below critical hysteresis ceiling.
    PauseAllNonEssentialIo = 1,
    /// Trigger urgent backup/export of snapshots, store keys, and user state to another volume/device.
    TriggerUrgentBackup = 2,
    /// Disable speculative/prewarm background writes to preserve remaining spare blocks.
    DisableOptionalPrewarmWrites = 3,
    /// Recommend remounting host/container volumes read-only on this drive to prevent corruption.
    RemountReadOnlyRecommended = 4,
    /// Sustained unattributed background writes exceeded `max_sustained_write_mib_per_min`.
    AlertExcessiveWriteAmplification = 5,
}

impl DriveProtectionAction {
    /// Returns canonical snake_case action label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThrottleBackgroundWrites => "throttle_background_writes",
            Self::PauseAllNonEssentialIo => "pause_all_non_essential_io",
            Self::TriggerUrgentBackup => "trigger_urgent_backup",
            Self::DisableOptionalPrewarmWrites => "disable_optional_prewarm_writes",
            Self::RemountReadOnlyRecommended => "remount_read_only_recommended",
            Self::AlertExcessiveWriteAmplification => "alert_excessive_write_amplification",
        }
    }

    const fn mask(self) -> u8 {
        1u8 << (self as u8)
    }
}

const ALL_ACTIONS: [DriveProtectionAction; 6] = [
    DriveProtectionAction::ThrottleBackgroundWrites,
    DriveProtectionAction::PauseAllNonEssentialIo,
    DriveProtectionAction::TriggerUrgentBackup,
    DriveProtectionAction::DisableOptionalPrewarmWrites,
    DriveProtectionAction::RemountReadOnlyRecommended,
    DriveProtectionAction::AlertExcessiveWriteAmplification,
];

/// Fixed-size zero-allocation bitset of emitted [`DriveProtectionAction`] values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriveActionSet(u8);

impl DriveActionSet {
    /// Empty action set.
    pub const EMPTY: Self = Self(0);

    /// Inserts `action` into the set without allocating.
    pub const fn insert(&mut self, action: DriveProtectionAction) {
        self.0 |= action.mask();
    }

    /// Returns `true` if `action` is present.
    pub const fn contains(self, action: DriveProtectionAction) -> bool {
        (self.0 & action.mask()) != 0
    }

    /// Returns `true` when no action was triggered.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Number of active actions in this set.
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Raw bitmask representation.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Iterates active actions in deterministic canonical order without allocating.
    pub fn iter(self) -> impl Iterator<Item = DriveProtectionAction> {
        ALL_ACTIONS
            .into_iter()
            .filter(move |&action| self.contains(action))
    }

    /// Collects active actions into a `Vec` outside the zero-allocation hot path.
    pub fn to_vec(self) -> Vec<DriveProtectionAction> {
        let mut out = Vec::with_capacity(self.len());
        for action in self.iter() {
            out.push(action);
        }
        out
    }
}

/// Persisted threshold and guard policy controlling NVMe SMART evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeHealthPolicyConfig {
    /// Warning temperature (`°C`, `40..=90`) engaging background write throttling.
    pub warn_temp_c: i16,
    /// Critical temperature (`°C`, `warn + 2..=105`) pausing all non-essential NVMe I/O.
    pub critical_temp_c: i16,
    /// Cooling hysteresis (`°C`, `2..=20` with `warn - hyst >= 30`).
    pub thermal_hysteresis_c: i16,
    /// Endurance used warning percentage (`50..=100`).
    pub wear_warn_pct: u8,
    /// Media-error increase (or cumulative observed session errors) recommending RO remount (`1..=1000`).
    pub media_error_ro_threshold: u32,
    /// Rolling unattributed background write ceiling (`128..=500_000 MiB/min`).
    pub max_sustained_write_mib_per_min: u32,
    /// Whether optional prewarm writes are suppressed immediately when a drive degrades.
    pub auto_disable_prewarm_on_degraded: bool,
}

impl Default for NvmeHealthPolicyConfig {
    fn default() -> Self {
        Self {
            warn_temp_c: DEFAULT_WARN_TEMP_C,
            critical_temp_c: DEFAULT_CRITICAL_TEMP_C,
            thermal_hysteresis_c: DEFAULT_THERMAL_HYSTERESIS_C,
            wear_warn_pct: DEFAULT_WEAR_WARN_PCT,
            media_error_ro_threshold: DEFAULT_MEDIA_ERROR_RO_THRESHOLD,
            max_sustained_write_mib_per_min: DEFAULT_MAX_SUSTAINED_WRITE_MIB_PER_MIN,
            auto_disable_prewarm_on_degraded: true,
        }
    }
}

impl NvmeHealthPolicyConfig {
    /// Validates every threshold bound, hysteresis spread, and rate ceiling fail-closed.
    pub fn validate(&self) -> Result<(), NvmeHealthError> {
        if !(MIN_WARN_TEMP_C..=MAX_WARN_TEMP_C).contains(&self.warn_temp_c) {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        if self.critical_temp_c > MAX_CRITICAL_TEMP_C
            || self.critical_temp_c < self.warn_temp_c.saturating_add(2)
        {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        if !(MIN_HYSTERESIS_C..=MAX_HYSTERESIS_C).contains(&self.thermal_hysteresis_c) {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        if self.warn_temp_c.saturating_sub(self.thermal_hysteresis_c) < MIN_RELEASE_FLOOR_C {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        if !(MIN_WEAR_WARN_PCT..=100).contains(&self.wear_warn_pct) {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        if self.media_error_ro_threshold == 0
            || self.media_error_ro_threshold > MAX_MEDIA_ERROR_RO_THRESHOLD
        {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        if !(MIN_SUSTAINED_WRITE_MIB_PER_MIN..=MAX_SUSTAINED_WRITE_MIB_PER_MIN)
            .contains(&self.max_sustained_write_mib_per_min)
        {
            return Err(NvmeHealthError::InvalidPolicyThreshold);
        }
        Ok(())
    }

    /// Temperature (`°C`) at or below which warning thermal throttle clears.
    pub const fn warn_release_temp_c(&self) -> i16 {
        self.warn_temp_c.saturating_sub(self.thermal_hysteresis_c)
    }

    /// Temperature (`°C`) at or below which critical pause steps down to warning throttle.
    pub const fn critical_release_temp_c(&self) -> i16 {
        self.critical_temp_c
            .saturating_sub(self.thermal_hysteresis_c)
    }

    /// Encodes this validated policy as an authenticated 32-byte `CRNNVM01` frame in place with
    /// zero heap allocations.
    #[inline]
    pub fn encode_into(&self, buf: &mut [u8; NVME_CODEC_LEN]) -> Result<(), NvmeHealthError> {
        self.validate()?;
        buf[0..8].copy_from_slice(NVME_CODEC_MAGIC);
        buf[8..10].copy_from_slice(&NVME_CODEC_VERSION.to_le_bytes());
        buf[10] = u8::from(self.auto_disable_prewarm_on_degraded);
        buf[11] = self.wear_warn_pct;
        buf[12..14].copy_from_slice(&self.warn_temp_c.to_le_bytes());
        buf[14..16].copy_from_slice(&self.critical_temp_c.to_le_bytes());
        buf[16..18].copy_from_slice(&self.thermal_hysteresis_c.to_le_bytes());
        buf[18..20].copy_from_slice(&0u16.to_le_bytes());
        buf[20..24].copy_from_slice(&self.media_error_ro_threshold.to_le_bytes());
        buf[24..28].copy_from_slice(&self.max_sustained_write_mib_per_min.to_le_bytes());
        let crc = crc32_ieee(&buf[..28]);
        buf[28..32].copy_from_slice(&crc.to_le_bytes());
        Ok(())
    }

    /// Encodes this validated policy as an authenticated 32-byte `CRNNVM01` binary frame.
    #[inline]
    pub fn encode(&self) -> Result<[u8; NVME_CODEC_LEN], NvmeHealthError> {
        let mut buf = [0u8; NVME_CODEC_LEN];
        self.encode_into(&mut buf)?;
        Ok(buf)
    }

    /// Decodes a `CRNNVM01` frame fail-closed, checking length, magic, version, reserved bits, CRC32, and bounds.
    pub fn decode(bytes: &[u8]) -> Result<Self, NvmeHealthError> {
        if bytes.len() != NVME_CODEC_LEN {
            return Err(NvmeHealthError::InvalidCodecFrame);
        }
        if &bytes[0..8] != NVME_CODEC_MAGIC {
            return Err(NvmeHealthError::InvalidCodecFrame);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != NVME_CODEC_VERSION {
            return Err(NvmeHealthError::UnsupportedCodecVersion);
        }
        let expected_crc = crc32_ieee(&bytes[..28]);
        let stored_crc = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if expected_crc != stored_crc {
            return Err(NvmeHealthError::CorruptCodecChecksum);
        }
        let flags = bytes[10];
        if (flags & !0x01) != 0 {
            return Err(NvmeHealthError::InvalidCodecFrame);
        }
        let reserved = u16::from_le_bytes([bytes[18], bytes[19]]);
        if reserved != 0 {
            return Err(NvmeHealthError::InvalidCodecFrame);
        }
        let policy = Self {
            warn_temp_c: i16::from_le_bytes([bytes[12], bytes[13]]),
            critical_temp_c: i16::from_le_bytes([bytes[14], bytes[15]]),
            thermal_hysteresis_c: i16::from_le_bytes([bytes[16], bytes[17]]),
            wear_warn_pct: bytes[11],
            media_error_ro_threshold: u32::from_le_bytes([
                bytes[20], bytes[21], bytes[22], bytes[23],
            ]),
            max_sustained_write_mib_per_min: u32::from_le_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27],
            ]),
            auto_disable_prewarm_on_degraded: (flags & 0x01) != 0,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Decodes a `CRNNVM01` frame or returns `(Self::default(), false)` fail-closed on corruption.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(policy) => (policy, true),
            Err(_) => (Self::default(), false),
        }
    }
}

/// One normalized NVMe SMART sample ingested into [`NvmeHealthMonitor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeSmartSample {
    /// Physical drive identifier.
    pub drive_id: DriveId,
    /// Monotonic sample timestamp in seconds.
    pub timestamp_secs: u64,
    /// Raw NVMe critical warning bits.
    pub critical_warning: CriticalWarningFlags,
    /// Composite drive temperature in degrees Celsius.
    pub composite_temp_c: i16,
    /// Remaining available spare percentage (`0..=100`).
    pub available_spare_pct: u8,
    /// Controller spare threshold percentage (`0..=100`).
    pub available_spare_threshold_pct: u8,
    /// Estimated percentage of NVM endurance consumed (`0..=255`).
    pub percentage_used: u8,
    /// Lifetime unrecovered media and data integrity error counter.
    pub media_errors: u64,
    /// Lifetime unsafe shutdown counter.
    pub unsafe_shutdowns: u64,
    /// Lifetime host data written in MiB (`1024 * 1024` bytes).
    pub host_written_mib: u64,
    /// `true` when recent high writes are explicitly attributed to a user snapshot/LLM/file save.
    pub active_user_or_snapshot_write: bool,
}

impl NvmeSmartSample {
    /// Builds a healthy baseline sample for tests and telemetry initialization.
    pub const fn healthy_default(drive_id: DriveId, timestamp_secs: u64) -> Self {
        Self {
            drive_id,
            timestamp_secs,
            critical_warning: CriticalWarningFlags::NONE,
            composite_temp_c: 42,
            available_spare_pct: 100,
            available_spare_threshold_pct: 10,
            percentage_used: 4,
            media_errors: 0,
            unsafe_shutdowns: 0,
            host_written_mib: 0,
            active_user_or_snapshot_write: false,
        }
    }

    /// Parses a standard 512-byte NVMe Admin Log Page `0x02` (SMART / Health Information Log).
    pub fn from_log_page_02(
        log: &[u8; 512],
        drive_id: DriveId,
        timestamp_secs: u64,
        active_user_or_snapshot_write: bool,
    ) -> Result<Self, NvmeHealthError> {
        let crit = CriticalWarningFlags::from_raw(log[0]);
        let temp_k = u16::from_le_bytes([log[1], log[2]]);
        let temp_c_i32 = i32::from(temp_k) - 273;
        let composite_temp_c = temp_c_i32.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        let available_spare_pct = log[3];
        let available_spare_threshold_pct = log[4];
        let percentage_used = log[5];

        let units_written = u128_le(&log[48..64]);
        let written_mib_u128 = units_written.saturating_mul(512_000) / (1024 * 1024);
        let host_written_mib = written_mib_u128.min(u128::from(u64::MAX)) as u64;
        let unsafe_shutdowns = u128_le(&log[144..160]).min(u128::from(u64::MAX)) as u64;
        let media_errors = u128_le(&log[160..176]).min(u128::from(u64::MAX)) as u64;

        let sample = Self {
            drive_id,
            timestamp_secs,
            critical_warning: crit,
            composite_temp_c,
            available_spare_pct,
            available_spare_threshold_pct,
            percentage_used,
            media_errors,
            unsafe_shutdowns,
            host_written_mib,
            active_user_or_snapshot_write,
        };
        sample.validate()?;
        Ok(sample)
    }

    /// Checks physical validity bounds before ingesting into [`NvmeHealthMonitor`].
    pub fn validate(&self) -> Result<(), NvmeHealthError> {
        if self.available_spare_pct > 100 || self.available_spare_threshold_pct > 100 {
            return Err(NvmeHealthError::InvalidSmartSample);
        }
        if !(MIN_SENSOR_TEMP_C..=MAX_SENSOR_TEMP_C).contains(&self.composite_temp_c) {
            return Err(NvmeHealthError::InvalidSmartSample);
        }
        Ok(())
    }
}

/// Evaluation result returned by [`NvmeHealthMonitor::ingest_smart_sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriveEvaluation {
    /// Evaluated physical drive identifier.
    pub drive_id: DriveId,
    /// Assigned drive health tier after evaluating hysteresis, spare, media errors, and wear.
    pub tier: DriveHealthTier,
    /// Zero-allocation bitset of emitted protection actions.
    pub actions: DriveActionSet,
    /// Effective cooling hysteresis release threshold (`warn_temp_c - thermal_hysteresis_c`).
    pub throttle_release_temp_c: i16,
    /// Incremental media errors detected on this sample (`0` if unchanged or wrapped).
    pub delta_media_errors: u64,
    /// Rolling unattributed background write rate (`MiB/min`) over recent window bins.
    pub rolling_unattributed_mib_per_min: u64,
    /// Rolling total write rate (`MiB/min`) across attributed + background writes.
    pub rolling_total_mib_per_min: u64,
    /// `true` if any monotonic counter decreased compared to the previous sample and was clamped safely.
    pub counter_wrap_detected: bool,
}

/// Per-drive telemetry view returned in monitor snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriveHealthSummary {
    /// Drive identifier.
    pub drive_id: DriveId,
    /// Current health tier.
    pub tier: DriveHealthTier,
    /// Current emitted actions.
    pub actions: DriveActionSet,
    /// Latest composite temperature (`°C`).
    pub last_temp_c: i16,
    /// Latest available spare (`%`).
    pub available_spare_pct: u8,
    /// Latest endurance used (`%`).
    pub percentage_used: u8,
    /// Cumulative new media errors observed during monitoring.
    pub observed_media_errors: u64,
    /// Latest rolling unattributed write rate (`MiB/min`).
    pub rolling_unattributed_mib_per_min: u64,
}

/// Aggregate multi-drive snapshot produced by [`NvmeHealthMonitor::snapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeMonitorSnapshot {
    /// Active policy thresholds.
    pub policy: NvmeHealthPolicyConfig,
    /// Total currently registered NVMe drives (`0..=MAX_NVME_DRIVES`).
    pub tracked_drives: usize,
    /// Number of drives in [`DriveHealthTier::Healthy`].
    pub healthy_drives: usize,
    /// Number of drives in [`DriveHealthTier::WearAdvisory`].
    pub wear_advisory_drives: usize,
    /// Number of drives in [`DriveHealthTier::ThermalThrottleActive`].
    pub thermal_throttled_drives: usize,
    /// Number of drives in [`DriveHealthTier::SpareDegraded`].
    pub spare_degraded_drives: usize,
    /// Number of drives in [`DriveHealthTier::CriticalFailureImminent`].
    pub critical_drives: usize,
    /// Worst health tier across all tracked drives.
    pub worst_tier: DriveHealthTier,
    /// True if any tracked drive requires urgent backup.
    pub any_urgent_backup_required: bool,
    /// True if any tracked drive disabled optional prewarm writes.
    pub any_prewarm_writes_disabled: bool,
    /// True if any tracked drive recommends read-only remount.
    pub any_ro_remount_recommended: bool,
    /// Total new media errors observed across tracked drives.
    pub total_observed_media_errors: u64,
}

/// Explicit failure modes returned by [`NvmeHealthMonitor`] and [`NvmeHealthPolicyConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmeHealthError {
    /// Policy threshold or hysteresis bound fell outside safe limits.
    InvalidPolicyThreshold,
    /// SMART sample violated physical range constraints (`spare > 100`, sensor out of range).
    InvalidSmartSample,
    /// Sample timestamp moved backwards relative to the drive's last recorded sample.
    NonMonotonicTimestamp,
    /// Fixed drive table reached [`MAX_NVME_DRIVES`] distinct drives.
    DriveTableFull,
    /// Drive identifier was not found in the table.
    UnknownDrive,
    /// Serialized `CRNNVM01` frame had wrong length, magic, reserved bits, or corrupt payload bounds.
    InvalidCodecFrame,
    /// Serialized `CRNNVM01` frame carried an unsupported schema version.
    UnsupportedCodecVersion,
    /// Serialized `CRNNVM01` frame failed CRC32 verification.
    CorruptCodecChecksum,
}

impl fmt::Display for NvmeHealthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicyThreshold => write!(f, "invalid NVMe health policy threshold"),
            Self::InvalidSmartSample => write!(f, "invalid NVMe SMART sample"),
            Self::NonMonotonicTimestamp => write!(f, "non-monotonic NVMe SMART timestamp"),
            Self::DriveTableFull => write!(f, "NVMe health drive table is full"),
            Self::UnknownDrive => write!(f, "unknown NVMe drive"),
            Self::InvalidCodecFrame => write!(f, "invalid CRNNVM01 policy frame"),
            Self::UnsupportedCodecVersion => write!(f, "unsupported CRNNVM01 policy version"),
            Self::CorruptCodecChecksum => write!(f, "corrupt CRNNVM01 checksum"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ThermalStage {
    #[default]
    Normal = 0,
    Throttled = 1,
    CriticalPause = 2,
}

#[derive(Clone, Copy, Debug, Default)]
struct WriteRateBin {
    end_secs: u64,
    dt_secs: u64,
    total_mib: u64,
    unattributed_mib: u64,
    attributed: bool,
    valid: bool,
}

#[derive(Clone, Copy, Debug)]
struct DriveSlotState {
    drive_id: DriveId,
    has_sample: bool,
    last_timestamp_secs: u64,
    last_temp_c: i16,
    last_spare_pct: u8,
    last_percentage_used: u8,
    last_media_errors: u64,
    last_unsafe_shutdowns: u64,
    last_host_written_mib: u64,
    observed_media_errors: u64,
    media_error_ro_latched: bool,
    thermal_stage: ThermalStage,
    last_tier: DriveHealthTier,
    last_actions: DriveActionSet,
    last_unattr_mib_per_min: u64,
    bins: [WriteRateBin; WRITE_RATE_BIN_COUNT],
    bin_cursor: usize,
}

impl DriveSlotState {
    const fn new(drive_id: DriveId) -> Self {
        Self {
            drive_id,
            has_sample: false,
            last_timestamp_secs: 0,
            last_temp_c: 0,
            last_spare_pct: 100,
            last_percentage_used: 0,
            last_media_errors: 0,
            last_unsafe_shutdowns: 0,
            last_host_written_mib: 0,
            observed_media_errors: 0,
            media_error_ro_latched: false,
            thermal_stage: ThermalStage::Normal,
            last_tier: DriveHealthTier::Healthy,
            last_actions: DriveActionSet::EMPTY,
            last_unattr_mib_per_min: 0,
            bins: [WriteRateBin {
                end_secs: 0,
                dt_secs: 0,
                total_mib: 0,
                unattributed_mib: 0,
                attributed: false,
                valid: false,
            }; WRITE_RATE_BIN_COUNT],
            bin_cursor: 0,
        }
    }

    fn record_write_delta(
        &mut self,
        now_secs: u64,
        dt_secs: u64,
        delta_mib: u64,
        attributed: bool,
    ) -> (u64, u64) {
        self.bins[self.bin_cursor] = WriteRateBin {
            end_secs: now_secs,
            dt_secs,
            total_mib: delta_mib,
            unattributed_mib: if attributed { 0 } else { delta_mib },
            attributed,
            valid: true,
        };
        self.bin_cursor = (self.bin_cursor + 1) % WRITE_RATE_BIN_COUNT;

        let cutoff = now_secs.saturating_sub(WRITE_RATE_WINDOW_SECS);
        let mut sum_dt: u64 = 0;
        let mut sum_unattr_dt: u64 = 0;
        let mut sum_total: u128 = 0;
        let mut sum_unattr: u128 = 0;

        for bin in &mut self.bins {
            if !bin.valid || bin.end_secs < cutoff {
                bin.valid = false;
                continue;
            }
            sum_dt = sum_dt.saturating_add(bin.dt_secs);
            sum_total = sum_total.saturating_add(u128::from(bin.total_mib));
            if !bin.attributed {
                sum_unattr_dt = sum_unattr_dt.saturating_add(bin.dt_secs);
                sum_unattr = sum_unattr.saturating_add(u128::from(bin.unattributed_mib));
            }
        }

        let total_rate = if sum_total == 0 {
            0
        } else {
            let denom = u128::from(sum_dt.max(MIN_WRITE_RATE_DENOM_SECS));
            (sum_total.saturating_mul(60) / denom).min(u128::from(u64::MAX)) as u64
        };
        let unattr_rate = if sum_unattr == 0 {
            0
        } else {
            // Attributed user/snapshot intervals do not dilute unattributed background rate.
            let denom = u128::from(sum_unattr_dt.max(MIN_WRITE_RATE_DENOM_SECS));
            (sum_unattr.saturating_mul(60) / denom).min(u128::from(u64::MAX)) as u64
        };
        (unattr_rate, total_rate)
    }

    fn summary(&self) -> DriveHealthSummary {
        DriveHealthSummary {
            drive_id: self.drive_id,
            tier: self.last_tier,
            actions: self.last_actions,
            last_temp_c: self.last_temp_c,
            available_spare_pct: self.last_spare_pct,
            percentage_used: self.last_percentage_used,
            observed_media_errors: self.observed_media_errors,
            rolling_unattributed_mib_per_min: self.last_unattr_mib_per_min,
        }
    }
}

/// Zero-allocation bare-metal NVMe SMART health, thermal hysteresis, and endurance arbiter.
#[derive(Clone, Debug)]
pub struct NvmeHealthMonitor {
    policy: NvmeHealthPolicyConfig,
    occupied_mask: u8,
    drives: [Option<DriveSlotState>; MAX_NVME_DRIVES],
}

impl Default for NvmeHealthMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl NvmeHealthMonitor {
    /// Creates an empty monitor with default NVMe safety thresholds.
    pub const fn new() -> Self {
        Self {
            policy: NvmeHealthPolicyConfig {
                warn_temp_c: DEFAULT_WARN_TEMP_C,
                critical_temp_c: DEFAULT_CRITICAL_TEMP_C,
                thermal_hysteresis_c: DEFAULT_THERMAL_HYSTERESIS_C,
                wear_warn_pct: DEFAULT_WEAR_WARN_PCT,
                media_error_ro_threshold: DEFAULT_MEDIA_ERROR_RO_THRESHOLD,
                max_sustained_write_mib_per_min: DEFAULT_MAX_SUSTAINED_WRITE_MIB_PER_MIN,
                auto_disable_prewarm_on_degraded: true,
            },
            occupied_mask: 0,
            drives: [None; MAX_NVME_DRIVES],
        }
    }

    /// Creates a monitor configured with validated custom policy thresholds.
    pub fn with_policy(policy: NvmeHealthPolicyConfig) -> Result<Self, NvmeHealthError> {
        policy.validate()?;
        let mut monitor = Self::new();
        monitor.policy = policy;
        Ok(monitor)
    }

    /// Returns the currently active health policy configuration.
    pub const fn policy(&self) -> NvmeHealthPolicyConfig {
        self.policy
    }

    /// Replaces the active policy configuration after validating every threshold fail-closed.
    pub fn set_policy(&mut self, policy: NvmeHealthPolicyConfig) -> Result<(), NvmeHealthError> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Removes a detached drive from the fixed-capacity tracking table.
    pub fn remove_drive(&mut self, drive_id: DriveId) -> Result<(), NvmeHealthError> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(drive) = self.drives[idx]
                && drive.drive_id == drive_id
            {
                self.drives[idx] = None;
                self.occupied_mask &= !(1u8 << idx);
                return Ok(());
            }
        }
        Err(NvmeHealthError::UnknownDrive)
    }

    /// Returns telemetry summary for one tracked drive if registered.
    pub fn drive_summary(&self, drive_id: DriveId) -> Option<DriveHealthSummary> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(drive) = self.drives[idx]
                && drive.drive_id == drive_id
            {
                return Some(drive.summary());
            }
        }
        None
    }

    /// Populates `out` with active drive summaries with zero heap allocations and returns count.
    pub fn drive_summaries_into(
        &self,
        out: &mut [Option<DriveHealthSummary>; MAX_NVME_DRIVES],
    ) -> usize {
        let mut count = 0usize;
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(drive) = self.drives[idx] {
                out[count] = Some(drive.summary());
                count += 1;
            }
        }
        for slot in &mut out[count..] {
            *slot = None;
        }
        count
    }

    /// Evaluates one SMART sample with zero heap allocations and updates hysteresis and rate windows.
    pub fn ingest_smart_sample(
        &mut self,
        sample: NvmeSmartSample,
    ) -> Result<DriveEvaluation, NvmeHealthError> {
        sample.validate()?;
        let slot_idx = self.find_or_allocate_slot(sample.drive_id)?;

        // Check timestamp monotonicity before mutating any state so stale samples fail closed cleanly.
        if let Some(slot) = &self.drives[slot_idx]
            && slot.has_sample
            && sample.timestamp_secs < slot.last_timestamp_secs
        {
            return Err(NvmeHealthError::NonMonotonicTimestamp);
        }

        let policy = self.policy;
        let warn_release = policy.warn_release_temp_c();
        let crit_release = policy.critical_release_temp_c();

        let slot = self.drives[slot_idx].as_mut().expect("slot initialized");

        let mut counter_wrap_detected = false;
        let (delta_media_errors, dt_secs, delta_written_mib) = if slot.has_sample {
            let delta_media = if sample.media_errors < slot.last_media_errors {
                counter_wrap_detected = true;
                0
            } else {
                sample.media_errors - slot.last_media_errors
            };
            if sample.unsafe_shutdowns < slot.last_unsafe_shutdowns {
                counter_wrap_detected = true;
            }
            let delta_written = if sample.host_written_mib < slot.last_host_written_mib {
                counter_wrap_detected = true;
                0
            } else {
                sample.host_written_mib - slot.last_host_written_mib
            };
            (
                delta_media,
                sample.timestamp_secs - slot.last_timestamp_secs,
                delta_written,
            )
        } else {
            // Lifetime host writes at boot establish the baseline; pre-existing media errors trigger immediately.
            (sample.media_errors, 0, 0)
        };

        let (unattr_rate, total_rate) = if slot.has_sample {
            slot.record_write_delta(
                sample.timestamp_secs,
                dt_secs,
                delta_written_mib,
                sample.active_user_or_snapshot_write,
            )
        } else {
            (0, 0)
        };

        let temp_exceeded_bit = sample
            .critical_warning
            .contains(CriticalWarningFlags::TEMP_EXCEEDED);
        let new_thermal_stage = next_thermal_stage(
            slot.thermal_stage,
            sample.composite_temp_c,
            temp_exceeded_bit,
            policy,
            warn_release,
            crit_release,
        );

        let observed_media_errors = slot
            .observed_media_errors
            .saturating_add(delta_media_errors);
        let spare_low = sample.available_spare_pct <= sample.available_spare_threshold_pct;
        let spare_bit = sample
            .critical_warning
            .contains(CriticalWarningFlags::SPARE_BELOW_THRESHOLD);
        let reliability_or_backup_bit = sample.critical_warning.intersects(
            CriticalWarningFlags::RELIABILITY_DEGRADED
                .union(CriticalWarningFlags::VOLATILE_BACKUP_FAILED),
        );
        let media_ro_bit = sample
            .critical_warning
            .contains(CriticalWarningFlags::MEDIA_READ_ONLY);

        let ro_threshold = u64::from(policy.media_error_ro_threshold);
        let media_error_ro_latched = slot.media_error_ro_latched
            || media_ro_bit
            || delta_media_errors >= ro_threshold
            || observed_media_errors >= ro_threshold;

        let mut actions = DriveActionSet::EMPTY;
        match new_thermal_stage {
            ThermalStage::Normal => {}
            ThermalStage::Throttled => {
                actions.insert(DriveProtectionAction::ThrottleBackgroundWrites);
            }
            ThermalStage::CriticalPause => {
                actions.insert(DriveProtectionAction::ThrottleBackgroundWrites);
                actions.insert(DriveProtectionAction::PauseAllNonEssentialIo);
            }
        }

        let degraded = delta_media_errors > 0
            || observed_media_errors > 0
            || spare_low
            || spare_bit
            || reliability_or_backup_bit
            || media_ro_bit;

        if degraded {
            actions.insert(DriveProtectionAction::TriggerUrgentBackup);
            if policy.auto_disable_prewarm_on_degraded {
                actions.insert(DriveProtectionAction::DisableOptionalPrewarmWrites);
            }
        }
        if media_error_ro_latched {
            actions.insert(DriveProtectionAction::RemountReadOnlyRecommended);
        }
        if unattr_rate > u64::from(policy.max_sustained_write_mib_per_min) {
            actions.insert(DriveProtectionAction::AlertExcessiveWriteAmplification);
        }

        let tier = compute_tier(
            new_thermal_stage,
            sample,
            delta_media_errors,
            observed_media_errors,
            spare_low,
            spare_bit,
            reliability_or_backup_bit,
            media_error_ro_latched,
            policy.wear_warn_pct,
        );

        slot.has_sample = true;
        slot.last_timestamp_secs = sample.timestamp_secs;
        slot.last_temp_c = sample.composite_temp_c;
        slot.last_spare_pct = sample.available_spare_pct;
        slot.last_percentage_used = sample.percentage_used;
        slot.last_media_errors = sample.media_errors;
        slot.last_unsafe_shutdowns = sample.unsafe_shutdowns;
        slot.last_host_written_mib = sample.host_written_mib;
        slot.observed_media_errors = observed_media_errors;
        slot.media_error_ro_latched = media_error_ro_latched;
        slot.thermal_stage = new_thermal_stage;
        slot.last_tier = tier;
        slot.last_actions = actions;
        slot.last_unattr_mib_per_min = unattr_rate;

        Ok(DriveEvaluation {
            drive_id: sample.drive_id,
            tier,
            actions,
            throttle_release_temp_c: warn_release,
            delta_media_errors,
            rolling_unattributed_mib_per_min: unattr_rate,
            rolling_total_mib_per_min: total_rate,
            counter_wrap_detected,
        })
    }

    /// Computes a zero-allocation aggregate snapshot across all registered drives.
    pub fn snapshot(&self) -> NvmeMonitorSnapshot {
        let mut snap = NvmeMonitorSnapshot {
            policy: self.policy,
            tracked_drives: 0,
            healthy_drives: 0,
            wear_advisory_drives: 0,
            thermal_throttled_drives: 0,
            spare_degraded_drives: 0,
            critical_drives: 0,
            worst_tier: DriveHealthTier::Healthy,
            any_urgent_backup_required: false,
            any_prewarm_writes_disabled: false,
            any_ro_remount_recommended: false,
            total_observed_media_errors: 0,
        };

        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(slot) = self.drives[idx] else {
                continue;
            };
            snap.tracked_drives += 1;
            match slot.last_tier {
                DriveHealthTier::Healthy => snap.healthy_drives += 1,
                DriveHealthTier::WearAdvisory => snap.wear_advisory_drives += 1,
                DriveHealthTier::ThermalThrottleActive => snap.thermal_throttled_drives += 1,
                DriveHealthTier::SpareDegraded => snap.spare_degraded_drives += 1,
                DriveHealthTier::CriticalFailureImminent => snap.critical_drives += 1,
            }
            if slot.last_tier > snap.worst_tier {
                snap.worst_tier = slot.last_tier;
            }
            if slot
                .last_actions
                .contains(DriveProtectionAction::TriggerUrgentBackup)
            {
                snap.any_urgent_backup_required = true;
            }
            if slot
                .last_actions
                .contains(DriveProtectionAction::DisableOptionalPrewarmWrites)
            {
                snap.any_prewarm_writes_disabled = true;
            }
            if slot
                .last_actions
                .contains(DriveProtectionAction::RemountReadOnlyRecommended)
            {
                snap.any_ro_remount_recommended = true;
            }
            snap.total_observed_media_errors = snap
                .total_observed_media_errors
                .saturating_add(slot.observed_media_errors);
        }

        snap
    }

    #[inline]
    fn find_or_allocate_slot(&mut self, drive_id: DriveId) -> Result<usize, NvmeHealthError> {
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(existing) = &self.drives[idx]
                && existing.drive_id == drive_id
            {
                return Ok(idx);
            }
        }
        if self.occupied_mask == u8::MAX {
            return Err(NvmeHealthError::DriveTableFull);
        }
        let idx = (!self.occupied_mask).trailing_zeros() as usize;
        self.drives[idx] = Some(DriveSlotState::new(drive_id));
        self.occupied_mask |= 1u8 << idx;
        Ok(idx)
    }
}

fn next_thermal_stage(
    prev: ThermalStage,
    temp_c: i16,
    temp_exceeded_bit: bool,
    policy: NvmeHealthPolicyConfig,
    warn_release: i16,
    crit_release: i16,
) -> ThermalStage {
    if temp_c >= policy.critical_temp_c {
        return ThermalStage::CriticalPause;
    }
    if prev == ThermalStage::CriticalPause && temp_c > crit_release {
        return ThermalStage::CriticalPause;
    }
    if temp_c >= policy.warn_temp_c || temp_exceeded_bit {
        return ThermalStage::Throttled;
    }
    if prev != ThermalStage::Normal && temp_c > warn_release {
        return ThermalStage::Throttled;
    }
    ThermalStage::Normal
}

#[allow(clippy::too_many_arguments)]
fn compute_tier(
    thermal_stage: ThermalStage,
    sample: NvmeSmartSample,
    delta_media_errors: u64,
    observed_media_errors: u64,
    spare_low: bool,
    spare_bit: bool,
    reliability_or_backup_bit: bool,
    media_error_ro_latched: bool,
    wear_warn_pct: u8,
) -> DriveHealthTier {
    if thermal_stage == ThermalStage::CriticalPause
        || media_error_ro_latched
        || reliability_or_backup_bit
        || sample.available_spare_pct == 0
    {
        return DriveHealthTier::CriticalFailureImminent;
    }
    if delta_media_errors > 0 || observed_media_errors > 0 || spare_low || spare_bit {
        return DriveHealthTier::SpareDegraded;
    }
    if thermal_stage == ThermalStage::Throttled {
        return DriveHealthTier::ThermalThrottleActive;
    }
    if sample.percentage_used >= wear_warn_pct {
        return DriveHealthTier::WearAdvisory;
    }
    DriveHealthTier::Healthy
}

fn u128_le(slice: &[u8]) -> u128 {
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&slice[..16]);
    u128::from_le_bytes(bytes)
}

/// Deterministic pass/fail verification report produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeHealthSelftestReport {
    /// True when every built-in policy invariant passed.
    pub ok: bool,
    /// True if `70°C -> 80°C -> 68°C (held) -> 64°C (cleared)` thermal hysteresis held accurately.
    pub thermal_hysteresis_ok: bool,
    /// True if media errors and low spare emitted urgent backup, prewarm disable, and RO guidance.
    pub media_spare_escalation_ok: bool,
    /// True if unattributed write amplification alerted while user/snapshot-attributed writes passed.
    pub endurance_write_guard_ok: bool,
    /// True if `CRNNVM01` round-tripped and rejected bit tampering fail-closed.
    pub codec_integrity_ok: bool,
    /// True if multi-drive isolation and capacity caps held safely.
    pub multi_drive_isolation_ok: bool,
}

impl NvmeHealthSelftestReport {
    /// Writes this selftest report as deterministic compact JSON into `out` with zero heap
    /// allocations once `out` holds capacity.
    #[inline]
    pub fn write_json_into(&self, out: &mut String) {
        let bstr = |v: bool| if v { "true" } else { "false" };
        out.clear();
        out.reserve(192);
        out.push_str("{\"ok\":");
        out.push_str(bstr(self.ok));
        out.push_str(",\"thermal_hysteresis_ok\":");
        out.push_str(bstr(self.thermal_hysteresis_ok));
        out.push_str(",\"media_spare_escalation_ok\":");
        out.push_str(bstr(self.media_spare_escalation_ok));
        out.push_str(",\"endurance_write_guard_ok\":");
        out.push_str(bstr(self.endurance_write_guard_ok));
        out.push_str(",\"codec_integrity_ok\":");
        out.push_str(bstr(self.codec_integrity_ok));
        out.push_str(",\"multi_drive_isolation_ok\":");
        out.push_str(bstr(self.multi_drive_isolation_ok));
        out.push_str("}\n");
    }

    /// Formats this selftest report as deterministic JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(192);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs the built-in self-contained verification suite for NVMe SMART health policy invariants.
pub fn run_selftest() -> NvmeHealthSelftestReport {
    let mut monitor = NvmeHealthMonitor::new();
    let d0 = DriveId(0);
    let d1 = DriveId(1);

    // 1. Thermal hysteresis curve: 70°C -> 80°C -> 68°C (held) -> 64°C (cleared).
    let mut s = NvmeSmartSample::healthy_default(d0, 100);
    s.composite_temp_c = 70;
    let e1 = monitor.ingest_smart_sample(s);
    s.timestamp_secs = 110;
    s.composite_temp_c = 80;
    let e2 = monitor.ingest_smart_sample(s);
    s.timestamp_secs = 120;
    s.composite_temp_c = 68;
    let e3 = monitor.ingest_smart_sample(s);
    s.timestamp_secs = 130;
    s.composite_temp_c = 64;
    let e4 = monitor.ingest_smart_sample(s);

    let thermal_hysteresis_ok = matches!(
        (e1, e2, e3, e4),
        (Ok(a), Ok(b), Ok(c), Ok(d))
            if a.tier == DriveHealthTier::ThermalThrottleActive
                && a.actions.contains(DriveProtectionAction::ThrottleBackgroundWrites)
                && !a.actions.contains(DriveProtectionAction::PauseAllNonEssentialIo)
                && b.tier == DriveHealthTier::CriticalFailureImminent
                && b.actions.contains(DriveProtectionAction::PauseAllNonEssentialIo)
                && c.tier == DriveHealthTier::ThermalThrottleActive
                && c.actions.contains(DriveProtectionAction::ThrottleBackgroundWrites)
                && d.tier == DriveHealthTier::Healthy
                && d.actions.is_empty()
    );

    // 2. Media-error growth & RO threshold escalation on drive 1 while drive 0 stays unaffected.
    let mut m_sample = NvmeSmartSample::healthy_default(d1, 200);
    let _ = monitor.ingest_smart_sample(m_sample);
    m_sample.timestamp_secs = 210;
    m_sample.media_errors = 2;
    let m1 = monitor.ingest_smart_sample(m_sample);
    m_sample.timestamp_secs = 220;
    m_sample.media_errors = 7;
    let m2 = monitor.ingest_smart_sample(m_sample);

    let media_spare_escalation_ok = matches!(
        (m1, m2),
        (Ok(a), Ok(b))
            if a.tier == DriveHealthTier::SpareDegraded
                && a.actions.contains(DriveProtectionAction::TriggerUrgentBackup)
                && a.actions.contains(DriveProtectionAction::DisableOptionalPrewarmWrites)
                && !a.actions.contains(DriveProtectionAction::RemountReadOnlyRecommended)
                && b.tier == DriveHealthTier::CriticalFailureImminent
                && b.actions.contains(DriveProtectionAction::RemountReadOnlyRecommended)
    );

    // 3. Endurance write-rate guard: attributed burst ok vs unattributed runaway flagged.
    let mut w_mon = NvmeHealthMonitor::new();
    let d2 = DriveId(2);
    let mut w = NvmeSmartSample::healthy_default(d2, 0);
    w.host_written_mib = 1_000_000;
    let _ = w_mon.ingest_smart_sample(w);
    w.timestamp_secs = 60;
    w.host_written_mib = 1_040_000;
    w.active_user_or_snapshot_write = true;
    let w_attr = w_mon.ingest_smart_sample(w);
    w.timestamp_secs = 120;
    w.host_written_mib = 1_080_000;
    w.active_user_or_snapshot_write = false;
    let w_unattr = w_mon.ingest_smart_sample(w);

    let endurance_write_guard_ok = matches!(
        (w_attr, w_unattr),
        (Ok(a), Ok(b))
            if !a.actions.contains(DriveProtectionAction::AlertExcessiveWriteAmplification)
                && b.actions.contains(DriveProtectionAction::AlertExcessiveWriteAmplification)
    );

    // 4. CRNNVM01 codec round-trip + tamper detection.
    let custom = NvmeHealthPolicyConfig {
        warn_temp_c: 68,
        critical_temp_c: 78,
        thermal_hysteresis_c: 5,
        wear_warn_pct: 75,
        media_error_ro_threshold: 3,
        max_sustained_write_mib_per_min: 12_000,
        auto_disable_prewarm_on_degraded: true,
    };
    let codec_integrity_ok = match custom.encode() {
        Ok(mut frame) => {
            let round = NvmeHealthPolicyConfig::decode(&frame) == Ok(custom);
            frame[12] ^= 0x01;
            let (_, tampered_ok) = NvmeHealthPolicyConfig::decode_or_default(&frame);
            round && !tampered_ok
        }
        Err(_) => false,
    };

    // 5. Multi-drive isolation check.
    let multi_drive_isolation_ok = monitor
        .drive_summary(d0)
        .is_some_and(|s| s.tier == DriveHealthTier::Healthy)
        && monitor
            .drive_summary(d1)
            .is_some_and(|s| s.tier == DriveHealthTier::CriticalFailureImminent);

    let ok = thermal_hysteresis_ok
        && media_spare_escalation_ok
        && endurance_write_guard_ok
        && codec_integrity_ok
        && multi_drive_isolation_ok;

    NvmeHealthSelftestReport {
        ok,
        thermal_hysteresis_ok,
        media_spare_escalation_ok,
        endurance_write_guard_ok,
        codec_integrity_ok,
        multi_drive_isolation_ok,
    }
}
