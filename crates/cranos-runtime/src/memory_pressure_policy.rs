//! Multi-tenant memory pressure watermark ladder, adaptive reclaim/balloon/compression
//! scheduler, and OOM-immunity arbiter (`#2`, `#7`, `#274`).

#![forbid(unsafe_code)]

use core::fmt;

use crate::block_volume::crc32_ieee;

/// Magic header for CRC32-authenticated memory pressure policy records (`CRNMEM01`).
pub const MEMORY_PRESSURE_MAGIC: [u8; 8] = *b"CRNMEM01";

/// Binary codec version for `CRNMEM01` records.
pub const MEMORY_PRESSURE_VERSION: u16 = 1;

/// Exact byte length of an encoded `CRNMEM01` policy record.
pub const ENCODED_POLICY_BYTES: usize = 28;

/// Maximum reclaim actions emitted per evaluation pass.
pub const MAX_RECLAIM_ACTIONS: usize = 32;

/// Unique identifier for a memory-consuming host service, container, VM, or model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TenantId(pub u32);

/// Hysteresis-guarded physical memory pressure tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryPressureTier {
    /// Comfortable free RAM headroom; no reclaim needed.
    Nominal,
    /// Mild pressure; reclaim idle prewarmed containers and clean caches.
    Elevated,
    /// Significant pressure; inflate guest balloons, trim optional LLM caches, and compress cold pages.
    High,
    /// Severe exhaustion; exhaust all non-destructive reclaim first, then terminate lowest-priority killable victim.
    CriticalOom,
}

impl MemoryPressureTier {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nominal => "nominal",
            Self::Elevated => "elevated",
            Self::High => "high",
            Self::CriticalOom => "critical_oom",
        }
    }
}

/// Functional role of a memory tenant controlling OOM immunity and reclaim priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TenantRole {
    /// Core bare-metal kernel heap and page tables (always OOM-immune).
    HostKernel,
    /// Desktop UI compositor and input loop (always OOM-immune).
    DesktopCompositor,
    /// Storage service owning NVMe / VFS durability (always OOM-immune).
    StorageService,
    /// Shared GPU driver/compute service (always OOM-immune).
    GpuService,
    /// Session lock screen protecting user credentials (always OOM-immune).
    LockScreen,
    /// Active VR headset / streaming session.
    ActiveVrSession,
    /// Currently focused foreground desktop application or container.
    ForegroundApp,
    /// Loaded local LLM weight/KV arena.
    LoadedLlmModel,
    /// Running background application container.
    BackgroundContainer,
    /// Parked prewarmed container with no live user window.
    IdlePrewarmContainer,
    /// Short-lived disposable build/test/web sandbox.
    EphemeralSandbox,
}

impl TenantRole {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostKernel => "host_kernel",
            Self::DesktopCompositor => "desktop_compositor",
            Self::StorageService => "storage_service",
            Self::GpuService => "gpu_service",
            Self::LockScreen => "lock_screen",
            Self::ActiveVrSession => "active_vr_session",
            Self::ForegroundApp => "foreground_app",
            Self::LoadedLlmModel => "loaded_llm_model",
            Self::BackgroundContainer => "background_container",
            Self::IdlePrewarmContainer => "idle_prewarm_container",
            Self::EphemeralSandbox => "ephemeral_sandbox",
        }
    }

    /// Returns `true` for core system roles that MUST NEVER be terminated by OOM selection.
    pub const fn is_system_unkillable(self) -> bool {
        matches!(
            self,
            Self::HostKernel
                | Self::DesktopCompositor
                | Self::StorageService
                | Self::GpuService
                | Self::LockScreen
        )
    }

    /// Baseline OOM protection tier derived from the tenant's role.
    pub const fn default_protection(self) -> OomProtection {
        match self {
            Self::HostKernel
            | Self::DesktopCompositor
            | Self::StorageService
            | Self::GpuService
            | Self::LockScreen => OomProtection::NeverKill,
            Self::ActiveVrSession => OomProtection::ProtectedRealtime,
            Self::ForegroundApp => OomProtection::ProtectedForeground,
            Self::LoadedLlmModel => OomProtection::ProtectedModel,
            Self::BackgroundContainer => OomProtection::KillableBackground,
            Self::IdlePrewarmContainer | Self::EphemeralSandbox => OomProtection::Disposable,
        }
    }
}

/// OOM protection strength ordered from strongest (`NeverKill`) to weakest (`Disposable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OomProtection {
    /// Disposable sandbox or parked prewarm container (first to reclaim/terminate).
    Disposable,
    /// Standard background container.
    KillableBackground,
    /// Loaded local LLM arena.
    ProtectedModel,
    /// Focused foreground interactive application.
    ProtectedForeground,
    /// Active low-latency VR session.
    ProtectedRealtime,
    /// Absolute OOM immunity; never selected as a termination victim.
    NeverKill,
}

impl OomProtection {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Disposable => "disposable",
            Self::KillableBackground => "killable_background",
            Self::ProtectedModel => "protected_model",
            Self::ProtectedForeground => "protected_foreground",
            Self::ProtectedRealtime => "protected_realtime",
            Self::NeverKill => "never_kill",
        }
    }
}

/// Reason classification recorded when Stage 3 emits a `TerminateVictim` action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VictimReason {
    /// Reclaimed disposable ephemeral sandbox under critical memory exhaustion.
    EphemeralSandboxReclaim,
    /// Reclaimed idle prewarm container under critical memory exhaustion.
    IdlePrewarmReclaim,
    /// Terminated background container after non-destructive reclaim was exhausted.
    BackgroundMemoryPressure,
    /// Unloaded local LLM arena as a last resort before foreground apps.
    LoadedModelLastResort,
    /// Terminated foreground application as a last resort to preserve host OS stability.
    ForegroundLastResort,
    /// Terminated active VR session as a last resort to preserve host OS stability.
    RealtimeVrLastResort,
}

impl VictimReason {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EphemeralSandboxReclaim => "ephemeral_sandbox_reclaim",
            Self::IdlePrewarmReclaim => "idle_prewarm_reclaim",
            Self::BackgroundMemoryPressure => "background_memory_pressure",
            Self::LoadedModelLastResort => "loaded_model_last_resort",
            Self::ForegroundLastResort => "foreground_last_resort",
            Self::RealtimeVrLastResort => "realtime_vr_last_resort",
        }
    }
}

/// Fail-closed validation, planning, and codec errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryPolicyError {
    /// Physical RAM snapshot had zero total RAM or free RAM exceeding total RAM.
    InvalidSnapshot,
    /// Watermark enter/exit percentages were non-monotonic, overlapping, or out of range.
    InvalidWatermarkLadder,
    /// Policy parameter was outside safe bounds.
    InvalidPolicyParameter,
    /// Serialized `CRNMEM01` buffer failed magic, version, reserved, CRC32, or bounds checks.
    CorruptPolicyRecord,
}

impl fmt::Display for MemoryPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSnapshot => write!(f, "invalid physical memory snapshot"),
            Self::InvalidWatermarkLadder => {
                write!(
                    f,
                    "invalid or non-monotonic memory pressure watermark ladder"
                )
            }
            Self::InvalidPolicyParameter => {
                write!(f, "memory pressure policy parameter out of bounds")
            }
            Self::CorruptPolicyRecord => write!(f, "corrupt or tampered CRNMEM01 policy record"),
        }
    }
}

/// Instantaneous physical memory snapshot evaluated by the pressure ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemorySnapshot {
    /// Total usable physical RAM in MiB.
    pub total_ram_mib: u32,
    /// Currently free physical RAM in MiB.
    pub free_ram_mib: u32,
    /// Clean page/read-ahead/asset caches reclaimable without I/O writeback in MiB.
    pub clean_cache_mib: u32,
    /// Optional LLM KV-prefix / warm expert caches beyond active prompt in MiB.
    pub llm_optional_cache_mib: u32,
    /// Physical RAM currently occupied by the compressed cold-page pool in MiB.
    pub compressed_pool_used_mib: u32,
}

impl MemorySnapshot {
    /// Validates basic physical consistency (`total > 0` and `free <= total`).
    pub const fn validate(&self) -> Result<(), MemoryPolicyError> {
        if self.total_ram_mib == 0 || self.free_ram_mib > self.total_ram_mib {
            return Err(MemoryPolicyError::InvalidSnapshot);
        }
        Ok(())
    }

    /// Free physical RAM expressed in tenths of a percent (`0..=1000`).
    pub const fn free_pct_tenths(&self) -> u16 {
        if self.total_ram_mib == 0 {
            return 0;
        }
        let permille = (self.free_ram_mib as u64 * 1000) / self.total_ram_mib as u64;
        if permille > 1000 {
            1000
        } else {
            permille as u16
        }
    }
}

/// Memory accounting and protection metadata for one live tenant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenantMemoryInfo {
    /// Stable tenant identifier.
    pub tenant_id: TenantId,
    /// Functional role of the tenant.
    pub role: TenantRole,
    /// Current resident physical RAM in MiB.
    pub rss_mib: u32,
    /// Hard minimum working-set floor in MiB that ballooning must never breach.
    pub min_working_set_mib: u32,
    /// Guest-advertised balloonable memory headroom in MiB.
    pub balloon_reclaimable_mib: u32,
    /// Cold anonymous pages eligible for in-RAM compression in MiB.
    pub cold_compressible_mib: u32,
    /// `true` when the tenant holds unsaved user work that should be preserved over clean tenants.
    pub has_unsaved_user_data: bool,
    /// `true` when the tenant recently processed foreground input or active I/O.
    pub active_recently: bool,
    /// Optional override that can strengthen protection but NEVER weaken system `NeverKill`.
    pub protection_override: Option<OomProtection>,
}

impl TenantMemoryInfo {
    /// Computes effective OOM protection, unconditionally enforcing `NeverKill` for core system roles.
    pub const fn effective_protection(&self) -> OomProtection {
        if self.role.is_system_unkillable() {
            return OomProtection::NeverKill;
        }
        let base = self.role.default_protection();
        match self.protection_override {
            Some(ov) if (ov as u8) > (base as u8) => ov,
            _ => base,
        }
    }
}

/// Persistent watermark, hysteresis, compression-cap, and balloon-floor configuration (`CRNMEM01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPressurePolicy {
    /// Free RAM percentage below which `Nominal` escalates to `Elevated`.
    pub elevated_enter_pct: u8,
    /// Free RAM percentage above which `Elevated` de-escalates to `Nominal`.
    pub elevated_exit_pct: u8,
    /// Free RAM percentage below which pressure escalates to `High`.
    pub high_enter_pct: u8,
    /// Free RAM percentage above which `High` de-escalates toward `Elevated`.
    pub high_exit_pct: u8,
    /// Free RAM percentage below which pressure escalates to `CriticalOom`.
    pub critical_enter_pct: u8,
    /// Free RAM percentage above which `CriticalOom` de-escalates toward `High`.
    pub critical_exit_pct: u8,
    /// Maximum percentage of total physical RAM usable by the compressed cold-page pool.
    pub max_compressed_pool_pct: u8,
    /// Default minimum percentage of a tenant's RSS protected from ballooning when no higher floor is set.
    pub default_balloon_floor_pct: u8,
    /// Maximum reclaim actions emitted in one planning pass (`1..=MAX_RECLAIM_ACTIONS`).
    pub max_reclaim_actions: u8,
    /// Enables Stage 2 cold-page compression into the bounded compressed-RAM pool.
    pub allow_compression: bool,
}

impl Default for MemoryPressurePolicy {
    fn default() -> Self {
        Self {
            elevated_enter_pct: 18,
            elevated_exit_pct: 22,
            high_enter_pct: 10,
            high_exit_pct: 14,
            critical_enter_pct: 4,
            critical_exit_pct: 7,
            max_compressed_pool_pct: 12,
            default_balloon_floor_pct: 35,
            max_reclaim_actions: 16,
            allow_compression: true,
        }
    }
}

impl MemoryPressurePolicy {
    /// Validates strict monotonic hysteresis ordering and safe policy parameter bounds.
    pub const fn validate(&self) -> Result<(), MemoryPolicyError> {
        if self.critical_enter_pct < 1
            || self.critical_enter_pct >= self.critical_exit_pct
            || self.critical_exit_pct >= self.high_enter_pct
            || self.high_enter_pct >= self.high_exit_pct
            || self.high_exit_pct >= self.elevated_enter_pct
            || self.elevated_enter_pct >= self.elevated_exit_pct
            || self.elevated_exit_pct > 80
        {
            return Err(MemoryPolicyError::InvalidWatermarkLadder);
        }
        if self.max_compressed_pool_pct > 35
            || self.default_balloon_floor_pct < 10
            || self.default_balloon_floor_pct > 90
            || self.max_reclaim_actions < 1
            || self.max_reclaim_actions as usize > MAX_RECLAIM_ACTIONS
        {
            return Err(MemoryPolicyError::InvalidPolicyParameter);
        }
        Ok(())
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNMEM01` record.
    pub fn encode(&self) -> [u8; ENCODED_POLICY_BYTES] {
        let mut buf = [0u8; ENCODED_POLICY_BYTES];
        buf[0..8].copy_from_slice(&MEMORY_PRESSURE_MAGIC);
        buf[8..10].copy_from_slice(&MEMORY_PRESSURE_VERSION.to_le_bytes());
        buf[10] = self.elevated_enter_pct;
        buf[11] = self.elevated_exit_pct;
        buf[12] = self.high_enter_pct;
        buf[13] = self.high_exit_pct;
        buf[14] = self.critical_enter_pct;
        buf[15] = self.critical_exit_pct;
        buf[16] = self.max_compressed_pool_pct;
        buf[17] = self.default_balloon_floor_pct;
        buf[18] = self.max_reclaim_actions;
        buf[19] = u8::from(self.allow_compression);
        // bytes 20..24 reserved zero
        let crc = crc32_ieee(&buf[0..24]);
        buf[24..28].copy_from_slice(&crc.to_le_bytes());
        buf
    }

    /// Decodes and authenticates a `CRNMEM01` record, failing closed on any corruption or tamper.
    pub fn decode(bytes: &[u8]) -> Result<Self, MemoryPolicyError> {
        if bytes.len() != ENCODED_POLICY_BYTES {
            return Err(MemoryPolicyError::CorruptPolicyRecord);
        }
        if bytes[0..8] != MEMORY_PRESSURE_MAGIC {
            return Err(MemoryPolicyError::CorruptPolicyRecord);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != MEMORY_PRESSURE_VERSION {
            return Err(MemoryPolicyError::CorruptPolicyRecord);
        }
        if (bytes[19] & !1) != 0 || bytes[20..24] != [0, 0, 0, 0] {
            return Err(MemoryPolicyError::CorruptPolicyRecord);
        }
        let stored_crc = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
        if crc32_ieee(&bytes[0..24]) != stored_crc {
            return Err(MemoryPolicyError::CorruptPolicyRecord);
        }
        let policy = Self {
            elevated_enter_pct: bytes[10],
            elevated_exit_pct: bytes[11],
            high_enter_pct: bytes[12],
            high_exit_pct: bytes[13],
            critical_enter_pct: bytes[14],
            critical_exit_pct: bytes[15],
            max_compressed_pool_pct: bytes[16],
            default_balloon_floor_pct: bytes[17],
            max_reclaim_actions: bytes[18],
            allow_compression: (bytes[19] & 1) != 0,
        };
        policy
            .validate()
            .map_err(|_| MemoryPolicyError::CorruptPolicyRecord)?;
        Ok(policy)
    }

    /// Decodes a `CRNMEM01` record or falls back cleanly to `Self::default()` on corruption.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_default()
    }
}

/// Persistent hysteresis state tracked across memory pressure evaluations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressureState {
    tier: MemoryPressureTier,
    transitions: u64,
    oom_terminations_planned: u64,
    unkillable_exhaustions: u64,
    last_free_pct_tenths: u16,
}

impl Default for PressureState {
    fn default() -> Self {
        Self::new()
    }
}

impl PressureState {
    /// Initializes pressure state in `MemoryPressureTier::Nominal`.
    pub const fn new() -> Self {
        Self {
            tier: MemoryPressureTier::Nominal,
            transitions: 0,
            oom_terminations_planned: 0,
            unkillable_exhaustions: 0,
            last_free_pct_tenths: 1000,
        }
    }

    /// Current hysteresis-filtered pressure tier.
    pub const fn tier(&self) -> MemoryPressureTier {
        self.tier
    }

    /// Number of tier transitions observed so far.
    pub const fn transitions(&self) -> u64 {
        self.transitions
    }

    /// Cumulative `TerminateVictim` actions emitted across evaluations.
    pub const fn oom_terminations_planned(&self) -> u64 {
        self.oom_terminations_planned
    }

    /// Cumulative evaluations that entered unkillable-only critical exhaustion.
    pub const fn unkillable_exhaustions(&self) -> u64 {
        self.unkillable_exhaustions
    }

    /// Most recent free-RAM percentage in tenths of a percent (`0..=1000`).
    pub const fn last_free_pct_tenths(&self) -> u16 {
        self.last_free_pct_tenths
    }

    fn update_tier(&mut self, policy: &MemoryPressurePolicy, free_pct_tenths: u16) {
        self.last_free_pct_tenths = free_pct_tenths;
        let crit_enter = u16::from(policy.critical_enter_pct) * 10;
        let crit_exit = u16::from(policy.critical_exit_pct) * 10;
        let high_enter = u16::from(policy.high_enter_pct) * 10;
        let high_exit = u16::from(policy.high_exit_pct) * 10;
        let elev_enter = u16::from(policy.elevated_enter_pct) * 10;
        let elev_exit = u16::from(policy.elevated_exit_pct) * 10;

        let next = if free_pct_tenths < crit_enter {
            MemoryPressureTier::CriticalOom
        } else if free_pct_tenths < high_enter {
            match self.tier {
                MemoryPressureTier::CriticalOom if free_pct_tenths <= crit_exit => {
                    MemoryPressureTier::CriticalOom
                }
                _ => MemoryPressureTier::High,
            }
        } else if free_pct_tenths < elev_enter {
            match self.tier {
                MemoryPressureTier::CriticalOom if free_pct_tenths <= crit_exit => {
                    MemoryPressureTier::CriticalOom
                }
                MemoryPressureTier::CriticalOom | MemoryPressureTier::High
                    if free_pct_tenths <= high_exit =>
                {
                    MemoryPressureTier::High
                }
                _ => MemoryPressureTier::Elevated,
            }
        } else {
            match self.tier {
                MemoryPressureTier::CriticalOom => {
                    if free_pct_tenths <= crit_exit {
                        MemoryPressureTier::CriticalOom
                    } else if free_pct_tenths <= high_exit {
                        MemoryPressureTier::High
                    } else if free_pct_tenths <= elev_exit {
                        MemoryPressureTier::Elevated
                    } else {
                        MemoryPressureTier::Nominal
                    }
                }
                MemoryPressureTier::High => {
                    if free_pct_tenths <= high_exit {
                        MemoryPressureTier::High
                    } else if free_pct_tenths <= elev_exit {
                        MemoryPressureTier::Elevated
                    } else {
                        MemoryPressureTier::Nominal
                    }
                }
                MemoryPressureTier::Elevated => {
                    if free_pct_tenths <= elev_exit {
                        MemoryPressureTier::Elevated
                    } else {
                        MemoryPressureTier::Nominal
                    }
                }
                MemoryPressureTier::Nominal => MemoryPressureTier::Nominal,
            }
        };

        if next != self.tier {
            self.tier = next;
            self.transitions = self.transitions.saturating_add(1);
        }
    }
}

/// Ordered action emitted by the staged memory reclaim planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimAction {
    /// Stage 1: evict a parked prewarmed container with no live user window.
    DropIdlePrewarm {
        /// Identifier of the parked prewarm container.
        tenant_id: TenantId,
        /// Expected physical RAM freed in MiB.
        expected_reclaim_mib: u32,
    },
    /// Stage 1: trim clean read-ahead/asset page caches.
    TrimCleanCache {
        /// Clean cache bytes to release in MiB.
        target_reclaim_mib: u32,
    },
    /// Stage 2: inflate a guest/container virtio-balloon while respecting its working-set floor.
    InflateBalloon {
        /// Target tenant identifier.
        tenant_id: TenantId,
        /// Requested balloon inflation in MiB.
        target_reclaim_mib: u32,
        /// Protected minimum working set in MiB that must remain resident.
        floor_mib: u32,
    },
    /// Stage 2: trim optional LLM KV-prefix / warm expert caches beyond the active prompt.
    TrimLlmOptionalCache {
        /// Optional LLM cache bytes to trim in MiB.
        target_reclaim_mib: u32,
    },
    /// Stage 2: compress cold background pages into the bounded compressed-RAM pool.
    CompressColdPages {
        /// Target tenant identifier.
        tenant_id: TenantId,
        /// Logical cold pages to compress in MiB.
        source_mib: u32,
        /// Conservative net physical RAM freed after compressed-pool storage in MiB.
        expected_net_reclaim_mib: u32,
    },
    /// Stage 3: terminate the highest-OOM-score killable tenant after non-destructive reclaim falls short.
    TerminateVictim {
        /// Victim tenant identifier (guaranteed never a `NeverKill` system tenant).
        tenant_id: TenantId,
        /// Deterministic OOM victim score used for ranking.
        oom_score: u32,
        /// Expected physical RAM freed in MiB.
        expected_reclaim_mib: u32,
        /// Classification explaining why this victim was selected.
        reason: VictimReason,
    },
}

/// Aggregate non-destructive reclaim headroom available in the current snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReclaimHeadroom {
    /// Resident MiB held by idle prewarmed containers.
    pub idle_prewarm_mib: u32,
    /// Clean cache MiB available to trim.
    pub clean_cache_mib: u32,
    /// Safe balloonable MiB across non-system tenants respecting working-set floors.
    pub balloonable_mib: u32,
    /// Optional LLM cache MiB available to trim.
    pub llm_optional_cache_mib: u32,
    /// Net physical MiB reclaimable via cold-page compression within pool capacity.
    pub compressible_net_mib: u32,
    /// Total non-destructive reclaimable headroom in MiB.
    pub total_non_destructive_mib: u32,
}

/// Summary report returned by zero-allocation [`evaluate_pressure_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PressureReport {
    /// Active hysteresis-filtered pressure tier after this evaluation.
    pub tier: MemoryPressureTier,
    /// Free RAM percentage in tenths of a percent (`0..=1000`).
    pub free_pct_tenths: u16,
    /// Target free RAM threshold in MiB for the active tier.
    pub target_free_mib: u32,
    /// Free RAM shortfall in MiB (`target_free_mib.saturating_sub(free_ram_mib)`).
    pub deficit_mib: u32,
    /// Planned non-destructive reclaim across Stages 1 and 2 in MiB.
    pub planned_non_destructive_mib: u32,
    /// Planned destructive reclaim from Stage 3 `TerminateVictim` actions in MiB.
    pub planned_victim_reclaim_mib: u32,
    /// Number of actions written into the caller's `out_actions` slice.
    pub action_count: usize,
    /// Breakdown of non-destructive reclaim headroom.
    pub headroom: ReclaimHeadroom,
    /// `true` when `CriticalOom` could not be resolved because only `NeverKill` tenants remain.
    pub critical_unkillable_exhaustion: bool,
}

/// Evaluates memory pressure and emits a staged reclaim plan directly into `out_actions`
/// with **zero heap allocations**.
pub fn evaluate_pressure_into(
    policy: &MemoryPressurePolicy,
    state: &mut PressureState,
    snapshot: &MemorySnapshot,
    tenants: &[TenantMemoryInfo],
    out_actions: &mut [ReclaimAction],
) -> Result<PressureReport, MemoryPolicyError> {
    policy.validate()?;
    snapshot.validate()?;

    let free_pct_tenths = snapshot.free_pct_tenths();
    state.update_tier(policy, free_pct_tenths);
    let tier = state.tier();

    let headroom = compute_headroom(policy, snapshot, tenants);

    let target_pct = match tier {
        MemoryPressureTier::Nominal => 0,
        MemoryPressureTier::Elevated => policy.elevated_exit_pct,
        MemoryPressureTier::High => policy.high_exit_pct,
        MemoryPressureTier::CriticalOom => policy.critical_exit_pct,
    };
    let target_free_mib = if target_pct == 0 {
        0
    } else {
        pct_ceil_mib(snapshot.total_ram_mib, target_pct)
    };
    let deficit_mib = target_free_mib.saturating_sub(snapshot.free_ram_mib);

    if tier == MemoryPressureTier::Nominal || deficit_mib == 0 {
        return Ok(PressureReport {
            tier,
            free_pct_tenths,
            target_free_mib,
            deficit_mib,
            planned_non_destructive_mib: 0,
            planned_victim_reclaim_mib: 0,
            action_count: 0,
            headroom,
            critical_unkillable_exhaustion: false,
        });
    }

    let action_cap = out_actions
        .len()
        .min(usize::from(policy.max_reclaim_actions));
    let mut action_count = 0usize;
    let mut remaining_deficit = deficit_mib;
    let mut planned_non_destructive_mib = 0u32;
    let mut planned_victim_reclaim_mib = 0u32;

    // Stage 1a: Drop idle prewarmed containers (largest RSS first, clean preferred over unsaved).
    while remaining_deficit > 0 && action_count < action_cap {
        let mut best: Option<(usize, u32, bool)> = None;
        for (idx, t) in tenants.iter().enumerate() {
            if t.role != TenantRole::IdlePrewarmContainer
                || t.effective_protection() == OomProtection::NeverKill
                || t.rss_mib == 0
                || has_tenant_action(&out_actions[..action_count], t.tenant_id)
            {
                continue;
            }
            let clean = !t.has_unsaved_user_data;
            let better = match best {
                None => true,
                Some((_, best_rss, best_clean)) => {
                    (clean && !best_clean) || (clean == best_clean && t.rss_mib > best_rss)
                }
            };
            if better {
                best = Some((idx, t.rss_mib, clean));
            }
        }
        let Some((idx, rss, _)) = best else { break };
        out_actions[action_count] = ReclaimAction::DropIdlePrewarm {
            tenant_id: tenants[idx].tenant_id,
            expected_reclaim_mib: rss,
        };
        action_count += 1;
        planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(rss);
        remaining_deficit = remaining_deficit.saturating_sub(rss);
    }

    // Stage 1b: Trim clean read-ahead / asset caches.
    if remaining_deficit > 0 && action_count < action_cap && snapshot.clean_cache_mib > 0 {
        let trim = snapshot.clean_cache_mib.min(remaining_deficit);
        out_actions[action_count] = ReclaimAction::TrimCleanCache {
            target_reclaim_mib: trim,
        };
        action_count += 1;
        planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(trim);
        remaining_deficit = remaining_deficit.saturating_sub(trim);
    }

    // Stage 2 (High & CriticalOom): Bounded ballooning, optional LLM cache trim, and cold-page compression.
    if tier >= MemoryPressureTier::High {
        // Stage 2a: Inflate guest balloons strictly respecting working-set floors.
        while remaining_deficit > 0 && action_count < action_cap {
            let mut best: Option<(usize, u8, u32, u32)> = None;
            for (idx, t) in tenants.iter().enumerate() {
                if t.effective_protection() == OomProtection::NeverKill
                    || t.role == TenantRole::ActiveVrSession
                    || has_tenant_action(&out_actions[..action_count], t.tenant_id)
                {
                    continue;
                }
                let (avail, floor) = safe_balloon_reclaim(t, policy.default_balloon_floor_pct);
                if avail == 0 {
                    continue;
                }
                let prio = balloon_priority(t.role);
                let better = match best {
                    None => true,
                    Some((_, best_prio, best_avail, _)) => {
                        prio > best_prio || (prio == best_prio && avail > best_avail)
                    }
                };
                if better {
                    best = Some((idx, prio, avail, floor));
                }
            }
            let Some((idx, _, avail, floor)) = best else {
                break;
            };
            let take = avail.min(remaining_deficit);
            out_actions[action_count] = ReclaimAction::InflateBalloon {
                tenant_id: tenants[idx].tenant_id,
                target_reclaim_mib: take,
                floor_mib: floor,
            };
            action_count += 1;
            planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(take);
            remaining_deficit = remaining_deficit.saturating_sub(take);
        }

        // Stage 2b: Trim optional LLM KV-prefix / warm expert caches beyond active prompt.
        if remaining_deficit > 0 && action_count < action_cap && snapshot.llm_optional_cache_mib > 0
        {
            let trim = snapshot.llm_optional_cache_mib.min(remaining_deficit);
            out_actions[action_count] = ReclaimAction::TrimLlmOptionalCache {
                target_reclaim_mib: trim,
            };
            action_count += 1;
            planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(trim);
            remaining_deficit = remaining_deficit.saturating_sub(trim);
        }

        // Stage 2c: Compress cold background pages into bounded compressed-RAM pool (2:1 conservative ratio).
        if policy.allow_compression && remaining_deficit > 0 && action_count < action_cap {
            let pool_cap_mib =
                pct_floor_mib(snapshot.total_ram_mib, policy.max_compressed_pool_pct);
            let mut pool_remaining_mib =
                pool_cap_mib.saturating_sub(snapshot.compressed_pool_used_mib);

            while remaining_deficit > 0 && pool_remaining_mib > 0 && action_count < action_cap {
                let mut best: Option<(usize, u8, u32)> = None;
                for (idx, t) in tenants.iter().enumerate() {
                    if t.effective_protection() == OomProtection::NeverKill
                        || t.role == TenantRole::ActiveVrSession
                        || t.cold_compressible_mib < 2
                        || has_compressed_or_dropped(&out_actions[..action_count], t.tenant_id)
                    {
                        continue;
                    }
                    let prio = balloon_priority(t.role);
                    let better = match best {
                        None => true,
                        Some((_, best_prio, best_cold)) => {
                            prio > best_prio
                                || (prio == best_prio && t.cold_compressible_mib > best_cold)
                        }
                    };
                    if better {
                        best = Some((idx, prio, t.cold_compressible_mib));
                    }
                }
                let Some((idx, _, cold_mib)) = best else {
                    break;
                };
                // Compressing `source_mib` consumes `source_mib / 2` in pool and frees `source_mib - source_mib / 2`.
                let max_by_pool = pool_remaining_mib.saturating_mul(2);
                let max_by_deficit = remaining_deficit.saturating_mul(2);
                let mut source_mib = cold_mib.min(max_by_pool).min(max_by_deficit);
                // Ensure even MiB >= 2 so pool accounting is exact and conservative.
                source_mib &= !1u32;
                if source_mib < 2 {
                    break;
                }
                let pool_cost = source_mib / 2;
                let net_freed = source_mib - pool_cost;
                out_actions[action_count] = ReclaimAction::CompressColdPages {
                    tenant_id: tenants[idx].tenant_id,
                    source_mib,
                    expected_net_reclaim_mib: net_freed,
                };
                action_count += 1;
                pool_remaining_mib = pool_remaining_mib.saturating_sub(pool_cost);
                planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(net_freed);
                remaining_deficit = remaining_deficit.saturating_sub(net_freed);
            }
        }
    }

    // Stage 3 (CriticalOom ONLY, strictly after non-destructive stages fail to close deficit):
    let mut critical_unkillable_exhaustion = false;
    if tier == MemoryPressureTier::CriticalOom && remaining_deficit > 0 {
        while remaining_deficit > 0 && action_count < action_cap {
            let mut best: Option<(usize, u32, VictimReason)> = None;
            for (idx, t) in tenants.iter().enumerate() {
                if t.rss_mib == 0
                    || has_dropped_or_terminated(&out_actions[..action_count], t.tenant_id)
                {
                    continue;
                }
                let Some((score, reason)) = compute_oom_score(t, snapshot.total_ram_mib) else {
                    continue;
                };
                let better = match best {
                    None => true,
                    Some((best_idx, best_score, _)) => {
                        score > best_score
                            || (score == best_score
                                && t.tenant_id.0 < tenants[best_idx].tenant_id.0)
                    }
                };
                if better {
                    best = Some((idx, score, reason));
                }
            }
            let Some((idx, score, reason)) = best else {
                break;
            };
            let reclaim = tenants[idx].rss_mib;
            out_actions[action_count] = ReclaimAction::TerminateVictim {
                tenant_id: tenants[idx].tenant_id,
                oom_score: score,
                expected_reclaim_mib: reclaim,
                reason,
            };
            action_count += 1;
            state.oom_terminations_planned = state.oom_terminations_planned.saturating_add(1);
            planned_victim_reclaim_mib = planned_victim_reclaim_mib.saturating_add(reclaim);
            remaining_deficit = remaining_deficit.saturating_sub(reclaim);
        }

        if remaining_deficit > 0
            && !any_remaining_killable_tenant(tenants, &out_actions[..action_count])
        {
            critical_unkillable_exhaustion = true;
            state.unkillable_exhaustions = state.unkillable_exhaustions.saturating_add(1);
        }
    }

    Ok(PressureReport {
        tier,
        free_pct_tenths,
        target_free_mib,
        deficit_mib,
        planned_non_destructive_mib,
        planned_victim_reclaim_mib,
        action_count,
        headroom,
        critical_unkillable_exhaustion,
    })
}

/// Computes the deterministic OOM victim score for `tenant`, or `None` if OOM-immune (`NeverKill`).
pub const fn compute_oom_score(
    tenant: &TenantMemoryInfo,
    total_ram_mib: u32,
) -> Option<(u32, VictimReason)> {
    if tenant.role.is_system_unkillable() {
        return None;
    }
    if matches!(tenant.effective_protection(), OomProtection::NeverKill) {
        return None;
    }

    let (base, reason) = match tenant.role {
        TenantRole::EphemeralSandbox => (900_000u32, VictimReason::EphemeralSandboxReclaim),
        TenantRole::IdlePrewarmContainer => (800_000u32, VictimReason::IdlePrewarmReclaim),
        TenantRole::BackgroundContainer => (600_000u32, VictimReason::BackgroundMemoryPressure),
        TenantRole::LoadedLlmModel => (400_000u32, VictimReason::LoadedModelLastResort),
        TenantRole::ForegroundApp => (200_000u32, VictimReason::ForegroundLastResort),
        TenantRole::ActiveVrSession => (100_000u32, VictimReason::RealtimeVrLastResort),
        TenantRole::HostKernel
        | TenantRole::DesktopCompositor
        | TenantRole::StorageService
        | TenantRole::GpuService
        | TenantRole::LockScreen => return None,
    };

    // Unsaved user data shifts a tenant cleanly behind clean peers of its tier.
    let after_unsaved = if tenant.has_unsaved_user_data {
        if base > 150_000 {
            base - 150_000
        } else {
            10_000
        }
    } else {
        base
    };

    // Bounded RSS tie-breaker (0..=40_000) never crosses tier boundaries.
    let denom = if total_ram_mib == 0 {
        1
    } else {
        total_ram_mib as u64
    };
    let rss_bonus_u64 = (tenant.rss_mib as u64 * 40_000) / denom;
    let rss_bonus = if rss_bonus_u64 > 40_000 {
        40_000
    } else {
        rss_bonus_u64 as u32
    };

    let recency_penalty = if tenant.active_recently { 5_000u32 } else { 0 };
    let score = after_unsaved
        .saturating_add(rss_bonus)
        .saturating_sub(recency_penalty);
    Some((score, reason))
}

fn compute_headroom(
    policy: &MemoryPressurePolicy,
    snapshot: &MemorySnapshot,
    tenants: &[TenantMemoryInfo],
) -> ReclaimHeadroom {
    let mut idle_prewarm_mib = 0u32;
    let mut balloonable_mib = 0u32;
    let mut raw_cold_mib = 0u32;

    for t in tenants {
        if t.effective_protection() == OomProtection::NeverKill {
            continue;
        }
        if t.role == TenantRole::IdlePrewarmContainer {
            idle_prewarm_mib = idle_prewarm_mib.saturating_add(t.rss_mib);
            continue;
        }
        if t.role != TenantRole::ActiveVrSession {
            let (avail, _) = safe_balloon_reclaim(t, policy.default_balloon_floor_pct);
            balloonable_mib = balloonable_mib.saturating_add(avail);
            raw_cold_mib = raw_cold_mib.saturating_add(t.cold_compressible_mib & !1u32);
        }
    }

    let compressible_net_mib = if policy.allow_compression {
        let pool_cap_mib = pct_floor_mib(snapshot.total_ram_mib, policy.max_compressed_pool_pct);
        let pool_room = pool_cap_mib.saturating_sub(snapshot.compressed_pool_used_mib);
        (raw_cold_mib / 2).min(pool_room)
    } else {
        0
    };

    let total_non_destructive_mib = idle_prewarm_mib
        .saturating_add(snapshot.clean_cache_mib)
        .saturating_add(balloonable_mib)
        .saturating_add(snapshot.llm_optional_cache_mib)
        .saturating_add(compressible_net_mib);

    ReclaimHeadroom {
        idle_prewarm_mib,
        clean_cache_mib: snapshot.clean_cache_mib,
        balloonable_mib,
        llm_optional_cache_mib: snapshot.llm_optional_cache_mib,
        compressible_net_mib,
        total_non_destructive_mib,
    }
}

fn safe_balloon_reclaim(tenant: &TenantMemoryInfo, default_floor_pct: u8) -> (u32, u32) {
    let pct_floor = pct_ceil_mib(tenant.rss_mib, default_floor_pct);
    let floor = tenant
        .min_working_set_mib
        .max(pct_floor)
        .min(tenant.rss_mib);
    let above_floor = tenant.rss_mib.saturating_sub(floor);
    let avail = tenant.balloon_reclaimable_mib.min(above_floor);
    (avail, floor)
}

const fn balloon_priority(role: TenantRole) -> u8 {
    match role {
        TenantRole::EphemeralSandbox => 5,
        TenantRole::IdlePrewarmContainer => 4,
        TenantRole::BackgroundContainer => 3,
        TenantRole::LoadedLlmModel => 2,
        TenantRole::ForegroundApp => 1,
        _ => 0,
    }
}

fn has_tenant_action(actions: &[ReclaimAction], id: TenantId) -> bool {
    actions.iter().any(|a| match *a {
        ReclaimAction::DropIdlePrewarm { tenant_id, .. }
        | ReclaimAction::InflateBalloon { tenant_id, .. }
        | ReclaimAction::CompressColdPages { tenant_id, .. }
        | ReclaimAction::TerminateVictim { tenant_id, .. } => tenant_id == id,
        ReclaimAction::TrimCleanCache { .. } | ReclaimAction::TrimLlmOptionalCache { .. } => false,
    })
}

fn has_compressed_or_dropped(actions: &[ReclaimAction], id: TenantId) -> bool {
    actions.iter().any(|a| match *a {
        ReclaimAction::DropIdlePrewarm { tenant_id, .. }
        | ReclaimAction::CompressColdPages { tenant_id, .. }
        | ReclaimAction::TerminateVictim { tenant_id, .. } => tenant_id == id,
        ReclaimAction::TrimCleanCache { .. }
        | ReclaimAction::TrimLlmOptionalCache { .. }
        | ReclaimAction::InflateBalloon { .. } => false,
    })
}

fn has_dropped_or_terminated(actions: &[ReclaimAction], id: TenantId) -> bool {
    actions.iter().any(|a| match *a {
        ReclaimAction::DropIdlePrewarm { tenant_id, .. }
        | ReclaimAction::TerminateVictim { tenant_id, .. } => tenant_id == id,
        ReclaimAction::TrimCleanCache { .. }
        | ReclaimAction::TrimLlmOptionalCache { .. }
        | ReclaimAction::InflateBalloon { .. }
        | ReclaimAction::CompressColdPages { .. } => false,
    })
}

fn any_remaining_killable_tenant(tenants: &[TenantMemoryInfo], actions: &[ReclaimAction]) -> bool {
    tenants.iter().any(|t| {
        t.rss_mib > 0
            && !t.role.is_system_unkillable()
            && t.effective_protection() != OomProtection::NeverKill
            && !has_dropped_or_terminated(actions, t.tenant_id)
    })
}

const fn pct_ceil_mib(total_mib: u32, pct: u8) -> u32 {
    let prod = total_mib as u64 * pct as u64;
    let ceil = prod.div_ceil(100);
    if ceil > u32::MAX as u64 {
        u32::MAX
    } else {
        ceil as u32
    }
}

const fn pct_floor_mib(total_mib: u32, pct: u8) -> u32 {
    let prod = total_mib as u64 * pct as u64;
    let floor = prod / 100;
    if floor > u32::MAX as u64 {
        u32::MAX
    } else {
        floor as u32
    }
}

/// Summary report emitted by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPressureSelftestReport {
    /// Confirmed hysteresis prevents flapping across Elevated enter/exit bounds.
    pub hysteresis_verified: bool,
    /// Confirmed non-destructive Stage 1/2 actions run strictly before Stage 3 termination.
    pub staged_reclaim_verified: bool,
    /// Confirmed balloon inflation respected tenant working-set floor.
    pub balloon_floor_verified: bool,
    /// Confirmed zero `NeverKill` system tenants were ever selected under critical exhaustion.
    pub system_oom_immunity_verified: bool,
    /// Confirmed `CRNMEM01` encode/decode and bit-flip tamper rejection passed.
    pub codec_verified: bool,
}

/// Runs deterministic in-kernel self-verification of watermark hysteresis, staged reclaim,
/// balloon floors, OOM immunity for core system roles, and `CRNMEM01` codec authentication.
pub fn run_selftest() -> Result<MemoryPressureSelftestReport, MemoryPolicyError> {
    let policy = MemoryPressurePolicy::default();
    let mut state = PressureState::new();
    let mut actions = [ReclaimAction::TrimCleanCache {
        target_reclaim_mib: 0,
    }; MAX_RECLAIM_ACTIONS];

    // 1. Hysteresis: enter Elevated at 17% free, stay Elevated at 20%, exit at 23%.
    let snap_17 = MemorySnapshot {
        total_ram_mib: 65_536,
        free_ram_mib: 11_140,
        clean_cache_mib: 512,
        llm_optional_cache_mib: 0,
        compressed_pool_used_mib: 0,
    };
    let r1 = evaluate_pressure_into(&policy, &mut state, &snap_17, &[], &mut actions)?;
    let snap_20 = MemorySnapshot {
        free_ram_mib: 13_107,
        ..snap_17
    };
    let r2 = evaluate_pressure_into(&policy, &mut state, &snap_20, &[], &mut actions)?;
    let snap_23 = MemorySnapshot {
        free_ram_mib: 15_074,
        ..snap_17
    };
    let r3 = evaluate_pressure_into(&policy, &mut state, &snap_23, &[], &mut actions)?;
    let hysteresis_verified = r1.tier == MemoryPressureTier::Elevated
        && r2.tier == MemoryPressureTier::Elevated
        && r3.tier == MemoryPressureTier::Nominal;

    // 2. Staged reclaim & balloon floor under CriticalOom.
    let tenants = [
        TenantMemoryInfo {
            tenant_id: TenantId(1),
            role: TenantRole::HostKernel,
            rss_mib: 16_384,
            min_working_set_mib: 16_384,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: true,
            protection_override: Some(OomProtection::Disposable), // MUST be ignored!
        },
        TenantMemoryInfo {
            tenant_id: TenantId(2),
            role: TenantRole::DesktopCompositor,
            rss_mib: 1024,
            min_working_set_mib: 1024,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: true,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(3),
            role: TenantRole::IdlePrewarmContainer,
            rss_mib: 512,
            min_working_set_mib: 256,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: false,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(4),
            role: TenantRole::BackgroundContainer,
            rss_mib: 2048,
            min_working_set_mib: 1536,
            balloon_reclaimable_mib: 1024,
            cold_compressible_mib: 256,
            has_unsaved_user_data: false,
            active_recently: false,
            protection_override: None,
        },
        TenantMemoryInfo {
            tenant_id: TenantId(5),
            role: TenantRole::EphemeralSandbox,
            rss_mib: 4096,
            min_working_set_mib: 4096,
            balloon_reclaimable_mib: 0,
            cold_compressible_mib: 0,
            has_unsaved_user_data: false,
            active_recently: false,
            protection_override: None,
        },
    ];
    let crit_snap = MemorySnapshot {
        total_ram_mib: 65_536,
        free_ram_mib: 1024, // 1.5% -> CriticalOom, target 7% = 4588 MiB, deficit 3564 MiB
        clean_cache_mib: 256,
        llm_optional_cache_mib: 256,
        compressed_pool_used_mib: 0,
    };
    let rc = evaluate_pressure_into(&policy, &mut state, &crit_snap, &tenants, &mut actions)?;
    let slice = &actions[..rc.action_count];
    let first_is_prewarm = matches!(
        slice.first(),
        Some(ReclaimAction::DropIdlePrewarm {
            tenant_id: TenantId(3),
            ..
        })
    );
    let last_is_sandbox_victim = matches!(
        slice.last(),
        Some(ReclaimAction::TerminateVictim {
            tenant_id: TenantId(5),
            ..
        })
    );
    let balloon_floor_verified = slice.iter().any(|a| {
        matches!(
            *a,
            ReclaimAction::InflateBalloon {
                tenant_id: TenantId(4),
                target_reclaim_mib: 512,
                floor_mib: 1536,
            }
        )
    });

    // 3. System-only critical exhaustion MUST report unkillable exhaustion with 0 victims.
    let system_only = &tenants[..2];
    let mut sys_state = PressureState::new();
    let rs = evaluate_pressure_into(
        &policy,
        &mut sys_state,
        &MemorySnapshot {
            total_ram_mib: 65_536,
            free_ram_mib: 512,
            clean_cache_mib: 0,
            llm_optional_cache_mib: 0,
            compressed_pool_used_mib: 0,
        },
        system_only,
        &mut actions,
    )?;
    let system_oom_immunity_verified = rs.critical_unkillable_exhaustion && rs.action_count == 0;

    // 4. Codec round-trip + tamper rejection.
    let mut encoded = policy.encode();
    let decoded = MemoryPressurePolicy::decode(&encoded)?;
    encoded[10] ^= 0x01;
    let codec_verified = decoded == policy && MemoryPressurePolicy::decode(&encoded).is_err();

    let report = MemoryPressureSelftestReport {
        hysteresis_verified,
        staged_reclaim_verified: first_is_prewarm && last_is_sandbox_victim,
        balloon_floor_verified,
        system_oom_immunity_verified,
        codec_verified,
    };
    if !report.hysteresis_verified
        || !report.staged_reclaim_verified
        || !report.balloon_floor_verified
        || !report.system_oom_immunity_verified
        || !report.codec_verified
    {
        return Err(MemoryPolicyError::InvalidPolicyParameter);
    }
    Ok(report)
}
