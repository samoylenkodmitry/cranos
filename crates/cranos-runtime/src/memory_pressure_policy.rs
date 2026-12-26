//! Multi-tenant memory pressure watermark ladder, adaptive reclaim/balloon/compression
//! scheduler, and OOM-immunity arbiter (`#2`, `#7`, `#274`).

#![forbid(unsafe_code)]

use alloc::string::String;
use core::cmp::Reverse;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::notices::push_u64_dec;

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

    /// Encodes the policy into a caller-supplied 28-byte `CRNMEM01` buffer (`0` heap allocs).
    pub fn encode_into(&self, out: &mut [u8; ENCODED_POLICY_BYTES]) {
        out[0..8].copy_from_slice(&MEMORY_PRESSURE_MAGIC);
        out[8..10].copy_from_slice(&MEMORY_PRESSURE_VERSION.to_le_bytes());
        out[10] = self.elevated_enter_pct;
        out[11] = self.elevated_exit_pct;
        out[12] = self.high_enter_pct;
        out[13] = self.high_exit_pct;
        out[14] = self.critical_enter_pct;
        out[15] = self.critical_exit_pct;
        out[16] = self.max_compressed_pool_pct;
        out[17] = self.default_balloon_floor_pct;
        out[18] = self.max_reclaim_actions;
        out[19] = u8::from(self.allow_compression);
        out[20..24].fill(0);
        let crc = crc32_ieee(&out[0..24]);
        out[24..28].copy_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNMEM01` record.
    pub fn encode(&self) -> [u8; ENCODED_POLICY_BYTES] {
        let mut buf = [0u8; ENCODED_POLICY_BYTES];
        self.encode_into(&mut buf);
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

impl PressureReport {
    /// Formats live pressure telemetry as compact JSON into `out` (`0` allocs once sized).
    pub fn write_status_json_into(
        &self,
        state: &PressureState,
        policy: &MemoryPressurePolicy,
        snapshot: &MemorySnapshot,
        model_arena_used_mib: u32,
        guest_ram_used_mib: u32,
        out: &mut String,
    ) {
        out.clear();
        out.reserve(512);
        out.push_str("{\"ok\":true,\"version\":");
        push_u64_dec(out, u64::from(MEMORY_PRESSURE_VERSION));
        out.push_str(",\"snapshot\":{\"total_ram_mib\":");
        push_u64_dec(out, u64::from(snapshot.total_ram_mib));
        out.push_str(",\"free_ram_mib\":");
        push_u64_dec(out, u64::from(snapshot.free_ram_mib));
        out.push_str(",\"free_pct_tenths\":");
        push_u64_dec(out, u64::from(snapshot.free_pct_tenths()));
        out.push_str(",\"model_arena_used_mib\":");
        push_u64_dec(out, u64::from(model_arena_used_mib));
        out.push_str(",\"guest_ram_used_mib\":");
        push_u64_dec(out, u64::from(guest_ram_used_mib));
        out.push_str("},\"state\":{\"tier\":\"");
        out.push_str(state.tier().as_str());
        out.push_str("\",\"transitions\":");
        push_u64_dec(out, state.transitions());
        out.push_str(",\"oom_terminations_planned\":");
        push_u64_dec(out, state.oom_terminations_planned());
        out.push_str(",\"unkillable_exhaustions\":");
        push_u64_dec(out, state.unkillable_exhaustions());
        out.push_str(",\"planned_actions\":");
        push_u64_dec(out, self.action_count as u64);
        out.push_str(",\"deficit_mib\":");
        push_u64_dec(out, u64::from(self.deficit_mib));
        out.push_str(",\"critical_unkillable_exhaustion\":");
        push_bool_lit(out, self.critical_unkillable_exhaustion);
        out.push_str("},\"policy\":{\"elevated_enter_pct\":");
        push_u64_dec(out, u64::from(policy.elevated_enter_pct));
        out.push_str(",\"elevated_exit_pct\":");
        push_u64_dec(out, u64::from(policy.elevated_exit_pct));
        out.push_str(",\"high_enter_pct\":");
        push_u64_dec(out, u64::from(policy.high_enter_pct));
        out.push_str(",\"high_exit_pct\":");
        push_u64_dec(out, u64::from(policy.high_exit_pct));
        out.push_str(",\"critical_enter_pct\":");
        push_u64_dec(out, u64::from(policy.critical_enter_pct));
        out.push_str(",\"critical_exit_pct\":");
        push_u64_dec(out, u64::from(policy.critical_exit_pct));
        out.push_str(",\"max_compressed_pool_pct\":");
        push_u64_dec(out, u64::from(policy.max_compressed_pool_pct));
        out.push_str(",\"default_balloon_floor_pct\":");
        push_u64_dec(out, u64::from(policy.default_balloon_floor_pct));
        out.push_str(",\"max_reclaim_actions\":");
        push_u64_dec(out, u64::from(policy.max_reclaim_actions));
        out.push_str(",\"allow_compression\":");
        push_bool_lit(out, policy.allow_compression);
        out.push_str("}}\n");
    }
}

#[derive(Clone, Copy)]
struct Stage1aCand {
    tenant_id: TenantId,
    clean: bool,
    rss_mib: u32,
    idx: usize,
}

impl Stage1aCand {
    const EMPTY: Self = Self {
        tenant_id: TenantId(0),
        clean: false,
        rss_mib: 0,
        idx: 0,
    };

    #[inline]
    fn key(self) -> (bool, u32, Reverse<usize>) {
        (self.clean, self.rss_mib, Reverse(self.idx))
    }
}

#[derive(Clone, Copy)]
struct Stage2aCand {
    tenant_id: TenantId,
    prio: u8,
    avail: u32,
    floor: u32,
    idx: usize,
}

impl Stage2aCand {
    const EMPTY: Self = Self {
        tenant_id: TenantId(0),
        prio: 0,
        avail: 0,
        floor: 0,
        idx: 0,
    };

    #[inline]
    fn key(self) -> (u8, u32, Reverse<usize>) {
        (self.prio, self.avail, Reverse(self.idx))
    }
}

#[derive(Clone, Copy)]
struct Stage2cCand {
    tenant_id: TenantId,
    prio: u8,
    cold_mib: u32,
    idx: usize,
}

impl Stage2cCand {
    const EMPTY: Self = Self {
        tenant_id: TenantId(0),
        prio: 0,
        cold_mib: 0,
        idx: 0,
    };

    #[inline]
    fn key(self) -> (u8, u32, Reverse<usize>) {
        (self.prio, self.cold_mib, Reverse(self.idx))
    }
}

#[derive(Clone, Copy)]
struct Stage3Cand {
    tenant_id: TenantId,
    score: u32,
    rss_mib: u32,
    reason: VictimReason,
    idx: usize,
}

impl Stage3Cand {
    const EMPTY: Self = Self {
        tenant_id: TenantId(0),
        score: 0,
        rss_mib: 0,
        reason: VictimReason::EphemeralSandboxReclaim,
        idx: 0,
    };

    #[inline]
    fn key(self) -> (u32, Reverse<u32>, Reverse<usize>) {
        (self.score, Reverse(self.tenant_id.0), Reverse(self.idx))
    }
}

#[inline]
fn find_min_slot<T: Copy, K: Ord>(buf: &[T], key_of: fn(T) -> K) -> (usize, K) {
    let mut min_idx = 0usize;
    let mut min_key = key_of(buf[0]);
    for (i, &item) in buf.iter().enumerate().skip(1) {
        let k = key_of(item);
        if k < min_key {
            min_idx = i;
            min_key = k;
        }
    }
    (min_idx, min_key)
}

#[derive(Clone, Copy)]
struct TopKState<T: Copy, K: Ord + Copy> {
    buf: [T; MAX_RECLAIM_ACTIONS],
    len: usize,
    bloom: u64,
    min_idx: usize,
    min_key: Option<K>,
}

impl<T: Copy, K: Ord + Copy> TopKState<T, K> {
    const fn new(empty: T) -> Self {
        Self {
            buf: [empty; MAX_RECLAIM_ACTIONS],
            len: 0,
            bloom: 0,
            min_idx: 0,
            min_key: None,
        }
    }

    #[inline]
    fn push(
        &mut self,
        cap: usize,
        cand: T,
        cand_id: TenantId,
        cand_key: K,
        id_of: fn(T) -> TenantId,
        key_of: fn(T) -> K,
    ) {
        if cap == 0 {
            return;
        }
        if self.len == cap && self.min_key.is_some_and(|mk| cand_key <= mk) {
            return;
        }
        let bit = 1u64 << (cand_id.0 & 63);
        if (self.bloom & bit) != 0
            && let Some(pos) = self.buf[..self.len]
                .iter()
                .position(|&x| id_of(x) == cand_id)
        {
            if cand_key <= key_of(self.buf[pos]) {
                return;
            }
            self.buf[pos] = cand;
            if self.len == cap {
                let (mi, mk) = find_min_slot(&self.buf[..cap], key_of);
                self.min_idx = mi;
                self.min_key = Some(mk);
            }
            return;
        }
        self.bloom |= bit;
        if self.len < cap {
            let idx = self.len;
            self.buf[idx] = cand;
            self.len = idx + 1;
            if self.min_key.is_none_or(|mk| cand_key < mk) {
                self.min_idx = idx;
                self.min_key = Some(cand_key);
            }
        } else {
            let rep = self.min_idx;
            self.buf[rep] = cand;
            let (mi, mk) = find_min_slot(&self.buf[..cap], key_of);
            self.min_idx = mi;
            self.min_key = Some(mk);
        }
    }

    #[inline]
    fn sorted_desc(&mut self, key_of: fn(T) -> K) -> &[T] {
        if self.len > 1 {
            self.buf[..self.len].sort_unstable_by_key(|&a| Reverse(key_of(a)));
        }
        &self.buf[..self.len]
    }
}

/// Evaluates memory pressure and emits a staged reclaim plan directly into `out_actions`
/// with **zero heap allocations** in a single `O(N)` pass over `tenants`.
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
        let headroom = compute_headroom(policy, snapshot, tenants);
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

    let mut c1a = TopKState::new(Stage1aCand::EMPTY);
    let mut c2a = TopKState::new(Stage2aCand::EMPTY);
    let mut c2c = TopKState::new(Stage2cCand::EMPTY);
    let mut c3 = TopKState::new(Stage3Cand::EMPTY);

    let need_stage2 = tier >= MemoryPressureTier::High;
    let need_stage2c = need_stage2 && policy.allow_compression;
    let need_stage3 = tier == MemoryPressureTier::CriticalOom;

    let mut idle_prewarm_mib = 0u32;
    let mut balloonable_mib = 0u32;
    let mut raw_cold_mib = 0u32;

    for (idx, t) in tenants.iter().enumerate() {
        let prot = t.effective_protection();
        if prot == OomProtection::NeverKill {
            continue;
        }

        if t.role == TenantRole::IdlePrewarmContainer {
            idle_prewarm_mib = idle_prewarm_mib.saturating_add(t.rss_mib);
            if t.rss_mib > 0 {
                let cand = Stage1aCand {
                    tenant_id: t.tenant_id,
                    clean: !t.has_unsaved_user_data,
                    rss_mib: t.rss_mib,
                    idx,
                };
                c1a.push(
                    action_cap,
                    cand,
                    t.tenant_id,
                    cand.key(),
                    |c| c.tenant_id,
                    Stage1aCand::key,
                );
            }
            if need_stage2 {
                let (avail, floor) = safe_balloon_reclaim(t, policy.default_balloon_floor_pct);
                if avail > 0 {
                    let cand = Stage2aCand {
                        tenant_id: t.tenant_id,
                        prio: balloon_priority(t.role),
                        avail,
                        floor,
                        idx,
                    };
                    c2a.push(
                        action_cap,
                        cand,
                        t.tenant_id,
                        cand.key(),
                        |c| c.tenant_id,
                        Stage2aCand::key,
                    );
                }
                if need_stage2c && t.cold_compressible_mib >= 2 {
                    let cand = Stage2cCand {
                        tenant_id: t.tenant_id,
                        prio: balloon_priority(t.role),
                        cold_mib: t.cold_compressible_mib,
                        idx,
                    };
                    c2c.push(
                        action_cap,
                        cand,
                        t.tenant_id,
                        cand.key(),
                        |c| c.tenant_id,
                        Stage2cCand::key,
                    );
                }
            }
        } else if t.role != TenantRole::ActiveVrSession {
            let (avail, floor) = safe_balloon_reclaim(t, policy.default_balloon_floor_pct);
            balloonable_mib = balloonable_mib.saturating_add(avail);
            raw_cold_mib = raw_cold_mib.saturating_add(t.cold_compressible_mib & !1u32);
            if need_stage2 {
                if avail > 0 {
                    let cand = Stage2aCand {
                        tenant_id: t.tenant_id,
                        prio: balloon_priority(t.role),
                        avail,
                        floor,
                        idx,
                    };
                    c2a.push(
                        action_cap,
                        cand,
                        t.tenant_id,
                        cand.key(),
                        |c| c.tenant_id,
                        Stage2aCand::key,
                    );
                }
                if need_stage2c && t.cold_compressible_mib >= 2 {
                    let cand = Stage2cCand {
                        tenant_id: t.tenant_id,
                        prio: balloon_priority(t.role),
                        cold_mib: t.cold_compressible_mib,
                        idx,
                    };
                    c2c.push(
                        action_cap,
                        cand,
                        t.tenant_id,
                        cand.key(),
                        |c| c.tenant_id,
                        Stage2cCand::key,
                    );
                }
            }
        }

        if need_stage3
            && t.rss_mib > 0
            && let Some((score, reason)) = compute_oom_score(t, snapshot.total_ram_mib)
        {
            let cand = Stage3Cand {
                tenant_id: t.tenant_id,
                score,
                rss_mib: t.rss_mib,
                reason,
                idx,
            };
            c3.push(
                action_cap,
                cand,
                t.tenant_id,
                cand.key(),
                |c| c.tenant_id,
                Stage3Cand::key,
            );
        }
    }

    let headroom = finalize_headroom(
        policy,
        snapshot,
        idle_prewarm_mib,
        balloonable_mib,
        raw_cold_mib,
    );

    let mut action_count = 0usize;
    let mut remaining_deficit = deficit_mib;
    let mut planned_non_destructive_mib = 0u32;
    let mut planned_victim_reclaim_mib = 0u32;
    let mut dropped_ids = [TenantId(0); MAX_RECLAIM_ACTIONS];
    let mut dropped_len = 0usize;
    let mut dropped_bloom = 0u64;

    // Stage 1a: Drop idle prewarmed containers (largest RSS first, clean preferred over unsaved).
    for &cand in c1a.sorted_desc(Stage1aCand::key) {
        if remaining_deficit == 0 || action_count >= action_cap {
            break;
        }
        out_actions[action_count] = ReclaimAction::DropIdlePrewarm {
            tenant_id: cand.tenant_id,
            expected_reclaim_mib: cand.rss_mib,
        };
        dropped_ids[dropped_len] = cand.tenant_id;
        dropped_len += 1;
        dropped_bloom |= 1u64 << (cand.tenant_id.0 & 63);
        action_count += 1;
        planned_non_destructive_mib = planned_non_destructive_mib.saturating_add(cand.rss_mib);
        remaining_deficit = remaining_deficit.saturating_sub(cand.rss_mib);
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
    if need_stage2 && remaining_deficit > 0 && action_count < action_cap {
        for &cand in c2a.sorted_desc(Stage2aCand::key) {
            if remaining_deficit == 0 || action_count >= action_cap {
                break;
            }
            if (dropped_bloom & (1u64 << (cand.tenant_id.0 & 63))) != 0
                && dropped_ids[..dropped_len].contains(&cand.tenant_id)
            {
                continue;
            }
            let take = cand.avail.min(remaining_deficit);
            out_actions[action_count] = ReclaimAction::InflateBalloon {
                tenant_id: cand.tenant_id,
                target_reclaim_mib: take,
                floor_mib: cand.floor,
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

            for &cand in c2c.sorted_desc(Stage2cCand::key) {
                if remaining_deficit == 0 || pool_remaining_mib == 0 || action_count >= action_cap {
                    break;
                }
                if (dropped_bloom & (1u64 << (cand.tenant_id.0 & 63))) != 0
                    && dropped_ids[..dropped_len].contains(&cand.tenant_id)
                {
                    continue;
                }
                // Compressing `source_mib` consumes `source_mib / 2` in pool and frees `source_mib - source_mib / 2`.
                let max_by_pool = pool_remaining_mib.saturating_mul(2);
                let max_by_deficit = remaining_deficit.saturating_mul(2);
                let mut source_mib = cand.cold_mib.min(max_by_pool).min(max_by_deficit);
                // Ensure even MiB >= 2 so pool accounting is exact and conservative.
                source_mib &= !1u32;
                if source_mib < 2 {
                    break;
                }
                let pool_cost = source_mib / 2;
                let net_freed = source_mib - pool_cost;
                out_actions[action_count] = ReclaimAction::CompressColdPages {
                    tenant_id: cand.tenant_id,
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
    if need_stage3 && remaining_deficit > 0 {
        for &cand in c3.sorted_desc(Stage3Cand::key) {
            if remaining_deficit == 0 || action_count >= action_cap {
                break;
            }
            if (dropped_bloom & (1u64 << (cand.tenant_id.0 & 63))) != 0
                && dropped_ids[..dropped_len].contains(&cand.tenant_id)
            {
                continue;
            }
            out_actions[action_count] = ReclaimAction::TerminateVictim {
                tenant_id: cand.tenant_id,
                oom_score: cand.score,
                expected_reclaim_mib: cand.rss_mib,
                reason: cand.reason,
            };
            action_count += 1;
            state.oom_terminations_planned = state.oom_terminations_planned.saturating_add(1);
            planned_victim_reclaim_mib = planned_victim_reclaim_mib.saturating_add(cand.rss_mib);
            remaining_deficit = remaining_deficit.saturating_sub(cand.rss_mib);
        }

        if remaining_deficit > 0
            && (action_count >= action_cap
                && any_remaining_killable_tenant(tenants, &out_actions[..action_count]))
        {
            // Killable tenants still exist beyond action_cap, so do not mark unkillable exhaustion.
        } else if remaining_deficit > 0 {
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

    finalize_headroom(
        policy,
        snapshot,
        idle_prewarm_mib,
        balloonable_mib,
        raw_cold_mib,
    )
}

fn finalize_headroom(
    policy: &MemoryPressurePolicy,
    snapshot: &MemorySnapshot,
    idle_prewarm_mib: u32,
    balloonable_mib: u32,
    raw_cold_mib: u32,
) -> ReclaimHeadroom {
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

impl MemoryPressureSelftestReport {
    /// Formats this selftest report into caller-owned `out` without `format!` (`0` allocs once sized).
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(224);
        out.push_str("{\"hysteresis_verified\":");
        push_bool_lit(out, self.hysteresis_verified);
        out.push_str(",\"staged_reclaim_verified\":");
        push_bool_lit(out, self.staged_reclaim_verified);
        out.push_str(",\"balloon_floor_verified\":");
        push_bool_lit(out, self.balloon_floor_verified);
        out.push_str(",\"system_oom_immunity_verified\":");
        push_bool_lit(out, self.system_oom_immunity_verified);
        out.push_str(",\"codec_verified\":");
        push_bool_lit(out, self.codec_verified);
        out.push('}');
    }

    /// Serializes this selftest report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(224);
        self.write_json_into(&mut out);
        out
    }
}

#[inline]
fn push_bool_lit(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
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
