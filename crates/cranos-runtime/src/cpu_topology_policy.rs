//! Heterogeneous CPU topology, CCD/CCX & P/E-core workload placement,
//! SMT-aware AVX2 worker selection, and acoustic silence governor (`#2`, `#274`, `#1`).

#![forbid(unsafe_code)]

use alloc::string::String;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::notices::push_u64_dec;

/// Maximum logical CPUs represented in bitmask-backed topology plans.
pub const MAX_LOGICAL_CPUS: usize = 64;

/// Maximum distinct L3 cache domains (CCX/LLC) supported in one topology.
pub const MAX_CACHE_DOMAINS: usize = 16;

/// Magic bytes identifying a CRC32-authenticated CPU topology policy record (`CRNCPU01`).
pub const CPU_TOPOLOGY_POLICY_MAGIC: [u8; 8] = *b"CRNCPU01";

/// Binary codec version for `CRNCPU01` records.
pub const CPU_TOPOLOGY_POLICY_VERSION: u16 = 1;

/// Exact byte length of an encoded `CRNCPU01` policy record.
pub const ENCODED_POLICY_BYTES: usize = 24;

const DEFAULT_EMERGENCY_BYPASS_C: u8 = 88;
const CRITICAL_SAFETY_PPT_WATTS: u16 = 25;

/// L3 cache domain identifier (e.g. an AMD Zen CCX or an Intel shared LLC).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheDomainId(pub u8);

/// Package die / CCD identifier (e.g. CCD 0 vs CCD 1 on dual-CCD Ryzen CPUs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DieId(pub u8);

/// Microarchitectural core class on uniform or hybrid CPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreKind {
    /// High-IPC performance core (AMD Zen core or Intel P-core).
    Performance,
    /// Power-optimized efficiency core (Intel E-core).
    Efficiency,
}

impl CoreKind {
    /// Stable string label for diagnostics and JSON status responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Efficiency => "efficiency",
        }
    }
}

/// Hardware description of one logical CPU thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalCpu {
    /// Dense logical CPU index (`0..MAX_LOGICAL_CPUS`).
    pub logical_id: u8,
    /// Platform LAPIC/x2APIC identifier.
    pub apic_id: u32,
    /// Physical core identifier shared by SMT siblings.
    pub physical_core_id: u8,
    /// Logical ID of the SMT sibling sharing this physical core, if any.
    pub smt_sibling: Option<u8>,
    /// `true` when this logical CPU is the secondary SMT sibling of its core.
    pub is_smt_secondary: bool,
    /// Performance or efficiency core class.
    pub kind: CoreKind,
    /// CCD or die containing this core.
    pub die_id: DieId,
    /// L3 cache domain (CCX / LLC) containing this core.
    pub cache_domain: CacheDomainId,
}

/// Workload scheduling class for topology-aware placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkloadClass {
    /// Real-time desktop compositor and input core (always Core 0).
    DesktopCore0,
    /// Real-time VR NVENC / audio pipeline needing low cross-CCX latency.
    RealtimeVrAudio,
    /// AVX2/FMA LLM worker pool avoiding SMT sibling execution-unit contention.
    LlmSimdWorker,
    /// Interactive foreground application container or VM vCPU.
    ForegroundContainer,
    /// Background compilation, snapshot packing, or search indexing.
    BackgroundBuildOrPack,
}

impl WorkloadClass {
    /// Stable string label for diagnostics and JSON status responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesktopCore0 => "desktop_core0",
            Self::RealtimeVrAudio => "realtime_vr_audio",
            Self::LlmSimdWorker => "llm_simd_worker",
            Self::ForegroundContainer => "foreground_container",
            Self::BackgroundBuildOrPack => "background_build_or_pack",
        }
    }
}

/// Acoustic and thermal operating mode for the silence governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AcousticMode {
    /// Strict low-dBA ceiling, low package PPT cap, and deep CC6 coalescing.
    WhisperSilent,
    /// Silent during brief desktop bursts with smooth ramp under sustained load.
    BalancedAuto,
    /// Full package boost and faster thermal response for sustained VR or builds.
    MaxPerformance,
}

impl AcousticMode {
    /// Stable string label for diagnostics and JSON status responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WhisperSilent => "whisper_silent",
            Self::BalancedAuto => "balanced_auto",
            Self::MaxPerformance => "max_performance",
        }
    }

    /// Encodes the mode into its wire byte representation.
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::WhisperSilent => 0,
            Self::BalancedAuto => 1,
            Self::MaxPerformance => 2,
        }
    }

    /// Decodes a wire byte into an `AcousticMode`.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::WhisperSilent),
            1 => Some(Self::BalancedAuto),
            2 => Some(Self::MaxPerformance),
            _ => None,
        }
    }
}

/// Fail-closed validation, reservation, and codec errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopologyError {
    /// Topology had zero CPUs or exceeded `MAX_LOGICAL_CPUS`.
    InvalidLogicalCount,
    /// Logical CPU ID was out of bounds or duplicated.
    InvalidLogicalCpu,
    /// Two logical CPUs shared the same APIC identifier.
    DuplicateApicId,
    /// Logical CPU 0 (the desktop BSP) was missing.
    MissingCoreZero,
    /// Logical CPU 0 was not marked as a `Performance` core.
    CoreZeroNotPerformance,
    /// Logical CPU 0 was marked as an SMT secondary thread.
    CoreZeroMustBePrimaryThread,
    /// SMT sibling link was asymmetric, self-referential, or mismatched.
    InvalidSmtSibling,
    /// Physical core had more than two threads, missing primary thread, or mixed attributes.
    InvalidPhysicalCoreGrouping,
    /// Cache domain ID exceeded `MAX_CACHE_DOMAINS - 1`.
    InvalidCacheDomain,
    /// Reservation attempted to claim Core 0 or its SMT sibling.
    CoreZeroProtected,
    /// Reservation would drop free interactive performance cores below the configured floor.
    InteractiveReserveFloorBreached,
    /// Requested logical CPU is already reserved.
    CoreAlreadyReserved,
    /// Policy parameter was outside safe bounds.
    InvalidPolicyParameter,
    /// Serialized `CRNCPU01` policy record failed magic, version, length, reserved, or CRC32 checks.
    CorruptPolicyRecord,
}

impl fmt::Display for TopologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLogicalCount => write!(f, "invalid logical CPU count"),
            Self::InvalidLogicalCpu => write!(f, "invalid or duplicate logical CPU id"),
            Self::DuplicateApicId => write!(f, "duplicate APIC id in CPU topology"),
            Self::MissingCoreZero => write!(f, "CPU topology must include logical CPU 0"),
            Self::CoreZeroNotPerformance => write!(f, "logical CPU 0 must be a Performance core"),
            Self::CoreZeroMustBePrimaryThread => {
                write!(f, "logical CPU 0 must be a primary core thread")
            }
            Self::InvalidSmtSibling => write!(f, "invalid or asymmetric SMT sibling pairing"),
            Self::InvalidPhysicalCoreGrouping => {
                write!(f, "invalid physical core thread grouping")
            }
            Self::InvalidCacheDomain => write!(f, "cache domain id exceeds MAX_CACHE_DOMAINS"),
            Self::CoreZeroProtected => {
                write!(f, "Core 0 physical core is protected from reservation")
            }
            Self::InteractiveReserveFloorBreached => {
                write!(f, "reservation would breach minimum interactive core floor")
            }
            Self::CoreAlreadyReserved => write!(f, "logical CPU is already reserved"),
            Self::InvalidPolicyParameter => {
                write!(f, "CPU topology policy parameter out of bounds")
            }
            Self::CorruptPolicyRecord => write!(f, "corrupt or tampered CRNCPU01 policy record"),
        }
    }
}

/// Validated, zero-allocation CPU topology description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    cpus: [Option<LogicalCpu>; MAX_LOGICAL_CPUS],
    logical_count: u8,
    physical_core_count: u8,
    perf_core_count: u8,
    eff_core_count: u8,
    domain_count: u8,
    die_count: u8,
    primary_die: DieId,
    primary_cache_domain: CacheDomainId,
    core0_physical_id: u8,
    core0_family_mask: u64,
    all_mask: u64,
    primary_thread_mask: u64,
    perf_primary_mask: u64,
    eff_primary_mask: u64,
    primary_ccx_perf_mask: u64,
    primary_die_other_ccx_perf_mask: u64,
    other_die_perf_mask: u64,
    core0_smt_secondary_mask: u64,
    non_core0_smt_secondary_mask: u64,
}

impl CpuTopology {
    /// Validates and builds a `CpuTopology` fail-closed with zero heap allocations.
    pub fn new(entries: &[LogicalCpu]) -> Result<Self, TopologyError> {
        if entries.is_empty() || entries.len() > MAX_LOGICAL_CPUS {
            return Err(TopologyError::InvalidLogicalCount);
        }

        let mut cpus: [Option<LogicalCpu>; MAX_LOGICAL_CPUS] = [None; MAX_LOGICAL_CPUS];
        let mut apic_ids = [0u32; MAX_LOGICAL_CPUS];

        for (apic_len, &cpu) in entries.iter().enumerate() {
            let idx = usize::from(cpu.logical_id);
            if idx >= MAX_LOGICAL_CPUS || cpus[idx].is_some() {
                return Err(TopologyError::InvalidLogicalCpu);
            }
            if usize::from(cpu.cache_domain.0) >= MAX_CACHE_DOMAINS {
                return Err(TopologyError::InvalidCacheDomain);
            }
            if apic_ids[..apic_len].contains(&cpu.apic_id) {
                return Err(TopologyError::DuplicateApicId);
            }
            apic_ids[apic_len] = cpu.apic_id;
            cpus[idx] = Some(cpu);
        }

        let core0 = cpus[0].ok_or(TopologyError::MissingCoreZero)?;
        if core0.kind != CoreKind::Performance {
            return Err(TopologyError::CoreZeroNotPerformance);
        }
        if core0.is_smt_secondary {
            return Err(TopologyError::CoreZeroMustBePrimaryThread);
        }

        let mut phys_primary = [u8::MAX; MAX_LOGICAL_CPUS];
        let mut phys_secondary = [u8::MAX; MAX_LOGICAL_CPUS];
        let mut phys_seen = [false; MAX_LOGICAL_CPUS];
        let mut phys_kind = [CoreKind::Performance; MAX_LOGICAL_CPUS];
        let mut phys_die = [DieId(0); MAX_LOGICAL_CPUS];
        let mut phys_domain = [CacheDomainId(0); MAX_LOGICAL_CPUS];

        let mut domain_mask = 0u32;
        let mut die_seen = [false; 256];
        let mut die_count = 0u8;
        let mut all_mask = 0u64;
        let mut primary_thread_mask = 0u64;
        let mut perf_primary_mask = 0u64;
        let mut eff_primary_mask = 0u64;

        for (idx, maybe_cpu) in cpus.iter().enumerate() {
            let Some(cpu) = *maybe_cpu else { continue };
            let pid = usize::from(cpu.physical_core_id);
            if pid >= MAX_LOGICAL_CPUS {
                return Err(TopologyError::InvalidPhysicalCoreGrouping);
            }

            if !phys_seen[pid] {
                phys_seen[pid] = true;
                phys_kind[pid] = cpu.kind;
                phys_die[pid] = cpu.die_id;
                phys_domain[pid] = cpu.cache_domain;
            } else if phys_kind[pid] != cpu.kind
                || phys_die[pid] != cpu.die_id
                || phys_domain[pid] != cpu.cache_domain
            {
                return Err(TopologyError::InvalidPhysicalCoreGrouping);
            }

            if cpu.is_smt_secondary {
                if phys_secondary[pid] != u8::MAX {
                    return Err(TopologyError::InvalidPhysicalCoreGrouping);
                }
                phys_secondary[pid] = cpu.logical_id;
            } else {
                if phys_primary[pid] != u8::MAX {
                    return Err(TopologyError::InvalidPhysicalCoreGrouping);
                }
                phys_primary[pid] = cpu.logical_id;
            }

            if let Some(sib_id) = cpu.smt_sibling {
                let sib_idx = usize::from(sib_id);
                if sib_idx >= MAX_LOGICAL_CPUS || sib_idx == idx {
                    return Err(TopologyError::InvalidSmtSibling);
                }
                let Some(sib) = cpus[sib_idx] else {
                    return Err(TopologyError::InvalidSmtSibling);
                };
                if sib.smt_sibling != Some(cpu.logical_id)
                    || sib.physical_core_id != cpu.physical_core_id
                    || sib.kind != cpu.kind
                    || sib.die_id != cpu.die_id
                    || sib.cache_domain != cpu.cache_domain
                    || sib.is_smt_secondary == cpu.is_smt_secondary
                {
                    return Err(TopologyError::InvalidSmtSibling);
                }
            } else if cpu.is_smt_secondary {
                return Err(TopologyError::InvalidSmtSibling);
            }

            let bit = 1u64 << idx;
            all_mask |= bit;
            if !cpu.is_smt_secondary {
                primary_thread_mask |= bit;
                match cpu.kind {
                    CoreKind::Performance => perf_primary_mask |= bit,
                    CoreKind::Efficiency => eff_primary_mask |= bit,
                }
            }
            domain_mask |= 1u32 << cpu.cache_domain.0;
            let die_idx = usize::from(cpu.die_id.0);
            if !die_seen[die_idx] {
                die_seen[die_idx] = true;
                die_count = die_count.saturating_add(1);
            }
        }

        let mut physical_core_count = 0u8;
        let mut perf_core_count = 0u8;
        let mut eff_core_count = 0u8;
        for pid in 0..MAX_LOGICAL_CPUS {
            if !phys_seen[pid] {
                continue;
            }
            if phys_primary[pid] == u8::MAX {
                return Err(TopologyError::InvalidPhysicalCoreGrouping);
            }
            if phys_secondary[pid] != u8::MAX {
                let p_cpu = cpus[usize::from(phys_primary[pid])].unwrap();
                let s_cpu = cpus[usize::from(phys_secondary[pid])].unwrap();
                if p_cpu.smt_sibling != Some(s_cpu.logical_id)
                    || s_cpu.smt_sibling != Some(p_cpu.logical_id)
                {
                    return Err(TopologyError::InvalidSmtSibling);
                }
            }
            physical_core_count = physical_core_count.saturating_add(1);
            match phys_kind[pid] {
                CoreKind::Performance => perf_core_count = perf_core_count.saturating_add(1),
                CoreKind::Efficiency => eff_core_count = eff_core_count.saturating_add(1),
            }
        }

        let mut core0_family_mask = 1u64;
        if let Some(sib) = core0.smt_sibling {
            core0_family_mask |= 1u64 << sib;
        }

        let mut primary_ccx_perf_mask = 0u64;
        let mut primary_die_other_ccx_perf_mask = 0u64;
        let mut other_die_perf_mask = 0u64;
        for (idx, maybe_cpu) in cpus.iter().enumerate() {
            let Some(cpu) = *maybe_cpu else { continue };
            if cpu.is_smt_secondary || cpu.kind != CoreKind::Performance {
                continue;
            }
            let bit = 1u64 << idx;
            if cpu.cache_domain == core0.cache_domain {
                primary_ccx_perf_mask |= bit;
            } else if cpu.die_id == core0.die_id {
                primary_die_other_ccx_perf_mask |= bit;
            } else {
                other_die_perf_mask |= bit;
            }
        }
        let smt_secondary_mask = all_mask & !primary_thread_mask;
        let core0_smt_secondary_mask = core0_family_mask & !1u64;
        let non_core0_smt_secondary_mask = smt_secondary_mask & !core0_smt_secondary_mask;

        Ok(Self {
            cpus,
            logical_count: entries.len() as u8,
            physical_core_count,
            perf_core_count,
            eff_core_count,
            domain_count: domain_mask.count_ones() as u8,
            die_count,
            primary_die: core0.die_id,
            primary_cache_domain: core0.cache_domain,
            core0_physical_id: core0.physical_core_id,
            core0_family_mask,
            all_mask,
            primary_thread_mask,
            perf_primary_mask,
            eff_primary_mask,
            primary_ccx_perf_mask,
            primary_die_other_ccx_perf_mask,
            other_die_perf_mask,
            core0_smt_secondary_mask,
            non_core0_smt_secondary_mask,
        })
    }

    /// Preset for AMD Ryzen 9 3950X: 16 Performance physical cores / 32 SMT threads,
    /// 2 CCDs (`DieId(0..2)`), 4 CCXs (`CacheDomainId(0..4)`), physical-first numbering
    /// (`0..16` primary threads, `16..32` SMT siblings).
    pub fn ryzen_9_3950x() -> Self {
        let mut entries = [LogicalCpu {
            logical_id: 0,
            apic_id: 0,
            physical_core_id: 0,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        }; 32];

        for core in 0..16u8 {
            let die = DieId(core / 8);
            let ccx = CacheDomainId(core / 4);
            let sibling = core + 16;
            entries[usize::from(core)] = LogicalCpu {
                logical_id: core,
                apic_id: u32::from(core) * 2,
                physical_core_id: core,
                smt_sibling: Some(sibling),
                is_smt_secondary: false,
                kind: CoreKind::Performance,
                die_id: die,
                cache_domain: ccx,
            };
            entries[usize::from(sibling)] = LogicalCpu {
                logical_id: sibling,
                apic_id: u32::from(core) * 2 + 1,
                physical_core_id: core,
                smt_sibling: Some(core),
                is_smt_secondary: true,
                kind: CoreKind::Performance,
                die_id: die,
                cache_domain: ccx,
            };
        }

        Self::new(&entries).expect("Ryzen 9 3950X topology preset is valid")
    }

    /// Preset for an Intel Hybrid desktop/mobile processor: 6 Performance cores (12 threads
    /// with SMT) + 8 Efficiency cores (no SMT), sharing LLC `CacheDomainId(0)` on `DieId(0)`.
    /// Logical IDs: `0..6` P-core primaries, `6..12` P-core SMT siblings, `12..20` E-cores.
    pub fn intel_hybrid_6p_8e() -> Self {
        let mut entries = [LogicalCpu {
            logical_id: 0,
            apic_id: 0,
            physical_core_id: 0,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        }; 20];

        for p in 0..6u8 {
            let sib = p + 6;
            entries[usize::from(p)] = LogicalCpu {
                logical_id: p,
                apic_id: u32::from(p) * 2,
                physical_core_id: p,
                smt_sibling: Some(sib),
                is_smt_secondary: false,
                kind: CoreKind::Performance,
                die_id: DieId(0),
                cache_domain: CacheDomainId(0),
            };
            entries[usize::from(sib)] = LogicalCpu {
                logical_id: sib,
                apic_id: u32::from(p) * 2 + 1,
                physical_core_id: p,
                smt_sibling: Some(p),
                is_smt_secondary: true,
                kind: CoreKind::Performance,
                die_id: DieId(0),
                cache_domain: CacheDomainId(0),
            };
        }

        for e in 0..8u8 {
            let logical = 12 + e;
            let phys = 6 + e;
            entries[usize::from(logical)] = LogicalCpu {
                logical_id: logical,
                apic_id: 16 + u32::from(e),
                physical_core_id: phys,
                smt_sibling: None,
                is_smt_secondary: false,
                kind: CoreKind::Efficiency,
                die_id: DieId(0),
                cache_domain: CacheDomainId(0),
            };
        }

        Self::new(&entries).expect("Intel Hybrid 6P+8E topology preset is valid")
    }

    /// Builds a uniform Performance-core SMP topology for generic bare-metal or QEMU hosts.
    pub fn uniform_smp(physical_cores: usize) -> Result<Self, TopologyError> {
        if physical_cores == 0 || physical_cores > MAX_LOGICAL_CPUS {
            return Err(TopologyError::InvalidLogicalCount);
        }
        let mut entries = [LogicalCpu {
            logical_id: 0,
            apic_id: 0,
            physical_core_id: 0,
            smt_sibling: None,
            is_smt_secondary: false,
            kind: CoreKind::Performance,
            die_id: DieId(0),
            cache_domain: CacheDomainId(0),
        }; MAX_LOGICAL_CPUS];

        for (core, slot) in entries.iter_mut().enumerate().take(physical_cores) {
            let c = core as u8;
            let ccx = (c / 4).min((MAX_CACHE_DOMAINS - 1) as u8);
            let die = if physical_cores > 8 { c / 8 } else { 0 };
            *slot = LogicalCpu {
                logical_id: c,
                apic_id: u32::from(c),
                physical_core_id: c,
                smt_sibling: None,
                is_smt_secondary: false,
                kind: CoreKind::Performance,
                die_id: DieId(die),
                cache_domain: CacheDomainId(ccx),
            };
        }
        Self::new(&entries[..physical_cores])
    }

    /// Total logical CPU threads in the topology.
    pub const fn logical_count(&self) -> u8 {
        self.logical_count
    }

    /// Total physical cores in the topology.
    pub const fn physical_core_count(&self) -> u8 {
        self.physical_core_count
    }

    /// Number of physical `Performance` cores.
    pub const fn perf_core_count(&self) -> u8 {
        self.perf_core_count
    }

    /// Number of physical `Efficiency` cores.
    pub const fn eff_core_count(&self) -> u8 {
        self.eff_core_count
    }

    /// Number of distinct L3 cache domains (CCX/LLC).
    pub const fn cache_domain_count(&self) -> u8 {
        self.domain_count
    }

    /// Number of distinct dies / CCDs.
    pub const fn die_count(&self) -> u8 {
        self.die_count
    }

    /// Returns the descriptor for `logical_id`, if present.
    pub fn cpu(&self, logical_id: u8) -> Option<LogicalCpu> {
        let idx = usize::from(logical_id);
        if idx < MAX_LOGICAL_CPUS {
            self.cpus[idx]
        } else {
            None
        }
    }

    /// Bitmask of every valid logical CPU in the topology.
    pub const fn all_mask(&self) -> u64 {
        self.all_mask
    }

    /// Bitmask of every primary (non-SMT-secondary) thread.
    pub const fn primary_thread_mask(&self) -> u64 {
        self.primary_thread_mask
    }

    /// Bitmask of primary `Performance` core threads.
    pub const fn perf_primary_mask(&self) -> u64 {
        self.perf_primary_mask
    }

    /// Bitmask of primary `Efficiency` core threads.
    pub const fn eff_primary_mask(&self) -> u64 {
        self.eff_primary_mask
    }

    /// Bitmask covering Core 0 and its SMT sibling (if any).
    pub const fn core0_family_mask(&self) -> u64 {
        self.core0_family_mask
    }

    /// Returns `true` when both `Performance` and `Efficiency` cores are present.
    pub const fn has_hybrid_cores(&self) -> bool {
        self.eff_core_count > 0
    }

    /// Returns `true` when multiple dies / CCDs are present.
    pub const fn has_multiple_dies(&self) -> bool {
        self.die_count > 1
    }

    /// Returns `true` when any physical core exposes an SMT sibling.
    pub const fn has_smt(&self) -> bool {
        self.logical_count > self.physical_core_count
    }

    /// Primary die / CCD hosting Core 0.
    pub const fn primary_die(&self) -> DieId {
        self.primary_die
    }

    /// Primary L3 cache domain hosting Core 0.
    pub const fn primary_cache_domain(&self) -> CacheDomainId {
        self.primary_cache_domain
    }

    fn effective_interactive_floor(&self, configured_floor: u8) -> u8 {
        configured_floor.max(1).min(self.perf_core_count.max(1))
    }

    fn expand_reserved_siblings(&self, mask: u64) -> u64 {
        let mut expanded = mask & self.all_mask;
        let mut bits = expanded;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if let Some(cpu) = self.cpus[idx]
                && let Some(sib) = cpu.smt_sibling
            {
                expanded |= 1u64 << sib;
            }
        }
        expanded
    }
}

/// Request describing a workload placement query against the arbiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacementRequest {
    /// Workload class controlling core kind, locality, and SMT rules.
    pub class: WorkloadClass,
    /// Number of worker threads requested.
    pub desired_workers: u8,
    /// Additional live reserved logical CPU bitmask (ORed with arbiter reservations).
    pub reserved_mask: u64,
    /// Permits spilling onto SMT siblings strictly after all physical cores are used
    /// (for `LlmSimdWorker`, additionally gated by `CpuTopologyPolicy::smt_for_simd`).
    pub allow_smt_overflow: bool,
}

/// Zero-allocation deterministic placement decision returned by `CorePoolArbiter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacementPlan {
    /// Workload class this plan was computed for.
    pub class: WorkloadClass,
    /// Bitmask of all selected logical CPUs.
    pub cpu_mask: u64,
    /// Ordered logical CPU IDs (`0..count`).
    pub selected: [u8; MAX_LOGICAL_CPUS],
    /// Number of logical CPUs selected.
    pub count: u8,
    /// Distinct physical cores represented in `selected`.
    pub physical_cores_used: u8,
    /// Secondary SMT sibling threads included in `selected`.
    pub smt_siblings_used: u8,
    /// Distinct L3 cache domains spanned by `selected`.
    pub domains_spanned: u8,
    /// Distinct dies / CCDs spanned by `selected`.
    pub dies_spanned: u8,
    /// Number of `Efficiency` cores included in `selected`.
    pub used_efficiency_cores: u8,
    /// `true` when no two selected logical CPUs share a physical core.
    pub smt_free: bool,
    /// `true` when no selected CPU lies in Core 0's L3 cache domain (vacuously true if empty).
    pub isolated_from_core0_ccx: bool,
}

impl PlacementPlan {
    /// Ordered slice of selected logical CPU IDs.
    pub fn cpus(&self) -> &[u8] {
        &self.selected[..usize::from(self.count)]
    }

    /// Writes selected logical CPU IDs as a compact JSON integer array into `out` (`0` allocs once sized).
    pub fn write_json_array_into(&self, out: &mut String) {
        out.push('[');
        for (idx, &cpu_id) in self.cpus().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            push_u64_dec(out, u64::from(cpu_id));
        }
        out.push(']');
    }
}

/// Persistent CPU topology & acoustic silence configuration (`CRNCPU01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuTopologyPolicy {
    /// Active acoustic/thermal operating profile.
    pub acoustic_mode: AcousticMode,
    /// Minimum unreserved primary `Performance` cores kept free for interactive work (>= 1).
    pub min_interactive_reserve: u8,
    /// Anti-fan-breathing burst dwell window in milliseconds before ramping fan up.
    pub burst_dwell_ms: u16,
    /// Maximum fan duty percent permitted in `WhisperSilent` mode below `critical_c`.
    pub max_fan_pct_quiet: u8,
    /// Critical package temperature (°C) triggering unconditional 100% thermal safety override.
    pub critical_c: u8,
    /// When `false` (default), AVX2/FMA SIMD LLM pools never use SMT sibling threads.
    pub smt_for_simd: bool,
}

impl Default for CpuTopologyPolicy {
    fn default() -> Self {
        Self {
            acoustic_mode: AcousticMode::BalancedAuto,
            min_interactive_reserve: 2,
            burst_dwell_ms: 1500,
            max_fan_pct_quiet: 45,
            critical_c: 95,
            smt_for_simd: false,
        }
    }
}

impl CpuTopologyPolicy {
    /// Validates all policy bounds fail-closed.
    pub const fn validate(&self) -> Result<(), TopologyError> {
        if self.min_interactive_reserve < 1 || self.min_interactive_reserve > 16 {
            return Err(TopologyError::InvalidPolicyParameter);
        }
        if self.burst_dwell_ms > 30_000 {
            return Err(TopologyError::InvalidPolicyParameter);
        }
        if self.max_fan_pct_quiet < 25 || self.max_fan_pct_quiet > 100 {
            return Err(TopologyError::InvalidPolicyParameter);
        }
        if self.critical_c < 80 || self.critical_c > 105 {
            return Err(TopologyError::InvalidPolicyParameter);
        }
        Ok(())
    }

    /// Derives the concrete acoustic envelope for this policy.
    pub const fn acoustic_envelope(&self) -> AcousticEnvelope {
        let emergency_bypass_c = if self.critical_c > 7 {
            let candidate = self.critical_c - 7;
            if candidate < DEFAULT_EMERGENCY_BYPASS_C {
                candidate
            } else {
                DEFAULT_EMERGENCY_BYPASS_C
            }
        } else {
            self.critical_c
        };

        match self.acoustic_mode {
            AcousticMode::WhisperSilent => AcousticEnvelope {
                mode: AcousticMode::WhisperSilent,
                package_ppt_watts: 35,
                target_temp_c: 72,
                quiet_floor_fan_pct: 20,
                max_fan_pct: self.max_fan_pct_quiet,
                burst_dwell_ms: self.burst_dwell_ms,
                emergency_bypass_c,
                critical_c: self.critical_c,
                max_ramp_up_pct_per_sec: 4,
                max_ramp_down_pct_per_sec: 3,
                prefer_deep_cc6_coalescing: true,
            },
            AcousticMode::BalancedAuto => AcousticEnvelope {
                mode: AcousticMode::BalancedAuto,
                package_ppt_watts: 65,
                target_temp_c: 78,
                quiet_floor_fan_pct: 22,
                max_fan_pct: 72,
                burst_dwell_ms: self.burst_dwell_ms,
                emergency_bypass_c,
                critical_c: self.critical_c,
                max_ramp_up_pct_per_sec: 8,
                max_ramp_down_pct_per_sec: 5,
                prefer_deep_cc6_coalescing: true,
            },
            AcousticMode::MaxPerformance => {
                let perf_dwell = if self.burst_dwell_ms < 400 {
                    self.burst_dwell_ms
                } else {
                    400
                };
                AcousticEnvelope {
                    mode: AcousticMode::MaxPerformance,
                    package_ppt_watts: 105,
                    target_temp_c: 85,
                    quiet_floor_fan_pct: 30,
                    max_fan_pct: 100,
                    burst_dwell_ms: perf_dwell,
                    emergency_bypass_c,
                    critical_c: self.critical_c,
                    max_ramp_up_pct_per_sec: 25,
                    max_ramp_down_pct_per_sec: 10,
                    prefer_deep_cc6_coalescing: false,
                }
            }
        }
    }

    /// Encodes the policy into a caller-supplied 24-byte `CRNCPU01` buffer (`0` heap allocs).
    pub fn encode_into(&self, out: &mut [u8; ENCODED_POLICY_BYTES]) {
        out[0..8].copy_from_slice(&CPU_TOPOLOGY_POLICY_MAGIC);
        out[8..10].copy_from_slice(&CPU_TOPOLOGY_POLICY_VERSION.to_le_bytes());
        out[10] = self.acoustic_mode.to_u8();
        out[11] = self.min_interactive_reserve;
        out[12..14].copy_from_slice(&self.burst_dwell_ms.to_le_bytes());
        out[14] = self.max_fan_pct_quiet;
        out[15] = self.critical_c;
        out[16] = u8::from(self.smt_for_simd);
        out[17..20].fill(0);
        let crc = crc32_ieee(&out[0..20]);
        out[20..24].copy_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNCPU01` record.
    pub fn encode(&self) -> [u8; ENCODED_POLICY_BYTES] {
        let mut buf = [0u8; ENCODED_POLICY_BYTES];
        self.encode_into(&mut buf);
        buf
    }

    /// Decodes and authenticates a `CRNCPU01` record, failing closed on any tamper or bounds error.
    pub fn decode(bytes: &[u8]) -> Result<Self, TopologyError> {
        if bytes.len() != ENCODED_POLICY_BYTES {
            return Err(TopologyError::CorruptPolicyRecord);
        }
        if bytes[0..8] != CPU_TOPOLOGY_POLICY_MAGIC {
            return Err(TopologyError::CorruptPolicyRecord);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != CPU_TOPOLOGY_POLICY_VERSION {
            return Err(TopologyError::CorruptPolicyRecord);
        }
        if bytes[17..20] != [0, 0, 0] || (bytes[16] & !1) != 0 {
            return Err(TopologyError::CorruptPolicyRecord);
        }
        let stored_crc = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if crc32_ieee(&bytes[0..20]) != stored_crc {
            return Err(TopologyError::CorruptPolicyRecord);
        }
        let acoustic_mode =
            AcousticMode::from_u8(bytes[10]).ok_or(TopologyError::CorruptPolicyRecord)?;
        let policy = Self {
            acoustic_mode,
            min_interactive_reserve: bytes[11],
            burst_dwell_ms: u16::from_le_bytes([bytes[12], bytes[13]]),
            max_fan_pct_quiet: bytes[14],
            critical_c: bytes[15],
            smt_for_simd: (bytes[16] & 1) != 0,
        };
        policy
            .validate()
            .map_err(|_| TopologyError::CorruptPolicyRecord)?;
        Ok(policy)
    }

    /// Decodes a `CRNCPU01` record or returns `Self::default()` if invalid or corrupt.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_default()
    }
}

/// Core reservation and workload placement arbiter enforcing Core 0 protection,
/// interactive floor guarantees, SMT-free AVX2 selection, and CCD/E-core isolation.
#[derive(Clone, Debug)]
pub struct CorePoolArbiter {
    topology: CpuTopology,
    policy: CpuTopologyPolicy,
    reserved_mask: u64,
    denied_core0_reservations: u64,
    denied_floor_reservations: u64,
}

impl CorePoolArbiter {
    /// Creates an arbiter for a validated topology and policy.
    pub fn new(topology: CpuTopology, policy: CpuTopologyPolicy) -> Result<Self, TopologyError> {
        policy.validate()?;
        Ok(Self {
            topology,
            policy,
            reserved_mask: 0,
            denied_core0_reservations: 0,
            denied_floor_reservations: 0,
        })
    }

    /// Returns the validated CPU topology.
    pub const fn topology(&self) -> &CpuTopology {
        &self.topology
    }

    /// Returns the active CPU topology policy.
    pub const fn policy(&self) -> CpuTopologyPolicy {
        self.policy
    }

    /// Updates the active policy after validation.
    pub fn set_policy(&mut self, policy: CpuTopologyPolicy) -> Result<(), TopologyError> {
        policy.validate()?;
        let new_floor = self
            .topology
            .effective_interactive_floor(policy.min_interactive_reserve);
        let free_perf = self.free_perf_primary_count(self.reserved_mask);
        if free_perf < new_floor {
            return Err(TopologyError::InteractiveReserveFloorBreached);
        }
        self.policy = policy;
        Ok(())
    }

    /// Bitmask of currently reserved logical CPUs.
    pub const fn reserved_mask(&self) -> u64 {
        self.reserved_mask
    }

    /// Count of rejected Core 0 / Core 0 sibling reservation attempts.
    pub const fn denied_core0_reservations(&self) -> u64 {
        self.denied_core0_reservations
    }

    /// Count of rejected reservations that would have breached the interactive core floor.
    pub const fn denied_floor_reservations(&self) -> u64 {
        self.denied_floor_reservations
    }

    /// Attempts to reserve a single logical CPU for a dedicated guest or service.
    pub fn reserve_core(&mut self, logical_id: u8) -> Result<(), TopologyError> {
        if usize::from(logical_id) >= MAX_LOGICAL_CPUS {
            return Err(TopologyError::InvalidLogicalCpu);
        }
        self.reserve_mask(1u64 << logical_id)
    }

    /// Attempts to reserve a bitmask of logical CPUs atomically, failing closed if Core 0
    /// is targeted or the minimum interactive performance core floor would be breached.
    pub fn reserve_mask(&mut self, mask: u64) -> Result<(), TopologyError> {
        if mask == 0 {
            return Ok(());
        }
        if (mask & !self.topology.all_mask) != 0 {
            return Err(TopologyError::InvalidLogicalCpu);
        }
        if (mask & self.topology.core0_family_mask) != 0 {
            self.denied_core0_reservations = self.denied_core0_reservations.saturating_add(1);
            return Err(TopologyError::CoreZeroProtected);
        }
        if (mask & self.topology.expand_reserved_siblings(self.reserved_mask)) != 0 {
            return Err(TopologyError::CoreAlreadyReserved);
        }
        let next_reserved = self.reserved_mask | mask;
        let floor = self
            .topology
            .effective_interactive_floor(self.policy.min_interactive_reserve);
        if self.free_perf_primary_count(next_reserved) < floor {
            self.denied_floor_reservations = self.denied_floor_reservations.saturating_add(1);
            return Err(TopologyError::InteractiveReserveFloorBreached);
        }
        self.reserved_mask = next_reserved;
        Ok(())
    }

    /// Releases a previously reserved logical CPU.
    pub fn release_core(&mut self, logical_id: u8) {
        if usize::from(logical_id) < MAX_LOGICAL_CPUS {
            self.reserved_mask &= !(1u64 << logical_id);
        }
    }

    /// Releases a bitmask of previously reserved logical CPUs.
    pub fn release_mask(&mut self, mask: u64) {
        self.reserved_mask &= !mask;
    }

    /// Computes a deterministic, zero-allocation placement plan for `req`.
    pub fn plan_placement(&self, req: PlacementRequest) -> Result<PlacementPlan, TopologyError> {
        let mut builder = PlanBuilder::new(req.class, &self.topology);
        let desired = usize::from(req.desired_workers).min(MAX_LOGICAL_CPUS);
        if desired == 0 {
            return Ok(builder.finish());
        }

        let effective_reserved = self
            .topology
            .expand_reserved_siblings(self.reserved_mask | req.reserved_mask);

        let t = &self.topology;
        match req.class {
            WorkloadClass::DesktopCore0 => {
                builder.push(0);
            }
            WorkloadClass::RealtimeVrAudio => {
                let unblocked = !(effective_reserved | t.core0_family_mask);
                builder.append_mask(desired, t.primary_ccx_perf_mask & unblocked);
                builder.append_mask(desired, t.primary_die_other_ccx_perf_mask & unblocked);
                builder.append_mask(desired, t.other_die_perf_mask & unblocked);
                builder.append_mask(desired, t.eff_primary_mask & unblocked);
                if builder.count == 0 {
                    // Single-core fallback keeps audio/VR functional on 1-vCPU QEMU.
                    builder.push(0);
                }
            }
            WorkloadClass::LlmSimdWorker => {
                let unblocked = !effective_reserved;
                let primary_ccx_mask = t.primary_ccx_perf_mask & unblocked;
                let primary_die_other_mask = t.primary_die_other_ccx_perf_mask & unblocked;
                let primary_ccx_free = primary_ccx_mask.count_ones() as usize;
                let primary_die_free =
                    primary_ccx_free + (primary_die_other_mask.count_ones() as usize);

                if (effective_reserved & 1) == 0 {
                    builder.push(0);
                }
                if desired <= primary_ccx_free {
                    builder.append_mask(desired, primary_ccx_mask);
                } else if desired <= primary_die_free {
                    builder.append_mask(desired, primary_ccx_mask);
                    builder.append_mask(desired, primary_die_other_mask);
                } else {
                    // Fill primary CCX, rest of primary CCD, remaining CCDs (grouped by CCX),
                    // then Efficiency physical cores — strictly physical cores first!
                    builder.append_mask(desired, primary_ccx_mask);
                    builder.append_mask(desired, primary_die_other_mask);
                    builder.append_mask(desired, t.other_die_perf_mask & unblocked);
                    builder.append_mask(desired, t.eff_primary_mask & unblocked);
                }

                // Never use SMT siblings for AVX2/FMA SIMD unless both caller and policy opt in.
                if builder.count < desired && req.allow_smt_overflow && self.policy.smt_for_simd {
                    builder.append_mask(desired, t.non_core0_smt_secondary_mask & unblocked);
                    builder.append_mask(desired, t.core0_smt_secondary_mask & unblocked);
                }
            }
            WorkloadClass::ForegroundContainer => {
                let unblocked = !(effective_reserved | t.core0_family_mask);
                builder.append_mask(desired, t.other_die_perf_mask & unblocked);
                builder.append_mask(desired, t.primary_die_other_ccx_perf_mask & unblocked);
                builder.append_mask(desired, t.primary_ccx_perf_mask & unblocked);
                builder.append_mask(desired, t.eff_primary_mask & unblocked);
                if builder.count < desired && req.allow_smt_overflow {
                    builder.append_mask(desired, t.non_core0_smt_secondary_mask & unblocked);
                    builder.append_mask(desired, t.core0_smt_secondary_mask & unblocked);
                }
            }
            WorkloadClass::BackgroundBuildOrPack => {
                let unblocked = !(effective_reserved | t.core0_family_mask);
                // 1. Always prefer Efficiency cores first on hybrid CPUs (does not consume P-core floor).
                builder.append_mask(desired, t.eff_primary_mask & unblocked);

                // 2. Remaining capacity may use Performance cores away from Core 0's CCX/CCD,
                // strictly bounded so >= min_interactive_reserve primary P-cores stay free!
                let floor =
                    usize::from(t.effective_interactive_floor(self.policy.min_interactive_reserve));
                let free_perf = usize::from(self.free_perf_primary_count(effective_reserved));
                let perf_budget = free_perf.saturating_sub(floor);
                let limit_with_perf = desired.min(builder.count.saturating_add(perf_budget));

                builder.append_mask(limit_with_perf, t.other_die_perf_mask & unblocked);
                builder.append_mask(
                    limit_with_perf,
                    t.primary_die_other_ccx_perf_mask & unblocked,
                );
                builder.append_mask(limit_with_perf, t.primary_ccx_perf_mask & unblocked);
            }
        }

        Ok(builder.finish())
    }

    fn free_perf_primary_count(&self, reserved_mask: u64) -> u8 {
        let expanded = self.topology.expand_reserved_siblings(reserved_mask);
        (self.topology.perf_primary_mask & !expanded).count_ones() as u8
    }

    /// Formats live arbiter placement plans and acoustic envelope as JSON into `out` (`0` allocs once sized).
    pub fn write_status_json_into(&self, extra_reserved_mask: u64, out: &mut String) {
        out.clear();
        let envelope = self.policy.acoustic_envelope();
        let workers = self.topology.physical_core_count().min(64);
        let llm = self.plan_placement(PlacementRequest {
            class: WorkloadClass::LlmSimdWorker,
            desired_workers: workers,
            reserved_mask: extra_reserved_mask,
            allow_smt_overflow: false,
        });
        let vr = self.plan_placement(PlacementRequest {
            class: WorkloadClass::RealtimeVrAudio,
            desired_workers: 2,
            reserved_mask: extra_reserved_mask,
            allow_smt_overflow: false,
        });
        let bg = self.plan_placement(PlacementRequest {
            class: WorkloadClass::BackgroundBuildOrPack,
            desired_workers: workers,
            reserved_mask: extra_reserved_mask,
            allow_smt_overflow: false,
        });
        out.reserve(512);
        out.push_str("{\"ok\":true,\"version\":");
        push_u64_dec(out, u64::from(CPU_TOPOLOGY_POLICY_VERSION));
        out.push_str(",\"phys_cores\":");
        push_u64_dec(out, u64::from(self.topology.physical_core_count()));
        out.push_str(",\"perf_cores\":");
        push_u64_dec(out, u64::from(self.topology.perf_core_count()));
        out.push_str(",\"eff_cores\":");
        push_u64_dec(out, u64::from(self.topology.eff_core_count()));
        out.push_str(",\"acoustic_mode\":\"");
        out.push_str(self.policy.acoustic_mode.as_str());
        out.push_str("\",\"package_ppt_watts\":");
        push_u64_dec(out, u64::from(envelope.package_ppt_watts));
        out.push_str(",\"llm_simd_workers\":");
        if let Ok(ref plan) = llm {
            plan.write_json_array_into(out);
        } else {
            out.push_str("[]");
        }
        out.push_str(",\"realtime_vr_audio\":");
        if let Ok(ref plan) = vr {
            plan.write_json_array_into(out);
        } else {
            out.push_str("[]");
        }
        out.push_str(",\"background_build_or_pack\":");
        if let Ok(ref plan) = bg {
            plan.write_json_array_into(out);
        } else {
            out.push_str("[]");
        }
        out.push_str("}\n");
    }
}

struct PlanBuilder<'a> {
    class: WorkloadClass,
    topology: &'a CpuTopology,
    selected: [u8; MAX_LOGICAL_CPUS],
    count: usize,
    cpu_mask: u64,
    phys_mask: u64,
    smt_siblings_used: u8,
    domain_mask: u32,
    die_seen: [u64; 4],
    dies_spanned: u8,
    used_efficiency_cores: u8,
    smt_free: bool,
    isolated_from_core0_ccx: bool,
}

impl<'a> PlanBuilder<'a> {
    fn new(class: WorkloadClass, topology: &'a CpuTopology) -> Self {
        Self {
            class,
            topology,
            selected: [0; MAX_LOGICAL_CPUS],
            count: 0,
            cpu_mask: 0,
            phys_mask: 0,
            smt_siblings_used: 0,
            domain_mask: 0,
            die_seen: [0; 4],
            dies_spanned: 0,
            used_efficiency_cores: 0,
            smt_free: true,
            isolated_from_core0_ccx: true,
        }
    }

    #[inline]
    fn append_mask(&mut self, limit: usize, mut mask: u64) {
        while self.count < limit && mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.push(idx as u8);
        }
    }

    fn push(&mut self, logical_id: u8) {
        let idx = usize::from(logical_id);
        if idx >= MAX_LOGICAL_CPUS || self.count >= MAX_LOGICAL_CPUS {
            return;
        }
        let bit = 1u64 << idx;
        if (self.cpu_mask & bit) != 0 {
            return;
        }
        let Some(cpu) = self.topology.cpus[idx] else {
            return;
        };

        self.selected[self.count] = logical_id;
        self.count += 1;
        self.cpu_mask |= bit;

        let pbit = 1u64 << cpu.physical_core_id;
        if (self.phys_mask & pbit) != 0 {
            self.smt_free = false;
        }
        self.phys_mask |= pbit;

        if cpu.is_smt_secondary {
            self.smt_siblings_used = self.smt_siblings_used.saturating_add(1);
        }
        if cpu.kind == CoreKind::Efficiency {
            self.used_efficiency_cores = self.used_efficiency_cores.saturating_add(1);
        }
        if cpu.cache_domain == self.topology.primary_cache_domain {
            self.isolated_from_core0_ccx = false;
        }
        self.domain_mask |= 1u32 << cpu.cache_domain.0;
        let die_idx = usize::from(cpu.die_id.0);
        let word = die_idx >> 6;
        let dbit = 1u64 << (die_idx & 63);
        if (self.die_seen[word] & dbit) == 0 {
            self.die_seen[word] |= dbit;
            self.dies_spanned = self.dies_spanned.saturating_add(1);
        }
    }

    fn finish(self) -> PlacementPlan {
        PlacementPlan {
            class: self.class,
            cpu_mask: self.cpu_mask,
            selected: self.selected,
            count: self.count as u8,
            physical_cores_used: self.phys_mask.count_ones() as u8,
            smt_siblings_used: self.smt_siblings_used,
            domains_spanned: self.domain_mask.count_ones() as u8,
            dies_spanned: self.dies_spanned,
            used_efficiency_cores: self.used_efficiency_cores,
            smt_free: self.smt_free,
            isolated_from_core0_ccx: self.isolated_from_core0_ccx,
        }
    }
}

/// Concrete power, thermal, burst-dwell, and fan slew limits for an acoustic mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcousticEnvelope {
    /// Active acoustic mode.
    pub mode: AcousticMode,
    /// Sustained package power limit (PPT) in watts.
    pub package_ppt_watts: u16,
    /// Target steady-state package temperature (°C).
    pub target_temp_c: u8,
    /// Baseline quiet fan duty percent.
    pub quiet_floor_fan_pct: u8,
    /// Maximum fan duty percent under non-critical operation.
    pub max_fan_pct: u8,
    /// Minimum sustained duration (ms) before ramping fan speed on a sub-emergency spike.
    pub burst_dwell_ms: u16,
    /// Package temperature (°C) above which burst dwell is bypassed immediately.
    pub emergency_bypass_c: u8,
    /// Package temperature (°C) triggering immediate 100% thermal safety override.
    pub critical_c: u8,
    /// Maximum fan duty ramp-up rate in percent per second.
    pub max_ramp_up_pct_per_sec: u8,
    /// Maximum fan duty ramp-down rate in percent per second.
    pub max_ramp_down_pct_per_sec: u8,
    /// Whether idle cores should coalesce timers to reach deep CC6 residency.
    pub prefer_deep_cc6_coalescing: bool,
}

/// Instantaneous thermal and load reading fed to [`AcousticGovernor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanSample {
    /// Monotonic timestamp in milliseconds.
    pub now_ms: u64,
    /// Current CPU package temperature in °C.
    pub cpu_c: u8,
    /// Aggregate CPU utilization percentage (`0..=100`).
    pub cpu_load_pct: u8,
    /// Current measured or commanded fan duty percentage (`0..=100`).
    pub current_fan_pct: u8,
}

/// Fan duty and power cap decision produced by [`AcousticGovernor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanStepDecision {
    /// Commanded fan duty percentage (`0..=100`).
    pub target_fan_pct: u8,
    /// Effective package PPT cap in watts.
    pub effective_ppt_watts: u16,
    /// `true` when an upward spike was held flat by the anti-fan-breathing dwell filter.
    pub burst_filtered: bool,
    /// `true` when the commanded fan change was clamped by the RPM slew limiter.
    pub slew_clamped: bool,
    /// `true` when `cpu_c >= critical_c` triggered an unconditional safety override.
    pub thermal_override: bool,
    /// Whether deep CC6 idle coalescing is enabled for this step.
    pub deep_cc6_coalescing: bool,
    /// Continuous milliseconds the sample has remained above the quiet duty demand.
    pub sustained_hot_ms: u64,
}

/// Anti-fan-breathing burst-dwell and RPM slew-rate acoustic governor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcousticGovernor {
    envelope: AcousticEnvelope,
    last_tick_ms: Option<u64>,
    last_fan_pct: u8,
    elevated_since_ms: Option<u64>,
    burst_suppressions: u64,
    thermal_overrides: u64,
}

impl AcousticGovernor {
    /// Constructs a new acoustic governor for the given [`AcousticEnvelope`].
    pub const fn new(envelope: AcousticEnvelope) -> Self {
        Self {
            envelope,
            last_tick_ms: None,
            last_fan_pct: envelope.quiet_floor_fan_pct,
            elevated_since_ms: None,
            burst_suppressions: 0,
            thermal_overrides: 0,
        }
    }

    /// Returns the active [`AcousticEnvelope`].
    pub const fn envelope(&self) -> AcousticEnvelope {
        self.envelope
    }

    /// Replaces the active [`AcousticEnvelope`] while retaining thermal/fan state.
    pub fn set_envelope(&mut self, envelope: AcousticEnvelope) {
        self.envelope = envelope;
        self.elevated_since_ms = None;
    }

    /// Total upward fan bursts suppressed by the dwell filter.
    pub const fn burst_suppressions(&self) -> u64 {
        self.burst_suppressions
    }

    /// Total critical thermal safety overrides triggered.
    pub const fn thermal_overrides(&self) -> u64 {
        self.thermal_overrides
    }

    /// Computes the next fan duty and package wattage decision for `sample`.
    pub fn step(&mut self, sample: FanSample) -> FanStepDecision {
        let base_fan = if self.last_tick_ms.is_none() {
            sample.current_fan_pct.min(100)
        } else {
            self.last_fan_pct
        };

        // Hardware safety ALWAYS overrides quiet ceilings, burst dwell, and slew rate.
        if sample.cpu_c >= self.envelope.critical_c {
            self.thermal_overrides = self.thermal_overrides.saturating_add(1);
            self.last_fan_pct = 100;
            self.last_tick_ms = Some(sample.now_ms);
            let since = *self.elevated_since_ms.get_or_insert(sample.now_ms);
            return FanStepDecision {
                target_fan_pct: 100,
                effective_ppt_watts: self
                    .envelope
                    .package_ppt_watts
                    .min(CRITICAL_SAFETY_PPT_WATTS),
                burst_filtered: false,
                slew_clamped: false,
                thermal_override: true,
                deep_cc6_coalescing: false,
                sustained_hot_ms: sample.now_ms.saturating_sub(since),
            };
        }

        let raw_desired = self.raw_fan_demand(sample.cpu_c, sample.cpu_load_pct.min(100));
        let dt_ms = self
            .last_tick_ms
            .map_or(1000, |prev| sample.now_ms.saturating_sub(prev));

        let mut burst_filtered = false;
        let mut slew_clamped = false;
        let mut sustained_hot_ms = 0u64;

        let target_fan_pct = if raw_desired > base_fan {
            let since = *self.elevated_since_ms.get_or_insert(sample.now_ms);
            sustained_hot_ms = sample.now_ms.saturating_sub(since);
            if sample.cpu_c < self.envelope.emergency_bypass_c
                && sustained_hot_ms < u64::from(self.envelope.burst_dwell_ms)
            {
                burst_filtered = true;
                self.burst_suppressions = self.burst_suppressions.saturating_add(1);
                base_fan
            } else {
                let max_up = slew_step_limit(self.envelope.max_ramp_up_pct_per_sec, dt_ms);
                let limited = base_fan
                    .saturating_add(max_up)
                    .min(self.envelope.max_fan_pct);
                if raw_desired > limited {
                    slew_clamped = true;
                    limited
                } else {
                    raw_desired
                }
            }
        } else if raw_desired < base_fan {
            self.elevated_since_ms = None;
            let max_down = slew_step_limit(self.envelope.max_ramp_down_pct_per_sec, dt_ms);
            let limited = base_fan.saturating_sub(max_down);
            if raw_desired < limited {
                slew_clamped = true;
                limited
            } else {
                raw_desired
            }
        } else {
            if raw_desired <= self.envelope.quiet_floor_fan_pct {
                self.elevated_since_ms = None;
            }
            base_fan
        };

        self.last_fan_pct = target_fan_pct;
        self.last_tick_ms = Some(sample.now_ms);

        FanStepDecision {
            target_fan_pct,
            effective_ppt_watts: self.envelope.package_ppt_watts,
            burst_filtered,
            slew_clamped,
            thermal_override: false,
            deep_cc6_coalescing: self.envelope.prefer_deep_cc6_coalescing,
            sustained_hot_ms,
        }
    }

    fn raw_fan_demand(&self, cpu_c: u8, load_pct: u8) -> u8 {
        let floor = self
            .envelope
            .quiet_floor_fan_pct
            .min(self.envelope.max_fan_pct);
        let ceiling = self.envelope.max_fan_pct.max(floor);
        let low_c = self.envelope.target_temp_c.saturating_sub(18);
        let high_c = self
            .envelope
            .emergency_bypass_c
            .max(low_c.saturating_add(1));

        let temp_duty = if cpu_c <= low_c {
            floor
        } else if cpu_c >= high_c {
            ceiling
        } else {
            let num = u32::from(cpu_c - low_c) * u32::from(ceiling - floor);
            let den = u32::from(high_c - low_c);
            floor.saturating_add((num / den) as u8)
        };

        let load_nudge = if load_pct >= 80 && cpu_c >= low_c {
            ((u32::from(load_pct - 75) * u32::from(ceiling - floor)) / 100) as u8
        } else {
            0
        };

        temp_duty.saturating_add(load_nudge).min(ceiling)
    }
}

fn slew_step_limit(pct_per_sec: u8, dt_ms: u64) -> u8 {
    if dt_ms == 0 || pct_per_sec == 0 {
        return 0;
    }
    let scaled = (u128::from(pct_per_sec) * u128::from(dt_ms)).div_ceil(1000);
    scaled.min(100) as u8
}

/// Summary report emitted by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuTopologySelftestReport {
    /// Physical LLM AVX2 workers selected on Ryzen 9 3950X with slots 1..=2 reserved.
    pub ryzen_llm_physical_workers: u8,
    /// Whether the Ryzen AVX2 LLM plan was 100% SMT-free.
    pub ryzen_llm_smt_free: bool,
    /// Whether Ryzen background build stayed strictly isolated from Core 0's CCX.
    pub ryzen_bg_isolated_from_core0_ccx: bool,
    /// Number of Efficiency cores assigned to background build on Intel Hybrid 6P+8E.
    pub intel_bg_efficiency_cores: u8,
    /// Rejected Core 0 reservation count during adversarial check.
    pub core0_denials: u64,
    /// Rejected interactive-floor breach count during adversarial check.
    pub floor_denials: u64,
    /// Whether sub-dwell thermal spike was suppressed without fan breathing.
    pub burst_filter_verified: bool,
    /// Whether `95°C` critical thermal override bypassed quiet ceiling immediately.
    pub critical_override_verified: bool,
    /// Whether `CRNCPU01` encode/decode and bit-flip tamper rejection passed.
    pub codec_verified: bool,
}

impl CpuTopologySelftestReport {
    /// Serializes this report into caller-owned `out` without `format!` allocations.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        out.reserve(288);
        out.push_str("{\"ryzen_llm_physical_workers\":");
        push_u64_dec(out, u64::from(self.ryzen_llm_physical_workers));
        out.push_str(",\"ryzen_llm_smt_free\":");
        out.push_str(if self.ryzen_llm_smt_free {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"ryzen_bg_isolated_from_core0_ccx\":");
        out.push_str(if self.ryzen_bg_isolated_from_core0_ccx {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"intel_bg_efficiency_cores\":");
        push_u64_dec(out, u64::from(self.intel_bg_efficiency_cores));
        out.push_str(",\"core0_denials\":");
        push_u64_dec(out, self.core0_denials);
        out.push_str(",\"floor_denials\":");
        push_u64_dec(out, self.floor_denials);
        out.push_str(",\"burst_filter_verified\":");
        out.push_str(if self.burst_filter_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"critical_override_verified\":");
        out.push_str(if self.critical_override_verified {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"codec_verified\":");
        out.push_str(if self.codec_verified { "true" } else { "false" });
        out.push('}');
    }

    /// Serializes this report into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(288);
        self.write_json_into(&mut out);
        out
    }
}

/// Runs deterministic in-kernel self-verification of topology placement, Core 0 protection,
/// acoustic anti-fan-breathing, critical thermal override, and `CRNCPU01` authentication.
pub fn run_selftest() -> Result<CpuTopologySelftestReport, TopologyError> {
    let policy = CpuTopologyPolicy::default();

    // 1. Ryzen 9 3950X (16P/32T, 2 CCDs / 4 CCXs) with dedicated slots 1 and 2 reserved.
    let mut ryzen_arbiter = CorePoolArbiter::new(CpuTopology::ryzen_9_3950x(), policy)?;
    let _ = ryzen_arbiter.reserve_core(0);
    let _ = ryzen_arbiter.reserve_core(16); // Core 0 SMT sibling also protected.
    ryzen_arbiter.reserve_mask((1u64 << 1) | (1u64 << 2))?;

    let ryzen_llm = ryzen_arbiter.plan_placement(PlacementRequest {
        class: WorkloadClass::LlmSimdWorker,
        desired_workers: 16,
        reserved_mask: 0,
        allow_smt_overflow: false,
    })?;
    let ryzen_bg = ryzen_arbiter.plan_placement(PlacementRequest {
        class: WorkloadClass::BackgroundBuildOrPack,
        desired_workers: 8,
        reserved_mask: 0,
        allow_smt_overflow: false,
    })?;

    // 2. Intel Hybrid (6P/12T + 8E): background build goes strictly to E-cores; floor breach denied.
    let mut intel_arbiter = CorePoolArbiter::new(CpuTopology::intel_hybrid_6p_8e(), policy)?;
    let intel_bg = intel_arbiter.plan_placement(PlacementRequest {
        class: WorkloadClass::BackgroundBuildOrPack,
        desired_workers: 8,
        reserved_mask: 0,
        allow_smt_overflow: false,
    })?;
    // Trying to reserve all 5 non-Core-0 P-cores must breach min_interactive_reserve = 2.
    let _ = intel_arbiter.reserve_mask(0b11_1110);

    // 3. Acoustic silence envelope: burst dwell suppression + 95C critical override.
    let quiet_policy = CpuTopologyPolicy {
        acoustic_mode: AcousticMode::WhisperSilent,
        ..policy
    };
    let mut gov = AcousticGovernor::new(quiet_policy.acoustic_envelope());
    let _ = gov.step(FanSample {
        now_ms: 0,
        cpu_c: 48,
        cpu_load_pct: 10,
        current_fan_pct: 20,
    });
    let burst = gov.step(FanSample {
        now_ms: 600,
        cpu_c: 78,
        cpu_load_pct: 90,
        current_fan_pct: 20,
    });
    let crit = gov.step(FanSample {
        now_ms: 1000,
        cpu_c: 95,
        cpu_load_pct: 95,
        current_fan_pct: 20,
    });

    // 4. CRNCPU01 codec round-trip + tamper rejection.
    let mut encoded = quiet_policy.encode();
    let decoded = CpuTopologyPolicy::decode(&encoded)?;
    encoded[14] ^= 0x01;
    let tamper_rejected = CpuTopologyPolicy::decode(&encoded).is_err();

    let report = CpuTopologySelftestReport {
        ryzen_llm_physical_workers: ryzen_llm.physical_cores_used,
        ryzen_llm_smt_free: ryzen_llm.smt_free && ryzen_llm.smt_siblings_used == 0,
        ryzen_bg_isolated_from_core0_ccx: ryzen_bg.isolated_from_core0_ccx
            && (ryzen_bg.cpu_mask & 1) == 0,
        intel_bg_efficiency_cores: intel_bg.used_efficiency_cores,
        core0_denials: ryzen_arbiter.denied_core0_reservations(),
        floor_denials: intel_arbiter.denied_floor_reservations(),
        burst_filter_verified: burst.burst_filtered && burst.target_fan_pct == 20,
        critical_override_verified: crit.thermal_override && crit.target_fan_pct == 100,
        codec_verified: decoded == quiet_policy && tamper_rejected,
    };

    if report.ryzen_llm_physical_workers != 14
        || !report.ryzen_llm_smt_free
        || !report.ryzen_bg_isolated_from_core0_ccx
        || report.intel_bg_efficiency_cores != 8
        || report.core0_denials < 2
        || report.floor_denials < 1
        || !report.burst_filter_verified
        || !report.critical_override_verified
        || !report.codec_verified
    {
        return Err(TopologyError::InvalidPolicyParameter);
    }

    Ok(report)
}
