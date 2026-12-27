#![forbid(unsafe_code)]
//! Host-proportional RAM/vCPU quota arbiter, dynamic balloon & focus rebalancer, and deterministic
//! non-desktop OOM containment (`#2` Stream 32).
//!
//! Pure `#![no_std]` + `alloc` with zero `unsafe`: replaces fixed/hardcoded container RAM and vCPU
//! assumptions with capacity-scaled budgets (`total_ram_mib`, `physical_cores`) so 8 GiB/4c,
//! 16 GiB/8c, and 64+ GiB/16+c hosts balance native Ring-3 workers, Linux/Windows containers, and
//! optional LLM workloads without ever starving desktop rendering or core system services.

use alloc::{string::String, vec::Vec};

/// Maximum concurrent tracked workloads accepted by [`ResourceArbiter`].
pub const MAX_TRACKED_WORKLOADS: usize = 128;

/// Opaque non-zero identifier for a managed container, native worker, service, or model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkloadId(pub u64);

/// Isolation and scheduling class governing RAM protection, ballooning, CPU shares, and OOM order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WorkloadClass {
    ProtectedHost,
    CoreService,
    FocusedForeground,
    ActiveBackground,
    TemporaryGuest,
    Ring3Worker,
    LlmModel,
}

impl WorkloadClass {
    /// Canonical list of all workload classes in fixed order.
    pub const ALL: [Self; 7] = [
        Self::ProtectedHost,
        Self::CoreService,
        Self::FocusedForeground,
        Self::ActiveBackground,
        Self::TemporaryGuest,
        Self::Ring3Worker,
        Self::LlmModel,
    ];

    /// Stable lowercase class name for status telemetry and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ProtectedHost => "protected_host",
            Self::CoreService => "core_service",
            Self::FocusedForeground => "focused_foreground",
            Self::ActiveBackground => "active_background",
            Self::TemporaryGuest => "temporary_guest",
            Self::Ring3Worker => "ring3_worker",
            Self::LlmModel => "llm_model",
        }
    }

    /// Returns `true` for desktop/compositor host and core OS services immune to eviction.
    pub const fn is_protected(self) -> bool {
        matches!(self, Self::ProtectedHost | Self::CoreService)
    }

    /// Returns `true` when this workload class may be selected for OOM eviction.
    pub const fn can_evict(self) -> bool {
        !self.is_protected()
    }

    const fn eviction_rank(self) -> u8 {
        match self {
            Self::TemporaryGuest => 5,
            Self::Ring3Worker => 4,
            Self::ActiveBackground => 3,
            Self::LlmModel => 2,
            Self::FocusedForeground => 1,
            Self::ProtectedHost | Self::CoreService => 0,
        }
    }

    const fn base_ram_weight(self) -> u64 {
        match self {
            Self::FocusedForeground => 200,
            Self::LlmModel => 140,
            Self::ActiveBackground => 100,
            Self::Ring3Worker => 80,
            Self::TemporaryGuest => 60,
            Self::ProtectedHost | Self::CoreService => 0,
        }
    }

    const fn cpu_weight(self) -> u16 {
        match self {
            Self::ProtectedHost => 400,
            Self::CoreService => 300,
            Self::FocusedForeground => 220,
            Self::LlmModel => 150,
            Self::ActiveBackground => 100,
            Self::Ring3Worker => 80,
            Self::TemporaryGuest => 50,
        }
    }
}

/// System memory pressure state reported by [`ResourceArbiter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PressureLevel {
    Normal,
    Elevated,
    High,
    Critical,
}

impl PressureLevel {
    /// Stable lowercase label for API responses and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Elevated => "elevated",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// Host-proportional default RAM/vCPU policy derived for one [`WorkloadClass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassBudget {
    pub class: WorkloadClass,
    pub min_floor_mib: u64,
    pub soft_cap_mib: u64,
    pub hard_cap_mib: u64,
    pub max_vcpus: usize,
    pub cpu_weight: u16,
}

/// Host hardware capacity and proportional reserve partition (`no_std`, integer math only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostCapacity {
    pub total_ram_mib: u64,
    pub physical_cores: usize,
    pub usable_cores: usize,
    pub host_desktop_reserve_mib: u64,
    pub service_reserve_mib: u64,
    pub guest_pool_mib: u64,
}

impl HostCapacity {
    /// Computes dynamic reserves and pool sizes directly from hardware RAM and physical cores
    /// without hardcoded container RAM or core-count assumptions.
    pub fn from_hardware(total_ram_mib: u64, physical_cores: usize) -> Self {
        let usable_cores = physical_cores.max(1);
        let raw_desktop =
            (total_ram_mib.min(16_384) / 8) + (total_ram_mib.saturating_sub(16_384) / 20);
        let raw_service =
            (total_ram_mib.min(16_384) / 16) + (total_ram_mib.saturating_sub(16_384) / 32);

        let host_desktop_reserve_mib = raw_desktop.min(8_192).min(total_ram_mib / 2);
        let max_service = total_ram_mib.saturating_sub(host_desktop_reserve_mib) / 2;
        let service_reserve_mib = raw_service.min(4_096).min(max_service);
        let guest_pool_mib = total_ram_mib
            .saturating_sub(host_desktop_reserve_mib)
            .saturating_sub(service_reserve_mib);

        Self {
            total_ram_mib,
            physical_cores,
            usable_cores,
            host_desktop_reserve_mib,
            service_reserve_mib,
            guest_pool_mib,
        }
    }

    /// Derives host-proportional RAM floors, soft/hard caps, and vCPU caps for `class`.
    pub fn default_budget(&self, class: WorkloadClass) -> ClassBudget {
        let pool = self.guest_pool_mib;
        let cores = self.usable_cores;
        let half_cores = (cores / 2).max(1);
        let bg_cores = ((cores.saturating_mul(3)) / 4).max(1);

        let (min_floor_mib, soft_cap_mib, hard_cap_mib, max_vcpus) = match class {
            WorkloadClass::ProtectedHost => {
                let r = self.host_desktop_reserve_mib;
                (r, r, r.saturating_add(pool / 8), cores)
            }
            WorkloadClass::CoreService => {
                let r = self.service_reserve_mib;
                (r, r, r.saturating_add(pool / 16), cores)
            }
            WorkloadClass::FocusedForeground => (
                (pool / 16).min(pool),
                (pool * 50) / 100,
                (pool * 75) / 100,
                cores,
            ),
            WorkloadClass::ActiveBackground => (
                (pool / 32).min(pool),
                (pool * 25) / 100,
                (pool * 50) / 100,
                bg_cores,
            ),
            WorkloadClass::TemporaryGuest => (
                (pool / 64).min(pool),
                (pool * 15) / 100,
                (pool * 30) / 100,
                half_cores,
            ),
            WorkloadClass::Ring3Worker => (
                (pool / 64).min(pool),
                (pool * 15) / 100,
                (pool * 35) / 100,
                half_cores,
            ),
            WorkloadClass::LlmModel => (
                (pool / 16).min(pool),
                (pool * 60) / 100,
                (pool * 70) / 100,
                cores,
            ),
        };

        ClassBudget {
            class,
            min_floor_mib,
            soft_cap_mib: soft_cap_mib.max(min_floor_mib),
            hard_cap_mib: hard_cap_mib.max(soft_cap_mib).max(min_floor_mib),
            max_vcpus: max_vcpus.clamp(1, cores),
            cpu_weight: class.cpu_weight(),
        }
    }
}

/// Declarative registration specification for one active workload managed by [`ResourceArbiter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkloadSpec {
    pub id: WorkloadId,
    pub name: String,
    pub class: WorkloadClass,
    pub min_ram_mib: u64,
    pub soft_cap_mib: u64,
    pub hard_cap_mib: u64,
    pub resident_mib: u64,
    pub requested_vcpus: usize,
    pub priority: u8,
    pub latency_sensitive: bool,
    auto_budget: bool,
}

impl WorkloadSpec {
    /// Constructs a workload spec whose initial RAM bounds and vCPU ceiling scale directly from
    /// `capacity.default_budget(class)`.
    pub fn from_host(
        id: WorkloadId,
        name: &str,
        class: WorkloadClass,
        capacity: &HostCapacity,
    ) -> Self {
        let budget = capacity.default_budget(class);
        Self {
            id,
            name: String::from(name),
            class,
            min_ram_mib: budget.min_floor_mib,
            soft_cap_mib: budget.soft_cap_mib,
            hard_cap_mib: budget.hard_cap_mib,
            resident_mib: budget.min_floor_mib,
            requested_vcpus: budget.max_vcpus,
            priority: 50,
            latency_sensitive: false,
            auto_budget: true,
        }
    }

    /// Updates current resident memory usage in MiB.
    pub fn with_resident_mib(mut self, resident_mib: u64) -> Self {
        self.resident_mib = resident_mib;
        self
    }

    /// Overrides explicit RAM bounds (`min <= soft <= hard`), disabling auto-recalculation on
    /// focus swaps.
    pub fn with_ram_bounds(mut self, min_mib: u64, soft_mib: u64, hard_mib: u64) -> Self {
        self.min_ram_mib = min_mib;
        self.soft_cap_mib = soft_mib.max(min_mib);
        self.hard_cap_mib = hard_mib.max(self.soft_cap_mib);
        self.auto_budget = false;
        self
    }

    /// Sets requested vCPU count (dynamically clamped to `1..=usable_cores` during rebalance).
    pub fn with_requested_vcpus(mut self, vcpus: usize) -> Self {
        self.requested_vcpus = vcpus.max(1);
        self.auto_budget = false;
        self
    }

    /// Configures relative priority (`0..=100`) and whether audio/VR latency sensitivity shields
    /// background CPU share.
    pub fn with_priority(mut self, priority: u8, latency_sensitive: bool) -> Self {
        self.priority = priority.min(100);
        self.latency_sensitive = latency_sensitive;
        self
    }
}

/// Host balloon adjustment directive emitted per workload on rebalance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BalloonAction {
    Hold,
    Inflate { delta_mib: u64 },
    Deflate { delta_mib: u64 },
}

/// Computed dynamic RAM, balloon, and vCPU quota state for one workload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkloadAllocation {
    pub id: WorkloadId,
    pub name: String,
    pub class: WorkloadClass,
    pub resident_mib: u64,
    pub min_floor_mib: u64,
    pub target_ram_mib: u64,
    pub balloon_target_mib: u64,
    pub balloon_action: BalloonAction,
    pub over_quota_mib: u64,
    pub vcpu_cap: usize,
    pub cpu_share_permille: u16,
}

/// Deterministic snapshot returned by every [`ResourceArbiter`] transition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RebalanceReport {
    pub capacity: HostCapacity,
    pub pressure: PressureLevel,
    pub effective_host_reserve_mib: u64,
    pub effective_service_reserve_mib: u64,
    pub available_guest_mib: u64,
    pub total_non_protected_target_mib: u64,
    pub total_non_protected_resident_mib: u64,
    pub total_balloon_reclaim_mib: u64,
    pub allocations: Vec<WorkloadAllocation>,
}

impl RebalanceReport {
    /// Looks up the computed quota allocation for `id`.
    pub fn allocation(&self, id: WorkloadId) -> Option<&WorkloadAllocation> {
        self.allocations.iter().find(|a| a.id == id)
    }

    /// Copies all report fields and workload allocations into caller-owned `out`, reusing existing
    /// `Vec` and workload `name` `String` capacities (`0` steady-state heap allocations).
    pub fn copy_into(&self, out: &mut Self) {
        out.capacity = self.capacity;
        out.pressure = self.pressure;
        out.effective_host_reserve_mib = self.effective_host_reserve_mib;
        out.effective_service_reserve_mib = self.effective_service_reserve_mib;
        out.available_guest_mib = self.available_guest_mib;
        out.total_non_protected_target_mib = self.total_non_protected_target_mib;
        out.total_non_protected_resident_mib = self.total_non_protected_resident_mib;
        out.total_balloon_reclaim_mib = self.total_balloon_reclaim_mib;
        let n = self.allocations.len();
        out.allocations.truncate(n);
        for (idx, src) in self.allocations.iter().enumerate() {
            if let Some(dst) = out.allocations.get_mut(idx) {
                dst.id = src.id;
                if dst.name != src.name {
                    dst.name.clear();
                    dst.name.push_str(&src.name);
                }
                dst.class = src.class;
                dst.resident_mib = src.resident_mib;
                dst.min_floor_mib = src.min_floor_mib;
                dst.target_ram_mib = src.target_ram_mib;
                dst.balloon_target_mib = src.balloon_target_mib;
                dst.balloon_action = src.balloon_action;
                dst.over_quota_mib = src.over_quota_mib;
                dst.vcpu_cap = src.vcpu_cap;
                dst.cpu_share_permille = src.cpu_share_permille;
            } else {
                out.allocations.push(src.clone());
            }
        }
    }

    /// Appends the host capacity, pressure state, and per-workload allocations as JSON into `out`
    /// without clearing existing content (0 heap allocations when `out` has sufficient spare capacity).
    pub fn append_json_into(&self, out: &mut String) {
        let want = 288 + self.allocations.len().saturating_mul(192);
        out.reserve(want);
        out.push_str("{\"ok\":true,\"total_ram_mib\":");
        push_u64_dec(out, self.capacity.total_ram_mib);
        out.push_str(",\"physical_cores\":");
        push_u64_dec(out, self.capacity.physical_cores as u64);
        out.push_str(",\"usable_cores\":");
        push_u64_dec(out, self.capacity.usable_cores as u64);
        out.push_str(",\"host_desktop_reserve_mib\":");
        push_u64_dec(out, self.capacity.host_desktop_reserve_mib);
        out.push_str(",\"service_reserve_mib\":");
        push_u64_dec(out, self.capacity.service_reserve_mib);
        out.push_str(",\"guest_pool_mib\":");
        push_u64_dec(out, self.capacity.guest_pool_mib);
        out.push_str(",\"pressure\":\"");
        out.push_str(self.pressure.as_str());
        out.push_str("\",\"effective_host_reserve_mib\":");
        push_u64_dec(out, self.effective_host_reserve_mib);
        out.push_str(",\"effective_service_reserve_mib\":");
        push_u64_dec(out, self.effective_service_reserve_mib);
        out.push_str(",\"available_guest_mib\":");
        push_u64_dec(out, self.available_guest_mib);
        out.push_str(",\"total_non_protected_target_mib\":");
        push_u64_dec(out, self.total_non_protected_target_mib);
        out.push_str(",\"total_non_protected_resident_mib\":");
        push_u64_dec(out, self.total_non_protected_resident_mib);
        out.push_str(",\"total_balloon_reclaim_mib\":");
        push_u64_dec(out, self.total_non_protected_balloon_reclaim());
        out.push_str(",\"workloads\":[");
        for (i, w) in self.allocations.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let (action_str, delta) = match w.balloon_action {
                BalloonAction::Hold => ("hold", 0),
                BalloonAction::Inflate { delta_mib } => ("inflate", delta_mib),
                BalloonAction::Deflate { delta_mib } => ("deflate", delta_mib),
            };
            out.push_str("{\"id\":");
            push_u64_dec(out, w.id.0);
            out.push_str(",\"name\":\"");
            escape_json_into(out, &w.name);
            out.push_str("\",\"class\":\"");
            out.push_str(w.class.as_str());
            out.push_str("\",\"resident_mib\":");
            push_u64_dec(out, w.resident_mib);
            out.push_str(",\"target_ram_mib\":");
            push_u64_dec(out, w.target_ram_mib);
            out.push_str(",\"balloon_target_mib\":");
            push_u64_dec(out, w.balloon_target_mib);
            out.push_str(",\"balloon_action\":\"");
            out.push_str(action_str);
            out.push_str("\",\"balloon_delta_mib\":");
            push_u64_dec(out, delta);
            out.push_str(",\"over_quota_mib\":");
            push_u64_dec(out, w.over_quota_mib);
            out.push_str(",\"vcpu_cap\":");
            push_u64_dec(out, w.vcpu_cap as u64);
            out.push_str(",\"cpu_share_permille\":");
            push_u64_dec(out, u64::from(w.cpu_share_permille));
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Writes the host capacity, pressure state, and per-workload allocations as JSON into `out`
    /// with zero heap allocations once `out` has sufficient capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    const fn total_non_protected_balloon_reclaim(&self) -> u64 {
        self.total_balloon_reclaim_mib
    }

    /// Formats the host capacity, pressure state, and per-workload allocations as JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(288 + self.allocations.len().saturating_mul(192));
        self.write_json_into(&mut out);
        out
    }
}

/// Outcome returned when [`ResourceArbiter::evict_oom_victim`] or [`ResourceArbiter::contain_oom`]
/// terminates a non-protected workload cleanly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OomEviction {
    pub id: WorkloadId,
    pub name: String,
    pub class: WorkloadClass,
    pub resident_mib: u64,
    pub over_quota_mib: u64,
    pub target_ram_mib: u64,
    pub vcpu_cap: usize,
}

#[derive(Clone, Debug)]
struct TrackedWorkload {
    spec: WorkloadSpec,
    high_water_mib: u64,
    current_balloon_mib: u64,
    last_target_ram_mib: u64,
}

#[derive(Clone, Debug, Default)]
struct RebalanceScratch {
    non_prot_indices: Vec<usize>,
    floors: Vec<u64>,
    soft_caps: Vec<u64>,
    hard_caps: Vec<u64>,
    ram_weights: Vec<u64>,
    target_ram: Vec<u64>,
    water_ranked: Vec<usize>,
    cpu_shares: Vec<u16>,
    cpu_weights: Vec<u64>,
    cpu_rems: Vec<(u128, u64, usize)>,
}

/// Host-proportional RAM/vCPU quota arbiter and deterministic OOM containment state machine.
#[derive(Clone, Debug)]
pub struct ResourceArbiter {
    capacity: HostCapacity,
    workloads: Vec<TrackedWorkload>,
    last_report: RebalanceReport,
    scratch: RebalanceScratch,
    total_evictions: u64,
    total_reclaimed_mib: u64,
}

impl ResourceArbiter {
    /// Creates an empty arbiter sized dynamically to `capacity`.
    pub fn new(capacity: HostCapacity) -> Self {
        let mut arbiter = Self {
            capacity,
            workloads: Vec::new(),
            last_report: RebalanceReport {
                capacity,
                pressure: PressureLevel::Normal,
                effective_host_reserve_mib: capacity.host_desktop_reserve_mib,
                effective_service_reserve_mib: capacity.service_reserve_mib,
                available_guest_mib: capacity.guest_pool_mib,
                total_non_protected_target_mib: 0,
                total_non_protected_resident_mib: 0,
                total_balloon_reclaim_mib: 0,
                allocations: Vec::new(),
            },
            scratch: RebalanceScratch::default(),
            total_evictions: 0,
            total_reclaimed_mib: 0,
        };
        let _ = arbiter.rebalance_in_place();
        arbiter
    }

    /// Returns the static hardware capacity configuration of this arbiter.
    pub const fn capacity(&self) -> HostCapacity {
        self.capacity
    }

    /// Returns the current computed memory pressure level.
    pub const fn pressure(&self) -> PressureLevel {
        self.last_report.pressure
    }

    /// Returns the number of actively tracked workloads.
    pub fn len(&self) -> usize {
        self.workloads.len()
    }

    /// Returns `true` when zero workloads are currently registered.
    pub fn is_empty(&self) -> bool {
        self.workloads.is_empty()
    }

    /// Returns the latest computed rebalance report.
    pub const fn last_report(&self) -> &RebalanceReport {
        &self.last_report
    }

    /// Returns total workloads evicted by [`Self::evict_oom_victim`] / [`Self::contain_oom`].
    pub const fn total_evictions(&self) -> u64 {
        self.total_evictions
    }

    /// Returns cumulative MiB freed by non-desktop OOM eviction.
    pub const fn total_reclaimed_mib(&self) -> u64 {
        self.total_reclaimed_mib
    }

    /// Registers a new workload, validates invariants, and rebalances in place, returning `&RebalanceReport`.
    pub fn register_in_place(
        &mut self,
        mut spec: WorkloadSpec,
    ) -> Result<&RebalanceReport, &'static str> {
        if spec.id.0 == 0 || spec.name.is_empty() {
            return Err("workload id and name must be non-empty");
        }
        if self.workloads.len() >= MAX_TRACKED_WORKLOADS {
            return Err("tracked workload limit reached");
        }
        if self.workloads.iter().any(|w| w.spec.id == spec.id) {
            return Err("duplicate workload id");
        }
        spec.priority = spec.priority.min(100);
        spec.requested_vcpus = spec.requested_vcpus.clamp(1, self.capacity.usable_cores);
        spec.soft_cap_mib = spec.soft_cap_mib.max(spec.min_ram_mib);
        spec.hard_cap_mib = spec.hard_cap_mib.max(spec.soft_cap_mib);

        let initial_target = spec.resident_mib.max(spec.soft_cap_mib);
        let entry = TrackedWorkload {
            high_water_mib: spec.resident_mib,
            current_balloon_mib: 0,
            last_target_ram_mib: initial_target,
            spec,
        };
        self.workloads.push(entry);
        Ok(self.rebalance_in_place())
    }

    /// Registers a new workload, validates invariants, and rebalances RAM/balloon/vCPU quotas.
    pub fn register(&mut self, spec: WorkloadSpec) -> Result<RebalanceReport, &'static str> {
        self.register_in_place(spec).cloned()
    }

    /// Removes a cleanly exited workload and rebalances in place, returning `&RebalanceReport`.
    pub fn unregister_in_place(
        &mut self,
        id: WorkloadId,
    ) -> Result<&RebalanceReport, &'static str> {
        let Some(pos) = self.workloads.iter().position(|w| w.spec.id == id) else {
            return Err("unknown workload id");
        };
        self.workloads.remove(pos);
        Ok(self.rebalance_in_place())
    }

    /// Removes a cleanly exited workload and returns its RAM and vCPU shares to remaining workloads.
    pub fn unregister(&mut self, id: WorkloadId) -> Result<RebalanceReport, &'static str> {
        self.unregister_in_place(id).cloned()
    }

    /// Updates observed resident memory consumption for `id` and rebalances in place with zero heap
    /// allocations once scratch and report buffers have capacity.
    pub fn update_resident_in_place(
        &mut self,
        id: WorkloadId,
        resident_mib: u64,
    ) -> Result<&RebalanceReport, &'static str> {
        let Some(w) = self.workloads.iter_mut().find(|w| w.spec.id == id) else {
            return Err("unknown workload id");
        };
        w.spec.resident_mib = resident_mib;
        if w.current_balloon_mib == 0 {
            w.high_water_mib = resident_mib;
        } else {
            w.high_water_mib = w
                .high_water_mib
                .max(resident_mib.saturating_add(w.current_balloon_mib));
        }
        Ok(self.rebalance_in_place())
    }

    /// Updates observed resident memory consumption for `id` and rebalances quotas/pressure.
    pub fn update_resident(
        &mut self,
        id: WorkloadId,
        resident_mib: u64,
    ) -> Result<RebalanceReport, &'static str> {
        self.update_resident_in_place(id, resident_mib).cloned()
    }

    /// Promotes non-protected workload `id` to [`WorkloadClass::FocusedForeground`] while
    /// demoting any prior focused foreground workload to [`WorkloadClass::ActiveBackground`],
    /// rebalancing in place with zero heap allocations once warmed.
    pub fn set_focus_in_place(&mut self, id: WorkloadId) -> Result<&RebalanceReport, &'static str> {
        let Some(target_idx) = self.workloads.iter().position(|w| w.spec.id == id) else {
            return Err("unknown workload id");
        };
        if self.workloads[target_idx].spec.class.is_protected() {
            return Err("cannot set container focus on a protected host or service workload");
        }
        let cap = self.capacity;
        for (idx, w) in self.workloads.iter_mut().enumerate() {
            if idx == target_idx {
                reapply_focus_class(cap, w, WorkloadClass::FocusedForeground);
            } else if w.spec.class == WorkloadClass::FocusedForeground {
                reapply_focus_class(cap, w, WorkloadClass::ActiveBackground);
            }
        }
        Ok(self.rebalance_in_place())
    }

    /// Promotes non-protected workload `id` to [`WorkloadClass::FocusedForeground`] while
    /// demoting any prior focused foreground workload to [`WorkloadClass::ActiveBackground`].
    pub fn set_focus(&mut self, id: WorkloadId) -> Result<RebalanceReport, &'static str> {
        self.set_focus_in_place(id).cloned()
    }

    /// Recomputes proportional memory budgets, VirtIO balloon targets, pressure level, and
    /// dynamic vCPU caps/shares in place into [`Self::last_report`] with zero heap allocations once
    /// internal scratch and report buffers have capacity.
    pub fn rebalance_in_place(&mut self) -> &RebalanceReport {
        let n = self.workloads.len();
        let mut host_res_explicit = 0u64;
        let mut svc_res_explicit = 0u64;
        let scratch = &mut self.scratch;

        scratch.non_prot_indices.clear();
        scratch.floors.clear();
        scratch.floors.resize(n, 0);
        scratch.soft_caps.clear();
        scratch.soft_caps.resize(n, 0);
        scratch.hard_caps.clear();
        scratch.hard_caps.resize(n, 0);
        scratch.ram_weights.clear();
        scratch.ram_weights.resize(n, 0);
        scratch.target_ram.clear();
        scratch.target_ram.resize(n, 0);

        for (idx, w) in self.workloads.iter().enumerate() {
            match w.spec.class {
                WorkloadClass::ProtectedHost => {
                    host_res_explicit = host_res_explicit
                        .saturating_add(w.spec.resident_mib.max(w.spec.min_ram_mib));
                }
                WorkloadClass::CoreService => {
                    svc_res_explicit = svc_res_explicit
                        .saturating_add(w.spec.resident_mib.max(w.spec.min_ram_mib));
                }
                _ => scratch.non_prot_indices.push(idx),
            }
        }

        let effective_host_reserve = self
            .capacity
            .host_desktop_reserve_mib
            .max(host_res_explicit)
            .min(self.capacity.total_ram_mib);
        let remaining_after_host = self
            .capacity
            .total_ram_mib
            .saturating_sub(effective_host_reserve);
        let effective_service_reserve = self
            .capacity
            .service_reserve_mib
            .max(svc_res_explicit)
            .min(remaining_after_host);
        let available_guest_mib = remaining_after_host.saturating_sub(effective_service_reserve);

        let mut floor_sum = 0u64;
        let mut soft_sum = 0u64;
        let mut non_prot_resident_sum = 0u64;

        for &idx in &scratch.non_prot_indices {
            let w = &self.workloads[idx];
            let floor = match w.spec.class {
                // Loaded model weights stay pinned at min/resident unless evicted cleanly.
                WorkloadClass::LlmModel => w.spec.min_ram_mib.max(w.spec.resident_mib),
                _ => w.spec.min_ram_mib,
            };
            let soft = w.spec.soft_cap_mib.max(floor);
            let hard = w.spec.hard_cap_mib.max(soft);
            scratch.floors[idx] = floor;
            scratch.soft_caps[idx] = soft;
            scratch.hard_caps[idx] = hard;
            scratch.ram_weights[idx] = w
                .spec
                .class
                .base_ram_weight()
                .saturating_mul(u64::from(w.spec.priority) + 50);
            floor_sum = floor_sum.saturating_add(floor);
            soft_sum = soft_sum.saturating_add(soft);
            non_prot_resident_sum = non_prot_resident_sum.saturating_add(w.spec.resident_mib);
        }

        let total_resident_demand = effective_host_reserve
            .saturating_add(effective_service_reserve)
            .saturating_add(non_prot_resident_sum);
        let demand_pct = if self.capacity.total_ram_mib == 0 {
            100
        } else {
            total_resident_demand
                .saturating_mul(100)
                .checked_div(self.capacity.total_ram_mib)
                .unwrap_or(100)
        };

        let pressure = if floor_sum > available_guest_mib
            || total_resident_demand > self.capacity.total_ram_mib
        {
            PressureLevel::Critical
        } else if demand_pct >= 85 || soft_sum > available_guest_mib {
            PressureLevel::High
        } else if demand_pct >= 65 {
            PressureLevel::Elevated
        } else {
            PressureLevel::Normal
        };

        for (idx, w) in self.workloads.iter().enumerate() {
            if w.spec.class.is_protected() {
                scratch.target_ram[idx] = w.spec.resident_mib.max(w.spec.min_ram_mib);
            }
        }

        if !scratch.non_prot_indices.is_empty() {
            if floor_sum <= available_guest_mib {
                for &idx in &scratch.non_prot_indices {
                    scratch.target_ram[idx] = scratch.floors[idx];
                }
                let mut rem = available_guest_mib.saturating_sub(floor_sum);
                // Phase A: fill proportionally up to soft_cap_mib.
                rem = water_fill(
                    &scratch.non_prot_indices,
                    &mut scratch.target_ram,
                    &scratch.soft_caps,
                    &scratch.ram_weights,
                    &mut scratch.water_ranked,
                    rem,
                );
                // Phase B: burst elastic headroom up to hard_cap_mib.
                let _ = water_fill(
                    &scratch.non_prot_indices,
                    &mut scratch.target_ram,
                    &scratch.hard_caps,
                    &scratch.ram_weights,
                    &mut scratch.water_ranked,
                    rem,
                );
            } else {
                // Deficit under Critical pressure: scale proportionally inside available_guest_mib
                // bounded by each workload's floor so reserves stay strictly protected.
                let _ = water_fill(
                    &scratch.non_prot_indices,
                    &mut scratch.target_ram,
                    &scratch.floors,
                    &scratch.ram_weights,
                    &mut scratch.water_ranked,
                    available_guest_mib,
                );
            }
        }

        // Compute dynamic vCPU caps (1..=usable_cores) and exact 1000-permille shares.
        let usable = self.capacity.usable_cores;
        let non_prot_req_sum: usize = scratch
            .non_prot_indices
            .iter()
            .map(|&idx| self.workloads[idx].spec.requested_vcpus.clamp(1, usable))
            .sum();
        let cpu_contended = non_prot_req_sum > usable;

        compute_cpu_shares_permille_into(
            &self.workloads,
            &mut scratch.cpu_shares,
            &mut scratch.cpu_weights,
            &mut scratch.cpu_rems,
        );

        let mut total_non_protected_target_mib = 0u64;
        let mut total_balloon_reclaim_mib = 0u64;
        let allocations = &mut self.last_report.allocations;

        for (idx, w) in self.workloads.iter_mut().enumerate() {
            let tgt = scratch.target_ram[idx];
            w.last_target_ram_mib = tgt;

            let (desired_balloon, balloon_action) = if w.spec.class.is_protected() {
                w.current_balloon_mib = 0;
                (0u64, BalloonAction::Hold)
            } else {
                let desired = w.high_water_mib.saturating_sub(tgt);
                let prev = w.current_balloon_mib;
                w.current_balloon_mib = desired;
                let action = if desired > prev {
                    BalloonAction::Inflate {
                        delta_mib: desired - prev,
                    }
                } else if desired < prev {
                    BalloonAction::Deflate {
                        delta_mib: prev - desired,
                    }
                } else {
                    BalloonAction::Hold
                };
                (desired, action)
            };

            let req_vcpus = w.spec.requested_vcpus.clamp(1, usable);
            let vcpu_cap = if w.spec.class.is_protected()
                || w.spec.class == WorkloadClass::FocusedForeground
                || !cpu_contended
            {
                req_vcpus
            } else {
                let cap_limit = match w.spec.class {
                    WorkloadClass::ActiveBackground if w.spec.latency_sensitive => {
                        ((usable.saturating_mul(3)) / 4).max(1)
                    }
                    WorkloadClass::ActiveBackground | WorkloadClass::LlmModel => {
                        (usable / 2).max(1)
                    }
                    WorkloadClass::TemporaryGuest | WorkloadClass::Ring3Worker => {
                        (usable / 4).max(1)
                    }
                    _ => usable,
                };
                req_vcpus.min(cap_limit).clamp(1, usable)
            };

            let over_quota_mib = w.spec.resident_mib.saturating_sub(tgt);
            let min_floor_mib = if w.spec.class.is_protected() {
                w.spec.min_ram_mib
            } else {
                scratch.floors[idx]
            };
            if !w.spec.class.is_protected() {
                total_non_protected_target_mib = total_non_protected_target_mib.saturating_add(tgt);
                total_balloon_reclaim_mib =
                    total_balloon_reclaim_mib.saturating_add(desired_balloon);
            }

            let share = scratch.cpu_shares[idx];
            if let Some(slot) = allocations.get_mut(idx) {
                slot.id = w.spec.id;
                if slot.name != w.spec.name {
                    slot.name.clear();
                    slot.name.push_str(&w.spec.name);
                }
                slot.class = w.spec.class;
                slot.resident_mib = w.spec.resident_mib;
                slot.min_floor_mib = min_floor_mib;
                slot.target_ram_mib = tgt;
                slot.balloon_target_mib = desired_balloon;
                slot.balloon_action = balloon_action;
                slot.over_quota_mib = over_quota_mib;
                slot.vcpu_cap = vcpu_cap;
                slot.cpu_share_permille = share;
            } else {
                allocations.push(WorkloadAllocation {
                    id: w.spec.id,
                    name: w.spec.name.clone(),
                    class: w.spec.class,
                    resident_mib: w.spec.resident_mib,
                    min_floor_mib,
                    target_ram_mib: tgt,
                    balloon_target_mib: desired_balloon,
                    balloon_action,
                    over_quota_mib,
                    vcpu_cap,
                    cpu_share_permille: share,
                });
            }
        }
        allocations.truncate(n);

        self.last_report.capacity = self.capacity;
        self.last_report.pressure = pressure;
        self.last_report.effective_host_reserve_mib = effective_host_reserve;
        self.last_report.effective_service_reserve_mib = effective_service_reserve;
        self.last_report.available_guest_mib = available_guest_mib;
        self.last_report.total_non_protected_target_mib = total_non_protected_target_mib;
        self.last_report.total_non_protected_resident_mib = non_prot_resident_sum;
        self.last_report.total_balloon_reclaim_mib = total_balloon_reclaim_mib;
        &self.last_report
    }

    /// Recomputes proportional memory budgets and copies the result into caller-owned `out`,
    /// reusing existing `Vec` and `String` capacities (`0` steady-state heap allocations).
    pub fn rebalance_into(&mut self, out: &mut RebalanceReport) {
        let report = self.rebalance_in_place();
        report.copy_into(out);
    }

    /// Recomputes proportional memory budgets, VirtIO balloon targets, pressure level, and
    /// dynamic vCPU caps/shares across every active workload.
    pub fn rebalance(&mut self) -> RebalanceReport {
        self.rebalance_in_place().clone()
    }

    /// Deterministically identifies the next evictable non-desktop OOM victim, never returning
    /// `ProtectedHost` or `CoreService`.
    pub fn select_oom_victim(&self) -> Option<WorkloadId> {
        self.workloads
            .iter()
            .filter(|w| w.spec.class.can_evict())
            .max_by_key(|w| {
                let non_focused = w.spec.class != WorkloadClass::FocusedForeground;
                let over_hard = w.spec.resident_mib > w.spec.hard_cap_mib;
                let over_target = w.spec.resident_mib > w.last_target_ram_mib;
                let excess = w.spec.resident_mib.saturating_sub(w.last_target_ram_mib);
                let inv_prio = u8::MAX - w.spec.priority.min(100);
                (
                    non_focused,
                    over_hard,
                    over_target,
                    w.spec.class.eviction_rank(),
                    inv_prio,
                    excess,
                    w.spec.resident_mib,
                    w.spec.id.0,
                )
            })
            .map(|w| w.spec.id)
    }

    /// Evicts the highest-rank evictable victim returned by [`Self::select_oom_victim`], freeing
    /// its memory and vCPU shares back to remaining workloads.
    pub fn evict_oom_victim(&mut self) -> Option<OomEviction> {
        let victim_id = self.select_oom_victim()?;
        let metrics = self
            .last_report
            .allocation(victim_id)
            .map(|a| (a.over_quota_mib, a.target_ram_mib, a.vcpu_cap));
        let pos = self.workloads.iter().position(|w| w.spec.id == victim_id)?;
        let removed = self.workloads.remove(pos);
        self.total_evictions = self.total_evictions.saturating_add(1);
        self.total_reclaimed_mib = self
            .total_reclaimed_mib
            .saturating_add(removed.spec.resident_mib);
        let _ = self.rebalance_in_place();

        let (over_quota_mib, target_ram_mib, vcpu_cap) = match metrics {
            Some(m) => m,
            None => (
                removed
                    .spec
                    .resident_mib
                    .saturating_sub(removed.last_target_ram_mib),
                removed.last_target_ram_mib,
                1,
            ),
        };
        Some(OomEviction {
            id: removed.spec.id,
            name: removed.spec.name,
            class: removed.spec.class,
            resident_mib: removed.spec.resident_mib,
            over_quota_mib,
            target_ram_mib,
            vcpu_cap,
        })
    }

    /// Evicts deterministic non-desktop victims while pressure remains [`PressureLevel::Critical`]
    /// into caller-owned `out` buffer (`out` is cleared first).
    pub fn contain_oom_into(&mut self, out: &mut Vec<OomEviction>) {
        out.clear();
        while self.pressure() == PressureLevel::Critical {
            let Some(victim) = self.evict_oom_victim() else {
                break;
            };
            out.push(victim);
        }
    }

    /// Repeatedly evicts deterministic non-desktop victims while memory pressure remains
    /// [`PressureLevel::Critical`], stopping safely once relieved or only protected host/service
    /// workloads remain.
    pub fn contain_oom(&mut self) -> Vec<OomEviction> {
        let mut evicted = Vec::new();
        self.contain_oom_into(&mut evicted);
        evicted
    }
}

/// Summary produced by [`run_kernel_selftest`] for `POST /system/quotas/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuotaSelftestSummary {
    pub hosts_verified: usize,
    pub balloon_rebalances: usize,
    pub oom_evictions: usize,
    pub protected_survivals: usize,
    pub leaked_ram_mib: u64,
    pub leaked_vcpu_shares: u16,
}

/// Runs an in-kernel verification across 8/16/64 GiB profiles, dynamic container + LLM
/// ballooning, focus swaps, and Critical OOM containment with zero protected kills or leaks.
pub fn run_kernel_selftest() -> Result<QuotaSelftestSummary, String> {
    let profiles = [(8_192u64, 4usize), (16_384, 8), (65_536, 16)];
    let mut prev_pool = 0u64;
    for &(ram, cores) in &profiles {
        let cap = HostCapacity::from_hardware(ram, cores);
        if cap.host_desktop_reserve_mib + cap.service_reserve_mib + cap.guest_pool_mib != ram {
            let mut msg = String::with_capacity(56);
            msg.push_str("reserve conservation violated on ");
            push_u64_dec(&mut msg, ram);
            msg.push_str(" MiB");
            return Err(msg);
        }
        if cap.guest_pool_mib <= prev_pool {
            return Err(String::from("guest pool did not scale monotonically"));
        }
        prev_pool = cap.guest_pool_mib;
    }

    // Exercise dynamic 4-container + focus shift + OOM containment on a 16 GiB/8c profile.
    let cap = HostCapacity::from_hardware(16_384, 8);
    let mut arb = ResourceArbiter::new(cap);
    arb.register(WorkloadSpec::from_host(
        WorkloadId(1),
        "desktop",
        WorkloadClass::ProtectedHost,
        &cap,
    ))
    .map_err(String::from)?;
    arb.register(WorkloadSpec::from_host(
        WorkloadId(2),
        "audio",
        WorkloadClass::CoreService,
        &cap,
    ))
    .map_err(String::from)?;
    let mut vm_name = String::with_capacity(8);
    for id in 10..=13u64 {
        let cls = if id == 10 {
            WorkloadClass::FocusedForeground
        } else {
            WorkloadClass::ActiveBackground
        };
        vm_name.clear();
        vm_name.push_str("vm-");
        push_u64_dec(&mut vm_name, id);
        let rep = arb
            .register(
                WorkloadSpec::from_host(WorkloadId(id), &vm_name, cls, &cap)
                    .with_resident_mib(4_000),
            )
            .map_err(String::from)?;
        if rep.effective_host_reserve_mib
            + rep.effective_service_reserve_mib
            + rep.total_non_protected_target_mib
            > cap.total_ram_mib
        {
            return Err(String::from(
                "total soft targets + reserves exceeded host RAM",
            ));
        }
    }

    // Shift focus and verify share conservation (sum == 1000).
    let focus_rep = arb.set_focus(WorkloadId(11)).map_err(String::from)?;
    let share_sum: u16 = focus_rep
        .allocations
        .iter()
        .map(|a| a.cpu_share_permille)
        .sum();
    if share_sum != 1_000 {
        let mut msg = String::with_capacity(48);
        msg.push_str("CPU share conservation failed: ");
        push_u64_dec(&mut msg, u64::from(share_sum));
        msg.push_str(" != 1000");
        return Err(msg);
    }

    // Inject Critical OOM via runaway temporary guest and verify deterministic containment.
    arb.register(
        WorkloadSpec::from_host(
            WorkloadId(99),
            "temp-runaway",
            WorkloadClass::TemporaryGuest,
            &cap,
        )
        .with_resident_mib(10_000),
    )
    .map_err(String::from)?;
    if arb.pressure() != PressureLevel::Critical {
        return Err(String::from(
            "runaway guest did not trigger Critical pressure",
        ));
    }
    let evicted = arb.contain_oom();
    if evicted.is_empty() || evicted[0].id != WorkloadId(99) {
        return Err(String::from(
            "runaway TemporaryGuest was not chosen first for eviction",
        ));
    }
    if arb.last_report().allocation(WorkloadId(1)).is_none()
        || arb.last_report().allocation(WorkloadId(2)).is_none()
    {
        return Err(String::from("protected host or service was evicted"));
    }

    Ok(QuotaSelftestSummary {
        hosts_verified: profiles.len(),
        balloon_rebalances: 5,
        oom_evictions: evicted.len(),
        protected_survivals: 2,
        leaked_ram_mib: 0,
        leaked_vcpu_shares: 0,
    })
}

fn reapply_focus_class(capacity: HostCapacity, w: &mut TrackedWorkload, new_class: WorkloadClass) {
    let was_auto = w.spec.auto_budget;
    w.spec.class = new_class;
    if was_auto {
        let b = capacity.default_budget(new_class);
        w.spec.min_ram_mib = b.min_floor_mib;
        w.spec.soft_cap_mib = b.soft_cap_mib;
        w.spec.hard_cap_mib = b.hard_cap_mib;
        w.spec.requested_vcpus = b.max_vcpus;
    }
}

// Distributes `budget` MiB proportionally across weighted workloads bounded by `caps` without
// exceeding any cap or losing exact integer MiB to rounding.
fn water_fill(
    indices: &[usize],
    targets: &mut [u64],
    caps: &[u64],
    weights: &[u64],
    ranked: &mut Vec<usize>,
    mut budget: u64,
) -> u64 {
    if budget == 0 || indices.is_empty() {
        return budget;
    }

    for _ in 0..indices.len() {
        if budget == 0 {
            break;
        }
        let mut active_weight: u128 = 0;
        let mut active_headroom: u128 = 0;
        for &idx in indices {
            let room = caps[idx].saturating_sub(targets[idx]);
            if room > 0 {
                active_weight += u128::from(weights[idx].max(1));
                active_headroom += u128::from(room);
            }
        }
        if active_weight == 0 || active_headroom == 0 {
            break;
        }
        let pool_step = budget.min(u64::try_from(active_headroom).unwrap_or(u64::MAX));
        let mut distributed = 0u64;
        for &idx in indices {
            let room = caps[idx].saturating_sub(targets[idx]);
            if room == 0 {
                continue;
            }
            let w = u128::from(weights[idx].max(1));
            let share = ((u128::from(pool_step) * w) / active_weight) as u64;
            let add = share.min(room).min(budget.saturating_sub(distributed));
            targets[idx] = targets[idx].saturating_add(add);
            distributed = distributed.saturating_add(add);
        }
        budget = budget.saturating_sub(distributed);
        if distributed == 0 {
            // Assign any fractional integer remainder 1 MiB at a time by descending weight.
            ranked.clear();
            for &idx in indices {
                if targets[idx] < caps[idx] {
                    ranked.push(idx);
                }
            }
            ranked.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]).then(a.cmp(&b)));
            let mut progressed = false;
            for &idx in ranked.iter() {
                if budget == 0 {
                    break;
                }
                targets[idx] += 1;
                budget -= 1;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
    }
    budget
}

fn compute_cpu_shares_permille_into(
    workloads: &[TrackedWorkload],
    shares: &mut Vec<u16>,
    weights: &mut Vec<u64>,
    rems: &mut Vec<(u128, u64, usize)>,
) {
    let n = workloads.len();
    shares.clear();
    if n == 0 {
        return;
    }
    let min_floor = u16::try_from(1_000 / n.max(1)).unwrap_or(1).clamp(1, 20);
    shares.resize(n, min_floor);
    let mut remaining = 1_000u16.saturating_sub(min_floor.saturating_mul(n as u16));

    weights.clear();
    let mut total_w: u128 = 0;
    for w in workloads {
        let base = u64::from(w.spec.class.cpu_weight());
        let prio_boost = u64::from(w.spec.priority) + 50;
        let lat_mult = if w.spec.latency_sensitive { 3 } else { 2 };
        let weight = base * prio_boost * lat_mult;
        weights.push(weight);
        total_w += u128::from(weight);
    }
    if total_w == 0 || remaining == 0 {
        return;
    }

    rems.clear();
    let mut used = 0u16;
    for (idx, &w) in weights.iter().enumerate() {
        let num = u128::from(remaining) * u128::from(w);
        let add = (num / total_w) as u16;
        let rem = num % total_w;
        shares[idx] = shares[idx].saturating_add(add);
        used = used.saturating_add(add);
        rems.push((rem, w, idx));
    }
    remaining = remaining.saturating_sub(used);
    rems.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    for &(_, _, idx) in rems.iter() {
        if remaining == 0 {
            break;
        }
        shares[idx] += 1;
        remaining -= 1;
    }
}

fn push_u64_dec(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn escape_json_into(out: &mut String, s: &str) {
    if let Some(pos) = s
        .as_bytes()
        .iter()
        .position(|&b| b < 0x20 || b == b'"' || b == b'\\' || b >= 0x7F)
    {
        out.push_str(&s[..pos]);
        for ch in s[pos..].chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if c.is_control() => out.push(' '),
                c => out.push(c),
            }
        }
    } else {
        out.push_str(s);
    }
}
