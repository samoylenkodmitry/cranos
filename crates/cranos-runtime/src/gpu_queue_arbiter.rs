//! Unified multi-tenant GPU VRAM elastic budgeter, graphics-vs-LLM preemption
//! queue arbiter, and VR/desktop priority shield (`#2`, `#279`, `#1`).

#![forbid(unsafe_code)]

use core::fmt;

use crate::block_volume::crc32_ieee;

/// Magic header for CRC32-authenticated GPU arbiter policy records (`CRNGPQ01`).
pub const GPU_ARBITER_MAGIC: [u8; 8] = *b"CRNGPQ01";

/// Binary codec version for `CRNGPQ01` records.
pub const GPU_ARBITER_VERSION: u16 = 1;

/// Exact byte length of an encoded `CRNGPQ01` policy record.
pub const ENCODED_POLICY_BYTES: usize = 32;

/// Maximum simultaneous GPU tenants tracked in fixed inline storage.
pub const MAX_GPU_TENANTS: usize = 32;

/// Maximum simultaneous queued GPU submissions in fixed inline storage.
pub const MAX_QUEUED_JOBS: usize = 128;

/// Hard maximum submission slice for the real-time desktop compositor (2 ms).
pub const DESKTOP_SLICE_US: u16 = 2_000;

/// Unique identifier for a GPU VRAM/submission tenant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuTenantId(pub u32);

/// Unique identifier for a submitted GPU work item.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuJobId(pub u64);

/// Five-class GPU workload precedence model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuTenantClass {
    /// Bare-metal desktop compositor and scanout presentation (highest priority).
    DesktopCompositor,
    /// Real-time 120 Hz CranVR rendering and NVENC encoding.
    VrRenderAndNvenc,
    /// Foreground GPU-accelerated Venus application (e.g. Chrome WebGL/WebGPU, games).
    ForegroundVenusApp,
    /// Local hybrid GPU LLM compute (dense weights + elastic MoE expert cache).
    LlmHybridCompute,
    /// Background GPU container workload (lowest priority).
    BackgroundVenusContainer,
}

impl GpuTenantClass {
    /// Stable lowercase identifier for telemetry and JSON responses.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesktopCompositor => "desktop_compositor",
            Self::VrRenderAndNvenc => "vr_render_and_nvenc",
            Self::ForegroundVenusApp => "foreground_venus_app",
            Self::LlmHybridCompute => "llm_hybrid_compute",
            Self::BackgroundVenusContainer => "background_venus_container",
        }
    }

    /// Strict precedence rank (`4` highest -> `0` lowest).
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::DesktopCompositor => 4,
            Self::VrRenderAndNvenc => 3,
            Self::ForegroundVenusApp => 2,
            Self::LlmHybridCompute => 1,
            Self::BackgroundVenusContainer => 0,
        }
    }

    /// Returns `true` for real-time frame-deadline classes (`DesktopCompositor`, `VrRenderAndNvenc`).
    pub const fn is_realtime_shielded(self) -> bool {
        matches!(self, Self::DesktopCompositor | Self::VrRenderAndNvenc)
    }

    const fn array_index(self) -> usize {
        match self {
            Self::DesktopCompositor => 0,
            Self::VrRenderAndNvenc => 1,
            Self::ForegroundVenusApp => 2,
            Self::LlmHybridCompute => 3,
            Self::BackgroundVenusContainer => 4,
        }
    }
}

/// Fail-closed validation, VRAM admission, queue containment, and codec errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArbiterError {
    /// Total VRAM was zero or insufficient to cover driver reserve and safety headroom.
    InvalidTotalVram,
    /// Policy parameter was outside safe bounds or non-monotonic.
    InvalidPolicyParameter,
    /// Tenant table reached `MAX_GPU_TENANTS`.
    TenantTableFull,
    /// A tenant with the same `GpuTenantId` is already registered.
    DuplicateTenant,
    /// Referenced `GpuTenantId` is not currently registered.
    UnknownTenant,
    /// Requested pinned VRAM cannot fit even after shrinking all eligible elastic caches.
    VramExhausted,
    /// Per-tenant submission queue cap reached (runaway client flood contained).
    TenantQueueFull,
    /// Global submission queue reached `MAX_QUEUED_JOBS`.
    GlobalQueueFull,
    /// Submitted GPU job had a zero duration estimate.
    InvalidJobEstimate,
    /// Serialized `CRNGPQ01` policy record failed magic, version, reserved, CRC32, or bounds checks.
    CorruptPolicyRecord,
}

impl fmt::Display for GpuArbiterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTotalVram => write!(f, "invalid total VRAM or insufficient usable budget"),
            Self::InvalidPolicyParameter => write!(f, "GPU arbiter policy parameter out of bounds"),
            Self::TenantTableFull => write!(f, "GPU arbiter tenant table is full"),
            Self::DuplicateTenant => write!(f, "duplicate GPU tenant id"),
            Self::UnknownTenant => write!(f, "unknown GPU tenant id"),
            Self::VramExhausted => {
                write!(f, "GPU VRAM exhausted without breaching conservation limit")
            }
            Self::TenantQueueFull => write!(f, "per-tenant GPU submission queue cap reached"),
            Self::GlobalQueueFull => write!(f, "global GPU submission queue is full"),
            Self::InvalidJobEstimate => write!(f, "GPU job duration estimate must be non-zero"),
            Self::CorruptPolicyRecord => write!(f, "corrupt or tampered CRNGPQ01 policy record"),
        }
    }
}

/// Persistent GPU VRAM reserve, preemption slice, starvation-aging, and queue-cap policy (`CRNGPQ01`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArbiterPolicy {
    /// Immutable VRAM reserved for GPU driver / GSP firmware / command rings in MiB.
    pub driver_gsp_reserve_mib: u16,
    /// Unallocated safety headroom preserved during elastic cache expansion in MiB.
    pub safety_headroom_mib: u16,
    /// Maximum submission slice for VR and concurrent LLM chunks while VR is active (us).
    pub vr_slice_us: u16,
    /// Maximum LLM chunk slice while foreground Venus graphics are active (us).
    pub venus_slice_us: u16,
    /// Maximum LLM chunk slice when VR and Venus graphics are idle (us).
    pub idle_llm_slice_us: u16,
    /// Wait-time threshold (us) after which queued LLM/background jobs get anti-starvation promotion.
    pub starvation_age_us: u32,
    /// Maximum queued jobs permitted simultaneously per tenant to contain runaway flooders.
    pub max_queued_jobs_per_tenant: u8,
}

impl Default for GpuArbiterPolicy {
    fn default() -> Self {
        Self {
            driver_gsp_reserve_mib: 512,
            safety_headroom_mib: 128,
            vr_slice_us: 4_000,
            venus_slice_us: 8_000,
            idle_llm_slice_us: 16_000,
            starvation_age_us: 32_000,
            max_queued_jobs_per_tenant: 16,
        }
    }
}

impl GpuArbiterPolicy {
    /// Validates all policy parameters and monotonic slice ordering fail-closed.
    pub const fn validate(&self) -> Result<(), GpuArbiterError> {
        if self.driver_gsp_reserve_mib < 64 || self.driver_gsp_reserve_mib > 4096 {
            return Err(GpuArbiterError::InvalidPolicyParameter);
        }
        if self.safety_headroom_mib < 32 || self.safety_headroom_mib > 2048 {
            return Err(GpuArbiterError::InvalidPolicyParameter);
        }
        if self.vr_slice_us < 1_000
            || self.vr_slice_us > 8_000
            || self.venus_slice_us < self.vr_slice_us
            || self.venus_slice_us > 16_000
            || self.idle_llm_slice_us < self.venus_slice_us
            || self.idle_llm_slice_us > 32_000
        {
            return Err(GpuArbiterError::InvalidPolicyParameter);
        }
        if self.starvation_age_us < 4_000 || self.starvation_age_us > 500_000 {
            return Err(GpuArbiterError::InvalidPolicyParameter);
        }
        if self.max_queued_jobs_per_tenant < 1 || self.max_queued_jobs_per_tenant > 64 {
            return Err(GpuArbiterError::InvalidPolicyParameter);
        }
        Ok(())
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNGPQ01` record into `buf`
    /// with zero heap allocations.
    #[inline]
    pub fn encode_into(&self, buf: &mut [u8; ENCODED_POLICY_BYTES]) {
        buf.fill(0);
        buf[0..8].copy_from_slice(&GPU_ARBITER_MAGIC);
        buf[8..10].copy_from_slice(&GPU_ARBITER_VERSION.to_le_bytes());
        buf[10..12].copy_from_slice(&self.driver_gsp_reserve_mib.to_le_bytes());
        buf[12..14].copy_from_slice(&self.safety_headroom_mib.to_le_bytes());
        buf[14..16].copy_from_slice(&self.vr_slice_us.to_le_bytes());
        buf[16..18].copy_from_slice(&self.venus_slice_us.to_le_bytes());
        buf[18..20].copy_from_slice(&self.idle_llm_slice_us.to_le_bytes());
        buf[20..24].copy_from_slice(&self.starvation_age_us.to_le_bytes());
        buf[24] = self.max_queued_jobs_per_tenant;
        // bytes 25..28 reserved zero
        let crc = crc32_ieee(&buf[0..28]);
        buf[28..32].copy_from_slice(&crc.to_le_bytes());
    }

    /// Encodes the policy into a deterministic CRC32-authenticated `CRNGPQ01` record.
    #[inline]
    pub fn encode(&self) -> [u8; ENCODED_POLICY_BYTES] {
        let mut buf = [0u8; ENCODED_POLICY_BYTES];
        self.encode_into(&mut buf);
        buf
    }

    /// Decodes and authenticates a `CRNGPQ01` record, failing closed on any corruption or tamper.
    pub fn decode(bytes: &[u8]) -> Result<Self, GpuArbiterError> {
        if bytes.len() != ENCODED_POLICY_BYTES {
            return Err(GpuArbiterError::CorruptPolicyRecord);
        }
        if bytes[0..8] != GPU_ARBITER_MAGIC {
            return Err(GpuArbiterError::CorruptPolicyRecord);
        }
        let version = u16::from_le_bytes([bytes[8], bytes[9]]);
        if version != GPU_ARBITER_VERSION {
            return Err(GpuArbiterError::CorruptPolicyRecord);
        }
        if bytes[25..28] != [0, 0, 0] {
            return Err(GpuArbiterError::CorruptPolicyRecord);
        }
        let stored_crc = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
        if crc32_ieee(&bytes[0..28]) != stored_crc {
            return Err(GpuArbiterError::CorruptPolicyRecord);
        }
        let policy = Self {
            driver_gsp_reserve_mib: u16::from_le_bytes([bytes[10], bytes[11]]),
            safety_headroom_mib: u16::from_le_bytes([bytes[12], bytes[13]]),
            vr_slice_us: u16::from_le_bytes([bytes[14], bytes[15]]),
            venus_slice_us: u16::from_le_bytes([bytes[16], bytes[17]]),
            idle_llm_slice_us: u16::from_le_bytes([bytes[18], bytes[19]]),
            starvation_age_us: u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            max_queued_jobs_per_tenant: bytes[24],
        };
        policy
            .validate()
            .map_err(|_| GpuArbiterError::CorruptPolicyRecord)?;
        Ok(policy)
    }

    /// Decodes a `CRNGPQ01` record or falls back cleanly to `Self::default()` on corruption.
    pub fn decode_or_default(bytes: &[u8]) -> Self {
        Self::decode(bytes).unwrap_or_default()
    }
}

/// Active VRAM accounting record for one registered GPU tenant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramGrant {
    /// Tenant identifier.
    pub tenant_id: GpuTenantId,
    /// Workload class controlling VRAM yield precedence and queue priority.
    pub class: GpuTenantClass,
    /// Non-evictable pinned VRAM (scanout surfaces, VR swapchains, dense LLM weights) in MiB.
    pub pinned_mib: u32,
    /// Currently granted elastic cache VRAM (e.g. LLM MoE expert cache slots) in MiB.
    pub cache_mib: u32,
    /// Desired upper bound for elastic cache expansion when GPU VRAM is free, in MiB.
    pub max_elastic_cache_mib: u32,
}

impl VramGrant {
    /// Total resident VRAM granted to this tenant (`pinned_mib + cache_mib`).
    pub const fn total_mib(&self) -> u32 {
        self.pinned_mib.saturating_add(self.cache_mib)
    }
}

/// Action emitted when elastic GPU caches shrink or expand during VRAM rebalancing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramRebalanceAction {
    /// Shrinks a tenant's elastic cache while keeping its pinned weights/surfaces intact.
    ShrinkElasticCache {
        /// Tenant whose elastic cache is shrunk.
        tenant_id: GpuTenantId,
        /// Elastic cache size before shrink in MiB.
        previous_cache_mib: u32,
        /// Target elastic cache size after shrink in MiB.
        target_cache_mib: u32,
        /// Freed VRAM in MiB (`previous - target`).
        freed_mib: u32,
    },
    /// Expands a tenant's elastic cache into newly available VRAM headroom.
    ExpandElasticCache {
        /// Tenant whose elastic cache expands.
        tenant_id: GpuTenantId,
        /// Elastic cache size before expansion in MiB.
        previous_cache_mib: u32,
        /// Target elastic cache size after expansion in MiB.
        target_cache_mib: u32,
        /// Added VRAM in MiB (`target - previous`).
        added_mib: u32,
    },
}

/// Queued GPU command submission awaiting dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuJob {
    /// Caller-assigned job identifier.
    pub job_id: GpuJobId,
    /// Owning tenant identifier.
    pub tenant_id: GpuTenantId,
    /// Workload class inherited from the owning tenant.
    pub class: GpuTenantClass,
    /// Monotonic submission timestamp in microseconds.
    pub submitted_at_us: u64,
    /// Estimated GPU execution time in microseconds.
    pub estimated_us: u32,
    /// Optional hard frame presentation deadline in microseconds.
    pub frame_deadline_us: Option<u64>,
}

/// Time-slice preemption budget assigned to a dispatched GPU job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeSliceBudget {
    /// Maximum contiguous GPU execution slice permitted before yielding (us).
    pub max_slice_us: u16,
    /// `true` when `estimated_us > max_slice_us` and submission must be split into chunks.
    pub chunk_preemptible: bool,
}

/// Result emitted by [`GpuArbiter::schedule_next`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchDecision {
    /// Selected GPU job dequeued for execution.
    pub job: GpuJob,
    /// Assigned execution slice budget.
    pub budget: TimeSliceBudget,
    /// Queue wait time (`now_us - submitted_at_us`) in microseconds.
    pub wait_us: u64,
    /// `true` when this real-time dispatch preempted lower-priority queued work.
    pub preempted_lower_priority: bool,
    /// `true` when anti-starvation aging promoted this job ahead of fresher graphics work.
    pub anti_starvation_boosted: bool,
    /// Remaining queued jobs across all tenants after dequeue.
    pub remaining_queued: usize,
}

/// Snapshot of live arbiter counters and VRAM totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArbiterTelemetry {
    /// Total physical VRAM in MiB.
    pub total_vram_mib: u32,
    /// Driver/GSP reserved VRAM in MiB.
    pub driver_gsp_reserve_mib: u32,
    /// Sum of pinned VRAM across all tenants in MiB.
    pub total_pinned_mib: u32,
    /// Sum of elastic cache VRAM across all tenants in MiB.
    pub total_cache_mib: u32,
    /// Unallocated physical VRAM remaining (`total - reserve - pinned - cache`) in MiB.
    pub free_vram_mib: u32,
    /// Number of active registered tenants.
    pub tenant_count: usize,
    /// Number of currently queued jobs.
    pub queued_jobs: usize,
    /// Cumulative dispatches indexed by `GpuTenantClass`.
    pub dispatches_by_class: [u64; 5],
    /// Cumulative real-time Desktop/VR preemptions over lower-priority queued work.
    pub realtime_preemptions: u64,
    /// Cumulative anti-starvation promotions granted to aged LLM/background work.
    pub starvation_promotions: u64,
    /// Cumulative submissions rejected due to per-tenant queue flood caps.
    pub queue_flood_rejections: u64,
    /// Cumulative elastic cache shrink events emitted.
    pub elastic_shrinks: u64,
    /// Cumulative elastic cache expansion events emitted.
    pub elastic_expands: u64,
}

/// Zero-allocation multi-tenant GPU VRAM budgeter and preemption-safe queue scheduler.
#[derive(Clone, Debug)]
pub struct GpuArbiter {
    total_vram_mib: u32,
    policy: GpuArbiterPolicy,
    tenant_mask: u32,
    tenants: [Option<VramGrant>; MAX_GPU_TENANTS],
    tenant_count: usize,
    job_mask: [u64; 2],
    jobs: [Option<GpuJob>; MAX_QUEUED_JOBS],
    queued_jobs: usize,
    fg_consecutive_dispatches: u8,
    dispatches_by_class: [u64; 5],
    realtime_preemptions: u64,
    starvation_promotions: u64,
    queue_flood_rejections: u64,
    elastic_shrinks: u64,
    elastic_expands: u64,
}

impl GpuArbiter {
    /// Creates a new GPU arbiter for `total_vram_mib` and a validated `GpuArbiterPolicy`.
    pub fn new(total_vram_mib: u32, policy: GpuArbiterPolicy) -> Result<Self, GpuArbiterError> {
        policy.validate()?;
        let min_required = u32::from(policy.driver_gsp_reserve_mib)
            .saturating_add(u32::from(policy.safety_headroom_mib));
        if total_vram_mib <= min_required {
            return Err(GpuArbiterError::InvalidTotalVram);
        }
        Ok(Self {
            total_vram_mib,
            policy,
            tenant_mask: 0,
            tenants: [None; MAX_GPU_TENANTS],
            tenant_count: 0,
            job_mask: [0; 2],
            jobs: [None; MAX_QUEUED_JOBS],
            queued_jobs: 0,
            fg_consecutive_dispatches: 0,
            dispatches_by_class: [0; 5],
            realtime_preemptions: 0,
            starvation_promotions: 0,
            queue_flood_rejections: 0,
            elastic_shrinks: 0,
            elastic_expands: 0,
        })
    }

    /// Returns the active [`GpuArbiterPolicy`].
    pub const fn policy(&self) -> GpuArbiterPolicy {
        self.policy
    }

    /// Returns the live [`VramGrant`] for `tenant_id`, if registered.
    pub fn grant(&self, tenant_id: GpuTenantId) -> Option<VramGrant> {
        self.find_tenant_idx(tenant_id)
            .and_then(|idx| self.tenants[idx])
    }

    /// Returns `true` when the hard VRAM conservation invariant holds:
    /// `driver_gsp_reserve_mib + sum(pinned + cache) <= total_vram_mib`.
    pub fn vram_conservation_holds(&self) -> bool {
        let allocated = self.total_allocated_mib();
        u64::from(self.policy.driver_gsp_reserve_mib) + u64::from(allocated)
            <= u64::from(self.total_vram_mib)
    }

    /// Returns current VRAM accounting and queue scheduling telemetry.
    pub fn telemetry(&self) -> GpuArbiterTelemetry {
        let mut total_pinned_mib = 0u32;
        let mut total_cache_mib = 0u32;
        let mut mask = self.tenant_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(grant) = self.tenants[idx] {
                total_pinned_mib = total_pinned_mib.saturating_add(grant.pinned_mib);
                total_cache_mib = total_cache_mib.saturating_add(grant.cache_mib);
            }
        }
        let reserve = u32::from(self.policy.driver_gsp_reserve_mib);
        let free_vram_mib = self
            .total_vram_mib
            .saturating_sub(reserve)
            .saturating_sub(total_pinned_mib)
            .saturating_sub(total_cache_mib);
        GpuArbiterTelemetry {
            total_vram_mib: self.total_vram_mib,
            driver_gsp_reserve_mib: reserve,
            total_pinned_mib,
            total_cache_mib,
            free_vram_mib,
            tenant_count: self.tenant_count,
            queued_jobs: self.queued_jobs,
            dispatches_by_class: self.dispatches_by_class,
            realtime_preemptions: self.realtime_preemptions,
            starvation_promotions: self.starvation_promotions,
            queue_flood_rejections: self.queue_flood_rejections,
            elastic_shrinks: self.elastic_shrinks,
            elastic_expands: self.elastic_expands,
        }
    }

    /// Registers a GPU tenant atomically, shrinking lower-priority elastic caches if needed
    /// to admit `pinned_mib` without ever breaching VRAM conservation.
    pub fn register_tenant_into(
        &mut self,
        tenant_id: GpuTenantId,
        class: GpuTenantClass,
        pinned_mib: u32,
        max_elastic_cache_mib: u32,
        out_actions: &mut [VramRebalanceAction],
    ) -> Result<usize, GpuArbiterError> {
        if self.find_tenant_idx(tenant_id).is_some() {
            return Err(GpuArbiterError::DuplicateTenant);
        }
        if self.tenant_mask == u32::MAX {
            return Err(GpuArbiterError::TenantTableFull);
        }
        let slot_idx = (!self.tenant_mask).trailing_zeros() as usize;

        let usable = self.usable_vram_mib();
        let current_allocated = self.total_allocated_mib();
        let available = usable.saturating_sub(current_allocated);

        let mut action_count = 0usize;
        if pinned_mib > available {
            let needed = pinned_mib - available;
            if self.shrinkable_elastic_for(class, None) < needed {
                return Err(GpuArbiterError::VramExhausted);
            }
            action_count =
                self.shrink_elastic_for_pinned(class, None, needed, out_actions, action_count);
        }

        self.tenants[slot_idx] = Some(VramGrant {
            tenant_id,
            class,
            pinned_mib,
            cache_mib: 0,
            max_elastic_cache_mib,
        });
        self.tenant_mask |= 1u32 << slot_idx;
        self.tenant_count += 1;

        action_count += self.rebalance_vram_into(&mut out_actions[action_count..]);
        Ok(action_count)
    }

    /// Resizes a registered tenant's pinned VRAM atomically, shrinking eligible elastic caches
    /// first on growth and expanding elastic caches automatically on shrink.
    pub fn resize_pinned_into(
        &mut self,
        tenant_id: GpuTenantId,
        new_pinned_mib: u32,
        out_actions: &mut [VramRebalanceAction],
    ) -> Result<usize, GpuArbiterError> {
        let Some(idx) = self.find_tenant_idx(tenant_id) else {
            return Err(GpuArbiterError::UnknownTenant);
        };
        let grant = self.tenants[idx].unwrap();
        let mut action_count = 0usize;

        if new_pinned_mib > grant.pinned_mib {
            let delta = new_pinned_mib - grant.pinned_mib;
            let available = self
                .usable_vram_mib()
                .saturating_sub(self.total_allocated_mib());
            if delta > available {
                let needed = delta - available;
                // A tenant may shrink its own elastic cache too, plus any lower-priority elastic caches.
                let shrinkable = grant
                    .cache_mib
                    .saturating_add(self.shrinkable_elastic_for(grant.class, Some(tenant_id)));
                if shrinkable < needed {
                    return Err(GpuArbiterError::VramExhausted);
                }
                let mut rem = needed;
                if grant.cache_mib > 0 {
                    let take = grant.cache_mib.min(rem);
                    let prev = grant.cache_mib;
                    let next = prev - take;
                    if let Some(g) = self.tenants[idx].as_mut() {
                        g.cache_mib = next;
                    }
                    self.elastic_shrinks = self.elastic_shrinks.saturating_add(1);
                    if action_count < out_actions.len() {
                        out_actions[action_count] = VramRebalanceAction::ShrinkElasticCache {
                            tenant_id,
                            previous_cache_mib: prev,
                            target_cache_mib: next,
                            freed_mib: take,
                        };
                        action_count += 1;
                    }
                    rem -= take;
                }
                if rem > 0 {
                    action_count = self.shrink_elastic_for_pinned(
                        grant.class,
                        Some(tenant_id),
                        rem,
                        out_actions,
                        action_count,
                    );
                }
            }
        }

        if let Some(g) = self.tenants[idx].as_mut() {
            g.pinned_mib = new_pinned_mib;
        }
        action_count += self.rebalance_vram_into(&mut out_actions[action_count..]);
        Ok(action_count)
    }

    /// Unregisters a GPU tenant, drops its pending queued jobs, and immediately rebalances
    /// freed VRAM back into elastic caches (e.g. expanding LLM MoE expert slots).
    pub fn release_tenant_into(
        &mut self,
        tenant_id: GpuTenantId,
        out_actions: &mut [VramRebalanceAction],
    ) -> Result<usize, GpuArbiterError> {
        let Some(idx) = self.find_tenant_idx(tenant_id) else {
            return Err(GpuArbiterError::UnknownTenant);
        };
        self.tenants[idx] = None;
        self.tenant_mask &= !(1u32 << idx);
        self.tenant_count -= 1;

        for word in 0..2usize {
            let mut m = self.job_mask[word];
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let jidx = word * 64 + bit;
                if let Some(job) = self.jobs[jidx]
                    && job.tenant_id == tenant_id
                {
                    self.jobs[jidx] = None;
                    self.job_mask[word] &= !(1u64 << bit);
                    self.queued_jobs -= 1;
                }
            }
        }

        Ok(self.rebalance_vram_into(out_actions))
    }

    /// Rebalances elastic caches with zero heap allocations: trims lowest-priority caches if
    /// safety headroom was dipped into, or expands eligible caches into free VRAM headroom.
    pub fn rebalance_vram_into(&mut self, out_actions: &mut [VramRebalanceAction]) -> usize {
        let usable = self.usable_vram_mib();
        let elastic_ceiling = usable.saturating_sub(u32::from(self.policy.safety_headroom_mib));
        let mut action_count = 0usize;

        // 1. Trim elastic caches lowest-priority-first if allocated exceeds elastic_ceiling.
        let mut allocated = self.total_allocated_mib();
        if allocated > elastic_ceiling {
            let mut excess = allocated - elastic_ceiling;
            for rank in 0..=4u8 {
                if excess == 0 {
                    break;
                }
                let mut mask = self.tenant_mask;
                while mask != 0 && excess > 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let Some(grant) = self.tenants[idx].as_mut() else {
                        continue;
                    };
                    if grant.class.priority_rank() != rank || grant.cache_mib == 0 {
                        continue;
                    }
                    let take = grant.cache_mib.min(excess);
                    let prev = grant.cache_mib;
                    grant.cache_mib = prev - take;
                    excess -= take;
                    allocated -= take;
                    self.elastic_shrinks = self.elastic_shrinks.saturating_add(1);
                    if action_count < out_actions.len() {
                        out_actions[action_count] = VramRebalanceAction::ShrinkElasticCache {
                            tenant_id: grant.tenant_id,
                            previous_cache_mib: prev,
                            target_cache_mib: grant.cache_mib,
                            freed_mib: take,
                        };
                        action_count += 1;
                    }
                }
            }
        }

        // 2. Expand elastic caches highest-priority-first into remaining room below elastic_ceiling.
        if allocated < elastic_ceiling {
            let mut spare = elastic_ceiling - allocated;
            for rank in (0..=4u8).rev() {
                if spare == 0 {
                    break;
                }
                let mut mask = self.tenant_mask;
                while mask != 0 && spare > 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let Some(grant) = self.tenants[idx].as_mut() else {
                        continue;
                    };
                    if grant.class.priority_rank() != rank
                        || grant.cache_mib >= grant.max_elastic_cache_mib
                    {
                        continue;
                    }
                    let want = grant.max_elastic_cache_mib - grant.cache_mib;
                    let add = want.min(spare);
                    if add == 0 {
                        continue;
                    }
                    let prev = grant.cache_mib;
                    grant.cache_mib = prev + add;
                    spare -= add;
                    self.elastic_expands = self.elastic_expands.saturating_add(1);
                    if action_count < out_actions.len() {
                        out_actions[action_count] = VramRebalanceAction::ExpandElasticCache {
                            tenant_id: grant.tenant_id,
                            previous_cache_mib: prev,
                            target_cache_mib: grant.cache_mib,
                            added_mib: add,
                        };
                        action_count += 1;
                    }
                }
            }
        }

        action_count
    }

    /// Enqueues a GPU command submission for a registered tenant, enforcing per-tenant flood caps.
    #[inline]
    pub fn submit_job(
        &mut self,
        job_id: GpuJobId,
        tenant_id: GpuTenantId,
        submitted_at_us: u64,
        estimated_us: u32,
        frame_deadline_us: Option<u64>,
    ) -> Result<(), GpuArbiterError> {
        if estimated_us == 0 {
            return Err(GpuArbiterError::InvalidJobEstimate);
        }
        let Some(t_idx) = self.find_tenant_idx(tenant_id) else {
            return Err(GpuArbiterError::UnknownTenant);
        };
        let class = self.tenants[t_idx].unwrap().class;

        let mut tenant_queued = 0usize;
        for word in 0..2usize {
            let mut m = self.job_mask[word];
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                if let Some(job) = self.jobs[word * 64 + bit]
                    && job.tenant_id == tenant_id
                {
                    tenant_queued += 1;
                }
            }
        }
        if tenant_queued >= usize::from(self.policy.max_queued_jobs_per_tenant) {
            self.queue_flood_rejections = self.queue_flood_rejections.saturating_add(1);
            return Err(GpuArbiterError::TenantQueueFull);
        }
        let slot_idx = if self.job_mask[0] != u64::MAX {
            (!self.job_mask[0]).trailing_zeros() as usize
        } else if self.job_mask[1] != u64::MAX {
            64 + (!self.job_mask[1]).trailing_zeros() as usize
        } else {
            return Err(GpuArbiterError::GlobalQueueFull);
        };

        self.jobs[slot_idx] = Some(GpuJob {
            job_id,
            tenant_id,
            class,
            submitted_at_us,
            estimated_us,
            frame_deadline_us,
        });
        self.job_mask[slot_idx / 64] |= 1u64 << (slot_idx % 64);
        self.queued_jobs += 1;
        Ok(())
    }

    /// Computes the live time-slice budget for `class` given currently active VR / Venus workloads.
    #[inline]
    pub fn time_slice_budget(&self, class: GpuTenantClass, estimated_us: u32) -> TimeSliceBudget {
        let mut active_mask = 0u8;
        let mut tmask = self.tenant_mask;
        while tmask != 0 {
            let idx = tmask.trailing_zeros() as usize;
            tmask &= tmask - 1;
            if let Some(g) = self.tenants[idx]
                && g.total_mib() > 0
            {
                active_mask |= 1u8 << g.class.array_index();
            }
        }
        for word in 0..2usize {
            let mut m = self.job_mask[word];
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                if let Some(j) = self.jobs[word * 64 + bit] {
                    active_mask |= 1u8 << j.class.array_index();
                }
            }
        }
        self.time_slice_budget_from_active(class, estimated_us, active_mask)
    }

    #[inline]
    fn time_slice_budget_from_active(
        &self,
        class: GpuTenantClass,
        estimated_us: u32,
        active_mask: u8,
    ) -> TimeSliceBudget {
        let vr_active =
            (active_mask & (1u8 << GpuTenantClass::VrRenderAndNvenc.array_index())) != 0;
        let venus_active =
            (active_mask & (1u8 << GpuTenantClass::ForegroundVenusApp.array_index())) != 0;

        let max_slice_us = match class {
            GpuTenantClass::DesktopCompositor => DESKTOP_SLICE_US,
            GpuTenantClass::VrRenderAndNvenc => self.policy.vr_slice_us,
            GpuTenantClass::ForegroundVenusApp => {
                if vr_active {
                    self.policy.vr_slice_us
                } else {
                    self.policy.venus_slice_us
                }
            }
            GpuTenantClass::LlmHybridCompute | GpuTenantClass::BackgroundVenusContainer => {
                if vr_active {
                    self.policy.vr_slice_us
                } else if venus_active {
                    self.policy.venus_slice_us
                } else {
                    self.policy.idle_llm_slice_us
                }
            }
        };

        TimeSliceBudget {
            max_slice_us,
            chunk_preemptible: estimated_us > u32::from(max_slice_us),
        }
    }

    /// Selects and dequeues the next GPU job with zero heap allocations, honoring strict
    /// Desktop/VR priority shielding, weighted Venus/LLM fair sharing, and anti-starvation aging.
    #[inline]
    pub fn schedule_next(&mut self, now_us: u64) -> Option<DispatchDecision> {
        if self.queued_jobs == 0 {
            return None;
        }

        let starvation_us = u64::from(self.policy.starvation_age_us);
        // Single pass over occupied job slots collects per-class earliest picks, best aged pick,
        // and active queued rank mask for preemption checks.
        let mut best_by_class: [Option<(usize, u64, u64)>; 5] = [None; 5];
        let mut aged_pick: Option<(usize, u64)> = None;
        let mut job_rank_counts = [0u16; 5];

        for word in 0..2usize {
            let mut m = self.job_mask[word];
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let idx = word * 64 + bit;
                let Some(job) = self.jobs[idx] else { continue };
                let c_idx = job.class.array_index();
                let r_idx = usize::from(job.class.priority_rank());
                job_rank_counts[r_idx] += 1;

                let deadline_key = job.frame_deadline_us.unwrap_or(u64::MAX);
                let better_cls = match best_by_class[c_idx] {
                    None => true,
                    Some((_, best_dl, best_sub)) => {
                        deadline_key < best_dl
                            || (deadline_key == best_dl && job.submitted_at_us < best_sub)
                    }
                };
                if better_cls {
                    best_by_class[c_idx] = Some((idx, deadline_key, job.submitted_at_us));
                }

                if matches!(
                    job.class,
                    GpuTenantClass::LlmHybridCompute | GpuTenantClass::BackgroundVenusContainer
                ) {
                    let wait_us = now_us.saturating_sub(job.submitted_at_us);
                    if wait_us >= starvation_us && aged_pick.is_none_or(|(_, bw)| wait_us > bw) {
                        aged_pick = Some((idx, wait_us));
                    }
                }
            }
        }

        // 1. Strict real-time priority shield: DesktopCompositor first, then VrRenderAndNvenc.
        if let Some((idx, _, _)) = best_by_class[GpuTenantClass::DesktopCompositor.array_index()] {
            return Some(self.finalize_dispatch(idx, now_us, false, &job_rank_counts));
        }
        if let Some((idx, _, _)) = best_by_class[GpuTenantClass::VrRenderAndNvenc.array_index()] {
            return Some(self.finalize_dispatch(idx, now_us, false, &job_rank_counts));
        }

        // 2. Anti-starvation aging for LLM and Background workloads waiting >= starvation_age_us.
        if let Some((idx, _)) = aged_pick {
            self.starvation_promotions = self.starvation_promotions.saturating_add(1);
            self.fg_consecutive_dispatches = 0;
            return Some(self.finalize_dispatch(idx, now_us, true, &job_rank_counts));
        }

        // 3. Weighted 2:1 fair sharing between ForegroundVenusApp and LlmHybridCompute.
        let fg_pick = best_by_class[GpuTenantClass::ForegroundVenusApp.array_index()].map(|x| x.0);
        let llm_pick = best_by_class[GpuTenantClass::LlmHybridCompute.array_index()].map(|x| x.0);

        let chosen = match (fg_pick, llm_pick) {
            (Some(fg), Some(llm)) => {
                if self.fg_consecutive_dispatches >= 2 {
                    self.fg_consecutive_dispatches = 0;
                    Some(llm)
                } else {
                    self.fg_consecutive_dispatches =
                        self.fg_consecutive_dispatches.saturating_add(1);
                    Some(fg)
                }
            }
            (Some(fg), None) => {
                self.fg_consecutive_dispatches = self.fg_consecutive_dispatches.saturating_add(1);
                Some(fg)
            }
            (None, Some(llm)) => {
                self.fg_consecutive_dispatches = 0;
                Some(llm)
            }
            (None, None) => {
                self.fg_consecutive_dispatches = 0;
                best_by_class[GpuTenantClass::BackgroundVenusContainer.array_index()].map(|x| x.0)
            }
        }?;

        Some(self.finalize_dispatch(chosen, now_us, false, &job_rank_counts))
    }

    fn finalize_dispatch(
        &mut self,
        idx: usize,
        now_us: u64,
        anti_starvation_boosted: bool,
        job_rank_counts: &[u16; 5],
    ) -> DispatchDecision {
        let job = self.jobs[idx].take().expect("selected job slot occupied");
        self.job_mask[idx / 64] &= !(1u64 << (idx % 64));
        self.queued_jobs -= 1;

        let chosen_rank = usize::from(job.class.priority_rank());
        let mut remaining_counts = *job_rank_counts;
        remaining_counts[chosen_rank] = remaining_counts[chosen_rank].saturating_sub(1);

        let preempted_lower_priority = job.class.is_realtime_shielded()
            && remaining_counts[..chosen_rank].iter().any(|&c| c > 0);
        if preempted_lower_priority {
            self.realtime_preemptions = self.realtime_preemptions.saturating_add(1);
        }

        self.dispatches_by_class[job.class.array_index()] =
            self.dispatches_by_class[job.class.array_index()].saturating_add(1);

        let mut active_mask = 0u8;
        let mut tmask = self.tenant_mask;
        while tmask != 0 {
            let tidx = tmask.trailing_zeros() as usize;
            tmask &= tmask - 1;
            if let Some(g) = self.tenants[tidx]
                && g.total_mib() > 0
            {
                active_mask |= 1u8 << g.class.array_index();
            }
        }
        for (c_cls, r_cnt) in [
            (GpuTenantClass::VrRenderAndNvenc, remaining_counts[3]),
            (GpuTenantClass::ForegroundVenusApp, remaining_counts[2]),
        ] {
            if r_cnt > 0 {
                active_mask |= 1u8 << c_cls.array_index();
            }
        }
        let budget = self.time_slice_budget_from_active(job.class, job.estimated_us, active_mask);
        let wait_us = now_us.saturating_sub(job.submitted_at_us);

        DispatchDecision {
            job,
            budget,
            wait_us,
            preempted_lower_priority,
            anti_starvation_boosted,
            remaining_queued: self.queued_jobs,
        }
    }

    fn usable_vram_mib(&self) -> u32 {
        self.total_vram_mib
            .saturating_sub(u32::from(self.policy.driver_gsp_reserve_mib))
    }

    fn total_allocated_mib(&self) -> u32 {
        let mut sum = 0u32;
        let mut mask = self.tenant_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(grant) = self.tenants[idx] {
                sum = sum.saturating_add(grant.total_mib());
            }
        }
        sum
    }

    #[inline]
    fn find_tenant_idx(&self, tenant_id: GpuTenantId) -> Option<usize> {
        let mut mask = self.tenant_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(g) = self.tenants[idx]
                && g.tenant_id == tenant_id
            {
                return Some(idx);
            }
        }
        None
    }

    fn is_elastic_shrinkable_for(grant_class: GpuTenantClass, requester: GpuTenantClass) -> bool {
        grant_class.priority_rank() < requester.priority_rank()
            || matches!(
                grant_class,
                GpuTenantClass::LlmHybridCompute | GpuTenantClass::BackgroundVenusContainer
            )
    }

    fn shrinkable_elastic_for(
        &self,
        requester: GpuTenantClass,
        exclude_tenant: Option<GpuTenantId>,
    ) -> u32 {
        let mut sum = 0u32;
        let mut mask = self.tenant_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let Some(grant) = self.tenants[idx] else {
                continue;
            };
            if Some(grant.tenant_id) == exclude_tenant {
                continue;
            }
            if Self::is_elastic_shrinkable_for(grant.class, requester) {
                sum = sum.saturating_add(grant.cache_mib);
            }
        }
        sum
    }

    fn shrink_elastic_for_pinned(
        &mut self,
        requester: GpuTenantClass,
        exclude_tenant: Option<GpuTenantId>,
        mut needed: u32,
        out_actions: &mut [VramRebalanceAction],
        mut action_count: usize,
    ) -> usize {
        for rank in 0..=4u8 {
            if needed == 0 {
                break;
            }
            let mut mask = self.tenant_mask;
            while mask != 0 && needed > 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let Some(grant) = self.tenants[idx].as_mut() else {
                    continue;
                };
                if Some(grant.tenant_id) == exclude_tenant
                    || grant.class.priority_rank() != rank
                    || grant.cache_mib == 0
                {
                    continue;
                }
                if !Self::is_elastic_shrinkable_for(grant.class, requester) {
                    continue;
                }
                let take = grant.cache_mib.min(needed);
                let prev = grant.cache_mib;
                grant.cache_mib = prev - take;
                needed -= take;
                self.elastic_shrinks = self.elastic_shrinks.saturating_add(1);
                if action_count < out_actions.len() {
                    out_actions[action_count] = VramRebalanceAction::ShrinkElasticCache {
                        tenant_id: grant.tenant_id,
                        previous_cache_mib: prev,
                        target_cache_mib: grant.cache_mib,
                        freed_mib: take,
                    };
                    action_count += 1;
                }
            }
        }
        action_count
    }
}

/// Summary report emitted by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArbiterSelftestReport {
    /// Solo elastic LLM cache MiB granted on an 8 GiB GPU before VR/Venus launch.
    pub solo_llm_cache_mib: u32,
    /// Shrunk elastic LLM cache MiB while preserving LLM pinned dense weights during 120 Hz VR + 2 Venus clients.
    pub shrunk_llm_cache_mib: u32,
    /// Regrown elastic LLM cache MiB after VR + Venus release.
    pub regrown_llm_cache_mib: u32,
    /// Confirmed VRAM conservation invariant held after every step.
    pub vram_conservation_verified: bool,
    /// Confirmed Desktop & VR preempted LLM and clamped LLM slice to <= 4 ms under active VR.
    pub realtime_preemption_verified: bool,
    /// Confirmed anti-starvation aging promoted aged LLM work under sustained foreground traffic.
    pub anti_starvation_verified: bool,
    /// Confirmed per-tenant submission cap contained runaway queue flooding.
    pub queue_flood_contained: bool,
    /// Confirmed `CRNGPQ01` encode/decode and bit-flip tamper rejection passed.
    pub codec_verified: bool,
}

/// Runs deterministic in-kernel self-verification of 8 GiB RTX-class VRAM elastic budgeting,
/// VR/Desktop priority preemption, anti-starvation aging, flood containment, and `CRNGPQ01` codec.
pub fn run_selftest() -> Result<GpuArbiterSelftestReport, GpuArbiterError> {
    let policy = GpuArbiterPolicy::default();
    let mut arbiter = GpuArbiter::new(8192, policy)?;
    let mut actions = [VramRebalanceAction::ShrinkElasticCache {
        tenant_id: GpuTenantId(0),
        previous_cache_mib: 0,
        target_cache_mib: 0,
        freed_mib: 0,
    }; 16];

    // 1. Desktop (128 MiB) + Qwen4 dense (2048 MiB pinned) + elastic MoE cache (up to 6000 MiB).
    let _ = arbiter.register_tenant_into(
        GpuTenantId(1),
        GpuTenantClass::DesktopCompositor,
        128,
        0,
        &mut actions,
    )?;
    let _ = arbiter.register_tenant_into(
        GpuTenantId(2),
        GpuTenantClass::LlmHybridCompute,
        2048,
        6000,
        &mut actions,
    )?;
    let solo_llm_cache_mib = arbiter.grant(GpuTenantId(2)).unwrap().cache_mib;
    let mut conservation = arbiter.vram_conservation_holds();

    // 2. Launch 2 Venus apps (512 MiB each) + 120 Hz CranVR/NVENC (1536 MiB):
    // LLM elastic cache MUST shrink cleanly while keeping 2048 MiB pinned dense weights intact!
    let _ = arbiter.register_tenant_into(
        GpuTenantId(3),
        GpuTenantClass::ForegroundVenusApp,
        512,
        0,
        &mut actions,
    )?;
    let _ = arbiter.register_tenant_into(
        GpuTenantId(4),
        GpuTenantClass::ForegroundVenusApp,
        512,
        0,
        &mut actions,
    )?;
    let _ = arbiter.register_tenant_into(
        GpuTenantId(5),
        GpuTenantClass::VrRenderAndNvenc,
        1536,
        0,
        &mut actions,
    )?;
    let llm_under_load = arbiter.grant(GpuTenantId(2)).unwrap();
    let shrunk_llm_cache_mib = llm_under_load.cache_mib;
    conservation &= arbiter.vram_conservation_holds() && llm_under_load.pinned_mib == 2048;

    // 3. Priority preemption & VR slice clamping + anti-starvation + queue flood containment.
    arbiter.submit_job(GpuJobId(1), GpuTenantId(2), 0, 12_000, None)?;
    arbiter.submit_job(GpuJobId(2), GpuTenantId(3), 100, 5_000, None)?;
    arbiter.submit_job(GpuJobId(3), GpuTenantId(5), 200, 3_500, Some(8_333))?;
    arbiter.submit_job(GpuJobId(4), GpuTenantId(1), 300, 1_200, Some(16_000))?;

    let d1 = arbiter.schedule_next(400).unwrap();
    let d2 = arbiter.schedule_next(2_000).unwrap();
    let llm_vr_budget = arbiter.time_slice_budget(GpuTenantClass::LlmHybridCompute, 12_000);
    let realtime_preemption_verified = d1.job.class == GpuTenantClass::DesktopCompositor
        && d1.preempted_lower_priority
        && d2.job.class == GpuTenantClass::VrRenderAndNvenc
        && d2.preempted_lower_priority
        && llm_vr_budget.max_slice_us <= policy.vr_slice_us
        && llm_vr_budget.chunk_preemptible;

    // Advance past starvation_age_us -> aged LLM job MUST preempt fresh Venus work.
    let d3 = arbiter.schedule_next(40_000).unwrap();
    let anti_starvation_verified =
        d3.job.class == GpuTenantClass::LlmHybridCompute && d3.anti_starvation_boosted;

    // Flood tenant 3 up to cap -> next submit MUST fail with TenantQueueFull.
    let mut flood_hit = false;
    for seq in 10..40u64 {
        if let Err(GpuArbiterError::TenantQueueFull) =
            arbiter.submit_job(GpuJobId(seq), GpuTenantId(3), 41_000 + seq, 1_000, None)
        {
            flood_hit = true;
            break;
        }
    }

    // 4. Release VR + Venus -> LLM elastic cache regrows smoothly back to solo budget.
    let _ = arbiter.release_tenant_into(GpuTenantId(5), &mut actions)?;
    let _ = arbiter.release_tenant_into(GpuTenantId(4), &mut actions)?;
    let _ = arbiter.release_tenant_into(GpuTenantId(3), &mut actions)?;
    let regrown_llm_cache_mib = arbiter.grant(GpuTenantId(2)).unwrap().cache_mib;
    conservation &= arbiter.vram_conservation_holds();

    // 5. CRNGPQ01 codec round-trip + tamper rejection.
    let mut encoded = policy.encode();
    let decoded = GpuArbiterPolicy::decode(&encoded)?;
    encoded[14] ^= 0x04;
    let codec_verified = decoded == policy && GpuArbiterPolicy::decode(&encoded).is_err();

    let report = GpuArbiterSelftestReport {
        solo_llm_cache_mib,
        shrunk_llm_cache_mib,
        regrown_llm_cache_mib,
        vram_conservation_verified: conservation,
        realtime_preemption_verified,
        anti_starvation_verified,
        queue_flood_contained: flood_hit,
        codec_verified,
    };

    if solo_llm_cache_mib <= shrunk_llm_cache_mib
        || regrown_llm_cache_mib != solo_llm_cache_mib
        || !report.vram_conservation_verified
        || !report.realtime_preemption_verified
        || !report.anti_starvation_verified
        || !report.queue_flood_contained
        || !report.codec_verified
    {
        return Err(GpuArbiterError::InvalidPolicyParameter);
    }

    Ok(report)
}
