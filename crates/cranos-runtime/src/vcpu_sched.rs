#![forbid(unsafe_code)]

//! Pure preemptive multi-VM AP vCPU runqueue and ASID allocator for AMD `SVM`.
//!
//! Multiplexes up to [`MAX_POOL_SLOTS`] concurrent multi-vCPU Linux containers (each up to
//! [`MAX_VM_VCPUS`] vCPUs) across an elastic pool of physical AP cores (`1..=MAX_POOL_APS`):
//! - Zero preemption when uncontended (`runnable_count == 0`): active vCPUs stay warm on
//!   their physical AP with zero context-switch overhead.
//! - Fair preemptive round-robin time-slicing when oversubscribed, with mild L2 cache
//!   affinity (`last_ap_idx`) and distinct hardware ASIDs per vCPU so TLBs survive preemption.
//! - Instant IPI wakeups on cross-vCPU IPIs, Venus completions, SIPIs, and timer deadlines,
//!   with a `wake_pending` latch that eliminates lost wakeups during `Running -> Halted`.
//! - Dynamic AP draining so dedicated-AP consumers (e.g. `gpu-service` or Direct-GPU) can
//!   reclaim APs cleanly and idle systems return 100% of APs to `parallel_run`.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::guest_memory::{MAX_DYNAMIC_SLOTS, SLOT_CHUNK_SIZE};
use crate::mp_table::MAX_VM_VCPUS;

/// Maximum concurrent Linux application VMs multiplexed on the shared AP vCPU pool.
pub const MAX_APP_SLOTS: usize = MAX_DYNAMIC_SLOTS;
/// The slot after them belongs to the guest with the firmware of a computer. Only one runs at a time.
pub const UEFI_SLOT: usize = MAX_APP_SLOTS;
/// Maximum concurrent guests on the shared AP vCPU pool.
pub const MAX_POOL_SLOTS: usize = UEFI_SLOT + 1;
const ACTIVE_WORDS: usize = MAX_POOL_SLOTS.div_ceil(64);
/// Maximum physical AP worker threads managed by the shared pool.
pub const MAX_POOL_APS: usize = 32;
/// Default preemptive time-slice duration in microseconds when another vCPU is runnable.
pub const DEFAULT_SLICE_US: u64 = 2_000;
/// Default sliding-window duration in TSC ticks for recent guest active-demand hysteresis.
pub const DEFAULT_DEMAND_WINDOW_TSC: u64 = 500_000_000;
/// Default minimum warm worker floor kept while multiple pooled VMs share cores with compute bursts.
pub const DEFAULT_COMPUTE_POOL_FLOOR: usize = 2;

const SLICE_UNITS: i64 = 10_000;
const MAX_WAKE_LAG: i64 = SLICE_UNITS;
const WAKE_GRACE_LAG: i64 = -(SLICE_UNITS / 10);
const MIN_HALT_COST_UNITS: i64 = SLICE_UNITS / 20;
const MAX_BOOST_TOKENS: u8 = 2;
const MAX_CONSECUTIVE_BOOSTS: u8 = 4;

/// Unique identifier for one pooled guest vCPU (`slot` in `0..MAX_POOL_SLOTS`, `vcpu_id` in `0..8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VcpuKey {
    pub slot: u16,
    pub vcpu_id: u8,
}

impl VcpuKey {
    #[inline]
    pub const fn new(slot: usize, vcpu_id: usize) -> Self {
        Self {
            slot: slot as u16,
            vcpu_id: vcpu_id as u8,
        }
    }
}

/// Lifecycle state of one pooled guest vCPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VcpuRunState {
    Empty,
    WaitingSipi,
    Runnable,
    Running { ap_idx: u8 },
    Halted { deadline_tsc: Option<u64> },
    Exited,
}

/// Initial scheduling state for one vCPU when registering a restored multi-vCPU snapshot VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialVcpuState {
    Runnable,
    Halted,
    WaitingSipi,
}

/// Outcome reported by an AP worker when a vCPU slice returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YieldOutcome {
    /// Time slice expired while another vCPU was runnable (or worker is draining).
    Preempted,
    /// Guest executed `HLT` with no immediately deliverable interrupt.
    Halted { deadline_tsc: Option<u64> },
    /// Guest vCPU exited permanently (shutdown, stop, or fatal exit).
    Exited,
}

/// Decision returned by [`PoolScheduler::pick_next`] to an AP worker thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickDecision {
    /// Run `key` on this AP (with `asid` and `force_tlb_flush` if ASID wrapped since last run).
    Run {
        key: VcpuKey,
        asid: u32,
        force_tlb_flush: bool,
    },
    /// No runnable vCPU. The worker sleeps until the alarm. Without one it sleeps until another core
    /// wakes it.
    Sleep { alarm: Option<u64> },
    /// Worker has been asked to drain and exit back to `smp.rs`.
    ExitWorker,
}

/// Snapshot of pool scheduler telemetry for diagnostics and `/vm/status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Active non-draining pool AP workers.
    pub active_workers: usize,
    /// Pool AP workers currently executing a guest vCPU slice (`current.is_some()`).
    pub busy_workers: usize,
    /// Active non-draining pool AP workers not currently running a guest vCPU (`current.is_none()`).
    pub idle_workers: usize,
    /// Currently registered pooled VMs.
    pub pooled_vms: usize,
    /// Guest vCPUs waiting in the runnable queue (excludes vCPUs currently running inside workers).
    pub runnable_vcpus: usize,
    /// Total preemptive slice yields recorded.
    pub preemptions: u64,
    /// Total vCPU wakeup events processed.
    pub wakeups: u64,
    /// Total cross-AP vCPU migrations.
    pub migrations: u64,
    /// How often a worker found nothing to do and went to sleep.
    pub sleeps: u64,
}

/// How long the sleeping vCPUs of a guest waited for a core after a timer or another event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreWaits {
    pub count: u64,
    pub sum_tsc: u64,
    pub longest_tsc: u64,
}

#[derive(Clone, Copy, Debug)]
struct PendingSlice {
    key: VcpuKey,
    start_tsc: u64,
    started_contended: bool,
    draining_at_yield: bool,
    outcome: YieldOutcome,
    provisional_cost: i64,
    contenders_at_yield: usize,
}

#[derive(Clone, Copy, Debug)]
struct ApWorkerSlot {
    active: bool,
    apic_id: u32,
    sleeping: bool,
    wake_sent: bool,
    // The time at which a sleeping worker wakes up by itself.
    alarm: Option<u64>,
    draining: bool,
    current: Option<VcpuKey>,
    slice_start_tsc: u64,
    started_contended: bool,
    pending_slice: Option<PendingSlice>,
    asid_epoch: u64,
}

impl ApWorkerSlot {
    const fn empty() -> Self {
        Self {
            active: false,
            apic_id: u32::MAX,
            sleeping: false,
            wake_sent: false,
            alarm: None,
            draining: false,
            current: None,
            slice_start_tsc: 0,
            started_contended: false,
            pending_slice: None,
            asid_epoch: 0,
        }
    }

    // The worker sleeps and can take a vCPU.
    const fn is_idle(&self) -> bool {
        self.active && !self.draining && self.sleeping
    }
}

#[derive(Clone, Copy, Debug)]
struct VcpuSlot {
    state: VcpuRunState,
    wake_pending: bool,
    boosted: bool,
    boost_tokens: u8,
    asid: u32,
    last_ap_idx: u8,
    vruntime: u64,
    halted_at_turn: u64,
    // An event ended the sleep at this time. The vCPU has no core yet.
    woken_tsc: Option<u64>,
}

impl VcpuSlot {
    const fn empty() -> Self {
        Self {
            state: VcpuRunState::Empty,
            wake_pending: false,
            boosted: false,
            boost_tokens: 0,
            asid: 1,
            last_ap_idx: u8::MAX,
            vruntime: 0,
            halted_at_turn: 0,
            woken_tsc: None,
        }
    }
}

#[derive(Clone, Copy)]
struct PoolVmSlot {
    vcpus: [VcpuSlot; MAX_VM_VCPUS],
    active: bool,
    frozen: bool,
    // The processors of these guests run only when no other one waits.
    background: bool,
    vcpu_count: u8,
    waits: CoreWaits,
}

impl PoolVmSlot {
    const fn empty() -> Self {
        Self {
            vcpus: [VcpuSlot::empty(); MAX_VM_VCPUS],
            active: false,
            frozen: false,
            background: false,
            vcpu_count: 0,
            waits: CoreWaits {
                count: 0,
                sum_tsc: 0,
                longest_tsc: 0,
            },
        }
    }
}

/// Pure preemptive multi-VM vCPU scheduler over an elastic pool of physical AP workers.
pub struct PoolScheduler {
    workers: [ApWorkerSlot; MAX_POOL_APS],
    apps: Vec<PoolVmSlot>,
    uefi: PoolVmSlot,
    vm_active_words: [u64; ACTIVE_WORDS],
    active_vm_count: usize,
    runq: VecDeque<VcpuKey>,
    // The queue head that already waited for a vCPU with a warm cache.
    passed_over: Option<VcpuKey>,
    // No halted vCPU has an earlier deadline. A wakeup can leave the value too early.
    next_deadline: Option<u64>,
    dedicated_demand: usize,
    compute_demand: usize,
    demand_window_tsc: u64,
    demand_bucket_start_tsc: u64,
    demand_bucket_peak: usize,
    demand_prev_peak: usize,
    max_asid: u32,
    next_asid: u32,
    asid_epoch: u64,
    fair_vtime: u64,
    fg_turns: u64,
    ref_slice_tsc: u64,
    consecutive_boosts: u8,
    running_vcpus: usize,
    preemptions: u64,
    wakeups: u64,
    migrations: u64,
    sleeps: u64,
}

impl PoolScheduler {
    /// Creates an empty pool scheduler supporting hardware ASIDs `1..=max_asid.clamp(2, 65535) - 1`.
    pub fn new(nasid: u32) -> Self {
        // Reserve ASID 1 for non-pooled dedicated/BSP VMs; pooled VMs cycle `2..=max_asid`
        // when `nasid >= 4`, falling back to ASID 1 + forced TLB flush when `nasid < 4`.
        let max_asid = nasid.min(65_535).saturating_sub(1).max(1);
        Self {
            workers: [ApWorkerSlot::empty(); MAX_POOL_APS],
            apps: Vec::new(),
            uefi: PoolVmSlot::empty(),
            vm_active_words: [0; ACTIVE_WORDS],
            active_vm_count: 0,
            runq: VecDeque::with_capacity(SLOT_CHUNK_SIZE * MAX_VM_VCPUS),
            passed_over: None,
            next_deadline: None,
            dedicated_demand: 0,
            compute_demand: 0,
            demand_window_tsc: DEFAULT_DEMAND_WINDOW_TSC,
            demand_bucket_start_tsc: 0,
            demand_bucket_peak: 0,
            demand_prev_peak: 0,
            max_asid,
            next_asid: if max_asid >= 2 { 2 } else { 1 },
            asid_epoch: 1,
            fair_vtime: 0,
            fg_turns: 0,
            ref_slice_tsc: 0,
            consecutive_boosts: 0,
            running_vcpus: 0,
            preemptions: 0,
            wakeups: 0,
            migrations: 0,
            sleeps: 0,
        }
    }

    /// Number of Linux app VM slots currently allocated in the growable table (`0`, `32`, `64`, ...).
    pub fn app_slot_capacity(&self) -> usize {
        self.apps.len()
    }

    #[inline]
    fn vm(&self, slot: usize) -> Option<&PoolVmSlot> {
        if slot == UEFI_SLOT {
            Some(&self.uefi)
        } else {
            self.apps.get(slot)
        }
    }

    #[inline]
    fn vm_mut(&mut self, slot: usize) -> Option<&mut PoolVmSlot> {
        if slot == UEFI_SLOT {
            Some(&mut self.uefi)
        } else {
            self.apps.get_mut(slot)
        }
    }

    fn ensure_vm_slot(&mut self, slot: usize) -> Option<&mut PoolVmSlot> {
        if slot == UEFI_SLOT {
            return Some(&mut self.uefi);
        }
        if slot >= MAX_APP_SLOTS {
            return None;
        }
        if slot >= self.apps.len() {
            let new_len = ((slot / SLOT_CHUNK_SIZE) + 1)
                .saturating_mul(SLOT_CHUNK_SIZE)
                .min(MAX_APP_SLOTS);
            self.apps.resize(new_len, PoolVmSlot::empty());
        }
        self.apps.get_mut(slot)
    }

    #[inline]
    fn set_vm_active_bit(&mut self, slot: usize, active: bool) {
        let word = slot / 64;
        let bit = 1u64 << (slot & 63);
        let was_active = (self.vm_active_words[word] & bit) != 0;
        if active && !was_active {
            self.vm_active_words[word] |= bit;
            self.active_vm_count += 1;
        } else if !active && was_active {
            self.vm_active_words[word] &= !bit;
            self.active_vm_count -= 1;
        }
    }

    #[inline]
    fn active_app_words(&self) -> usize {
        self.apps.len().div_ceil(64)
    }

    /// Updates hardware `nasid` once SVM capabilities have been probed.
    pub fn set_nasid(&mut self, nasid: u32) {
        let max_asid = nasid.min(65_535).saturating_sub(1).max(1);
        if max_asid != self.max_asid {
            self.max_asid = max_asid;
            self.next_asid = if max_asid >= 2 { 2 } else { 1 };
            self.asid_epoch = self.asid_epoch.wrapping_add(1);
        }
    }

    fn alloc_asid(&mut self) -> (u32, bool) {
        if self.max_asid < 2 {
            self.asid_epoch = self.asid_epoch.wrapping_add(1);
            return (1, true);
        }
        let asid = self.next_asid;
        let wrapped = if self.next_asid >= self.max_asid {
            self.next_asid = 2;
            self.asid_epoch = self.asid_epoch.wrapping_add(1);
            true
        } else {
            self.next_asid += 1;
            false
        };
        (asid, wrapped)
    }

    /// Adds a physical AP worker to the pool and returns its pool `ap_idx`.
    pub fn add_worker(&mut self, apic_id: u32) -> Option<usize> {
        let idx = self.workers.iter().position(|w| !w.active)?;
        self.workers[idx] = ApWorkerSlot {
            active: true,
            apic_id,
            sleeping: true,
            wake_sent: false,
            alarm: None,
            draining: false,
            current: None,
            slice_start_tsc: 0,
            started_contended: false,
            pending_slice: None,
            asid_epoch: 0,
        };
        Some(idx)
    }

    /// Marks `ap_idx` inactive after the physical AP thread has exited cleanly.
    pub fn remove_worker(&mut self, ap_idx: usize) {
        if let Some(w) = self.workers.get_mut(ap_idx) {
            *w = ApWorkerSlot::empty();
        }
    }

    /// Appends up to `count` non-draining worker `(ap_idx, apic_id)` pairs requested to exit
    /// gracefully directly into `out`, reusing `out` capacity for zero steady-state allocations.
    pub fn request_drain_workers_into(&mut self, count: usize, out: &mut Vec<(usize, u32)>) {
        out.clear();
        if count == 0 {
            return;
        }
        for idle_only in [true, false] {
            for idx in (0..MAX_POOL_APS).rev() {
                if out.len() >= count {
                    return;
                }
                let w = &mut self.workers[idx];
                if w.active && !w.draining && (!idle_only || w.current.is_none()) {
                    w.draining = true;
                    out.push((idx, w.apic_id));
                }
            }
        }
    }

    /// Requests up to `count` non-draining workers to exit gracefully (preferring idle workers
    /// over ones currently executing a vCPU slice) and returns `(ap_idx, apic_id)` pairs to IPI.
    pub fn request_drain_workers(&mut self, count: usize) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        self.request_drain_workers_into(count, &mut out);
        out
    }

    /// Appends up to `count` idle non-draining worker `(ap_idx, apic_id)` pairs requested to exit
    /// gracefully into `out` without allocating when `out` has capacity.
    pub fn request_drain_idle_workers_into(&mut self, count: usize, out: &mut Vec<(usize, u32)>) {
        out.clear();
        if count == 0 {
            return;
        }
        for no_alarm_first in [true, false] {
            for idx in (0..MAX_POOL_APS).rev() {
                if out.len() >= count {
                    return;
                }
                let w = &mut self.workers[idx];
                if w.active
                    && !w.draining
                    && w.current.is_none()
                    && (!no_alarm_first || w.alarm.is_none())
                {
                    w.draining = true;
                    out.push((idx, w.apic_id));
                }
            }
        }
    }

    /// Requests up to `count` currently idle (`current.is_none()`) non-draining workers to exit
    /// gracefully, preferring idle workers without a timer alarm first so timer handoffs stay
    /// minimal. Never preempts a worker currently running a guest vCPU.
    pub fn request_drain_idle_workers(&mut self, count: usize) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        self.request_drain_idle_workers_into(count, &mut out);
        out
    }

    /// Configures the sliding demand-window bucket duration in TSC ticks for hysteresis.
    pub fn set_demand_window_tsc(&mut self, window_tsc: u64) {
        self.demand_window_tsc = window_tsc.max(1);
    }

    /// Number of currently active (non-draining) pool AP workers.
    pub fn active_worker_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.active && !w.draining)
            .count()
    }

    /// Number of active pool AP workers currently executing a guest vCPU (`current.is_some()`).
    pub fn busy_worker_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.active && w.current.is_some())
            .count()
    }

    /// Number of non-draining pool AP workers currently idle (`current.is_none()`).
    pub fn idle_worker_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.active && !w.draining && w.current.is_none())
            .count()
    }

    /// Instantaneous guest demand across the pool: currently running vCPUs inside pool workers
    /// plus runnable vCPUs waiting in `runq` (`busy_workers + runq.len()`).
    pub fn active_demand(&self) -> usize {
        self.busy_worker_count().saturating_add(self.runq.len())
    }

    fn record_current_demand(&mut self) {
        let d = self.active_demand();
        if d > self.demand_bucket_peak {
            self.demand_bucket_peak = d;
        }
    }

    /// Samples current `active_demand` into the 2-bucket sliding peak window at `now_tsc` and
    /// returns the resulting [`Self::recent_peak_demand`].
    pub fn observe_demand(&mut self, now_tsc: u64) -> usize {
        let d = self.active_demand();
        if self.demand_bucket_start_tsc == 0 || now_tsc < self.demand_bucket_start_tsc {
            self.demand_bucket_start_tsc = now_tsc;
            self.demand_bucket_peak = self.demand_bucket_peak.max(d);
        } else {
            let elapsed = now_tsc.saturating_sub(self.demand_bucket_start_tsc);
            let win = self.demand_window_tsc.max(1);
            if elapsed >= win.saturating_mul(2) {
                self.demand_prev_peak = 0;
                self.demand_bucket_peak = d;
                self.demand_bucket_start_tsc = now_tsc;
            } else if elapsed >= win {
                self.demand_prev_peak = self.demand_bucket_peak;
                self.demand_bucket_peak = d;
                self.demand_bucket_start_tsc = now_tsc;
            } else if d > self.demand_bucket_peak {
                self.demand_bucket_peak = d;
            }
        }
        self.recent_peak_demand()
    }

    /// Recent high-water mark of `busy_workers + runq.len()` across the active hysteresis window.
    pub fn recent_peak_demand(&self) -> usize {
        self.active_demand()
            .max(self.demand_bucket_peak)
            .max(self.demand_prev_peak)
    }

    /// Reserves `count` free APs for an active parallel compute consumer (e.g. hybrid/CPU LLM
    /// `parallel_run`), causing excess idle pool workers to yield while preserving live/recent
    /// guest demand.
    pub fn reserve_compute_demand(&mut self, count: usize) {
        self.compute_demand = self.compute_demand.saturating_add(count);
    }

    /// Releases `count` APs from the active parallel compute reservation.
    pub fn release_compute_demand(&mut self, count: usize) {
        self.compute_demand = self.compute_demand.saturating_sub(count);
    }

    /// Number of APs currently requested by active parallel compute consumers.
    pub fn pending_compute_demand(&self) -> usize {
        self.compute_demand
    }

    /// Minimum pool workers to preserve while parallel compute demand is active so live and
    /// recently active guest vCPUs (e.g. moving windows + `storage-service`) never starve.
    pub fn min_workers_for_compute(&self, desired_vcpus: usize, min_moving_floor: usize) -> usize {
        if self.active_vm_count() == 0 || desired_vcpus == 0 {
            return 0;
        }
        let floor = min_moving_floor.clamp(1, self.active_vm_count());
        self.recent_peak_demand()
            .max(floor)
            .min(desired_vcpus)
            .min(MAX_POOL_APS)
    }

    /// Computes how many additional **idle** pool workers may be drained non-blockingly for
    /// pending parallel compute demand without dropping below `min_workers_for_compute` or
    /// preempting any currently running guest vCPU.
    pub fn additional_idle_drain_for_compute(
        &self,
        desired_vcpus: usize,
        avail_aps: usize,
        min_moving_floor: usize,
    ) -> usize {
        let total_needed = self.dedicated_demand.saturating_add(self.compute_demand);
        let shortfall = total_needed.saturating_sub(avail_aps);
        let active = self.active_worker_count();
        let already_draining = self.total_worker_count().saturating_sub(active);
        let additional = shortfall.saturating_sub(already_draining);
        let min_keep = self.min_workers_for_compute(desired_vcpus, min_moving_floor);
        let reducible = active.saturating_sub(min_keep);
        additional.min(reducible).min(self.idle_worker_count())
    }

    /// Reserves `count` APs for an in-flight dedicated reclamation so normal pool growth cannot
    /// steal newly drained workers before the claimant allocates them.
    pub fn reserve_dedicated_demand(&mut self, count: usize) {
        self.dedicated_demand = self.dedicated_demand.saturating_add(count);
    }

    /// Releases `count` APs from the in-flight dedicated reclamation reservation.
    pub fn release_dedicated_demand(&mut self, count: usize) {
        self.dedicated_demand = self.dedicated_demand.saturating_sub(count);
    }

    /// Number of APs currently reserved for in-flight dedicated reclamations.
    pub fn pending_dedicated_demand(&self) -> usize {
        self.dedicated_demand
    }

    /// Computes how many additional pool workers to request to drain so total pending dedicated
    /// demand (`dedicated_demand`) can be met alongside `avail_aps` already free APs, accounting
    /// for workers already draining and keeping at least one worker while any pooled VM is active.
    pub fn additional_drain_for_dedicated(&self, avail_aps: usize) -> usize {
        let shortfall = self.dedicated_demand.saturating_sub(avail_aps);
        let active = self.active_worker_count();
        let already_draining = self.total_worker_count().saturating_sub(active);
        let additional = shortfall.saturating_sub(already_draining);
        let min_keep = usize::from(self.active_vm_count() > 0);
        additional.min(active.saturating_sub(min_keep))
    }

    /// Computes how many new pool workers may be spawned right now given `desired_vcpus` and
    /// `avail_aps`, withholding APs reserved for pending dedicated reclamations and keeping
    /// idle excess workers yielded during parallel compute bursts while still growing cleanly
    /// whenever live/recent guest demand rises above `active_worker_count()`.
    pub fn pool_grow_count(&self, desired_vcpus: usize, avail_aps: usize) -> usize {
        let current_workers = self.active_worker_count();
        let pool_avail = avail_aps.saturating_sub(self.dedicated_demand);
        if self.compute_demand == 0 {
            let want_total = desired_vcpus
                .min(current_workers.saturating_add(pool_avail))
                .min(MAX_POOL_APS);
            return want_total.saturating_sub(current_workers);
        }
        let demand_target = self.min_workers_for_compute(desired_vcpus, DEFAULT_COMPUTE_POOL_FLOOR);
        let surplus_avail = pool_avail.saturating_sub(self.compute_demand);
        let surplus_target = desired_vcpus
            .min(current_workers.saturating_add(surplus_avail))
            .min(MAX_POOL_APS);
        let want_total = demand_target
            .max(surplus_target)
            .min(current_workers.saturating_add(pool_avail))
            .min(desired_vcpus)
            .min(MAX_POOL_APS);
        want_total.saturating_sub(current_workers)
    }

    /// Total physical worker slots currently occupied (including draining ones).
    pub fn total_worker_count(&self) -> usize {
        self.workers.iter().filter(|w| w.active).count()
    }

    /// Number of currently registered pooled VMs.
    pub fn active_vm_count(&self) -> usize {
        self.active_vm_count
    }

    /// Number of vCPUs currently sitting in the runnable queue.
    #[inline]
    pub fn runnable_count(&self) -> usize {
        self.runq.len()
    }

    /// A vCPU runs or waits for a worker (O(1) check).
    #[inline]
    pub fn has_work(&self) -> bool {
        !self.runq.is_empty() || self.running_vcpus > 0
    }

    /// The time at which a busy worker must return for a halted vCPU. Only [`Self::pick_next`] looks
    /// at the timers. An idle worker sets its own alarm for them, so the busy ones can go on.
    pub fn next_deadline(&self) -> Option<u64> {
        if self.workers.iter().any(|w| w.is_idle()) {
            None
        } else {
            self.next_deadline
        }
    }

    // The first alarm of the sleeping workers except `ap_idx`.
    fn first_alarm(&self, ap_idx: usize) -> Option<u64> {
        let others = self
            .workers
            .iter()
            .enumerate()
            .filter(|(i, w)| *i != ap_idx && w.is_idle());
        others.filter_map(|(_, w)| w.alarm).min()
    }

    fn note_deadline(&mut self, deadline: Option<u64>) {
        self.next_deadline = match (self.next_deadline, deadline) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }

    /// Returns `true` if worker `ap_idx` has been requested to drain.
    #[inline]
    pub fn is_worker_draining(&self, ap_idx: usize) -> bool {
        self.workers.get(ap_idx).is_some_and(|w| w.draining)
    }

    /// Returns a snapshot of scheduler telemetry.
    pub fn stats(&self) -> PoolStats {
        PoolStats {
            active_workers: self.active_worker_count(),
            busy_workers: self.busy_worker_count(),
            idle_workers: self.idle_worker_count(),
            pooled_vms: self.active_vm_count(),
            runnable_vcpus: self.runq.len(),
            preemptions: self.preemptions,
            wakeups: self.wakeups,
            migrations: self.migrations,
            sleeps: self.sleeps,
        }
    }

    /// A guest that nobody waits for runs after all others.
    pub fn set_vm_background(&mut self, slot: usize, background: bool) {
        let fair = self.fair_vtime;
        let fg_turns = self.fg_turns;
        let Some(vm) = self.vm_mut(slot) else {
            return;
        };
        if vm.background == background {
            return;
        }
        vm.background = background;
        let count = vm.vcpu_count as usize;
        for vc in vm.vcpus.iter_mut().take(count) {
            vc.boosted = false;
            if !background {
                vc.vruntime = fair;
                vc.halted_at_turn = fg_turns;
                vc.boost_tokens = MAX_BOOST_TOKENS;
            }
        }
    }

    /// Zero-allocation variant of [`Self::register_vm_with_states`] writing sleeping worker
    /// APIC IDs into `wakes_out`.
    pub fn register_vm_with_states_into(
        &mut self,
        slot: usize,
        states: &[InitialVcpuState],
        wakes_out: &mut Vec<u32>,
    ) -> Option<u32> {
        wakes_out.clear();
        let vcpu_count = states.len();
        if slot >= MAX_POOL_SLOTS
            || self.vm(slot).is_some_and(|vm| vm.active)
            || !(1..=MAX_VM_VCPUS).contains(&vcpu_count)
        {
            return None;
        }
        let mut first_asid = 1u32;
        let mut runnable_added = 0usize;
        let mut new_vcpus = [VcpuSlot::empty(); MAX_VM_VCPUS];
        for (v, &init_state) in states.iter().enumerate() {
            let (asid, _) = self.alloc_asid();
            if v == 0 {
                first_asid = asid;
            }
            let run_state = match init_state {
                InitialVcpuState::Runnable => {
                    runnable_added += 1;
                    self.runq.push_back(VcpuKey::new(slot, v));
                    VcpuRunState::Runnable
                }
                InitialVcpuState::Halted => VcpuRunState::Halted { deadline_tsc: None },
                InitialVcpuState::WaitingSipi => VcpuRunState::WaitingSipi,
            };
            new_vcpus[v] = VcpuSlot {
                state: run_state,
                wake_pending: false,
                boosted: false,
                boost_tokens: MAX_BOOST_TOKENS,
                asid,
                last_ap_idx: u8::MAX,
                vruntime: self.fair_vtime,
                halted_at_turn: self.fg_turns,
                woken_tsc: None,
            };
        }
        let vm = self.ensure_vm_slot(slot)?;
        vm.active = true;
        vm.frozen = false;
        vm.background = false;
        vm.vcpu_count = vcpu_count as u8;
        vm.waits = CoreWaits::default();
        vm.vcpus = new_vcpus;
        self.set_vm_active_bit(slot, true);
        self.record_current_demand();
        self.wake_idle_workers_into(runnable_added, &[], wakes_out);
        Some(first_asid)
    }

    /// Registers a multi-vCPU VM on `slot` (`0..MAX_POOL_SLOTS`) with explicit initial per-vCPU
    /// run states (used for snapshot restores where secondary vCPUs are already running or halted).
    /// Returns `(first_asid, sleeping_worker_apics_to_wake)`.
    pub fn register_vm_with_states(
        &mut self,
        slot: usize,
        states: &[InitialVcpuState],
    ) -> Option<(u32, Vec<u32>)> {
        let mut wakes = Vec::new();
        let first_asid = self.register_vm_with_states_into(slot, states, &mut wakes)?;
        Some((first_asid, wakes))
    }

    /// Zero-allocation variant of [`Self::set_vm_frozen`] writing target worker APIC IDs into `out`.
    pub fn set_vm_frozen_into(&mut self, slot: usize, frozen: bool, out: &mut Vec<u32>) {
        out.clear();
        let Some(count) = self.vm_mut(slot).filter(|vm| vm.active).map(|vm| {
            vm.frozen = frozen;
            vm.vcpu_count as usize
        }) else {
            return;
        };
        if frozen {
            self.runq.retain(|k| k.slot as usize != slot);
            if self.passed_over.is_some_and(|k| k.slot as usize == slot) {
                self.passed_over = None;
            }
            self.running_apics_for_vm_into(slot, None, out);
            return;
        }
        let mut prefs = [u8::MAX; MAX_VM_VCPUS];
        let mut n_prefs = 0usize;
        for v in 0..count {
            let (state, wake_pending, last_ap_idx) = {
                let vc = self.vm(slot).unwrap().vcpus[v];
                (vc.state, vc.wake_pending, vc.last_ap_idx)
            };
            if state == VcpuRunState::Runnable {
                let key = VcpuKey::new(slot, v);
                if !self.runq.contains(&key) {
                    self.runq.push_back(key);
                    prefs[n_prefs] = last_ap_idx;
                    n_prefs += 1;
                }
            } else if let VcpuRunState::Halted { deadline_tsc } = state {
                if wake_pending {
                    self.promote_halted_to_runnable(slot, v);
                    prefs[n_prefs] = last_ap_idx;
                    n_prefs += 1;
                } else {
                    // `pick_next` skips a frozen VM, so its deadlines are missing here.
                    self.note_deadline(deadline_tsc);
                }
            }
        }
        self.record_current_demand();
        self.wake_idle_workers_into(n_prefs, &prefs[..n_prefs], out);
        if out.is_empty()
            && let Some(apic) = self.worker_to_wake()
        {
            out.push(apic);
        }
    }

    /// Freezes or unfreezes all vCPUs of `slot` for atomic BSP snapshot capture.
    /// When `frozen == true`, returns running worker APIC IDs to interrupt immediately;
    /// when `frozen == false`, re-queues all `Runnable` vCPUs and returns sleeping workers to wake.
    pub fn set_vm_frozen(&mut self, slot: usize, frozen: bool) -> Vec<u32> {
        let mut wakes = Vec::new();
        self.set_vm_frozen_into(slot, frozen, &mut wakes);
        wakes
    }

    /// Registers a multi-vCPU VM on `slot` (`0..MAX_POOL_SLOTS`), queueing vCPU 0 as `Runnable`
    /// and vCPUs `1..vcpu_count` as `WaitingSipi`. Returns `(vm_asid, optional_idle_ap_to_wake)`.
    pub fn register_vm(&mut self, slot: usize, vcpu_count: usize) -> Option<(u32, Option<u32>)> {
        if slot >= MAX_POOL_SLOTS
            || self.vm(slot).is_some_and(|vm| vm.active)
            || !(1..=MAX_VM_VCPUS).contains(&vcpu_count)
        {
            return None;
        }
        let mut first_asid = 1u32;
        let mut new_vcpus = [VcpuSlot::empty(); MAX_VM_VCPUS];
        for (v, entry) in new_vcpus.iter_mut().enumerate().take(vcpu_count) {
            // Every vCPU gets its own distinct hardware ASID so two vCPUs of the same VM
            // never share stale guest GVA->GPA TLB entries when time-sliced on one AP core.
            let (asid, _) = self.alloc_asid();
            if v == 0 {
                first_asid = asid;
            }
            *entry = VcpuSlot {
                state: if v == 0 {
                    VcpuRunState::Runnable
                } else {
                    VcpuRunState::WaitingSipi
                },
                wake_pending: false,
                boosted: false,
                boost_tokens: MAX_BOOST_TOKENS,
                asid,
                last_ap_idx: u8::MAX,
                vruntime: self.fair_vtime,
                halted_at_turn: self.fg_turns,
                woken_tsc: None,
            };
        }
        let vm = self.ensure_vm_slot(slot)?;
        vm.active = true;
        vm.frozen = false;
        vm.background = false;
        vm.vcpu_count = vcpu_count as u8;
        vm.waits = CoreWaits::default();
        vm.vcpus = new_vcpus;
        self.set_vm_active_bit(slot, true);
        self.runq.push_back(VcpuKey::new(slot, 0));
        self.record_current_demand();
        let wake = self.wake_sleeping_worker(u8::MAX, true);
        Some((first_asid, wake))
    }

    /// Transitions secondary vCPU `(slot, vcpu_id)` from `WaitingSipi` to `Runnable` and returns
    /// a sleeping worker's APIC ID to wake if available.
    pub fn deliver_sipi(&mut self, slot: usize, vcpu_id: usize) -> Option<u32> {
        let fair = self.fair_vtime;
        let fg_turns = self.fg_turns;
        let vm = self.vm_mut(slot)?;
        if !vm.active || vcpu_id == 0 || vcpu_id >= vm.vcpu_count as usize {
            return None;
        }
        let frozen = vm.frozen;
        let vc = &mut vm.vcpus[vcpu_id];
        if frozen {
            if matches!(
                vc.state,
                VcpuRunState::Running { .. } | VcpuRunState::Halted { .. } | VcpuRunState::Runnable
            ) {
                vc.wake_pending = true;
            }
            return None;
        }
        if vc.state != VcpuRunState::WaitingSipi {
            return None;
        }
        vc.state = VcpuRunState::Runnable;
        vc.wake_pending = false;
        vc.boosted = false;
        vc.boost_tokens = MAX_BOOST_TOKENS;
        vc.vruntime = fair;
        vc.halted_at_turn = fg_turns;
        self.runq.push_back(VcpuKey::new(slot, vcpu_id));
        self.record_current_demand();
        self.wakeups = self.wakeups.saturating_add(1);
        self.wake_sleeping_worker(u8::MAX, true)
    }

    /// Wakes `(slot, vcpu_id)` for an incoming IPI, Venus completion, or device IRQ.
    /// Returns the physical APIC ID to IPI (either the AP running `vcpu_id` or a sleeping pool AP).
    pub fn wake_vcpu(&mut self, slot: usize, vcpu_id: usize) -> Option<u32> {
        let (state, frozen, pref) = {
            let vm = self.vm(slot)?;
            if !vm.active || vcpu_id >= vm.vcpu_count as usize {
                return None;
            }
            let vc = vm.vcpus[vcpu_id];
            (vc.state, vm.frozen, vc.last_ap_idx)
        };
        if frozen {
            if matches!(
                state,
                VcpuRunState::Running { .. } | VcpuRunState::Halted { .. } | VcpuRunState::Runnable
            ) && let Some(vm) = self.vm_mut(slot)
            {
                vm.vcpus[vcpu_id].wake_pending = true;
            }
            return None;
        }
        match state {
            VcpuRunState::Running { ap_idx } => {
                if let Some(vm) = self.vm_mut(slot) {
                    vm.vcpus[vcpu_id].wake_pending = true;
                }
                self.wakeups = self.wakeups.saturating_add(1);
                let w = &self.workers[ap_idx as usize];
                w.active.then_some(w.apic_id)
            }
            VcpuRunState::Halted { .. } => {
                self.promote_halted_to_runnable(slot, vcpu_id);
                self.record_current_demand();
                self.wakeups = self.wakeups.saturating_add(1);
                self.wake_sleeping_worker(pref, true)
            }
            VcpuRunState::Runnable => {
                if let Some(vm) = self.vm_mut(slot) {
                    vm.vcpus[vcpu_id].wake_pending = true;
                }
                let prefer_unnotified = self.notified_idle_count() < self.runq.len();
                self.wake_sleeping_worker(pref, prefer_unnotified)
            }
            VcpuRunState::Empty | VcpuRunState::WaitingSipi | VcpuRunState::Exited => None,
        }
    }

    /// [`Self::wake_vcpu`] at a known time, so [`Self::core_waits`] counts the way to the core.
    pub fn wake_vcpu_at(&mut self, slot: usize, vcpu_id: usize, now_tsc: u64) -> Option<u32> {
        let sleeps = |sched: &Self| {
            sched
                .vm(slot)
                .and_then(|vm| vm.vcpus.get(vcpu_id))
                .is_some_and(|vcpu| matches!(vcpu.state, VcpuRunState::Halted { .. }))
        };
        let slept = sleeps(self);
        let wake = self.wake_vcpu(slot, vcpu_id);
        if slept
            && !sleeps(self)
            && let Some(vm) = self.vm_mut(slot)
        {
            vm.vcpus[vcpu_id].woken_tsc = Some(now_tsc);
        }
        wake
    }

    /// [`Self::wake_vcpu_at`] for a vCPU that looks for its events between two steps. One that runs needs no
    /// interrupt for an event, and it does not sleep before it looked again.
    pub fn wake_sleeper(&mut self, slot: usize, vcpu_id: usize, now_tsc: u64) -> Option<u32> {
        let runs = self
            .vm(slot)
            .and_then(|vm| vm.vcpus.get(vcpu_id))
            .is_some_and(|vcpu| matches!(vcpu.state, VcpuRunState::Running { .. }));
        self.wake_vcpu_at(slot, vcpu_id, now_tsc).filter(|_| !runs)
    }

    /// The waits of a guest since its start. A vCPU that lost its core to another one does not count.
    pub fn core_waits(&self, slot: usize) -> CoreWaits {
        self.vm(slot).map_or_default(|vm| vm.waits)
    }

    /// Zero-allocation variant of [`Self::running_apics_for_vm`] writing deduplicated active
    /// APIC IDs into `out`.
    pub fn running_apics_for_vm_into(
        &self,
        slot: usize,
        except_vcpu: Option<u8>,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let Some(vm) = self.vm(slot).filter(|vm| vm.active) else {
            return;
        };
        let count = vm.vcpu_count as usize;
        for (v, vc) in vm.vcpus.iter().enumerate().take(count) {
            if except_vcpu == Some(v as u8) {
                continue;
            }
            if let VcpuRunState::Running { ap_idx } = vc.state {
                let w = &self.workers[ap_idx as usize];
                if w.active && !out.contains(&w.apic_id) {
                    out.push(w.apic_id);
                }
            }
        }
    }

    /// Collects physical APIC IDs currently running vCPUs of `slot` (excluding `except_vcpu`)
    /// so NPT shootdowns / NMIs / shutdowns only interrupt active cores.
    pub fn running_apics_for_vm(&self, slot: usize, except_vcpu: Option<u8>) -> Vec<u32> {
        let mut apics = Vec::new();
        self.running_apics_for_vm_into(slot, except_vcpu, &mut apics);
        apics
    }

    /// Zero-allocation variant of [`Self::stop_vm`] writing still-running APIC IDs into `out`.
    pub fn stop_vm_into(&mut self, slot: usize, out: &mut Vec<u32>) {
        out.clear();
        if !self.vm(slot).is_some_and(|vm| vm.active) {
            return;
        }
        self.runq.retain(|k| k.slot as usize != slot);
        if self.passed_over.is_some_and(|k| k.slot as usize == slot) {
            self.passed_over = None;
        }
        let workers = self.workers;
        let Some(vm) = self.vm_mut(slot) else {
            return;
        };
        let count = vm.vcpu_count as usize;
        for vc in vm.vcpus.iter_mut().take(count) {
            match vc.state {
                VcpuRunState::Running { ap_idx } => {
                    vc.wake_pending = true;
                    let w = &workers[ap_idx as usize];
                    if w.active && !out.contains(&w.apic_id) {
                        out.push(w.apic_id);
                    }
                }
                VcpuRunState::Empty | VcpuRunState::Exited => {}
                VcpuRunState::WaitingSipi
                | VcpuRunState::Runnable
                | VcpuRunState::Halted { .. } => {
                    vc.state = VcpuRunState::Exited;
                    vc.wake_pending = false;
                    vc.boosted = false;
                }
            }
        }
    }

    /// Stops all non-running vCPUs of `slot` (`WaitingSipi`/`Halted`/`Runnable` -> `Exited`),
    /// removes them from `runq`, and returns the APIC IDs of any still-`Running` vCPUs to IPI.
    pub fn stop_vm(&mut self, slot: usize) -> Vec<u32> {
        let mut running_apics = Vec::new();
        self.stop_vm_into(slot, &mut running_apics);
        running_apics
    }

    /// Returns `true` when zero vCPUs of `slot` remain `Running`.
    pub fn is_vm_quiesced(&self, slot: usize) -> bool {
        let Some(vm) = self.vm(slot) else {
            return true;
        };
        let count = vm.vcpu_count as usize;
        vm.vcpus
            .iter()
            .take(count)
            .all(|vc| !matches!(vc.state, VcpuRunState::Running { .. }))
    }

    /// Unregisters a quiesced VM slot after every AP has finished touching its state.
    pub fn unregister_vm(&mut self, slot: usize) -> bool {
        if slot >= MAX_POOL_SLOTS || !self.is_vm_quiesced(slot) {
            return false;
        }
        self.runq.retain(|k| k.slot as usize != slot);
        if self.passed_over.is_some_and(|k| k.slot as usize == slot) {
            self.passed_over = None;
        }
        if let Some(vm) = self.vm_mut(slot) {
            vm.active = false;
            vm.frozen = false;
            vm.background = false;
            vm.vcpu_count = 0;
            vm.vcpus.fill(VcpuSlot::empty());
        }
        self.set_vm_active_bit(slot, false);
        if self.active_vm_count() == 0 {
            self.demand_bucket_start_tsc = 0;
            self.demand_bucket_peak = 0;
            self.demand_prev_peak = 0;
        }
        true
    }

    /// Selects the next runnable vCPU for pool worker `ap_idx` at `now_tsc`.
    pub fn pick_next(&mut self, ap_idx: usize, now_tsc: u64) -> PickDecision {
        if ap_idx >= MAX_POOL_APS || !self.workers[ap_idx].active {
            return PickDecision::ExitWorker;
        }
        if let Some(ps) = self.workers[ap_idx].pending_slice.take() {
            self.settle_pending_slice(ps, now_tsc);
        }
        if self.workers[ap_idx].draining {
            self.workers[ap_idx].sleeping = false;
            self.workers[ap_idx].wake_sent = false;
            self.workers[ap_idx].current = None;
            return PickDecision::ExitWorker;
        }

        // Promote any halted vCPU whose virtual LAPIC timer deadline has arrived or that
        // latched `wake_pending`.
        let earlier = |a: Option<u64>, b: Option<u64>| a.into_iter().chain(b).min();
        // The first deadline of all vCPUs, and of those with a warm cache on this worker.
        let (mut earliest_deadline, mut own_deadline) = (None, None);
        let app_words = self.active_app_words();
        let uefi_word = UEFI_SLOT / 64;
        for word_idx in 0..ACTIVE_WORDS {
            if word_idx >= app_words && word_idx != uefi_word {
                continue;
            }
            let mut active_mask = self.vm_active_words[word_idx];
            while active_mask != 0 {
                let slot = word_idx * 64 + active_mask.trailing_zeros() as usize;
                active_mask &= active_mask - 1;
                let (frozen, count) = match self.vm(slot) {
                    Some(vm) => (vm.frozen, vm.vcpu_count as usize),
                    None => continue,
                };
                if frozen {
                    continue;
                }
                for v in 0..count {
                    let vc = self.vm(slot).unwrap().vcpus[v];
                    if let VcpuRunState::Halted { deadline_tsc } = vc.state {
                        let due = vc.wake_pending || deadline_tsc.is_some_and(|d| now_tsc >= d);
                        if due {
                            self.promote_halted_to_runnable(slot, v);
                            if let Some(vm) = self.vm_mut(slot) {
                                vm.vcpus[v].woken_tsc =
                                    deadline_tsc.filter(|&deadline| now_tsc >= deadline);
                            }
                        } else {
                            earliest_deadline = earlier(earliest_deadline, deadline_tsc);
                            if vc.last_ap_idx as usize == ap_idx {
                                own_deadline = earlier(own_deadline, deadline_tsc);
                            }
                        }
                    }
                }
            }
        }

        self.next_deadline = earliest_deadline;

        if let Some((target_tier, key)) = self.select_next_runnable(ap_idx) {
            if target_tier == 0 {
                if self.runq.iter().any(|k| self.vcpu_tier(*k) == 1) {
                    self.consecutive_boosts = self.consecutive_boosts.saturating_add(1);
                }
            } else {
                self.consecutive_boosts = 0;
            }
            let started_contended = !self.runq.is_empty();
            let (migrated, asid) = {
                let vm = self.vm_mut(key.slot as usize).expect("active VM slot");
                let vc = &mut vm.vcpus[key.vcpu_id as usize];
                let migrated = vc.last_ap_idx != u8::MAX && vc.last_ap_idx != ap_idx as u8;
                vc.last_ap_idx = ap_idx as u8;
                vc.state = VcpuRunState::Running {
                    ap_idx: ap_idx as u8,
                };
                vc.wake_pending = false;
                vc.boosted = false;
                if let Some(since) = vc.woken_tsc.take() {
                    let wait = now_tsc.saturating_sub(since);
                    vm.waits.count += 1;
                    vm.waits.sum_tsc = vm.waits.sum_tsc.saturating_add(wait);
                    vm.waits.longest_tsc = vm.waits.longest_tsc.max(wait);
                }
                (migrated, vc.asid)
            };
            if migrated {
                self.migrations = self.migrations.saturating_add(1);
            }
            self.running_vcpus += 1;
            let w = &mut self.workers[ap_idx];
            w.sleeping = false;
            w.wake_sent = false;
            w.current = Some(key);
            w.slice_start_tsc = now_tsc;
            w.started_contended = started_contended;
            let force_tlb_flush = w.asid_epoch != self.asid_epoch || self.max_asid < 2;
            w.asid_epoch = self.asid_epoch;
            let _ = self.observe_demand(now_tsc);
            PickDecision::Run {
                key,
                asid,
                force_tlb_flush,
            }
        } else {
            self.consecutive_boosts = 0;
            if self.foreground_contender_count() == 0 {
                self.fg_turns = self.fg_turns.wrapping_add(1);
            }
            // One alarm is enough for the first deadline. Each other worker sleeps until the first
            // deadline of its own vCPUs, so they continue with a warm cache.
            let covered = self
                .first_alarm(ap_idx)
                .is_some_and(|alarm| earliest_deadline.is_none_or(|deadline| alarm <= deadline));
            let alarm = if covered {
                own_deadline
            } else {
                earliest_deadline
            };
            self.sleeps = self.sleeps.saturating_add(1);
            let w = &mut self.workers[ap_idx];
            w.sleeping = true;
            w.wake_sent = false;
            w.alarm = alarm;
            w.current = None;
            let _ = self.observe_demand(now_tsc);
            PickDecision::Sleep { alarm }
        }
    }

    /// Records the end of a vCPU slice on `ap_idx` and returns an optional sleeping worker APIC ID
    /// to wake if `key` was re-queued while this worker is draining.
    pub fn yield_vcpu(
        &mut self,
        ap_idx: usize,
        key: VcpuKey,
        outcome: YieldOutcome,
    ) -> Option<u32> {
        if ap_idx >= MAX_POOL_APS
            || key.slot as usize >= MAX_POOL_SLOTS
            || key.vcpu_id as usize >= MAX_VM_VCPUS
        {
            return None;
        }
        let start_tsc = self.workers[ap_idx].slice_start_tsc;
        let started_contended = self.workers[ap_idx].started_contended;
        let draining_at_yield = self.workers[ap_idx].draining;
        self.workers[ap_idx].current = None;
        let slot = key.slot as usize;
        let v = key.vcpu_id as usize;
        let (is_running, background, frozen) = {
            let vm = self.vm(slot)?;
            (
                vm.vcpus[v].state
                    == (VcpuRunState::Running {
                        ap_idx: ap_idx as u8,
                    }),
                vm.background,
                vm.frozen,
            )
        };
        if !is_running {
            return None;
        }
        self.running_vcpus = self.running_vcpus.saturating_sub(1);
        if !background && outcome != YieldOutcome::Exited {
            let contenders = self.foreground_contender_count().max(1);
            let provisional_cost = match outcome {
                YieldOutcome::Preempted => SLICE_UNITS,
                YieldOutcome::Halted { .. } => MIN_HALT_COST_UNITS,
                YieldOutcome::Exited => 0,
            };
            self.fg_turns = self.fg_turns.wrapping_add(1);
            self.charge_vcpu_work(slot, v, provisional_cost, contenders);
            self.workers[ap_idx].pending_slice = Some(PendingSlice {
                key,
                start_tsc,
                started_contended,
                draining_at_yield,
                outcome,
                provisional_cost,
                contenders_at_yield: contenders,
            });
        }
        match outcome {
            YieldOutcome::Preempted => {
                if let Some(vm) = self.vm_mut(slot) {
                    let vc = &mut vm.vcpus[v];
                    vc.state = VcpuRunState::Runnable;
                    vc.wake_pending = false;
                    vc.boosted = false;
                }
                if !frozen {
                    self.runq.push_back(key);
                }
                self.preemptions = self.preemptions.saturating_add(1);
                if !frozen && draining_at_yield {
                    self.wake_sleeping_worker(u8::MAX, true)
                } else {
                    None
                }
            }
            YieldOutcome::Halted { deadline_tsc } => {
                let fg_turns = self.fg_turns;
                let wake_pending = {
                    let vm = self.vm_mut(slot).expect("active VM slot");
                    vm.vcpus[v].halted_at_turn = fg_turns;
                    vm.vcpus[v].wake_pending
                };
                if !frozen && wake_pending {
                    // Concurrent wakeup raced with halt transition: keep runnable so zero wakeups are lost!
                    self.promote_halted_to_runnable(slot, v);
                    if draining_at_yield {
                        self.wake_sleeping_worker(u8::MAX, true)
                    } else {
                        None
                    }
                } else {
                    if let Some(vm) = self.vm_mut(slot) {
                        let vc = &mut vm.vcpus[v];
                        vc.boosted = false;
                        vc.state = VcpuRunState::Halted { deadline_tsc };
                    }
                    self.note_deadline(deadline_tsc);
                    None
                }
            }
            YieldOutcome::Exited => {
                if let Some(vm) = self.vm_mut(slot) {
                    let vc = &mut vm.vcpus[v];
                    vc.state = VcpuRunState::Exited;
                    vc.wake_pending = false;
                    vc.boosted = false;
                }
                None
            }
        }
    }

    /// Returns the APIC ID of an idle worker that must wake up now. More vCPUs wait in the queue, for
    /// example after several timers in one [`Self::pick_next`] pass. Or a halted vCPU has a deadline
    /// before each alarm. The worker with this alarm took a vCPU or left the pool. Call this after each
    /// pick that does not end in sleep.
    pub fn worker_to_wake(&self) -> Option<u32> {
        if let Some(target_tier) = self.next_target_tier()
            && let Some(head) = self
                .runq
                .iter()
                .find(|k| self.vcpu_tier(**k) == target_tier)
        {
            let pref = self
                .vm(head.slot as usize)
                .map_or(u8::MAX, |vm| vm.vcpus[head.vcpu_id as usize].last_ap_idx);
            return self
                .find_sleeping_worker_idx(pref, true)
                .map(|idx| self.workers[idx].apic_id);
        }
        let deadline = self.next_deadline?;
        if self
            .first_alarm(MAX_POOL_APS)
            .is_some_and(|alarm| alarm <= deadline)
        {
            return None;
        }
        self.find_sleeping_worker_idx(u8::MAX, false)
            .map(|idx| self.workers[idx].apic_id)
    }

    fn vcpu_tier(&self, key: VcpuKey) -> u8 {
        let Some(vm) = self.vm(key.slot as usize) else {
            return 1;
        };
        if vm.background {
            2
        } else if vm.vcpus[key.vcpu_id as usize].boosted {
            0
        } else {
            1
        }
    }

    fn next_target_tier(&self) -> Option<u8> {
        let mut min_tier = u8::MAX;
        let mut has_normal = false;
        for &k in &self.runq {
            let t = self.vcpu_tier(k);
            if t == 1 {
                has_normal = true;
            }
            if t < min_tier {
                min_tier = t;
            }
        }
        if min_tier == u8::MAX {
            None
        } else if min_tier == 0 && has_normal && self.consecutive_boosts >= MAX_CONSECUTIVE_BOOSTS {
            Some(1)
        } else {
            Some(min_tier)
        }
    }

    fn select_next_runnable(&mut self, ap_idx: usize) -> Option<(u8, VcpuKey)> {
        if self.runq.is_empty() {
            return None;
        }
        let others_idle = self
            .workers
            .iter()
            .enumerate()
            .any(|(i, w)| i != ap_idx && w.is_idle());
        let mut head_idx = [None::<usize>; 3];
        let mut warm_idx = [None::<usize>; 3];
        let mut seen = [0usize; 3];
        let target_ap = ap_idx as u8;

        for (idx, &k) in self.runq.iter().enumerate() {
            let t = self.vcpu_tier(k) as usize;
            if head_idx[t].is_none() {
                head_idx[t] = Some(idx);
            }
            let tier_seen = seen[t];
            seen[t] = tier_seen + 1;
            if warm_idx[t].is_none()
                && (others_idle || tier_seen < 2)
                && self
                    .vm(k.slot as usize)
                    .is_some_and(|vm| vm.vcpus[k.vcpu_id as usize].last_ap_idx == target_ap)
            {
                warm_idx[t] = Some(idx);
            }
        }

        let min_tier = if head_idx[0].is_some() {
            0u8
        } else if head_idx[1].is_some() {
            1u8
        } else if head_idx[2].is_some() {
            2u8
        } else {
            return None;
        };
        let anti_starvation = min_tier == 0
            && head_idx[1].is_some()
            && self.consecutive_boosts >= MAX_CONSECUTIVE_BOOSTS;
        let target_tier = if anti_starvation { 1 } else { min_tier };
        let t_idx = target_tier as usize;
        let h_idx = head_idx[t_idx]?;
        let head_key = self.runq[h_idx];
        let w_idx = if anti_starvation {
            None
        } else {
            warm_idx[t_idx]
        };
        let picked_idx = match w_idx {
            Some(idx) if idx != h_idx && self.passed_over != Some(head_key) => {
                self.passed_over = Some(head_key);
                idx
            }
            _ => {
                self.passed_over = None;
                h_idx
            }
        };
        self.runq.remove(picked_idx).map(|key| (target_tier, key))
    }

    fn foreground_contender_count(&self) -> usize {
        let mut total = 0usize;
        let app_words = self.active_app_words();
        let uefi_word = UEFI_SLOT / 64;
        for word_idx in 0..ACTIVE_WORDS {
            if word_idx >= app_words && word_idx != uefi_word {
                continue;
            }
            let mut active_mask = self.vm_active_words[word_idx];
            while active_mask != 0 {
                let slot = word_idx * 64 + active_mask.trailing_zeros() as usize;
                active_mask &= active_mask - 1;
                let Some(vm) = self.vm(slot) else {
                    continue;
                };
                if vm.frozen || vm.background {
                    continue;
                }
                let count = vm.vcpu_count as usize;
                for vc in vm.vcpus.iter().take(count) {
                    if matches!(
                        vc.state,
                        VcpuRunState::Runnable | VcpuRunState::Running { .. }
                    ) {
                        total += 1;
                    }
                }
            }
        }
        total
    }

    fn charge_vcpu_work(&mut self, slot: usize, v: usize, work_units: i64, contenders: usize) {
        if work_units <= 0 {
            return;
        }
        let share = (work_units as u64) / (contenders.max(1) as u64);
        self.fair_vtime = self.fair_vtime.saturating_add(share);
        let min_vr = self.fair_vtime.saturating_sub(MAX_WAKE_LAG as u64);
        let max_vr = self.fair_vtime.saturating_add(MAX_WAKE_LAG as u64);
        if let Some(vm) = self.vm_mut(slot) {
            let vc = &mut vm.vcpus[v];
            vc.vruntime = vc.vruntime.saturating_add(work_units as u64);
            vc.vruntime = vc.vruntime.clamp(min_vr, max_vr);
        }
    }

    fn halt_cost_units(&self, dt: u64) -> i64 {
        if self.ref_slice_tsc == 0 {
            return MIN_HALT_COST_UNITS;
        }
        let scaled =
            (dt as u128).saturating_mul(SLICE_UNITS as u128) / (self.ref_slice_tsc as u128);
        scaled.clamp(MIN_HALT_COST_UNITS as u128, SLICE_UNITS as u128) as i64
    }

    fn settle_pending_slice(&mut self, ps: PendingSlice, now_tsc: u64) {
        let dt = now_tsc.saturating_sub(ps.start_tsc);
        match ps.outcome {
            YieldOutcome::Preempted => {
                if ps.started_contended && !ps.draining_at_yield && dt > 0 {
                    self.ref_slice_tsc = if self.ref_slice_tsc == 0 {
                        dt
                    } else if dt < self.ref_slice_tsc {
                        (self.ref_slice_tsc * 3 + dt) / 4
                    } else if dt <= self.ref_slice_tsc.saturating_mul(2) {
                        (self.ref_slice_tsc * 7 + dt) / 8
                    } else {
                        self.ref_slice_tsc
                    };
                }
            }
            YieldOutcome::Halted { .. } => {
                let slot = ps.key.slot as usize;
                let v = ps.key.vcpu_id as usize;
                let Some(vm) = self.vm(slot) else {
                    return;
                };
                if !vm.active
                    || vm.background
                    || matches!(
                        vm.vcpus[v].state,
                        VcpuRunState::Empty | VcpuRunState::Exited
                    )
                {
                    return;
                }
                let actual_cost = self.halt_cost_units(dt);
                let delta = actual_cost.saturating_sub(ps.provisional_cost);
                if delta > 0 {
                    self.charge_vcpu_work(slot, v, delta, ps.contenders_at_yield);
                }
            }
            YieldOutcome::Exited => {}
        }
    }

    fn promote_halted_to_runnable(&mut self, slot: usize, vcpu_id: usize) {
        let fair = self.fair_vtime;
        let fg_turns = self.fg_turns;
        let Some(vm) = self.vm_mut(slot) else {
            return;
        };
        let bg = vm.background;
        let vc = &mut vm.vcpus[vcpu_id];
        if !bg {
            let turns_slept = fg_turns.saturating_sub(vc.halted_at_turn);
            if turns_slept > 0 {
                let add = turns_slept.min(MAX_BOOST_TOKENS as u64) as u8;
                vc.boost_tokens = vc.boost_tokens.saturating_add(add).min(MAX_BOOST_TOKENS);
            }
            let min_vr = fair.saturating_sub(MAX_WAKE_LAG as u64);
            if vc.vruntime < min_vr {
                vc.vruntime = min_vr;
            }
            let lag = (fair as i64).saturating_sub(vc.vruntime as i64);
            if vc.boost_tokens > 0 && lag >= WAKE_GRACE_LAG {
                vc.boost_tokens -= 1;
                vc.boosted = true;
            } else {
                vc.boosted = false;
            }
        } else {
            vc.boosted = false;
        }
        vc.state = VcpuRunState::Runnable;
        vc.wake_pending = false;
        self.runq.push_back(VcpuKey::new(slot, vcpu_id));
    }

    fn notified_idle_count(&self) -> usize {
        self.workers
            .iter()
            .filter(|w| w.is_idle() && w.wake_sent)
            .count()
    }

    fn wake_idle_workers_into(&mut self, needed: usize, prefs: &[u8], wakes: &mut Vec<u32>) {
        for i in 0..needed {
            let pref = prefs.get(i).copied().unwrap_or(u8::MAX);
            let Some(idx) = self.find_sleeping_worker_idx(pref, true) else {
                break;
            };
            if self.workers[idx].wake_sent {
                break;
            }
            self.workers[idx].wake_sent = true;
            wakes.push(self.workers[idx].apic_id);
        }
    }

    fn wake_sleeping_worker(&mut self, preferred_ap: u8, prefer_unnotified: bool) -> Option<u32> {
        let idx = self.find_sleeping_worker_idx(preferred_ap, prefer_unnotified)?;
        self.workers[idx].wake_sent = true;
        Some(self.workers[idx].apic_id)
    }

    fn find_sleeping_worker_idx(&self, preferred_ap: u8, prefer_unnotified: bool) -> Option<usize> {
        let pref_idx = (preferred_ap as usize)
            .lt(&MAX_POOL_APS)
            .then_some(preferred_ap as usize);
        if prefer_unnotified {
            if let Some(idx) = pref_idx
                && self.workers[idx].is_idle()
                && !self.workers[idx].wake_sent
            {
                return Some(idx);
            }
            if let Some(idx) = self
                .workers
                .iter()
                .position(|w| w.is_idle() && !w.wake_sent && w.alarm.is_none())
            {
                return Some(idx);
            }
            if let Some(idx) = self
                .workers
                .iter()
                .position(|w| w.is_idle() && !w.wake_sent)
            {
                return Some(idx);
            }
        }
        if let Some(idx) = pref_idx
            && self.workers[idx].is_idle()
        {
            return Some(idx);
        }
        if let Some(idx) = self
            .workers
            .iter()
            .position(|w| w.is_idle() && w.alarm.is_none())
        {
            return Some(idx);
        }
        self.workers.iter().position(|w| w.is_idle())
    }
}
