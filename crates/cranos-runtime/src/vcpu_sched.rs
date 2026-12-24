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

use crate::guest_memory::SLOTS;
use crate::mp_table::MAX_VM_VCPUS;

/// Maximum concurrent application VMs multiplexed on the shared AP vCPU pool (`APP_SLOTS = 6`).
pub const MAX_POOL_SLOTS: usize = SLOTS - 2;
/// Maximum physical AP worker threads managed by the shared pool.
pub const MAX_POOL_APS: usize = 32;
/// Default preemptive time-slice duration in microseconds when another vCPU is runnable.
pub const DEFAULT_SLICE_US: u64 = 2_000;

/// Unique identifier for one pooled guest vCPU (`slot` in `0..MAX_POOL_SLOTS`, `vcpu_id` in `0..8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VcpuKey {
    pub slot: u8,
    pub vcpu_id: u8,
}

impl VcpuKey {
    #[inline]
    pub const fn new(slot: usize, vcpu_id: usize) -> Self {
        Self {
            slot: slot as u8,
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
    pub active_workers: usize,
    pub pooled_vms: usize,
    pub runnable_vcpus: usize,
    pub preemptions: u64,
    pub wakeups: u64,
    pub migrations: u64,
    /// How often a worker found nothing to do and went to sleep.
    pub sleeps: u64,
}

#[derive(Clone, Copy, Debug)]
struct ApWorkerSlot {
    active: bool,
    apic_id: u32,
    sleeping: bool,
    /// The time at which a sleeping worker wakes up by itself.
    alarm: Option<u64>,
    draining: bool,
    current: Option<VcpuKey>,
    asid_epoch: u64,
}

impl ApWorkerSlot {
    const fn empty() -> Self {
        Self {
            active: false,
            apic_id: u32::MAX,
            sleeping: false,
            alarm: None,
            draining: false,
            current: None,
            asid_epoch: 0,
        }
    }

    /// The worker sleeps and can take a vCPU.
    const fn is_idle(&self) -> bool {
        self.active && !self.draining && self.sleeping
    }
}

#[derive(Clone, Copy, Debug)]
struct VcpuSlot {
    state: VcpuRunState,
    wake_pending: bool,
    asid: u32,
    last_ap_idx: u8,
}

impl VcpuSlot {
    const fn empty() -> Self {
        Self {
            state: VcpuRunState::Empty,
            wake_pending: false,
            asid: 1,
            last_ap_idx: u8::MAX,
        }
    }
}

/// Pure preemptive multi-VM vCPU scheduler over an elastic pool of physical AP workers.
pub struct PoolScheduler {
    workers: [ApWorkerSlot; MAX_POOL_APS],
    vcpus: [[VcpuSlot; MAX_VM_VCPUS]; MAX_POOL_SLOTS],
    vm_active: [bool; MAX_POOL_SLOTS],
    vm_active_mask: u64,
    vm_frozen: [bool; MAX_POOL_SLOTS],
    /// The processors of these guests run only when no other one waits.
    vm_background: [bool; MAX_POOL_SLOTS],
    vm_vcpu_counts: [u8; MAX_POOL_SLOTS],
    runq: VecDeque<VcpuKey>,
    /// The queue head that already waited for a vCPU with a warm cache.
    passed_over: Option<VcpuKey>,
    /// No halted vCPU has an earlier deadline. A wakeup can leave the value too early.
    next_deadline: Option<u64>,
    dedicated_demand: usize,
    max_asid: u32,
    next_asid: u32,
    asid_epoch: u64,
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
            vcpus: [[VcpuSlot::empty(); MAX_VM_VCPUS]; MAX_POOL_SLOTS],
            vm_active: [false; MAX_POOL_SLOTS],
            vm_active_mask: 0,
            vm_frozen: [false; MAX_POOL_SLOTS],
            vm_background: [false; MAX_POOL_SLOTS],
            vm_vcpu_counts: [0; MAX_POOL_SLOTS],
            runq: VecDeque::with_capacity(MAX_POOL_SLOTS * MAX_VM_VCPUS),
            passed_over: None,
            next_deadline: None,
            dedicated_demand: 0,
            max_asid,
            next_asid: if max_asid >= 2 { 2 } else { 1 },
            asid_epoch: 1,
            preemptions: 0,
            wakeups: 0,
            migrations: 0,
            sleeps: 0,
        }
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
            alarm: None,
            draining: false,
            current: None,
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

    /// Requests up to `count` non-draining workers to exit gracefully (preferring idle workers
    /// over ones currently executing a vCPU slice) and returns `(ap_idx, apic_id)` pairs to IPI.
    pub fn request_drain_workers(&mut self, count: usize) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        if count == 0 {
            return out;
        }
        for idle_only in [true, false] {
            for idx in (0..MAX_POOL_APS).rev() {
                if out.len() >= count {
                    return out;
                }
                let w = &mut self.workers[idx];
                if w.active && !w.draining && (!idle_only || w.current.is_none()) {
                    w.draining = true;
                    out.push((idx, w.apic_id));
                }
            }
        }
        out
    }

    /// Number of currently active (non-draining) pool AP workers.
    pub fn active_worker_count(&self) -> usize {
        self.workers.iter().filter(|w| w.active && !w.draining).count()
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
    /// `avail_aps`, withholding any APs currently reserved for pending dedicated reclamations.
    pub fn pool_grow_count(&self, desired_vcpus: usize, avail_aps: usize) -> usize {
        let current_workers = self.active_worker_count();
        let pool_avail = avail_aps.saturating_sub(self.dedicated_demand);
        let want_total = desired_vcpus
            .min(current_workers.saturating_add(pool_avail))
            .min(MAX_POOL_APS);
        want_total.saturating_sub(current_workers)
    }

    /// Total physical worker slots currently occupied (including draining ones).
    pub fn total_worker_count(&self) -> usize {
        self.workers.iter().filter(|w| w.active).count()
    }

    /// Number of currently registered pooled VMs.
    pub fn active_vm_count(&self) -> usize {
        self.vm_active_mask.count_ones() as usize
    }

    /// Number of vCPUs currently sitting in the runnable queue.
    #[inline]
    pub fn runnable_count(&self) -> usize {
        self.runq.len()
    }

    /// A vCPU runs or waits for a worker.
    pub fn has_work(&self) -> bool {
        !self.runq.is_empty()
            || self.vcpus.iter().flatten().any(|vcpu| matches!(vcpu.state, VcpuRunState::Running { .. }))
    }

    /// The time at which a busy worker must return for a halted vCPU. Only [`Self::pick_next`] looks
    /// at the timers. An idle worker sets its own alarm for them, so the busy ones can go on.
    pub fn next_deadline(&self) -> Option<u64> {
        if self.find_sleeping_worker(u8::MAX).is_some() { None } else { self.next_deadline }
    }

    /// The first alarm of the sleeping workers except `ap_idx`.
    fn first_alarm(&self, ap_idx: usize) -> Option<u64> {
        let others = self.workers.iter().enumerate().filter(|(i, w)| *i != ap_idx && w.is_idle());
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
        if let Some(state) = self.vm_background.get_mut(slot) {
            *state = background;
        }
    }

    /// Registers a multi-vCPU VM on `slot` (`0..MAX_POOL_SLOTS`) with explicit initial per-vCPU
    /// run states (used for snapshot restores where secondary vCPUs are already running or halted).
    /// Returns `(first_asid, sleeping_worker_apics_to_wake)`.
    pub fn register_vm_with_states(
        &mut self,
        slot: usize,
        states: &[InitialVcpuState],
    ) -> Option<(u32, Vec<u32>)> {
        let vcpu_count = states.len();
        if slot >= MAX_POOL_SLOTS
            || self.vm_active[slot]
            || !(1..=MAX_VM_VCPUS).contains(&vcpu_count)
        {
            return None;
        }
        self.vm_active[slot] = true;
        self.vm_active_mask |= 1u64 << slot;
        self.vm_frozen[slot] = false;
        self.vm_vcpu_counts[slot] = vcpu_count as u8;
        let mut first_asid = 1u32;
        let mut runnable_added = 0usize;
        for v in 0..MAX_VM_VCPUS {
            self.vcpus[slot][v] = if v < vcpu_count {
                let (asid, _) = self.alloc_asid();
                if v == 0 {
                    first_asid = asid;
                }
                let run_state = match states[v] {
                    InitialVcpuState::Runnable => {
                        runnable_added += 1;
                        self.runq.push_back(VcpuKey::new(slot, v));
                        VcpuRunState::Runnable
                    }
                    InitialVcpuState::Halted => VcpuRunState::Halted { deadline_tsc: None },
                    InitialVcpuState::WaitingSipi => VcpuRunState::WaitingSipi,
                };
                VcpuSlot {
                    state: run_state,
                    wake_pending: false,
                    asid,
                    last_ap_idx: u8::MAX,
                }
            } else {
                VcpuSlot::empty()
            };
        }
        let mut wakes = Vec::new();
        for w in &self.workers {
            if wakes.len() >= runnable_added {
                break;
            }
            if w.is_idle() {
                wakes.push(w.apic_id);
            }
        }
        Some((first_asid, wakes))
    }

    /// Freezes or unfreezes all vCPUs of `slot` for atomic BSP snapshot capture.
    /// When `frozen == true`, returns running worker APIC IDs to interrupt immediately;
    /// when `frozen == false`, re-queues all `Runnable` vCPUs and returns sleeping workers to wake.
    pub fn set_vm_frozen(&mut self, slot: usize, frozen: bool) -> Vec<u32> {
        if slot >= MAX_POOL_SLOTS || !self.vm_active[slot] {
            return Vec::new();
        }
        self.vm_frozen[slot] = frozen;
        let count = self.vm_vcpu_counts[slot] as usize;
        if frozen {
            self.runq.retain(|k| k.slot as usize != slot);
            return self.running_apics_for_vm(slot, None);
        }
        let mut runnable_added = 0usize;
        for v in 0..count {
            let vc = &mut self.vcpus[slot][v];
            if vc.state == VcpuRunState::Runnable {
                let key = VcpuKey::new(slot, v);
                if !self.runq.contains(&key) {
                    self.runq.push_back(key);
                    runnable_added += 1;
                }
            } else if let VcpuRunState::Halted { deadline_tsc } = vc.state {
                if vc.wake_pending {
                    vc.state = VcpuRunState::Runnable;
                    vc.wake_pending = false;
                    self.runq.push_back(VcpuKey::new(slot, v));
                    runnable_added += 1;
                } else {
                    // `pick_next` skips a frozen VM, so its deadlines are missing here.
                    self.note_deadline(deadline_tsc);
                }
            }
        }
        let mut wakes = Vec::new();
        for w in &self.workers {
            if wakes.len() >= runnable_added {
                break;
            }
            if w.is_idle() {
                wakes.push(w.apic_id);
            }
        }
        if wakes.is_empty() {
            // The workers went to sleep without the timers of this guest.
            wakes.extend(self.worker_to_wake());
        }
        wakes
    }

    /// Registers a multi-vCPU VM on `slot` (`0..MAX_POOL_SLOTS`), queueing vCPU 0 as `Runnable`
    /// and vCPUs `1..vcpu_count` as `WaitingSipi`. Returns `(vm_asid, optional_idle_ap_to_wake)`.
    pub fn register_vm(&mut self, slot: usize, vcpu_count: usize) -> Option<(u32, Option<u32>)> {
        if slot >= MAX_POOL_SLOTS
            || self.vm_active[slot]
            || !(1..=MAX_VM_VCPUS).contains(&vcpu_count)
        {
            return None;
        }
        self.vm_active[slot] = true;
        self.vm_active_mask |= 1u64 << slot;
        self.vm_frozen[slot] = false;
        self.vm_vcpu_counts[slot] = vcpu_count as u8;
        let mut first_asid = 1u32;
        for v in 0..MAX_VM_VCPUS {
            self.vcpus[slot][v] = if v < vcpu_count {
                // Every vCPU gets its own distinct hardware ASID so two vCPUs of the same VM
                // never share stale guest GVA->GPA TLB entries when time-sliced on one AP core.
                let (asid, _) = self.alloc_asid();
                if v == 0 {
                    first_asid = asid;
                }
                VcpuSlot {
                    state: if v == 0 {
                        VcpuRunState::Runnable
                    } else {
                        VcpuRunState::WaitingSipi
                    },
                    wake_pending: false,
                    asid,
                    last_ap_idx: u8::MAX,
                }
            } else {
                VcpuSlot::empty()
            };
        }
        self.runq.push_back(VcpuKey::new(slot, 0));
        let wake = self.find_sleeping_worker(u8::MAX);
        Some((first_asid, wake))
    }

    /// Transitions secondary vCPU `(slot, vcpu_id)` from `WaitingSipi` to `Runnable` and returns
    /// a sleeping worker's APIC ID to wake if available.
    pub fn deliver_sipi(&mut self, slot: usize, vcpu_id: usize) -> Option<u32> {
        if slot >= MAX_POOL_SLOTS || vcpu_id == 0 || vcpu_id >= self.vm_vcpu_counts[slot] as usize {
            return None;
        }
        let vc = &mut self.vcpus[slot][vcpu_id];
        if self.vm_frozen[slot] {
            if matches!(vc.state, VcpuRunState::Running { .. } | VcpuRunState::Halted { .. } | VcpuRunState::Runnable) {
                vc.wake_pending = true;
            }
            return None;
        }
        if vc.state != VcpuRunState::WaitingSipi {
            return None;
        }
        vc.state = VcpuRunState::Runnable;
        vc.wake_pending = false;
        self.runq.push_back(VcpuKey::new(slot, vcpu_id));
        self.wakeups = self.wakeups.saturating_add(1);
        self.find_sleeping_worker(u8::MAX)
    }

    /// Wakes `(slot, vcpu_id)` for an incoming IPI, Venus completion, or device IRQ.
    /// Returns the physical APIC ID to IPI (either the AP running `vcpu_id` or a sleeping pool AP).
    pub fn wake_vcpu(&mut self, slot: usize, vcpu_id: usize) -> Option<u32> {
        if slot >= MAX_POOL_SLOTS || !self.vm_active[slot] || vcpu_id >= self.vm_vcpu_counts[slot] as usize {
            return None;
        }
        let vc = &mut self.vcpus[slot][vcpu_id];
        if self.vm_frozen[slot] {
            if matches!(vc.state, VcpuRunState::Running { .. } | VcpuRunState::Halted { .. } | VcpuRunState::Runnable) {
                vc.wake_pending = true;
            }
            return None;
        }
        match vc.state {
            VcpuRunState::Running { ap_idx } => {
                vc.wake_pending = true;
                self.wakeups = self.wakeups.saturating_add(1);
                let w = &self.workers[ap_idx as usize];
                w.active.then_some(w.apic_id)
            }
            VcpuRunState::Halted { .. } => {
                let pref = vc.last_ap_idx;
                vc.state = VcpuRunState::Runnable;
                vc.wake_pending = false;
                self.runq.push_back(VcpuKey::new(slot, vcpu_id));
                self.wakeups = self.wakeups.saturating_add(1);
                self.find_sleeping_worker(pref)
            }
            VcpuRunState::Runnable => {
                let pref = vc.last_ap_idx;
                vc.wake_pending = true;
                self.find_sleeping_worker(pref)
            }
            VcpuRunState::Empty | VcpuRunState::WaitingSipi | VcpuRunState::Exited => None,
        }
    }

    /// Collects physical APIC IDs currently running vCPUs of `slot` (excluding `except_vcpu`)
    /// so NPT shootdowns / NMIs / shutdowns only interrupt active cores.
    pub fn running_apics_for_vm(&self, slot: usize, except_vcpu: Option<u8>) -> Vec<u32> {
        let mut apics = Vec::new();
        if slot >= MAX_POOL_SLOTS || !self.vm_active[slot] {
            return apics;
        }
        let count = self.vm_vcpu_counts[slot] as usize;
        for v in 0..count {
            if except_vcpu == Some(v as u8) {
                continue;
            }
            if let VcpuRunState::Running { ap_idx } = self.vcpus[slot][v].state {
                let w = &self.workers[ap_idx as usize];
                if w.active && !apics.contains(&w.apic_id) {
                    apics.push(w.apic_id);
                }
            }
        }
        apics
    }

    /// Stops all non-running vCPUs of `slot` (`WaitingSipi`/`Halted`/`Runnable` -> `Exited`),
    /// removes them from `runq`, and returns the APIC IDs of any still-`Running` vCPUs to IPI.
    pub fn stop_vm(&mut self, slot: usize) -> Vec<u32> {
        let mut running_apics = Vec::new();
        if slot >= MAX_POOL_SLOTS || !self.vm_active[slot] {
            return running_apics;
        }
        self.runq.retain(|k| k.slot as usize != slot);
        let count = self.vm_vcpu_counts[slot] as usize;
        for v in 0..count {
            let vc = &mut self.vcpus[slot][v];
            match vc.state {
                VcpuRunState::Running { ap_idx } => {
                    vc.wake_pending = true;
                    let w = &self.workers[ap_idx as usize];
                    if w.active && !running_apics.contains(&w.apic_id) {
                        running_apics.push(w.apic_id);
                    }
                }
                VcpuRunState::Empty | VcpuRunState::Exited => {}
                VcpuRunState::WaitingSipi | VcpuRunState::Runnable | VcpuRunState::Halted { .. } => {
                    vc.state = VcpuRunState::Exited;
                    vc.wake_pending = false;
                }
            }
        }
        running_apics
    }

    /// Returns `true` when zero vCPUs of `slot` remain `Running`.
    pub fn is_vm_quiesced(&self, slot: usize) -> bool {
        if slot >= MAX_POOL_SLOTS {
            return true;
        }
        let count = self.vm_vcpu_counts[slot] as usize;
        (0..count).all(|v| !matches!(self.vcpus[slot][v].state, VcpuRunState::Running { .. }))
    }

    /// Unregisters a quiesced VM slot after every AP has finished touching its state.
    pub fn unregister_vm(&mut self, slot: usize) -> bool {
        if slot >= MAX_POOL_SLOTS || !self.is_vm_quiesced(slot) {
            return false;
        }
        self.runq.retain(|k| k.slot as usize != slot);
        self.vm_active[slot] = false;
        self.vm_active_mask &= !(1u64 << slot);
        self.vm_frozen[slot] = false;
        self.vm_vcpu_counts[slot] = 0;
        self.vcpus[slot].fill(VcpuSlot::empty());
        true
    }

    /// Selects the next runnable vCPU for pool worker `ap_idx` at `now_tsc`.
    pub fn pick_next(&mut self, ap_idx: usize, now_tsc: u64) -> PickDecision {
        if ap_idx >= MAX_POOL_APS || !self.workers[ap_idx].active {
            return PickDecision::ExitWorker;
        }
        if self.workers[ap_idx].draining {
            self.workers[ap_idx].sleeping = false;
            self.workers[ap_idx].current = None;
            return PickDecision::ExitWorker;
        }

        // Promote any halted vCPU whose virtual LAPIC timer deadline has arrived or that
        // latched `wake_pending`.
        let earlier = |a: Option<u64>, b: Option<u64>| a.into_iter().chain(b).min();
        // The first deadline of all vCPUs, and of those with a warm cache on this worker.
        let (mut earliest_deadline, mut own_deadline) = (None, None);
        let mut active_mask = self.vm_active_mask;
        while active_mask != 0 {
            let slot = active_mask.trailing_zeros() as usize;
            active_mask &= active_mask - 1;
            if self.vm_frozen[slot] {
                continue;
            }
            let count = self.vm_vcpu_counts[slot] as usize;
            for v in 0..count {
                let vc = &mut self.vcpus[slot][v];
                if let VcpuRunState::Halted { deadline_tsc } = vc.state {
                    let due = vc.wake_pending || deadline_tsc.is_some_and(|d| now_tsc >= d);
                    if due {
                        vc.state = VcpuRunState::Runnable;
                        vc.wake_pending = false;
                        self.runq.push_back(VcpuKey::new(slot, v));
                    } else {
                        earliest_deadline = earlier(earliest_deadline, deadline_tsc);
                        if vc.last_ap_idx as usize == ap_idx {
                            own_deadline = earlier(own_deadline, deadline_tsc);
                        }
                    }
                }
            }
        }

        self.next_deadline = earliest_deadline;

        // Mild cache affinity: prefer an item in `runq` that last ran on `ap_idx`, without starving
        // the head item beyond 1 turn. An idle worker takes the head at once. Without one, only the
        // second item can pass the head, so each vCPU gets the same time.
        let last_ran_here =
            |k: VcpuKey| self.vcpus[k.slot as usize][k.vcpu_id as usize].last_ap_idx == ap_idx as u8;
        let first = |k: &VcpuKey| !self.vm_background[k.slot as usize];
        let head_first = self.runq.front().is_some_and(first);
        let ahead = if head_first { None } else { self.runq.iter().position(first) };
        let others_idle = self.workers.iter().enumerate().any(|(i, w)| i != ap_idx && w.is_idle());
        let reach = if others_idle { self.runq.len() } else { 2 };
        let warm = self.runq.iter().take(reach).position(|key| first(key) == head_first && last_ran_here(*key)).unwrap_or(0);
        let picked = match self.runq.front() {
            _ if ahead.is_some() => ahead.and_then(|at| self.runq.remove(at)),
            Some(&head) if warm != 0 && self.passed_over != Some(head) => {
                self.passed_over = Some(head);
                self.runq.remove(warm)
            }
            _ => {
                self.passed_over = None;
                self.runq.pop_front()
            }
        };

        if let Some(key) = picked {
            let vc = &mut self.vcpus[key.slot as usize][key.vcpu_id as usize];
            if vc.last_ap_idx != u8::MAX && vc.last_ap_idx != ap_idx as u8 {
                self.migrations = self.migrations.saturating_add(1);
            }
            vc.last_ap_idx = ap_idx as u8;
            vc.state = VcpuRunState::Running {
                ap_idx: ap_idx as u8,
            };
            vc.wake_pending = false;
            let asid = vc.asid;
            let w = &mut self.workers[ap_idx];
            w.sleeping = false;
            w.current = Some(key);
            let force_tlb_flush = w.asid_epoch != self.asid_epoch || self.max_asid < 2;
            w.asid_epoch = self.asid_epoch;
            PickDecision::Run {
                key,
                asid,
                force_tlb_flush,
            }
        } else {
            // One alarm is enough for the first deadline. Each other worker sleeps until the first
            // deadline of its own vCPUs, so they continue with a warm cache.
            let covered = self
                .first_alarm(ap_idx)
                .is_some_and(|alarm| earliest_deadline.is_none_or(|deadline| alarm <= deadline));
            let alarm = if covered { own_deadline } else { earliest_deadline };
            self.sleeps = self.sleeps.saturating_add(1);
            let w = &mut self.workers[ap_idx];
            w.sleeping = true;
            w.alarm = alarm;
            w.current = None;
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
        self.workers[ap_idx].current = None;
        let vc = &mut self.vcpus[key.slot as usize][key.vcpu_id as usize];
        if vc.state
            != (VcpuRunState::Running {
                ap_idx: ap_idx as u8,
            })
        {
            return None;
        }
        let frozen = self.vm_frozen[key.slot as usize];
        match outcome {
            YieldOutcome::Preempted => {
                vc.state = VcpuRunState::Runnable;
                vc.wake_pending = false;
                if !frozen {
                    self.runq.push_back(key);
                }
                self.preemptions = self.preemptions.saturating_add(1);
                if !frozen && self.workers[ap_idx].draining {
                    self.find_sleeping_worker(u8::MAX)
                } else {
                    None
                }
            }
            YieldOutcome::Halted { deadline_tsc } => {
                if !frozen && vc.wake_pending {
                    // Concurrent wakeup raced with halt transition: keep runnable so zero wakeups are lost!
                    vc.state = VcpuRunState::Runnable;
                    vc.wake_pending = false;
                    self.runq.push_back(key);
                    if self.workers[ap_idx].draining {
                        self.find_sleeping_worker(u8::MAX)
                    } else {
                        None
                    }
                } else {
                    vc.state = VcpuRunState::Halted { deadline_tsc };
                    self.note_deadline(deadline_tsc);
                    None
                }
            }
            YieldOutcome::Exited => {
                vc.state = VcpuRunState::Exited;
                vc.wake_pending = false;
                None
            }
        }
    }

    /// Returns the APIC ID of an idle worker that must wake up now. More vCPUs wait in the queue, for
    /// example after several timers in one [`Self::pick_next`] pass. Or a halted vCPU has a deadline
    /// before each alarm. The worker with this alarm took a vCPU or left the pool. Call this after each
    /// pick that does not end in sleep.
    pub fn worker_to_wake(&self) -> Option<u32> {
        let last_ap = |key: &VcpuKey| self.vcpus[key.slot as usize][key.vcpu_id as usize].last_ap_idx;
        if let Some(head) = self.runq.front() {
            return self.find_sleeping_worker(last_ap(head));
        }
        let deadline = self.next_deadline?;
        if self.first_alarm(MAX_POOL_APS).is_some_and(|alarm| alarm <= deadline) {
            return None;
        }
        self.find_sleeping_worker(u8::MAX)
    }

    fn find_sleeping_worker(&self, preferred_ap: u8) -> Option<u32> {
        if (preferred_ap as usize) < MAX_POOL_APS {
            let w = &self.workers[preferred_ap as usize];
            if w.is_idle() {
                return Some(w.apic_id);
            }
        }
        self.workers
            .iter()
            .find(|w| w.is_idle())
            .map(|w| w.apic_id)
    }
}
