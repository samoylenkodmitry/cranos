//! Preemptive shared AP vCPU worker pool (`Phase 3C`).
//!
//! Multiplexes up to [`MAX_POOL_SLOTS`] concurrent guests across an elastic set of physical AP cores
//! reserved on demand from [`crate::smp`], releasing 100% of APs back to `parallel_run` when idle and
//! yielding APs on demand when `gpu-service` or a Direct-GPU container requests dedicated physical
//! cores. The guests are the non-IOMMU multi-vCPU Linux containers and each other [`PooledGuest`].

use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::cell::UnsafeCell;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::guest_memory::SLOT_CHUNK_SIZE;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    InlineCopyBuf, VcpuPoolStatsJsonView, with_initial_vcpu_states, write_vcpu_pool_stats_json_into,
};
use cranos_runtime::start_record::Clock;
use cranos_runtime::vcpu_sched::{
    CoreWaits, DEFAULT_COMPUTE_POOL_FLOOR, DEFAULT_SLICE_US, InitialVcpuState, MAX_APP_SLOTS,
    MAX_POOL_APS, MAX_POOL_SLOTS, PickDecision, PoolScheduler, UEFI_SLOT, YieldOutcome,
};

use crate::mem;
use crate::smp::ApHandle;
use crate::svm::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, XsaveState, probe_host_xsave_avx, rdmsr, wrmsr,
};
use crate::svm_smp::{
    ApHostContext, ApHostTimer, SmpShared, VcpuExecContext, VcpuSliceResult, run_vcpu_slice,
};
use crate::sync::{CachePadded, SpinMutex};

pub(crate) trait PooledGuest: Sync {
    fn run(&self, vcpu_id: usize, turn: &mut Turn) -> YieldOutcome;
    fn stop(&self);
}

pub(crate) struct Turn {
    pub(crate) worker: Option<usize>,
    pub(crate) apic_id: u32,
    pub(crate) hsave_pa: u64,
    pub(crate) host_vmcb_pa: u64,
    pub(crate) asid: u32,
    pub(crate) flush: bool,
    pub(crate) policy_epoch: u64,
    pub(crate) host_timer: ApHostTimer,
    pub(crate) host_ticks_per_ms: u32,
}

impl Turn {
    #[inline]
    pub(crate) fn sync_clock(&mut self) {
        crate::power::sync_current_core_policy(&mut self.policy_epoch);
    }

    #[inline]
    pub(crate) fn note_intr_exit(&mut self) {
        if let ApHostTimer::Oneshot {
            expired_possible, ..
        } = &mut self.host_timer
        {
            *expired_possible = true;
        }
    }

    #[inline]
    pub(crate) fn sync_oneshot_timer(
        &mut self,
        now_tsc: u64,
        deadline_tsc: Option<u64>,
        tsc_hz: u64,
        cap_ms: u32,
    ) {
        if self.worker.is_none() || self.host_ticks_per_ms == 0 {
            return;
        }
        let cap_ms = cap_ms.max(1);
        let same_running = |cur: ApHostTimer, want_dl: Option<u64>| {
            matches!(
                cur,
                ApHostTimer::Oneshot {
                    deadline_tsc: cur_dl,
                    horizon_ms: cur_h,
                    expired_possible: true,
                } if cur_dl == want_dl && cur_h == cap_ms
            ) && crate::smp::ap_oneshot_timer_running()
        };
        if let Some(deadline) = deadline_tsc
            && let Some(ticks) = cranos_runtime::vlapic::oneshot_host_lapic_ticks(
                deadline.saturating_sub(now_tsc),
                tsc_hz,
                self.host_ticks_per_ms,
                cap_ms,
            )
        {
            let desired = ApHostTimer::Oneshot {
                deadline_tsc: Some(deadline),
                horizon_ms: cap_ms,
                expired_possible: false,
            };
            if self.host_timer != desired {
                if !same_running(self.host_timer, Some(deadline)) {
                    crate::smp::arm_ap_oneshot_timer_ticks(ticks);
                }
                self.host_timer = desired;
            }
            return;
        }
        let desired = ApHostTimer::Oneshot {
            deadline_tsc: None,
            horizon_ms: cap_ms,
            expired_possible: false,
        };
        if self.host_timer != desired {
            if !same_running(self.host_timer, None) {
                crate::smp::arm_ap_oneshot_timer_ticks(
                    self.host_ticks_per_ms.saturating_mul(cap_ms).max(1),
                );
            }
            self.host_timer = desired;
        }
    }

    pub(crate) fn must_leave(&self, ran_ns: u64) -> bool {
        self.worker.is_some_and(|worker| {
            is_worker_draining_fast(worker)
                || ran_ns >= DEFAULT_SLICE_US * 1000 && needs_worker_now()
        })
    }
}

pub(crate) fn wanted_clock() -> Clock {
    let power = crate::power::snapshot();
    Clock {
        mhz: power.pstate_mhz,
        boost: power.boost_enabled,
        celsius: power.temp_c.unwrap_or(0),
    }
}

#[derive(Clone, Copy)]
pub(super) enum PooledVm {
    Linux {
        shared: *const SmpShared<'static>,
        vcpus: *const [UnsafeCell<VcpuExecContext>],
    },
    Other(*const dyn PooledGuest),
}

impl PooledVm {
    unsafe fn stop(self) {
        match self {
            Self::Linux { shared, .. } => unsafe { &*shared }.stop.store(true, Ordering::Release),
            Self::Other(guest) => unsafe { &*guest }.stop(),
        }
    }
}

struct PooledVmEntry {
    guest: PooledVm,
    vcpu_count: usize,
}

unsafe impl Send for PooledVmEntry {}
unsafe impl Sync for PooledVmEntry {}

const MAX_SLEEP_MS: u32 = 100;

struct PoolInner {
    sched: PoolScheduler,
    workers: [Option<ApHandle>; MAX_POOL_APS],
    worker_dma: [Option<(u64, u64)>; MAX_POOL_APS],
    app_vms: Vec<Option<PooledVmEntry>>,
    uefi_vm: Option<PooledVmEntry>,
    apic_scratch: Vec<u32>,
    drain_scratch: Vec<(usize, u32)>,
}

impl PoolInner {
    fn new() -> Self {
        Self {
            sched: PoolScheduler::new(64),
            workers: [None; MAX_POOL_APS],
            worker_dma: [None; MAX_POOL_APS],
            app_vms: Vec::new(),
            uefi_vm: None,
            apic_scratch: Vec::with_capacity(MAX_POOL_APS),
            drain_scratch: Vec::with_capacity(MAX_POOL_APS),
        }
    }

    #[inline]
    fn vm(&self, slot: usize) -> Option<&PooledVmEntry> {
        if slot == UEFI_SLOT {
            self.uefi_vm.as_ref()
        } else {
            self.app_vms.get(slot).and_then(Option::as_ref)
        }
    }

    #[inline]
    fn vm_slot_mut(&mut self, slot: usize) -> Option<&mut Option<PooledVmEntry>> {
        if slot == UEFI_SLOT {
            Some(&mut self.uefi_vm)
        } else {
            self.app_vms.get_mut(slot)
        }
    }

    fn ensure_vm_slot(&mut self, slot: usize) -> Option<&mut Option<PooledVmEntry>> {
        if slot == UEFI_SLOT {
            return Some(&mut self.uefi_vm);
        }
        if slot >= MAX_APP_SLOTS {
            return None;
        }
        if slot >= self.app_vms.len() {
            let new_len = ((slot / SLOT_CHUNK_SIZE) + 1)
                .saturating_mul(SLOT_CHUNK_SIZE)
                .min(MAX_APP_SLOTS);
            self.app_vms.resize_with(new_len, || None);
        }
        self.app_vms.get_mut(slot)
    }

    fn publish_demand(&self) {
        POOL_RUNNABLE.store(self.sched.runnable_count(), Ordering::Release);
        POOL_NEXT_DEADLINE.store(
            self.sched.next_deadline().unwrap_or(u64::MAX),
            Ordering::Release,
        );
    }

    fn publish_workers(&self) {
        let active = self.sched.active_worker_count();
        let total = self.sched.total_worker_count();
        POOL_ACTIVE_WORKERS.store(active, Ordering::Release);
        POOL_TOTAL_WORKERS.store(total, Ordering::Release);
        POOL_DRAINING_WORKERS.store(total.saturating_sub(active), Ordering::Release);
        POOL_REGISTERED_VCPUS.store(self.total_registered_vcpus(), Ordering::Release);
    }

    fn total_registered_vcpus(&self) -> usize {
        self.app_vms
            .iter()
            .chain(core::iter::once(&self.uefi_vm))
            .filter_map(|v| v.as_ref().map(|e| e.vcpu_count))
            .sum()
    }
}

static POOL: CachePadded<SpinMutex<Option<PoolInner>>> = CachePadded::new(SpinMutex::new(None));
static POOL_RUNNABLE: CachePadded<AtomicUsize> = CachePadded::new(AtomicUsize::new(0));
static POOL_NEXT_DEADLINE: CachePadded<AtomicU64> = CachePadded::new(AtomicU64::new(u64::MAX));
static POOL_ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static POOL_TOTAL_WORKERS: AtomicUsize = AtomicUsize::new(0);
static POOL_DRAINING_WORKERS: AtomicUsize = AtomicUsize::new(0);
static POOL_REGISTERED_VCPUS: AtomicUsize = AtomicUsize::new(0);
static POOL_WORKER_DRAINING: [AtomicBool; MAX_POOL_APS] =
    [const { AtomicBool::new(false) }; MAX_POOL_APS];
static POOL_WORKER_APICS: [AtomicU32; MAX_POOL_APS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_POOL_APS];

#[cold]
#[inline(never)]
fn init_pool_inner(slot: &mut Option<PoolInner>) -> &mut PoolInner {
    let mut inner = PoolInner::new();
    let caps = crate::svm::probe();
    if caps.nasid >= 2 {
        inner.sched.set_nasid(caps.nasid);
    }
    let tsc_hz = crate::cpu::tsc_hz();
    // 250 ms bucket -> 250..500 ms sliding peak hysteresis window.
    let win_tsc = (tsc_hz / 4).max(1);
    inner.sched.set_demand_window_tsc(win_tsc);
    let slice_tsc = ((u128::from(tsc_hz) * u128::from(DEFAULT_SLICE_US)) / 1_000_000).max(1) as u64;
    inner.sched.set_default_slice_tsc(slice_tsc);
    slot.insert(inner)
}

#[inline]
fn with_pool<R>(f: impl FnOnce(&mut PoolInner) -> R) -> R {
    let mut guard = POOL.lock();
    let inner = match guard.as_mut() {
        Some(inner) => inner,
        None => init_pool_inner(&mut guard),
    };
    f(inner)
}

#[inline]
pub(super) fn needs_worker(now: u64) -> bool {
    POOL_RUNNABLE.load(Ordering::Relaxed) > 0 || now >= POOL_NEXT_DEADLINE.load(Ordering::Relaxed)
}

#[inline]
pub(super) fn needs_worker_now() -> bool {
    if POOL_RUNNABLE.load(Ordering::Relaxed) > 0 {
        return true;
    }
    let deadline = POOL_NEXT_DEADLINE.load(Ordering::Relaxed);
    deadline != u64::MAX && unsafe { core::arch::x86_64::_rdtsc() } >= deadline
}

/// A vCPU of a guest runs or waits for a core now. A guest that sleeps does not count.
pub fn guests_run() -> bool {
    POOL_TOTAL_WORKERS.load(Ordering::Acquire) > 0 && with_pool(|inner| inner.sched.has_work())
}

#[inline]
pub(super) fn is_worker_draining_fast(ap_idx: usize) -> bool {
    ap_idx < MAX_POOL_APS && POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire)
}

/// Total physical AP cores available to the shared app vCPU pool (free APs + pool workers).
pub fn shared_pool_capacity_aps() -> usize {
    let avail = crate::smp::available_dedicated_aps();
    let pool_total = POOL_TOTAL_WORKERS.load(Ordering::Acquire);
    avail.saturating_add(pool_total)
}

static GUEST_TICKS: AtomicU64 = AtomicU64::new(0);
static LOOK_TICKS: AtomicU64 = AtomicU64::new(0);

fn count_ticks(total: &AtomicU64, since: u64) -> u64 {
    let now = unsafe { core::arch::x86_64::_rdtsc() };
    total.fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    now
}

pub(crate) fn vcpu_pool_stats_json() -> String {
    let stats = {
        let guard = POOL.lock();
        guard
            .as_ref()
            .map_or_else(Default::default, |inner| inner.sched.stats())
    };
    let mhz = (crate::cpu::tsc_hz() / 1_000_000).max(1);
    let us = |ticks: &AtomicU64| ticks.load(Ordering::Relaxed) / mhz;
    let view = VcpuPoolStatsJsonView {
        active_workers: stats.active_workers,
        busy_workers: stats.busy_workers,
        idle_workers: stats.idle_workers,
        pooled_vms: stats.pooled_vms,
        runnable_vcpus: stats.runnable_vcpus,
        preemptions: stats.preemptions,
        wakeups: stats.wakeups,
        migrations: stats.migrations,
        guest_us: us(&GUEST_TICKS),
        look_us: us(&LOOK_TICKS),
        empty_looks: stats.sleeps,
    };
    let mut out = String::with_capacity(288);
    write_vcpu_pool_stats_json_into(&mut out, &view);
    out
}

/// RAII guard holding pending dedicated AP demand while a caller reclaims and allocates physical
/// AP cores from the shared pool.
///
/// While alive, normal pool growth and drained-worker reaping withhold up to `reserved` free APs
/// for the claimant. On drop (normal allocation completion OR async cancellation while awaiting),
/// the reservation is released and any remaining spare APs are returned to pool demand.
pub struct DedicatedApClaim {
    reserved: usize,
}

impl Drop for DedicatedApClaim {
    fn drop(&mut self) {
        if self.reserved == 0 {
            return;
        }
        let avail = crate::smp::available_dedicated_aps();
        let need_regrow = with_pool(|inner| {
            inner.sched.release_dedicated_demand(self.reserved);
            inner
                .sched
                .pool_grow_count(inner.total_registered_vcpus(), avail)
                > 0
        });
        self.reserved = 0;
        if need_regrow {
            let _ = ensure_pool_workers_for_demand();
        }
    }
}

/// Non-blocking RAII claim requesting idle excess `vcpu_pool` APs back for `smp::parallel_run`
/// during active hybrid/CPU LLM inference bursts.
///
/// Only idle (`current.is_none()`) workers above live/recent guest demand are drained, so moving
/// guest windows and `storage-service` are never preempted or starved. Dropping this guard (on
/// prompt completion, cancellation, pause, error, or session drop) releases `compute_demand` and
/// restores warm pool workers cleanly.
pub struct LlmComputePoolClaim {
    reserved: usize,
    wait_deadline_ns: u64,
    last_nudge_ns: u64,
    last_refresh_ns: u64,
}

impl LlmComputePoolClaim {
    /// Non-blockingly reaps any newly exited idle pool workers and returns `true` once either
    /// draining finished, desired free APs are available, or the short cooperative grace window
    /// (`<= 5 ms`) elapsed. Never blocks Core 0.
    pub fn is_ready_nonblocking(&mut self) -> bool {
        let _ = reap_drained_workers_inner(false);
        if self.wait_deadline_ns == 0 {
            return true;
        }
        if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0
            || crate::smp::available_dedicated_aps() >= self.reserved
        {
            self.wait_deadline_ns = 0;
            return true;
        }
        let now = crate::cpu::now_nanos();
        if now >= self.wait_deadline_ns {
            self.wait_deadline_ns = 0;
            return true;
        }
        if now.saturating_sub(self.last_nudge_ns) >= 1_000_000 {
            wake_draining_workers();
            self.last_nudge_ns = now;
        }
        false
    }

    /// Opportunistically reaps finished draining workers and reclaims any newly idle excess
    /// workers between async inference checkpoints without blocking Core 0.
    pub fn refresh_nonblocking(&mut self) {
        let _ = reap_drained_workers_inner(false);
        if self.reserved == 0 || crate::smp::available_dedicated_aps() >= self.reserved {
            return;
        }
        let now = crate::cpu::now_nanos();
        if now.saturating_sub(self.last_refresh_ns) < 50_000_000 {
            return;
        }
        self.last_refresh_ns = now;
        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let avail = crate::smp::available_dedicated_aps();
        let drain_count = with_pool(|inner| {
            let _ = inner.sched.observe_demand(now_tsc);
            inner.sched.additional_idle_drain_for_compute(
                inner.total_registered_vcpus(),
                avail,
                DEFAULT_COMPUTE_POOL_FLOOR,
            )
        });
        if drain_count > 0 {
            request_drain_idle_workers_nonblocking(drain_count);
        }
    }
}

impl Drop for LlmComputePoolClaim {
    fn drop(&mut self) {
        if self.reserved == 0 {
            return;
        }
        let avail = crate::smp::available_dedicated_aps();
        let need_regrow = with_pool(|inner| {
            inner.sched.release_compute_demand(self.reserved);
            inner
                .sched
                .pool_grow_count(inner.total_registered_vcpus(), avail)
                > 0
        });
        self.reserved = 0;
        if need_regrow {
            let _ = ensure_pool_workers_for_demand();
        }
    }
}

/// Non-blockingly reserves `desired_free_aps` parallel-compute demand and initiates idle-only
/// draining of excess `vcpu_pool` workers above live/recent guest demand.
pub fn reclaim_idle_pool_aps_nonblocking(desired_free_aps: usize) -> LlmComputePoolClaim {
    let now = crate::cpu::now_nanos();
    if desired_free_aps == 0 {
        return LlmComputePoolClaim {
            reserved: 0,
            wait_deadline_ns: 0,
            last_nudge_ns: now,
            last_refresh_ns: now,
        };
    }
    let _ = reap_drained_workers_inner(false);
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let avail = crate::smp::available_dedicated_aps();
    let drain_count = with_pool(|inner| {
        let _ = inner.sched.observe_demand(now_tsc);
        inner.sched.reserve_compute_demand(desired_free_aps);
        inner.sched.additional_idle_drain_for_compute(
            inner.total_registered_vcpus(),
            avail,
            DEFAULT_COMPUTE_POOL_FLOOR,
        )
    });
    if drain_count > 0 {
        request_drain_idle_workers_nonblocking(drain_count);
    }
    let wait_deadline_ns = if POOL_DRAINING_WORKERS.load(Ordering::Acquire) > 0
        && crate::smp::available_dedicated_aps() < desired_free_aps
    {
        now.saturating_add(5_000_000)
    } else {
        0
    };
    LlmComputePoolClaim {
        reserved: desired_free_aps,
        wait_deadline_ns,
        last_nudge_ns: now,
        last_refresh_ns: now,
    }
}

/// Reclaims up to `needed` AP cores from the shared pool so dedicated-AP consumers
/// (`gpu-service` or Direct-GPU containers) can reserve pinned physical cores without deadlocking
/// against live pooled VMs waiting on BSP block, volume, proxy, or VFS service.
///
/// Hold the returned [`DedicatedApClaim`] across the synchronous `alloc_dedicated_ap` loop so
/// interleaved pooled ticks cannot steal reclaimed APs before allocation; dropping it restores
/// unused capacity to the pool (including on async cancellation).
pub async fn reclaim_pool_aps_for_dedicated(needed: usize) -> DedicatedApClaim {
    let claim = DedicatedApClaim { reserved: needed };
    let drain_count = with_pool(|inner| {
        inner.sched.reserve_dedicated_demand(needed);
        let avail = crate::smp::available_dedicated_aps();
        inner.sched.additional_drain_for_dedicated(avail)
    });
    let _ = reap_drained_workers_inner(false);
    if crate::smp::available_dedicated_aps() >= needed {
        return claim;
    }
    if drain_count > 0 {
        request_drain_workers_nonblocking(drain_count);
    }
    let start_ns = crate::cpu::now_nanos();
    let deadline_ns = start_ns.saturating_add(2_000_000_000);
    let mut last_ipi_ns = start_ns;
    while POOL_DRAINING_WORKERS.load(Ordering::Acquire) > 0
        && crate::smp::available_dedicated_aps() < needed
    {
        crate::storage_bridge::serve_disks();
        let _ = reap_drained_workers_inner(false);
        if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0
            || crate::smp::available_dedicated_aps() >= needed
        {
            break;
        }
        let now = crate::cpu::now_nanos();
        if now >= deadline_ns {
            break;
        }
        if now.saturating_sub(last_ipi_ns) >= 1_000_000 {
            wake_draining_workers();
            last_ipi_ns = now;
        }
        // Yield to BSP so live pooled apps finish any pending block/volume/proxy I/O slices.
        cranos_runtime::checkpoint().await;
    }
    claim
}

pub(crate) fn ensure_pool_workers_for_demand() -> Result<usize, String> {
    let _ = reap_drained_workers_inner(false);
    let avail = crate::smp::available_dedicated_aps();
    let (current_workers, add_count) = with_pool(|inner| {
        let current = inner.sched.active_worker_count();
        let add = inner
            .sched
            .pool_grow_count(inner.total_registered_vcpus(), avail);
        (current, add)
    });
    if add_count == 0 {
        return Ok(current_workers);
    }
    let mut new_handles = [None::<ApHandle>; MAX_POOL_APS];
    let mut new_count = 0usize;
    let target = add_count.min(MAX_POOL_APS);
    for _ in 0..target {
        if let Some(h) = crate::smp::alloc_dedicated_ap() {
            new_handles[new_count] = Some(h);
            new_count += 1;
        } else {
            break;
        }
    }
    let Some(seed_handle) = new_handles[0] else {
        return Ok(current_workers);
    };

    let mut dispatch =
        InlineCopyBuf::<(ApHandle, extern "C" fn(*mut ()), *mut ()), MAX_POOL_APS>::new((
            seed_handle,
            pool_ap_entry as extern "C" fn(*mut ()),
            core::ptr::null_mut(),
        ));
    let res: Result<(), String> = with_pool(|inner| {
        for handle in new_handles[..new_count].iter().flatten() {
            let Some(ap_idx) = inner.sched.add_worker(handle.apic_id) else {
                break;
            };
            if inner.worker_dma[ap_idx].is_none() {
                let Some(hsave_pa) = mem::alloc_dma_zeroed(4096, 4096) else {
                    inner.sched.remove_worker(ap_idx);
                    return Err(String::from("pool worker HSAVE page allocation failed"));
                };
                let Some(host_vmcb_pa) = mem::alloc_dma_zeroed(4096, 4096) else {
                    inner.sched.remove_worker(ap_idx);
                    return Err(String::from("pool worker host VMCB page allocation failed"));
                };
                inner.worker_dma[ap_idx] = Some((hsave_pa, host_vmcb_pa));
            }
            inner.workers[ap_idx] = Some(*handle);
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(handle.apic_id, Ordering::Release);
            let _ = dispatch.try_push((*handle, pool_ap_entry, ap_idx as *mut ()));
        }
        inner.publish_workers();
        inner.publish_demand();
        Ok(())
    });

    for h in new_handles[dispatch.len()..new_count]
        .iter()
        .flatten()
        .copied()
    {
        crate::smp::cancel_unstarted_ap(h);
    }

    if let Err(err) = res {
        // Any handles already added to `dispatch` must be started or cancelled cleanly.
        if !dispatch.is_empty() {
            with_pool(|inner| {
                for &(h, _, idx_ptr) in dispatch.as_slice() {
                    let ap_idx = idx_ptr as usize;
                    inner.sched.remove_worker(ap_idx);
                    inner.workers[ap_idx] = None;
                    POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
                    crate::smp::cancel_unstarted_ap(h);
                }
                inner.publish_workers();
                inner.publish_demand();
            });
        }
        return Err(err);
    }

    if !dispatch.is_empty() {
        unsafe { crate::smp::start_dedicated_aps(dispatch.as_slice()) };
    }
    Ok(POOL_ACTIVE_WORKERS.load(Ordering::Acquire))
}

pub(crate) fn reap_drained_workers() -> usize {
    let reaped = reap_drained_workers_inner(true);
    if needs_more_workers() {
        let _ = ensure_pool_workers_for_demand();
    }
    reaped
}

#[inline]
pub(crate) fn reap_drained_workers_if_any() -> usize {
    if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    reap_drained_workers_inner(false)
}

fn needs_more_workers() -> bool {
    POOL_RUNNABLE.load(Ordering::Relaxed) > 0
        && POOL_ACTIVE_WORKERS.load(Ordering::Acquire)
            < POOL_REGISTERED_VCPUS.load(Ordering::Acquire)
}

fn reap_drained_workers_inner(allow_regrow: bool) -> usize {
    if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let (finished, finished_len) = with_pool(|inner| {
        let mut out = [None::<(usize, ApHandle)>; MAX_POOL_APS];
        let mut len = 0usize;
        for ap_idx in 0..MAX_POOL_APS {
            if POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire)
                && let Some(handle) = inner.workers[ap_idx]
                && crate::smp::is_ap_done(handle)
            {
                out[len] = Some((ap_idx, handle));
                len += 1;
            }
        }
        (out, len)
    });
    if finished_len == 0 {
        return 0;
    }
    for &(_, h) in finished[..finished_len].iter().flatten() {
        crate::smp::release_dedicated_ap_handle(h);
    }
    let avail = crate::smp::available_dedicated_aps();
    let need_regrow = with_pool(|inner| {
        for &(ap_idx, _) in finished[..finished_len].iter().flatten() {
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
            inner.workers[ap_idx] = None;
            inner.sched.remove_worker(ap_idx);
        }
        inner.publish_workers();
        inner.publish_demand();
        allow_regrow
            && inner
                .sched
                .pool_grow_count(inner.total_registered_vcpus(), avail)
                > 0
    });
    if need_regrow {
        let _ = ensure_pool_workers_for_demand();
    }
    finished_len
}

fn request_drain_workers_inner(count: usize, idle_only: bool) {
    let (wake_apics, alarm_wake) = with_pool(|inner| {
        let sched = &mut inner.sched;
        let drain_scratch = &mut inner.drain_scratch;
        if idle_only {
            sched.request_drain_idle_workers_into(count, drain_scratch);
        } else {
            sched.request_drain_workers_into(count, drain_scratch);
        }
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        for &(ap_idx, apic_id) in drain_scratch.iter() {
            POOL_WORKER_DRAINING[ap_idx].store(true, Ordering::Release);
            let _ = apics.try_push(apic_id);
        }
        inner.publish_workers();
        inner.publish_demand();
        (apics, inner.sched.worker_to_wake())
    });
    for &apic_id in wake_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    if let Some(apic_id) = alarm_wake
        && !wake_apics.as_slice().contains(&apic_id)
    {
        crate::smp::wake_ap(apic_id);
    }
    let _ = reap_drained_workers_inner(false);
}

fn request_drain_workers_nonblocking(count: usize) {
    request_drain_workers_inner(count, false);
}

fn request_drain_idle_workers_nonblocking(count: usize) {
    request_drain_workers_inner(count, true);
}

fn wake_draining_workers() {
    for ap_idx in 0..MAX_POOL_APS {
        if POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire) {
            let apic = POOL_WORKER_APICS[ap_idx].load(Ordering::Acquire);
            if apic != u32::MAX {
                crate::smp::wake_ap(apic);
            }
        }
    }
}

fn wait_and_reap_all_draining_when_empty() {
    let mut spins = 0u32;
    while POOL_DRAINING_WORKERS.load(Ordering::Acquire) > 0 {
        crate::storage_bridge::serve_disks();
        let _ = reap_drained_workers_inner(false);
        if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
            break;
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            wake_draining_workers();
        }
        core::hint::spin_loop();
    }
}

pub(crate) struct Attached<'a> {
    slot_idx: usize,
    guest: PhantomData<&'a dyn PooledGuest>,
}

impl Drop for Attached<'_> {
    fn drop(&mut self) {
        stop_and_detach_pooled_vm(self.slot_idx);
    }
}

impl<'a> Attached<'a> {
    pub(crate) fn new(
        slot_idx: usize,
        states: &[InitialVcpuState],
        guest: &'a dyn PooledGuest,
    ) -> Result<Self, String> {
        // SAFETY: only the lifetime changes. The drop ends each use of the pointer.
        let pointer = unsafe {
            core::mem::transmute::<*const (dyn PooledGuest + 'a), *const (dyn PooledGuest + 'static)>(
                guest,
            )
        };
        attach_guest(slot_idx, states, PooledVm::Other(pointer))?;
        Ok(Self {
            slot_idx,
            guest: PhantomData,
        })
    }

    pub(crate) fn set_background(&self, background: bool) {
        set_background(self.slot_idx, background);
    }
}

pub(super) fn attach_pooled_vm(
    slot_idx: usize,
    vcpu_count: usize,
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
) -> Result<(), String> {
    with_initial_vcpu_states(vcpu_count, |states| {
        attach_pooled_vm_with_states(slot_idx, states, shared, vcpus)
    })
}

pub(super) fn attach_pooled_vm_with_states(
    slot_idx: usize,
    vcpu_states: &[InitialVcpuState],
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
) -> Result<(), String> {
    attach_guest(slot_idx, vcpu_states, PooledVm::Linux { shared, vcpus })
}

fn attach_guest(
    slot_idx: usize,
    vcpu_states: &[InitialVcpuState],
    guest: PooledVm,
) -> Result<(), String> {
    if slot_idx >= MAX_POOL_SLOTS {
        return Err(String::from("invalid pooled SMP app slot"));
    }
    let vcpu_count = vcpu_states.len();
    let wake_apics = with_pool(|inner| {
        if inner.vm(slot_idx).is_some() {
            return Err(String::from("pooled SMP app slot already registered"));
        }
        let Some(entry_slot) = inner.ensure_vm_slot(slot_idx) else {
            return Err(String::from("invalid pooled SMP app slot"));
        };
        *entry_slot = Some(PooledVmEntry { guest, vcpu_count });
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        let Some(_asid) = sched.register_vm_with_states_into(slot_idx, vcpu_states, scratch) else {
            if let Some(entry_slot) = inner.vm_slot_mut(slot_idx) {
                *entry_slot = None;
            }
            return Err(String::from("failed to register VM in vCPU pool scheduler"));
        };
        let mut wakes = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        wakes.extend_from_slice_capped(scratch);
        inner.publish_workers();
        inner.publish_demand();
        Ok(wakes)
    })?;

    if let Err(err) = ensure_pool_workers_for_demand() {
        stop_and_detach_pooled_vm(slot_idx);
        return Err(err);
    }
    if POOL_ACTIVE_WORKERS.load(Ordering::Acquire) == 0 {
        stop_and_detach_pooled_vm(slot_idx);
        return Err(String::from("no AP cores available for shared vCPU pool"));
    }
    for &apic_id in wake_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    Ok(())
}

pub(super) fn freeze_pooled_vm(slot_idx: usize, mut pump_bsp: impl FnMut()) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let running_apics = with_pool(|inner| {
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        sched.set_vm_frozen_into(slot_idx, true, scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(scratch);
        inner.publish_demand();
        apics
    });
    for &apic_id in running_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    let mut spins = 0u32;
    loop {
        pump_bsp();
        if with_pool(|inner| inner.sched.is_vm_quiesced(slot_idx)) {
            break;
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            wake_running_vm_vcpus(slot_idx, None);
        }
        core::hint::spin_loop();
    }
}

pub(super) fn set_still(slot_idx: usize, still: bool) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let apics = with_pool(|inner| {
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        sched.set_vm_frozen_into(slot_idx, still, scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(scratch);
        inner.publish_demand();
        apics
    });
    for &apic_id in apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
}

pub(super) fn works_now(slot_idx: usize) -> bool {
    if slot_idx >= MAX_POOL_SLOTS || POOL_TOTAL_WORKERS.load(Ordering::Acquire) == 0 {
        return false;
    }
    with_pool(|inner| !inner.sched.is_vm_quiesced(slot_idx))
}

pub(super) fn set_background(slot_idx: usize, background: bool) {
    with_pool(|inner| inner.sched.set_vm_background(slot_idx, background));
}

pub(super) fn unfreeze_pooled_vm(slot_idx: usize) {
    set_still(slot_idx, false);
}

pub(super) fn stop_and_detach_pooled_vm(slot_idx: usize) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let guest = with_pool(|inner| inner.vm(slot_idx).map(|vm| vm.guest));
    if let Some(guest) = guest {
        // SAFETY: the owner of the guest keeps it until this function returns.
        unsafe { guest.stop() };
    }
    let running_apics = with_pool(|inner| {
        let sched = &mut inner.sched;
        let scratch = &mut inner.apic_scratch;
        sched.stop_vm_into(slot_idx, scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(scratch);
        inner.publish_demand();
        apics
    });
    for &apic_id in running_apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
    let mut spins = 0u32;
    loop {
        let quiesced = with_pool(|inner| inner.sched.is_vm_quiesced(slot_idx));
        if quiesced {
            break;
        }
        if matches!(guest, Some(PooledVm::Other(_))) {
            // The core of the guest can wait for this one.
            crate::own_core::serve_calls();
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            wake_running_vm_vcpus(slot_idx, None);
        }
        core::hint::spin_loop();
    }
    let (drain_excess, no_vms_left) = with_pool(|inner| {
        let _ = inner.sched.unregister_vm(slot_idx);
        if let Some(entry_slot) = inner.vm_slot_mut(slot_idx) {
            *entry_slot = None;
        }
        inner.publish_workers();
        inner.publish_demand();
        let desired = inner.total_registered_vcpus().min(MAX_POOL_APS);
        (
            inner.sched.active_worker_count().saturating_sub(desired),
            inner.sched.active_vm_count() == 0,
        )
    });
    if drain_excess > 0 {
        request_drain_workers_nonblocking(drain_excess);
    }
    if no_vms_left {
        wait_and_reap_all_draining_when_empty();
    } else {
        let _ = reap_drained_workers_inner(false);
    }
}

pub(super) fn deliver_vm_sipi(slot_idx: usize, vcpu_id: usize) {
    let wake = with_pool(|inner| {
        let w = inner.sched.deliver_sipi(slot_idx, vcpu_id);
        inner.publish_demand();
        w
    });
    if let Some(apic_id) = wake {
        crate::smp::wake_ap(apic_id);
    }
}

pub(crate) fn wake_vm_vcpu(slot_idx: usize, vcpu_id: usize) -> bool {
    wake_with(slot_idx, vcpu_id, PoolScheduler::wake_vcpu_at)
}

pub(crate) fn wake_sleeper(slot_idx: usize, vcpu_id: usize) {
    wake_with(slot_idx, vcpu_id, PoolScheduler::wake_sleeper);
}

fn wake_with(
    slot_idx: usize,
    vcpu_id: usize,
    wake: impl FnOnce(&mut PoolScheduler, usize, usize, u64) -> Option<u32>,
) -> bool {
    if slot_idx >= MAX_POOL_SLOTS {
        return false;
    }
    let (in_pool, wake) = with_pool(|inner| {
        if inner.vm(slot_idx).is_none() {
            return (false, None);
        }
        let w = wake(&mut inner.sched, slot_idx, vcpu_id, unsafe {
            core::arch::x86_64::_rdtsc()
        });
        inner.publish_demand();
        (true, w)
    });
    if let Some(apic_id) = wake {
        crate::smp::wake_ap(apic_id);
    } else if needs_more_workers() && crate::smp::available_dedicated_aps() > 0 {
        // Only the desktop core gives a free core to the pool.
        crate::smp::wake_bsp();
    }
    in_pool
}

pub(crate) fn core_waits_json(slot_idx: usize) -> serde_json::Value {
    let CoreWaits {
        count,
        sum_tsc,
        longest_tsc,
    } = with_pool(|inner| inner.sched.core_waits(slot_idx));
    let mhz = (crate::cpu::tsc_hz() / 1_000_000).max(1);
    serde_json::json!({ "count": count, "us": sum_tsc / mhz, "longest_us": longest_tsc / mhz })
}

pub(super) fn wake_running_vm_vcpus(slot_idx: usize, except_vcpu: Option<u8>) {
    let apics = with_pool(|inner| {
        inner
            .sched
            .running_apics_for_vm_into(slot_idx, except_vcpu, &mut inner.apic_scratch);
        let mut apics = InlineCopyBuf::<u32, MAX_POOL_APS>::new(0);
        apics.extend_from_slice_capped(&inner.apic_scratch);
        apics
    });
    for &apic_id in apics.as_slice() {
        crate::smp::wake_ap(apic_id);
    }
}

extern "C" fn pool_ap_entry(ctx: *mut ()) {
    let ap_idx = ctx as usize;
    if ap_idx >= MAX_POOL_APS {
        return;
    }

    // Reload host CR3 so this AP sees UC MMIO/DMA mappings installed on BSP.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    let (host_apic_id, hsave_pa, host_vmcb_pa) = with_pool(|inner| {
        let apic = POOL_WORKER_APICS[ap_idx].load(Ordering::Acquire);
        let (hsave, host_vmcb) = inner.worker_dma[ap_idx].unwrap_or((0, 0));
        (apic, hsave, host_vmcb)
    });
    if hsave_pa == 0 || host_vmcb_pa == 0 {
        return;
    }

    unsafe {
        core::ptr::write_bytes(hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(host_vmcb_pa as *mut u8, 0, 4096);
    }

    let svm_caps = crate::svm::probe();
    let mut ap = ApHostContext {
        host_apic_id,
        hsave_pa,
        host_vmcb_pa,
        host_fx: XsaveState::reset_default(),
        host_xsave: probe_host_xsave_avx(),
        host_ticks_per_ms: crate::smp::ap_lapic_ticks_per_ms(),
        host_timer: ApHostTimer::Periodic1ms,
        last_vmcb_pa: 0,
        vmcb_clean_supported: svm_caps.vmcb_clean,
        flush_by_asid: svm_caps.flush_by_asid,
        policy_epoch: 0,
    };
    let tsc_hz = crate::cpu::tsc_hz();
    let tsc_mhz = (tsc_hz / 1_000_000).max(1);

    unsafe {
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ap.hsave_pa);

        let mut awake_since = core::arch::x86_64::_rdtsc();
        loop {
            crate::power::sync_current_core_policy(&mut ap.policy_epoch);
            let now = core::arch::x86_64::_rdtsc();
            let (pick, extra_wake): ((PickDecision, Option<PooledVm>), Option<u32>) =
                with_pool(|inner| {
                    let dec = inner.sched.pick_next(ap_idx, now);
                    inner.publish_demand();
                    let guest = match dec {
                        PickDecision::Run { key, .. } => {
                            inner.vm(key.slot as usize).map(|vm| vm.guest)
                        }
                        PickDecision::Sleep { .. } | PickDecision::ExitWorker => None,
                    };
                    let extra = match dec {
                        PickDecision::Sleep { .. } => None,
                        _ => inner.sched.worker_to_wake(),
                    };
                    ((dec, guest), extra)
                });
            if let Some(other_apic) = extra_wake {
                crate::smp::wake_ap(other_apic);
            }

            match pick {
                (PickDecision::ExitWorker, _) => break,
                (PickDecision::Sleep { alarm }, _) => {
                    let rem = alarm.map_or(u64::MAX, |alarm| alarm.saturating_sub(now));
                    if let Some(ticks) = cranos_runtime::vlapic::oneshot_host_lapic_ticks(
                        rem,
                        tsc_hz,
                        ap.host_ticks_per_ms,
                        MAX_SLEEP_MS,
                    ) {
                        crate::smp::arm_ap_oneshot_timer_ticks(ticks);
                        ap.host_timer = ApHostTimer::Oneshot {
                            deadline_tsc: alarm,
                            horizon_ms: MAX_SLEEP_MS,
                            expired_possible: true,
                        };
                    }
                    count_ticks(&LOOK_TICKS, awake_since);
                    crate::smp::enter_deep_idle_sti();
                    awake_since = core::arch::x86_64::_rdtsc();
                }
                (
                    PickDecision::Run {
                        key,
                        asid,
                        force_tlb_flush,
                    },
                    Some(guest),
                ) => {
                    awake_since = count_ticks(&LOOK_TICKS, awake_since);
                    let mut cycles = None;
                    let outcome = match guest {
                        PooledVm::Linux { shared, vcpus } => {
                            let start = &(*shared).start;
                            start.wants(wanted_clock);
                            cycles = start.cycles(crate::cpu::cycles);
                            let vc = &mut *(&*vcpus)[key.vcpu_id as usize].get();
                            vc.asid = asid;
                            if force_tlb_flush {
                                vc.force_tlb_flush = true;
                            }
                            match run_vcpu_slice(vc, &*shared, &mut ap, Some(ap_idx)) {
                                VcpuSliceResult::Preempted => YieldOutcome::Preempted,
                                VcpuSliceResult::Halted { deadline_tsc } => {
                                    YieldOutcome::Halted { deadline_tsc }
                                }
                                VcpuSliceResult::Exited => YieldOutcome::Exited,
                            }
                        }
                        PooledVm::Other(guest) => {
                            // The next Linux processor on this core must load its whole control block.
                            ap.last_vmcb_pa = 0;
                            let mut turn = Turn {
                                worker: Some(ap_idx),
                                apic_id: ap.host_apic_id,
                                hsave_pa: ap.hsave_pa,
                                host_vmcb_pa: ap.host_vmcb_pa,
                                asid,
                                flush: force_tlb_flush,
                                policy_epoch: ap.policy_epoch,
                                host_timer: ap.host_timer,
                                host_ticks_per_ms: ap.host_ticks_per_ms,
                            };
                            let outcome = (*guest).run(key.vcpu_id as usize, &mut turn);
                            ap.policy_epoch = turn.policy_epoch;
                            ap.host_timer = turn.host_timer;
                            outcome
                        }
                    };
                    let began = awake_since;
                    awake_since = count_ticks(&GUEST_TICKS, began);
                    if let PooledVm::Linux { shared, .. } = guest {
                        let ns = awake_since.saturating_sub(began).saturating_mul(1000) / tsc_mhz;
                        (*shared).start.ran(ns, crate::cpu::cycles_since(cycles));
                    }
                    let (wake_other, wake_bsp_quiesced) = with_pool(|inner| {
                        let w = inner.sched.yield_vcpu_at(ap_idx, key, outcome, awake_since);
                        inner.publish_demand();
                        let frozen = match guest {
                            PooledVm::Linux { shared, .. } => (*shared).is_snapshot_frozen(),
                            PooledVm::Other(_) => false,
                        };
                        (w, frozen && inner.sched.is_vm_quiesced(key.slot as usize))
                    });
                    if wake_bsp_quiesced {
                        crate::smp::wake_bsp();
                    }
                    if let Some(other_apic) = wake_other {
                        crate::smp::wake_ap(other_apic);
                    }
                }
                (PickDecision::Run { key, .. }, None) => {
                    with_pool(|inner| {
                        let _ = inner.sched.yield_vcpu(ap_idx, key, YieldOutcome::Exited);
                        inner.publish_demand();
                    });
                }
            }
        }

        wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
        wrmsr(MSR_EFER, orig_efer);
    }
}
