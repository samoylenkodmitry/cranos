//! Preemptive shared AP vCPU worker pool (`Phase 3C`).
//!
//! Multiplexes up to [`MAX_POOL_SLOTS`] concurrent non-IOMMU multi-vCPU Linux containers across
//! an elastic set of physical AP cores reserved on demand from [`crate::smp`], releasing 100% of
//! APs back to `parallel_run` when idle and yielding APs on demand when `gpu-service` or a
//! Direct-GPU container requests dedicated physical cores.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::vcpu_sched::{
    InitialVcpuState, MAX_POOL_APS, MAX_POOL_SLOTS, PickDecision, PoolScheduler, YieldOutcome,
};

use crate::mem;
use crate::smp::ApHandle;
use crate::svm::{
    EFER_SVME, MSR_EFER, MSR_VM_HSAVE_PA, XsaveState, probe_host_xsave_avx, rdmsr, wrmsr,
};
use crate::svm_smp::{
    ApHostContext, ApHostTimer, SmpShared, VcpuExecContext, VcpuSliceResult, run_vcpu_slice,
};
use crate::sync::SpinMutex;

struct PooledVmEntry {
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
    vcpu_count: usize,
}

unsafe impl Send for PooledVmEntry {}
unsafe impl Sync for PooledVmEntry {}

struct PoolInner {
    sched: PoolScheduler,
    nasid_synced: bool,
    workers: [Option<ApHandle>; MAX_POOL_APS],
    worker_dma: [Option<(u64, u64)>; MAX_POOL_APS],
    vms: [Option<PooledVmEntry>; MAX_POOL_SLOTS],
}

impl PoolInner {
    fn new() -> Self {
        Self {
            sched: PoolScheduler::new(64),
            nasid_synced: false,
            workers: [None; MAX_POOL_APS],
            worker_dma: [None; MAX_POOL_APS],
            vms: [const { None }; MAX_POOL_SLOTS],
        }
    }

    /// Publishes what [`needs_worker`] reads. Call it after each change of the vCPUs or the workers.
    fn publish_demand(&self) {
        POOL_RUNNABLE.store(self.sched.runnable_count(), Ordering::Release);
        POOL_NEXT_DEADLINE.store(self.sched.next_deadline().unwrap_or(u64::MAX), Ordering::Release);
    }

    fn publish_workers(&self) {
        let active = self.sched.active_worker_count();
        let total = self.sched.total_worker_count();
        POOL_ACTIVE_WORKERS.store(active, Ordering::Release);
        POOL_TOTAL_WORKERS.store(total, Ordering::Release);
        POOL_DRAINING_WORKERS.store(total.saturating_sub(active), Ordering::Release);
    }

    fn total_registered_vcpus(&self) -> usize {
        self.vms
            .iter()
            .filter_map(|v| v.as_ref().map(|e| e.vcpu_count))
            .sum()
    }
}

static POOL: SpinMutex<Option<PoolInner>> = SpinMutex::new(None);
static POOL_RUNNABLE: AtomicUsize = AtomicUsize::new(0);
static POOL_NEXT_DEADLINE: AtomicU64 = AtomicU64::new(u64::MAX);
static POOL_ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static POOL_TOTAL_WORKERS: AtomicUsize = AtomicUsize::new(0);
static POOL_DRAINING_WORKERS: AtomicUsize = AtomicUsize::new(0);
static POOL_WORKER_DRAINING: [AtomicBool; MAX_POOL_APS] =
    [const { AtomicBool::new(false) }; MAX_POOL_APS];
static POOL_WORKER_APICS: [AtomicU32; MAX_POOL_APS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_POOL_APS];

fn with_pool<R>(f: impl FnOnce(&mut PoolInner) -> R) -> R {
    let mut guard = POOL.lock();
    let inner = guard.get_or_insert_with(PoolInner::new);
    if !inner.nasid_synced {
        let caps = crate::svm::probe();
        if caps.nasid >= 2 {
            inner.sched.set_nasid(caps.nasid);
        }
        inner.nasid_synced = true;
    }
    f(inner)
}

/// Returns `true` when another vCPU waits for a worker, either in the queue or with a timer that is
/// due at `now`.
#[inline]
pub(super) fn needs_worker(now: u64) -> bool {
    POOL_RUNNABLE.load(Ordering::Relaxed) > 0 || now >= POOL_NEXT_DEADLINE.load(Ordering::Relaxed)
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

/// Time that all processors of the pool spent in guests, and time that they were awake without one.
static GUEST_TICKS: AtomicU64 = AtomicU64::new(0);
static LOOK_TICKS: AtomicU64 = AtomicU64::new(0);
/// How often a processor of the pool woke up and found nothing to run.
static EMPTY_LOOKS: AtomicU64 = AtomicU64::new(0);

/// Adds the ticks since `since` to `total` and returns the time of now.
fn count_ticks(total: &AtomicU64, since: u64) -> u64 {
    let now = unsafe { core::arch::x86_64::_rdtsc() };
    total.fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    now
}

/// Returns JSON telemetry for `/vm/status`.
pub(crate) fn vcpu_pool_stats_json() -> String {
    let stats = {
        let guard = POOL.lock();
        guard
            .as_ref()
            .map_or_else(Default::default, |inner| inner.sched.stats())
    };
    let mhz = (crate::cpu::tsc_hz() / 1_000_000).max(1);
    let us = |ticks: &AtomicU64| ticks.load(Ordering::Relaxed) / mhz;
    format!(
        "{{\"active_workers\":{},\"pooled_vms\":{},\"runnable_vcpus\":{},\"preemptions\":{},\"wakeups\":{},\"migrations\":{},\"guest_us\":{},\"look_us\":{},\"empty_looks\":{}}}",
        stats.active_workers,
        stats.pooled_vms,
        stats.runnable_vcpus,
        stats.preemptions,
        stats.wakeups,
        stats.migrations,
        us(&GUEST_TICKS),
        us(&LOOK_TICKS),
        EMPTY_LOOKS.load(Ordering::Relaxed),
    )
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
        let need_regrow = with_pool(|inner| {
            inner.sched.release_dedicated_demand(self.reserved);
            inner.total_registered_vcpus() > inner.sched.active_worker_count()
        });
        self.reserved = 0;
        if need_regrow {
            let _ = ensure_pool_workers_for_demand();
        }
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
    let deadline_ns = crate::cpu::now_nanos().saturating_add(2_000_000_000);
    let mut last_ipi_ns = crate::cpu::now_nanos();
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

/// Takes free cores for the waiting programs.
pub(crate) fn ensure_pool_workers_for_demand() -> Result<usize, String> {
    let _ = reap_drained_workers_inner(false);
    let avail = crate::smp::available_dedicated_aps();
    let (current_workers, add_count) = with_pool(|inner| {
        let current = inner.sched.active_worker_count();
        let add = inner.sched.pool_grow_count(inner.total_registered_vcpus(), avail);
        (current, add)
    });
    if add_count == 0 {
        return Ok(current_workers);
    }
    let mut new_handles: Vec<ApHandle> = Vec::with_capacity(add_count);
    for _ in 0..add_count {
        if let Some(h) = crate::smp::alloc_dedicated_ap() {
            new_handles.push(h);
        } else {
            break;
        }
    }
    if new_handles.is_empty() {
        return Ok(current_workers);
    }

    let mut dispatch: Vec<(ApHandle, extern "C" fn(*mut ()), *mut ())> =
        Vec::with_capacity(new_handles.len());
    let res: Result<(), String> = with_pool(|inner| {
        for handle in &new_handles {
            let Some(ap_idx) = inner.sched.add_worker(handle.apic_id) else {
                break;
            };
            if inner.worker_dma[ap_idx].is_none() {
                let hsave_pa = mem::alloc_dma_zeroed(4096, 4096)
                    .ok_or_else(|| String::from("pool worker HSAVE page allocation failed"))?;
                let host_vmcb_pa = mem::alloc_dma_zeroed(4096, 4096)
                    .ok_or_else(|| String::from("pool worker host VMCB page allocation failed"))?;
                inner.worker_dma[ap_idx] = Some((hsave_pa, host_vmcb_pa));
            }
            inner.workers[ap_idx] = Some(*handle);
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(handle.apic_id, Ordering::Release);
            dispatch.push((*handle, pool_ap_entry, ap_idx as *mut ()));
        }
        inner.publish_workers();
        inner.publish_demand();
        Ok(())
    });

    if let Err(err) = res {
        for h in new_handles {
            if !dispatch.iter().any(|(d, _, _)| d.slot == h.slot) {
                crate::smp::cancel_unstarted_ap(h);
            }
        }
        // Any handles already added to `dispatch` must be started or cancelled cleanly.
        if !dispatch.is_empty() {
            with_pool(|inner| {
                for (h, _, idx_ptr) in &dispatch {
                    let ap_idx = *idx_ptr as usize;
                    inner.sched.remove_worker(ap_idx);
                    inner.workers[ap_idx] = None;
                    POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
                    crate::smp::cancel_unstarted_ap(*h);
                }
                inner.publish_workers();
                inner.publish_demand();
            });
        }
        return Err(err);
    }

    for h in &new_handles {
        if !dispatch.iter().any(|(d, _, _)| d.slot == h.slot) {
            crate::smp::cancel_unstarted_ap(*h);
        }
    }
    if !dispatch.is_empty() {
        unsafe { crate::smp::start_dedicated_aps(&dispatch) };
    }
    Ok(POOL_ACTIVE_WORKERS.load(Ordering::Acquire))
}

/// Non-blockingly reaps any draining pool AP workers whose physical thread has finished exiting.
///
/// If a new VM attached while excess workers were draining, immediately scales back up once
/// their handles are returned to [`crate::smp`].
pub(super) fn reap_drained_workers() -> usize {
    reap_drained_workers_inner(true)
}

fn reap_drained_workers_inner(allow_regrow: bool) -> usize {
    if POOL_DRAINING_WORKERS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let finished: Vec<(usize, ApHandle)> = with_pool(|inner| {
        let mut out = Vec::new();
        for ap_idx in 0..MAX_POOL_APS {
            if POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire)
                && let Some(handle) = inner.workers[ap_idx]
                && crate::smp::is_ap_done(handle)
            {
                out.push((ap_idx, handle));
            }
        }
        out
    });
    if finished.is_empty() {
        return 0;
    }
    for &(_, h) in &finished {
        crate::smp::release_dedicated_ap_handle(h);
    }
    let need_regrow = with_pool(|inner| {
        for &(ap_idx, _) in &finished {
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
            inner.workers[ap_idx] = None;
            inner.sched.remove_worker(ap_idx);
        }
        inner.publish_workers();
        inner.publish_demand();
        allow_regrow && inner.total_registered_vcpus() > inner.sched.active_worker_count()
    });
    if need_regrow {
        let _ = ensure_pool_workers_for_demand();
    }
    finished.len()
}

/// Marks `count` excess workers draining (preferring idle workers), IPIs them, and reaps any
/// that exit immediately without blocking BSP on another live VM's in-flight AP I/O slice.
fn request_drain_workers_nonblocking(count: usize) {
    let wake_apics: Vec<u32> = with_pool(|inner| {
        let reqs = inner.sched.request_drain_workers(count);
        let mut apics = Vec::with_capacity(reqs.len());
        for (ap_idx, apic_id) in reqs {
            POOL_WORKER_DRAINING[ap_idx].store(true, Ordering::Release);
            apics.push(apic_id);
        }
        inner.publish_workers();
        inner.publish_demand();
        apics
    });
    for apic_id in wake_apics {
        crate::smp::wake_ap(apic_id);
    }
    let _ = reap_drained_workers_inner(false);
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

/// Waits synchronously for all draining workers to exit when ZERO pooled VMs remain active
/// (`active_vm_count() == 0`), so 100% of physical APs return to `parallel_run` immediately.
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

/// Attaches a pooled multi-vCPU VM to `slot_idx`, growing the shared AP worker pool elastically
/// to meet demand and queueing vCPU 0 to run immediately.
pub(super) fn attach_pooled_vm(
    slot_idx: usize,
    vcpu_count: usize,
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
) -> Result<(), String> {
    let mut states = Vec::with_capacity(vcpu_count);
    for i in 0..vcpu_count {
        states.push(if i == 0 {
            InitialVcpuState::Runnable
        } else {
            InitialVcpuState::WaitingSipi
        });
    }
    attach_pooled_vm_with_states(slot_idx, &states, shared, vcpus)
}

/// Attaches a pooled multi-vCPU VM with explicit per-vCPU initial scheduling states (used for
/// restoring multi-vCPU `CRANSNP2`/`v3` snapshots where secondary vCPUs are already running/halted).
pub(super) fn attach_pooled_vm_with_states(
    slot_idx: usize,
    vcpu_states: &[InitialVcpuState],
    shared: *const SmpShared<'static>,
    vcpus: *const [UnsafeCell<VcpuExecContext>],
) -> Result<(), String> {
    if slot_idx >= MAX_POOL_SLOTS {
        return Err(String::from("invalid pooled SMP app slot"));
    }
    let vcpu_count = vcpu_states.len();
    let wake_apics = with_pool(|inner| {
        if inner.vms[slot_idx].is_some() {
            return Err(String::from("pooled SMP app slot already registered"));
        }
        inner.vms[slot_idx] = Some(PooledVmEntry {
            shared,
            vcpus,
            vcpu_count,
        });
        let Some((_asid, wakes)) = inner.sched.register_vm_with_states(slot_idx, vcpu_states) else {
            inner.vms[slot_idx] = None;
            return Err(String::from("failed to register VM in vCPU pool scheduler"));
        };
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
    for apic_id in wake_apics {
        crate::smp::wake_ap(apic_id);
    }
    Ok(())
}

/// Freezes pooled VM `slot_idx` and spins briefly until zero AP workers are executing its vCPUs
/// so BSP can atomically snapshot every vCPU, NPT, and VirtIO device with zero concurrency.
/// `pump_bsp` services any in-flight `ApBlkChannel` / `BspVmProxy` calls so blocked APs finish
/// immediately and never deadlock against the freeze barrier.
pub(super) fn freeze_pooled_vm(slot_idx: usize, mut pump_bsp: impl FnMut()) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let running_apics = with_pool(|inner| {
        let apics = inner.sched.set_vm_frozen(slot_idx, true);
        inner.publish_demand();
        apics
    });
    for apic_id in running_apics {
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
            let apics = with_pool(|inner| inner.sched.running_apics_for_vm(slot_idx, None));
            for apic_id in apics {
                crate::smp::wake_ap(apic_id);
            }
        }
        core::hint::spin_loop();
    }
}

/// Like [`freeze_pooled_vm`] without a wait, or the opposite.
pub(super) fn set_still(slot_idx: usize, still: bool) {
    let apics = with_pool(|inner| {
        let apics = inner.sched.set_vm_frozen(slot_idx, still);
        inner.publish_demand();
        apics
    });
    for apic_id in apics {
        crate::smp::wake_ap(apic_id);
    }
}

pub(super) fn works_now(slot_idx: usize) -> bool {
    with_pool(|inner| !inner.sched.is_vm_quiesced(slot_idx))
}

pub(super) fn set_background(slot_idx: usize, background: bool) {
    with_pool(|inner| inner.sched.set_vm_background(slot_idx, background));
}

/// Resumes a frozen pooled VM `slot_idx` after BSP finishes snapshot capture.
pub(super) fn unfreeze_pooled_vm(slot_idx: usize) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let wake_apics = with_pool(|inner| {
        let wakes = inner.sched.set_vm_frozen(slot_idx, false);
        inner.publish_demand();
        wakes
    });
    for apic_id in wake_apics {
        crate::smp::wake_ap(apic_id);
    }
}

/// Stops every vCPU of pooled VM `slot_idx`, waits until zero AP workers are touching its state,
/// unregisters the VM slot, and drains all pool APs back to `parallel_run` if no pooled VMs remain.
pub(super) fn stop_and_detach_pooled_vm(slot_idx: usize) {
    if slot_idx >= MAX_POOL_SLOTS {
        return;
    }
    let running_apics = with_pool(|inner| {
        let apics = inner.sched.stop_vm(slot_idx);
        inner.publish_demand();
        apics
    });
    for apic_id in &running_apics {
        crate::smp::wake_ap(*apic_id);
    }
    let mut spins = 0u32;
    loop {
        let quiesced = with_pool(|inner| inner.sched.is_vm_quiesced(slot_idx));
        if quiesced {
            break;
        }
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            let apics = with_pool(|inner| inner.sched.running_apics_for_vm(slot_idx, None));
            for apic_id in apics {
                crate::smp::wake_ap(apic_id);
            }
        }
        core::hint::spin_loop();
    }
    let (drain_excess, no_vms_left) = with_pool(|inner| {
        let _ = inner.sched.unregister_vm(slot_idx);
        inner.vms[slot_idx] = None;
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

/// Wakes `(slot_idx, vcpu_id)` if `slot_idx` is registered in the shared AP pool.
/// Returns `true` if the slot belongs to the pool.
pub(super) fn wake_vm_vcpu(slot_idx: usize, vcpu_id: usize) -> bool {
    let (in_pool, wake) = with_pool(|inner| {
        if slot_idx >= MAX_POOL_SLOTS || inner.vms[slot_idx].is_none() {
            return (false, None);
        }
        let w = inner.sched.wake_vcpu(slot_idx, vcpu_id);
        inner.publish_demand();
        (true, w)
    });
    if let Some(apic_id) = wake {
        crate::smp::wake_ap(apic_id);
    }
    in_pool
}

pub(super) fn wake_running_vm_vcpus(slot_idx: usize, except_vcpu: Option<u8>) {
    let apics = with_pool(|inner| inner.sched.running_apics_for_vm(slot_idx, except_vcpu));
    for apic_id in apics {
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
    };
    let tsc_hz = crate::cpu::tsc_hz();

    unsafe {
        let orig_efer = rdmsr(MSR_EFER);
        let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
        wrmsr(MSR_EFER, orig_efer | EFER_SVME);
        wrmsr(MSR_VM_HSAVE_PA, ap.hsave_pa);

        let mut awake_since = core::arch::x86_64::_rdtsc();
        loop {
            let now = core::arch::x86_64::_rdtsc();
            let (pick, extra_wake): (
                (
                    PickDecision,
                    Option<(*const SmpShared<'static>, *mut VcpuExecContext)>,
                ),
                Option<u32>,
            ) = with_pool(|inner| {
                let dec = inner.sched.pick_next(ap_idx, now);
                inner.publish_demand();
                let ptrs = match dec {
                    PickDecision::Run { key, .. } => {
                        inner.vms[key.slot as usize].as_ref().and_then(|vm| {
                            let slice = &*vm.vcpus;
                            slice
                                .get(key.vcpu_id as usize)
                                .map(|cell| (vm.shared, cell.get()))
                        })
                    }
                    PickDecision::Sleep { .. } | PickDecision::ExitWorker => None,
                };
                let extra = matches!(dec, PickDecision::Run { .. })
                    .then(|| inner.sched.sleeping_worker_for_runq())
                    .flatten();
                ((dec, ptrs), extra)
            });
            if let Some(other_apic) = extra_wake {
                crate::smp::wake_ap(other_apic);
            }

            match pick {
                (PickDecision::ExitWorker, _) => break,
                (
                    PickDecision::Sleep {
                        earliest_deadline,
                        need_1ms_poll,
                    },
                    _,
                ) => {
                    let sleep_ticks = if ap.host_ticks_per_ms > 0 {
                        let max_ms = if need_1ms_poll { 1 } else { 4 };
                        if let Some(deadline) = earliest_deadline {
                            let rem = deadline.saturating_sub(now);
                            cranos_runtime::vlapic::oneshot_host_lapic_ticks(
                                rem,
                                tsc_hz,
                                ap.host_ticks_per_ms,
                                max_ms,
                            )
                            .unwrap_or_else(|| ap.host_ticks_per_ms.saturating_mul(max_ms).max(1))
                        } else {
                            ap.host_ticks_per_ms.saturating_mul(max_ms).max(1)
                        }
                    } else {
                        0
                    };
                    if sleep_ticks > 0 {
                        crate::smp::arm_ap_oneshot_timer_ticks(sleep_ticks);
                        ap.host_timer = ApHostTimer::Oneshot {
                            deadline_tsc: earliest_deadline,
                            horizon_ms: if need_1ms_poll { 1 } else { 4 },
                            expired_possible: true,
                        };
                    }
                    count_ticks(&LOOK_TICKS, awake_since);
                    EMPTY_LOOKS.fetch_add(1, Ordering::Relaxed);
                    crate::smp::enter_deep_idle_sti();
                    awake_since = core::arch::x86_64::_rdtsc();
                }
                (
                    PickDecision::Run {
                        key,
                        asid,
                        force_tlb_flush,
                    },
                    Some((shared_ptr, vc_ptr)),
                ) => {
                    let shared = &*shared_ptr;
                    let vc = &mut *vc_ptr;
                    vc.asid = asid;
                    if force_tlb_flush {
                        vc.force_tlb_flush = true;
                    }
                    awake_since = count_ticks(&LOOK_TICKS, awake_since);
                    let slice_res = run_vcpu_slice(vc, shared, &mut ap, Some(ap_idx));
                    awake_since = count_ticks(&GUEST_TICKS, awake_since);
                    let outcome = match slice_res {
                        VcpuSliceResult::Preempted => YieldOutcome::Preempted,
                        VcpuSliceResult::Halted {
                            deadline_tsc,
                            poll_1ms,
                        } => YieldOutcome::Halted {
                            deadline_tsc,
                            poll_1ms,
                        },
                        VcpuSliceResult::Exited => YieldOutcome::Exited,
                    };
                    let (wake_other, wake_bsp_quiesced) = with_pool(|inner| {
                        let w = inner.sched.yield_vcpu(ap_idx, key, outcome);
                        inner.publish_demand();
                        let q = shared.is_snapshot_frozen()
                            && inner.sched.is_vm_quiesced(key.slot as usize);
                        (w, q)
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
