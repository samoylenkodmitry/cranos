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

#[inline]
pub(super) fn is_worker_draining_fast(ap_idx: usize) -> bool {
    ap_idx < MAX_POOL_APS && POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire)
}

/// Total physical AP cores available to the shared app vCPU pool (free APs + active pool workers).
pub fn shared_pool_capacity_aps() -> usize {
    let avail = crate::smp::available_dedicated_aps();
    let active = POOL_ACTIVE_WORKERS.load(Ordering::Acquire);
    avail.saturating_add(active)
}

/// Returns JSON telemetry for `/vm/status`.
pub(crate) fn vcpu_pool_stats_json() -> String {
    let stats = {
        let guard = POOL.lock();
        guard
            .as_ref()
            .map_or_else(Default::default, |inner| inner.sched.stats())
    };
    format!(
        "{{\"active_workers\":{},\"pooled_vms\":{},\"runnable_vcpus\":{},\"preemptions\":{},\"wakeups\":{},\"migrations\":{}}}",
        stats.active_workers,
        stats.pooled_vms,
        stats.runnable_vcpus,
        stats.preemptions,
        stats.wakeups,
        stats.migrations,
    )
}

/// Reclaims up to `needed` AP cores from the shared pool so dedicated-AP consumers
/// (`gpu-service` or Direct-GPU containers) can reserve pinned physical cores without waiting.
pub fn reclaim_pool_aps_for_dedicated(needed: usize) {
    let avail = crate::smp::available_dedicated_aps();
    if avail >= needed {
        return;
    }
    let shortfall = needed - avail;
    // Keep at least 1 pool worker alive while any pooled VM is actively running.
    let drain_count = with_pool(|inner| {
        let active = inner.sched.active_worker_count();
        let min_keep = usize::from(inner.sched.active_vm_count() > 0);
        shortfall.min(active.saturating_sub(min_keep))
    });
    if drain_count > 0 {
        drain_workers(drain_count);
    }
}

fn ensure_pool_workers_for_demand() -> Result<usize, String> {
    let (current_workers, desired_vcpus) = with_pool(|inner| {
        (
            inner.sched.active_worker_count(),
            inner.total_registered_vcpus(),
        )
    });
    let avail = crate::smp::available_dedicated_aps();
    let want_total = desired_vcpus.min(current_workers.saturating_add(avail)).min(MAX_POOL_APS);
    if want_total <= current_workers {
        return Ok(current_workers);
    }
    let add_count = want_total - current_workers;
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
        POOL_ACTIVE_WORKERS.store(inner.sched.active_worker_count(), Ordering::Release);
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
                POOL_ACTIVE_WORKERS.store(inner.sched.active_worker_count(), Ordering::Release);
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

fn drain_workers(count: usize) {
    let draining: Vec<(usize, ApHandle, u32)> = with_pool(|inner| {
        let reqs = inner.sched.request_drain_workers(count);
        let mut out = Vec::with_capacity(reqs.len());
        for (ap_idx, apic_id) in reqs {
            POOL_WORKER_DRAINING[ap_idx].store(true, Ordering::Release);
            if let Some(handle) = inner.workers[ap_idx] {
                out.push((ap_idx, handle, apic_id));
            }
        }
        POOL_ACTIVE_WORKERS.store(inner.sched.active_worker_count(), Ordering::Release);
        inner.publish_demand();
        out
    });
    if draining.is_empty() {
        return;
    }
    for &(_, _, apic_id) in &draining {
        crate::smp::wake_ap(apic_id);
    }
    let mut spins = 0u32;
    while !draining.iter().all(|&(_, h, _)| crate::smp::is_ap_done(h)) {
        spins = spins.wrapping_add(1);
        if (spins & 0x3FFF) == 0 {
            for &(_, _, apic_id) in &draining {
                crate::smp::wake_ap(apic_id);
            }
        }
        core::hint::spin_loop();
    }
    for &(_, h, _) in &draining {
        crate::smp::release_dedicated_ap_handle(h);
    }
    with_pool(|inner| {
        for &(ap_idx, _, _) in &draining {
            POOL_WORKER_DRAINING[ap_idx].store(false, Ordering::Release);
            POOL_WORKER_APICS[ap_idx].store(u32::MAX, Ordering::Release);
            inner.workers[ap_idx] = None;
            inner.sched.remove_worker(ap_idx);
        }
        POOL_ACTIVE_WORKERS.store(inner.sched.active_worker_count(), Ordering::Release);
        inner.publish_demand();
    });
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
    let drain_excess = with_pool(|inner| {
        let _ = inner.sched.unregister_vm(slot_idx);
        inner.vms[slot_idx] = None;
        inner.publish_demand();
        let desired = inner.total_registered_vcpus().min(MAX_POOL_APS);
        inner.sched.active_worker_count().saturating_sub(desired)
    });
    if drain_excess > 0 {
        drain_workers(drain_excess);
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
                    crate::smp::enter_deep_idle_sti();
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
                    let slice_res = run_vcpu_slice(vc, shared, &mut ap, Some(ap_idx));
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
