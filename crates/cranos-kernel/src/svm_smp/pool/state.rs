use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::guest_memory::SLOT_CHUNK_SIZE;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    VcpuPoolStatsJsonView, write_vcpu_pool_stats_json_into,
};
use cranos_runtime::vcpu_sched::{
    CoreWaits, DEFAULT_SLICE_US, MAX_APP_SLOTS, MAX_POOL_APS, PoolScheduler, UEFI_SLOT,
};

use crate::smp::ApHandle;
use crate::sync::{CachePadded, SpinMutex};

use super::turn::PooledVmEntry;

pub(super) struct PoolInner {
    pub(super) sched: PoolScheduler,
    pub(super) workers: [Option<ApHandle>; MAX_POOL_APS],
    pub(super) worker_dma: [Option<(u64, u64)>; MAX_POOL_APS],
    pub(super) app_vms: Vec<Option<PooledVmEntry>>,
    pub(super) uefi_vm: Option<PooledVmEntry>,
    pub(super) apic_scratch: Vec<u32>,
    pub(super) drain_scratch: Vec<(usize, u32)>,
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
    pub(super) fn vm(&self, slot: usize) -> Option<&PooledVmEntry> {
        if slot == UEFI_SLOT {
            self.uefi_vm.as_ref()
        } else {
            self.app_vms.get(slot).and_then(Option::as_ref)
        }
    }

    #[inline]
    pub(super) fn vm_slot_mut(&mut self, slot: usize) -> Option<&mut Option<PooledVmEntry>> {
        if slot == UEFI_SLOT {
            Some(&mut self.uefi_vm)
        } else {
            self.app_vms.get_mut(slot)
        }
    }

    pub(super) fn ensure_vm_slot(&mut self, slot: usize) -> Option<&mut Option<PooledVmEntry>> {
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

    pub(super) fn publish_demand(&self) {
        POOL_RUNNABLE.store(self.sched.runnable_count(), Ordering::Release);
        POOL_NEXT_DEADLINE.store(
            self.sched.next_deadline().unwrap_or(u64::MAX),
            Ordering::Release,
        );
    }

    pub(super) fn publish_workers(&self) {
        let active = self.sched.active_worker_count();
        let total = self.sched.total_worker_count();
        POOL_ACTIVE_WORKERS.store(active, Ordering::Release);
        POOL_TOTAL_WORKERS.store(total, Ordering::Release);
        POOL_DRAINING_WORKERS.store(total.saturating_sub(active), Ordering::Release);
        POOL_REGISTERED_VCPUS.store(self.total_registered_vcpus(), Ordering::Release);
    }

    pub(super) fn total_registered_vcpus(&self) -> usize {
        self.app_vms
            .iter()
            .chain(core::iter::once(&self.uefi_vm))
            .filter_map(|v| v.as_ref().map(|e| e.vcpu_count))
            .sum()
    }
}

static POOL: CachePadded<SpinMutex<Option<PoolInner>>> = CachePadded::new(SpinMutex::new(None));
pub(super) static POOL_RUNNABLE: CachePadded<AtomicUsize> = CachePadded::new(AtomicUsize::new(0));
static POOL_NEXT_DEADLINE: CachePadded<AtomicU64> = CachePadded::new(AtomicU64::new(u64::MAX));
pub(super) static POOL_ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
pub(super) static POOL_TOTAL_WORKERS: AtomicUsize = AtomicUsize::new(0);
pub(super) static POOL_DRAINING_WORKERS: AtomicUsize = AtomicUsize::new(0);
pub(super) static POOL_REGISTERED_VCPUS: AtomicUsize = AtomicUsize::new(0);
pub(super) static POOL_WORKER_DRAINING: [AtomicBool; MAX_POOL_APS] =
    [const { AtomicBool::new(false) }; MAX_POOL_APS];
pub(super) static POOL_WORKER_APICS: [AtomicU32; MAX_POOL_APS] =
    [const { AtomicU32::new(u32::MAX) }; MAX_POOL_APS];
pub(super) static GUEST_TICKS: AtomicU64 = AtomicU64::new(0);
pub(super) static LOOK_TICKS: AtomicU64 = AtomicU64::new(0);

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
pub(super) fn with_pool<R>(f: impl FnOnce(&mut PoolInner) -> R) -> R {
    let mut guard = POOL.lock();
    let inner = match guard.as_mut() {
        Some(inner) => inner,
        None => init_pool_inner(&mut guard),
    };
    f(inner)
}

#[inline]
pub(in crate::svm_smp) fn needs_worker(now: u64) -> bool {
    POOL_RUNNABLE.load(Ordering::Relaxed) > 0 || now >= POOL_NEXT_DEADLINE.load(Ordering::Relaxed)
}

#[inline]
pub(in crate::svm_smp) fn needs_worker_now() -> bool {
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
pub(in crate::svm_smp) fn is_worker_draining_fast(ap_idx: usize) -> bool {
    ap_idx < MAX_POOL_APS && POOL_WORKER_DRAINING[ap_idx].load(Ordering::Acquire)
}

/// Total physical AP cores available to the shared app vCPU pool (free APs + pool workers).
pub fn shared_pool_capacity_aps() -> usize {
    let avail = crate::smp::available_dedicated_aps();
    let pool_total = POOL_TOTAL_WORKERS.load(Ordering::Acquire);
    avail.saturating_add(pool_total)
}

pub(super) fn count_ticks(total: &AtomicU64, since: u64) -> u64 {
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

pub(crate) fn core_waits_json(slot_idx: usize) -> serde_json::Value {
    let CoreWaits {
        count,
        sum_tsc,
        longest_tsc,
    } = with_pool(|inner| inner.sched.core_waits(slot_idx));
    let mhz = (crate::cpu::tsc_hz() / 1_000_000).max(1);
    serde_json::json!({ "count": count, "us": sum_tsc / mhz, "longest_us": longest_tsc / mhz })
}
