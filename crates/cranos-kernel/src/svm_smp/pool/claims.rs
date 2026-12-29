use core::sync::atomic::Ordering;

use cranos_runtime::vcpu_sched::DEFAULT_COMPUTE_POOL_FLOOR;

use super::state::{POOL_DRAINING_WORKERS, with_pool};
use super::workers::{
    ensure_pool_workers_for_demand, reap_drained_workers_inner,
    request_drain_idle_workers_nonblocking, request_drain_workers_nonblocking,
    wake_draining_workers,
};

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
