use core::arch::asm;
use core::sync::atomic::Ordering;

use super::super::idle::wake_sleeping_ap;
use super::super::lifecycle::physical_cores;
use super::state::{DEDICATED_SLOTS, DISPATCH, DONE, MAX_WORKERS};

/// Snapshot of live physical-core availability for a `parallel_run` dispatch.
#[derive(Clone, Copy, Debug)]
pub struct ParallelWorkerSnapshot {
    pub phys_cores: usize,
    pub unreserved_cores: usize,
    pub reserved_mask: u64,
}

#[inline]
fn reserved_slot_mask(phys: usize) -> u64 {
    let mut reserved_mask = 0u64;
    for (slot, dedicated) in DEDICATED_SLOTS[..phys].iter().enumerate().skip(1) {
        if dedicated.gate.is_reserved() {
            reserved_mask |= 1u64 << slot;
        }
    }
    reserved_mask
}

/// Reads the live reserved-slot bitmask from [`DEDICATED_SLOTS`] for diagnostics.
pub fn parallel_worker_snapshot() -> ParallelWorkerSnapshot {
    let phys = physical_cores().min(MAX_WORKERS);
    let reserved_mask = reserved_slot_mask(phys);
    let all = cranos_runtime::ap_service::plan_sparse_parallel_workers(phys, phys, reserved_mask);
    ParallelWorkerSnapshot {
        phys_cores: phys,
        unreserved_cores: all.worker_count,
        reserved_mask,
    }
}

/// Runs `f(worker_id, num_workers)` across up to `max_workers` unreserved bare-metal cores
/// simultaneously using a lock-free packed `(epoch, rank)` dispatch barrier.
/// Worker 0 runs on the calling core (BSP); workers `1..num_workers` run densely across every
/// unreserved physical AP core (even when lower slots are reserved by VMs).
pub fn parallel_run<F: Fn(usize, usize) + Sync>(max_workers: usize, f: &F) {
    let phys = physical_cores().min(MAX_WORKERS);
    let reserved_mask = reserved_slot_mask(phys);
    let plan =
        cranos_runtime::ap_service::plan_sparse_parallel_workers(phys, max_workers, reserved_mask);
    let workers = plan.worker_count;
    if workers <= 1 {
        f(0, 1);
        return;
    }

    fn trampoline<F: Fn(usize, usize) + Sync>(worker_id: usize, total: usize, ctx: *const ()) {
        let func = unsafe { &*(ctx as *const F) };
        func(worker_id, total);
    }

    let next_epoch = DISPATCH.epoch.load(Ordering::Relaxed).wrapping_add(1);
    DONE.count.store(0, Ordering::Relaxed);
    DISPATCH.active_workers.store(workers, Ordering::Relaxed);
    DISPATCH
        .fn_ptr
        .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    DISPATCH
        .ctx_ptr
        .store(f as *const F as *mut (), Ordering::Relaxed);
    let mut publish = plan.ap_slot_mask;
    while publish != 0 {
        let slot = publish.trailing_zeros() as usize;
        publish &= publish - 1;
        let packed =
            cranos_runtime::ap_service::pack_slot_assignment(next_epoch, plan.slot_ranks[slot]);
        DISPATCH.slot_assignments[slot].store(packed, Ordering::Release);
    }

    // SeqCst epoch increment wakes spinning/MWAIT APs immediately; IPI wakes any CC6-parked APs.
    DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);
    let mut wake = plan.ap_slot_mask;
    while wake != 0 {
        let slot = wake.trailing_zeros() as usize;
        wake &= wake - 1;
        wake_sleeping_ap(slot);
    }

    // Execute worker 0 on BSP immediately.
    f(0, workers);

    let expected = (workers - 1) as u32;
    while DONE.count.load(Ordering::Acquire) < expected {
        core::hint::spin_loop();
    }
}

/// Keeps `asm` import live and provides a light memory pause helper.
#[inline]
pub fn cpu_relax() {
    unsafe { asm!("pause", options(nomem, nostack, preserves_flags)) };
}
