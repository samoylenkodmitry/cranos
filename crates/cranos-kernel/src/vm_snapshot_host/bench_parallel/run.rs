use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::mem;
use crate::sync::SpinMutex;
use crate::vm_snapshot_host::snapshot::LiveVmSnapshot;

use super::cow_races::{
    test_distinct_cow_chunks, test_same_cow_chunk_race, test_spanning_cow_write,
};
use super::demand_race::test_same_demand_chunk_race;
use super::harness::{ParallelCowReport, RaceHarness, SparseGuard};

pub(in super::super) fn verify_parallel_cow_races(
    snap: &LiveVmSnapshot,
) -> Result<ParallelCowReport, String> {
    let base_bytes = mem::sparse_guest_ram_bytes();
    let (npt_raw, clone_vm_id) = snap.fork_cow_npt()?;
    let guard = SparseGuard(clone_vm_id);
    let mem_table = npt_raw.mem_table();
    let cow_bm = npt_raw
        .cow_bitmap()
        .ok_or_else(|| String::from("CoW fork missing cow_bitmap"))?;
    let demand_bm = npt_raw
        .demand_bitmap()
        .ok_or_else(|| String::from("CoW fork missing demand_bitmap"))?;
    let harness = RaceHarness {
        npt: SpinMutex::new(npt_raw),
        clone_vm_id,
        base_bytes,
        mem_table,
        cow_bm,
        demand_bm,
        barrier_timeouts: AtomicU64::new(0),
    };

    let (diff_workers, diff_ok) = test_distinct_cow_chunks(&harness, snap);
    let same_cow = test_same_cow_chunk_race(&harness);
    let span = test_spanning_cow_write(&harness)?;
    let same_dem = test_same_demand_chunk_race(&harness);

    let timeouts = harness.barrier_timeouts.load(Ordering::Relaxed);
    drop(harness);
    drop(guard);
    let cleanup_exact = mem::sparse_guest_ram_bytes() == base_bytes;
    let workers = diff_workers.min(same_cow.workers).min(same_dem.workers) as usize;
    let ok = timeouts == 0
        && diff_ok
        && same_cow.exact_frame
        && span.detected
        && span.cleared
        && span.private_kept
        && same_dem.exact_frame
        && cleanup_exact;
    Ok(ParallelCowReport {
        workers,
        barrier_timeouts: timeouts,
        diff_ok,
        same_cow_wins: same_cow.wins,
        same_cow_losses: same_cow.losses,
        same_cow_exact_frame: same_cow.exact_frame,
        span_detected: span.detected,
        span_cleared: span.cleared,
        span_private_kept: span.private_kept,
        same_demand_wins: same_dem.wins,
        same_demand_losses: same_dem.losses,
        same_demand_exact_frame: same_dem.exact_frame,
        cleanup_exact,
        ok,
    })
}
