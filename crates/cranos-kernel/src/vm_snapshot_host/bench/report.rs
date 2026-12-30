use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::guest_memory::SLOTS;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    CowBenchCloneView, CowBenchParallelView, CowBenchSummaryView,
    write_cow_snapshot_bench_json_into,
};
use cranos_runtime::npt_plan::PAGE_2M;

use crate::mem;
use crate::svm::{get_or_alloc_pages, require_svm_caps};
use crate::vm_snapshot_host::bench_parallel::verify_parallel_cow_races;
use crate::vm_snapshot_host::cache::{delete_snapshot, insert_snapshot};

use super::clone_run::{CloneRunCtx, CloneRunReport, run_clone};
use super::fixture::{ACTIVE_CHUNKS, capture_bench_snapshot};

static BENCH_BUSY: AtomicBool = AtomicBool::new(false);

/// Runs a live bare-metal AMD SVM hardware Copy-on-Write VM snapshot proof:
/// 1. Populates a 64 MiB sparse guest (16 chunks = 32 MiB active) with a 32-bit flat guest
///    program + deterministic pattern across 7,680 4 KiB pages.
/// 2. Captures a SHA-256-verified `CRANSNP1` [`crate::vm_snapshot_host::LiveVmSnapshot`] (32 MiB immutable frames).
/// 3. Forks **3 isolated CoW clones** (`CRANSNP1` decode + read-only 2 MiB NPT leaves):
///    - Clone 1 writes `0xCAFE_BABE` into Chunk 2 (`0x0040_0000`) -> 1 hardware CoW NPF.
///    - Clone 2 writes `0xDEAD_BEEF` into Chunk 3 (`0x0060_0000`) -> 1 hardware CoW NPF,
///      must NOT observe Clone 1's write.
///    - Clone 3 reads all 30 MiB with ZERO writes -> 0 CoW NPFs, 0 private frames allocated,
///      exact original checksum across all 7,680 pages.
/// 4. Drops all 3 clones and verifies every private CoW frame is returned to `FramePool`.
pub fn run_cow_snapshot_hardware_bench(keep_snapshot: bool) -> Result<String, String> {
    if BENCH_BUSY.swap(true, Ordering::AcqRel) {
        return Err(String::from("VM snapshot benchmark already running"));
    }
    struct BusyReset;
    impl Drop for BusyReset {
        fn drop(&mut self) {
            BENCH_BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = BusyReset;

    let caps = require_svm_caps()?;
    let pages = get_or_alloc_pages(SLOTS)?;
    let tsc_hz = crate::cpu::tsc_hz().max(1);

    // Remove any stale benchmark snapshot first so `sparse_before` is clean.
    let _ = delete_snapshot("bench-cow-32m");
    let sparse_before = mem::sparse_guest_ram_bytes();

    let (snap, capture_us) = capture_bench_snapshot(tsc_hz)?;
    let ctx = CloneRunCtx {
        snap: &snap,
        pages,
        nasid: caps.nasid,
        flush_by_asid: caps.flush_by_asid,
        tsc_hz,
    };

    let c1 = run_clone(&ctx, 2, Some(2), 0xCAFE_BABE)?;
    let c2 = run_clone(&ctx, 3, Some(3), 0xDEAD_BEEF)?;
    let c3 = run_clone(&ctx, 4, None, 0)?;
    let parallel_cow = verify_parallel_cow_races(&snap)?;

    let sparse_with_snap = mem::sparse_guest_ram_bytes();
    let expected_snap_bytes = ACTIVE_CHUNKS * (PAGE_2M as usize);
    let snap_frames_exact = sparse_with_snap == sparse_before + expected_snap_bytes;

    let manifest_bytes = snap.manifest_bytes;
    let chunks = snap.chunk_frames.len();
    if keep_snapshot {
        insert_snapshot(snap);
    } else {
        drop(snap);
    }
    let sparse_after = mem::sparse_guest_ram_bytes();
    let cleanup_exact = if keep_snapshot {
        sparse_after == sparse_before + expected_snap_bytes
    } else {
        sparse_after == sparse_before
    };
    let all_ok = c1.ok && c2.ok && c3.ok && parallel_cow.ok && snap_frames_exact && cleanup_exact;

    let to_clone_view = |id: u8, write_chunk: Option<u32>, c: &CloneRunReport| CowBenchCloneView {
        id,
        write_chunk,
        fork_us: c.fork_us,
        run_us: c.run_us,
        exit_code: c.exit_code,
        guest_eax: c.guest_eax,
        expected_eax: c.expected_eax,
        cow_faults: c.cow_faults,
        demand_faults: c.demand_faults,
        mutated_word: c.mutated_word,
        snapshot_intact: c.snapshot_word_intact,
        ok: c.ok,
    };
    let clones = [
        to_clone_view(1, Some(2), &c1),
        to_clone_view(2, Some(3), &c2),
        to_clone_view(3, None, &c3),
    ];
    let view = CowBenchSummaryView {
        ok: all_ok,
        chunks,
        manifest_bytes,
        capture_us,
        flush_by_asid: caps.flush_by_asid,
        sparse_before_bytes: sparse_before,
        sparse_with_snap_bytes: sparse_with_snap,
        sparse_after_bytes: sparse_after,
        snap_frames_exact,
        cleanup_exact,
        parallel: CowBenchParallelView {
            workers: parallel_cow.workers,
            barrier_timeouts: parallel_cow.barrier_timeouts,
            diff_ok: parallel_cow.diff_ok,
            same_cow_wins: parallel_cow.same_cow_wins,
            same_cow_losses: parallel_cow.same_cow_losses,
            same_cow_exact_frame: parallel_cow.same_cow_exact_frame,
            span_detected: parallel_cow.span_detected,
            span_cleared: parallel_cow.span_cleared,
            span_private_kept: parallel_cow.span_private_kept,
            same_demand_wins: parallel_cow.same_demand_wins,
            same_demand_losses: parallel_cow.same_demand_losses,
            same_demand_exact_frame: parallel_cow.same_demand_exact_frame,
            cleanup_exact: parallel_cow.cleanup_exact,
            ok: parallel_cow.ok,
        },
        clones: &clones,
    };
    let mut out = String::with_capacity(1024);
    write_cow_snapshot_bench_json_into(&view, &mut out);
    Ok(out)
}
