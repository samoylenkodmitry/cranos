use crate::mem;
use crate::sync::SpinMutex;
use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;

use super::snapshot::LiveVmSnapshot;

pub(super) struct ParallelCowReport {
    pub(super) workers: usize,
    pub(super) barrier_timeouts: u64,
    pub(super) diff_ok: bool,
    pub(super) same_cow_wins: u64,
    pub(super) same_cow_losses: u64,
    pub(super) same_cow_exact_frame: bool,
    pub(super) span_detected: bool,
    pub(super) span_cleared: bool,
    pub(super) span_private_kept: bool,
    pub(super) same_demand_wins: u64,
    pub(super) same_demand_losses: u64,
    pub(super) same_demand_exact_frame: bool,
    pub(super) cleanup_exact: bool,
    pub(super) ok: bool,
}

pub(super) fn verify_parallel_cow_races(
    snap: &LiveVmSnapshot,
) -> Result<ParallelCowReport, String> {
    struct SparseGuard(SparseVmId);
    impl Drop for SparseGuard {
        fn drop(&mut self) {
            let _ = mem::release_all_sparse_guest_frames(self.0);
        }
    }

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
    let npt = SpinMutex::new(npt_raw);
    let barrier_timeouts = AtomicU64::new(0);

    let wait_barrier = |arrived: &AtomicU64, target: u64| {
        arrived.fetch_add(1, Ordering::AcqRel);
        if target <= 1 {
            return;
        }
        let deadline = crate::cpu::now_nanos().saturating_add(500_000_000);
        while arrived.load(Ordering::Acquire) < target {
            if crate::cpu::now_nanos() >= deadline {
                barrier_timeouts.fetch_add(1, Ordering::Relaxed);
                return;
            }
            core::hint::spin_loop();
        }
    };

    // 1. Two writes to distinct CoW chunks (4 and 5) copied outside `npt.lock()`.
    let diff_wins = AtomicU64::new(0);
    let diff_errs = AtomicU64::new(0);
    let diff_bar = AtomicU64::new(0);
    let diff_workers = AtomicU64::new(0);
    let copy_and_commit_cow =
        |chunk_idx: usize, bar: Option<(&AtomicU64, u64)>| -> Result<bool, ()> {
            let gpa = (chunk_idx as u64) * PAGE_2M;
            let prep = (|| -> Result<u64, ()> {
                let src_hpa = npt.lock().cow_source_hpa(gpa).ok_or(())?;
                let dst_hpa = mem::alloc_sparse_guest_frame(clone_vm_id).ok_or(())?;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        src_hpa as *const u8,
                        dst_hpa as *mut u8,
                        PAGE_2M as usize,
                    );
                }
                Ok(dst_hpa)
            })();
            if let Some((b, target)) = bar {
                wait_barrier(b, target);
            }
            let dst_hpa = prep?;
            let res = npt.lock().commit_cow_frame(gpa, dst_hpa, || {});
            match res {
                Ok(true) => Ok(true),
                Ok(false) => {
                    let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                    Ok(false)
                }
                Err(_) => {
                    let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                    Err(())
                }
            }
        };
    crate::smp::parallel_run(2, &|wid, total| {
        diff_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match copy_and_commit_cow(4 + wid, Some((&diff_bar, total as u64))) {
                Ok(true) => {
                    diff_wins.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    diff_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            for c in [4usize, 5usize] {
                match copy_and_commit_cow(c, None) {
                    Ok(true) => {
                        diff_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {
                        diff_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let diff_bytes = mem::sparse_guest_ram_bytes();
    let snap4_hpa = snap
        .chunk_frames
        .iter()
        .find(|&&(i, _)| i == 4)
        .map(|&(_, h)| h);
    let snap5_hpa = snap
        .chunk_frames
        .iter()
        .find(|&&(i, _)| i == 5)
        .map(|&(_, h)| h);
    let diff_ok = diff_wins.load(Ordering::Relaxed) == 2
        && diff_errs.load(Ordering::Relaxed) == 0
        && diff_bytes == base_bytes + 2 * (PAGE_2M as usize)
        && npt.lock().cow_fault_count() == 2
        && !cow_bm.any_in_range_mapped(4 * PAGE_2M, 2 * (PAGE_2M as usize))
        && mem_table.chunk_hpa(4) != snap4_hpa
        && mem_table.chunk_hpa(5) != snap5_hpa;

    // 2. Simultaneous race on the SAME CoW chunk (6): losing copy returns its frame; net +1 frame.
    let same_cow_wins = AtomicU64::new(0);
    let same_cow_losses = AtomicU64::new(0);
    let same_cow_errs = AtomicU64::new(0);
    let same_cow_bar = AtomicU64::new(0);
    let same_cow_workers = AtomicU64::new(0);
    crate::smp::parallel_run(2, &|_, total| {
        same_cow_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match copy_and_commit_cow(6, Some((&same_cow_bar, total as u64))) {
                Ok(true) => {
                    same_cow_wins.fetch_add(1, Ordering::Relaxed);
                }
                Ok(false) => {
                    same_cow_losses.fetch_add(1, Ordering::Relaxed);
                }
                Err(()) => {
                    same_cow_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            let gpa = 6 * PAGE_2M;
            let Some(src_hpa) = npt.lock().cow_source_hpa(gpa) else {
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let Some(d0) = mem::alloc_sparse_guest_frame(clone_vm_id) else {
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let Some(d1) = mem::alloc_sparse_guest_frame(clone_vm_id) else {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, d0);
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src_hpa as *const u8,
                    d0 as *mut u8,
                    PAGE_2M as usize,
                );
                core::ptr::copy_nonoverlapping(
                    src_hpa as *const u8,
                    d1 as *mut u8,
                    PAGE_2M as usize,
                );
            }
            for d in [d0, d1] {
                match npt.lock().commit_cow_frame(gpa, d, || {}) {
                    Ok(true) => {
                        same_cow_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        let _ = mem::free_sparse_guest_frame(clone_vm_id, d);
                        same_cow_losses.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {
                        let _ = mem::free_sparse_guest_frame(clone_vm_id, d);
                        same_cow_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let after_same_cow = mem::sparse_guest_ram_bytes();
    let same_cow_w = same_cow_wins.load(Ordering::Relaxed);
    let same_cow_l = same_cow_losses.load(Ordering::Relaxed);
    let same_cow_exact_frame = same_cow_w == 1
        && same_cow_l == 1
        && same_cow_errs.load(Ordering::Relaxed) == 0
        && after_same_cow == base_bytes + 3 * (PAGE_2M as usize)
        && npt.lock().cow_fault_count() == 3
        && !cow_bm.any_in_range_mapped(6 * PAGE_2M, PAGE_2M as usize);

    // 3. Write spanning private chunk 6 and still-shared CoW chunk 7 exercises `any_in_range_mapped`.
    let span_gpa = 7 * PAGE_2M - 16;
    let span_len = 32usize;
    let chunk6_before = mem_table.chunk_hpa(6);
    let span_detected = !cow_bm.any_in_range_mapped(6 * PAGE_2M, PAGE_2M as usize)
        && cow_bm.any_in_range_mapped(span_gpa, span_len);
    let mut span_upgraded = false;
    npt.lock().ensure_ram_range_writable_with(
        span_gpa,
        span_len,
        || mem::alloc_sparse_guest_frame(clone_vm_id),
        || {
            span_upgraded = true;
        },
    )?;
    let after_span = mem::sparse_guest_ram_bytes();
    let span_cleared = span_upgraded
        && !cow_bm.any_in_range_mapped(span_gpa, span_len)
        && npt.lock().cow_fault_count() == 4
        && after_span == base_bytes + 4 * (PAGE_2M as usize);
    let span_private_kept = mem_table.chunk_hpa(6) == chunk6_before;

    // 4. Simultaneous race on the SAME unmapped sparse demand chunk (16): net +1 frame.
    let same_dem_wins = AtomicU64::new(0);
    let same_dem_losses = AtomicU64::new(0);
    let same_dem_errs = AtomicU64::new(0);
    let same_dem_bar = AtomicU64::new(0);
    let same_dem_workers = AtomicU64::new(0);
    let dem_gpa = 16 * PAGE_2M;
    let zero_and_commit_demand = |bar: Option<(&AtomicU64, u64)>| -> Result<bool, ()> {
        let prep = (|| -> Result<u64, ()> {
            let dst_hpa = mem::alloc_sparse_guest_frame(clone_vm_id).ok_or(())?;
            unsafe {
                crate::npt::zero_page_2m(dst_hpa);
            }
            Ok(dst_hpa)
        })();
        if let Some((b, target)) = bar {
            wait_barrier(b, target);
        }
        let dst_hpa = prep?;
        match npt.lock().commit_demand_frame(dem_gpa, dst_hpa) {
            Ok(true) => Ok(true),
            Ok(false) => {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                Ok(false)
            }
            Err(_) => {
                let _ = mem::free_sparse_guest_frame(clone_vm_id, dst_hpa);
                Err(())
            }
        }
    };
    crate::smp::parallel_run(2, &|_, total| {
        same_dem_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match zero_and_commit_demand(Some((&same_dem_bar, total as u64))) {
                Ok(true) => {
                    same_dem_wins.fetch_add(1, Ordering::Relaxed);
                }
                Ok(false) => {
                    same_dem_losses.fetch_add(1, Ordering::Relaxed);
                }
                Err(()) => {
                    same_dem_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            for _ in 0..2 {
                match zero_and_commit_demand(None) {
                    Ok(true) => {
                        same_dem_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        same_dem_losses.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(()) => {
                        same_dem_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let after_same_dem = mem::sparse_guest_ram_bytes();
    let same_dem_w = same_dem_wins.load(Ordering::Relaxed);
    let same_dem_l = same_dem_losses.load(Ordering::Relaxed);
    let same_demand_exact_frame = same_dem_w == 1
        && same_dem_l == 1
        && same_dem_errs.load(Ordering::Relaxed) == 0
        && after_same_dem == base_bytes + 5 * (PAGE_2M as usize)
        && npt.lock().demand_fault_count() == 1
        && demand_bm.is_range_mapped(dem_gpa, PAGE_2M as usize);

    drop(npt);
    drop(guard);
    let cleanup_exact = mem::sparse_guest_ram_bytes() == base_bytes;
    let workers = diff_workers
        .load(Ordering::Relaxed)
        .min(same_cow_workers.load(Ordering::Relaxed))
        .min(same_dem_workers.load(Ordering::Relaxed)) as usize;
    let timeouts = barrier_timeouts.load(Ordering::Relaxed);
    let ok = timeouts == 0
        && diff_ok
        && same_cow_exact_frame
        && span_detected
        && span_cleared
        && span_private_kept
        && same_demand_exact_frame
        && cleanup_exact;
    Ok(ParallelCowReport {
        workers,
        barrier_timeouts: timeouts,
        diff_ok,
        same_cow_wins: same_cow_w,
        same_cow_losses: same_cow_l,
        same_cow_exact_frame,
        span_detected,
        span_cleared,
        span_private_kept,
        same_demand_wins: same_dem_w,
        same_demand_losses: same_dem_l,
        same_demand_exact_frame,
        cleanup_exact,
        ok,
    })
}
