use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::npt_plan::PAGE_2M;

use crate::mem;

use super::harness::RaceHarness;

pub(super) struct DemandRaceResult {
    pub(super) workers: u64,
    pub(super) wins: u64,
    pub(super) losses: u64,
    pub(super) exact_frame: bool,
}

// 4. Simultaneous race on the SAME unmapped sparse demand chunk (16): net +1 frame.
pub(super) fn test_same_demand_chunk_race(ctx: &RaceHarness) -> DemandRaceResult {
    let same_dem_wins = AtomicU64::new(0);
    let same_dem_losses = AtomicU64::new(0);
    let same_dem_errs = AtomicU64::new(0);
    let same_dem_bar = AtomicU64::new(0);
    let same_dem_workers = AtomicU64::new(0);
    let dem_gpa = 16 * PAGE_2M;
    let zero_and_commit_demand = |bar: Option<(&AtomicU64, u64)>| -> Result<bool, ()> {
        let prep = (|| -> Result<u64, ()> {
            let dst_hpa = mem::alloc_sparse_guest_frame(ctx.clone_vm_id).ok_or(())?;
            unsafe {
                crate::npt::zero_page_2m(dst_hpa);
            }
            Ok(dst_hpa)
        })();
        if let Some((b, target)) = bar {
            ctx.wait_barrier(b, target);
        }
        let dst_hpa = prep?;
        match ctx.npt.lock().commit_demand_frame(dem_gpa, dst_hpa) {
            Ok(true) => Ok(true),
            Ok(false) => {
                let _ = mem::free_sparse_guest_frame(ctx.clone_vm_id, dst_hpa);
                Ok(false)
            }
            Err(_) => {
                let _ = mem::free_sparse_guest_frame(ctx.clone_vm_id, dst_hpa);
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
    let wins = same_dem_wins.load(Ordering::Relaxed);
    let losses = same_dem_losses.load(Ordering::Relaxed);
    let exact_frame = wins == 1
        && losses == 1
        && same_dem_errs.load(Ordering::Relaxed) == 0
        && after_same_dem == ctx.base_bytes + 5 * (PAGE_2M as usize)
        && ctx.npt.lock().demand_fault_count() == 1
        && ctx.demand_bm.is_range_mapped(dem_gpa, PAGE_2M as usize);
    DemandRaceResult {
        workers: same_dem_workers.load(Ordering::Relaxed),
        wins,
        losses,
        exact_frame,
    }
}
