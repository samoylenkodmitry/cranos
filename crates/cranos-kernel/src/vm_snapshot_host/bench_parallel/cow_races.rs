use alloc::string::String;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::npt_plan::PAGE_2M;

use crate::mem;
use crate::vm_snapshot_host::snapshot::LiveVmSnapshot;

use super::harness::RaceHarness;

pub(super) struct SameCowResult {
    pub(super) workers: u64,
    pub(super) wins: u64,
    pub(super) losses: u64,
    pub(super) exact_frame: bool,
}

pub(super) struct SpanResult {
    pub(super) detected: bool,
    pub(super) cleared: bool,
    pub(super) private_kept: bool,
}

// 1. Two writes to distinct CoW chunks (4 and 5) copied outside `npt.lock()`.
pub(super) fn test_distinct_cow_chunks(ctx: &RaceHarness, snap: &LiveVmSnapshot) -> (u64, bool) {
    let diff_wins = AtomicU64::new(0);
    let diff_errs = AtomicU64::new(0);
    let diff_bar = AtomicU64::new(0);
    let diff_workers = AtomicU64::new(0);
    crate::smp::parallel_run(2, &|wid, total| {
        diff_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match ctx.copy_and_commit_cow(4 + wid, Some((&diff_bar, total as u64))) {
                Ok(true) => {
                    diff_wins.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    diff_errs.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            for c in [4usize, 5usize] {
                match ctx.copy_and_commit_cow(c, None) {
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
        && diff_bytes == ctx.base_bytes + 2 * (PAGE_2M as usize)
        && ctx.npt.lock().cow_fault_count() == 2
        && !ctx
            .cow_bm
            .any_in_range_mapped(4 * PAGE_2M, 2 * (PAGE_2M as usize))
        && ctx.mem_table.chunk_hpa(4) != snap4_hpa
        && ctx.mem_table.chunk_hpa(5) != snap5_hpa;
    (diff_workers.load(Ordering::Relaxed), diff_ok)
}

// 2. Simultaneous race on the SAME CoW chunk (6): losing copy returns its frame; net +1 frame.
pub(super) fn test_same_cow_chunk_race(ctx: &RaceHarness) -> SameCowResult {
    let same_cow_wins = AtomicU64::new(0);
    let same_cow_losses = AtomicU64::new(0);
    let same_cow_errs = AtomicU64::new(0);
    let same_cow_bar = AtomicU64::new(0);
    let same_cow_workers = AtomicU64::new(0);
    crate::smp::parallel_run(2, &|_, total| {
        same_cow_workers.store(total as u64, Ordering::Relaxed);
        if total >= 2 {
            match ctx.copy_and_commit_cow(6, Some((&same_cow_bar, total as u64))) {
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
            let Some(src_hpa) = ctx.npt.lock().cow_source_hpa(gpa) else {
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let Some(d0) = mem::alloc_sparse_guest_frame(ctx.clone_vm_id) else {
                same_cow_errs.fetch_add(1, Ordering::Relaxed);
                return;
            };
            let Some(d1) = mem::alloc_sparse_guest_frame(ctx.clone_vm_id) else {
                let _ = mem::free_sparse_guest_frame(ctx.clone_vm_id, d0);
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
                match ctx.npt.lock().commit_cow_frame(gpa, d, || {}) {
                    Ok(true) => {
                        same_cow_wins.fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(false) => {
                        let _ = mem::free_sparse_guest_frame(ctx.clone_vm_id, d);
                        same_cow_losses.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {
                        let _ = mem::free_sparse_guest_frame(ctx.clone_vm_id, d);
                        same_cow_errs.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    });
    let after_same_cow = mem::sparse_guest_ram_bytes();
    let wins = same_cow_wins.load(Ordering::Relaxed);
    let losses = same_cow_losses.load(Ordering::Relaxed);
    let exact_frame = wins == 1
        && losses == 1
        && same_cow_errs.load(Ordering::Relaxed) == 0
        && after_same_cow == ctx.base_bytes + 3 * (PAGE_2M as usize)
        && ctx.npt.lock().cow_fault_count() == 3
        && !ctx
            .cow_bm
            .any_in_range_mapped(6 * PAGE_2M, PAGE_2M as usize);
    SameCowResult {
        workers: same_cow_workers.load(Ordering::Relaxed),
        wins,
        losses,
        exact_frame,
    }
}

// 3. Write spanning private chunk 6 and still-shared CoW chunk 7 exercises `any_in_range_mapped`.
pub(super) fn test_spanning_cow_write(ctx: &RaceHarness) -> Result<SpanResult, String> {
    let span_gpa = 7 * PAGE_2M - 16;
    let span_len = 32usize;
    let chunk6_before = ctx.mem_table.chunk_hpa(6);
    let detected = !ctx
        .cow_bm
        .any_in_range_mapped(6 * PAGE_2M, PAGE_2M as usize)
        && ctx.cow_bm.any_in_range_mapped(span_gpa, span_len);
    let mut span_upgraded = false;
    ctx.npt.lock().ensure_ram_range_writable_with(
        span_gpa,
        span_len,
        || mem::alloc_sparse_guest_frame(ctx.clone_vm_id),
        || {
            span_upgraded = true;
        },
    )?;
    let after_span = mem::sparse_guest_ram_bytes();
    let cleared = span_upgraded
        && !ctx.cow_bm.any_in_range_mapped(span_gpa, span_len)
        && ctx.npt.lock().cow_fault_count() == 4
        && after_span == ctx.base_bytes + 4 * (PAGE_2M as usize);
    let private_kept = ctx.mem_table.chunk_hpa(6) == chunk6_before;
    Ok(SpanResult {
        detected,
        cleared,
        private_kept,
    })
}
