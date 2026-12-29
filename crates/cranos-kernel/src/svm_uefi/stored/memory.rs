use alloc::string::String;
use core::sync::atomic::{AtomicUsize, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;

use super::super::api::{BOCHS_FB_FRAMES, PrebuiltStats};
use super::state::StoredGuest;
use crate::mem;
use crate::npt::NptTable;

struct CopyWaveTotals {
    last_yield_ns: u64,
    copy_ns: u64,
    yield_ns: u64,
    yields: u32,
}

async fn run_copy_waves(
    runs: &[crate::npt::CopyRun],
    max_batch: usize,
    has_more_after: bool,
    totals: &mut CopyWaveTotals,
) {
    const WAVE_BYTES: usize = 128 << 20;
    const PARALLEL_MIN_BYTES: usize = 2 << 20;
    const MAX_COPY_WORKERS: usize = 12;
    const YIELD_BUDGET_NS: u64 = 10_000_000;

    let mut start = 0usize;
    while start < runs.len() {
        let mut end = start;
        let mut wave_bytes = 0usize;
        while end < runs.len() {
            let next_bytes = wave_bytes.saturating_add(runs[end].len);
            if end > start && next_bytes > WAVE_BYTES {
                break;
            }
            wave_bytes = next_bytes;
            end += 1;
        }
        let wave = &runs[start..end];
        let t_wave = crate::cpu::now_nanos();
        let workers = crate::smp::parallel_worker_snapshot()
            .unreserved_cores
            .min(MAX_COPY_WORKERS);
        if workers >= 2 && wave.len() >= 2 && wave_bytes >= PARALLEL_MIN_BYTES {
            let cursor = AtomicUsize::new(0);
            let batch = (wave.len() / (workers * 8)).clamp(1, max_batch);
            crate::smp::parallel_run(workers, &|_, _| {
                loop {
                    let first = cursor.fetch_add(batch, Ordering::Relaxed);
                    if first >= wave.len() {
                        break;
                    }
                    let stop = (first + batch).min(wave.len());
                    for &run in &wave[first..stop] {
                        unsafe { crate::npt::copy_run_nt_unfenced(run) };
                    }
                }
                crate::npt::nt_store_fence();
            });
        } else {
            for &run in wave {
                unsafe { crate::npt::copy_run_nt_unfenced(run) };
            }
            crate::npt::nt_store_fence();
        }
        let after_wave = crate::cpu::now_nanos();
        totals.copy_ns = totals
            .copy_ns
            .saturating_add(after_wave.saturating_sub(t_wave));
        start = end;
        if (start < runs.len() || has_more_after)
            && after_wave.saturating_sub(totals.last_yield_ns) >= YIELD_BUDGET_NS
        {
            let t_yield = after_wave;
            cranos_runtime::checkpoint().await;
            let after_yield = crate::cpu::now_nanos();
            totals.yield_ns = totals
                .yield_ns
                .saturating_add(after_yield.saturating_sub(t_yield));
            totals.yields = totals.yields.saturating_add(1);
            totals.last_yield_ns = after_yield;
        }
    }
}

impl StoredGuest {
    pub(in crate::svm_uefi) fn memory(&self, vm_id: SparseVmId) -> Result<NptTable, String> {
        let bytes = (self.manifest.source.mem_mib as usize) << 20;
        let mut table = NptTable::new_guest_ram_cow_snapshot(bytes, &self.ram)?.with_small_copies();
        let known = self.start_pages.lock().known();
        table.copy_before_start(&known, || mem::alloc_sparse_guest_frame(vm_id));
        Ok(table)
    }

    // Prepares `start_pages` CoW copies and the Bochs framebuffer on the BSP using wide parallel
    // waves with 2 MiB runs dispatched individually (`batch = 1`) and small 4 KiB-coalesced runs
    // batched up to 64 to prevent single-worker 2 MiB straggler tails and atomic cursor contention.
    pub(in crate::svm_uefi) async fn memory_parallel(
        &self,
        vm_id: SparseVmId,
    ) -> Result<(NptTable, [u64; BOCHS_FB_FRAMES], PrebuiltStats), String> {
        let t0 = crate::cpu::now_nanos();
        let bytes = (self.manifest.source.mem_mib as usize) << 20;
        let mut table = NptTable::new_guest_ram_cow_snapshot(bytes, &self.ram)?.with_small_copies();
        let known = self.start_pages.lock().known();
        let known_pages = known.count().min(u32::MAX as usize) as u32;
        let mut runs =
            table.prepare_copy_before_start(&known, || mem::alloc_sparse_guest_frame(vm_id));
        let mut fb_frames = [0u64; BOCHS_FB_FRAMES];
        for slot in &mut fb_frames {
            *slot = mem::alloc_sparse_guest_frame(vm_id)
                .ok_or_else(|| String::from("out of 2 MiB frames for Bochs VBE framebuffer"))?;
        }
        for (&(_, from), &to) in self.picture.iter().zip(&fb_frames) {
            runs.push(crate::npt::CopyRun {
                src: from,
                dst: to,
                len: PAGE_2M as usize,
            });
        }
        let t_prep = crate::cpu::now_nanos();
        let prep_us = t_prep.saturating_sub(t0) / 1000;
        let copy_bytes: u64 = runs.iter().map(|r| r.len as u64).sum();
        let run_count = runs.len().min(u32::MAX as usize) as u32;
        if runs.is_empty() {
            return Ok((
                table,
                fb_frames,
                PrebuiltStats {
                    prep_us,
                    copy_us: 0,
                    yield_us: 0,
                    yields: 0,
                    runs: 0,
                    copy_bytes: 0,
                    known_pages,
                },
            ));
        }
        // Partition disjoint runs in-place: whole 2 MiB frames first (`batch = 1`), then small
        // split-page runs (`batch <= 64`).
        let mut large_end = 0usize;
        for i in 0..runs.len() {
            if runs[i].len >= PAGE_2M as usize {
                runs.swap(i, large_end);
                large_end += 1;
            }
        }
        let mut totals = CopyWaveTotals {
            last_yield_ns: t_prep,
            copy_ns: 0,
            yield_ns: 0,
            yields: 0,
        };
        let (large_runs, small_runs) = runs.split_at(large_end);
        if !large_runs.is_empty() {
            run_copy_waves(large_runs, 1, !small_runs.is_empty(), &mut totals).await;
        }
        if !small_runs.is_empty() {
            run_copy_waves(small_runs, 64, false, &mut totals).await;
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        Ok((
            table,
            fb_frames,
            PrebuiltStats {
                prep_us,
                copy_us: totals.copy_ns / 1000,
                yield_us: totals.yield_ns / 1000,
                yields: totals.yields,
                runs: run_count,
                copy_bytes,
                known_pages,
            },
        ))
    }

    pub(in crate::svm_uefi) unsafe fn draw_picture(&self, frames: &[u64; BOCHS_FB_FRAMES]) {
        for (&(_, from), &to) in self.picture.iter().zip(frames) {
            unsafe { crate::npt::copy_page_2m_unfenced(to, from) };
        }
        crate::npt::nt_store_fence();
    }
}
