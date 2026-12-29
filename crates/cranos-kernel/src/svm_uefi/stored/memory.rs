use alloc::string::String;
use core::sync::atomic::{AtomicUsize, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;

use super::super::api::{BOCHS_FB_FRAMES, PrebuiltStats};
use super::state::StoredGuest;
use crate::mem;
use crate::npt::NptTable;

impl StoredGuest {
    pub(in crate::svm_uefi) fn memory(&self, vm_id: SparseVmId) -> Result<NptTable, String> {
        let bytes = (self.manifest.source.mem_mib as usize) << 20;
        let mut table = NptTable::new_guest_ram_cow_snapshot(bytes, &self.ram)?.with_small_copies();
        let known = self.start_pages.lock().known();
        table.copy_before_start(&known, || mem::alloc_sparse_guest_frame(vm_id));
        Ok(table)
    }

    // Prepares `start_pages` CoW copies and the Bochs framebuffer on the BSP using wide parallel
    // waves with time-budgeted checkpoints (`>= 4 ms`) so desktop/audio responsiveness stays
    // bounded without paying excessive yield latency across 14+ small waves.
    pub(in crate::svm_uefi) async fn memory_parallel(
        &self,
        vm_id: SparseVmId,
    ) -> Result<(NptTable, [u64; BOCHS_FB_FRAMES], PrebuiltStats), String> {
        const WAVE_BYTES: usize = 128 << 20;
        const PARALLEL_MIN_BYTES: usize = 2 << 20;
        const MAX_COPY_WORKERS: usize = 8;
        const YIELD_BUDGET_NS: u64 = 4_000_000;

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
        let mut last_yield_ns = t_prep;
        let mut copy_ns = 0u64;
        let mut yield_ns = 0u64;
        let mut yields = 0u32;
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
                let batch = (wave.len() / (workers * 8)).clamp(1, 16);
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
            copy_ns = copy_ns.saturating_add(after_wave.saturating_sub(t_wave));
            start = end;
            if start < runs.len() && after_wave.saturating_sub(last_yield_ns) >= YIELD_BUDGET_NS {
                let t_yield = after_wave;
                cranos_runtime::checkpoint().await;
                let after_yield = crate::cpu::now_nanos();
                yield_ns = yield_ns.saturating_add(after_yield.saturating_sub(t_yield));
                yields = yields.saturating_add(1);
                last_yield_ns = after_yield;
            }
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        Ok((
            table,
            fb_frames,
            PrebuiltStats {
                prep_us,
                copy_us: copy_ns / 1000,
                yield_us: yield_ns / 1000,
                yields,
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
