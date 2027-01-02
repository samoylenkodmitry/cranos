use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::PAGE_2M;

use crate::mem;
use crate::npt::{DemandRamBitmap, NptTable};
use crate::sync::SpinMutex;

pub(in super::super) struct ParallelCowReport {
    pub(in super::super) workers: usize,
    pub(in super::super) barrier_timeouts: u64,
    pub(in super::super) diff_ok: bool,
    pub(in super::super) same_cow_wins: u64,
    pub(in super::super) same_cow_losses: u64,
    pub(in super::super) same_cow_exact_frame: bool,
    pub(in super::super) span_detected: bool,
    pub(in super::super) span_cleared: bool,
    pub(in super::super) span_private_kept: bool,
    pub(in super::super) same_demand_wins: u64,
    pub(in super::super) same_demand_losses: u64,
    pub(in super::super) same_demand_exact_frame: bool,
    pub(in super::super) cleanup_exact: bool,
    pub(in super::super) ok: bool,
}

pub(super) struct SparseGuard(pub(super) SparseVmId);

impl Drop for SparseGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.0);
    }
}

pub(super) struct RaceHarness {
    pub(super) npt: SpinMutex<NptTable>,
    pub(super) clone_vm_id: SparseVmId,
    pub(super) base_bytes: usize,
    pub(super) mem_table: Arc<GuestMemTable>,
    pub(super) cow_bm: Arc<DemandRamBitmap>,
    pub(super) demand_bm: Arc<DemandRamBitmap>,
    pub(super) barrier_timeouts: AtomicU64,
}

impl RaceHarness {
    pub(super) fn wait_barrier(&self, arrived: &AtomicU64, target: u64) {
        arrived.fetch_add(1, Ordering::AcqRel);
        if target <= 1 {
            return;
        }
        let deadline = crate::cpu::now_nanos().saturating_add(500_000_000);
        while arrived.load(Ordering::Acquire) < target {
            if crate::cpu::now_nanos() >= deadline {
                self.barrier_timeouts.fetch_add(1, Ordering::Relaxed);
                return;
            }
            core::hint::spin_loop();
        }
    }

    pub(super) fn copy_and_commit_cow(
        &self,
        chunk_idx: usize,
        bar: Option<(&AtomicU64, u64)>,
    ) -> Result<bool, ()> {
        let gpa = (chunk_idx as u64) * PAGE_2M;
        let prep = (|| -> Result<u64, ()> {
            let src_hpa = self.npt.lock().cow_source_hpa(gpa).ok_or(())?;
            let dst_hpa = mem::alloc_sparse_guest_frame(self.clone_vm_id).ok_or(())?;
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
            self.wait_barrier(b, target);
        }
        let dst_hpa = prep?;
        let res = self.npt.lock().commit_cow_frame(gpa, dst_hpa, || {});
        match res {
            Ok(true) => Ok(true),
            Ok(false) => {
                let _ = mem::free_sparse_guest_frame(self.clone_vm_id, dst_hpa);
                Ok(false)
            }
            Err(_) => {
                let _ = mem::free_sparse_guest_frame(self.clone_vm_id, dst_hpa);
                Err(())
            }
        }
    }
}
