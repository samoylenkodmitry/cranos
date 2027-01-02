use crate::cpu;
use alloc::string::String;
use core::ptr::read_volatile;
use core::sync::atomic::{AtomicU64, Ordering, fence};
use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    write_nvexec_compute_timeout_err_into, write_nvexec_fence_busy_err_into,
};
use cranos_runtime::ring3_services::{NVGPU_MAX_BOUNDED_QMD_CHAIN, validate_nvgpu_qmd_chain_bound};

use super::super::state::{ComputeBackend, ComputeState};

static BOUNDED_MODEL_CHUNKS_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static BOUNDED_MODEL_CHUNKS_REJECTED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn bounded_chunk_stats() -> (u64, u64) {
    (
        BOUNDED_MODEL_CHUNKS_SUBMITTED.load(Ordering::Relaxed),
        BOUNDED_MODEL_CHUNKS_REJECTED.load(Ordering::Relaxed),
    )
}

impl ComputeState {
    /// Both dense tails must release to the same dedicated word. Shared
    /// compute already has a private queue per model.
    pub fn model_sem_va(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.model_fence.gpu_va,
            ComputeBackend::Shared(s) => s.compute_sem_va(),
        }
    }

    pub fn peek_next_model_sem(&self) -> (u64, u32) {
        match &self.backend {
            ComputeBackend::Native(n) => n.model_fence.next(),
            ComputeBackend::Shared(s) => s.peek_next_compute_sem(),
        }
    }

    pub fn next_model_sem(&mut self) -> (u64, u32) {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.model_fence.next(),
            ComputeBackend::Shared(s) => s.next_compute_sem(),
        }
    }

    /// The caller has already patched the final QMD with this target.
    pub fn submit_model_chain(
        &mut self,
        first_qmd_va: u64,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<(), String> {
        if validate_nvgpu_qmd_chain_bound(first_qmd_va, 1, NVGPU_MAX_BOUNDED_QMD_CHAIN).is_err() {
            BOUNDED_MODEL_CHUNKS_REJECTED.fetch_add(1, Ordering::Relaxed);
            return Err(String::from(
                "rejected unaligned or unbounded GPU model QMD submission",
            ));
        }
        BOUNDED_MODEL_CHUNKS_SUBMITTED.fetch_add(1, Ordering::Relaxed);
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if !n.model_fence.arm(target, deadline) {
                    let mut msg = String::with_capacity(label.len() + 40);
                    write_nvexec_fence_busy_err_into(label, &mut msg);
                    return Err(msg);
                }
                self.submit_qmd_chain_async(first_qmd_va)
            }
            ComputeBackend::Shared(s) => s.submit_qmd_chain_checked(first_qmd_va, target, label),
        }
    }

    pub fn poll_model_sem(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if n.model_fence.complete(target, |pa| {
                    // SAFETY: the channel owns the mapped semaphore page for its lifetime.
                    let value = unsafe { read_volatile(pa as *const u32) };
                    fence(Ordering::Acquire);
                    value
                }) {
                    return Ok(true);
                }
                if cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                let mut msg = String::with_capacity(label.len() + 48);
                write_nvexec_compute_timeout_err_into(label, target, &mut msg);
                Err(msg)
            }
            ComputeBackend::Shared(s) => s.poll_compute_sem(target, deadline, label),
        }
    }
}
