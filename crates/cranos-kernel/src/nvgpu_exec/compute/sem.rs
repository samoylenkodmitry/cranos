use crate::cpu;
use alloc::string::String;
use core::ptr::read_volatile;
use core::sync::atomic::{Ordering, fence};

use super::super::state::{ComputeBackend, ComputeState};

impl ComputeState {
    /// Returns the GPU VA of the compute channel's completion semaphore without advancing any sequence.
    pub fn compute_sem_va(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.compute_ch.sem_va,
            ComputeBackend::Shared(s) => s.compute_sem_va(),
        }
    }

    /// Peeks the next compute completion semaphore payload without advancing the sequence.
    pub fn peek_next_compute_sem(&self) -> (u64, u32) {
        match &self.backend {
            ComputeBackend::Native(n) => {
                (n.compute_ch.sem_va, n.compute_ch.sem_seq.wrapping_add(1))
            }
            ComputeBackend::Shared(s) => s.peek_next_compute_sem(),
        }
    }

    /// Reserves the next compute completion semaphore payload for a pre-built dependent QMD chain.
    pub fn next_compute_sem(&mut self) -> (u64, u32) {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                n.compute_ch.sem_seq = n.compute_ch.sem_seq.wrapping_add(1);
                (n.compute_ch.sem_va, n.compute_ch.sem_seq)
            }
            ComputeBackend::Shared(s) => s.next_compute_sem(),
        }
    }

    /// Non-blocking single poll of a compute completion semaphore against `deadline`.
    pub fn poll_compute_sem(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.compute_ch.sem_sys_pa as *const u32) };
                if cur.wrapping_sub(target) < 0x8000_0000 {
                    return Ok(true);
                }
                if cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                n.compute_ch.wait_sem(n.bar0, target, 0, label)?;
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.poll_compute_sem(target, deadline, label),
        }
    }

    pub fn wait_compute_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.compute_ch.wait_sem(n.bar0, target, timeout_ms, label),
            ComputeBackend::Shared(s) => s.wait_compute_sem(target, timeout_ms, label),
        }
    }
}
