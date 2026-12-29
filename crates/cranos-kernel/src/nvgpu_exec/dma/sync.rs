use alloc::string::String;
use core::ptr::read_volatile;
use core::sync::atomic::{Ordering, fence};

use super::super::channel::fb_flush;
use super::super::state::{ComputeBackend, ComputeState};

impl ComputeState {
    /// Non-blocking check whether all submitted Copy Engine transfers have finished.
    #[inline]
    pub fn is_copy_idle(&mut self) -> bool {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                let seq = n.copy_ch.sem_seq;
                self.poll_copy_sem(seq)
            }
            ComputeBackend::Shared(s) => s.is_copy_idle(),
        }
    }

    /// Waits for all in-flight copy and compute work to drain cleanly.
    pub fn drain_idle(&mut self, timeout_ms: u64) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if let Some((target, _)) = n.model_fence.pending() {
                    n.compute_ch.wait_sem_at(
                        n.bar0,
                        n.model_fence.cpu_pa,
                        target,
                        timeout_ms,
                        "native_model_drain",
                    )?;
                }
                let c_seq = n.compute_ch.sem_seq;
                if c_seq != 0 {
                    n.compute_ch
                        .wait_sem(n.bar0, c_seq, timeout_ms, "native_compute_drain")?;
                }
                let d_seq = n.copy_ch.sem_seq;
                if d_seq != 0 {
                    n.copy_ch
                        .wait_sem(n.bar0, d_seq, timeout_ms, "native_copy_drain")?;
                }
                Ok(())
            }
            ComputeBackend::Shared(s) => s.drain_idle(timeout_ms),
        }
    }

    /// Flushes GPU L2/write pipelines to GDDR6 framebuffer memory for display scanout visibility.
    #[inline]
    pub fn fb_flush(&self) {
        if let ComputeBackend::Native(n) = &self.backend {
            fb_flush(n.bar0);
        }
    }

    /// Non-blocking poll of an async copy-engine semaphore target.
    #[inline]
    pub fn poll_copy_sem(&mut self, target: u32) -> bool {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                cur.wrapping_sub(target) < 0x8000_0000
            }
            ComputeBackend::Shared(s) => s.poll_copy_sem(target),
        }
    }

    /// Non-blocking single poll of an async copy-engine semaphore against `deadline`.
    pub fn poll_copy_sem_with_deadline(
        &mut self,
        target: u32,
        deadline: u64,
        label: &str,
    ) -> Result<bool, String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                fence(Ordering::Acquire);
                let cur = unsafe { read_volatile(n.copy_ch.sem_sys_pa as *const u32) };
                if cur.wrapping_sub(target) < 0x8000_0000 {
                    return Ok(true);
                }
                if crate::cpu::now_nanos() < deadline {
                    return Ok(false);
                }
                n.copy_ch.wait_sem(n.bar0, target, 0, label)?;
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.poll_copy_sem_with_deadline(target, deadline, label),
        }
    }

    /// Blocks until the given async copy-engine semaphore target has completed.
    pub fn wait_copy_sem(
        &mut self,
        target: u32,
        timeout_ms: u64,
        label: &str,
    ) -> Result<(), String> {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.copy_ch.wait_sem(n.bar0, target, timeout_ms, label),
            ComputeBackend::Shared(s) => s.wait_copy_sem(target, timeout_ms, label),
        }
    }
}
