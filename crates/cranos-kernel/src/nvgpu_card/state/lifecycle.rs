use alloc::format;
use alloc::string::String;

use cranos_runtime::card_link::{error_at, window_give_timeout_ms};
use cranos_runtime::nvgpu_host_hotpath::{CardVaSummary, write_card_va_summary_into};

use crate::cpu;
use crate::gpu_bridge;
use crate::kprintln;

use super::super::leave::SharedCardLeaveJob;
use super::flags::pump_wait_tick;
use super::types::{CARD_LEAVE_TIMEOUT_MS, STAGE_USABLE_BYTES, SharedCardState};

impl SharedCardState {
    #[inline]
    pub fn stage_bytes(&self) -> usize {
        STAGE_USABLE_BYTES
    }

    #[inline]
    pub fn bar0(&self) -> u64 {
        self.bar0
    }

    pub fn is_lost(&self) -> bool {
        self.lost || gpu_bridge::card_is_lost()
    }

    pub(in super::super) fn read_error_words(&self, queue: usize) -> (u32, u32) {
        let mut w = [0u32; 4];
        if let Some(used) = self.open.memory.enter()
            && used.read(error_at(queue), &mut w)
        {
            return (w[2], w[3]);
        }
        (0, 0)
    }

    pub(in super::super) fn log_recent_service_dmesg(label: &str) {
        let lines = gpu_bridge::recent_service_serial_lines();
        let skip = lines.len().saturating_sub(8);
        for line in &lines[skip..] {
            kprintln!("[nvgpu-card] {label} svc_dmesg: {line}");
        }
    }

    pub fn is_gpu_idle(&mut self) -> Result<bool, String> {
        if self.is_lost() {
            self.lost = true;
            return Err(String::from("compute worker lost"));
        }
        let c_idle = self.compute_q.in_flight().map_err(|e| {
            self.lost = true;
            format!("compute queue lost: {e:?}")
        })? == 0;
        let d_idle = self.copy_q.in_flight().map_err(|e| {
            self.lost = true;
            format!("copy queue lost: {e:?}")
        })? == 0;
        Ok(c_idle && d_idle)
    }

    /// Summarizes the fixed shared-card GPU VA regions for fault diagnostics.
    pub fn debug_va_summary(&self) -> String {
        let snap = CardVaSummary {
            open_va: self.open.address,
            local_va: self.local_mem.address,
            code_va: self.code_mem.address,
            code_cur: self.code_cur,
            stage_va: self.stage_mem.address,
            win_va: self.weights_window.map_or(0, |(_, _, va)| va),
            vram_count: self.vram_allocs.len(),
            sys_count: self.sys_allocs.len(),
        };
        let mut out = String::with_capacity(144);
        write_card_va_summary_into(&mut out, &snap);
        out
    }

    /// Waits for all in-flight compute and copy work to finish at a batch boundary (used for
    /// normal pause and before returning VRAM slabs). Keeps channels and KV state alive.
    /// Propagates any queue loss or invalid fence error and marks `self.lost = true`.
    pub fn drain_idle(&mut self, timeout_ms: u64) -> Result<(), String> {
        if self.is_lost() {
            self.lost = true;
            return Err(String::from("compute worker lost"));
        }
        match self.compute_q.in_flight() {
            Ok(0) => {}
            Ok(_) => {
                self.wait_compute_sem(self.last_compute_sem, timeout_ms, "pause_compute_drain")?
            }
            Err(err) => {
                self.lost = true;
                return Err(format!("compute queue lost during drain: {err:?}"));
            }
        }
        match self.copy_q.in_flight() {
            Ok(0) => {}
            Ok(_) => self.wait_copy_sem(self.last_copy_sem, timeout_ms, "pause_copy_drain")?,
            Err(err) => {
                self.lost = true;
                return Err(format!("copy queue lost during drain: {err:?}"));
            }
        }
        Ok(())
    }

    /// Detaches all shared-memory handles immediately and starts non-blocking `CardClose`
    /// teardown so Core 0 never blocks waiting for worker reap after a lost worker.
    pub fn into_leave_job(mut self) -> SharedCardLeaveJob {
        let active_window = self.weights_window.take().map(|(_, w, _)| w);
        let pending_window = self.pending_window.take().map(|p| p.window);
        self.pending_vram_take = None;
        self.pending_sys_take = None;
        self.pending_give = None;
        self.vram_allocs.clear();
        self.sys_allocs.clear();
        drop(self.stage_buf);
        drop(self.scratch_qmd);
        drop(self.stage_mem);
        drop(self.code_mem);
        drop(self.local_mem);
        drop(self.compute_q);
        drop(self.copy_q);
        drop(self.open);
        gpu_bridge::card_leave_start();
        let window = active_window.or(pending_window);
        let timeout_ms = window.map_or(CARD_LEAVE_TIMEOUT_MS, |w| {
            CARD_LEAVE_TIMEOUT_MS.max(window_give_timeout_ms(w.bytes()))
        });
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        SharedCardLeaveJob::new_with_window(window, deadline_ns)
    }

    /// Tears down all allocations, drops every [`cranos_runtime::card_queue::SharedMemory`] handle,
    /// and closes `CardLink`. Closes any active weights [`cranos_runtime::iommu_domain::ReadWindow`]
    /// ONLY after `card_leave` finishes reaping the worker, quarantining the weights pages if the
    /// IOMMU fails to confirm removal.
    pub fn teardown(mut self) {
        let _ = self.drain_idle(500);
        let mut job = self.into_leave_job();
        let mut last_pump = cpu::now_nanos();
        while !job.poll() {
            pump_wait_tick(&mut last_pump);
        }
    }
}
