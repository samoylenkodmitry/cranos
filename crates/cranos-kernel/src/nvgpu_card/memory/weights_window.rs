use alloc::format;
use alloc::string::String;

use cranos_runtime::card_link::{
    CardAnswer, CardError, MemoryKind, window_give_timeout_ms, window_timeout_ms,
};

use crate::cpu;
use crate::gpu_bridge;

use super::super::state::{PendingGive, PendingWindow, SharedCardState, pump_wait_tick};

impl SharedCardState {
    /// Returns the already-mapped shared weights [`cranos_runtime::iommu_domain::ReadWindow`] GPU
    /// VA without issuing any RPC.
    #[inline]
    pub fn weights_window_va(&self, phys: u64, cap: u64) -> Option<u64> {
        self.weights_window
            .filter(|(_, w, _)| w.hpa() == phys && w.bytes() == cap)
            .map(|(_, _, va)| va)
    }

    /// Starts non-blocking IOMMU + `CardTake(Window)` mapping for the read-only model weights
    /// range. Returns `Ok(Some(va))` if already mapped, or `Ok(None)` when an async RPC was
    /// started (poll via [`Self::poll_model_arena_ro`]).
    pub fn start_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<Option<u64>, String> {
        if let Some(va) = self.weights_window_va(phys, cap) {
            return Ok(Some(va));
        }
        if let Some(pending) = self.pending_window {
            if pending.window.hpa() == phys && pending.window.bytes() == cap {
                return Ok(None);
            }
            return Err(String::from(
                "another shared weights window map is in flight",
            ));
        }
        if self.has_pending_card_rpc() {
            return Err(String::from("another shared card RPC is in flight"));
        }
        self.close_weights_window()?;
        let expected = crate::mem::model_weights_window().ok_or_else(|| {
            String::from("no weights-only physical range available for ReadWindow")
        })?;
        if expected.hpa() != phys || expected.bytes() != cap {
            return Err(format!(
                "weights window mismatch: requested {phys:#x}+{cap:#x}, active {:#x}+{:#x}",
                expected.hpa(),
                expected.bytes()
            ));
        }
        let iommu_t0 = cpu::now_nanos();
        crate::iommu::open_gpu_read_window(expected)?;
        let rpc_start_ns = cpu::now_nanos();
        let iommu_us = rpc_start_ns.saturating_sub(iommu_t0) / 1_000;
        if let Err(err) = gpu_bridge::card_take_start(MemoryKind::Window, expected.bytes()) {
            if !crate::iommu::close_gpu_read_window() {
                crate::mem::quarantine_model_weights(expected);
            }
            if err == CardError::Lost {
                self.lost = true;
            }
            return Err(format!("shared weights window map start failed: {err:?}"));
        }
        let timeout_ms = window_timeout_ms(expected.bytes());
        let deadline_ns = rpc_start_ns.saturating_add(timeout_ms * 1_000_000);
        self.pending_window = Some(PendingWindow {
            window: expected,
            deadline_ns,
            rpc_start_ns,
            iommu_us,
        });
        Ok(None)
    }

    /// Polls an in-flight [`Self::start_model_arena_ro`] without blocking Core 0.
    pub fn poll_model_arena_ro(&mut self) -> Option<Result<u64, String>> {
        let pending = self.pending_window?;
        let ans = gpu_bridge::card_poll_answer(pending.deadline_ns)?;
        self.pending_window = None;
        let expected = pending.window;
        match ans {
            Ok(CardAnswer::Taken(mem)) => {
                let va = mem.address;
                self.weights_window = Some((mem.id, expected, va));
                crate::kprintln!(
                    "[nvgpu-card] weights window mapped ({} MiB, iommu={}us, rpc={}ms)",
                    expected.bytes() >> 20,
                    pending.iommu_us,
                    cpu::now_nanos().saturating_sub(pending.rpc_start_ns) / 1_000_000,
                );
                Some(Ok(va))
            }
            Ok(_) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                self.lost = true;
                Some(Err(String::from("shared weights window unexpected reply")))
            }
            Err(err) => {
                if !crate::iommu::close_gpu_read_window() {
                    crate::mem::quarantine_model_weights(expected);
                }
                if err == CardError::Lost {
                    self.lost = true;
                }
                Some(Err(format!("shared weights window map failed: {err:?}")))
            }
        }
    }

    /// Maps the 2 MiB-aligned weights-only [`cranos_runtime::iommu_domain::ReadWindow`] through
    /// AMD-Vi (`IR=1, IW=0`) and NVIDIA RM (`dma_buf` `DMA_TO_DEVICE`) into a single contiguous
    /// read-only GPU VA range.
    pub fn ensure_model_arena_ro(&mut self, phys: u64, cap: u64) -> Result<u64, String> {
        if let Some(va) = self.start_model_arena_ro(phys, cap)? {
            return Ok(va);
        }
        let mut last_pump = cpu::now_nanos();
        loop {
            if let Some(res) = self.poll_model_arena_ro() {
                return res;
            }
            pump_wait_tick(&mut last_pump);
        }
    }

    pub fn ensure_weights_window_closed(&mut self) -> Result<(), String> {
        self.close_weights_window()
    }

    /// Advances non-blocking teardown of any active or pending shared weights
    /// [`cranos_runtime::iommu_domain::ReadWindow`]. Returns `Ok(true)` once closed, `Ok(false)`
    /// while waiting for GPU fences or `CardGive`.
    pub fn step_close_weights_window(&mut self) -> Result<bool, String> {
        if self.pending_window.is_some() && self.poll_model_arena_ro().is_none() {
            return Ok(false);
        }
        if let Some(PendingGive::Window {
            window,
            deadline_ns,
        }) = self.pending_give
        {
            let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                return Ok(false);
            };
            self.pending_give = None;
            match ans {
                Ok(CardAnswer::Given) => {
                    self.weights_window = None;
                    if !crate::iommu::close_gpu_read_window() {
                        crate::mem::quarantine_model_weights(window);
                    }
                    return Ok(true);
                }
                Ok(_) => {
                    self.lost = true;
                    return Err(String::from("shared weights window give unexpected reply"));
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("shared weights window give failed: {err:?}"));
                }
            }
        }
        if self.pending_give.is_some() {
            return Err(String::from(
                "another shared card_give is already in flight",
            ));
        }
        let Some((id, window, _)) = self.weights_window else {
            return Ok(true);
        };
        if !self.is_gpu_idle()? {
            return Ok(false);
        }
        if let Err(err) = gpu_bridge::card_give_start(id) {
            self.lost = true;
            return Err(format!("shared weights window give start failed: {err:?}"));
        }
        let timeout_ms = window_give_timeout_ms(window.bytes());
        let deadline_ns = cpu::now_nanos().saturating_add(timeout_ms * 1_000_000);
        self.pending_give = Some(PendingGive::Window {
            window,
            deadline_ns,
        });
        Ok(false)
    }

    fn close_weights_window(&mut self) -> Result<(), String> {
        let mut last_pump = cpu::now_nanos();
        loop {
            if self.step_close_weights_window()? {
                return Ok(());
            }
            pump_wait_tick(&mut last_pump);
        }
    }
}
