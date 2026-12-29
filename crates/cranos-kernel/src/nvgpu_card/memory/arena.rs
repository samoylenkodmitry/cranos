use alloc::format;
use alloc::string::String;

use cranos_runtime::card_link::CardAnswer;
use cranos_runtime::vram_layout::shared_llm_budget_mib;

use crate::cpu;
use crate::gpu_bridge;

use super::super::state::{CARD_RPC_TIMEOUT_MS, PendingGive, SharedCardState, pump_wait_tick};

impl SharedCardState {
    pub fn model_arena_empty(&self) -> bool {
        self.vram_allocs.is_empty()
            && self.sys_allocs.is_empty()
            && self.weights_window.is_none()
            && !self.has_pending_card_rpc()
    }

    pub fn vram_cursor(&self) -> u64 {
        self.vram_allocs.len() as u64
    }

    pub fn restore_vram_cursor(&mut self, mark: u64) {
        let keep = mark as usize;
        if keep >= self.vram_allocs.len() {
            return;
        }
        if self.drain_idle(2_000).is_err() {
            // Never return VRAM while fences may still run; teardown/CardClose will release it.
            return;
        }
        while self.vram_allocs.len() > keep {
            let Some(id) = self.vram_allocs.last().map(|m| m.id) else {
                break;
            };
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                break;
            }
            if let Some(mem) = self.vram_allocs.pop() {
                self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
            }
        }
    }

    pub fn sys_cursor(&self) -> usize {
        self.sys_allocs.len()
    }

    pub fn restore_sys_cursor(&mut self, mark: usize) {
        if mark >= self.sys_allocs.len() {
            return;
        }
        if self.drain_idle(2_000).is_err() {
            return;
        }
        while self.sys_allocs.len() > mark {
            let Some(id) = self.sys_allocs.last().map(|m| m.id) else {
                break;
            };
            if gpu_bridge::card_give(id, CARD_RPC_TIMEOUT_MS).is_err() {
                self.lost = true;
                break;
            }
            let _ = self.sys_allocs.pop();
        }
    }

    /// Advances non-blocking reclamation of model VRAM and sysmem allocations.
    /// When `keep_weights_window` is `true`, preserves any already-mapped weights
    /// [`cranos_runtime::iommu_domain::ReadWindow`] so upload jobs do not discard and re-map the
    /// window prepared by `MappingWeightsWindow`.
    pub fn step_reset_model_arena(&mut self, keep_weights_window: bool) -> Result<bool, String> {
        if self.vram_allocs.is_empty()
            && self.sys_allocs.is_empty()
            && self.pending_give.is_none()
            && (keep_weights_window
                || (self.weights_window.is_none() && self.pending_window.is_none()))
        {
            self.code_cur = self.code_base_mark;
            self.planned_compute_sem = self.last_compute_sem;
            return Ok(true);
        }
        if !keep_weights_window
            && (self.weights_window.is_some()
                || self.pending_window.is_some()
                || matches!(self.pending_give, Some(PendingGive::Window { .. })))
            && !self.step_close_weights_window()?
        {
            return Ok(false);
        }
        if let Some(pg) = &self.pending_give {
            let deadline_ns = match *pg {
                PendingGive::Window { deadline_ns, .. }
                | PendingGive::Vram { deadline_ns, .. }
                | PendingGive::Sys { deadline_ns, .. } => deadline_ns,
            };
            let Some(ans) = gpu_bridge::card_poll_answer(deadline_ns) else {
                return Ok(false);
            };
            let finished = self.pending_give.take().expect("pending_give checked");
            match ans {
                Ok(CardAnswer::Given) => match finished {
                    PendingGive::Window { window, .. } => {
                        self.weights_window = None;
                        if !crate::iommu::close_gpu_read_window() {
                            crate::mem::quarantine_model_weights(window);
                        }
                    }
                    PendingGive::Vram { id, .. } => {
                        if let Some(pos) = self.vram_allocs.iter().position(|m| m.id == id) {
                            let mem = self.vram_allocs.remove(pos);
                            self.vram_bytes_used = self.vram_bytes_used.saturating_sub(mem.bytes);
                        }
                    }
                    PendingGive::Sys { id, .. } => {
                        if let Some(pos) = self.sys_allocs.iter().position(|m| m.id == id) {
                            let _ = self.sys_allocs.remove(pos);
                        }
                    }
                },
                Ok(_) => {
                    self.lost = true;
                    return Err(String::from("shared card_give unexpected reply"));
                }
                Err(err) => {
                    self.lost = true;
                    return Err(format!("shared card_give failed: {err:?}"));
                }
            }
        }
        if self.vram_allocs.is_empty() && self.sys_allocs.is_empty() {
            self.code_cur = self.code_base_mark;
            self.planned_compute_sem = self.last_compute_sem;
            return Ok(true);
        }
        if !self.is_gpu_idle()? {
            return Ok(false);
        }
        if let Some(id) = self.vram_allocs.last().map(|m| m.id) {
            if let Err(err) = gpu_bridge::card_give_start(id) {
                self.lost = true;
                return Err(format!(
                    "shared card_give VRAM ({id}) start failed: {err:?}"
                ));
            }
            let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
            self.pending_give = Some(PendingGive::Vram { id, deadline_ns });
            return Ok(false);
        }
        if let Some(id) = self.sys_allocs.last().map(|m| m.id) {
            if let Err(err) = gpu_bridge::card_give_start(id) {
                self.lost = true;
                return Err(format!("shared card_give RAM ({id}) start failed: {err:?}"));
            }
            let deadline_ns = cpu::now_nanos().saturating_add(CARD_RPC_TIMEOUT_MS * 1_000_000);
            self.pending_give = Some(PendingGive::Sys { id, deadline_ns });
            return Ok(false);
        }
        self.code_cur = self.code_base_mark;
        self.planned_compute_sem = self.last_compute_sem;
        Ok(true)
    }

    pub fn reset_model_arena(&mut self) {
        let mut last_pump = cpu::now_nanos();
        loop {
            match self.step_reset_model_arena(false) {
                Ok(true) | Err(_) => return,
                Ok(false) => pump_wait_tick(&mut last_pump),
            }
        }
    }

    pub fn vram_total_mib(&self) -> u64 {
        self.vram_total_mib
    }

    pub fn vram_budget_mib(&self) -> u64 {
        shared_llm_budget_mib(self.vram_total_mib, gpu_bridge::active_venus_client_count())
    }

    pub fn vram_solo_budget_mib(&self) -> u64 {
        shared_llm_budget_mib(self.vram_total_mib, 0)
    }

    pub fn vram_used_mib(&self) -> u64 {
        self.vram_bytes_used >> 20
    }

    pub fn vram_free_mib(&self) -> u64 {
        self.vram_budget_mib().saturating_sub(self.vram_used_mib())
    }

    pub fn vram_solo_free_mib(&self) -> u64 {
        self.vram_solo_budget_mib()
            .saturating_sub(self.vram_used_mib())
    }
}
