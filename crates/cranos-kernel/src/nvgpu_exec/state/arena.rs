use alloc::string::String;

use super::types::{ComputeBackend, ComputeState};

impl ComputeState {
    /// A returning model must never rewind over allocations made by the desktop.
    pub fn model_arena_empty(&self) -> bool {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.model_vram_mark != 0 && n.mmu.vram_cur == n.mmu.model_vram_mark
            }
            ComputeBackend::Shared(s) => s.model_arena_empty(),
        }
    }

    /// Advances non-blocking reclamation of model VRAM and sysmem allocations.
    /// When `keep_weights_window` is `true`, preserves any already-mapped weights `ReadWindow`.
    pub fn step_reset_model_arena(&mut self, keep_weights_window: bool) -> Result<bool, String> {
        if let ComputeBackend::Native(n) = &self.backend
            && let Some((target, deadline)) = n.model_fence.pending()
            && !self.poll_model_sem(target, deadline, "model_reclaim")?
        {
            return Ok(false);
        }
        match &mut self.backend {
            ComputeBackend::Native(n) => {
                if n.mmu.model_vram_mark != 0 {
                    n.mmu.vram_cur = n.mmu.model_vram_mark;
                }
                Ok(true)
            }
            ComputeBackend::Shared(s) => s.step_reset_model_arena(keep_weights_window),
        }
    }

    pub fn reset_model_arena(&mut self) {
        match &mut self.backend {
            ComputeBackend::Native(_) => {
                // A later upload retries this step before allocating any model memory.
                let _ = self.step_reset_model_arena(false);
            }
            ComputeBackend::Shared(s) => s.reset_model_arena(),
        }
    }

    pub fn vram_cursor(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => n.mmu.vram_cur,
            ComputeBackend::Shared(s) => s.vram_cursor(),
        }
    }

    pub fn restore_vram_cursor(&mut self, mark: u64) {
        match &mut self.backend {
            ComputeBackend::Native(n) => n.mmu.vram_cur = mark,
            ComputeBackend::Shared(s) => s.restore_vram_cursor(mark),
        }
    }

    pub(in crate::nvgpu_exec) fn sys_cursor(&self) -> usize {
        match &self.backend {
            ComputeBackend::Native(_) => 0,
            ComputeBackend::Shared(s) => s.sys_cursor(),
        }
    }

    pub(in crate::nvgpu_exec) fn restore_sys_cursor(&mut self, mark: usize) {
        if let ComputeBackend::Shared(s) = &mut self.backend {
            s.restore_sys_cursor(mark);
        }
    }

    pub fn vram_total_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu
                    .layout
                    .vram_alloc_limit
                    .saturating_sub(n.mmu.layout.vram_alloc_base)
                    >> 20
            }
            ComputeBackend::Shared(s) => s.vram_total_mib(),
        }
    }

    pub fn vram_budget_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu
                    .layout
                    .vram_alloc_limit
                    .saturating_sub(n.mmu.layout.vram_alloc_base)
                    >> 20
            }
            ComputeBackend::Shared(s) => s.vram_budget_mib(),
        }
    }

    pub fn vram_used_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.vram_cur.saturating_sub(n.mmu.layout.vram_alloc_base) >> 20
            }
            ComputeBackend::Shared(s) => s.vram_used_mib(),
        }
    }

    pub fn vram_free_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(n) => {
                n.mmu.layout.vram_alloc_limit.saturating_sub(n.mmu.vram_cur) >> 20
            }
            ComputeBackend::Shared(s) => s.vram_free_mib(),
        }
    }

    pub fn vram_solo_free_mib(&self) -> u64 {
        match &self.backend {
            ComputeBackend::Native(_) => self.vram_free_mib(),
            ComputeBackend::Shared(s) => s.vram_solo_free_mib(),
        }
    }
}
