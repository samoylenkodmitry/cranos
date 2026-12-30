use crate::nvgpu_exec;

use super::types::{DenseStage, DenseUploadJob};

impl DenseUploadJob {
    /// True while waiting on an asynchronous GPU-service `CardTake`/`CardGive` RPC.
    pub fn is_waiting_card_rpc(&self) -> bool {
        self.waiting_card_rpc
    }

    pub fn progress(&self) -> (usize, usize) {
        let total = self.n_layers + 2;
        let done = match self.stage {
            DenseStage::ResetArena
            | DenseStage::MapArena { .. }
            | DenseStage::AllocSlab { .. }
            | DenseStage::UploadBaseF32 { .. }
            | DenseStage::ZeroKv { .. } => 0,
            DenseStage::UploadBase { .. } => 1,
            DenseStage::UploadLayer { li, .. } => 1 + li,
            DenseStage::UploadStreamItems { idx, .. } => {
                let n = self.stream_items.len().max(1);
                1 + (idx.saturating_mul(self.n_layers) / n)
            }
            DenseStage::BuildGraph | DenseStage::CloseWindow => self.n_layers + 1,
            DenseStage::Finished => total,
        };
        (done, total)
    }

    pub(in super::super) fn stage_label(&self) -> &'static str {
        match self.stage {
            DenseStage::ResetArena => "reset_arena",
            DenseStage::MapArena { .. } => "map_arena",
            DenseStage::AllocSlab { idx: 0, .. } => "alloc_raw_stage",
            DenseStage::AllocSlab { idx: 1, .. } => "alloc_w_slab",
            DenseStage::AllocSlab { idx: 2, .. } => "alloc_kv_slab",
            DenseStage::AllocSlab { idx: 3, .. } => "alloc_act_slab",
            DenseStage::AllocSlab { idx: 4, .. } => "alloc_argmax_sys",
            DenseStage::AllocSlab { .. } => "alloc_graph_sys",
            DenseStage::UploadBaseF32 { .. } => "upload_base_f32",
            DenseStage::ZeroKv { .. } => "zero_kv",
            DenseStage::UploadBase { .. } => "upload_base_q8",
            DenseStage::UploadLayer { .. } => "upload_layer",
            DenseStage::UploadStreamItems { .. } => "upload_stream",
            DenseStage::BuildGraph => "build_graph",
            DenseStage::CloseWindow => "close_window",
            DenseStage::Finished => "finished",
        }
    }

    pub(in super::super) fn note_substep(&mut self, label: &'static str, dt_ns: u64) {
        let us = dt_ns / 1_000;
        if us > self.max_substep_us {
            self.max_substep_us = us;
            self.max_substep = label;
        }
    }

    /// Suppresses synchronous `close_weights_window` / `reset_model_arena` in `Drop` when
    /// shared-card teardown is handed to asynchronous `mem::begin_release_model_arena`.
    pub fn detach_for_async_reclaim(&mut self) {
        self.allocated = false;
    }
}

impl Drop for DenseUploadJob {
    fn drop(&mut self) {
        if self.boosted && !self.finished {
            nvgpu_exec::set_compute_boost(false);
        }
        if self.allocated && !self.finished {
            let _ = nvgpu_exec::with_compute(|st| {
                st.close_weights_window();
                st.reset_model_arena();
                Ok(())
            });
        }
    }
}
