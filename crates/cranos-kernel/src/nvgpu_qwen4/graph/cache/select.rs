use alloc::boxed::Box;
use alloc::string::String;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    Qwen4GraphSlotKey, select_qwen4_graph_slot,
};

use super::super::super::config::HeadMode;
use super::super::super::kernels::GRAPH_CACHE_SLOTS;
use super::super::super::state::NvGpuQwen4;
use super::types::{GraphBuildJob, GraphSelectOutcome};

impl NvGpuQwen4 {
    pub(in crate::nvgpu_qwen4) fn begin_select_graph(
        &mut self,
        b_tok: usize,
        commit: bool,
        head: HeadMode,
        qmd_prof: bool,
    ) -> GraphSelectOutcome {
        self.graph_lru_tick += 1;
        let tick = self.graph_lru_tick;
        let mut keys = [Qwen4GraphSlotKey {
            btok: 0,
            commit: false,
            head_tag: 0,
            qmd_prof: false,
            last_use: 0,
        }; GRAPH_CACHE_SLOTS];
        let count = self.graphs.len().min(GRAPH_CACHE_SLOTS);
        for (dst, cg) in keys.iter_mut().zip(self.graphs.iter()).take(count) {
            *dst = Qwen4GraphSlotKey {
                btok: cg.btok,
                commit: cg.commit,
                head_tag: cg.head as u8,
                qmd_prof: cg.qmd_prof,
                last_use: cg.last_use,
            };
        }
        match select_qwen4_graph_slot(&keys[..count], b_tok, commit, head as u8, qmd_prof) {
            Ok(idx) => {
                self.graphs[idx].last_use = tick;
                GraphSelectOutcome::Ready(idx)
            }
            Err(victim) => GraphSelectOutcome::Building(Box::new(
                self.begin_rebuild_graph_slot(victim, b_tok, commit, head, qmd_prof, tick),
            )),
        }
    }

    pub(in crate::nvgpu_qwen4) fn cancel_graph_build(
        &mut self,
        mut job: GraphBuildJob,
    ) -> Option<(u32, u64, &'static str)> {
        let fence = job.draining_copy_fence();
        if let Some(cg) = self.graphs.get_mut(job.slot) {
            cg.btok = 0;
            cg.handoffs = job.handoffs;
            cg.qsa_patches = job.qsa_patches;
            cg.moe_names = job.moe_names;
            if let Some(cp) = job.cb_cp.take() {
                cg.prof_names = cp.names;
            }
        }
        fence
    }

    #[expect(dead_code)]
    pub(in crate::nvgpu_qwen4) fn select_graph(
        &mut self,
        st: &mut ComputeState,
        b_tok: usize,
        commit: bool,
        head: HeadMode,
        qmd_prof: bool,
    ) -> Result<usize, String> {
        match self.begin_select_graph(b_tok, commit, head, qmd_prof) {
            GraphSelectOutcome::Ready(idx) => Ok(idx),
            GraphSelectOutcome::Building(mut job) => {
                let t0 = cpu::now_nanos();
                loop {
                    if let Some(slot) = self.step_graph_build(st, &mut job, t0, u64::MAX)? {
                        return Ok(slot);
                    }
                }
            }
        }
    }
}
