use alloc::string::String;
use alloc::vec::Vec;

use crate::cpu;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4_b_kernels as qkb;
use cranos_runtime::vram_layout::{
    FencePollDecision, GraphBuildPhase, ResumableGraphBuildState, decide_fence_poll,
    remaining_step_budget_ns,
};

use super::super::super::config::HeadMode;
use super::super::super::kernels::SLOT_STRIDE;
use super::super::super::state::NvGpuQwen4;
use super::super::super::vram::{ChainBuilder, wr32, wr64};
use super::types::GraphBuildJob;

impl NvGpuQwen4 {
    pub(super) fn begin_rebuild_graph_slot(
        &mut self,
        slot: usize,
        b_tok: usize,
        commit: bool,
        head: HeadMode,
        qmd_prof: bool,
        tick: u64,
    ) -> GraphBuildJob {
        let bt = b_tok as u32;
        let dim = self.embed_dim as u32;
        let gv = self.graphs[slot].vram_va;
        let gsys = self.graphs[slot].sys.clone();
        let ts_va = if qmd_prof { self.ts_sys.gpu_va() } else { 0 };
        let prof_names_buf = core::mem::take(&mut self.graphs[slot].prof_names);
        let mut cb =
            ChainBuilder::with_prof_reusing(gv, &gsys, self.graph_cap, ts_va, 0, prof_names_buf);
        let init_slot = {
            let mut p = [0u8; 24];
            wr64(&mut p, 0, self.a.emb_sys_va);
            wr64(&mut p, 8, self.a.res_hc);
            wr32(&mut p, 16, dim);
            wr32(&mut p, 20, bt);
            cb.push(
                &qkb::K_Q4_INIT_HC_B,
                self.q4k.init_hc_b,
                (bt * dim).div_ceil(128),
                128,
                &p,
            )
        };
        let mut handoffs = core::mem::take(&mut self.graphs[slot].handoffs);
        handoffs.clear();
        let mut qsa_patches = core::mem::take(&mut self.graphs[slot].qsa_patches);
        qsa_patches.clear();
        let mut moe_names = core::mem::take(&mut self.graphs[slot].moe_names);
        moe_names.clear();
        if qmd_prof {
            moe_names.resize(self.n_layers * 4, "");
        }
        // Mark victim slot invalid until the incremental build + DMA finishes.
        self.graphs[slot].btok = 0;
        GraphBuildJob {
            slot,
            b_tok,
            commit,
            head,
            qmd_prof,
            tick,
            state: ResumableGraphBuildState::new(self.lgpus.len()),
            cb_cp: Some(cb.into_checkpoint()),
            seg_first_add: init_slot,
            seg_first_skip: init_slot,
            last_combine_slot: 0,
            prev_fused_add: None,
            ple_hpos_off: None,
            handoffs,
            qsa_patches,
            moe_names,
            tail_first_add: 0,
            tail_first_skip: 0,
            tail_last_slot: 0,
            dma_wait: None,
        }
    }

    pub(in crate::nvgpu_qwen4) fn step_graph_build(
        &mut self,
        st: &mut ComputeState,
        job: &mut GraphBuildJob,
        tick_t0: u64,
        budget_ns: u64,
    ) -> Result<Option<usize>, String> {
        loop {
            match job.state.phase() {
                GraphBuildPhase::Layers {
                    next_layer,
                    total_layers,
                } => {
                    let rem = remaining_step_budget_ns(
                        cpu::now_nanos().saturating_sub(tick_t0),
                        budget_ns,
                    );
                    let max_chunk = if budget_ns == u64::MAX { 48 } else { 8 };
                    let chunk = job.state.next_layer_chunk(rem, max_chunk);
                    let hi = (next_layer + chunk).min(total_layers);
                    let t_chunk = cpu::now_nanos();
                    let _ = self.emit_graph_slice(job, next_layer, hi, false)?;
                    job.state.record_layers_done(
                        hi - next_layer,
                        cpu::now_nanos().saturating_sub(t_chunk),
                    );
                    if job
                        .state
                        .should_yield(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                    {
                        return Ok(None);
                    }
                }
                GraphBuildPhase::Tail => {
                    let gbytes = self.emit_graph_slice(job, 0, 0, true)?;
                    let gv = self.graphs[job.slot].vram_va;
                    let gsys = &self.graphs[job.slot].sys;
                    let msys = &self.graphs[job.slot].moe_sys;
                    gsys.flush(0, gbytes);
                    msys.flush(0, self.n_layers * 4 * SLOT_STRIDE);
                    let copy_sem = st.dma_copy_batch_async(&[(gv, gsys.gpu_va(), gbytes)])?;
                    job.dma_wait = Some((copy_sem, cpu::now_nanos().saturating_add(4_000_000_000)));
                    job.state.finish_tail_submit_dma();
                }
                GraphBuildPhase::DmaWait => {
                    if let Some((copy_sem, deadline)) = job.dma_wait {
                        if !st.poll_copy_sem_with_deadline(copy_sem, deadline, "q4_graph_dma")? {
                            if decide_fence_poll(
                                cpu::now_nanos().saturating_sub(tick_t0),
                                budget_ns,
                            ) == FencePollDecision::YieldPending
                            {
                                return Ok(None);
                            }
                            core::hint::spin_loop();
                            continue;
                        }
                        job.dma_wait = None;
                    }
                    let cg = &mut self.graphs[job.slot];
                    cg.btok = job.b_tok;
                    cg.commit = job.commit;
                    cg.head = job.head;
                    cg.qmd_prof = job.qmd_prof;
                    cg.last_use = job.tick;
                    cg.handoffs = core::mem::take(&mut job.handoffs);
                    cg.tail_first_add = job.tail_first_add;
                    cg.tail_first_skip = job.tail_first_skip;
                    cg.tail_last_slot = job.tail_last_slot;
                    cg.ple_hpos_off = job.ple_hpos_off;
                    cg.qsa_patches = core::mem::take(&mut job.qsa_patches);
                    cg.qsa_sparse_armed = false;
                    cg.qsa_sk_armed = false;
                    cg.prof_names = job.cb_cp.take().map_or_else(Vec::new, |cp| cp.names);
                    cg.moe_names = core::mem::take(&mut job.moe_names);
                    self.prof.rebuilds += 1;
                    job.state.finish_dma();
                    return Ok(Some(job.slot));
                }
                GraphBuildPhase::Done => return Ok(Some(job.slot)),
            }
        }
    }
}
