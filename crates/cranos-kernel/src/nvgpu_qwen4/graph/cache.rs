use crate::cpu;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4_b_kernels as qkb;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    Qwen4GraphSlotKey, select_qwen4_graph_slot,
};
use cranos_runtime::vram_layout::{
    FencePollDecision, GraphBuildPhase, ResumableGraphBuildState, decide_fence_poll,
    remaining_step_budget_ns,
};

use super::super::config::HeadMode;
use super::super::kernels::{GRAPH_CACHE_SLOTS, SLOT_STRIDE};
use super::super::state::{LayerHandoff, NvGpuQwen4, QsaPatch};
use super::super::vram::{ChainBuilder, ChainCheckpoint, wr32, wr64};

pub(in crate::nvgpu_qwen4) struct CachedGraph {
    pub(in crate::nvgpu_qwen4) vram_va: u64,
    pub(in crate::nvgpu_qwen4) sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) moe_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) btok: usize,
    pub(in crate::nvgpu_qwen4) commit: bool,
    pub(in crate::nvgpu_qwen4) head: HeadMode,
    pub(in crate::nvgpu_qwen4) qmd_prof: bool,
    pub(in crate::nvgpu_qwen4) last_use: u64,
    pub(in crate::nvgpu_qwen4) handoffs: Vec<LayerHandoff>,
    pub(in crate::nvgpu_qwen4) tail_first_add: usize,
    pub(in crate::nvgpu_qwen4) tail_first_skip: usize,
    pub(in crate::nvgpu_qwen4) tail_last_slot: usize,
    pub(in crate::nvgpu_qwen4) ple_hpos_off: Option<usize>,
    pub(in crate::nvgpu_qwen4) qsa_patches: Vec<QsaPatch>,
    pub(in crate::nvgpu_qwen4) qsa_sparse_armed: bool,
    pub(in crate::nvgpu_qwen4) qsa_sk_armed: bool,
    pub(in crate::nvgpu_qwen4) prof_names: Vec<&'static str>,
    pub(in crate::nvgpu_qwen4) moe_names: Vec<&'static str>,
}

#[inline]
fn read_ts_ns(ts_sys: &GpuSysBuf, idx: usize) -> u64 {
    ts_sys.read_u64(idx * 16 + 8).unwrap_or(0)
}

pub(in crate::nvgpu_qwen4) struct GraphBuildJob {
    pub(in crate::nvgpu_qwen4) slot: usize,
    pub(super) b_tok: usize,
    pub(super) commit: bool,
    pub(super) head: HeadMode,
    pub(super) qmd_prof: bool,
    tick: u64,
    state: ResumableGraphBuildState,
    pub(super) cb_cp: Option<ChainCheckpoint>,
    pub(super) seg_first_add: usize,
    pub(super) seg_first_skip: usize,
    pub(super) last_combine_slot: usize,
    pub(super) prev_fused_add: Option<usize>,
    pub(super) ple_hpos_off: Option<usize>,
    pub(super) handoffs: Vec<LayerHandoff>,
    pub(super) qsa_patches: Vec<QsaPatch>,
    pub(super) moe_names: Vec<&'static str>,
    pub(super) tail_first_add: usize,
    pub(super) tail_first_skip: usize,
    pub(super) tail_last_slot: usize,
    dma_wait: Option<(u32, u64)>,
}

impl GraphBuildJob {
    pub(in crate::nvgpu_qwen4) fn draining_copy_fence(&self) -> Option<(u32, u64, &'static str)> {
        self.dma_wait
            .map(|(copy_sem, deadline)| (copy_sem, deadline, "q4_graph_dma"))
    }
}

pub(in crate::nvgpu_qwen4) enum GraphSelectOutcome {
    Ready(usize),
    Building(Box<GraphBuildJob>),
}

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

    fn begin_rebuild_graph_slot(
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

    pub(in crate::nvgpu_qwen4) fn record_qmd_prof(
        &mut self,
        slot: usize,
        layer_added: &[bool],
        tail_added: bool,
        b_tok: usize,
    ) {
        let ts_sys = &self.ts_sys;
        let gcap = self.graph_cap;
        let cg = &self.graphs[slot];
        let stats = &mut self.qmd_prof_stats;
        let mut accum_range = |prev: &mut u64,
                               start: usize,
                               end_incl: usize,
                               names: &[&'static str],
                               ts_off: usize| {
            for s in start..=end_incl {
                let ts = read_ts_ns(ts_sys, ts_off + s);
                if ts == 0 {
                    continue;
                }
                if *prev != 0
                    && ts >= *prev
                    && let Some(&name) = names.get(s)
                {
                    stats.record(name, ts - *prev);
                }
                *prev = ts;
            }
        };
        for (i, h) in cg.handoffs.iter().enumerate() {
            let entry = if layer_added[i] {
                h.pre_first_add
            } else {
                h.pre_first_skip
            };
            let mut prev = 0u64;
            accum_range(&mut prev, entry, h.pre_last, &cg.prof_names, 0);
            prev = 0;
            accum_range(
                &mut prev,
                h.shexp_first,
                h.shexp_last_nocache,
                &cg.prof_names,
                0,
            );
            if h.has_gpu_cache {
                let mb = h.layer_idx * 4;
                let end = if h.merged_gu { 2 } else { 3 };
                accum_range(&mut prev, 0, end, &cg.moe_names[mb..mb + 4], gcap + mb);
            }
        }
        let tail_entry = if tail_added {
            cg.tail_first_add
        } else {
            cg.tail_first_skip
        };
        let mut prev = 0u64;
        accum_range(&mut prev, tail_entry, cg.tail_last_slot, &cg.prof_names, 0);
        self.qmd_prof_batches += 1;
        self.qmd_prof_tokens += b_tok as u64;
    }
}
