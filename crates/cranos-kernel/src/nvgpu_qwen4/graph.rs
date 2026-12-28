use crate::cpu;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec::ComputeState;
use crate::{nvgpu_qwen4_b_kernels as qkb, nvgpu_qwen4_v2_kernels as qk2};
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

use super::config::HeadMode;
use super::kernels::{DenseMat, GRAPH_CACHE_SLOTS, HC_COUNT, SLOT_STRIDE, push_mm_dense_qmd};
use super::state::{HcGpu, LayerHandoff, MixerGpu, NvGpuQwen4, QsaPatch};
use super::vram::{ChainBuilder, ChainCheckpoint, wr32, wr64, wrf32};

pub(super) struct CachedGraph {
    pub(super) vram_va: u64,
    pub(super) sys: GpuSysBuf,
    pub(super) moe_sys: GpuSysBuf,
    pub(super) btok: usize,
    pub(super) commit: bool,
    pub(super) head: HeadMode,
    pub(super) qmd_prof: bool,
    pub(super) last_use: u64,
    pub(super) handoffs: Vec<LayerHandoff>,
    pub(super) tail_first_add: usize,
    pub(super) tail_first_skip: usize,
    pub(super) tail_last_slot: usize,
    pub(super) ple_hpos_off: Option<usize>,
    pub(super) qsa_patches: Vec<QsaPatch>,
    pub(super) qsa_sparse_armed: bool,
    pub(super) qsa_sk_armed: bool,
    pub(super) prof_names: Vec<&'static str>,
    pub(super) moe_names: Vec<&'static str>,
}

#[inline]
fn read_ts_ns(ts_sys: &GpuSysBuf, idx: usize) -> u64 {
    ts_sys.read_u64(idx * 16 + 8).unwrap_or(0)
}

pub(super) struct GraphBuildJob {
    pub(super) slot: usize,
    b_tok: usize,
    commit: bool,
    head: HeadMode,
    qmd_prof: bool,
    tick: u64,
    state: ResumableGraphBuildState,
    cb_cp: Option<ChainCheckpoint>,
    seg_first_add: usize,
    seg_first_skip: usize,
    last_combine_slot: usize,
    prev_fused_add: Option<usize>,
    ple_hpos_off: Option<usize>,
    handoffs: Vec<LayerHandoff>,
    qsa_patches: Vec<QsaPatch>,
    moe_names: Vec<&'static str>,
    tail_first_add: usize,
    tail_first_skip: usize,
    tail_last_slot: usize,
    dma_wait: Option<(u32, u64)>,
}

impl GraphBuildJob {
    pub(super) fn draining_copy_fence(&self) -> Option<(u32, u64, &'static str)> {
        self.dma_wait
            .map(|(copy_sem, deadline)| (copy_sem, deadline, "q4_graph_dma"))
    }
}

pub(super) enum GraphSelectOutcome {
    Ready(usize),
    Building(Box<GraphBuildJob>),
}

impl NvGpuQwen4 {
    pub(super) fn begin_select_graph(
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

    pub(super) fn cancel_graph_build(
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
    pub(super) fn select_graph(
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

    pub(super) fn step_graph_build(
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

    pub(super) fn record_qmd_prof(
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

    fn emit_graph_slice(
        &self,
        job: &mut GraphBuildJob,
        layer_lo: usize,
        layer_hi: usize,
        emit_tail: bool,
    ) -> Result<usize, String> {
        let slot = job.slot;
        let b_tok = job.b_tok;
        let commit = job.commit;
        let head = job.head;
        let qmd_prof = job.qmd_prof;
        let bt = b_tok as u32;
        let cm_u: u32 = if commit { bt } else { 0 };
        let dim = self.embed_dim as u32;
        let hc_dim = self.hc_dim as u32;
        let lr = self.hc_low_rank as u32;
        let lo_stride = lr + HC_COUNT as u32;
        let cdim = self.ssm_conv_dim as u32;
        let zdim = self.ssm_d_inner as u32;
        let vocab = self.vocab_size as u32;
        let eps = self.rms_eps;
        let kpool_u = self.idx_kpool as u32;
        let top_pools_u = (self.idx_top_k / self.idx_kpool) as u32;
        let q4k = self.q4k;
        let a = &self.a;
        let sem_va = self.sem_va;
        let dense_q4 = self.dense_q4;
        let gv = self.graphs[slot].vram_va;
        let gsys = &self.graphs[slot].sys;
        let msys = &self.graphs[slot].moe_sys;
        let ts_va = if qmd_prof { self.ts_sys.gpu_va() } else { 0 };

        let cp = job
            .cb_cp
            .take()
            .expect("q4 graph build chain checkpoint missing");
        let mut cb = ChainBuilder::from_checkpoint(gv, gsys, self.graph_cap, ts_va, 0, cp);

        let push_quant = |cb: &mut ChainBuilder<'_>, src: u64, dsum: u64, nblk: u32| -> usize {
            let mut p = [0u8; 36];
            wr64(&mut p, 0, src);
            wr64(&mut p, 8, a.act_qs);
            wr64(&mut p, 16, a.act_ds);
            wr64(&mut p, 24, dsum);
            wr32(&mut p, 32, nblk);
            cb.push(
                &qk2::K_Q4_QUANT_Q8_0_ROWS,
                q4k.quant_q8_rows,
                nblk.div_ceil(4),
                128,
                &p,
            )
        };
        let push_mm_dense = |cb: &mut ChainBuilder<'_>,
                             mat: DenseMat,
                             xqs: u64,
                             xds: u64,
                             xdsum: u64,
                             out: u64,
                             rows: u32,
                             cols: u32,
                             b: u32|
         -> usize {
            push_mm_dense_qmd(cb, q4k.mm, mat, xqs, xds, xdsum, out, rows, cols, b)
        };
        let push_mm_bf16_ex = |cb: &mut ChainBuilder<'_>,
                               w: u64,
                               x: u64,
                               out: u64,
                               w_extra: u64,
                               out_extra: u64,
                               rows: u32,
                               cols: u32,
                               b: u32|
         -> usize {
            if w_extra != 0 || (cols >= 512 && rows < 512) {
                let mut p = [0u8; 52];
                wr64(&mut p, 0, w);
                wr64(&mut p, 8, x);
                wr64(&mut p, 16, out);
                wr64(&mut p, 24, w_extra);
                wr64(&mut p, 32, out_extra);
                wr32(&mut p, 40, rows);
                wr32(&mut p, 44, cols);
                wr32(&mut p, 48, b);
                let gx = rows.div_ceil(2) + u32::from(w_extra != 0);
                cb.push(&qk2::K_MATMUL_BF16_B_SK4, q4k.mm_bf16_b_sk4, gx, 128, &p)
            } else {
                let mut p = [0u8; 36];
                wr64(&mut p, 0, w);
                wr64(&mut p, 8, x);
                wr64(&mut p, 16, out);
                wr32(&mut p, 24, rows);
                wr32(&mut p, 28, cols);
                wr32(&mut p, 32, b);
                cb.push(
                    &qk2::K_MATMUL_BF16_B,
                    q4k.mm_bf16_b,
                    rows.div_ceil(8),
                    128,
                    &p,
                )
            }
        };
        let push_mm_bf16 =
            |cb: &mut ChainBuilder<'_>,
             w: u64,
             x: u64,
             out: u64,
             rows: u32,
             cols: u32,
             b: u32|
             -> usize { push_mm_bf16_ex(cb, w, x, out, 0, 0, rows, cols, b) };
        // Fused dsum inside norm/silu/pre_mix eliminates 240 extra quantize QMDs in Q4_0 mode!
        let push_hc_mix_tail =
            |cb: &mut ChainBuilder<'_>, hc: &HcGpu, out_tap: u64, tap_stride: u32| -> usize {
                let di_slot = push_mm_dense(
                    cb, hc.di, a.act_qs, a.act_ds, a.act_dsum, a.hc_lo, lo_stride, hc_dim, bt,
                );

                let nb_lo = bt * (lr / 32);
                let mut sp = [0u8; 56];
                wr64(&mut sp, 0, a.hc_lo);
                wr64(&mut sp, 8, 0);
                wr64(&mut sp, 16, a.act_qs);
                wr64(&mut sp, 24, a.act_ds);
                wr64(&mut sp, 32, if hc.up.is_q4 { a.act_dsum } else { 0 });
                wr32(&mut sp, 40, lr);
                wr32(&mut sp, 44, lo_stride);
                wr32(&mut sp, 48, bt);
                wrf32(&mut sp, 52, 0.25);
                cb.push(
                    &qkb::K_Q4_HC_LO_SILU_QUANT_B,
                    q4k.hc_lo_silu_q_b,
                    nb_lo.div_ceil(4),
                    128,
                    &sp,
                );

                push_mm_dense(
                    cb, hc.up, a.act_qs, a.act_ds, a.act_dsum, a.hc_gate, hc_dim, lr, bt,
                );

                let nb_dim = bt * (dim / 32);
                let mut mp = [0u8; 68];
                wr64(&mut mp, 0, a.hc_xn);
                wr64(&mut mp, 8, a.hc_gate);
                wr64(&mut mp, 16, a.cur);
                wr64(&mut mp, 24, a.act_qs);
                wr64(&mut mp, 32, a.act_ds);
                wr64(&mut mp, 40, if dense_q4 { a.act_dsum } else { 0 });
                wr64(&mut mp, 48, out_tap);
                wr32(&mut mp, 56, tap_stride);
                wr32(&mut mp, 60, dim);
                wr32(&mut mp, 64, bt);
                cb.push(
                    &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
                    q4k.hc_pre_mix_q_b,
                    nb_dim.div_ceil(4),
                    128,
                    &mp,
                );
                di_slot
            };
        let push_hc_mix = |cb: &mut ChainBuilder<'_>, hc: &HcGpu, out_tap: u64, tap_stride: u32| {
            let mut p = [0u8; 60];
            wr64(&mut p, 0, a.res_hc);
            wr64(&mut p, 8, hc.norm);
            wr64(&mut p, 16, a.hc_xn);
            wr64(&mut p, 24, a.act_qs);
            wr64(&mut p, 32, a.act_ds);
            wr64(&mut p, 40, if hc.di.is_q4 { a.act_dsum } else { 0 });
            wr32(&mut p, 48, dim);
            wr32(&mut p, 52, bt);
            wrf32(&mut p, 56, eps);
            cb.push(&qkb::K_Q4_HC_NORM_QUANT_B, q4k.hc_norm_q_b, bt * 4, 256, &p);
            push_hc_mix_tail(cb, hc, out_tap, tap_stride);
        };
        let push_combine_nq = |cb: &mut ChainBuilder<'_>,
                               bout: u64,
                               miss: u64,
                               extra: u64,
                               egate: u64,
                               w_norm: u64,
                               need_dsum: bool,
                               out_tok0: u32|
         -> usize {
            let mut pa = [0u8; 120];
            wr64(&mut pa, 0, a.res_hc);
            wr64(&mut pa, 8, bout);
            wr64(&mut pa, 16, miss);
            wr64(&mut pa, 24, a.hc_lo);
            wr32(&mut pa, 32, lo_stride);
            wr32(&mut pa, 36, lr);
            wrf32(&mut pa, 40, 0.25);
            wr64(&mut pa, 48, extra);
            wr64(&mut pa, 56, egate);
            wr64(&mut pa, 64, w_norm);
            wr64(&mut pa, 72, a.hc_xn);
            wr64(&mut pa, 80, a.act_qs);
            wr64(&mut pa, 88, a.act_ds);
            wr64(&mut pa, 96, if need_dsum { a.act_dsum } else { 0 });
            wr32(&mut pa, 104, dim);
            wr32(&mut pa, 108, bt);
            wr32(&mut pa, 112, out_tok0);
            wrf32(&mut pa, 116, eps);
            cb.push(
                &qkb::K_Q4_HC_COMBINE_NORM_QUANT_B,
                q4k.hc_combine_nq_b,
                bt * 4,
                256,
                &pa,
            )
        };
        let push_combine =
            |cb: &mut ChainBuilder<'_>, bout: u64, extra: u64, egate: u64| -> usize {
                let mut pa = [0u8; 64];
                wr64(&mut pa, 0, a.res_hc);
                wr64(&mut pa, 8, bout);
                wr64(&mut pa, 16, a.hc_lo);
                wr32(&mut pa, 24, lo_stride);
                wr32(&mut pa, 28, lr);
                wrf32(&mut pa, 32, 0.25);
                // pad @ 36..40 (8-byte alignment for p_extra)
                wr64(&mut pa, 40, extra);
                wr64(&mut pa, 48, egate);
                wr32(&mut pa, 56, dim);
                wr32(&mut pa, 60, bt);
                cb.push(
                    &qkb::K_Q4_HC_COMBINE_B,
                    q4k.hc_combine_b,
                    (bt * dim).div_ceil(128),
                    128,
                    &pa,
                )
            };

        let seg_first_add = &mut job.seg_first_add;
        let seg_first_skip = &mut job.seg_first_skip;
        let handoffs = &mut job.handoffs;
        let qsa_patches = &mut job.qsa_patches;
        let moe_names = &mut job.moe_names;
        let ple_hpos_off = &mut job.ple_hpos_off;
        let last_combine_slot = &mut job.last_combine_slot;
        let prev_fused_add = &mut job.prev_fused_add;

        for il in layer_lo..layer_hi {
            let lg = &self.lgpus[il];
            if let Some(ple) = &lg.ple {
                push_quant(
                    &mut cb,
                    a.ple_sys_va,
                    if dense_q4 { a.act_dsum } else { 0 },
                    bt * (dim / 32),
                );
                push_mm_dense(
                    &mut cb, ple.key, a.act_qs, a.act_ds, a.act_dsum, a.ple_key, hc_dim, dim, bt,
                );
                push_mm_dense(
                    &mut cb, ple.val, a.act_qs, a.act_ds, a.act_dsum, a.ple_val, dim, dim, bt,
                );
                let mut pp = [0u8; 92];
                wr64(&mut pp, 0, a.res_hc);
                wr64(&mut pp, 8, a.ple_key);
                wr64(&mut pp, 16, a.ple_val);
                wr64(&mut pp, 24, ple.nk);
                wr64(&mut pp, 32, ple.nq);
                wr64(&mut pp, 40, ple.nc);
                wr64(&mut pp, 48, ple.conv);
                wr64(&mut pp, 56, a.ple_hist);
                wr64(&mut pp, 64, a.ple_tmp_norm);
                wr32(&mut pp, 72, 0); // patched: hpos
                wr32(&mut pp, 76, dim);
                wr32(&mut pp, 80, bt);
                wr32(&mut pp, 84, cm_u);
                wrf32(&mut pp, 88, eps);
                let ps = cb.push(&qkb::K_Q4_PLE_GATE_CONV_ADD_B, q4k.ple_conv_b, 4, 256, &pp);
                *ple_hpos_off = Some(cb.param_off(ps, 72));
            }

            // Attention / DeltaNet HC mix (+ zero-copy DFlash2 attn_mix.cur tap capture!)
            let (tap_va, tap_stride) = match lg.tap_slot {
                Some(ts) => (a.tap_va + (ts * self.embed_dim * 4) as u64, dim * 5),
                None => (0, 0),
            };
            if let Some(add_slot) = prev_fused_add.take() {
                let di_slot = push_hc_mix_tail(&mut cb, &lg.hc_attn, tap_va, tap_stride);
                let di_va = gv + (di_slot * SLOT_STRIDE) as u64;
                gsys.patch_qmd(add_slot * SLOT_STRIDE, |q| {
                    q.set_dependent(di_va);
                })?;
            } else {
                push_hc_mix(&mut cb, &lg.hc_attn, tap_va, tap_stride);
            }

            match &lg.mixer {
                MixerGpu::DeltaNet {
                    qkvz,
                    ba,
                    conv,
                    dt,
                    a: sa,
                    norm,
                    out,
                    cstate,
                    sstate,
                    save_qkvz,
                    save_conv,
                    save_ba,
                } => {
                    push_mm_dense(
                        &mut cb,
                        *qkvz,
                        a.act_qs,
                        a.act_ds,
                        a.act_dsum,
                        *save_qkvz,
                        cdim + zdim,
                        dim,
                        bt,
                    );
                    push_mm_bf16(&mut cb, *ba, a.cur, *save_ba, 64, dim, bt);
                    let mut cp = [0u8; 60];
                    wr64(&mut cp, 0, *save_qkvz);
                    wr64(&mut cp, 8, *cstate);
                    wr64(&mut cp, 16, *conv);
                    wr64(&mut cp, 24, *save_conv);
                    wr64(&mut cp, 32, a.z_out);
                    wr32(&mut cp, 40, cdim);
                    wr32(&mut cp, 44, zdim);
                    wr32(&mut cp, 48, bt);
                    wr32(&mut cp, 52, cm_u);
                    wrf32(&mut cp, 56, eps);
                    cb.push(
                        &qkb::K_Q4_GDN_CONV_SILU_B,
                        q4k.gdn_conv_b,
                        cdim.div_ceil(128),
                        128,
                        &cp,
                    );

                    let mut gp = [0u8; 92];
                    wr64(&mut gp, 0, *save_conv);
                    wr64(&mut gp, 8, a.z_out);
                    wr64(&mut gp, 16, *save_ba);
                    wr64(&mut gp, 24, *dt);
                    wr64(&mut gp, 32, *sa);
                    wr64(&mut gp, 40, *norm);
                    wr64(&mut gp, 48, *sstate);
                    wr64(&mut gp, 56, a.act_qs);
                    wr64(&mut gp, 64, a.act_ds);
                    wr64(
                        &mut gp,
                        72,
                        if out.is_q4 && bt == 1 { a.act_dsum } else { 0 },
                    );
                    wr32(&mut gp, 80, bt);
                    wr32(&mut gp, 84, cm_u);
                    wrf32(&mut gp, 88, eps);
                    cb.push(&qk2::K_Q4_GDN_STEP_B, q4k.gdn_step_b, 32, 512, &gp);

                    push_mm_dense(
                        &mut cb,
                        *out,
                        a.act_qs,
                        a.act_ds,
                        a.act_dsum,
                        a.block_out,
                        dim,
                        zdim,
                        bt,
                    );
                }
                MixerGpu::Qsa {
                    wqkv,
                    wo,
                    qn,
                    kn,
                    ik_proj,
                    iq_proj,
                    iq_norm,
                    ik_norm,
                    kc,
                    vc,
                    idx_acc,
                    idx_pool,
                    save_k,
                } => {
                    push_mm_bf16(&mut cb, *ik_proj, a.cur, *save_k, 128, dim, bt);
                    let mut ip = [0u8; 64];
                    wr64(&mut ip, 0, *save_k);
                    wr64(&mut ip, 8, *idx_acc);
                    wr64(&mut ip, 16, *idx_pool);
                    wr64(&mut ip, 24, *ik_norm);
                    wr64(&mut ip, 32, a.rope_cos);
                    wr64(&mut ip, 40, a.rope_sin);
                    wr32(&mut ip, 48, 0); // patched: pos0
                    wr32(&mut ip, 52, bt);
                    wr32(&mut ip, 56, cm_u);
                    wrf32(&mut ip, 60, eps);
                    let idx_slot = cb.push(
                        &qkb::K_Q4_IDX_POOL_UPDATE_B,
                        q4k.idx_pool_upd_b,
                        1,
                        128,
                        &ip,
                    );

                    push_mm_dense(
                        &mut cb, *wqkv, a.act_qs, a.act_ds, a.act_dsum, a.q_full, 9216, dim, bt,
                    );

                    let mut np = [0u8; 92];
                    wr64(&mut np, 0, a.q_full);
                    wr64(&mut np, 8, a.q_full + (8192 * 4) as u64);
                    wr64(&mut np, 16, a.q_full + (8704 * 4) as u64);
                    wr64(&mut np, 24, *qn);
                    wr64(&mut np, 32, *kn);
                    wr64(&mut np, 40, a.q_out);
                    wr64(&mut np, 48, *kc);
                    wr64(&mut np, 56, *vc);
                    wr64(&mut np, 64, a.rope_cos);
                    wr64(&mut np, 72, a.rope_sin);
                    wr32(&mut np, 80, 0); // patched: pos0
                    wr32(&mut np, 84, bt);
                    wrf32(&mut np, 88, eps);
                    let nr_slot = cb.push(
                        &qkb::K_Q4_QSA_NORM_ROPE_KV_B,
                        q4k.qsa_norm_rope_b,
                        bt * 18,
                        256,
                        &np,
                    );

                    // Parallel in-chain GPU sparse indexer (bypassed when pos0 + bt <= 2048).
                    let idx_q_slot =
                        push_mm_bf16(&mut cb, *iq_proj, a.cur, a.idx_q_raw, 512, dim, bt);
                    let mut sp = [0u8; 68];
                    wr64(&mut sp, 0, a.idx_q_raw);
                    wr64(&mut sp, 8, *iq_norm);
                    wr64(&mut sp, 16, *idx_pool);
                    wr64(&mut sp, 24, a.rope_cos);
                    wr64(&mut sp, 32, a.rope_sin);
                    wr64(&mut sp, 40, a.idx_scores);
                    wr32(&mut sp, 48, self.max_pools as u32);
                    wr32(&mut sp, 52, 0); // patched: pos0
                    wr32(&mut sp, 56, 1); // patched: n_pool_max
                    wr32(&mut sp, 60, bt);
                    wrf32(&mut sp, 64, eps);
                    let idx_sc_slot =
                        cb.push(&qkb::K_Q4_IDX_SCORE_POOLS_B, q4k.idx_score_b, bt, 128, &sp);

                    let mut tp = [0u8; 44];
                    wr64(&mut tp, 0, a.idx_scores);
                    wr32(&mut tp, 8, self.max_pools as u32);
                    // pad @ 12..16 (8-byte alignment for p_sel!)
                    wr64(&mut tp, 16, a.idx_sel);
                    wr32(&mut tp, 24, self.sel_stride as u32);
                    wr32(&mut tp, 28, 0); // patched: pos0
                    wr32(&mut tp, 32, top_pools_u);
                    wr32(&mut tp, 36, kpool_u);
                    wr32(&mut tp, 40, bt);
                    let idx_top_slot =
                        cb.push(&qkb::K_Q4_IDX_TOP_POOLS_B, q4k.idx_top_b, bt, 256, &tp);

                    let mut ap = [0u8; 84];
                    wr64(&mut ap, 0, a.q_out);
                    wr64(&mut ap, 8, a.q_full);
                    wr64(&mut ap, 16, *kc);
                    wr64(&mut ap, 24, *vc);
                    wr64(&mut ap, 32, a.act_qs);
                    wr64(&mut ap, 40, a.act_ds);
                    wr64(
                        &mut ap,
                        48,
                        if wo.is_q4 && bt == 1 { a.act_dsum } else { 0 },
                    );
                    wr64(&mut ap, 56, 0); // patched: sel_idx (0 dense / idx_sel sparse)
                    wr32(&mut ap, 64, self.sel_stride as u32);
                    wr32(&mut ap, 68, 0); // patched: pos0
                    wr32(&mut ap, 72, top_pools_u);
                    wr32(&mut ap, 76, kpool_u);
                    wr32(&mut ap, 80, bt);
                    let att_slot = cb.push(
                        &qkb::K_Q4_QSA_ATTN_F16_HD256_B,
                        q4k.qsa_attn_b,
                        bt * 16,
                        256,
                        &ap,
                    );
                    // Cross-CTA split-K (sk=8, 128 CTAs reusing dead `a.hc_xn`) armed for B=1 seq_len >= 512.
                    let (sk_part_slot, sk_sel_off, sk_pos_off) = if bt == 1 {
                        let mut skp = [0u8; 56];
                        wr64(&mut skp, 0, a.q_out);
                        wr64(&mut skp, 8, *kc);
                        wr64(&mut skp, 16, *vc);
                        wr64(&mut skp, 24, a.hc_xn);
                        wr64(&mut skp, 32, 0); // patched: sel_idx
                        wr32(&mut skp, 40, 0); // patched: pos0
                        wr32(&mut skp, 44, top_pools_u);
                        wr32(&mut skp, 48, kpool_u);
                        wr32(&mut skp, 52, 3); // sk = 8
                        let sp_slot = cb.push(
                            &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_PART,
                            q4k.qsa_attn_sk_part,
                            16 * 8,
                            256,
                            &skp,
                        );
                        let mut skr = [0u8; 44];
                        wr64(&mut skr, 0, a.hc_xn);
                        wr64(&mut skr, 8, a.q_full);
                        wr64(&mut skr, 16, a.act_qs);
                        wr64(&mut skr, 24, a.act_ds);
                        wr64(&mut skr, 32, if wo.is_q4 { a.act_dsum } else { 0 });
                        wr32(&mut skr, 40, 3); // sk = 8
                        cb.push(
                            &qkb::K_Q4_QSA_ATTN_F16_HD256_SK_REDUCE,
                            q4k.qsa_attn_sk_reduce,
                            16,
                            32,
                            &skr,
                        );
                        (
                            Some(sp_slot),
                            cb.param_off(sp_slot, 32),
                            cb.param_off(sp_slot, 40),
                        )
                    } else {
                        (None, 0, 0)
                    };
                    let wo_slot = push_mm_dense(
                        &mut cb,
                        *wo,
                        a.act_qs,
                        a.act_ds,
                        a.act_dsum,
                        a.block_out,
                        dim,
                        4096,
                        bt,
                    );

                    // Wire initially dense + single-CTA (nr_slot -> att_slot -> wo_slot).
                    let att_va = gv + (att_slot * SLOT_STRIDE) as u64;
                    let wo_va = gv + (wo_slot * SLOT_STRIDE) as u64;
                    gsys.patch_qmd(nr_slot * SLOT_STRIDE, |q| {
                        q.set_dependent(att_va);
                    })?;
                    if sk_part_slot.is_some() {
                        gsys.patch_qmd(att_slot * SLOT_STRIDE, |q| {
                            q.set_dependent(wo_va);
                        })?;
                    }
                    qsa_patches.push(QsaPatch {
                        norm_rope_slot: nr_slot,
                        idx_q_slot,
                        idx_sc_slot,
                        idx_top_slot,
                        attn_slot: att_slot,
                        sk_part_slot,
                        idx_pos_off: cb.param_off(idx_slot, 48),
                        norm_pos_off: cb.param_off(nr_slot, 80),
                        idx_sc_pos_off: cb.param_off(idx_sc_slot, 52),
                        idx_top_pos_off: cb.param_off(idx_top_slot, 28),
                        attn_sel_off: cb.param_off(att_slot, 56),
                        attn_pos_off: cb.param_off(att_slot, 68),
                        sk_sel_off,
                        sk_pos_off,
                    });
                }
            }

            // Fuse attention residual combine with FFN HC per-stream RMSNorm + Q8_0 quant (-40 drains/step).
            push_combine_nq(
                &mut cb,
                a.block_out,
                0,
                0,
                0,
                lg.hc_ffn.norm,
                lg.hc_ffn.di.is_q4,
                0,
            );
            push_hc_mix_tail(&mut cb, &lg.hc_ffn, a.cur_sys_va, dim);
            push_mm_bf16_ex(
                &mut cb,
                lg.router,
                a.cur,
                a.router,
                lg.shexp_inp,
                a.shexp_scalar,
                256,
                dim,
                bt,
            );
            let mut rp = [0u8; 28];
            wr64(&mut rp, 0, a.router);
            wr64(&mut rp, 8, a.top_idx_sys_va);
            wr64(&mut rp, 16, a.top_w_sys_va);
            wr32(&mut rp, 24, bt);
            cb.push(
                &qkb::K_Q4_ROUTER_TOP8_SOFTMAX_B,
                q4k.router_top8_b,
                bt,
                256,
                &rp,
            );
            let pre_last = cb.end_segment();
            gsys.patch_qmd(pre_last * SLOT_STRIDE, |q| {
                q.set_release0(sem_va, 0);
            })?;

            // ASYNC shared-expert segment (chains directly into 4 dynamic sysmem MoE QMDs if cached!).
            let shexp_first = push_mm_dense(
                &mut cb,
                lg.shexp_gu,
                a.act_qs,
                a.act_ds,
                a.act_dsum,
                a.shexp_gu,
                1024,
                dim,
                bt,
            );
            let nb_sh = bt * 16;
            let mut swp = [0u8; 52];
            wr64(&mut swp, 0, a.shexp_gu);
            wr64(&mut swp, 8, a.shexp_qs);
            wr64(&mut swp, 16, a.shexp_ds);
            wr64(&mut swp, 24, 0);
            wr64(&mut swp, 32, a.block_out);
            wr32(&mut swp, 40, (bt * dim) / 4);
            wr32(&mut swp, 44, 512);
            wr32(&mut swp, 48, bt);
            cb.push(
                &qk2::K_Q4_SWIGLU_INTERLEAVED_QUANT,
                q4k.swiglu_ilv_q,
                nb_sh.div_ceil(4),
                128,
                &swp,
            );
            push_mm_dense(
                &mut cb,
                lg.shexp_d,
                a.shexp_qs,
                a.shexp_ds,
                0,
                a.shexp_out,
                dim,
                512,
                bt,
            );
            let shexp_last = cb.end_segment();

            let (mut g_cta, mut u_cta, mut d_cta) = (0u32, 0u32, 0u32);
            if lg.has_gpu_cache {
                let moff = il * 4 * SLOT_STRIDE;
                let mslice = msys.slice(moff, 4 * SLOT_STRIDE);
                let mts_va = if qmd_prof {
                    ts_va + ((self.graph_cap + il * 4) * 16) as u64
                } else {
                    0
                };
                let mut mcb = ChainBuilder::with_prof(
                    mslice.gpu_va(),
                    &mslice,
                    4,
                    mts_va,
                    (self.graph_cap + il * 4) as u32,
                );
                let merged_gu = lg.gate_ty == lg.up_ty;
                let (gb, gp, gnsb, grpc) = q4k.moe_gu(lg.gate_ty, dim);
                g_cta = 512u32.div_ceil(grpc);
                let mut gup = [0u8; 52];
                wr64(&mut gup, 0, a.slot_g_sys_va);
                wr64(&mut gup, 8, a.slot_mask_sys_va);
                wr64(&mut gup, 16, a.act_qs);
                wr64(&mut gup, 24, a.act_ds);
                wr64(&mut gup, 32, a.moe_gate);
                wr32(&mut gup, 40, 512);
                wr32(&mut gup, 44, gnsb);
                wr32(&mut gup, 48, bt);
                mcb.push(gb, gp, g_cta, 128, &gup);

                if merged_gu {
                    u_cta = g_cta;
                } else {
                    let (ub, up, unsb, urpc) = q4k.moe_gu(lg.up_ty, dim);
                    u_cta = 512u32.div_ceil(urpc);
                    wr64(&mut gup, 0, a.slot_u_sys_va);
                    wr64(&mut gup, 32, a.moe_up);
                    wr32(&mut gup, 44, unsb);
                    mcb.push(ub, up, u_cta, 128, &gup);
                }

                let mut sqp = [0u8; 52];
                wr64(&mut sqp, 0, a.moe_gate);
                wr64(&mut sqp, 8, a.moe_up);
                wr64(&mut sqp, 16, a.moe_qs);
                wr64(&mut sqp, 24, a.moe_ds);
                wr64(&mut sqp, 32, a.slot_mask_sys_va);
                wr32(&mut sqp, 40, 512);
                wr32(&mut sqp, 44, bt);
                wr32(&mut sqp, 48, 1); // patched: hit_cnt
                mcb.push(
                    &qk2::K_Q4_SILU_MUL_QUANT_SLOT,
                    q4k.silu_mul_q_slot,
                    (bt * 16).div_ceil(4),
                    128,
                    &sqp,
                );

                let (db, dp, dnsb, drpc) = q4k.moe_dn(lg.down_ty, 512);
                d_cta = dim.div_ceil(drpc);
                let mut dnp = [0u8; 60];
                wr64(&mut dnp, 0, a.slot_d_sys_va);
                wr64(&mut dnp, 8, a.slot_mask_sys_va);
                wr64(&mut dnp, 16, a.slot_tokw_sys_va);
                wr64(&mut dnp, 24, a.moe_qs);
                wr64(&mut dnp, 32, a.moe_ds);
                wr64(&mut dnp, 40, a.block_out);
                wr32(&mut dnp, 48, dim);
                wr32(&mut dnp, 52, dnsb);
                wr32(&mut dnp, 56, bt);
                mcb.push(db, dp, d_cta, 128, &dnp);
                mcb.check()?;
                let last_idx = if merged_gu { 2 } else { 3 };
                if qmd_prof {
                    moe_names[il * 4..il * 4 + last_idx + 1]
                        .copy_from_slice(&mcb.names[..=last_idx]);
                }
                mslice.patch_qmd(last_idx * SLOT_STRIDE, |q| {
                    q.set_release0(sem_va, 0);
                })?;
                gsys.patch_qmd(shexp_last * SLOT_STRIDE, |q| {
                    q.set_dependent(mslice.gpu_va());
                })?;
            } else {
                gsys.patch_qmd(shexp_last * SLOT_STRIDE, |q| {
                    q.set_release0(sem_va, 0);
                })?;
            }

            handoffs.push(LayerHandoff {
                layer_idx: il,
                has_gpu_cache: lg.has_gpu_cache,
                merged_gu: lg.has_gpu_cache && lg.gate_ty == lg.up_ty,
                g_cta,
                u_cta,
                d_cta,
                pre_first_add: *seg_first_add,
                pre_first_skip: *seg_first_skip,
                pre_last,
                shexp_first,
                shexp_last_nocache: shexp_last,
            });

            // Fuse optional CPU-miss add + FFN residual combine + next layer/tail HC RMSNorm + Q8_0 (-40 hit / -80 miss drains/step).
            let next_fuse = match self.lgpus.get(il + 1) {
                Some(next) if next.ple.is_none() => {
                    Some((next.hc_attn.norm, next.hc_attn.di.is_q4, 0u32))
                }
                None if head != HeadMode::None => {
                    let tok0 = if head == HeadMode::Last { bt - 1 } else { 0 };
                    Some((a.out_hc_norm, false, tok0))
                }
                _ => None,
            };
            if let Some((w_norm, need_dsum, tok0)) = next_fuse {
                *seg_first_add = push_combine_nq(
                    &mut cb,
                    a.block_out,
                    a.moe_out_sys_va,
                    a.shexp_out,
                    a.shexp_scalar,
                    w_norm,
                    need_dsum,
                    tok0,
                );
                *last_combine_slot = push_combine_nq(
                    &mut cb,
                    a.block_out,
                    0,
                    a.shexp_out,
                    a.shexp_scalar,
                    w_norm,
                    need_dsum,
                    tok0,
                );
                *seg_first_skip = *last_combine_slot;
                *prev_fused_add = Some(*seg_first_add);
            } else {
                let mut ad = [0u8; 20];
                wr64(&mut ad, 0, a.block_out);
                wr64(&mut ad, 8, a.moe_out_sys_va);
                wr32(&mut ad, 16, bt * dim);
                *seg_first_add = cb.push(
                    &qk2::K_Q4_F32_ADD_B,
                    q4k.f32_add_b,
                    (bt * dim).div_ceil(128),
                    128,
                    &ad,
                );
                *last_combine_slot =
                    push_combine(&mut cb, a.block_out, a.shexp_out, a.shexp_scalar);
                *seg_first_skip = *last_combine_slot;
            }
        }

        if !emit_tail {
            cb.check_err()?;
            job.cb_cp = Some(cb.into_checkpoint());
            return Ok(0);
        }

        // Tail: optional output_hc + 248,320-row lm_head + batched argmax.
        let tail_first_add = *seg_first_add;
        let tail_first_skip = *seg_first_skip;
        let tail_last_slot = match head {
            HeadMode::None => *last_combine_slot,
            HeadMode::Last | HeadMode::All => {
                let (b_head, res_off) = if head == HeadMode::Last {
                    (1u32, ((b_tok - 1) * self.hc_dim * 4) as u64)
                } else {
                    (bt, 0u64)
                };
                if let Some(add_slot) = prev_fused_add.take() {
                    let down_slot =
                        push_mm_bf16(&mut cb, a.out_hc_down, a.hc_xn, a.hc_lo, lr, hc_dim, b_head);
                    let down_va = gv + (down_slot * SLOT_STRIDE) as u64;
                    gsys.patch_qmd(add_slot * SLOT_STRIDE, |q| {
                        q.set_dependent(down_va);
                    })?;
                } else {
                    let mut onp = [0u8; 60];
                    wr64(&mut onp, 0, a.res_hc + res_off);
                    wr64(&mut onp, 8, a.out_hc_norm);
                    wr64(&mut onp, 16, a.hc_xn);
                    wr64(&mut onp, 24, a.act_qs);
                    wr64(&mut onp, 32, a.act_ds);
                    wr64(&mut onp, 40, 0);
                    wr32(&mut onp, 48, dim);
                    wr32(&mut onp, 52, b_head);
                    wrf32(&mut onp, 56, eps);
                    cb.push(
                        &qkb::K_Q4_HC_NORM_QUANT_B,
                        q4k.hc_norm_q_b,
                        b_head * 4,
                        256,
                        &onp,
                    );
                    push_mm_bf16(&mut cb, a.out_hc_down, a.hc_xn, a.hc_lo, lr, hc_dim, b_head);
                }
                let nb_lo = b_head * (lr / 32);
                let mut osp = [0u8; 56];
                wr64(&mut osp, 0, a.hc_lo);
                wr64(&mut osp, 8, a.hc_lo_silu);
                wr64(&mut osp, 16, a.act_qs);
                wr64(&mut osp, 24, a.act_ds);
                wr64(&mut osp, 32, 0);
                wr32(&mut osp, 40, lr);
                wr32(&mut osp, 44, lr);
                wr32(&mut osp, 48, b_head);
                wrf32(&mut osp, 52, 0.25);
                cb.push(
                    &qkb::K_Q4_HC_LO_SILU_QUANT_B,
                    q4k.hc_lo_silu_q_b,
                    nb_lo.div_ceil(4),
                    128,
                    &osp,
                );
                push_mm_bf16(
                    &mut cb,
                    a.out_hc_up,
                    a.hc_lo_silu,
                    a.hc_gate,
                    hc_dim,
                    lr,
                    b_head,
                );
                let nb_dim = b_head * (dim / 32);
                let mut omp = [0u8; 68];
                wr64(&mut omp, 0, a.hc_xn);
                wr64(&mut omp, 8, a.hc_gate);
                wr64(&mut omp, 16, a.cur);
                wr64(&mut omp, 24, a.act_qs);
                wr64(&mut omp, 32, a.act_ds);
                wr64(&mut omp, 40, if a.lm_head.is_q4 { a.act_dsum } else { 0 });
                wr64(&mut omp, 48, 0);
                wr32(&mut omp, 56, 0);
                wr32(&mut omp, 60, dim);
                wr32(&mut omp, 64, b_head);
                cb.push(
                    &qkb::K_Q4_HC_PRE_MIX_QUANT_B,
                    q4k.hc_pre_mix_q_b,
                    nb_dim.div_ceil(4),
                    128,
                    &omp,
                );
                push_mm_dense(
                    &mut cb, a.lm_head, a.act_qs, a.act_ds, a.act_dsum, a.logits, vocab, dim,
                    b_head,
                );
                let mut amp = [0u8; 24];
                wr64(&mut amp, 0, a.logits);
                wr64(&mut amp, 8, a.argmax_sys_va);
                wr32(&mut amp, 16, vocab);
                wr32(&mut amp, 20, b_head);
                cb.push(&qkb::K_Q4_ARGMAX_F32_B, q4k.argmax_b, b_head, 256, &amp)
            }
        };
        cb.check()?;
        gsys.patch_qmd(tail_last_slot * SLOT_STRIDE, |q| {
            q.set_release0(sem_va, 0);
        })?;

        let gbytes = cb.count * SLOT_STRIDE;
        job.tail_first_add = tail_first_add;
        job.tail_first_skip = tail_first_skip;
        job.tail_last_slot = tail_last_slot;
        job.cb_cp = Some(cb.into_checkpoint());
        Ok(gbytes)
    }
}
