use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_dflash2::NvGpuDFlash2;
use crate::nvgpu_exec::{self, ComputeState};
use crate::nvgpu_qwen4_cache::ExpertVramCache;
use crate::{cpu, kprintln};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use cranos_llm::{
    GgmlType, MoeDispatchScratch, ParallelRunner, Qwen4ExpModel, Qwen4ExpState,
    Qwen4GroupedMoeScratch, Qwen4MoeScratch,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::QmdProfTable;
use cranos_runtime::nvgpu_host_hotpath::{
    Qwen4DrafterProf, Qwen4ProfSnapshot, Qwen4StatusSnapshot, write_qmd_prof_json_into,
    write_qwen4_prof_line_into, write_qwen4_status_line_into,
};
use cranos_runtime::vram_layout::{
    CacheLimit, GPU_STATE_RESET_CHUNK_BYTES, GpuStateResetPhase, GpuStateResetState,
    ResumableBatchState, SHARED_CACHE_HEADROOM_MIB, shared_cache_limit_mib,
};

use super::config::{
    BatchLogitsMode, CFG_CACHE_MIB, CFG_DFLASH_DRAFT_MAX, CFG_DFLASH_ENABLED, CFG_MTP_DRAFT_MAX,
    CFG_MTP_ENABLED, CFG_QMD_PROF, HeadMode,
};
use super::graph::CachedGraph;
use super::kernels::{DenseMat, MAX_BATCH, Q4Kernels};

#[derive(Clone, Copy)]
pub(super) struct HcGpu {
    pub(super) norm: u64,
    pub(super) di: DenseMat,
    pub(super) up: DenseMat,
}

#[derive(Clone, Copy)]
pub(super) struct PleGpu {
    pub(super) key: DenseMat,
    pub(super) val: DenseMat,
    pub(super) nk: u64,
    pub(super) nq: u64,
    pub(super) nc: u64,
    pub(super) conv: u64,
}

#[derive(Clone, Copy)]
pub(super) enum MixerGpu {
    DeltaNet {
        qkvz: DenseMat,
        ba: u64,
        conv: u64,
        dt: u64,
        a: u64,
        norm: u64,
        out: DenseMat,
        cstate: u64,
        sstate: u64,
        save_qkvz: u64,
        save_conv: u64,
        save_ba: u64,
    },
    Qsa {
        wqkv: DenseMat,
        wo: DenseMat,
        qn: u64,
        kn: u64,
        ik_proj: u64,
        iq_proj: u64,
        iq_norm: u64,
        ik_norm: u64,
        kc: u64,
        vc: u64,
        idx_acc: u64,
        idx_pool: u64,
        save_k: u64,
    },
}

#[derive(Clone, Copy)]
pub(super) struct LayerGpu {
    pub(super) hc_attn: HcGpu,
    pub(super) hc_ffn: HcGpu,
    pub(super) ple: Option<PleGpu>,
    pub(super) mixer: MixerGpu,
    pub(super) router: u64,
    pub(super) shexp_inp: u64,
    pub(super) shexp_gu: DenseMat,
    pub(super) shexp_d: DenseMat,
    pub(super) gate_ty: GgmlType,
    pub(super) up_ty: GgmlType,
    pub(super) down_ty: GgmlType,
    pub(super) has_gpu_cache: bool,
    pub(super) tap_slot: Option<usize>,
}

pub(super) struct ActAddrs {
    pub(super) res_hc: u64,
    pub(super) hc_xn: u64,
    pub(super) hc_lo: u64,
    pub(super) hc_lo_silu: u64,
    pub(super) hc_gate: u64,
    pub(super) cur: u64,
    pub(super) block_out: u64,
    pub(super) ple_key: u64,
    pub(super) ple_val: u64,
    pub(super) ple_hist: u64,
    pub(super) ple_tmp_norm: u64,
    pub(super) z_out: u64,
    pub(super) q_full: u64,
    pub(super) q_out: u64,
    pub(super) idx_q_raw: u64,
    pub(super) idx_scores: u64,
    pub(super) idx_sel: u64,
    pub(super) router: u64,
    pub(super) moe_gate: u64,
    pub(super) moe_up: u64,
    pub(super) moe_qs: u64,
    pub(super) moe_ds: u64,
    pub(super) shexp_gu: u64,
    pub(super) shexp_qs: u64,
    pub(super) shexp_ds: u64,
    pub(super) shexp_out: u64,
    pub(super) shexp_scalar: u64,
    pub(super) act_qs: u64,
    pub(super) act_ds: u64,
    pub(super) act_dsum: u64,
    pub(super) tap_va: u64,
    pub(super) logits: u64,
    pub(super) rope_cos: u64,
    pub(super) rope_sin: u64,
    pub(super) out_hc_norm: u64,
    pub(super) out_hc_down: u64,
    pub(super) out_hc_up: u64,
    pub(super) lm_head: DenseMat,
    pub(super) emb_sys_va: u64,
    pub(super) ple_sys_va: u64,
    pub(super) cur_sys_va: u64,
    pub(super) moe_out_sys_va: u64,
    pub(super) top_idx_sys_va: u64,
    pub(super) top_w_sys_va: u64,
    pub(super) argmax_sys_va: u64,
    pub(super) slot_g_sys_va: u64,
    pub(super) slot_u_sys_va: u64,
    pub(super) slot_d_sys_va: u64,
    pub(super) slot_mask_sys_va: u64,
    pub(super) slot_tokw_sys_va: u64,
}

pub(super) struct LayerHandoff {
    pub(super) layer_idx: usize,
    pub(super) has_gpu_cache: bool,
    pub(super) merged_gu: bool,
    pub(super) g_cta: u32,
    pub(super) u_cta: u32,
    pub(super) d_cta: u32,
    pub(super) pre_first_add: usize,
    pub(super) pre_first_skip: usize,
    pub(super) pre_last: usize,
    pub(super) shexp_first: usize,
    pub(super) shexp_last_nocache: usize,
}

pub(super) struct QsaPatch {
    pub(super) norm_rope_slot: usize,
    pub(super) idx_q_slot: usize,
    pub(super) idx_sc_slot: usize,
    pub(super) idx_top_slot: usize,
    pub(super) attn_slot: usize,
    pub(super) sk_part_slot: Option<usize>,
    pub(super) idx_pos_off: usize,
    pub(super) norm_pos_off: usize,
    pub(super) idx_sc_pos_off: usize,
    pub(super) idx_top_pos_off: usize,
    pub(super) attn_sel_off: usize,
    pub(super) attn_pos_off: usize,
    pub(super) sk_sel_off: usize,
    pub(super) sk_pos_off: usize,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Qwen4Prof {
    pub(super) tokens: u64,
    pub(super) batches: u64,
    pub(super) emb_ns: u64,
    pub(super) patch_dma_ns: u64,
    pub(super) gpu_pre_ns: u64,
    pub(super) overlap_cpu_ns: u64,
    pub(super) overlap_wait_ns: u64,
    pub(super) tail_ns: u64,
    pub(super) commit_ns: u64,
    pub(super) gpu_only_layers: u64,
    pub(super) total_layers: u64,
    pub(super) sparse_tokens: u64,
    pub(super) rebuilds: u64,
}

pub(super) struct MtpRuntime {
    pub(super) state: Qwen4ExpState,
    pub(super) hc_dim: usize,
    pub(super) pos: usize,
    pub(super) has_prev: bool,
    pub(super) h_prev: Vec<f32>,
    pub(super) h_tmp: Vec<f32>,
    pub(super) cur: Vec<f32>,
    pub(super) saved_acc: Vec<f32>,
    pub(super) pending_h: Vec<f32>,
    pub(super) pending_toks: [u32; MAX_BATCH],
    pub(super) pending_btok: usize,
    pub(super) sync_toks: Vec<u32>,
    pub(super) sync_h: Vec<f32>,
    pub(super) head_built: bool,
    pub(super) draft_calls: u64,
    pub(super) draft_ns: u64,
    pub(super) observe_ns: u64,
}

impl MtpRuntime {
    pub(super) fn new(m: &Qwen4ExpModel<'_>) -> Self {
        let c = &m.config;
        Self {
            state: Qwen4ExpState::new_mtp(c),
            hc_dim: c.hc_dim,
            pos: 0,
            has_prev: false,
            h_prev: vec![0.0; c.hc_dim],
            h_tmp: vec![0.0; c.hc_dim],
            cur: vec![0.0; c.embed_dim],
            saved_acc: vec![0.0; c.idx_head_dim],
            pending_h: vec![0.0; MAX_BATCH * c.hc_dim],
            pending_toks: [0; MAX_BATCH],
            pending_btok: 0,
            sync_toks: Vec::with_capacity(MAX_BATCH),
            sync_h: Vec::with_capacity(MAX_BATCH * c.hc_dim),
            head_built: false,
            draft_calls: 0,
            draft_ns: 0,
            observe_ns: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.state.reset();
        self.pos = 0;
        self.has_prev = false;
        self.pending_btok = 0;
        self.sync_toks.clear();
        self.sync_h.clear();
    }

    pub(super) fn observe_step(
        model: &Qwen4ExpModel<'_>,
        state: &mut Qwen4ExpState,
        cursor: (&mut usize, &mut bool, &mut [f32]),
        tok: u32,
        h: &[f32],
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        let (pos, has_prev, h_prev) = cursor;
        if *has_prev {
            model
                .mtp_step_hidden(tok, h_prev, *pos, state, runner, None)
                .map_err(String::from)?;
            *pos += 1;
        }
        h_prev.copy_from_slice(h);
        *has_prev = true;
        Ok(())
    }

    pub(super) fn flush_sync(
        &mut self,
        model: &Qwen4ExpModel<'_>,
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        if self.sync_toks.is_empty() {
            return Ok(());
        }
        let t0 = cpu::now_nanos();
        let hc_dim = self.hc_dim;
        for (i, &tok) in self.sync_toks.iter().enumerate() {
            let off = i * hc_dim;
            Self::observe_step(
                model,
                &mut self.state,
                (&mut self.pos, &mut self.has_prev, &mut self.h_prev),
                tok,
                &self.sync_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.sync_toks.clear();
        self.sync_h.clear();
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }

    pub(super) fn observe_pending(
        &mut self,
        model: &Qwen4ExpModel<'_>,
        tokens: &[u32],
        count: usize,
        runner: &dyn ParallelRunner,
    ) -> Result<(), String> {
        let t0 = cpu::now_nanos();
        let hc_dim = self.hc_dim;
        for (i, &tok) in tokens.iter().take(count).enumerate() {
            let off = i * hc_dim;
            Self::observe_step(
                model,
                &mut self.state,
                (&mut self.pos, &mut self.has_prev, &mut self.h_prev),
                tok,
                &self.pending_h[off..off + hc_dim],
                runner,
            )?;
        }
        self.observe_ns += cpu::now_nanos().saturating_sub(t0);
        Ok(())
    }
}

pub(super) struct Qwen4BatchJob {
    pub(super) tokens: [u32; MAX_BATCH],
    pub(super) b_tok: usize,
    pub(super) pos0: usize,
    pub(super) mode: BatchLogitsMode,
    pub(super) commit: bool,
    pub(super) inject_skip: usize,
    pub(super) head: HeadMode,
    pub(super) has_ple: bool,
    pub(super) hpos_start: usize,
    pub(super) any_sparse: bool,
    pub(super) n_pool_max: usize,
    pub(super) spec_budget: usize,
    pub(super) work_ns: u64,
    pub(super) progress: ResumableBatchState,
    pub(super) g_slot: usize,
    pub(super) qmd_prof: bool,
    pub(super) gv: u64,
    pub(super) gsys: Option<GpuSysBuf>,
    pub(super) msys: Option<GpuSysBuf>,
    pub(super) tail_first_add: usize,
    pub(super) tail_first_skip: usize,
    pub(super) tail_last_slot: usize,
    pub(super) n_handoffs: usize,
    pub(super) prev_had_cpu_miss: bool,
    pub(super) layer_added: [bool; 48],
}

pub(super) struct NvGpuQwen4 {
    pub(super) n_layers: usize,
    pub(super) dense_q4: bool,
    pub(super) embed_dim: usize,
    pub(super) hc_dim: usize,
    pub(super) hc_low_rank: usize,
    pub(super) ssm_conv_dim: usize,
    pub(super) ssm_d_inner: usize,
    pub(super) vocab_size: usize,
    pub(super) max_seq_len: usize,
    pub(super) max_pools: usize,
    pub(super) sel_stride: usize,
    pub(super) idx_top_k: usize,
    pub(super) idx_kpool: usize,
    pub(super) rms_eps: f32,
    pub(super) upload_ms: u64,
    pub(super) base_vram_mib: u64,
    pub(super) last_venus_clients: usize,
    pub(super) vram_used_mib: u64,
    pub(super) q4k: Q4Kernels,
    pub(super) sem_va: u64,
    pub(super) lgpus: Vec<LayerGpu>,
    pub(super) a: ActAddrs,
    pub(super) cache: Box<ExpertVramCache>,
    pub(super) dflash: Option<Box<NvGpuDFlash2>>,
    pub(super) mtp: Option<MtpRuntime>,
    pub(super) prof: Qwen4Prof,
    pub(super) state_slab_va: u64,
    pub(super) state_slab_bytes: usize,
    pub(super) token_history: Vec<u32>,
    pub(super) ple_hist_pos: usize,
    // Pending un-committed speculative verification batch coordinates.
    pub(super) pending_pos0: usize,
    pub(super) pending_hpos: usize,
    pub(super) pending_btok: usize,
    // Multi-slot LRU QMD pipeline cache keyed by `(btok, commit, head, qmd_prof)`.
    pub(super) graph_cap: usize,
    pub(super) graph_lru_tick: u64,
    pub(super) graphs: Vec<CachedGraph>,
    // Optional 4-word RELEASE1 hardware GPU nanosecond timestamp buffer (24 KiB host RAM, zero overhead when off).
    pub(super) ts_sys: GpuSysBuf,
    pub(super) ts_cap: usize,
    pub(super) qmd_prof_batches: u64,
    pub(super) qmd_prof_tokens: u64,
    pub(super) qmd_prof_stats: QmdProfTable,
    // Small 72-QMD selective state commit pipeline (`commit_batch(k_acc)`), cached after first build.
    pub(super) commit_sys: GpuSysBuf,
    pub(super) commit_vram_va: u64,
    pub(super) commit_cap: usize,
    pub(super) commit_built: bool,
    pub(super) commit_last_slot: usize,
    pub(super) commit_ple_hpos_off: Option<usize>,
    pub(super) commit_ku_offs: Vec<usize>,
    pub(super) commit_qsa_offs: Vec<usize>,
    // Coherent sysmem handoff buffers.
    pub(super) emb_sys: GpuSysBuf,
    pub(super) ple_sys: GpuSysBuf,
    pub(super) cur_sys: GpuSysBuf,
    pub(super) moe_out_sys: GpuSysBuf,
    pub(super) top_idx_sys: GpuSysBuf,
    pub(super) top_w_sys: GpuSysBuf,
    pub(super) argmax_sys: GpuSysBuf,
    pub(super) exp_desc_sys: GpuSysBuf,
    // Reusable CPU scratch (zero per-token alloc!).
    pub(super) patch_copies: Vec<(u64, u64, usize)>,
    pub(super) moe_dispatch: Box<MoeDispatchScratch>,
    pub(super) moe_scratch: Qwen4MoeScratch,
    pub(super) grouped_scratch: Qwen4GroupedMoeScratch,
    pub(super) cur_host: Vec<f32>,
    pub(super) moe_host: Vec<f32>,
    // In-flight resumable forward batch yielding Core 0 between layer windows.
    pub(super) active_batch: Option<Qwen4BatchJob>,
    // In-flight chunked GPU state reset yielding Core 0 between 4 MiB VRAM zeroing slices.
    pub(super) pending_reset: Option<GpuStateResetState>,
    // One-shot diagnostic flag recording requested vs actual SMP worker count on first CPU miss.
    pub(super) logged_cpu_workers: bool,
}

pub(super) static ACTIVE_FLAG: AtomicBool = AtomicBool::new(false);
pub(super) static LAST_RECONCILED_VENUS_CLIENTS: AtomicUsize = AtomicUsize::new(usize::MAX);
pub(super) static mut ACTIVE_Q4: Option<Box<NvGpuQwen4>> = None;

pub(super) fn apply_shared_vram_budget(g: &mut NvGpuQwen4, st: &mut ComputeState, vc: usize) {
    let manual_mib = CFG_CACHE_MIB.load(Ordering::Relaxed) as u64;
    let cap = shared_cache_limit_mib(
        st.vram_total_mib(),
        vc,
        g.base_vram_mib,
        SHARED_CACHE_HEADROOM_MIB,
        (manual_mib > 0).then_some(manual_mib),
    );
    g.cache.set_limit_reclaim(st, CacheLimit::MaxMib(cap));
    g.last_venus_clients = vc;
    g.vram_used_mib = st.vram_used_mib();
    LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
    kprintln!(
        "[nvgpu-qwen4] dynamic shared VRAM budget: venus_clients={} budget={}MiB cache={} slots ({}MiB) used={}MiB free={}MiB",
        vc,
        st.vram_budget_mib(),
        g.cache.stats.total_slots,
        g.cache.stats.total_mib,
        g.vram_used_mib,
        st.vram_free_mib()
    );
}

/// Adjusts shared-card expert cache slabs whenever the number of open Venus clients changes,
/// freeing 256 MiB slabs via `CardGive` when apps open and reclaiming solo VRAM when apps close.
pub fn reconcile_shared_vram_budget() {
    if !ACTIVE_FLAG.load(Ordering::Acquire) {
        return;
    }
    let vc = crate::gpu_bridge::active_venus_client_count();
    if vc == LAST_RECONCILED_VENUS_CLIENTS.load(Ordering::Relaxed) {
        return;
    }
    if !nvgpu_exec::is_shared_compute_ready() {
        return;
    }
    let Some(g) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return;
    };
    if g.active_batch
        .as_ref()
        .is_some_and(|job| !job.progress.can_reconcile_vram())
        || g.pending_reset.is_some()
    {
        return;
    }
    if vc == g.last_venus_clients {
        LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
        return;
    }
    let _ = nvgpu_exec::with_compute(|st| {
        if st.is_shared_card() {
            apply_shared_vram_budget(g, st, vc);
        }
        Ok(())
    });
}

impl NvGpuQwen4 {
    pub(super) fn dflash_ready(&self) -> bool {
        CFG_DFLASH_ENABLED.load(Ordering::Relaxed) && self.dflash.is_some()
    }

    pub(super) fn mtp_ready(&self) -> bool {
        !self.dflash_ready() && CFG_MTP_ENABLED.load(Ordering::Relaxed) && self.mtp.is_some()
    }
}

pub fn is_active() -> bool {
    ACTIVE_FLAG.load(Ordering::Acquire)
}

pub fn has_dflash() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|g| g.dflash_ready() || g.mtp_ready())
    }
}

pub fn dflash_max_draft() -> usize {
    let cfg = CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed);
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref().map_or(0, |g| {
            if g.dflash_ready() {
                g.dflash.as_ref().map_or(0, |d| d.max_draft.min(cfg))
            } else if g.mtp_ready() {
                CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed)
            } else {
                0
            }
        })
    }
}

pub fn dflash_win_cap() -> usize {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .and_then(|g| g.dflash.as_ref())
            .map_or(0, |d| d.win_cap)
    }
}

pub fn reset_prof() {
    if let Some(g) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        g.prof = Qwen4Prof::default();
        g.qmd_prof_batches = 0;
        g.qmd_prof_tokens = 0;
        g.qmd_prof_stats.clear();
        if let Some(mtp) = g.mtp.as_mut() {
            mtp.draft_calls = 0;
            mtp.draft_ns = 0;
            mtp.observe_ns = 0;
        }
        g.cache.stats.reset_counters();
        if let Some(df) = g.dflash.as_mut() {
            df.reset_prof();
        }
    }
}

pub fn qmd_prof_json() -> String {
    let enabled = CFG_QMD_PROF.load(Ordering::Relaxed);
    let Some(g) = (unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }) else {
        let mut out = String::with_capacity(96);
        write_qmd_prof_json_into(&mut out, enabled, false, 0, 0, &[]);
        return out;
    };
    let n = g.qmd_prof_stats.len();
    let mut out = String::with_capacity(128 + n * 96);
    g.qmd_prof_stats.write_json_into(
        &mut out,
        enabled,
        true,
        g.qmd_prof_batches,
        g.qmd_prof_tokens,
    );
    out
}

pub fn prof_line() -> Option<String> {
    let g = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() }?;
    let t = g.prof.tokens.max(1);
    let hit_x10 = (g.cache.stats.hit_rate_pct() * 10.0) as u32;
    let all_gpu_pct = (g.prof.gpu_only_layers * 100)
        .checked_div(g.prof.total_layers)
        .unwrap_or(0);
    let drafter = if let Some(df) = g.dflash.as_ref() {
        let dc = df.draft_calls.max(1);
        Qwen4DrafterProf::DFlash2 {
            is_q4: df.is_q4,
            inj_us: df.inject_ns / (t * 1000),
            dft_us: df.draft_ns / (dc * 1000),
            calls: df.draft_calls,
        }
    } else if let Some(mtp) = g.mtp.as_ref()
        && (mtp.draft_calls > 0 || mtp.observe_ns > 0)
    {
        let dc = mtp.draft_calls.max(1);
        Qwen4DrafterProf::Mtp {
            k: CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed),
            obs_us: mtp.observe_ns / (t * 1000),
            dft_us: mtp.draft_ns / (dc * 1000),
            calls: mtp.draft_calls,
        }
    } else {
        Qwen4DrafterProf::None
    };
    let snap = Qwen4ProfSnapshot {
        dense_q4: g.dense_q4,
        hits: g.cache.stats.hits,
        misses: g.cache.stats.misses,
        hit_x10,
        promotions: g.cache.stats.promotions,
        inflight_misses: g.cache.stats.inflight_misses,
        all_gpu_pct,
        total_slots: g.cache.stats.total_slots,
        total_mib: g.cache.stats.total_mib,
        emb_us: g.prof.emb_ns / (t * 1000),
        dma_us: g.prof.patch_dma_ns / (t * 1000),
        pre_us: g.prof.gpu_pre_ns / (t * 1000),
        cpu_us: g.prof.overlap_cpu_ns / (t * 1000),
        wait_us: g.prof.overlap_wait_ns / (t * 1000),
        tail_us: g.prof.tail_ns / (t * 1000),
        commit_us: g.prof.commit_ns / (t * 1000),
        batches: g.prof.batches,
        rebuilds: g.prof.rebuilds,
        sparse_tokens: g.prof.sparse_tokens,
        drafter,
    };
    let mut out = String::with_capacity(280);
    write_qwen4_prof_line_into(&mut out, &snap);
    Some(out)
}

pub fn status_line() -> String {
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_Q4)).as_ref() } {
        let hit_x10 = (m.cache.stats.hit_rate_pct() * 10.0) as u32;
        let snap = Qwen4StatusSnapshot {
            n_layers: m.n_layers,
            dense_q4: m.dense_q4,
            total_slots: m.cache.stats.total_slots,
            total_mib: m.cache.stats.total_mib,
            hit_x10,
            dflash2: m.dflash.as_ref().map(|df| (df.is_q4, df.vram_mib)),
            max_seq_len: m.max_seq_len,
            vram_used_mib: m.vram_used_mib,
            upload_ms: m.upload_ms,
        };
        let mut out = String::with_capacity(144);
        write_qwen4_status_line_into(&mut out, &snap);
        out
    } else {
        String::from("inactive")
    }
}

pub fn unload_active() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let mut old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(mut g) = old.take() {
        let _ = nvgpu_exec::with_compute(|st| {
            g.cache.flush_pending(st);
            Ok(())
        });
        // Drop every `GpuSysBuf` (`Arc<SharedMemory>`) BEFORE resetting/returning the shared arena.
        drop(g);
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-qwen4] unloaded hybrid GPU weights and reclaimed VRAM");
    }
}

/// Detaches any active hybrid Qwen4 handle without issuing blocking shared-card `CardGive` RPCs.
/// Native GSP rewinds its VRAM watermark immediately; shared-card teardown is performed
/// asynchronously by `mem::begin_release_model_arena` (`CardClose`).
pub fn detach_active_for_async_unload() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let old = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take() };
    if let Some(mut g) = old {
        if nvgpu_exec::is_compute_ready() {
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    g.cache.flush_pending(st);
                }
                Ok(())
            });
            drop(g);
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    st.reset_model_arena();
                }
                Ok(())
            });
            kprintln!("[nvgpu-qwen4] unloaded native hybrid GPU weights and reclaimed VRAM");
        } else {
            drop(g);
            kprintln!("[nvgpu-qwen4] detached shared hybrid GPU weights for async teardown");
        }
    }
}

pub(crate) fn clear_active_for_reupload() {
    ACTIVE_FLAG.store(false, Ordering::Release);
    LAST_RECONCILED_VENUS_CLIENTS.store(usize::MAX, Ordering::Release);
    unsafe {
        let _ = (*core::ptr::addr_of_mut!(ACTIVE_Q4)).take();
    }
}

pub(super) fn step_reset_state_inner(
    m: &mut NvGpuQwen4,
    st: &mut ComputeState,
    reset: &mut GpuStateResetState,
    tick_t0: u64,
    budget_ns: u64,
) -> Result<bool, String> {
    if matches!(reset.phase(), GpuStateResetPhase::FlushPending) {
        m.cache.flush_pending(st);
        reset.finish_flush();
        if reset.should_yield_after_chunk(cpu::now_nanos().saturating_sub(tick_t0), budget_ns) {
            return Ok(false);
        }
    }
    let primary_va = m.state_slab_va;
    let drafter_va = m.dflash.as_ref().map_or(0, |df| df.kv_slab_range().0);
    while let Some(slice) = reset.next_zero_slice() {
        let base_va = if slice.is_drafter {
            drafter_va
        } else {
            primary_va
        };
        if base_va != 0 {
            st.zero_vram_range(base_va + slice.offset as u64, slice.len)?;
        }
        reset.advance_zero(slice.len);
        if reset.should_yield_after_chunk(cpu::now_nanos().saturating_sub(tick_t0), budget_ns) {
            return Ok(false);
        }
    }
    Ok(reset.is_done())
}

/// Arms an asynchronous, frame-budgeted GPU state reset in O(1) without stalling Core 0.
/// Repeated calls coalesce into a single reset; the VRAM zeroing drains incrementally via
/// [`step_reset_state`] (and is enforced before any [`step_forward_batch`] executes).
pub fn request_reset_state() {
    if let Some(m) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        m.active_batch = None;
        m.token_history.clear();
        m.ple_hist_pos = 0;
        m.pending_btok = 0;
        if let Some(mtp) = m.mtp.as_mut() {
            mtp.reset();
        }
        let drafter_bytes = if let Some(df) = m.dflash.as_mut() {
            df.reset_host_cursors();
            df.kv_slab_range().1
        } else {
            0
        };
        m.pending_reset = Some(GpuStateResetState::new(
            m.state_slab_bytes,
            drafter_bytes,
            GPU_STATE_RESET_CHUNK_BYTES,
        ));
    }
}

/// Returns `true` while a chunked GPU state reset is waiting to finish zeroing VRAM slabs.
pub fn has_pending_reset() -> bool {
    unsafe {
        (*core::ptr::addr_of!(ACTIVE_Q4))
            .as_ref()
            .is_some_and(|m| m.pending_reset.is_some())
    }
}

/// Advances any pending GPU state reset for up to `budget_ns` nanoseconds, releasing
/// `nvgpu_exec::with_compute` cleanly on yield. Returns `Ok(true)` once reset is complete.
pub fn step_reset_state(budget_ns: u64) -> Result<bool, String> {
    let Some(m) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return Ok(true);
    };
    let Some(mut reset) = m.pending_reset.take() else {
        return Ok(true);
    };
    let tick_t0 = cpu::now_nanos();
    let res = nvgpu_exec::with_compute(|st| {
        step_reset_state_inner(m, st, &mut reset, tick_t0, budget_ns)
    });
    match res {
        Ok(true) => Ok(true),
        Ok(false) => {
            m.pending_reset = Some(reset);
            Ok(false)
        }
        Err(e) => {
            if !nvgpu_exec::is_shared_compute_lost() {
                m.pending_reset = Some(reset);
            }
            Err(e)
        }
    }
}

/// Aborts any in-flight resumable GPU forward batch without blocking Core 0. Returns `true` if a
/// committing batch had already mutated GPU recurrent/KV state and a chunked state reset was armed.
pub fn abort_active_batch() -> bool {
    let Some(g) = (unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() }) else {
        return false;
    };
    let Some(mut job) = g.active_batch.take() else {
        return false;
    };
    let outcome = job.progress.abort();
    if outcome.requires_gpu_state_reset {
        request_reset_state();
        true
    } else {
        g.token_history.truncate(job.pos0);
        if !job.commit {
            g.pending_btok = 0;
        }
        false
    }
}
