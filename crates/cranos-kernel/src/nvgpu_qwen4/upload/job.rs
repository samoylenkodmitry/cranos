use crate::nvgpu_dflash2::{DFlash2UploadJob, NvGpuDFlash2};
use crate::nvgpu_exec;
use crate::nvgpu_llm::UploadStep;
use crate::nvgpu_qwen4_cache::{ExpertCacheBuildJob, ExpertVramCache};
use crate::{cpu, kprintln, mem};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_llm::Qwen4ExpModel;
use cranos_runtime::vram_layout::{CacheLimit, SHARED_CACHE_HEADROOM_MIB, shared_cache_limit_mib};

use super::super::config::{HeadMode, Qwen4ConfigSnapshot, get_config};
use super::super::graph::GraphSelectOutcome;
use super::super::kernels::Q4Kernels;
use super::super::state::{
    ACTIVE_FLAG, ACTIVE_Q4, LAST_RECONCILED_VENUS_CLIENTS, LayerGpu, NvGpuQwen4,
    clear_active_for_reupload,
};
use super::super::vram::check_compat;
use super::stages::{Q4_ZERO_STEP_BYTES, Q4Slabs, Q4UploadStage};

/// Stepped uploader for hybrid `Qwen4-35B-A3B` (`qwen4exp`), companion `DFlash2`, and `ExpertVramCache`.
pub struct Qwen4UploadJob {
    pub(super) t0: u64,
    pub(super) cfg: Qwen4ConfigSnapshot,
    pub(super) n_layers: usize,
    pub(super) effective_max_seq: usize,
    pub(super) arena_pa: u64,
    pub(super) arena_cap: usize,
    pub(super) arena_gpu_va: u64,
    pub(super) q4k: Option<Q4Kernels>,
    pub(super) slabs: Option<Box<Q4Slabs>>,
    pub(super) lgpus: Vec<LayerGpu>,
    pub(super) dflash: Option<Box<NvGpuDFlash2>>,
    pub(super) cache: Option<Box<ExpertVramCache>>,
    pub(super) base_vram_mib: u64,
    pub(super) last_venus_clients: usize,
    pub(super) stage: Q4UploadStage,
    pub(super) waiting_card_rpc: bool,
    pub(super) boosted: bool,
    pub(super) allocated: bool,
    pub(super) finished: bool,
}

impl Qwen4UploadJob {
    #[inline(never)]
    fn start(m: &Qwen4ExpModel<'_>) -> Result<Option<Box<Self>>, String> {
        if let Some(reason) = check_compat(m) {
            kprintln!("[nvgpu-qwen4] skipping GPU offload: {}", reason);
            return Ok(None);
        }
        let cfg = get_config();
        let (arena_pa, arena_cap) = if let Some(w) = mem::model_weights_window() {
            (w.hpa(), w.bytes() as usize)
        } else {
            mem::model_arena_cap_range()
        };
        Ok(Some(Box::new(Self {
            t0: cpu::now_nanos(),
            cfg,
            n_layers: m.config.n_layers,
            effective_max_seq: m.config.max_seq_len,
            arena_pa,
            arena_cap,
            arena_gpu_va: 0,
            q4k: None,
            slabs: None,
            lgpus: Vec::with_capacity(m.config.n_layers),
            dflash: None,
            cache: None,
            base_vram_mib: 0,
            last_venus_clients: 0,
            stage: Q4UploadStage::ResetArena,
            waiting_card_rpc: false,
            boosted: false,
            allocated: false,
            finished: false,
        })))
    }

    /// True while awaiting an asynchronous GPU-service `CardTake`/`CardGive` RPC reply.
    pub fn is_waiting_card_rpc(&self) -> bool {
        self.waiting_card_rpc
    }

    pub fn progress(&self) -> (usize, usize) {
        let total = self.n_layers + 6;
        let done = match &self.stage {
            Q4UploadStage::ResetArena | Q4UploadStage::UploadKernels { .. } => 0,
            Q4UploadStage::AllocSlabs(_)
            | Q4UploadStage::ZeroState { .. }
            | Q4UploadStage::ZeroKv { .. } => 1,
            Q4UploadStage::UploadBase | Q4UploadStage::UploadLmHead { .. } => 2,
            Q4UploadStage::UploadLayer { li, .. } => 2 + *li,
            Q4UploadStage::DFlash2Disk(_)
            | Q4UploadStage::DFlash2Start
            | Q4UploadStage::DFlash2Upload(_) => self.n_layers + 3,
            Q4UploadStage::CacheStart
            | Q4UploadStage::CacheBuild(_)
            | Q4UploadStage::CacheResize(_) => self.n_layers + 4,
            Q4UploadStage::Finish | Q4UploadStage::PrewarmGraphs { .. } => self.n_layers + 5,
            Q4UploadStage::Done => total,
        };
        (done, total)
    }

    pub fn step(&mut self, m: &Qwen4ExpModel<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        self.waiting_card_rpc = false;
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        // Handle async NVMe streaming of DFlash2 outside `nvgpu_exec::with_compute` so the GPU isn't locked.
        if let Q4UploadStage::DFlash2Disk(loader) = &mut self.stage {
            if loader.poll(budget_ns) {
                self.stage = Q4UploadStage::DFlash2Start;
            }
            let (done, total) = self.progress();
            return Ok(UploadStep::Pending { done, total });
        }

        let res: Result<Option<Box<NvGpuQwen4>>, String> = nvgpu_exec::with_compute(|st| {
            if self.boosted {
                st.set_perf_boost(true);
            }
            loop {
                match core::mem::replace(&mut self.stage, Q4UploadStage::Done) {
                    Q4UploadStage::Done => return Ok(None),
                    Q4UploadStage::ResetArena => {
                        if !st.step_reset_model_arena(true)? {
                            self.waiting_card_rpc = true;
                            self.stage = Q4UploadStage::ResetArena;
                            return Ok(None);
                        }
                        st.set_perf_boost(true);
                        self.boosted = true;
                        self.stage = Q4UploadStage::UploadKernels {
                            addrs: Vec::with_capacity(Q4Kernels::BLOBS.len()),
                        };
                    }
                    Q4UploadStage::UploadKernels { mut addrs } => {
                        match Q4Kernels::upload_step(st, &mut addrs, deadline)? {
                            Some(q4k) => {
                                self.q4k = Some(q4k);
                                let alloc = self.prepare_slab_alloc(st, m)?;
                                self.stage = Q4UploadStage::AllocSlabs(alloc);
                            }
                            None => {
                                self.stage = Q4UploadStage::UploadKernels { addrs };
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::AllocSlabs(mut alloc) => {
                        match self.step_alloc_slabs(st, m, &mut alloc, deadline)? {
                            Some(slabs) => {
                                self.slabs = Some(slabs);
                                self.stage = Q4UploadStage::ZeroState { off: 0 };
                            }
                            None => {
                                self.waiting_card_rpc = alloc.waiting;
                                self.stage = Q4UploadStage::AllocSlabs(alloc);
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::ZeroState { mut off } => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        if off < slabs.state_total {
                            off = st.step_zero_vram_range(
                                slabs.state_slab_va,
                                slabs.state_total,
                                off,
                                Q4_ZERO_STEP_BYTES,
                            )?;
                        }
                        self.stage = if off >= slabs.state_total {
                            Q4UploadStage::ZeroKv { off: 0 }
                        } else {
                            Q4UploadStage::ZeroState { off }
                        };
                    }
                    Q4UploadStage::ZeroKv { mut off } => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        let kv_tot = slabs.kv_total as usize;
                        if off < kv_tot {
                            off = st.step_zero_vram_range(
                                slabs.kv_slab_va,
                                kv_tot,
                                off,
                                Q4_ZERO_STEP_BYTES,
                            )?;
                        }
                        self.stage = if off >= kv_tot {
                            Q4UploadStage::UploadBase
                        } else {
                            Q4UploadStage::ZeroKv { off }
                        };
                    }
                    Q4UploadStage::UploadBase => {
                        self.stage = self.upload_base_weights(st, m)?;
                    }
                    Q4UploadStage::UploadLmHead { r_done } => {
                        self.stage = self.step_upload_lm_head(st, m, r_done)?;
                    }
                    Q4UploadStage::UploadLayer { li, sub, partial } => {
                        self.stage = self.step_upload_layer(st, m, li, sub, partial)?;
                    }
                    Q4UploadStage::DFlash2Disk(loader) => {
                        self.stage = Q4UploadStage::DFlash2Disk(loader);
                        return Ok(None);
                    }
                    Q4UploadStage::DFlash2Start => {
                        let slabs = self.slabs.as_ref().expect("q4 slabs missing");
                        let q4k = self.q4k.expect("q4k missing");
                        if let Some(job) = DFlash2UploadJob::start(
                            st,
                            m,
                            slabs.a.lm_head,
                            slabs.a.logits,
                            m.config.max_seq_len,
                            self.cfg.dflash_q4,
                            q4k.quant_q8_rows,
                            q4k.mm,
                            q4k.rmsnorm_q_b,
                            q4k.swiglu_ilv_q,
                        ) {
                            self.stage = Q4UploadStage::DFlash2Upload(job);
                        } else {
                            self.stage = Q4UploadStage::CacheStart;
                        }
                    }
                    Q4UploadStage::DFlash2Upload(mut job) => {
                        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                        let stg = slabs.stg.as_mut().expect("q4 upload stage missing");
                        let rem = deadline.saturating_sub(cpu::now_nanos()).max(500_000);
                        match job.step(st, m, stg, rem) {
                            None => {
                                self.waiting_card_rpc = job.is_waiting_card_rpc();
                                self.stage = Q4UploadStage::DFlash2Upload(job);
                                return Ok(None);
                            }
                            Some(Ok(df)) => {
                                self.dflash = Some(df);
                                self.stage = Q4UploadStage::CacheStart;
                            }
                            Some(Err(e)) => {
                                kprintln!("[nvgpu-dflash2] upload failed: {}", e);
                                self.stage = Q4UploadStage::CacheStart;
                            }
                        }
                    }
                    Q4UploadStage::CacheStart => {
                        let slabs = self.slabs.as_mut().expect("q4 slabs missing");
                        slabs.stg = None;
                        if self.dflash.is_none() {
                            st.restore_vram_cursor(slabs.stage_vram_mark);
                        }
                        if let Some(ref df) = self.dflash {
                            for (slot, &lid) in df.target_layers.iter().enumerate() {
                                if lid < self.lgpus.len() {
                                    self.lgpus[lid].tap_slot = Some(slot);
                                }
                            }
                        }
                        self.base_vram_mib = st.vram_used_mib();
                        let cache_job = ExpertCacheBuildJob::start(
                            st,
                            m,
                            16,
                            self.arena_pa,
                            self.arena_cap as u64,
                            self.arena_gpu_va,
                        )?;
                        self.stage = Q4UploadStage::CacheBuild(cache_job);
                    }
                    Q4UploadStage::CacheBuild(mut cache_job) => {
                        let rem = deadline.saturating_sub(cpu::now_nanos()).max(500_000);
                        match cache_job.step(st, m, rem)? {
                            None => {
                                self.waiting_card_rpc = cache_job.is_waiting_card_rpc();
                                self.stage = Q4UploadStage::CacheBuild(cache_job);
                                return Ok(None);
                            }
                            Some(mut cache) => {
                                cache.set_tuning(
                                    self.cfg.promote_min_freq,
                                    self.cfg.max_promote_per_layer,
                                    self.cfg.max_inflight_ce,
                                );
                                let manual_mib = self.cfg.cache_mib as u64;
                                let limit = if st.is_shared_card() {
                                    let vc = crate::gpu_bridge::active_venus_client_count();
                                    self.last_venus_clients = vc;
                                    CacheLimit::MaxMib(shared_cache_limit_mib(
                                        st.vram_total_mib(),
                                        vc,
                                        self.base_vram_mib,
                                        SHARED_CACHE_HEADROOM_MIB,
                                        (manual_mib > 0).then_some(manual_mib),
                                    ))
                                } else {
                                    CacheLimit::from_config_mib(manual_mib)
                                };
                                if let Some(resize_job) = cache.begin_resize_reclaim(st, limit) {
                                    self.cache = Some(cache);
                                    self.stage = Q4UploadStage::CacheResize(resize_job);
                                } else {
                                    cache.last_ce_sem = 0;
                                    for (il, lg) in self.lgpus.iter_mut().enumerate() {
                                        lg.has_gpu_cache = cache.has_layer(il);
                                    }
                                    self.cache = Some(cache);
                                    self.stage = Q4UploadStage::Finish;
                                }
                            }
                        }
                    }
                    Q4UploadStage::CacheResize(mut resize_job) => {
                        let cache = self
                            .cache
                            .as_mut()
                            .ok_or_else(|| String::from("q4 cache missing during resize"))?;
                        if cache.step_resize_reclaim(st, &mut resize_job)? {
                            cache.last_ce_sem = 0;
                            for (il, lg) in self.lgpus.iter_mut().enumerate() {
                                lg.has_gpu_cache = cache.has_layer(il);
                            }
                            self.stage = Q4UploadStage::Finish;
                        } else {
                            let waiting = resize_job.is_waiting_card_rpc();
                            self.stage = Q4UploadStage::CacheResize(resize_job);
                            if waiting {
                                self.waiting_card_rpc = true;
                                return Ok(None);
                            }
                        }
                    }
                    Q4UploadStage::Finish => {
                        let eng = self.finish_engine(st, m)?;
                        self.stage = Q4UploadStage::PrewarmGraphs {
                            eng,
                            plan_idx: 0,
                            active: None,
                        };
                    }
                    Q4UploadStage::PrewarmGraphs {
                        mut eng,
                        mut plan_idx,
                        mut active,
                    } => {
                        const PREWARM_SPECS: [(usize, bool, HeadMode); 3] = [
                            (1, true, HeadMode::All),
                            (2, true, HeadMode::None),
                            (1, true, HeadMode::Last),
                        ];
                        let step_t0 = cpu::now_nanos();
                        let rem_budget = deadline.saturating_sub(step_t0).max(500_000);
                        if active.is_none() {
                            if (plan_idx as usize) >= PREWARM_SPECS.len() {
                                eng.prof.rebuilds = 0;
                                eng.upload_ms = (cpu::now_nanos() - self.t0) / 1_000_000;
                                kprintln!(
                                    "[nvgpu-qwen4] READY in {}ms: dense={} {} cached exp slots ({} MiB) dflash2={} ctx={} {}MiB VRAM used ({}MiB free)",
                                    eng.upload_ms,
                                    if self.cfg.dense_q4 { "Q4_0" } else { "Q8_0" },
                                    eng.cache.stats.total_slots,
                                    eng.cache.stats.total_mib,
                                    eng.dflash.is_some(),
                                    eng.max_seq_len,
                                    eng.vram_used_mib,
                                    st.vram_free_mib()
                                );
                                st.set_perf_boost(false);
                                self.boosted = false;
                                return Ok(Some(eng));
                            }
                            let (bt, cm, hm) = PREWARM_SPECS[plan_idx as usize];
                            match eng.begin_select_graph(bt, cm, hm, false) {
                                GraphSelectOutcome::Ready(_) => {
                                    plan_idx += 1;
                                }
                                GraphSelectOutcome::Building(gb) => {
                                    active = Some(gb);
                                }
                            }
                        }
                        if let Some(gb) = active.as_mut()
                            && eng.step_graph_build(st, gb, step_t0, rem_budget)?.is_some()
                        {
                            active = None;
                            plan_idx += 1;
                        }
                        self.stage = Q4UploadStage::PrewarmGraphs {
                            eng,
                            plan_idx,
                            active,
                        };
                    }
                }
                if cpu::now_nanos() >= deadline {
                    return Ok(None);
                }
            }
        });
        match res {
            Ok(Some(eng)) => {
                self.finished = true;
                let vc = eng.last_venus_clients;
                unsafe {
                    ACTIVE_Q4 = Some(eng);
                }
                LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
                ACTIVE_FLAG.store(true, Ordering::Release);
                Ok(UploadStep::Done(true))
            }
            Ok(None) => {
                if matches!(self.stage, Q4UploadStage::Done) {
                    Ok(UploadStep::Done(true))
                } else {
                    let (done, total) = self.progress();
                    Ok(UploadStep::Pending { done, total })
                }
            }
            Err(e) => Err(e),
        }
    }

    /// Suppresses synchronous `close_weights_window` / `reset_model_arena` in `Drop` when
    /// shared-card teardown is handed to asynchronous `mem::begin_release_model_arena`.
    pub fn detach_for_async_reclaim(&mut self) {
        self.allocated = false;
    }
}

impl Drop for Qwen4UploadJob {
    fn drop(&mut self) {
        if self.boosted && !self.finished {
            nvgpu_exec::set_compute_boost(false);
        }
        // Drop any DFlash2 disk streamer before clearing GPU state.
        self.stage = Q4UploadStage::Done;
        if self.allocated && !self.finished {
            let _ = nvgpu_exec::with_compute(|st| {
                st.close_weights_window();
                st.reset_model_arena();
                Ok(())
            });
        }
    }
}

pub fn begin_upload(m: &Qwen4ExpModel<'_>) -> Result<Option<Box<Qwen4UploadJob>>, String> {
    clear_active_for_reupload();
    if !nvgpu_exec::is_llm_compute_ready() {
        return Ok(None);
    }
    Qwen4UploadJob::start(m)
}
