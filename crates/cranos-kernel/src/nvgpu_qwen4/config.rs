use crate::nvgpu_exec;
use core::sync::atomic::{AtomicBool, AtomicU16, AtomicUsize, Ordering};
use cranos_runtime::vram_layout::{CacheLimit, SHARED_CACHE_HEADROOM_MIB, shared_cache_limit_mib};

use super::kernels::MAX_BATCH;
use super::state::{ACTIVE_Q4, LAST_RECONCILED_VENUS_CLIENTS};

/// Logit extraction mode for batched GPU `forward_batch` execution.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BatchLogitsMode {
    None,
    Last,
    AllGreedy,
    AllLogits,
}

/// Progress outcome of one frame-budgeted [`step_forward_batch`] tick.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ForwardStep {
    /// Batch yielded cleanly to Core 0 after exhausting its step budget; call [`step_forward_batch`]
    /// on the next main-loop tick to continue.
    Pending,
    /// Batch completed all layers and output-head readout, returning greedy argmax tokens.
    Done([u32; MAX_BATCH]),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadMode {
    None,
    Last,
    All,
}

impl BatchLogitsMode {
    pub(super) fn head_mode(self) -> HeadMode {
        match self {
            Self::None => HeadMode::None,
            Self::Last => HeadMode::Last,
            Self::AllGreedy | Self::AllLogits => HeadMode::All,
        }
    }
}

// Runtime tunable config (updated via `POST /gpu/config`).
static CFG_DENSE_Q4: AtomicBool = AtomicBool::new(false);
static CFG_PROMOTE_MIN_FREQ: AtomicU16 = AtomicU16::new(2);
static CFG_MAX_PROMOTE: AtomicUsize = AtomicUsize::new(1);
static CFG_MAX_INFLIGHT_CE: AtomicUsize = AtomicUsize::new(2);
static CFG_CTX_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
pub(super) static CFG_MOE_SPEC_BUDGET: AtomicUsize = AtomicUsize::new(0);
pub(super) static CFG_DFLASH_ENABLED: AtomicBool = AtomicBool::new(true);
static CFG_DFLASH_Q4: AtomicBool = AtomicBool::new(true);
static CFG_DFLASH_ADAPTIVE: AtomicBool = AtomicBool::new(true);
pub(super) static CFG_DFLASH_DRAFT_MAX: AtomicUsize = AtomicUsize::new(7);
pub(super) static CFG_DFLASH_P_MIN_X100: AtomicUsize = AtomicUsize::new(0);
pub(super) static CFG_MTP_ENABLED: AtomicBool = AtomicBool::new(true);
pub(super) static CFG_MTP_DRAFT_MAX: AtomicUsize = AtomicUsize::new(2);
static CFG_CPU_WORKERS: AtomicUsize = AtomicUsize::new(0);
pub(super) static CFG_QMD_PROF: AtomicBool = AtomicBool::new(false);
pub(super) static CFG_CACHE_MIB: AtomicUsize = AtomicUsize::new(0);

pub fn desired_cpu_workers() -> usize {
    let cfg = CFG_CPU_WORKERS.load(Ordering::Relaxed);
    if cfg == 0 {
        crate::smp::physical_cores()
            .min(crate::smp::online_cores())
            .max(1)
    } else {
        cfg.min(crate::smp::physical_cores()).max(1)
    }
}

pub(super) fn eff_cpu_runner() -> crate::llm_session::SmpRunner {
    crate::llm_session::SmpRunner::new(desired_cpu_workers())
}

pub struct Qwen4ConfigSnapshot {
    pub dense_q4: bool,
    pub promote_min_freq: u16,
    pub max_promote_per_layer: usize,
    pub max_inflight_ce: usize,
    pub ctx_override: usize,
    pub moe_spec_budget: usize,
    pub dflash_enabled: bool,
    pub dflash_q4: bool,
    pub dflash_adaptive: bool,
    pub dflash_draft_max: usize,
    pub dflash_p_min_x100: usize,
    pub mtp_enabled: bool,
    pub mtp_draft_max: usize,
    pub cpu_workers: usize,
    pub qmd_prof: bool,
    /// The memory for the experts on the card. 0: all of it.
    pub cache_mib: usize,
}

#[derive(Default)]
pub struct Qwen4ConfigUpdate {
    pub dense_q4: Option<bool>,
    pub promote_min_freq: Option<u16>,
    pub max_promote_per_layer: Option<usize>,
    pub max_inflight_ce: Option<usize>,
    pub ctx_override: Option<usize>,
    pub moe_spec_budget: Option<usize>,
    pub dflash_enabled: Option<bool>,
    pub dflash_q4: Option<bool>,
    pub dflash_adaptive: Option<bool>,
    pub dflash_draft_max: Option<usize>,
    pub dflash_p_min_x100: Option<usize>,
    pub mtp_enabled: Option<bool>,
    pub mtp_draft_max: Option<usize>,
    pub cpu_workers: Option<usize>,
    pub qmd_prof: Option<bool>,
    pub cache_mib: Option<usize>,
}

pub fn get_config() -> Qwen4ConfigSnapshot {
    Qwen4ConfigSnapshot {
        dense_q4: CFG_DENSE_Q4.load(Ordering::Relaxed),
        promote_min_freq: CFG_PROMOTE_MIN_FREQ.load(Ordering::Relaxed),
        max_promote_per_layer: CFG_MAX_PROMOTE.load(Ordering::Relaxed),
        max_inflight_ce: CFG_MAX_INFLIGHT_CE.load(Ordering::Relaxed),
        ctx_override: CFG_CTX_OVERRIDE.load(Ordering::Relaxed),
        moe_spec_budget: CFG_MOE_SPEC_BUDGET.load(Ordering::Relaxed),
        dflash_enabled: CFG_DFLASH_ENABLED.load(Ordering::Relaxed),
        dflash_q4: CFG_DFLASH_Q4.load(Ordering::Relaxed),
        dflash_adaptive: CFG_DFLASH_ADAPTIVE.load(Ordering::Relaxed),
        dflash_draft_max: CFG_DFLASH_DRAFT_MAX.load(Ordering::Relaxed),
        dflash_p_min_x100: CFG_DFLASH_P_MIN_X100.load(Ordering::Relaxed),
        mtp_enabled: CFG_MTP_ENABLED.load(Ordering::Relaxed),
        mtp_draft_max: CFG_MTP_DRAFT_MAX.load(Ordering::Relaxed),
        cpu_workers: CFG_CPU_WORKERS.load(Ordering::Relaxed),
        qmd_prof: CFG_QMD_PROF.load(Ordering::Relaxed),
        cache_mib: CFG_CACHE_MIB.load(Ordering::Relaxed),
    }
}

pub fn dflash_adaptive() -> bool {
    CFG_DFLASH_ADAPTIVE.load(Ordering::Relaxed)
        && unsafe {
            (*core::ptr::addr_of!(ACTIVE_Q4))
                .as_ref()
                .is_some_and(|g| g.dflash_ready())
        }
}

pub fn set_config(u: Qwen4ConfigUpdate) {
    if let Some(v) = u.dense_q4 {
        CFG_DENSE_Q4.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.promote_min_freq {
        CFG_PROMOTE_MIN_FREQ.store(v.max(1), Ordering::Relaxed);
    }
    if let Some(v) = u.max_promote_per_layer {
        CFG_MAX_PROMOTE.store(v.min(8), Ordering::Relaxed);
    }
    if let Some(v) = u.max_inflight_ce {
        CFG_MAX_INFLIGHT_CE.store(v.clamp(1, 8), Ordering::Relaxed);
    }
    if let Some(v) = u.ctx_override {
        CFG_CTX_OVERRIDE.store(
            if v == 0 { 0 } else { v.clamp(512, 32768) },
            Ordering::Relaxed,
        );
    }
    if let Some(v) = u.moe_spec_budget {
        CFG_MOE_SPEC_BUDGET.store(v.min(64), Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_enabled {
        CFG_DFLASH_ENABLED.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_q4 {
        CFG_DFLASH_Q4.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_adaptive {
        CFG_DFLASH_ADAPTIVE.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_draft_max {
        CFG_DFLASH_DRAFT_MAX.store(v.min(7), Ordering::Relaxed);
    }
    if let Some(v) = u.dflash_p_min_x100 {
        CFG_DFLASH_P_MIN_X100.store(v.min(99), Ordering::Relaxed);
    }
    if let Some(v) = u.mtp_enabled {
        CFG_MTP_ENABLED.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.mtp_draft_max {
        CFG_MTP_DRAFT_MAX.store(v.clamp(1, 4), Ordering::Relaxed);
    }
    if let Some(v) = u.cpu_workers {
        CFG_CPU_WORKERS.store(v.min(64), Ordering::Relaxed);
    }
    if let Some(v) = u.qmd_prof {
        CFG_QMD_PROF.store(v, Ordering::Relaxed);
    }
    if let Some(v) = u.cache_mib {
        CFG_CACHE_MIB.store(v, Ordering::Relaxed);
    }
    if let Some(g) = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_Q4)).as_mut() } {
        g.cache.set_tuning(
            CFG_PROMOTE_MIN_FREQ.load(Ordering::Relaxed),
            CFG_MAX_PROMOTE.load(Ordering::Relaxed),
            CFG_MAX_INFLIGHT_CE.load(Ordering::Relaxed),
        );
        if u.cache_mib.is_some() {
            let manual_mib = CFG_CACHE_MIB.load(Ordering::Relaxed) as u64;
            let manual_opt = (manual_mib > 0).then_some(manual_mib);
            if nvgpu_exec::with_compute(|st| {
                let limit = if st.is_shared_card() {
                    let vc = crate::gpu_bridge::active_venus_client_count();
                    g.last_venus_clients = vc;
                    LAST_RECONCILED_VENUS_CLIENTS.store(vc, Ordering::Release);
                    CacheLimit::MaxMib(shared_cache_limit_mib(
                        st.vram_total_mib(),
                        vc,
                        g.base_vram_mib,
                        SHARED_CACHE_HEADROOM_MIB,
                        manual_opt,
                    ))
                } else {
                    CacheLimit::from_config_mib(manual_mib)
                };
                g.cache.set_limit_reclaim(st, limit);
                g.vram_used_mib = st.vram_used_mib();
                Ok(())
            })
            .is_err()
            {
                g.cache.set_limit(CacheLimit::from_config_mib(manual_mib));
            }
        }
    }
}

pub fn effective_max_seq_len(default_seq: usize) -> usize {
    let ov = CFG_CTX_OVERRIDE.load(Ordering::Relaxed);
    if ov > 0 { ov } else { default_seq }
}
