use crate::cpu;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_dflash2::{DFlash2DraftJob, DrainingFence, NvGpuDFlash2};
use crate::nvgpu_exec::ComputeState;
use crate::nvgpu_qwen4_cache::{ExpertCacheResizeJob, ExpertVramCache};
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use cranos_llm::{MoeDispatchScratch, Qwen4GroupedMoeScratch, Qwen4MoeScratch};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::QmdProfTable;
use cranos_runtime::vram_layout::{FencePollDecision, GpuStateResetState, decide_fence_poll};

use super::super::config::{CFG_DFLASH_ENABLED, CFG_MTP_ENABLED};
use super::super::graph::CachedGraph;
use super::super::kernels::Q4Kernels;
use super::jobs::{Qwen4BatchJob, Qwen4CommitJob};
use super::layout::{ActAddrs, LayerGpu};
use super::mtp::MtpRuntime;
use super::telemetry::Qwen4Prof;

pub(in crate::nvgpu_qwen4) struct NvGpuQwen4 {
    pub(in crate::nvgpu_qwen4) n_layers: usize,
    pub(in crate::nvgpu_qwen4) dense_q4: bool,
    pub(in crate::nvgpu_qwen4) embed_dim: usize,
    pub(in crate::nvgpu_qwen4) hc_dim: usize,
    pub(in crate::nvgpu_qwen4) hc_low_rank: usize,
    pub(in crate::nvgpu_qwen4) ssm_conv_dim: usize,
    pub(in crate::nvgpu_qwen4) ssm_d_inner: usize,
    pub(in crate::nvgpu_qwen4) vocab_size: usize,
    pub(in crate::nvgpu_qwen4) max_seq_len: usize,
    pub(in crate::nvgpu_qwen4) max_pools: usize,
    pub(in crate::nvgpu_qwen4) sel_stride: usize,
    pub(in crate::nvgpu_qwen4) idx_top_k: usize,
    pub(in crate::nvgpu_qwen4) idx_kpool: usize,
    pub(in crate::nvgpu_qwen4) rms_eps: f32,
    pub(in crate::nvgpu_qwen4) upload_ms: u64,
    pub(in crate::nvgpu_qwen4) base_vram_mib: u64,
    pub(in crate::nvgpu_qwen4) last_venus_clients: usize,
    pub(in crate::nvgpu_qwen4) vram_used_mib: u64,
    pub(in crate::nvgpu_qwen4) q4k: Q4Kernels,
    pub(in crate::nvgpu_qwen4) sem_va: u64,
    pub(in crate::nvgpu_qwen4) lgpus: Vec<LayerGpu>,
    pub(in crate::nvgpu_qwen4) a: ActAddrs,
    pub(in crate::nvgpu_qwen4) cache: Box<ExpertVramCache>,
    pub(in crate::nvgpu_qwen4) dflash: Option<Box<NvGpuDFlash2>>,
    pub(in crate::nvgpu_qwen4) mtp: Option<MtpRuntime>,
    pub(in crate::nvgpu_qwen4) prof: Qwen4Prof,
    pub(in crate::nvgpu_qwen4) state_slab_va: u64,
    pub(in crate::nvgpu_qwen4) state_slab_bytes: usize,
    pub(in crate::nvgpu_qwen4) token_history: Vec<u32>,
    pub(in crate::nvgpu_qwen4) ple_hist_pos: usize,
    // Pending un-committed speculative verification batch coordinates.
    pub(in crate::nvgpu_qwen4) pending_pos0: usize,
    pub(in crate::nvgpu_qwen4) pending_hpos: usize,
    pub(in crate::nvgpu_qwen4) pending_btok: usize,
    // Multi-slot LRU QMD pipeline cache keyed by `(btok, commit, head, qmd_prof)`.
    pub(in crate::nvgpu_qwen4) graph_cap: usize,
    pub(in crate::nvgpu_qwen4) graph_lru_tick: u64,
    pub(in crate::nvgpu_qwen4) graphs: Vec<CachedGraph>,
    // Optional 4-word RELEASE1 hardware GPU nanosecond timestamp buffer (24 KiB host RAM, zero overhead when off).
    pub(in crate::nvgpu_qwen4) ts_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) ts_cap: usize,
    pub(in crate::nvgpu_qwen4) qmd_prof_batches: u64,
    pub(in crate::nvgpu_qwen4) qmd_prof_tokens: u64,
    pub(in crate::nvgpu_qwen4) qmd_prof_stats: QmdProfTable,
    // Small 72-QMD selective state commit pipeline (`commit_batch(k_acc)`), cached after first build.
    pub(in crate::nvgpu_qwen4) commit_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) commit_vram_va: u64,
    pub(in crate::nvgpu_qwen4) commit_cap: usize,
    pub(in crate::nvgpu_qwen4) commit_built: bool,
    pub(in crate::nvgpu_qwen4) commit_last_slot: usize,
    pub(in crate::nvgpu_qwen4) commit_ple_hpos_off: Option<usize>,
    pub(in crate::nvgpu_qwen4) commit_ku_offs: Vec<usize>,
    pub(in crate::nvgpu_qwen4) commit_qsa_offs: Vec<usize>,
    // Coherent sysmem handoff buffers.
    pub(in crate::nvgpu_qwen4) emb_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) ple_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) cur_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) moe_out_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) top_idx_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) top_w_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) argmax_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) exp_desc_sys: GpuSysBuf,
    // Reusable CPU scratch (zero per-token alloc!).
    pub(in crate::nvgpu_qwen4) patch_copies: Vec<(u64, u64, usize)>,
    pub(in crate::nvgpu_qwen4) moe_dispatch: Box<MoeDispatchScratch>,
    pub(in crate::nvgpu_qwen4) moe_scratch: Qwen4MoeScratch,
    pub(in crate::nvgpu_qwen4) grouped_scratch: Qwen4GroupedMoeScratch,
    pub(in crate::nvgpu_qwen4) cur_host: Vec<f32>,
    pub(in crate::nvgpu_qwen4) moe_host: Vec<f32>,
    // In-flight resumable forward batch yielding Core 0 between layer windows and GPU fences.
    pub(in crate::nvgpu_qwen4) active_batch: Option<Qwen4BatchJob>,
    // In-flight resumable DFlash2 draft job.
    pub(in crate::nvgpu_qwen4) active_draft: Option<DFlash2DraftJob>,
    // In-flight resumable selective state commit job.
    pub(in crate::nvgpu_qwen4) active_commit: Option<Qwen4CommitJob>,
    // In-flight non-blocking shared-VRAM expert cache resize job.
    pub(in crate::nvgpu_qwen4) pending_vram_resize: Option<(usize, ExpertCacheResizeJob)>,
    // In-flight chunked GPU state reset yielding Core 0 between 4 MiB VRAM zeroing slices.
    pub(in crate::nvgpu_qwen4) pending_reset: Option<GpuStateResetState>,
    // Cancelled GPU fences drained non-blockingly before reusing graphs or zeroing state slabs.
    pub(in crate::nvgpu_qwen4) draining_compute_sem: Option<DrainingFence>,
    pub(in crate::nvgpu_qwen4) draining_copy_sem: Option<DrainingFence>,
    // False right after fresh upload zeroing or completed reset; avoids redundant first-prompt zeroing.
    pub(in crate::nvgpu_qwen4) state_dirty: bool,
    // One-shot diagnostic flag recording requested vs actual SMP worker count on first CPU miss.
    pub(in crate::nvgpu_qwen4) logged_cpu_workers: bool,
}

pub(in crate::nvgpu_qwen4) static ACTIVE_FLAG: AtomicBool = AtomicBool::new(false);
pub(in crate::nvgpu_qwen4) static LAST_RECONCILED_VENUS_CLIENTS: AtomicUsize =
    AtomicUsize::new(usize::MAX);
pub(in crate::nvgpu_qwen4) static mut ACTIVE_Q4: Option<Box<NvGpuQwen4>> = None;

impl NvGpuQwen4 {
    pub(in crate::nvgpu_qwen4) fn record_draining_fences(
        &mut self,
        comp: Option<DrainingFence>,
        copy: Option<DrainingFence>,
    ) {
        if let Some(c) = comp {
            self.draining_compute_sem = Some(c);
        }
        if let Some(d) = copy {
            self.draining_copy_sem = Some(d);
        }
    }

    pub(in crate::nvgpu_qwen4) fn poll_draining_fences(
        &mut self,
        st: &mut ComputeState,
        tick_t0: u64,
        budget_ns: u64,
    ) -> Result<bool, String> {
        loop {
            if let Some((target, deadline, label)) = self.draining_compute_sem {
                if !st.poll_compute_sem(target, deadline, label)? {
                    if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                        == FencePollDecision::YieldPending
                    {
                        return Ok(false);
                    }
                    core::hint::spin_loop();
                    continue;
                }
                self.draining_compute_sem = None;
            }
            if let Some((copy_sem, deadline, label)) = self.draining_copy_sem {
                if !st.poll_copy_sem_with_deadline(copy_sem, deadline, label)? {
                    if decide_fence_poll(cpu::now_nanos().saturating_sub(tick_t0), budget_ns)
                        == FencePollDecision::YieldPending
                    {
                        return Ok(false);
                    }
                    core::hint::spin_loop();
                    continue;
                }
                self.draining_copy_sem = None;
            }
            return Ok(true);
        }
    }

    pub(in crate::nvgpu_qwen4) fn dflash_ready(&self) -> bool {
        CFG_DFLASH_ENABLED.load(Ordering::Relaxed) && self.dflash.is_some()
    }

    pub(in crate::nvgpu_qwen4) fn mtp_ready(&self) -> bool {
        !self.dflash_ready() && CFG_MTP_ENABLED.load(Ordering::Relaxed) && self.mtp.is_some()
    }
}
