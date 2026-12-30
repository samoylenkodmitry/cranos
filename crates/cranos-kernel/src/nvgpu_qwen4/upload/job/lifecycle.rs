use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::Qwen4ExpModel;

use crate::nvgpu_dflash2::NvGpuDFlash2;
use crate::nvgpu_exec;
use crate::nvgpu_qwen4::config::{Qwen4ConfigSnapshot, get_config};
use crate::nvgpu_qwen4::kernels::Q4Kernels;
use crate::nvgpu_qwen4::state::{LayerGpu, clear_active_for_reupload};
use crate::nvgpu_qwen4::upload::stages::{Q4Slabs, Q4UploadStage};
use crate::nvgpu_qwen4::vram::check_compat;
use crate::nvgpu_qwen4_cache::ExpertVramCache;
use crate::{cpu, kprintln, mem};

/// Stepped uploader for hybrid `Qwen4-35B-A3B` (`qwen4exp`), companion `DFlash2`, and `ExpertVramCache`.
pub struct Qwen4UploadJob {
    pub(in crate::nvgpu_qwen4::upload) t0: u64,
    pub(in crate::nvgpu_qwen4::upload) cfg: Qwen4ConfigSnapshot,
    pub(in crate::nvgpu_qwen4::upload) n_layers: usize,
    pub(in crate::nvgpu_qwen4::upload) effective_max_seq: usize,
    pub(in crate::nvgpu_qwen4::upload) arena_pa: u64,
    pub(in crate::nvgpu_qwen4::upload) arena_cap: usize,
    pub(in crate::nvgpu_qwen4::upload) arena_gpu_va: u64,
    pub(in crate::nvgpu_qwen4::upload) q4k: Option<Q4Kernels>,
    pub(in crate::nvgpu_qwen4::upload) slabs: Option<Box<Q4Slabs>>,
    pub(in crate::nvgpu_qwen4::upload) lgpus: Vec<LayerGpu>,
    pub(in crate::nvgpu_qwen4::upload) dflash: Option<Box<NvGpuDFlash2>>,
    pub(in crate::nvgpu_qwen4::upload) cache: Option<Box<ExpertVramCache>>,
    pub(in crate::nvgpu_qwen4::upload) base_vram_mib: u64,
    pub(in crate::nvgpu_qwen4::upload) last_venus_clients: usize,
    pub(in crate::nvgpu_qwen4::upload) stage: Q4UploadStage,
    pub(in crate::nvgpu_qwen4::upload) waiting_card_rpc: bool,
    pub(in crate::nvgpu_qwen4::upload) boosted: bool,
    pub(in crate::nvgpu_qwen4::upload) allocated: bool,
    pub(in crate::nvgpu_qwen4::upload) finished: bool,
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
