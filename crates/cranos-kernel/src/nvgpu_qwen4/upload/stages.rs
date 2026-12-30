use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_dflash2::{DFlash2DiskLoader, DFlash2UploadJob};
use crate::nvgpu_qwen4_cache::{ExpertCacheBuildJob, ExpertCacheResizeJob};
use alloc::boxed::Box;
use alloc::vec::Vec;

use super::super::graph::{CachedGraph, GraphBuildJob};
use super::super::state::{ActAddrs, HcGpu, MixerGpu, NvGpuQwen4, PleGpu};
use super::super::vram::{UploadStage, VramSlab};

use cranos_runtime::vram_layout::{VRAM_ZERO_BATCH_COPIES, VRAM_ZERO_SEED_BYTES};

pub(super) const Q4_ZERO_STEP_BYTES: usize = VRAM_ZERO_SEED_BYTES * VRAM_ZERO_BATCH_COPIES;
pub(super) const Q4_LM_HEAD_ROW_STEP: usize = 512;

pub(super) struct Q4LayerPartial {
    pub(super) hc_attn: Option<HcGpu>,
    pub(super) hc_ffn: Option<HcGpu>,
    pub(super) ple: Option<Option<PleGpu>>,
    pub(super) mixer: Option<MixerGpu>,
}

impl Q4LayerPartial {
    pub(super) const fn empty() -> Self {
        Self {
            hc_attn: None,
            hc_ffn: None,
            ple: None,
            mixer: None,
        }
    }
}

pub(super) struct Q4SlabAlloc {
    pub(super) step: u8,
    pub(super) waiting: bool,
    pub(super) w_bytes: u64,
    pub(super) state_ssm_bytes: u64,
    pub(super) state_conv_bytes: u64,
    pub(super) state_ple_bytes: u64,
    pub(super) state_total: usize,
    pub(super) kv_layer_bytes: u64,
    pub(super) kv_total: u64,
    pub(super) act_cap: u64,
    pub(super) graph_cap: usize,
    pub(super) graph_bytes_cap: u64,
    pub(super) moe_qmd_bytes: u64,
    pub(super) ts_cap: usize,
    pub(super) commit_cap: usize,
    pub(super) commit_bytes_cap: u64,
    pub(super) need_q4_stage: bool,
    pub(super) chunk_blocks: usize,
    pub(super) arena_gpu_va: u64,
    pub(super) w_slab: Option<VramSlab>,
    pub(super) state_slab_va: u64,
    pub(super) kv_slab_va: u64,
    pub(super) act_slab: Option<VramSlab>,
    pub(super) all_g_sys: Option<GpuSysBuf>,
    pub(super) all_m_sys: Option<GpuSysBuf>,
    pub(super) ts_sys: Option<GpuSysBuf>,
    pub(super) commit_sys: Option<GpuSysBuf>,
    pub(super) sys: Option<GpuSysBuf>,
    pub(super) stage_vram_mark: u64,
    pub(super) raw_va: u64,
    pub(super) q8_qs_va: u64,
    pub(super) q8_ds_va: u64,
}

pub(super) enum Q4UploadStage {
    ResetArena,
    UploadKernels {
        addrs: Vec<u64>,
    },
    AllocSlabs(Box<Q4SlabAlloc>),
    ZeroState {
        off: usize,
    },
    ZeroKv {
        off: usize,
    },
    UploadBase,
    UploadLmHead {
        r_done: usize,
    },
    UploadLayer {
        li: usize,
        sub: u8,
        partial: Q4LayerPartial,
    },
    DFlash2Disk(DFlash2DiskLoader),
    DFlash2Start,
    DFlash2Upload(Box<DFlash2UploadJob>),
    CacheStart,
    CacheBuild(Box<ExpertCacheBuildJob>),
    CacheResize(ExpertCacheResizeJob),
    Finish,
    PrewarmGraphs {
        eng: Box<NvGpuQwen4>,
        plan_idx: u8,
        active: Option<Box<GraphBuildJob>>,
    },
    Done,
}

pub(super) struct Q4Slabs {
    pub(super) w_slab: VramSlab,
    pub(super) state_slab_va: u64,
    pub(super) state_total: usize,
    pub(super) kv_slab_va: u64,
    pub(super) kv_total: u64,
    pub(super) kv_layer_bytes: u64,
    pub(super) conv_base: u64,
    pub(super) idx_acc_base: u64,
    pub(super) gdn_save_qkvz_base: u64,
    pub(super) gdn_save_conv_base: u64,
    pub(super) gdn_save_ba_base: u64,
    pub(super) gdn_qkvz_stride: u64,
    pub(super) gdn_conv_stride: u64,
    pub(super) gdn_ba_stride: u64,
    pub(super) idx_save_k_base: u64,
    pub(super) idx_k_stride: u64,
    pub(super) stage_vram_mark: u64,
    pub(super) stg: Option<UploadStage>,
    pub(super) a: ActAddrs,
    pub(super) graphs: Vec<CachedGraph>,
    pub(super) ts_sys: GpuSysBuf,
    pub(super) ts_cap: usize,
    pub(super) commit_sys: GpuSysBuf,
    pub(super) commit_vram_va: u64,
    pub(super) commit_cap: usize,
    pub(super) graph_cap: usize,
    pub(super) emb_sys: GpuSysBuf,
    pub(super) ple_sys: GpuSysBuf,
    pub(super) cur_sys: GpuSysBuf,
    pub(super) moe_out_sys: GpuSysBuf,
    pub(super) top_idx_sys: GpuSysBuf,
    pub(super) top_w_sys: GpuSysBuf,
    pub(super) argmax_sys: GpuSysBuf,
    pub(super) exp_desc_sys: GpuSysBuf,
}
