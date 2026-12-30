use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::GgmlType;
use cranos_llm::stream_plan::DenseQ8StreamPlan;
use cranos_runtime::vram_layout::{VRAM_ZERO_BATCH_COPIES, VRAM_ZERO_SEED_BYTES};

use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_qwen4::VramSlab;

use super::super::{LayerGpu, NvGpuLlm, Q8MatGpu};

pub(in super::super) const KV_ZERO_STEP_BYTES: usize =
    VRAM_ZERO_SEED_BYTES * VRAM_ZERO_BATCH_COPIES;
pub(in super::super) const REPACK_CHUNK_MAX_BYTES: usize = 4 << 20;

/// Incremental progress returned by [`super::GpuUploadJob::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadStep {
    Pending { done: usize, total: usize },
    Done(bool),
}

pub(in super::super) struct DenseUploadConfig {
    pub(in super::super) name: String,
    pub(in super::super) embed_dim: usize,
    pub(in super::super) ffn_dim: usize,
    pub(in super::super) n_heads: usize,
    pub(in super::super) n_kv_heads: usize,
    pub(in super::super) head_dim: usize,
    pub(in super::super) vocab_size: usize,
    pub(in super::super) requested_max_seq: usize,
    pub(in super::super) rms_norm_eps: f32,
    pub(in super::super) rope_freq_base: f32,
    pub(in super::super) rope_neox: bool,
}

#[derive(Clone, Copy)]
pub(in super::super) enum StreamItemKind {
    Q8 {
        dst: Q8MatGpu,
    },
    Norm {
        dst_va: u64,
        elems: usize,
        ty: GgmlType,
    },
}

#[derive(Clone, Copy)]
pub(in super::super) struct StreamUploadItem {
    pub(in super::super) file_off: usize,
    pub(in super::super) byte_len: usize,
    pub(in super::super) kind: StreamItemKind,
}

pub(in super::super) enum DenseStage {
    ResetArena,
    MapArena {
        waiting: bool,
    },
    AllocSlab {
        idx: u8,
        waiting: bool,
    },
    UploadBaseF32 {
        which: u8,
    },
    ZeroKv {
        off: usize,
    },
    UploadBase {
        which: u8,
        blk_done: usize,
    },
    UploadLayer {
        li: usize,
        which: u8,
        blk_done: usize,
    },
    UploadStreamItems {
        idx: usize,
        blk_done: usize,
    },
    BuildGraph,
    CloseWindow,
    Finished,
}

/// Stepped dense `Q8_0` weight uploader backed by 3 contiguous VRAM slabs and optional `ReadWindow` DMA.
pub struct DenseUploadJob {
    pub(in super::super) t0: u64,
    pub(in super::super) config: DenseUploadConfig,
    pub(in super::super) n_layers: usize,
    pub(in super::super) max_seq_len: usize,
    pub(in super::super) arena_pa: u64,
    pub(in super::super) arena_cap: u64,
    pub(in super::super) arena_gpu_va: u64,
    pub(in super::super) w_bytes: u64,
    pub(in super::super) kv_layer_bytes: u64,
    pub(in super::super) kv_total_bytes: usize,
    pub(in super::super) act_bytes: u64,
    pub(in super::super) raw_stage_va: u64,
    pub(in super::super) chunk_blocks: usize,
    pub(in super::super) w_slab: Option<VramSlab>,
    pub(in super::super) kv_slab_va: u64,
    pub(in super::super) tok_embd: Q8MatGpu,
    pub(in super::super) out_norm_va: u64,
    pub(in super::super) lm_head: Q8MatGpu,
    pub(in super::super) rope_cos_va: u64,
    pub(in super::super) rope_sin_va: u64,
    pub(in super::super) layers_gpu: Vec<LayerGpu>,
    pub(in super::super) streaming_mode: bool,
    pub(in super::super) stream_plan: Option<DenseQ8StreamPlan>,
    pub(in super::super) stream_items: Vec<StreamUploadItem>,
    pub(in super::super) norm_scratch: Vec<f32>,
    pub(in super::super) x_va: u64,
    pub(in super::super) q_va: u64,
    pub(in super::super) k_va: u64,
    pub(in super::super) v_va: u64,
    pub(in super::super) aout_va: u64,
    pub(in super::super) gate_va: u64,
    pub(in super::super) up_va: u64,
    pub(in super::super) act_qs_va: u64,
    pub(in super::super) act_ds_va: u64,
    pub(in super::super) logits_va: u64,
    pub(in super::super) argmax_sys: Option<GpuSysBuf>,
    pub(in super::super) graph_sys: Option<GpuSysBuf>,
    pub(in super::super) graph_vram_va: u64,
    pub(in super::super) graph_bytes: usize,
    pub(in super::super) built_llm: Option<Box<NvGpuLlm>>,
    pub(in super::super) stage: DenseStage,
    pub(in super::super) waiting_card_rpc: bool,
    pub(in super::super) boosted: bool,
    pub(in super::super) allocated: bool,
    pub(in super::super) finished: bool,
    pub(in super::super) max_substep_us: u64,
    pub(in super::super) max_substep: &'static str,
    pub(in super::super) map_done_ms: u32,
    pub(in super::super) alloc_done_ms: u32,
    pub(in super::super) kv_done_ms: u32,
}
