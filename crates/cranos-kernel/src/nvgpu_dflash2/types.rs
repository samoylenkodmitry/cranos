use alloc::vec::Vec;

use cranos_llm::{DFlash2Mat, DFlash2Model, Qwen4Mat};
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    DFLASH_TARGET_TAPS, DflashOffsetList, DflashPatchBatch,
};

use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_qwen4::{DenseMat, DenseMmKernels};

pub(super) const MAX_BLOCK: usize = 8;
pub(super) const TOPK_CHUNKS: u32 = 64;

#[derive(Clone, Copy)]
pub(super) struct InjCached {
    pub(super) built: bool,
    pub(super) sem_abs_off: usize,
    pub(super) tap_abs_off: usize,
    pub(super) pos_abs_offs: DflashOffsetList,
}

impl InjCached {
    pub(super) const fn new() -> Self {
        Self {
            built: false,
            sem_abs_off: 0,
            tap_abs_off: 0,
            pos_abs_offs: DflashOffsetList::new(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DftCached {
    pub(super) built: bool,
    pub(super) sem_abs_off: usize,
    pub(super) pos_abs_offs: DflashOffsetList,
    pub(super) win_abs_offs: DflashOffsetList,
}

impl DftCached {
    pub(super) const fn new() -> Self {
        Self {
            built: false,
            sem_abs_off: 0,
            pos_abs_offs: DflashOffsetList::new(),
            win_abs_offs: DflashOffsetList::new(),
        }
    }
}

#[inline]
pub(super) fn as_q4(m: DFlash2Mat<'_>) -> Qwen4Mat<'_> {
    Qwen4Mat {
        data: m.data,
        ty: m.ty,
        rows: m.rows,
        cols: m.cols,
    }
}

#[derive(Clone, Copy)]
pub(super) struct DfKernels {
    pub(super) quant_q8: u64,
    pub(super) mm: DenseMmKernels,
    pub(super) rmsnorm_q_b: u64,
    pub(super) swiglu_ilv_q: u64,
    pub(super) conv: u64,
    pub(super) qk_rope_kv: u64,
    pub(super) attn_f16: u64,
    pub(super) topk1: u64,
    pub(super) topk2: u64,
}

#[derive(Clone, Copy)]
pub(super) struct DfLayerGpu {
    pub(super) attn_norm: u64,
    pub(super) attn_conv_base: u64,
    pub(super) attn_conv_proj: DenseMat,
    pub(super) wqkv: DenseMat,
    pub(super) wo: DenseMat,
    pub(super) q_norm: u64,
    pub(super) k_norm: u64,
    pub(super) ffn_norm: u64,
    pub(super) ffn_conv_base: u64,
    pub(super) ffn_conv_proj: DenseMat,
    pub(super) ffn_gu: DenseMat,
    pub(super) ffn_down: DenseMat,
    pub(super) kc_ring: u64,
    pub(super) vc_ring: u64,
}

pub(crate) struct NvGpuDFlash2 {
    pub(crate) target_layers: [usize; DFLASH_TARGET_TAPS],
    pub(crate) win_cap: usize,
    pub(crate) max_draft: usize,
    pub(crate) vram_mib: u64,
    pub(crate) is_q4: bool,
    pub(super) model: DFlash2Model<'static>,
    pub(super) embed_dim: usize,
    pub(super) ff_dim: usize,
    pub(super) enc_dim: usize,
    pub(super) rank: usize,
    pub(super) top_k: usize,
    pub(super) vocab_size: usize,
    pub(super) causal: u32,
    pub(super) eps: f32,
    pub(super) attn_scale: f32,
    pub(super) k: DfKernels,
    pub(super) lm_head: DenseMat,
    pub(super) logits_va: u64,
    pub(super) fc: DenseMat,
    pub(super) enc_output_norm: u64,
    pub(super) output_norm: u64,
    pub(super) selector_hidden: DenseMat,
    pub(super) cos_va: u64,
    pub(super) sin_va: u64,
    pub(super) layers: Vec<DfLayerGpu>,
    pub(super) kv_slab_va: u64,
    pub(super) kv_slab_bytes: usize,
    pub(crate) kv_len: usize,
    pub(crate) kv_next_pos: usize,
    // VRAM activation scratch + dynamic QMD chain buffer.
    pub(super) hid_a: u64,
    pub(super) norm_va: u64,
    pub(super) conv_va: u64,
    pub(super) dyn_va: u64,
    pub(super) qkv_va: u64,
    pub(super) ffn_gu_va: u64,
    pub(super) act_qs: u64,
    pub(super) act_ds: u64,
    pub(super) act_dsum: u64,
    pub(super) part_ids_va: u64,
    pub(super) part_vals_va: u64,
    pub(super) graph_vram_va: u64,
    pub(super) graph_sys: GpuSysBuf,
    pub(super) inj_cap: usize,
    pub(super) dft_cap: usize,
    pub(super) inj_cache: [InjCached; MAX_BLOCK],
    pub(super) dft_cache: [DftCached; MAX_BLOCK],
    pub(super) patch_copies: DflashPatchBatch,
    // Coherent sysmem handoff cluster (emb + gates + top-16 candidates).
    pub(super) emb_sys: GpuSysBuf,
    pub(super) gates_sys: GpuSysBuf,
    pub(super) cand_ids_sys: GpuSysBuf,
    pub(super) cand_vals_sys: GpuSysBuf,
    // Reusable CPU buffers for selector walk.
    pub(super) emb_host: Vec<f32>,
    pub(super) cand_ids_host: Vec<u32>,
    pub(super) cand_vals_host: Vec<f32>,
    pub(super) gates_host: Vec<f32>,
    // Counters.
    pub(crate) inject_ns: u64,
    pub(crate) draft_ns: u64,
    pub(crate) draft_calls: u64,
}

pub(crate) struct DFlash2InjectJob {
    pub(super) iv: u64,
    pub(super) sem_abs_off: usize,
    pub(super) target: u32,
    pub(super) pos0: usize,
    pub(super) n_tok: usize,
    pub(super) t0: u64,
    pub(super) stage: DFlash2FenceStage,
}

pub(crate) struct DFlash2DraftJob {
    pub(super) dv: u64,
    pub(super) sem_abs_off: usize,
    pub(super) target: u32,
    pub(super) anchor_tok: u32,
    pub(super) n_draft: usize,
    pub(super) p_min: f32,
    pub(super) t0: u64,
    pub(super) stage: DFlash2FenceStage,
}

#[derive(Clone, Copy)]
pub(super) enum DFlash2FenceStage {
    WaitDma { copy_sem: u32, deadline: u64 },
    WaitCompute { deadline: u64 },
    Done,
}

pub(crate) type DrainingFence = (u32, u64, &'static str);
pub(crate) type DrainingFences = (Option<DrainingFence>, Option<DrainingFence>);

impl DFlash2InjectJob {
    pub(crate) fn draining_fences(&self) -> DrainingFences {
        match self.stage {
            DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                (None, Some((copy_sem, deadline, "df2_inject_dma")))
            }
            DFlash2FenceStage::WaitCompute { deadline } => {
                (Some((self.target, deadline, "df2_inject")), None)
            }
            DFlash2FenceStage::Done => (None, None),
        }
    }
}

impl DFlash2DraftJob {
    pub(crate) fn draining_fences(&self) -> DrainingFences {
        match self.stage {
            DFlash2FenceStage::WaitDma { copy_sem, deadline } => {
                (None, Some((copy_sem, deadline, "df2_draft_dma")))
            }
            DFlash2FenceStage::WaitCompute { deadline } => {
                (Some((self.target, deadline, "df2_draft")), None)
            }
            DFlash2FenceStage::Done => (None, None),
        }
    }
}

impl NvGpuDFlash2 {
    pub(crate) fn kv_slab_range(&self) -> (u64, usize) {
        (self.kv_slab_va, self.kv_slab_bytes)
    }

    pub(crate) fn reset_host_cursors(&mut self) {
        self.kv_len = 0;
        self.kv_next_pos = 0;
    }

    pub(crate) fn reset_prof(&mut self) {
        self.inject_ns = 0;
        self.draft_ns = 0;
        self.draft_calls = 0;
    }
}
