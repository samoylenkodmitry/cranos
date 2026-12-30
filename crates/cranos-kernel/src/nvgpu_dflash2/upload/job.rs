use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::DFlash2Model;

use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_qwen4::{DenseMat, VramSlab};

use super::super::types::{DfKernels, DfLayerGpu};

pub(crate) struct DFlash2UploadJob {
    pub(in crate::nvgpu_dflash2) filename: String,
    pub(in crate::nvgpu_dflash2) model: Option<DFlash2Model<'static>>,
    pub(super) df_q4: bool,
    pub(in crate::nvgpu_dflash2) t0: u64,
    pub(in crate::nvgpu_dflash2) before_mib: u64,
    pub(super) max_seq_len: usize,
    pub(in crate::nvgpu_dflash2) win_cap: usize,
    pub(super) w_bytes: u64,
    pub(super) kv_layer_bytes: u64,
    pub(in crate::nvgpu_dflash2) kv_total: u64,
    pub(super) scr_bytes: u64,
    pub(super) graph_bytes: usize,
    pub(in crate::nvgpu_dflash2) kv_slab_va: u64,
    pub(super) w_slab: Option<VramSlab>,
    pub(in crate::nvgpu_dflash2) scr: Option<VramSlab>,
    pub(in crate::nvgpu_dflash2) graph_sys: Option<GpuSysBuf>,
    pub(in crate::nvgpu_dflash2) sys: Option<GpuSysBuf>,
    pub(in crate::nvgpu_dflash2) k: DfKernels,
    pub(in crate::nvgpu_dflash2) lm_head: DenseMat,
    pub(in crate::nvgpu_dflash2) logits_va: u64,
    pub(in crate::nvgpu_dflash2) cos_va: u64,
    pub(in crate::nvgpu_dflash2) sin_va: u64,
    pub(in crate::nvgpu_dflash2) fc: DenseMat,
    pub(in crate::nvgpu_dflash2) enc_output_norm: u64,
    pub(in crate::nvgpu_dflash2) output_norm: u64,
    pub(in crate::nvgpu_dflash2) selector_hidden: DenseMat,
    pub(in crate::nvgpu_dflash2) layers: Vec<DfLayerGpu>,
    pub(super) alloc_step: u8,
    pub(super) alloc_waiting: bool,
    pub(super) next_layer: usize,
    pub(super) kv_zero_off: usize,
    pub(super) base_uploaded: bool,
}

impl DFlash2UploadJob {
    pub(crate) fn is_waiting_card_rpc(&self) -> bool {
        self.alloc_waiting
    }
}
