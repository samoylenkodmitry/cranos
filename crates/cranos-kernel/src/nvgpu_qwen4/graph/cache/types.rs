use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::nvgpu_card::GpuSysBuf;
use cranos_runtime::vram_layout::ResumableGraphBuildState;

use super::super::super::config::HeadMode;
use super::super::super::state::{LayerHandoff, QsaPatch};
use super::super::super::vram::ChainCheckpoint;

pub(in crate::nvgpu_qwen4) struct CachedGraph {
    pub(in crate::nvgpu_qwen4) vram_va: u64,
    pub(in crate::nvgpu_qwen4) sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) moe_sys: GpuSysBuf,
    pub(in crate::nvgpu_qwen4) btok: usize,
    pub(in crate::nvgpu_qwen4) commit: bool,
    pub(in crate::nvgpu_qwen4) head: HeadMode,
    pub(in crate::nvgpu_qwen4) qmd_prof: bool,
    pub(in crate::nvgpu_qwen4) last_use: u64,
    pub(in crate::nvgpu_qwen4) handoffs: Vec<LayerHandoff>,
    pub(in crate::nvgpu_qwen4) tail_first_add: usize,
    pub(in crate::nvgpu_qwen4) tail_first_skip: usize,
    pub(in crate::nvgpu_qwen4) tail_last_slot: usize,
    pub(in crate::nvgpu_qwen4) ple_hpos_off: Option<usize>,
    pub(in crate::nvgpu_qwen4) qsa_patches: Vec<QsaPatch>,
    pub(in crate::nvgpu_qwen4) qsa_sparse_armed: bool,
    pub(in crate::nvgpu_qwen4) qsa_sk_armed: bool,
    pub(in crate::nvgpu_qwen4) prof_names: Vec<&'static str>,
    pub(in crate::nvgpu_qwen4) moe_names: Vec<&'static str>,
}

pub(in crate::nvgpu_qwen4) struct GraphBuildJob {
    pub(in crate::nvgpu_qwen4) slot: usize,
    pub(in super::super) b_tok: usize,
    pub(in super::super) commit: bool,
    pub(in super::super) head: HeadMode,
    pub(in super::super) qmd_prof: bool,
    pub(super) tick: u64,
    pub(super) state: ResumableGraphBuildState,
    pub(in super::super) cb_cp: Option<ChainCheckpoint>,
    pub(in super::super) seg_first_add: usize,
    pub(in super::super) seg_first_skip: usize,
    pub(in super::super) last_combine_slot: usize,
    pub(in super::super) prev_fused_add: Option<usize>,
    pub(in super::super) ple_hpos_off: Option<usize>,
    pub(in super::super) handoffs: Vec<LayerHandoff>,
    pub(in super::super) qsa_patches: Vec<QsaPatch>,
    pub(in super::super) moe_names: Vec<&'static str>,
    pub(in super::super) tail_first_add: usize,
    pub(in super::super) tail_first_skip: usize,
    pub(in super::super) tail_last_slot: usize,
    pub(super) dma_wait: Option<(u32, u64)>,
}

impl GraphBuildJob {
    pub(in crate::nvgpu_qwen4) fn draining_copy_fence(&self) -> Option<(u32, u64, &'static str)> {
        self.dma_wait
            .map(|(copy_sem, deadline)| (copy_sem, deadline, "q4_graph_dma"))
    }
}

pub(in crate::nvgpu_qwen4) enum GraphSelectOutcome {
    Ready(usize),
    Building(Box<GraphBuildJob>),
}
