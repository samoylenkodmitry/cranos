use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_dflash2::{DFlash2InjectJob, DrainingFences};
use alloc::boxed::Box;
use cranos_runtime::vram_layout::ResumableBatchState;

use super::super::config::{BatchLogitsMode, HeadMode};
use super::super::graph::GraphBuildJob;
use super::super::kernels::MAX_BATCH;

pub(in crate::nvgpu_qwen4) enum BatchSubStage {
    Idle,
    BuildingGraph(Box<GraphBuildJob>),
    WaitQsaPatchDma {
        g_slot: usize,
        qmd_prof: bool,
        gv: u64,
        gsys: GpuSysBuf,
        msys: GpuSysBuf,
        tail_first_add: usize,
        tail_first_skip: usize,
        tail_last_slot: usize,
        n_handoffs: usize,
        copy_sem: u32,
        deadline: u64,
        t_patch0: u64,
    },
    WaitPrePatchDma {
        layer_idx: usize,
        entry_slot: usize,
        poff: usize,
        target: u32,
        copy_sem: u32,
        deadline: u64,
        t_patch0: u64,
        layer_t0: u64,
    },
    WaitPreCompute {
        layer_idx: usize,
        target: u32,
        deadline: u64,
        t_pre0: u64,
        layer_t0: u64,
    },
    WaitMoePatchDma {
        layer_idx: usize,
        shexp_first: usize,
        soff: usize,
        target: u32,
        copy_sem: u32,
        deadline: u64,
        hit_cnt: usize,
        miss_cnt: usize,
        layer_t0: u64,
    },
    WaitMoeCompute {
        layer_idx: usize,
        target: u32,
        deadline: u64,
        hit_cnt: usize,
        miss_cnt: usize,
        t_wait0: u64,
        layer_t0: u64,
    },
    WaitTailPatchDma {
        target: u32,
        copy_sem: u32,
        deadline: u64,
        t_patch0: u64,
    },
    WaitTailCompute {
        target: u32,
        deadline: u64,
        t_tail0: u64,
    },
    WaitDflashInject(DFlash2InjectJob),
}

impl BatchSubStage {
    pub(in crate::nvgpu_qwen4) fn draining_fences(&self) -> DrainingFences {
        match self {
            Self::Idle => (None, None),
            Self::BuildingGraph(gb) => (None, gb.draining_copy_fence()),
            Self::WaitQsaPatchDma {
                copy_sem, deadline, ..
            } => (None, Some((*copy_sem, *deadline, "q4_qsa_patch_dma"))),
            Self::WaitPrePatchDma {
                copy_sem, deadline, ..
            } => (None, Some((*copy_sem, *deadline, "q4_pre_patch_dma"))),
            Self::WaitPreCompute {
                target, deadline, ..
            } => (Some((*target, *deadline, "q4_pre_b")), None),
            Self::WaitMoePatchDma {
                copy_sem, deadline, ..
            } => (None, Some((*copy_sem, *deadline, "q4_moe_patch_dma"))),
            Self::WaitMoeCompute {
                target, deadline, ..
            } => (Some((*target, *deadline, "q4_shexp_moe_b")), None),
            Self::WaitTailPatchDma {
                copy_sem, deadline, ..
            } => (None, Some((*copy_sem, *deadline, "q4_tail_patch_dma"))),
            Self::WaitTailCompute {
                target, deadline, ..
            } => (Some((*target, *deadline, "q4_tail_b")), None),
            Self::WaitDflashInject(inj) => inj.draining_fences(),
        }
    }
}

pub(in crate::nvgpu_qwen4) enum CommitSubStage {
    WaitCommitDma {
        copy_sem: u32,
        deadline: u64,
        target: u32,
        k_acc: usize,
        pos0: usize,
        hpos: usize,
        t0: u64,
    },
    WaitCommitCompute {
        target: u32,
        deadline: u64,
        k_acc: usize,
        pos0: usize,
        hpos: usize,
        t0: u64,
    },
    WaitDflashInject {
        inj: DFlash2InjectJob,
        k_acc: usize,
    },
    Done,
}

pub(in crate::nvgpu_qwen4) struct Qwen4CommitJob {
    pub(in crate::nvgpu_qwen4) stage: CommitSubStage,
}

impl Qwen4CommitJob {
    pub(in crate::nvgpu_qwen4) fn draining_fences(&self) -> DrainingFences {
        match &self.stage {
            CommitSubStage::WaitCommitDma {
                copy_sem, deadline, ..
            } => (None, Some((*copy_sem, *deadline, "q4_commit_dma"))),
            CommitSubStage::WaitCommitCompute {
                target, deadline, ..
            } => (Some((*target, *deadline, "q4_commit")), None),
            CommitSubStage::WaitDflashInject { inj, .. } => inj.draining_fences(),
            CommitSubStage::Done => (None, None),
        }
    }
}

pub(in crate::nvgpu_qwen4) struct Qwen4BatchJob {
    pub(in crate::nvgpu_qwen4) tokens: [u32; MAX_BATCH],
    pub(in crate::nvgpu_qwen4) b_tok: usize,
    pub(in crate::nvgpu_qwen4) pos0: usize,
    pub(in crate::nvgpu_qwen4) mode: BatchLogitsMode,
    pub(in crate::nvgpu_qwen4) commit: bool,
    pub(in crate::nvgpu_qwen4) inject_skip: usize,
    pub(in crate::nvgpu_qwen4) head: HeadMode,
    pub(in crate::nvgpu_qwen4) has_ple: bool,
    pub(in crate::nvgpu_qwen4) hpos_start: usize,
    pub(in crate::nvgpu_qwen4) any_sparse: bool,
    pub(in crate::nvgpu_qwen4) n_pool_max: usize,
    pub(in crate::nvgpu_qwen4) spec_budget: usize,
    pub(in crate::nvgpu_qwen4) work_ns: u64,
    pub(in crate::nvgpu_qwen4) progress: ResumableBatchState,
    pub(in crate::nvgpu_qwen4) sub: BatchSubStage,
    pub(in crate::nvgpu_qwen4) g_slot: usize,
    pub(in crate::nvgpu_qwen4) qmd_prof: bool,
    pub(in crate::nvgpu_qwen4) gv: u64,
    pub(in crate::nvgpu_qwen4) gsys: Option<GpuSysBuf>,
    pub(in crate::nvgpu_qwen4) msys: Option<GpuSysBuf>,
    pub(in crate::nvgpu_qwen4) tail_first_add: usize,
    pub(in crate::nvgpu_qwen4) tail_first_skip: usize,
    pub(in crate::nvgpu_qwen4) tail_last_slot: usize,
    pub(in crate::nvgpu_qwen4) n_handoffs: usize,
    pub(in crate::nvgpu_qwen4) prev_had_cpu_miss: bool,
    pub(in crate::nvgpu_qwen4) layer_added: [bool; 48],
}
