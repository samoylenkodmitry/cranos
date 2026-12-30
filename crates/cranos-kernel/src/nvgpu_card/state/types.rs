use alloc::vec::Vec;

use cranos_runtime::card_link::{CardMemory, OpenCard};
use cranos_runtime::card_queue::CardQueue;
use cranos_runtime::iommu_domain::ReadWindow;

use crate::nvgpu_exec::LoadedKernels;

use super::super::sys_buf::GpuSysBuf;

pub(in super::super) const LMEM_BYTES: u64 = 32 << 20;
pub(in super::super) const CODE_BYTES: u64 = 8 << 20;
pub(in super::super) const STAGE_TOTAL_BYTES: u64 = 4 << 20;
pub(in super::super) const SCRATCH_QMD_OFF: usize = (STAGE_TOTAL_BYTES as usize) - 0x1000;
pub(in super::super) const STAGE_USABLE_BYTES: usize = SCRATCH_QMD_OFF;
pub(in super::super) const CARD_OPEN_TIMEOUT_MS: u64 = 2_500;
pub(in super::super) const CARD_RPC_TIMEOUT_MS: u64 = 2_000;
pub(in super::super) const CARD_LEAVE_TIMEOUT_MS: u64 = 5_000;

pub(in super::super) enum PendingGive {
    Window {
        window: ReadWindow,
        deadline_ns: u64,
    },
    Vram {
        id: u32,
        deadline_ns: u64,
    },
    Sys {
        id: u32,
        deadline_ns: u64,
    },
}

#[derive(Clone, Copy)]
pub(in super::super) struct PendingWindow {
    pub(in super::super) window: ReadWindow,
    pub(in super::super) deadline_ns: u64,
    pub(in super::super) rpc_start_ns: u64,
    pub(in super::super) iommu_us: u64,
}

pub struct SharedCardState {
    pub(in super::super) open: OpenCard,
    pub(in super::super) bar0: u64,
    pub(in super::super) compute_q: CardQueue,
    pub(in super::super) copy_q: CardQueue,
    pub(in super::super) local_mem: CardMemory,
    pub(in super::super) code_mem: CardMemory,
    pub(in super::super) code_cur: u64,
    pub(in super::super) code_base_mark: u64,
    pub(in super::super) stage_mem: CardMemory,
    pub(in super::super) stage_buf: GpuSysBuf,
    pub(in super::super) scratch_qmd: GpuSysBuf,
    pub(in super::super) vram_allocs: Vec<CardMemory>,
    pub(in super::super) vram_total_mib: u64,
    pub(in super::super) vram_bytes_used: u64,
    pub(in super::super) sys_allocs: Vec<CardMemory>,
    pub(in super::super) weights_window: Option<(u32, ReadWindow, u64)>,
    pub(in super::super) pending_window: Option<PendingWindow>,
    pub(in super::super) pending_vram_take: Option<u64>,
    pub(in super::super) pending_sys_take: Option<(u64, u64)>,
    pub(in super::super) pending_give: Option<PendingGive>,
    pub(in super::super) last_copy_sem: u32,
    pub(in super::super) last_compute_sem: u32,
    pub(in super::super) planned_compute_sem: u32,
    pub kernels: LoadedKernels,
    pub(in super::super) lost: bool,
}
