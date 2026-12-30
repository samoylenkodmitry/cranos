mod ept_layout;
mod exits;
mod guest_state;
mod stage_loop;

pub(in crate::vtx) use ept_layout::{VTX_UEFI_LFB_CHUNKS, VTX_UEFI_RAM_CHUNKS};
pub(super) use ept_layout::{
    VTX_UEFI_ROM_CHUNK_IDX, VTX_UEFI_TOTAL_CHUNKS, build_uefi_ept, read_lfb_from_sparse_frames,
};
pub(super) use guest_state::VtxVcpuNvmeMem;
pub(super) use stage_loop::UefiLoopStop;
