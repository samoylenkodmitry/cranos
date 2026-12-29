mod debug_view;
mod display;
mod firmware;
mod legacy_pc;
mod memory_bus;
mod mtrrs;
mod storage_diag;

pub(super) use debug_view::{UefiDebugView, UefiScalarSnap};
pub(super) use display::{FbBlitOutcome, blit_bochs_fb_to_window, remap_bochs_fb};
pub(super) use firmware::{
    LoadedFirmware, push_capped_log, read_firmware, read_flash_slice, tail_string,
    write_flash_slice,
};
pub(super) use legacy_pc::LegacyPcState;
pub(super) use memory_bus::{
    SvmUefiMmioBus, array_to_regs, fetch_uefi_insn, regs_to_array, translate_any_mode,
};
pub(super) use mtrrs::ShadowMtrrs;
pub(super) use storage_diag::{
    record_fatal_cow_stop, resolve_overlay_container, sync_temp_disk_tracker,
};
