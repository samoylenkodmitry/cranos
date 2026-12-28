//! Bare-metal CranOS Native Vulkan 1.2 Execution Engine & Zero-Copy VRAM-to-PDISP Scanout (Phase 6).
//!
//! Runs directly on the NVIDIA Turing (`TU106M`, `sm_75`) GSP-RM hardware engines with
//! **zero Linux `gpu-service` micro-VM**:
//! - `TURING_A` (`0xC597`) 3D graphics render passes (`vkBeginRenderPass` .. `vkCmdDraw`)
//! - `TURING_COMPUTE_A` (`0xC5C0`) compute pipelines (`vkCmdDispatch`)
//! - `TURING_DMA_COPY_A` (`0xC5B5`) transfer queue (`vkCmdCopyBuffer`) and zero-copy
//!   VRAM-to-PDISP scanout (`vkQueuePresentKHR` -> `nvgpu_ui::present_vram_rect`)
//! - Native VirtIO-GPU Venus (`vn_protocol`) binary wire command stream decoder/executor.

mod bench;
mod resources;
mod state;
mod submit;

pub use bench::{
    execute_venus_hex, pv_vsock_status_json, run_pv_vsock_selftest_json, run_vulkan_hardware_bench,
    status_json,
};
pub use state::reset_slab;
