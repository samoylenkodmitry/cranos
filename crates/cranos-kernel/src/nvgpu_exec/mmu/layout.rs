use alloc::string::String;

use cranos_runtime::kernel_nvexec_net_fat32_vfs_hotpath::{
    NvexecVramLayoutErrArgs, write_nvexec_vram_layout_err_into,
};
use cranos_runtime::vram_layout::{
    DEFAULT_PT_VRAM_BYTES, VramLayout, VramLayoutRequest, responsive_ui_vram_budget,
};

use crate::fb;
use crate::nvgpu::{self, DEFAULT_VRAM_TOTAL_BYTES};

pub(in super::super) fn compute_live_vram_layout() -> Result<VramLayout, String> {
    let (fb_off, pitch_bytes, scanout_rows, scanout_w, scanout_h) =
        match (fb::live_fb_info(), nvgpu::gpu_bar1_phys()) {
            (Some(info), Some(bar1_base)) if info.stride > 0 && info.height > 0 => {
                let off = info
                    .bar1_ptr
                    .checked_sub(bar1_base)
                    .filter(|&o| (o & 0xFFF) == 0)
                    .unwrap_or(0);
                let w = if info.width > 0 {
                    info.width
                } else {
                    info.stride
                };
                (
                    off,
                    (info.stride as u64) * 4,
                    info.height as u64,
                    w,
                    info.height,
                )
            }
            _ => (0, 1920 * 4, 1080, 1920, 1080),
        };
    let (_, _, display_count) = crate::vram_arbiter::live_scanout_geometry();
    let budget = responsive_ui_vram_budget(
        DEFAULT_VRAM_TOTAL_BYTES,
        scanout_w,
        scanout_h,
        display_count,
        crate::gpu_bridge::active_venus_client_count(),
    );
    VramLayout::compute(VramLayoutRequest {
        fb_off,
        pitch_bytes,
        scanout_rows,
        total_vram_bytes: DEFAULT_VRAM_TOTAL_BYTES,
        pt_bytes: DEFAULT_PT_VRAM_BYTES,
        min_ui_pool_bytes: budget.ui_pool_min_bytes(),
        swap_slots: budget.buffers_per_display,
        swap_include_block_linear: true,
    })
    .map_err(|e| {
        let mut msg = String::with_capacity(96);
        write_nvexec_vram_layout_err_into(
            &e,
            NvexecVramLayoutErrArgs {
                fb_off,
                pitch_bytes,
                scanout_rows,
            },
            &mut msg,
        );
        msg
    })
}
