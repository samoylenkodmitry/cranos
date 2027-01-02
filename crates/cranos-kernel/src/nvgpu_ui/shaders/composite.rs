use alloc::string::String;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::encode_ui_composite_rect_params;

use crate::nvgpu_exec;
use crate::nvgpu_ui::state::{UI_GPU, is_ready};
use crate::nvgpu_ui_kernels;

/// Bit-exact GPU SrcOver (premultiplied or straight-alpha) / opaque rect composite directly in
/// GDDR6 VRAM (`sm_75` `ui_composite_rect`, zero PCIe readback, ~53 us full 1080p).
#[allow(clippy::too_many_arguments)]
pub fn composite_vram_rect(
    dst_va: u64,
    dst_pitch_px: u32,
    src_va: u64,
    src_pitch_px: u32,
    dst_x: u32,
    dst_y: u32,
    src_x: u32,
    src_y: u32,
    w: u32,
    h: u32,
    blend: bool,
    swap_rb: bool,
    straight_alpha: bool,
    opacity: u8,
) -> Result<(), String> {
    if w == 0 || h == 0 || opacity == 0 {
        return Ok(());
    }
    if !is_ready() {
        return Err(String::from("nvgpu_ui not attached"));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    let flags = (u32::from(blend))
        | (u32::from(swap_rb) << 1)
        | (u32::from(straight_alpha) << 2)
        | (u32::from(opacity) << 8);
    // Exact CUDA sm_75 ABI parameter layout (56 bytes, p_src 8-byte aligned at offset 16).
    let p = encode_ui_composite_rect_params(
        dst_va,
        dst_pitch_px,
        src_va,
        src_pitch_px,
        dst_x,
        dst_y,
        src_x,
        src_y,
        w,
        h,
        flags,
    );
    let grid_x = w.saturating_mul(h).div_ceil(256);
    nvgpu_exec::with_compute(|st| {
        st.launch_single_sync(
            &nvgpu_ui_kernels::K_UI_COMPOSITE_RECT,
            ui.composite_rect_prog,
            grid_x,
            256,
            &p,
        )?;
        st.fb_flush();
        Ok(())
    })
}
