use alloc::string::String;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    encode_ui_glass_h_params, encode_ui_glass_v_tint_params, write_ui_glass_scratch_err_into,
};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    GlassBlurPlanError, plan_glass_blur_rect,
};
use cranos_runtime::vram_layout::pack_rgb_tint;

use crate::cpu;
use crate::nvgpu_exec;
use crate::nvgpu_ui::state::{UI_GPU, is_ready};
use crate::nvgpu_ui_kernels;

use super::shadow::sync_gop_to_shadow;

/// Runs the two-pass separable `sm_75` compute backdrop glass blur + tint + 1 px rim highlight
/// over rectangle `(x, y, w, h)` directly in GOP VRAM using the free `GOP_VRAM_RESERVE` scratch.
/// Returns GPU wall time in microseconds, or skips cleanly when GPU DMA is busy with LLM work.
#[expect(
    clippy::too_many_arguments,
    reason = "public kernel HTTP endpoint helper called from net.rs"
)]
pub fn apply_glass_blur_rect(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    radius: u32,
    tint_rgb: u32,
    alpha_u8: u8,
    sync_shadow: bool,
) -> Result<u64, String> {
    if !is_ready() {
        return Err(String::from(
            "RTX 2070 UI engine not attached (init GPU first)",
        ));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    if ui.scratch_va == 0 || ui.scratch_bytes == 0 {
        return Err(String::from("GOP reserve scratch unavailable"));
    }
    let plan = match plan_glass_blur_rect(x, y, w, h, ui.width, ui.height, ui.scratch_bytes) {
        Ok(p) => p,
        Err(GlassBlurPlanError::OutOfBounds) => {
            return Err(String::from("glass blur rectangle out of bounds"));
        }
        Err(GlassBlurPlanError::ScratchTooSmall { rw, rh, need, cap }) => {
            let mut err = String::with_capacity(80);
            write_ui_glass_scratch_err_into(&mut err, rw, rh, need, cap);
            return Err(err);
        }
    };
    let rw = plan.rw;
    let rh = plan.rh;
    let rad = radius.clamp(1, 12);
    let tint_packed = pack_rgb_tint(tint_rgb, ui.is_bgrx);
    let grid_x = rw.saturating_mul(rh).div_ceil(256);

    let ph = encode_ui_glass_h_params(
        ui.gop_va,
        ui.scratch_va,
        x,
        y,
        rw,
        rh,
        ui.width,
        ui.stride_px,
        rad,
    );

    let pv = encode_ui_glass_v_tint_params(
        ui.scratch_va,
        ui.gop_va,
        x,
        y,
        rw,
        rh,
        ui.stride_px,
        rad,
        tint_packed,
        alpha_u8,
    );

    if !crate::vram_arbiter::can_submit_ui_gpu() {
        return Err(String::from("GPU busy with LLM decode/DMA; yielded"));
    }
    let t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| {
        st.launch_single_sync(
            &nvgpu_ui_kernels::K_UI_GLASS_BLUR_H,
            ui.glass_blur_h_prog,
            grid_x,
            256,
            &ph,
        )?;
        st.launch_single_sync(
            &nvgpu_ui_kernels::K_UI_GLASS_BLUR_V_TINT,
            ui.glass_blur_v_prog,
            grid_x,
            256,
            &pv,
        )?;
        st.fb_flush();
        if sync_shadow {
            sync_gop_to_shadow(st, ui)?;
        }
        Ok(())
    })?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}
