use alloc::string::String;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    encode_ui_frost_h_params, encode_ui_frost_v_masked_params, write_ui_frost_scratch_err_into,
};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::plan_frost_scratch;

use crate::nvgpu_exec;
use crate::nvgpu_ui::state::{UI_GPU, is_ready};
use crate::nvgpu_ui_kernels;

/// Bit-exact GPU separable box frost (`ui_frost_box_h` + `ui_frost_box_v_masked`) applied to
/// `dst_va` strictly behind translucent pixels (`0 < eff_alpha < 255`) of `mask_va`, using
/// transient `gop_scratch` for the intermediate horizontal pass (zero `ui_pool` allocation).
#[allow(clippy::too_many_arguments)]
pub fn frost_vram_rect(
    dst_va: u64,
    dst_pitch_px: u32,
    mask_va: u64,
    mask_pitch_px: u32,
    dst_x: u32,
    dst_y: u32,
    mask_x: u32,
    mask_y: u32,
    vw: u32,
    vh: u32,
    bound_x0: u32,
    bound_y0: u32,
    bound_x1: u32,
    bound_y1: u32,
    radius: u8,
    opacity: u8,
) -> Result<(), String> {
    if vw == 0 || vh == 0 || radius == 0 || opacity == 0 {
        return Ok(());
    }
    if !is_ready() {
        return Err(String::from("nvgpu_ui not attached"));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    if ui.scratch_va == 0 || ui.scratch_bytes == 0 {
        return Err(String::from("GOP scratch unavailable for frost pass"));
    }
    let r = u32::from(radius);
    let scratch_plan =
        match plan_frost_scratch(dst_y, vh, bound_y0, bound_y1, vw, radius, ui.scratch_bytes) {
            Ok(Some(plan)) => plan,
            Ok(None) => return Ok(()),
            Err((scratch_need, cap)) => {
                let mut err = String::with_capacity(64);
                write_ui_frost_scratch_err_into(&mut err, scratch_need, cap);
                return Err(err);
            }
        };
    let hy0 = scratch_plan.hy0;
    let hh = scratch_plan.hh;

    // Horizontal pass (56 bytes, p_dst at offset 16).
    let ph = encode_ui_frost_h_params(
        dst_va,
        dst_pitch_px,
        ui.scratch_va,
        vw,
        dst_x,
        hy0,
        vw,
        hh,
        bound_x0,
        bound_x1,
        r,
    );

    // Vertical masked pass (88 bytes, p_mask at 16, p_dst at 32).
    let pv = encode_ui_frost_v_masked_params(
        ui.scratch_va,
        vw,
        mask_va,
        mask_pitch_px,
        dst_va,
        dst_pitch_px,
        dst_x,
        dst_y,
        mask_x,
        mask_y,
        vw,
        vh,
        hy0,
        bound_y0,
        bound_y1,
        r,
        u32::from(opacity),
    );

    let grid_h = vw.saturating_mul(hh).div_ceil(256);
    let grid_v = vw.saturating_mul(vh).div_ceil(256);
    nvgpu_exec::with_compute(|st| {
        st.launch_single_sync(
            &nvgpu_ui_kernels::K_UI_FROST_BOX_H,
            ui.frost_box_h_prog,
            grid_h,
            256,
            &ph,
        )?;
        st.launch_single_sync(
            &nvgpu_ui_kernels::K_UI_FROST_BOX_V_MASKED,
            ui.frost_box_v_masked_prog,
            grid_v,
            256,
            &pv,
        )?;
        st.fb_flush();
        Ok(())
    })
}
