use alloc::string::String;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    encode_ui_aurora_params, encode_ui_composite_rect_params, encode_ui_frost_h_params,
    encode_ui_frost_v_masked_params, encode_ui_glass_h_params, encode_ui_glass_v_tint_params,
    write_ui_frost_scratch_err_into, write_ui_glass_scratch_err_into,
};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    GlassBlurPlanError, plan_frost_scratch, plan_glass_blur_rect,
};
use cranos_runtime::vram_layout::pack_rgb_tint;

use crate::cpu;
use crate::fb;
use crate::nvgpu_exec::{self, ComputeState};
use crate::nvgpu_ui_kernels;

use super::state::{READBACK_BUF, UI_GPU, UiGpuState, is_ready};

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

pub(super) fn launch_aurora(
    st: &mut ComputeState,
    ui: &UiGpuState,
    frame_idx: u32,
) -> Result<(), String> {
    let p = encode_ui_aurora_params(
        ui.gop_va,
        ui.width,
        ui.height,
        ui.stride_px,
        frame_idx,
        ui.is_bgrx,
    );
    let grid_x = ui.width.saturating_mul(ui.height).div_ceil(256);
    st.launch_single_sync(
        &nvgpu_ui_kernels::K_UI_AURORA_1080P,
        ui.aurora_prog,
        grid_x,
        256,
        &p,
    )?;
    st.fb_flush();
    Ok(())
}

fn sync_gop_to_shadow(st: &mut ComputeState, ui: &UiGpuState) -> Result<(), String> {
    let sp = ui.stride_px as usize;
    let w = ui.width as usize;
    let h = ui.height as usize;
    let strided_px = sp
        .checked_mul(h)
        .ok_or_else(|| String::from("GOP readback size overflow"))?;
    let mut readback = READBACK_BUF.lock();
    if readback.len() < strided_px {
        readback.resize(strided_px, 0);
    }
    let raw_bytes = unsafe {
        core::slice::from_raw_parts_mut(readback.as_mut_ptr() as *mut u8, strided_px * 4)
    };
    st.download_bytes_from_vram(ui.gop_va, raw_bytes)?;
    if !fb::write_shadow_pixels_strided(&readback[..strided_px], w, h, sp) {
        return Err(String::from("invalid GOP stride/width geometry"));
    }
    Ok(())
}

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

/// Renders one `sm_75` procedural aurora frame directly in GDDR6 GOP VRAM.
/// If `sync_shadow` is true, downloads the rendered frame into `fb::shadow` for `/screen.bmp`.
pub fn render_aurora_frame(frame_idx: u32, sync_shadow: bool) -> Result<u64, String> {
    if !is_ready() {
        return Err(String::from(
            "RTX 2070 UI engine not attached (init GPU first)",
        ));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    let t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| {
        launch_aurora(st, ui, frame_idx)?;
        if sync_shadow {
            sync_gop_to_shadow(st, ui)?;
        }
        Ok(())
    })?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}
