use cranos_runtime::backdrop_effect::MAX_CUMULATIVE_MARGIN_PX;
use cranos_runtime::compositor::FrameSubmission;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    gpu_comp_clamp_backdrop_radius, gpu_comp_clip_layer_blit, gpu_comp_plan_work_scratch,
};

use crate::nvgpu_ui;

use super::super::state::{GpuCompositorState, find_window_tex_idx};

// 4. Composite in GDDR6 VRAM onto `swap_slots[sub.back_slot]` (ZERO PCIe readbacks!).
// When backdrop frost expands `read_bounds` beyond `sub.damage` and fits alongside the H-pass
// buffer inside `gop_scratch`, evaluate into `work_va` at the top of `gop_scratch` and copy
// strictly `sub.damage` into `back_va` so pixels outside `sub.damage` never suffer border clamping.
pub(super) fn composite_vram_frame(
    st: &mut GpuCompositorState,
    width: u32,
    height: u32,
    sub: FrameSubmission,
    scratch_region: Option<(u64, u64)>,
) -> Result<(u64, u32), ()> {
    let back_va = st.swap_slots[sub.back_slot].unwrap().gpu_va;
    let back_pitch_bytes = st.swap_pitch_bytes;
    let back_pitch_px = back_pitch_bytes / 4;
    let primary_va = st.primary_tex.as_ref().unwrap().slice.gpu_va;
    let primary_pitch_px = st.primary_tex.as_ref().unwrap().pitch_bytes / 4;
    let is_bgrx = nvgpu_ui::gop_geometry().is_some_and(|(_, _, _, bgrx)| bgrx);
    let rb = sub.read_bounds;
    let plan = gpu_comp_plan_work_scratch(rb, sub.damage, back_va, back_pitch_px, scratch_region);
    let use_work_scratch = plan.use_work_scratch;
    let target_va = plan.target_va;
    let target_pitch_px = plan.target_pitch_px;
    let ox = plan.offset_x;
    let oy = plan.offset_y;
    let b_x0 = plan.bounds_x0;
    let b_y0 = plan.bounds_y0;
    let b_x1 = plan.bounds_x1;
    let b_y1 = plan.bounds_y1;

    if nvgpu_ui::composite_vram_rect(
        target_va,
        target_pitch_px,
        primary_va,
        primary_pitch_px,
        b_x0,
        b_y0,
        rb.x,
        rb.y,
        rb.width,
        rb.height,
        false,
        is_bgrx,
        false,
        255,
    )
    .is_err()
    {
        return Err(());
    }

    for i in 0..st.planned_scratch.len() {
        let pl = st.planned_scratch[i];
        let Some(wt_idx) = find_window_tex_idx(&st.window_textures, pl.window_id, pl.backing_gen)
        else {
            continue;
        };
        let wt = &st.window_textures[wt_idx];
        let Some(blit) =
            gpu_comp_clip_layer_blit(pl.dst_x, pl.dst_y, pl.src_crop, width, height, rb, ox, oy)
        else {
            continue;
        };
        let tex_pitch_px = wt.pitch_bytes / 4;
        if pl.has_backdrop_effect && pl.substitutes_protected {
            // Never let the raw in-place GPU frost shader read live protected VRAM pixels;
            // fail closed to the sanitized reference path that enforces protected substitution.
            st.protected_substitutions += 1;
            return Err(());
        }
        let clamped_radius = gpu_comp_clamp_backdrop_radius(
            pl.backdrop_margin_px,
            pl.backdrop_blur_radius,
            MAX_CUMULATIVE_MARGIN_PX,
        );
        if clamped_radius > 0
            && nvgpu_ui::frost_vram_rect(
                target_va,
                target_pitch_px,
                wt.slice.gpu_va,
                tex_pitch_px,
                blit.target_x,
                blit.target_y,
                blit.src_x,
                blit.src_y,
                blit.width,
                blit.height,
                b_x0,
                b_y0,
                b_x1,
                b_y1,
                clamped_radius,
                pl.opacity,
            )
            .is_err()
        {
            return Err(());
        }
        // Cranpose `PixelsRenderer` outputs straight (unpremultiplied) RGBA matching
        // `fb/blend.rs::blend_rgba_px`, so set `straight_alpha = true` for crisp anti-aliased
        // rounded corners and exact brightness parity with the CPU reference path!
        if nvgpu_ui::composite_vram_rect(
            target_va,
            target_pitch_px,
            wt.slice.gpu_va,
            tex_pitch_px,
            blit.target_x,
            blit.target_y,
            blit.src_x,
            blit.src_y,
            blit.width,
            blit.height,
            pl.translucent,
            is_bgrx,
            true,
            pl.opacity,
        )
        .is_err()
        {
            return Err(());
        }
    }

    if use_work_scratch {
        let dmg = sub.damage;
        let copy_res = nvgpu_ui::composite_vram_rect(
            back_va,
            back_pitch_px,
            target_va,
            target_pitch_px,
            dmg.x,
            dmg.y,
            dmg.x - rb.x,
            dmg.y - rb.y,
            dmg.width,
            dmg.height,
            false,
            false,
            false,
            255,
        );
        if copy_res.is_err() {
            return Err(());
        }
    }

    Ok((back_va, back_pitch_bytes))
}
