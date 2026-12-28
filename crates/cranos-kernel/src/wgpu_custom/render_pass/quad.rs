use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d;
use crate::nvgpu_exec;
use crate::vram_arbiter::UiVramSlice;
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::InlineItemList;

use super::super::encoder::PassCmd;
use super::super::resources::{BoundResource, TextureInner};
use super::super::state::{GLOBAL_STATS, recycle_byte_scratch, take_byte_scratch};

pub(super) struct QuadVramDraw<'a> {
    pub(super) rt: &'a TextureInner,
    pub(super) dst_vram: UiVramSlice,
    pub(super) src_tex: &'a TextureInner,
    pub(super) src_vram: UiVramSlice,
    pub(super) uniform: cranos_runtime::quad_compositor::QuadCompositeUniform,
    pub(super) cur_scissor: Option<(u32, u32, u32, u32)>,
    pub(super) transparent: bool,
}

pub(super) fn decode_quad_bind_group(
    entries: &InlineItemList<BoundResource, 8>,
    dyn_offsets: &[u32],
) -> (
    Option<Arc<TextureInner>>,
    Option<cranos_runtime::quad_compositor::QuadCompositeUniform>,
) {
    let mut tex = None;
    let mut uniform = None;
    let mut dyn_cur = 0usize;
    for e in entries.iter() {
        match e {
            BoundResource::Texture { tex: t, .. } => {
                if tex.is_none() {
                    tex = Some(Arc::clone(t));
                }
            }
            BoundResource::Buffer {
                uniform: true,
                dynamic_offset,
                shadow_buf,
                ..
            } => {
                let dyn_off = if *dynamic_offset {
                    let v = dyn_offsets.get(dyn_cur).copied().unwrap_or(0) as u64;
                    dyn_cur += 1;
                    v
                } else {
                    0
                };
                if uniform.is_none()
                    && let Some((buf, base_off)) = shadow_buf
                    && let Ok(sh) = buf.shadow.lock()
                {
                    let start = base_off.saturating_add(dyn_off) as usize;
                    if let Some(slice) = sh.get(start..) {
                        uniform =
                            cranos_runtime::quad_compositor::QuadCompositeUniform::from_le_bytes(
                                slice,
                            );
                    }
                }
            }
            BoundResource::Buffer {
                dynamic_offset: true,
                ..
            } => {
                dyn_cur += 1;
            }
            _ => {}
        }
    }
    (tex, uniform)
}

pub(super) fn execute_quad_composite_shadow_pass(rt: &TextureInner, cmds: &[PassCmd]) {
    let mut cur_transparent: Option<bool> = None;
    let mut cur_scissor = cranos_runtime::compositor::PixelRect::new(0, 0, rt.width, rt.height);
    let mut cur_tex: Option<Arc<TextureInner>> = None;
    let mut cur_uniform: Option<cranos_runtime::quad_compositor::QuadCompositeUniform> = None;
    for cmd in cmds {
        match cmd {
            PassCmd::SetPipeline(p) => {
                cur_transparent = p.quad_composite_blend;
            }
            PassCmd::SetScissor { x, y, w, h } => {
                cur_scissor = cranos_runtime::compositor::PixelRect::new(*x, *y, *w, *h);
            }
            PassCmd::SetBindGroup {
                entries,
                dyn_offsets,
                ..
            } => {
                let (tex, uni) = decode_quad_bind_group(entries, dyn_offsets.as_slice());
                if tex.is_some() {
                    cur_tex = tex;
                }
                if uni.is_some() {
                    cur_uniform = uni;
                }
            }
            PassCmd::Draw { .. } | PassCmd::DrawIndexed { .. } => {
                let (Some(transparent), Some(src_tex), Some(uniform)) =
                    (cur_transparent, cur_tex.as_ref(), cur_uniform)
                else {
                    continue;
                };
                GLOBAL_STATS.gpu_quad_draws.fetch_add(1, Ordering::Relaxed);
                let dst_pitch = rt.pitch_bytes as usize;
                let src_pitch = src_tex.pitch_bytes as usize;
                let rt_ptr = core::ptr::from_ref(rt) as usize;
                let src_ptr = Arc::as_ptr(src_tex) as usize;
                if src_ptr == rt_ptr {
                    let src_copy = match src_tex.shadow.lock() {
                        Ok(g) => {
                            let mut buf = take_byte_scratch(g.len(), false);
                            buf.copy_from_slice(&g);
                            buf
                        }
                        Err(_) => Vec::new(),
                    };
                    if let Ok(mut dst_sh) = rt.shadow.lock() {
                        cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                            &mut dst_sh,
                            rt.width,
                            rt.height,
                            dst_pitch,
                            &src_copy,
                            src_tex.width,
                            src_tex.height,
                            src_pitch,
                            cur_scissor,
                            uniform,
                            transparent,
                        );
                    }
                    recycle_byte_scratch(src_copy);
                } else if src_ptr < rt_ptr {
                    if let (Ok(src_sh), Ok(mut dst_sh)) = (src_tex.shadow.lock(), rt.shadow.lock())
                    {
                        cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                            &mut dst_sh,
                            rt.width,
                            rt.height,
                            dst_pitch,
                            &src_sh,
                            src_tex.width,
                            src_tex.height,
                            src_pitch,
                            cur_scissor,
                            uniform,
                            transparent,
                        );
                    }
                } else if let (Ok(mut dst_sh), Ok(src_sh)) =
                    (rt.shadow.lock(), src_tex.shadow.lock())
                {
                    cranos_runtime::quad_compositor::rasterize_quad_draw_pitched_rgba(
                        &mut dst_sh,
                        rt.width,
                        rt.height,
                        dst_pitch,
                        &src_sh,
                        src_tex.width,
                        src_tex.height,
                        src_pitch,
                        cur_scissor,
                        uniform,
                        transparent,
                    );
                }
            }
            _ => {}
        }
    }
}

pub(super) fn execute_quad_vram_fallback(
    st: &mut nvgpu_exec::ComputeState,
    pb: &mut Vec<u32>,
    total_words: &mut usize,
    draw: QuadVramDraw<'_>,
) -> Result<(), String> {
    // Unpacked-shader VRAM fallback inside the scissored quad render pass:
    // flush pending 3D methods then blend strictly inside `cur_scissor`
    // directly in GDDR6 VRAM with zero PCIe readbacks and zero CPU loops.
    if !pb.is_empty() {
        nvgpu_3d::emit_flush_wfi(pb);
        *total_words += pb.len();
        st.submit_gr_sync(pb, 3000, "wgpu_quad_pre_flush")?;
        pb.clear();
    }
    if draw.src_tex.active_bl.load(Ordering::Acquire)
        && let Some(bl) = draw.src_tex.bl_vram.lock().ok().and_then(|g| *g)
    {
        st.dma_copy_bl_to_pitch_sync(
            draw.src_vram.gpu_va,
            bl.gpu_va,
            draw.src_tex.bl_row_stride,
            draw.src_tex.pitch_bytes,
            draw.src_tex.width * draw.src_tex.bpp,
            draw.src_tex.height,
        )?;
    }
    let scissor = draw.cur_scissor.map_or_else(
        || cranos_runtime::compositor::PixelRect::new(0, 0, draw.rt.width, draw.rt.height),
        |(sx, sy, sw, sh)| cranos_runtime::compositor::PixelRect::new(sx, sy, sw, sh),
    );
    if let Some(dst_bounds) = cranos_runtime::compositor::PixelRect::clip_signed(
        draw.uniform.dst_x,
        draw.uniform.dst_y,
        draw.uniform.dst_x.saturating_add(draw.uniform.dst_w as i32),
        draw.uniform.dst_y.saturating_add(draw.uniform.dst_h as i32),
        draw.rt.width,
        draw.rt.height,
    ) && let Some(vis) = dst_bounds.intersect(scissor)
    {
        let sx = draw
            .uniform
            .src_x
            .saturating_add((vis.x as i32 - draw.uniform.dst_x) as u32);
        let sy = draw
            .uniform
            .src_y
            .saturating_add((vis.y as i32 - draw.uniform.dst_y) as u32);
        let _ = crate::nvgpu_ui::composite_vram_rect(
            draw.dst_vram.gpu_va,
            draw.rt.pitch_bytes / 4,
            draw.src_vram.gpu_va,
            draw.src_tex.pitch_bytes / 4,
            vis.x,
            vis.y,
            sx,
            sy,
            vis.width,
            vis.height,
            draw.transparent,
            false,
            false,
            255,
        );
    }
    Ok(())
}
