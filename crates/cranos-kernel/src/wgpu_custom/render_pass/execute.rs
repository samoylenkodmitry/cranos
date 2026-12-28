use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::nvgpu_3d::{self, GraphicsPipelineState};
use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_slm_alloc_err_into;
use cranos_runtime::shader_handles::SurfaceScope;

use super::super::bench::{DRY_RUN_PB_ENCODE, DRY_RUN_PB_WORDS, emit_pass_dry_run_0xc597};
use super::super::encoder::PassCmd;
use super::super::resources::TextureInner;
use super::super::session_shader::execute_session_shader_shadow_pass;
use super::super::shader_pack::authorize_render_pass_pipelines;
use super::super::state::{
    GLOBAL_STATS, GR_FAULTED, LAST_RENDER_ERR, acquire_pass_scratch, acquire_slm_area,
    recycle_batch_scratch, recycle_pb_vec, take_batch_scratch, take_pb_vec,
};
use super::batch::{scan_and_stage_batch, upload_batch_pools};
use super::cmd_emit::{PassEncoderConfig, PassEncoderState};
use super::fault::{PassFaultContext, format_pass_fault};
use super::quad::execute_quad_composite_shadow_pass;

struct PassPrologue<'a> {
    pass_w: u32,
    pass_h: u32,
    rt_opt: Option<&'a TextureInner>,
    rt_vram: Option<UiVramSlice>,
    bl_target: Option<UiVramSlice>,
    clear_rgba: Option<[f32; 4]>,
    depth_target: Option<&'a TextureInner>,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
    scratch: Option<UiVramSlice>,
    slm_binding: Option<(u64, u64, u32, u64)>,
}

fn execute_shadow_fallback(
    device_surface: SurfaceScope,
    rt_opt: Option<&TextureInner>,
    clear_rgba: Option<[f32; 4]>,
    pass_w: u32,
    pass_h: u32,
    cmds: &[PassCmd],
) {
    if DRY_RUN_PB_ENCODE.load(Ordering::Relaxed) {
        let words = emit_pass_dry_run_0xc597(pass_w, pass_h, clear_rgba, cmds);
        DRY_RUN_PB_WORDS.fetch_add(words as u64, Ordering::Relaxed);
        return;
    }
    if !authorize_render_pass_pipelines(device_surface, cmds) {
        return;
    }
    if let (Some(rt), Some(c)) = (rt_opt, clear_rgba)
        && let Ok(mut sh) = rt.shadow.lock()
    {
        let px = [
            (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ];
        for dst in sh.as_chunks_mut::<4>().0 {
            *dst = px;
        }
    }
    if let Some(rt) = rt_opt {
        execute_quad_composite_shadow_pass(rt, cmds);
        execute_session_shader_shadow_pass(device_surface, rt, cmds);
    }
}

fn emit_pass_prologue(
    st: &mut nvgpu_exec::ComputeState,
    pb: &mut Vec<u32>,
    p: &PassPrologue<'_>,
) -> Result<(), String> {
    st.ensure_turing_3d()?;
    if let (Some(rt), Some(rv)) = (p.rt_opt, p.rt_vram)
        && p.clear_rgba.is_none()
    {
        let was_bl = rt.active_bl.load(Ordering::Acquire);
        if p.bl_target.is_none()
            && was_bl
            && let Some(prev_bl) = rt.bl_vram.lock().ok().and_then(|g| *g)
        {
            st.dma_copy_bl_to_pitch_sync(
                rv.gpu_va,
                prev_bl.gpu_va,
                rt.bl_row_stride,
                rt.pitch_bytes,
                rt.width * rt.bpp,
                rt.height,
            )?;
        } else if let Some(dst_bl) = p.bl_target
            && !was_bl
        {
            st.dma_copy_pitch_to_bl_sync(
                dst_bl.gpu_va,
                rv.gpu_va,
                rt.bl_row_stride,
                rt.pitch_bytes,
                rt.width * rt.bpp,
                rt.height,
            )?;
        }
    }
    nvgpu_3d::emit_init_3d_context(pb);
    if let Some(pool) = p.scratch {
        nvgpu_3d::emit_vertex_stream_substitute(pb, pool.gpu_va + 16 * 1024);
    }
    if let Some((slm_va, slm_size, bytes_per_warp, bytes_per_tpc)) = p.slm_binding {
        nvgpu_3d::emit_bind_shader_local_memory(
            pb,
            slm_va,
            slm_size,
            bytes_per_warp,
            bytes_per_tpc,
        );
    }
    GraphicsPipelineState {
        width: p.pass_w,
        height: p.pass_h,
        alpha_blend: false,
        depth_test: false,
        depth_write: false,
        msaa_mode: 0,
    }
    .emit_pushbuffer(pb);
    match (p.rt_opt, p.rt_vram, p.bl_target) {
        (Some(rt), _, Some(bl)) => {
            rt.active_bl.store(true, Ordering::Release);
            nvgpu_3d::emit_bind_color_target_block_linear(
                pb, bl.gpu_va, rt.width, rt.height, rt.bpp, rt.bgra,
            );
            if let Some(rgba) = p.clear_rgba {
                nvgpu_3d::emit_clear_color(pb, rgba);
            }
        }
        (Some(rt), Some(rv), None) => {
            rt.active_bl.store(false, Ordering::Release);
            nvgpu_3d::emit_bind_color_target_pitch_bpp(
                pb,
                rv.gpu_va,
                rt.width,
                rt.height,
                rt.pitch_bytes,
                rt.bpp,
                rt.bgra,
            );
            if let Some(rgba) = p.clear_rgba {
                nvgpu_3d::emit_clear_color(pb, rgba);
            }
        }
        _ => nvgpu_3d::emit_disable_color_targets(pb, p.pass_w, p.pass_h),
    }
    if let Some(dt) = p.depth_target
        && let (Some(dv), Some(dfmt)) = (dt.vram, dt.depth_format)
    {
        nvgpu_3d::emit_bind_depth_target(pb, dv.gpu_va, dt.width, dt.height, dt.bpp, dfmt);
        if p.clear_depth.is_some() || p.clear_stencil.is_some() {
            nvgpu_3d::emit_clear_depth_stencil(pb, p.clear_depth, p.clear_stencil);
        }
    } else {
        nvgpu_3d::emit_disable_depth_target(pb);
    }
    nvgpu_3d::emit_invalidate_shaders(pb);
    Ok(())
}

pub(in crate::wgpu_custom) fn execute_render_pass_0xc597(
    device_surface: SurfaceScope,
    rt_opt: Option<&TextureInner>,
    clear_rgba: Option<[f32; 4]>,
    depth_target: Option<&TextureInner>,
    clear_depth: Option<f32>,
    clear_stencil: Option<u32>,
    cmds: &[PassCmd],
) {
    let (pass_w, pass_h) = match (rt_opt, depth_target) {
        (Some(rt), _) => (rt.width, rt.height),
        (None, Some(dt)) => (dt.width, dt.height),
        (None, None) => return,
    };
    let rt_vram = rt_opt.and_then(|rt| rt.vram);
    let has_depth_vram =
        depth_target.is_some_and(|dt| dt.vram.is_some() && dt.depth_format.is_some());
    if rt_vram.is_none() && !has_depth_vram {
        execute_shadow_fallback(device_surface, rt_opt, clear_rgba, pass_w, pass_h, cmds);
        return;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let scratch = acquire_pass_scratch();
    let bl_target = if has_depth_vram {
        rt_opt.and_then(|rt| rt.ensure_bl_vram())
    } else {
        None
    };
    let max_slm = cmds
        .iter()
        .filter_map(|c| match c {
            PassCmd::SetPipeline(p) => Some(
                p.vs.map_or(0, |s| s.slm_size)
                    .max(p.fs.map_or(0, |s| s.slm_size)),
            ),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let slm_binding = if max_slm > 0 {
        match acquire_slm_area(max_slm) {
            Ok(binding) => Some(binding),
            Err(err) => {
                if let Ok(mut slot) = LAST_RENDER_ERR.lock()
                    && slot.is_none()
                {
                    let mut msg = String::with_capacity(32 + err.len());
                    write_slm_alloc_err_into(&mut msg, max_slm, &err);
                    *slot = Some(msg);
                }
                return;
            }
        }
    } else {
        None
    };

    if GR_FAULTED.load(Ordering::Acquire) {
        return;
    }

    let mut batch = take_batch_scratch();
    batch.begin_pass(cmds.len());
    let mut pb = take_pb_vec();
    let prologue = PassPrologue {
        pass_w,
        pass_h,
        rt_opt,
        rt_vram,
        bl_target,
        clear_rgba,
        depth_target,
        clear_depth,
        clear_stencil,
        scratch,
        slm_binding,
    };
    let res = nvgpu_exec::with_compute(|st| {
        emit_pass_prologue(st, &mut pb, &prologue)?;
        let mut encoder = PassEncoderState::new(PassEncoderConfig {
            device_surface,
            pass_w,
            pass_h,
            rt_opt,
            rt_vram,
            scratch,
        });
        let mut start = 0usize;
        loop {
            let end = scan_and_stage_batch(cmds, start, &mut batch);
            upload_batch_pools(st, scratch, &batch, &mut pb)?;
            for (ci, cmd) in cmds.iter().enumerate().take(end).skip(start) {
                encoder.emit_command(st, &batch, &mut pb, ci, cmd)?;
            }
            nvgpu_3d::emit_flush_wfi(&mut pb);
            encoder.total_words += pb.len();
            if let Err(e) = st.submit_gr_sync(&pb, 3000, "wgpu_render_pass_0xc597") {
                return Err(format_pass_fault(
                    st,
                    &e,
                    &PassFaultContext {
                        rt_opt,
                        rt_vram,
                        bl_target,
                        depth_target,
                        pass_w,
                        pass_h,
                        max_slm,
                        slm_binding,
                        start,
                        end,
                        total_words: encoder.total_words,
                        cur_pipe: encoder.cur_pipe,
                        last_u0: encoder.last_u0,
                        last_vb0: encoder.last_vb0,
                        pool_va: scratch.map(|s| s.gpu_va),
                        tic_bytes: batch.tic_bytes(),
                        tsc_bytes: batch.tsc_bytes(),
                        cmds,
                    },
                ));
            }
            pb.clear();
            if end >= cmds.len() {
                break;
            }
            start = end;
        }
        Ok(())
    });
    recycle_pb_vec(pb);
    recycle_batch_scratch(batch);
    if let Err(err) = res {
        GR_FAULTED.store(true, Ordering::Release);
        if let Ok(mut slot) = LAST_RENDER_ERR.lock()
            && slot.is_none()
        {
            *slot = Some(err);
        }
    }
}
