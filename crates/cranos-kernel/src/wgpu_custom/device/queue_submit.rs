use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use crate::nvgpu_exec;
use crate::vram_arbiter;

use super::super::encoder::RecordedOp;
use super::super::render_pass::execute_render_pass_0xc597;
use super::super::resources::{BufferInner, TextureInner};
use super::super::state::{GLOBAL_STATS, recycle_byte_scratch, recycle_cmd_vec, take_byte_scratch};
use super::queue::CranosQueue;

impl CranosQueue {
    pub(super) fn execute_recorded_op(&self, op: RecordedOp) {
        match op {
            RecordedOp::CopyBuf {
                src,
                src_off,
                dst,
                dst_off,
                len,
            } => exec_copy_buf(&src, src_off, &dst, dst_off, len),
            RecordedOp::CopyBufToTex {
                src,
                src_off,
                src_bpr,
                dst,
                rows,
            } => exec_copy_buf_to_tex(&src, src_off, src_bpr, &dst, rows),
            RecordedOp::CopyTexToBuf {
                src,
                dst,
                dst_off,
                dst_bpr,
                rows,
            } => exec_copy_tex_to_buf(&src, &dst, dst_off, dst_bpr, rows),
            RecordedOp::CopyTexToTex {
                src,
                src_x,
                src_y,
                dst,
                dst_x,
                dst_y,
                width,
                rows,
            } => exec_copy_tex_to_tex(
                &src,
                &dst,
                TexCopyRegion {
                    src_x,
                    src_y,
                    dst_x,
                    dst_y,
                    width,
                    rows,
                },
            ),
            RecordedOp::ComputeDispatch => {
                if !vram_arbiter::can_submit_ui_gpu() && nvgpu_exec::is_compute_ready() {
                    GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
                }
                GLOBAL_STATS
                    .compute_dispatches
                    .fetch_add(1, Ordering::Relaxed);
            }
            RecordedOp::RenderPass {
                target,
                clear_rgba,
                depth_target,
                clear_depth,
                clear_stencil,
                cmds,
                draws,
            } => {
                GLOBAL_STATS.render_passes.fetch_add(1, Ordering::Relaxed);
                GLOBAL_STATS.draws.fetch_add(draws, Ordering::Relaxed);
                if target.is_some() || depth_target.is_some() {
                    execute_render_pass_0xc597(
                        self.owner_surface,
                        target.as_deref(),
                        clear_rgba,
                        depth_target.as_deref(),
                        clear_depth,
                        clear_stencil,
                        &cmds,
                    );
                }
                recycle_cmd_vec(cmds);
            }
        }
    }
}

fn exec_copy_buf(
    src: &Arc<BufferInner>,
    src_off: u64,
    dst: &Arc<BufferInner>,
    dst_off: u64,
    len: usize,
) {
    let mut used_dma = false;
    if let (Some(sv), Some(dv)) = (src.vram, dst.vram) {
        if vram_arbiter::can_submit_ui_gpu() {
            if nvgpu_exec::with_compute(|st| {
                st.dma_copy_sync(dv.gpu_va + dst_off, sv.gpu_va + src_off, len)
            })
            .is_ok()
            {
                GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
                used_dma = true;
            }
        } else {
            GLOBAL_STATS.llm_yields.fetch_add(1, Ordering::Relaxed);
        }
    }
    // Mirror into shadow RAM so CPU readback works even when yielded or in QEMU.
    if Arc::ptr_eq(src, dst) {
        if let Ok(mut buf) = src.shadow.lock() {
            let sa = (src_off as usize).min(buf.len());
            let da = (dst_off as usize).min(buf.len());
            let copy_len = len
                .min(buf.len().saturating_sub(sa))
                .min(buf.len().saturating_sub(da));
            buf.copy_within(sa..sa + copy_len, da);
        }
    } else if (Arc::as_ptr(src) as usize) < (Arc::as_ptr(dst) as usize) {
        if let (Ok(s), Ok(mut d)) = (src.shadow.lock(), dst.shadow.lock()) {
            let sa = (src_off as usize).min(s.len());
            let da = (dst_off as usize).min(d.len());
            let copy_len = len
                .min(s.len().saturating_sub(sa))
                .min(d.len().saturating_sub(da));
            d[da..da + copy_len].copy_from_slice(&s[sa..sa + copy_len]);
        }
    } else if let (Ok(mut d), Ok(s)) = (dst.shadow.lock(), src.shadow.lock()) {
        let sa = (src_off as usize).min(s.len());
        let da = (dst_off as usize).min(d.len());
        let copy_len = len
            .min(s.len().saturating_sub(sa))
            .min(d.len().saturating_sub(da));
        d[da..da + copy_len].copy_from_slice(&s[sa..sa + copy_len]);
    }
    if !used_dma {
        GLOBAL_STATS.cpu_copies.fetch_add(1, Ordering::Relaxed);
    }
}

fn exec_copy_buf_to_tex(
    src: &BufferInner,
    src_off: u64,
    src_bpr: u32,
    dst: &TextureInner,
    rows: u32,
) {
    let line_bytes = dst.width.saturating_mul(dst.bpp).min(src_bpr);
    if let (Some(sv), Some(dv)) = (src.vram, dst.vram)
        && vram_arbiter::can_submit_ui_gpu()
        && nvgpu_exec::with_compute(|st| {
            st.dma_copy_2d_sync(
                dv.gpu_va,
                dst.pitch_bytes,
                sv.gpu_va + src_off,
                src_bpr,
                line_bytes,
                rows,
            )
        })
        .is_ok()
    {
        dst.active_bl.store(false, Ordering::Release);
        GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
    }
}

fn exec_copy_tex_to_buf(
    src: &TextureInner,
    dst: &BufferInner,
    dst_off: u64,
    dst_bpr: u32,
    rows: u32,
) {
    let pitch = src.pitch_bytes as usize;
    let dbpr = dst_bpr as usize;
    let rows = rows as usize;
    let total = rows * pitch;
    let mut copied_vram = false;
    let src_bl = src.active_bl.load(Ordering::Acquire);
    let src_bl_slice = if src_bl {
        src.bl_vram.lock().ok().and_then(|g| *g)
    } else {
        None
    };
    if let (Some(sv), Some(dv)) = (src_bl_slice.or(src.vram), dst.vram)
        && vram_arbiter::can_submit_ui_gpu()
    {
        let res = nvgpu_exec::with_compute(|st| {
            if src_bl_slice.is_some() {
                st.dma_copy_bl_to_pitch_sync(
                    dv.gpu_va + dst_off,
                    sv.gpu_va,
                    src.bl_row_stride,
                    dst_bpr,
                    src.width.saturating_mul(src.bpp),
                    rows as u32,
                )
            } else if dbpr == pitch {
                st.dma_copy_sync(dv.gpu_va + dst_off, sv.gpu_va, total)
            } else {
                let cw = pitch.min(dbpr);
                for y in 0..rows {
                    st.dma_copy_sync(
                        dv.gpu_va + dst_off + (y * dbpr) as u64,
                        sv.gpu_va + (y * pitch) as u64,
                        cw,
                    )?;
                }
                Ok(())
            }
        });
        if res.is_ok() {
            GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
            copied_vram = true;
        }
    }
    if !copied_vram {
        let mut tmp = take_byte_scratch(total, false);
        let mut filled = false;
        if let Some(sv) = src.vram
            && vram_arbiter::can_submit_ui_gpu()
            && nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(sv.gpu_va, &mut tmp))
                .is_ok()
        {
            GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
            filled = true;
        }
        if !filled && let Ok(sh) = src.shadow.lock() {
            let n = total.min(sh.len());
            tmp[..n].copy_from_slice(&sh[..n]);
            if n < total {
                tmp[n..total].fill(0);
            }
            GLOBAL_STATS.cpu_copies.fetch_add(1, Ordering::Relaxed);
            filled = true;
        }
        if !filled {
            tmp.fill(0);
        }
        if let Ok(mut dsh) = dst.shadow.lock() {
            let cw = pitch.min(dbpr);
            for y in 0..rows {
                let doff = dst_off as usize + y * dbpr;
                if doff + cw <= dsh.len() {
                    dsh[doff..doff + cw].copy_from_slice(&tmp[y * pitch..y * pitch + cw]);
                }
            }
        }
        recycle_byte_scratch(tmp);
    }
}

struct TexCopyRegion {
    src_x: u32,
    src_y: u32,
    dst_x: u32,
    dst_y: u32,
    width: u32,
    rows: u32,
}

fn exec_copy_tex_to_tex(src: &TextureInner, dst: &TextureInner, region: TexCopyRegion) {
    let bpp = src.bpp as u64;
    let line_bytes = region.width.saturating_mul(src.bpp);
    if let (Some(sv), Some(dv)) = (src.vram, dst.vram)
        && vram_arbiter::can_submit_ui_gpu()
    {
        let src_bl = if src.active_bl.load(Ordering::Acquire) {
            src.bl_vram.lock().ok().and_then(|g| *g)
        } else {
            None
        };
        let s_va = sv.gpu_va
            + (region.src_y as u64) * (src.pitch_bytes as u64)
            + (region.src_x as u64) * bpp;
        let d_va = dv.gpu_va
            + (region.dst_y as u64) * (dst.pitch_bytes as u64)
            + (region.dst_x as u64) * bpp;
        if nvgpu_exec::with_compute(|st| {
            if let Some(bl) = src_bl {
                st.dma_copy_bl_to_pitch_sync(
                    sv.gpu_va,
                    bl.gpu_va,
                    src.bl_row_stride,
                    src.pitch_bytes,
                    src.width.saturating_mul(src.bpp),
                    src.height,
                )?;
            }
            st.dma_copy_2d_sync(
                d_va,
                dst.pitch_bytes,
                s_va,
                src.pitch_bytes,
                line_bytes,
                region.rows,
            )
        })
        .is_ok()
        {
            dst.active_bl.store(false, Ordering::Release);
            GLOBAL_STATS.dma_copies.fetch_add(1, Ordering::Relaxed);
        }
    }
}
