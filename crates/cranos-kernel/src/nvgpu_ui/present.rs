use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::plan_vram_rect_extent;

use crate::cpu;
use crate::nvgpu_exec;

use super::state::{
    LAST_PRESENT_NS, LAST_PRESENT_VLINE, PRESENT_COUNT, UI_GPU, UI_GPU_READY, VSYNC_DEFERRED_COUNT,
};
use super::vsync::{is_safe_to_flip_now, read_head_pos};

/// Outcome of presenting a completed offscreen VRAM render target to UEFI GOP scanout.
#[cfg_attr(
    not(all(feature = "desktop-demo", feature = "wgpu-custom")),
    allow(dead_code)
)]
pub struct PresentStats {
    pub elapsed_us: u64,
    pub skipped_busy: bool,
    pub present_seq: u64,
}

/// Attempts a hardware 2D-pitch DMA present from `fb::Framebuffer::shadow` to GOP VRAM.
/// Returns `false` immediately if GPU UI is not attached or if Copy Engine is busy with LLM DMA.
pub fn try_present_rect(x: u32, y: u32, w: u32, h: u32) -> bool {
    if !UI_GPU_READY.load(Ordering::Acquire) || w == 0 || h == 0 {
        return false;
    }
    let Some(ui) = (unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }) else {
        return false;
    };
    if x >= ui.width || y >= ui.height {
        return false;
    }
    let cw = w.min(ui.width - x);
    let ch = h.min(ui.height - y);
    let src_pitch = ui.width * 4;
    let dst_pitch = ui.stride_px * 4;
    let src_off = (y as u64) * (src_pitch as u64) + (x as u64) * 4;
    let dst_off = (y as u64) * (dst_pitch as u64) + (x as u64) * 4;
    let ok = nvgpu_exec::with_compute(|st| {
        if !st.is_copy_idle() {
            return Ok(false);
        }
        st.dma_copy_2d_sync(
            ui.gop_va + dst_off,
            dst_pitch,
            ui.shadow_va + src_off,
            src_pitch,
            cw * 4,
            ch,
        )?;
        st.fb_flush();
        Ok(true)
    });
    matches!(ok, Ok(true))
}

struct VramPresentBlit {
    src_va: u64,
    src_stride_bytes: u32,
    dst_x: u32,
    dst_y: u32,
    width: u32,
    height: u32,
    block_linear: bool,
    pace_vsync: bool,
    empty_err: &'static str,
}

fn present_vram_common(req: VramPresentBlit) -> Result<PresentStats, String> {
    if !UI_GPU_READY.load(Ordering::Acquire) {
        return Err(String::from("nvgpu_ui not attached"));
    }
    if req.pace_vsync && !is_safe_to_flip_now() {
        VSYNC_DEFERRED_COUNT.fetch_add(1, Ordering::Relaxed);
        return Ok(PresentStats {
            elapsed_us: 0,
            skipped_busy: true,
            present_seq: PRESENT_COUNT.load(Ordering::Acquire),
        });
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("nvgpu_ui state missing"))?;
    let plan = plan_vram_rect_extent(
        req.dst_x, req.dst_y, req.width, req.height, ui.width, ui.height,
    )
    .map_err(|msg| {
        String::from(if msg == "empty present rectangle" {
            req.empty_err
        } else {
            msg
        })
    })?;
    let dst_pitch = ui.stride_px * 4;
    let dst_va = ui
        .gop_va
        .saturating_add((plan.dst_y as u64).saturating_mul(dst_pitch as u64))
        .saturating_add((plan.dst_x as u64).saturating_mul(4));
    let line_bytes = plan.cw * 4;
    let t0 = cpu::now_nanos();
    let presented = nvgpu_exec::with_compute(|st| {
        if !st.is_copy_idle() {
            return Ok(false);
        }
        if req.block_linear {
            st.dma_copy_bl_to_pitch_sync(
                dst_va,
                req.src_va,
                req.src_stride_bytes,
                dst_pitch,
                line_bytes,
                plan.ch,
            )?;
        } else {
            st.dma_copy_2d_sync(
                dst_va,
                dst_pitch,
                req.src_va,
                req.src_stride_bytes,
                line_bytes,
                plan.ch,
            )?;
        }
        st.fb_flush();
        if let Some(head) = ui.active_head
            && let Some(pos) = read_head_pos(st.bar0(), head)
        {
            LAST_PRESENT_VLINE.store(pos.vline as u64, Ordering::Release);
        }
        Ok(true)
    })?;
    let now = cpu::now_nanos();
    let seq = if presented {
        LAST_PRESENT_NS.store(now, Ordering::Release);
        PRESENT_COUNT.fetch_add(1, Ordering::AcqRel) + 1
    } else {
        PRESENT_COUNT.load(Ordering::Acquire)
    };
    Ok(PresentStats {
        elapsed_us: now.saturating_sub(t0) / 1000,
        skipped_busy: !presented,
        present_seq: seq,
    })
}

/// Copies a completed offscreen VRAM backbuffer into UEFI GOP scanout via `TURING_DMA_COPY_A`
/// (`0xC5B5`). When `pace_vsync` is `true`, skips without blocking while mid-scanout in the same
/// display refresh frame (`skipped_busy = true`).
#[cfg_attr(
    not(all(feature = "desktop-demo", feature = "wgpu-custom")),
    allow(dead_code)
)]
pub fn present_vram_to_gop_paced(
    src_va: u64,
    src_stride_bytes: u32,
    width: u32,
    height: u32,
    block_linear: bool,
    pace_vsync: bool,
) -> Result<PresentStats, String> {
    present_vram_common(VramPresentBlit {
        src_va,
        src_stride_bytes,
        dst_x: 0,
        dst_y: 0,
        width,
        height,
        block_linear,
        pace_vsync,
        empty_err: "empty present extent",
    })
}

/// Zero-copy VRAM-to-PDISP direct scanout present: copies a `DEVICE_LOCAL` VRAM surface at
/// `src_va` directly into the live UEFI GOP framebuffer rectangle `(dst_x, dst_y, width, height)`
/// in a single `TURING_DMA_COPY_A (0xC5B5)` 2D-pitch hardware DMA op (0 bytes through CPU RAM).
pub fn present_vram_rect(
    src_va: u64,
    src_stride_bytes: u32,
    dst_x: u32,
    dst_y: u32,
    width: u32,
    height: u32,
    pace_vsync: bool,
) -> Result<PresentStats, String> {
    present_vram_common(VramPresentBlit {
        src_va,
        src_stride_bytes,
        dst_x,
        dst_y,
        width,
        height,
        block_linear: false,
        pace_vsync,
        empty_err: "empty present rectangle",
    })
}

/// Zero-copy VRAM-to-PDISP direct scanout present of a sub-rectangle `(src_x, src_y, width, height)`
/// from a full-screen `DEVICE_LOCAL` swapchain slot at `src_va` straight into UEFI GOP scanout.
#[allow(clippy::too_many_arguments)]
pub fn present_vram_subrect(
    src_va: u64,
    src_stride_bytes: u32,
    src_x: u32,
    src_y: u32,
    dst_x: u32,
    dst_y: u32,
    width: u32,
    height: u32,
    pace_vsync: bool,
) -> Result<PresentStats, String> {
    let sub_src_va = src_va
        .saturating_add((src_y as u64).saturating_mul(src_stride_bytes as u64))
        .saturating_add((src_x as u64).saturating_mul(4));
    present_vram_rect(
        sub_src_va,
        src_stride_bytes,
        dst_x,
        dst_y,
        width,
        height,
        pace_vsync,
    )
}
