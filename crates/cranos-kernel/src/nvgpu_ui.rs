//! Bare-metal NVIDIA Turing (`TU106M`, RTX 2070) UI acceleration & live shader engine.
//!
//! Zero VRAM is taken from the `[48 MiB .. 8,000 MiB)` LLM model arena:
//! - Maps the existing UEFI GOP framebuffer inside reserved VRAM `[0 .. 16 MiB)` directly
//!   into the GPU's 48-bit VA space (verified at attach time with a 1-pixel XOR readback proof).
//! - Pins the existing RAM `fb::Framebuffer::shadow` buffer read-only (`map_sysmem_existing_ro`,
//!   zero extra RAM copy) for single-command `TURING_DMA_COPY_A (0xC5B5)` 2D-pitch DMA presents.
//! - Skips GPU DMA immediately when the copy engine is busy (`!is_copy_idle()`) so async LLM
//!   MoE expert promotion never stalls; `fb::blit_rgba_rect` seamlessly falls back to AVX2 WC.
//! - Exposes the precompiled `sm_75` `ui_aurora_1080p` procedural shader (2,176 B SASS, tucked
//!   inside pre-watermark padding) and `POST /gpu/ui_bench` paired comparison benchmark.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::nvgpu;
use crate::nvgpu_exec::{self, ComputeState};
use crate::nvgpu_ui_kernels;
use cranos_runtime::vram_layout::VramLayout;

/// Dirty rectangles below 32 KiB stay on CPU AVX2 WC to avoid doorbell + fence overhead.
pub const GPU_DMA_MIN_BYTES: usize = 32 * 1024;

struct UiGpuState {
    layout: VramLayout,
    gop_va: u64,
    scratch_phys: u64,
    scratch_va: u64,
    scratch_bytes: u64,
    ui_pool_phys: u64,
    ui_pool_va: u64,
    ui_pool_bytes: u64,
    shadow_va: u64,
    width: u32,
    height: u32,
    stride_px: u32,
    is_bgrx: bool,
    aurora_prog: u64,
    composite_rect_prog: u64,
    frost_box_h_prog: u64,
    frost_box_v_masked_prog: u64,
    glass_blur_h_prog: u64,
    glass_blur_v_prog: u64,
    vram_off: u64,
    active_head: Option<u32>,
}

static UI_GPU_READY: AtomicBool = AtomicBool::new(false);
static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);
static LAST_PRESENT_VLINE: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
static VSYNC_DEFERRED_COUNT: AtomicU64 = AtomicU64::new(0);
static mut UI_GPU: Option<UiGpuState> = None;

/// Non-blocking snapshot of the active Volta/Turing display head scanout raster position
/// (`nouveau` `gv100_head_rgpos` / `gv100_head_state` BAR0 offsets).
#[derive(Clone, Copy, Debug)]
pub struct RasterHeadPos {
    pub head: u32,
    pub vline: u16,
    pub hline: u16,
    pub vtotal: u16,
    pub vblanks: u16,
    pub vblanke: u16,
    pub pixel_clock_hz: u32,
    pub in_vblank: bool,
}

fn read_head_pos(bar0: u64, head: u32) -> Option<RasterHeadPos> {
    let rg_off = head.checked_mul(0x800)?;
    let arm_off = 0x8000u32.checked_add(head.checked_mul(0x400)?)?;
    // Reading vline latches hline atomically on GV100+/TU10x.
    let vreg = nvgpu::rd32_pub(bar0, 0x0061_6330 + rg_off);
    let hreg = nvgpu::rd32_pub(bar0, 0x0061_6334 + rg_off);
    if vreg == u32::MAX {
        return None;
    }
    let total = nvgpu::rd32_pub(bar0, 0x0068_2064 + arm_off);
    let blanke = nvgpu::rd32_pub(bar0, 0x0068_206C + arm_off);
    let blanks = nvgpu::rd32_pub(bar0, 0x0068_2070 + arm_off);
    let pixel_clock_hz = nvgpu::rd32_pub(bar0, 0x0068_200C + arm_off);
    let vline = (vreg & 0xFFFF) as u16;
    let hline = (hreg & 0xFFFF) as u16;
    let vtotal = (total >> 16) as u16;
    let vblanke = (blanke >> 16) as u16;
    let vblanks = (blanks >> 16) as u16;
    let in_vblank = vtotal > 0 && vblanks > vblanke && (vline >= vblanks || vline < vblanke);
    Some(RasterHeadPos {
        head,
        vline,
        hline,
        vtotal,
        vblanks,
        vblanke,
        pixel_clock_hz,
        in_vblank,
    })
}

fn probe_active_head(bar0: u64) -> Option<u32> {
    let mask = nvgpu::rd32_pub(bar0, 0x0061_0060);
    if mask == u32::MAX {
        return None;
    }
    for head in 0..4u32 {
        if (mask & (1u32 << head)) == 0 {
            continue;
        }
        if let Some(pos) = read_head_pos(bar0, head)
            && pos.vtotal > 0
            && pos.pixel_clock_hz > 0
        {
            return Some(head);
        }
    }
    for head in 0..4u32 {
        if (mask & (1u32 << head)) != 0 && read_head_pos(bar0, head).is_some() {
            return Some(head);
        }
    }
    None
}

pub(crate) fn probe_turing_head_on_bar0(bar0: u64) -> Option<RasterHeadPos> {
    let head = probe_active_head(bar0)?;
    read_head_pos(bar0, head)
}

pub(crate) fn probe_pci_display_head() -> Option<RasterHeadPos> {
    if crate::iommu::is_quarantined() || crate::gpu_bridge::is_service_stopping() {
        return None;
    }
    let bar0 = nvgpu::find_tu106m_pci_bar0()?;
    probe_turing_head_on_bar0(bar0)
}

/// Reads the live Turing display raster position without blocking.
pub fn raster_head_pos() -> Option<RasterHeadPos> {
    if !UI_GPU_READY.load(Ordering::Acquire) {
        return None;
    }
    let head = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?.active_head?;
    nvgpu_exec::with_compute(|st| Ok(read_head_pos(st.bar0(), head)))
        .ok()
        .flatten()
}

/// Returns `true` when UEFI GOP scanout is in vblank, has wrapped to a new frame since the
/// previous flip, or has no hardware raster head attached (never blocks or sleeps).
pub fn is_safe_to_flip_now() -> bool {
    let Some(pos) = raster_head_pos() else {
        return true;
    };
    if pos.vtotal == 0 {
        return true;
    }
    if pos.in_vblank {
        return true;
    }
    let prev_line = LAST_PRESENT_VLINE.load(Ordering::Acquire);
    let prev_ns = LAST_PRESENT_NS.load(Ordering::Acquire);
    let now = cpu::now_nanos();
    prev_line == u64::MAX || (pos.vline as u64) < prev_line || now.saturating_sub(prev_ns) >= 16_666_667
}

/// Reports active display head raster geometry and a one-shot 2 ms scanline progression check.
pub fn vsync_status_json() -> String {
    let presents = PRESENT_COUNT.load(Ordering::Acquire);
    let deferred = VSYNC_DEFERRED_COUNT.load(Ordering::Acquire);
    let (source, a, read_b): (&str, RasterHeadPos, fn() -> Option<RasterHeadPos>) =
        if let Some(pos) = raster_head_pos() {
            ("nvgpu", pos, raster_head_pos)
        } else if let Some(pos) = probe_pci_display_head() {
            ("pci_bar0", pos, probe_pci_display_head)
        } else {
            return format!(
                "{{\"ok\":false,\"hw_head\":false,\"source\":\"none\",\"presents\":{},\"vsync_deferred\":{}}}\n",
                presents, deferred
            );
        };
    cpu::busy_wait_us(2000);
    let b = read_b().unwrap_or(a);
    let moving = a.vline != b.vline || a.hline != b.hline;
    format!(
        "{{\"ok\":true,\"hw_head\":true,\"source\":\"{}\",\"head\":{},\"vline_a\":{},\"hline_a\":{},\"vline_b\":{},\"hline_b\":{},\"moving\":{},\"vtotal\":{},\"vblanks\":{},\"vblanke\":{},\"pixel_clock_hz\":{},\"in_vblank\":{},\"presents\":{},\"vsync_deferred\":{}}}\n",
        source, a.head, a.vline, a.hline, b.vline, b.hline, moving, a.vtotal, a.vblanks, a.vblanke, a.pixel_clock_hz, b.in_vblank, presents, deferred
    )
}

/// Outcome of presenting a completed offscreen VRAM render target to UEFI GOP scanout.
#[cfg_attr(not(all(feature = "desktop-demo", feature = "wgpu-custom")), allow(dead_code))]
pub struct PresentStats {
    pub elapsed_us: u64,
    pub skipped_busy: bool,
    pub present_seq: u64,
}

#[inline]
pub fn is_ready() -> bool {
    UI_GPU_READY.load(Ordering::Acquire)
}

/// Attaches the RTX 2070 UI DMA presenter to the live UEFI GOP framebuffer after `init_gsp()`.
/// Runs a non-destructive 4-scanline + 1-corner-pixel XOR readback test before enabling DMA.
pub fn attach() -> String {
    detach();
    if !fb::bar1_writes_allowed() {
        return String::from("bar1-suspended");
    }
    let Some(info) = fb::live_fb_info() else {
        return String::from("no-live-fb");
    };
    let Some(bar1_base) = nvgpu::gpu_bar1_phys() else {
        return String::from("no-bar1");
    };
    let fb_bytes = (info.stride as u64)
        .saturating_mul(info.height as u64)
        .saturating_mul(4);
    let shadow_bytes = (info.shadow_len_px as u64).saturating_mul(4);
    if fb_bytes == 0 || shadow_bytes == 0 || info.width == 0 || info.height == 0 {
        return String::from("empty-fb");
    }
    let Some(vram_off) = info.bar1_ptr.checked_sub(bar1_base) else {
        kprintln!(
            "[nvgpu-ui] GOP {:#x} outside BAR1 {:#x}; keeping AVX2 WC",
            info.bar1_ptr,
            bar1_base
        );
        return String::from("off-bar1(avx2)");
    };
    let res = nvgpu_exec::with_compute(|st| {
        let layout = st.vram_layout();
        if !layout.covers_fixed_ui_range(vram_off, fb_bytes) {
            return Err(format!(
                "GOP off {:#x}+{}B exceeds fixed UI layout ceiling {:#x}",
                vram_off, fb_bytes, layout.pt_vram_base
            ));
        }
        let gop_va = st.map_vram_fixed(vram_off, fb_bytes, true)?;
        // Map the transient per-frame scratch `[gop_scratch_base .. gop_scratch_end)` strictly
        // disjoint from persistent UI textures in `[ui_pool_base .. ui_pool_end)`.
        let scratch_phys = layout.gop_scratch_base;
        let scratch_bytes = layout.gop_scratch_bytes();
        let scratch_va = if scratch_bytes > 0 {
            st.map_vram_fixed(scratch_phys, scratch_bytes, false)?
        } else {
            0
        };
        let ui_pool_phys = layout.ui_pool_base;
        let ui_pool_bytes = layout.ui_pool_bytes();
        let ui_pool_va = if ui_pool_bytes > 0 {
            st.map_vram_fixed(ui_pool_phys, ui_pool_bytes, false)?
        } else {
            0
        };
        let sh_page = info.shadow_ptr & !0xFFFu64;
        let sh_off = info.shadow_ptr & 0xFFFu64;
        let sh_map_va = st.map_sysmem_existing_ro(sh_page, sh_off + shadow_bytes)?;
        let shadow_va = sh_map_va + sh_off;
        st.flush_tlb();

        // 1. Verify 4 corner/mid pixels via GPU DMA readback match live BAR1 framebuffer.
        let sample_coords = [
            (0u32, 0u32),
            (info.width / 2, info.height / 4),
            (info.width / 3, info.height / 2),
            (info.width - 1, info.height - 1),
        ];
        for (sx, sy) in sample_coords {
            let px_idx = (sy as u64) * (info.stride as u64) + (sx as u64);
            let bar1_px = unsafe { read_volatile((info.bar1_ptr as *const u32).add(px_idx as usize)) };
            let mut buf = [0u8; 4];
            st.download_bytes_from_vram(gop_va + px_idx * 4, &mut buf)?;
            let gpu_px = u32::from_le_bytes(buf);
            if gpu_px != bar1_px {
                return Err(format!(
                    "readback mismatch at ({},{}): bar1={:#010x} gpu={:#010x}",
                    sx, sy, bar1_px, gpu_px
                ));
            }
        }

        // 2. Non-destructive 1-pixel XOR proof on bottom-right corner pixel (~10 us, restored immediately).
        let last_idx = ((info.height - 1) as u64) * (info.stride as u64) + ((info.width - 1) as u64);
        let corner_ptr = unsafe { (info.bar1_ptr as *mut u32).add(last_idx as usize) };
        let orig = unsafe { read_volatile(corner_ptr) };
        let probe = (orig ^ 0x005A_A53C) & 0x00FF_FFFF;
        unsafe { write_volatile(corner_ptr, probe) };
        fence(Ordering::SeqCst);
        let mut rd = [0u8; 4];
        let dl_res = st.download_bytes_from_vram(gop_va + last_idx * 4, &mut rd);
        unsafe { write_volatile(corner_ptr, orig) };
        fence(Ordering::SeqCst);
        dl_res?;
        let got = u32::from_le_bytes(rd) & 0x00FF_FFFF;
        if got != probe {
            return Err(format!(
                "corner XOR proof failed: expected={:#010x} got={:#010x}",
                probe, got
            ));
        }

        let active_head = probe_active_head(st.bar0());
        Ok(UiGpuState {
            layout,
            gop_va,
            scratch_phys,
            scratch_va,
            scratch_bytes,
            ui_pool_phys,
            ui_pool_va,
            ui_pool_bytes,
            shadow_va,
            width: info.width,
            height: info.height,
            stride_px: info.stride,
            is_bgrx: info.is_bgrx,
            aurora_prog: st.kernels.ui_aurora_1080p,
            composite_rect_prog: st.kernels.ui_composite_rect,
            frost_box_h_prog: st.kernels.ui_frost_box_h,
            frost_box_v_masked_prog: st.kernels.ui_frost_box_v_masked,
            glass_blur_h_prog: st.kernels.ui_glass_blur_h,
            glass_blur_v_prog: st.kernels.ui_glass_blur_v_tint,
            vram_off,
            active_head,
        })
    });

    match res {
        Ok(ui) => {
            let msg = format!(
                "RTX 2070 DMA {}x{} @vram+{:#x} scratch={}MiB ui_pool={}MiB (verified)",
                ui.width,
                ui.height,
                ui.vram_off,
                ui.scratch_bytes >> 20,
                ui.ui_pool_bytes >> 20,
            );
            kprintln!("[nvgpu-ui] attached: {} (0 MiB model VRAM)", msg);
            let pool_info = (ui.ui_pool_phys, ui.ui_pool_va, ui.ui_pool_bytes);
            unsafe {
                UI_GPU = Some(ui);
            }
            UI_GPU_READY.store(true, Ordering::Release);
            crate::vram_arbiter::init_persistent_ui_pool(pool_info.0, pool_info.1, pool_info.2);
            msg
        }
        Err(e) => {
            kprintln!("[nvgpu-ui] fallback to AVX2 WC: {}", e);
            format!("avx2-fallback({})", e)
        }
    }
}

/// Detaches GPU UI DMA presenter cleanly (must run before `nvgpu_exec::teardown()`).
pub fn detach() {
    UI_GPU_READY.store(false, Ordering::Release);
    crate::gpu_compositor::on_gpu_detach();
    crate::vram_arbiter::reset_persistent_ui_pool();
    crate::vulkan_host::reset_slab();
    unsafe {
        UI_GPU = None;
    }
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

/// Copies a completed offscreen VRAM backbuffer into UEFI GOP scanout via `TURING_DMA_COPY_A`
/// (`0xC5B5`) without rendering directly into visible VRAM. Yields immediately (`skipped_busy`)
/// while the copy engine serves LLM DMA instead of blocking the frame loop.
/// Copies a completed offscreen VRAM backbuffer into UEFI GOP scanout via `TURING_DMA_COPY_A`
/// (`0xC5B5`). When `pace_vsync` is `true`, skips without blocking while mid-scanout in the same
/// display refresh frame (`skipped_busy = true`).
#[cfg_attr(not(all(feature = "desktop-demo", feature = "wgpu-custom")), allow(dead_code))]
pub fn present_vram_to_gop_paced(
    src_va: u64,
    src_stride_bytes: u32,
    width: u32,
    height: u32,
    block_linear: bool,
    pace_vsync: bool,
) -> Result<PresentStats, String> {
    if !UI_GPU_READY.load(Ordering::Acquire) {
        return Err(String::from("nvgpu_ui not attached"));
    }
    if pace_vsync && !is_safe_to_flip_now() {
        VSYNC_DEFERRED_COUNT.fetch_add(1, Ordering::Relaxed);
        return Ok(PresentStats {
            elapsed_us: 0,
            skipped_busy: true,
            present_seq: PRESENT_COUNT.load(Ordering::Acquire),
        });
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("nvgpu_ui state missing"))?;
    let cw = width.min(ui.width);
    let ch = height.min(ui.height);
    if cw == 0 || ch == 0 {
        return Err(String::from("empty present extent"));
    }
    let dst_pitch = ui.stride_px * 4;
    let line_bytes = cw * 4;
    let t0 = cpu::now_nanos();
    let presented = nvgpu_exec::with_compute(|st| {
        if !st.is_copy_idle() {
            return Ok(false);
        }
        if block_linear {
            st.dma_copy_bl_to_pitch_sync(ui.gop_va, src_va, src_stride_bytes, dst_pitch, line_bytes, ch)?;
        } else {
            st.dma_copy_2d_sync(ui.gop_va, dst_pitch, src_va, src_stride_bytes, line_bytes, ch)?;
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

/// Returns `(width, height, stride_px, is_bgrx)` of the live UEFI GOP scanout surface.
pub fn gop_geometry() -> Option<(u32, u32, u32, bool)> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    Some((ui.width, ui.height, ui.stride_px, ui.is_bgrx))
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
    if !UI_GPU_READY.load(Ordering::Acquire) {
        return Err(String::from("nvgpu_ui not attached"));
    }
    if pace_vsync && !is_safe_to_flip_now() {
        VSYNC_DEFERRED_COUNT.fetch_add(1, Ordering::Relaxed);
        return Ok(PresentStats {
            elapsed_us: 0,
            skipped_busy: true,
            present_seq: PRESENT_COUNT.load(Ordering::Acquire),
        });
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("nvgpu_ui state missing"))?;
    if dst_x >= ui.width || dst_y >= ui.height {
        return Err(String::from("present rectangle outside GOP display bounds"));
    }
    let cw = width.min(ui.width - dst_x);
    let ch = height.min(ui.height - dst_y);
    if cw == 0 || ch == 0 {
        return Err(String::from("empty present rectangle"));
    }
    let dst_pitch = ui.stride_px * 4;
    let dst_va = ui
        .gop_va
        .saturating_add((dst_y as u64).saturating_mul(dst_pitch as u64))
        .saturating_add((dst_x as u64).saturating_mul(4));
    let line_bytes = cw * 4;
    let t0 = cpu::now_nanos();
    let presented = nvgpu_exec::with_compute(|st| {
        if !st.is_copy_idle() {
            return Ok(false);
        }
        st.dma_copy_2d_sync(dst_va, dst_pitch, src_va, src_stride_bytes, line_bytes, ch)?;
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
    present_vram_rect(sub_src_va, src_stride_bytes, dst_x, dst_y, width, height, pace_vsync)
}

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
    let mut p = [0u8; 56];
    p[0..8].copy_from_slice(&dst_va.to_le_bytes());
    p[8..12].copy_from_slice(&dst_pitch_px.to_le_bytes());
    p[16..24].copy_from_slice(&src_va.to_le_bytes());
    p[24..28].copy_from_slice(&src_pitch_px.to_le_bytes());
    p[28..32].copy_from_slice(&dst_x.to_le_bytes());
    p[32..36].copy_from_slice(&dst_y.to_le_bytes());
    p[36..40].copy_from_slice(&src_x.to_le_bytes());
    p[40..44].copy_from_slice(&src_y.to_le_bytes());
    p[44..48].copy_from_slice(&w.to_le_bytes());
    p[48..52].copy_from_slice(&h.to_le_bytes());
    p[52..56].copy_from_slice(&flags.to_le_bytes());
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
    let hy0 = dst_y.saturating_sub(r).max(bound_y0);
    let hy1 = dst_y.saturating_add(vh).saturating_add(r).min(bound_y1);
    let hh = hy1.saturating_sub(hy0);
    if hh == 0 {
        return Ok(());
    }
    let scratch_need = (vw as u64).saturating_mul(hh as u64).saturating_mul(4);
    if scratch_need > ui.scratch_bytes {
        return Err(format!(
            "frost H-pass scratch {} KiB exceeds gop_scratch {} KiB",
            scratch_need >> 10,
            ui.scratch_bytes >> 10
        ));
    }

    // Horizontal pass (56 bytes, p_dst at offset 16).
    let mut ph = [0u8; 56];
    ph[0..8].copy_from_slice(&dst_va.to_le_bytes());
    ph[8..12].copy_from_slice(&dst_pitch_px.to_le_bytes());
    ph[16..24].copy_from_slice(&ui.scratch_va.to_le_bytes());
    ph[24..28].copy_from_slice(&vw.to_le_bytes());
    ph[28..32].copy_from_slice(&dst_x.to_le_bytes());
    ph[32..36].copy_from_slice(&hy0.to_le_bytes());
    ph[36..40].copy_from_slice(&vw.to_le_bytes());
    ph[40..44].copy_from_slice(&hh.to_le_bytes());
    ph[44..48].copy_from_slice(&bound_x0.to_le_bytes());
    ph[48..52].copy_from_slice(&bound_x1.to_le_bytes());
    ph[52..56].copy_from_slice(&r.to_le_bytes());

    // Vertical masked pass (88 bytes, p_mask at 16, p_dst at 32).
    let mut pv = [0u8; 88];
    pv[0..8].copy_from_slice(&ui.scratch_va.to_le_bytes());
    pv[8..12].copy_from_slice(&vw.to_le_bytes());
    pv[16..24].copy_from_slice(&mask_va.to_le_bytes());
    pv[24..28].copy_from_slice(&mask_pitch_px.to_le_bytes());
    pv[32..40].copy_from_slice(&dst_va.to_le_bytes());
    pv[40..44].copy_from_slice(&dst_pitch_px.to_le_bytes());
    pv[44..48].copy_from_slice(&dst_x.to_le_bytes());
    pv[48..52].copy_from_slice(&dst_y.to_le_bytes());
    pv[52..56].copy_from_slice(&mask_x.to_le_bytes());
    pv[56..60].copy_from_slice(&mask_y.to_le_bytes());
    pv[60..64].copy_from_slice(&vw.to_le_bytes());
    pv[64..68].copy_from_slice(&vh.to_le_bytes());
    pv[68..72].copy_from_slice(&hy0.to_le_bytes());
    pv[72..76].copy_from_slice(&bound_y0.to_le_bytes());
    pv[76..80].copy_from_slice(&bound_y1.to_le_bytes());
    pv[80..84].copy_from_slice(&r.to_le_bytes());
    pv[84..88].copy_from_slice(&u32::from(opacity).to_le_bytes());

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

fn launch_aurora(st: &mut ComputeState, ui: &UiGpuState, frame_idx: u32) -> Result<(), String> {
    let mut p = [0u8; 28];
    p[0..8].copy_from_slice(&ui.gop_va.to_le_bytes());
    p[8..12].copy_from_slice(&ui.width.to_le_bytes());
    p[12..16].copy_from_slice(&ui.height.to_le_bytes());
    p[16..20].copy_from_slice(&ui.stride_px.to_le_bytes());
    p[20..24].copy_from_slice(&frame_idx.to_le_bytes());
    p[24..28].copy_from_slice(&(if ui.is_bgrx { 1u32 } else { 0u32 }).to_le_bytes());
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

/// Returns `(gpu_va, size_bytes)` of the free upper slice inside `GOP_VRAM_RESERVE`
/// (`~8.09 MiB` at `1920x1080`, `0 MiB` taken from the LLM model arena).
#[allow(dead_code)]
pub fn gop_scratch_region() -> Option<(u64, u64)> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    (ui.scratch_va != 0 && ui.scratch_bytes > 0).then_some((ui.scratch_va, ui.scratch_bytes))
}

/// Returns `(phys_off, gpu_va, size_bytes)` for the transient per-frame GOP scratch region.
#[allow(dead_code)]
pub fn gop_scratch_phys_region() -> Option<(u64, u64, u64)> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    (ui.scratch_va != 0 && ui.scratch_bytes > 0)
        .then_some((ui.scratch_phys, ui.scratch_va, ui.scratch_bytes))
}

/// Returns `(phys_off, gpu_va, size_bytes)` for the persistent UI surface & swapchain pool
/// (strictly disjoint from `gop_scratch` and unaffected by `reset_gop_scratch()`).
#[allow(dead_code)]
pub fn ui_pool_phys_region() -> Option<(u64, u64, u64)> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    (ui.ui_pool_va != 0 && ui.ui_pool_bytes > 0)
        .then_some((ui.ui_pool_phys, ui.ui_pool_va, ui.ui_pool_bytes))
}

/// Returns the active non-overlapping [`VramLayout`] computed at GPU attach.
pub fn active_vram_layout() -> Option<VramLayout> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    Some(ui.layout)
}

/// Runs the two-pass separable `sm_75` compute backdrop glass blur + tint + 1 px rim highlight
/// over rectangle `(x, y, w, h)` directly in GOP VRAM using the free `GOP_VRAM_RESERVE` scratch.
/// Returns GPU wall time in microseconds, or skips cleanly when GPU DMA is busy with LLM work.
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
        return Err(String::from("RTX 2070 UI engine not attached (init GPU first)"));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    if ui.scratch_va == 0 || ui.scratch_bytes == 0 {
        return Err(String::from("GOP reserve scratch unavailable"));
    }
    if x >= ui.width || y >= ui.height || w == 0 || h == 0 {
        return Err(String::from("glass blur rectangle out of bounds"));
    }
    let rw = w.min(ui.width - x);
    let rh = h.min(ui.height - y);
    let need = (rw as u64).saturating_mul(rh as u64).saturating_mul(4);
    if need > ui.scratch_bytes {
        return Err(format!(
            "glass blur rect {}x{} ({} KiB) exceeds GOP scratch ({} KiB)",
            rw,
            rh,
            need >> 10,
            ui.scratch_bytes >> 10
        ));
    }
    let rad = radius.clamp(1, 12);
    let r = (tint_rgb >> 16) & 0xFF;
    let g = (tint_rgb >> 8) & 0xFF;
    let b = tint_rgb & 0xFF;
    let tint_packed = if ui.is_bgrx {
        b | (g << 8) | (r << 16)
    } else {
        r | (g << 8) | (b << 16)
    };
    let grid_x = rw.saturating_mul(rh).div_ceil(256);

    let mut ph = [0u8; 44];
    ph[0..8].copy_from_slice(&ui.gop_va.to_le_bytes());
    ph[8..16].copy_from_slice(&ui.scratch_va.to_le_bytes());
    ph[16..20].copy_from_slice(&x.to_le_bytes());
    ph[20..24].copy_from_slice(&y.to_le_bytes());
    ph[24..28].copy_from_slice(&rw.to_le_bytes());
    ph[28..32].copy_from_slice(&rh.to_le_bytes());
    ph[32..36].copy_from_slice(&ui.width.to_le_bytes());
    ph[36..40].copy_from_slice(&ui.stride_px.to_le_bytes());
    ph[40..44].copy_from_slice(&rad.to_le_bytes());

    let mut pv = [0u8; 48];
    pv[0..8].copy_from_slice(&ui.scratch_va.to_le_bytes());
    pv[8..16].copy_from_slice(&ui.gop_va.to_le_bytes());
    pv[16..20].copy_from_slice(&x.to_le_bytes());
    pv[20..24].copy_from_slice(&y.to_le_bytes());
    pv[24..28].copy_from_slice(&rw.to_le_bytes());
    pv[28..32].copy_from_slice(&rh.to_le_bytes());
    pv[32..36].copy_from_slice(&ui.stride_px.to_le_bytes());
    pv[36..40].copy_from_slice(&rad.to_le_bytes());
    pv[40..44].copy_from_slice(&tint_packed.to_le_bytes());
    pv[44..48].copy_from_slice(&(alpha_u8 as u32).to_le_bytes());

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
            let mut tmp = vec![0u8; (ui.stride_px as usize) * (ui.height as usize) * 4];
            st.download_bytes_from_vram(ui.gop_va, &mut tmp)?;
            let mut packed = vec![0u32; (ui.width as usize) * (ui.height as usize)];
            let sp = ui.stride_px as usize;
            let fw = ui.width as usize;
            for row in 0..(ui.height as usize) {
                let src = unsafe {
                    core::slice::from_raw_parts((tmp.as_ptr() as *const u32).add(row * sp), fw)
                };
                packed[row * fw..(row + 1) * fw].copy_from_slice(src);
            }
            fb::write_shadow_pixels(&packed);
        }
        Ok(())
    })?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}

/// Renders one `sm_75` procedural aurora frame directly in GDDR6 GOP VRAM.
/// If `sync_shadow` is true, downloads the rendered frame into `fb::shadow` for `/screen.bmp`.
pub fn render_aurora_frame(frame_idx: u32, sync_shadow: bool) -> Result<u64, String> {
    if !is_ready() {
        return Err(String::from("RTX 2070 UI engine not attached (init GPU first)"));
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
        .ok_or_else(|| String::from("UI GPU state missing"))?;
    let t0 = cpu::now_nanos();
    nvgpu_exec::with_compute(|st| {
        launch_aurora(st, ui, frame_idx)?;
        if sync_shadow {
            let row_bytes = (ui.width as usize) * 4;
            if ui.stride_px == ui.width {
                let mut tmp = vec![0u8; row_bytes * (ui.height as usize)];
                st.download_bytes_from_vram(ui.gop_va, &mut tmp)?;
                let px = unsafe {
                    core::slice::from_raw_parts(
                        tmp.as_ptr() as *const u32,
                        (ui.width as usize) * (ui.height as usize),
                    )
                };
                fb::write_shadow_pixels(px);
            } else {
                let mut tmp = vec![0u8; (ui.stride_px as usize) * (ui.height as usize) * 4];
                st.download_bytes_from_vram(ui.gop_va, &mut tmp)?;
                let mut packed = vec![0u32; (ui.width as usize) * (ui.height as usize)];
                let sp = ui.stride_px as usize;
                let w = ui.width as usize;
                for y in 0..(ui.height as usize) {
                    let src = unsafe {
                        core::slice::from_raw_parts(
                            (tmp.as_ptr() as *const u32).add(y * sp),
                            w,
                        )
                    };
                    packed[y * w..(y + 1) * w].copy_from_slice(src);
                }
                fb::write_shadow_pixels(&packed);
            }
        }
        Ok(())
    })?;
    Ok(cpu::now_nanos().saturating_sub(t0) / 1000)
}

/// Paired live full-screen UI present & shader benchmark (`POST /gpu/ui_bench`).
/// Compares CPU Scalar BAR1, CPU AVX2 WC (`vmovntdq`), RTX 2070 2D-pitch DMA, and
/// `sm_75` `ui_aurora_1080p`, then restores the exact original `fb::shadow` frame to GOP.
pub fn run_ui_bench() -> Result<String, String> {
    let info = fb::live_fb_info().ok_or_else(|| String::from("no live framebuffer"))?;
    let bytes = (info.width as u64) * (info.height as u64) * 4;
    let (scalar_us, avx2_us) = fb::bench_cpu_present_bar1(4)
        .ok_or_else(|| String::from("CPU framebuffer bench failed"))?;
    let to_mbs = |us: u64| -> u64 { ((bytes as u128) / (us.max(1) as u128)) as u64 };
    let sc_mbs = to_mbs(scalar_us);
    let av_mbs = to_mbs(avx2_us);
    let sp_avx2_x10 = (scalar_us.saturating_mul(10)) / avx2_us.max(1);

    let (mut gpu_dma_us, mut gpu_dma_mbs, mut sp_dma_x10) = (0u64, 0u64, 0u64);
    let (mut aurora_us, mut aurora_fps, mut aurora_gbs_x10) = (0u64, 0u64, 0u64);
    let gpu_attached = is_ready();

    if gpu_attached
        && let Some(ui) = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }
    {
        let src_pitch = ui.width * 4;
        let dst_pitch = ui.stride_px * 4;
        let line_bytes = ui.width * 4;
        let line_count = ui.height;
        // Ensure any pre-init cached shadow pixels are visible in RAM before GPU DMA reads shadow.
        nvgpu::flush_dma_pub(info.shadow_ptr, info.shadow_len_px * 4);
        nvgpu_exec::with_compute(|st| {
            // Warmup + 6 iterations of TURING_DMA_COPY_A present (shadow -> GOP VRAM).
            st.dma_copy_2d_sync(ui.gop_va, dst_pitch, ui.shadow_va, src_pitch, line_bytes, line_count)?;
            let iters_d = 6u64;
            let td = cpu::now_nanos();
            for _ in 0..iters_d {
                st.dma_copy_2d_sync(
                    ui.gop_va,
                    dst_pitch,
                    ui.shadow_va,
                    src_pitch,
                    line_bytes,
                    line_count,
                )?;
            }
            st.fb_flush();
            let dt_d_ns = cpu::now_nanos().saturating_sub(td).max(1);
            gpu_dma_us = (dt_d_ns / (iters_d * 1000)).max(1);
            gpu_dma_mbs = ((bytes as u128) * (iters_d as u128) * 1000 / (dt_d_ns as u128)) as u64;
            sp_dma_x10 = (scalar_us.saturating_mul(10)) / gpu_dma_us.max(1);

            // Warmup + 20 iterations of live sm_75 ui_aurora_1080p directly in GOP GDDR6.
            launch_aurora(st, ui, 0)?;
            let iters_a = 20u64;
            let ta = cpu::now_nanos();
            for i in 1..=iters_a {
                launch_aurora(st, ui, i as u32)?;
            }
            let dt_a_ns = cpu::now_nanos().saturating_sub(ta).max(1);
            aurora_us = (dt_a_ns / (iters_a * 1000)).max(1);
            aurora_fps = ((iters_a as u128) * 1_000_000_000 / (dt_a_ns as u128)) as u64;
            aurora_gbs_x10 = ((bytes as u128) * (iters_a as u128) * 10 / (dt_a_ns as u128)) as u64;

            // Restore exact original desktop frame from shadow to GOP VRAM!
            st.dma_copy_2d_sync(ui.gop_va, dst_pitch, ui.shadow_va, src_pitch, line_bytes, line_count)?;
            st.fb_flush();
            Ok(())
        })?;
    }

    let st_now = fb::ui_present_stats();
    let json = format!(
        "{{\"ok\":true,\"mode\":\"{}\",\"gpu_attached\":{},\"avx2\":{},\"width\":{},\"height\":{},\"bytes\":{},\"scalar_us\":{},\"scalar_mbs\":{},\"avx2_us\":{},\"avx2_mbs\":{},\"speedup_avx2\":{}.{},\"gpu_dma_us\":{},\"gpu_dma_mbs\":{},\"speedup_dma\":{}.{},\"aurora_us\":{},\"aurora_fps\":{},\"aurora_gbs\":{}.{},\"last_us\":{},\"avg_us\":{},\"gpu_blits\":{},\"cpu_blits\":{}}}\n",
        st_now.mode,
        gpu_attached,
        fb::has_avx2(),
        info.width,
        info.height,
        bytes,
        scalar_us,
        sc_mbs,
        avx2_us,
        av_mbs,
        sp_avx2_x10 / 10,
        sp_avx2_x10 % 10,
        gpu_dma_us,
        gpu_dma_mbs,
        sp_dma_x10 / 10,
        sp_dma_x10 % 10,
        aurora_us,
        aurora_fps,
        aurora_gbs_x10 / 10,
        aurora_gbs_x10 % 10,
        st_now.last_us,
        st_now.avg_us,
        st_now.gpu_blits,
        st_now.cpu_blits,
    );
    kprintln!(
        "[nvgpu-ui-bench] {}x{} ({}B): scalar={}us ({}MB/s) avx2={}us ({}MB/s) dma={}us ({}MB/s) aurora={}us ({} FPS, {}.{}GB/s)",
        info.width,
        info.height,
        bytes,
        scalar_us,
        sc_mbs,
        avx2_us,
        av_mbs,
        gpu_dma_us,
        gpu_dma_mbs,
        aurora_us,
        aurora_fps,
        aurora_gbs_x10 / 10,
        aurora_gbs_x10 % 10,
    );
    Ok(json)
}
