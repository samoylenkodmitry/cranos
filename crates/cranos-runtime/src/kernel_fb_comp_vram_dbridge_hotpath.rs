#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers shared by CranOS's 60 Hz display/framebuffer,
//! GPU compositor, GPU HAL, VRAM arbiter, remote window client, desktop bridge, and lock screen
//! kernel modules.

use alloc::string::String;
use alloc::vec::Vec;

use crate::compositor::PixelRect;
use crate::desktop_host_openai_hotpath::LiveContainerView;
use crate::gpu_hal_arch::GpuArch;
use crate::host_desktop::{BridgeStatus, DisplayRectPx};
use crate::kernel_core_loop_hotpath::GpuHalDeviceRow;
use crate::openai_sse::push_u64_dec;
use crate::surface::Binding;

// ============================================================================
// Domain 1: Framebuffer 60 Hz Shadow Darkening, Clipping & Live Pointer (`fb.rs`)
// ============================================================================

#[inline]
const fn darken_pixel_u32(px: u32, cover: u8, strength: u32) -> u32 {
    let sub = (cover as u32).saturating_mul(strength).saturating_add(127) >> 8;
    let keep = 256u32.saturating_sub(sub);
    let outer = ((px & 0x00FF_00FF).wrapping_mul(keep) >> 8) & 0x00FF_00FF;
    let inner = ((px & 0x0000_FF00).wrapping_mul(keep) >> 8) & 0x0000_FF00;
    outer | inner
}

/// Mixes black into one row of packed `XRGB8888`/`BGRX8888` pixels using per-pixel `cover`
/// densities and `strength` (`0..=255`).
///
/// Processes eight pixels per iteration, skips all-zero 8-pixel cover spans without touching
/// destination memory, and saturates safely if `strength > 255`.
#[inline]
pub fn fb_darken_shadow_row_u32(row: &mut [u32], cover: &[u8], strength: u32) {
    let n = row.len().min(cover.len());
    if n == 0 || strength == 0 {
        return;
    }
    let (row_chunks, row_rem) = row[..n].as_chunks_mut::<8>();
    let (cov_chunks, cov_rem) = cover[..n].as_chunks::<8>();
    for (px8, c8) in row_chunks.iter_mut().zip(cov_chunks.iter()) {
        if u64::from_ne_bytes(*c8) == 0 {
            continue;
        }
        for i in 0..8 {
            let c = c8[i];
            if c != 0 {
                px8[i] = darken_pixel_u32(px8[i], c, strength);
            }
        }
    }
    for (px, &c) in row_rem.iter_mut().zip(cov_rem.iter()) {
        if c != 0 {
            *px = darken_pixel_u32(*px, c, strength);
        }
    }
}

/// Clips a signed `i32` rectangle `(x, y, w, h)` to framebuffer dimensions `(fb_w, fb_h)` without
/// signed overflow, returning `(x0, y0, x1, y1)` when non-empty.
#[inline]
pub const fn fb_clip_signed_rect_i32(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    fb_w: u32,
    fb_h: u32,
) -> Option<(usize, usize, usize, usize)> {
    if w <= 0 || h <= 0 || fb_w == 0 || fb_h == 0 {
        return None;
    }
    let max_w = fb_w as i64;
    let max_h = fb_h as i64;
    let x0 = if x < 0 {
        0
    } else if (x as i64) > max_w {
        max_w
    } else {
        x as i64
    };
    let y0 = if y < 0 {
        0
    } else if (y as i64) > max_h {
        max_h
    } else {
        y as i64
    };
    let rx1 = (x as i64).saturating_add(w as i64);
    let ry1 = (y as i64).saturating_add(h as i64);
    let x1 = if rx1 < 0 {
        0
    } else if rx1 > max_w {
        max_w
    } else {
        rx1
    };
    let y1 = if ry1 < 0 {
        0
    } else if ry1 > max_h {
        max_h
    } else {
        ry1
    };
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0 as usize, y0 as usize, x1 as usize, y1 as usize))
    }
}

/// Clips a signed `i64` rectangle `(x, y, w, h)` to framebuffer dimensions `(fb_w, fb_h)` using
/// saturating addition, returning `(x0, y0, x1, y1)` when non-empty.
#[inline]
pub const fn fb_clip_signed_rect_i64(
    x: i64,
    y: i64,
    w: i64,
    h: i64,
    fb_w: u32,
    fb_h: u32,
) -> Option<(usize, usize, usize, usize)> {
    if w <= 0 || h <= 0 || fb_w == 0 || fb_h == 0 {
        return None;
    }
    let max_w = fb_w as i64;
    let max_h = fb_h as i64;
    let x0 = if x < 0 {
        0
    } else if x > max_w {
        max_w
    } else {
        x
    };
    let y0 = if y < 0 {
        0
    } else if y > max_h {
        max_h
    } else {
        y
    };
    let rx1 = x.saturating_add(w);
    let ry1 = y.saturating_add(h);
    let x1 = if rx1 < 0 {
        0
    } else if rx1 > max_w {
        max_w
    } else {
        rx1
    };
    let y1 = if ry1 < 0 {
        0
    } else if ry1 > max_h {
        max_h
    } else {
        ry1
    };
    if x1 <= x0 || y1 <= y0 {
        None
    } else {
        Some((x0 as usize, y0 as usize, x1 as usize, y1 as usize))
    }
}

/// Advances the live hardware cursor coordinates from either an absolute `0..=32767` tablet
/// sample or a relative `(dx, dy)` delta, clamping cleanly inside `(fb_w, fb_h)`.
#[inline]
pub const fn fb_step_live_pointer(
    cur_x: u32,
    cur_y: u32,
    dx: i32,
    dy: i32,
    abs: Option<(u16, u16)>,
    fb_w: u32,
    fb_h: u32,
) -> (u32, u32) {
    let max_x = fb_w.saturating_sub(1);
    let max_y = fb_h.saturating_sub(1);
    match abs {
        Some((ax, ay)) => {
            let clamped_ax = if ax > 32_767 { 32_767 } else { ax };
            let clamped_ay = if ay > 32_767 { 32_767 } else { ay };
            (
                ((clamped_ax as u64 * max_x as u64) / 32_767) as u32,
                ((clamped_ay as u64 * max_y as u64) / 32_767) as u32,
            )
        }
        None => {
            let nx = (cur_x as i64).saturating_add(dx as i64);
            let ny = (cur_y as i64).saturating_add(dy as i64);
            let cx = if nx < 0 {
                0
            } else if nx > max_x as i64 {
                max_x
            } else {
                nx as u32
            };
            let cy = if ny < 0 {
                0
            } else if ny > max_y as i64 {
                max_y
            } else {
                ny as u32
            };
            (cx, cy)
        }
    }
}

/// Computes the average present duration in microseconds across GPU and CPU blits.
#[inline]
pub const fn fb_ui_present_avg_us(total_us: u64, gpu_blits: u64, cpu_blits: u64) -> u64 {
    let total_blits = gpu_blits.saturating_add(cpu_blits);
    match total_us.checked_div(total_blits) {
        Some(avg) => avg,
        None => 0,
    }
}

// ============================================================================
// Domain 2: 60 Hz GPU Compositor Target & Layer Blit Planning (`gpu_compositor.rs`)
// ============================================================================

/// Target render buffer plan chosen for one GPU compositor pass (either the swapchain back
/// buffer directly or an aligned slice at the top of transient `gop_scratch` for frosted damage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCompWorkScratchPlan {
    /// `true` when rendering into transient `gop_scratch` and copying `damage` into `back_va`.
    pub use_work_scratch: bool,
    /// `true` when two aligned copies of `read_bounds` fit inside `gop_scratch`.
    pub fits_work_scratch: bool,
    /// 4 KiB-aligned byte size of `read_bounds` in `RGBA8`/`BGRX8`.
    pub aligned_bytes: u64,
    /// GPU virtual address of the chosen render target.
    pub target_va: u64,
    /// Target surface row stride in pixels.
    pub target_pitch_px: u32,
    /// Horizontal screen-to-target origin offset.
    pub offset_x: i32,
    /// Vertical screen-to-target origin offset.
    pub offset_y: i32,
    /// Target-local clip rectangle left coordinate.
    pub bounds_x0: u32,
    /// Target-local clip rectangle top coordinate.
    pub bounds_y0: u32,
    /// Target-local clip rectangle right coordinate (exclusive).
    pub bounds_x1: u32,
    /// Target-local clip rectangle bottom coordinate (exclusive).
    pub bounds_y1: u32,
}

/// Computes the 4 KiB-aligned RGBA8/BGRX8 byte size of a `width x height` pixel rectangle.
#[inline]
pub const fn gpu_comp_aligned_rect_bytes(width: u32, height: u32) -> u64 {
    let bytes = (width as u64)
        .saturating_mul(height as u64)
        .saturating_mul(4);
    bytes.saturating_add(4095) & !4095
}

/// Plans whether a GPU compositor frame can evaluate expanded backdrop `read_bounds` inside
/// transient `gop_scratch` without border clamping outside `damage`.
#[inline]
pub const fn gpu_comp_plan_work_scratch(
    read_bounds: PixelRect,
    damage: PixelRect,
    back_va: u64,
    back_pitch_px: u32,
    scratch_region: Option<(u64, u64)>,
) -> GpuCompWorkScratchPlan {
    let aligned_bytes = gpu_comp_aligned_rect_bytes(read_bounds.width, read_bounds.height);
    let expanded = read_bounds.x != damage.x
        || read_bounds.y != damage.y
        || read_bounds.width != damage.width
        || read_bounds.height != damage.height;
    let fits_work_scratch = match scratch_region {
        Some((_, scr_bytes)) => aligned_bytes > 0 && aligned_bytes.saturating_mul(2) <= scr_bytes,
        None => false,
    };
    let use_work_scratch = expanded && fits_work_scratch;
    if use_work_scratch {
        let (scr_va, scr_bytes) = match scratch_region {
            Some(pair) => pair,
            None => (0, 0),
        };
        let work_va = scr_va.saturating_add(scr_bytes.saturating_sub(aligned_bytes));
        GpuCompWorkScratchPlan {
            use_work_scratch: true,
            fits_work_scratch: true,
            aligned_bytes,
            target_va: work_va,
            target_pitch_px: read_bounds.width,
            offset_x: read_bounds.x as i32,
            offset_y: read_bounds.y as i32,
            bounds_x0: 0,
            bounds_y0: 0,
            bounds_x1: read_bounds.width,
            bounds_y1: read_bounds.height,
        }
    } else {
        GpuCompWorkScratchPlan {
            use_work_scratch: false,
            fits_work_scratch,
            aligned_bytes,
            target_va: back_va,
            target_pitch_px: back_pitch_px,
            offset_x: 0,
            offset_y: 0,
            bounds_x0: read_bounds.x,
            bounds_y0: read_bounds.y,
            bounds_x1: read_bounds.right(),
            bounds_y1: read_bounds.bottom(),
        }
    }
}

/// Clipped per-layer source/target blit geometry for a single GPU compositor window quad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCompLayerBlit {
    /// Source texture X coordinate in pixels.
    pub src_x: u32,
    /// Source texture Y coordinate in pixels.
    pub src_y: u32,
    /// Target surface X coordinate in pixels (after subtracting target origin offset).
    pub target_x: u32,
    /// Target surface Y coordinate in pixels (after subtracting target origin offset).
    pub target_y: u32,
    /// Clipped visible blit width in pixels.
    pub width: u32,
    /// Clipped visible blit height in pixels.
    pub height: u32,
}

/// Clips a planned layer quad against screen bounds and `read_bounds`, returning exact source and
/// target coordinates without overflow or allocation.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gpu_comp_clip_layer_blit(
    dst_x: i32,
    dst_y: i32,
    src_crop: PixelRect,
    screen_w: u32,
    screen_h: u32,
    read_bounds: PixelRect,
    offset_x: i32,
    offset_y: i32,
) -> Option<GpuCompLayerBlit> {
    if src_crop.is_empty() || screen_w == 0 || screen_h == 0 || read_bounds.is_empty() {
        return None;
    }
    let dst_bounds = PixelRect::clip_signed(
        dst_x,
        dst_y,
        dst_x.saturating_add(src_crop.width as i32),
        dst_y.saturating_add(src_crop.height as i32),
        screen_w,
        screen_h,
    )?;
    let vis = dst_bounds.intersect(read_bounds)?;
    let dx = (vis.x as i64).checked_sub(dst_x as i64)?;
    let dy = (vis.y as i64).checked_sub(dst_y as i64)?;
    if dx < 0 || dy < 0 {
        return None;
    }
    let tx = (vis.x as i64).checked_sub(offset_x as i64)?;
    let ty = (vis.y as i64).checked_sub(offset_y as i64)?;
    if tx < 0 || ty < 0 {
        return None;
    }
    let src_x = src_crop.x.checked_add(u32::try_from(dx).ok()?)?;
    let src_y = src_crop.y.checked_add(u32::try_from(dy).ok()?)?;
    Some(GpuCompLayerBlit {
        src_x,
        src_y,
        target_x: u32::try_from(tx).ok()?,
        target_y: u32::try_from(ty).ok()?,
        width: vis.width,
        height: vis.height,
    })
}

/// Computes the clamped backdrop frost blur radius in pixels (`0..=max_margin_px.min(255)`).
#[inline]
pub const fn gpu_comp_clamp_backdrop_radius(
    margin_px: u32,
    blur_radius: u8,
    max_margin_px: u32,
) -> u8 {
    let raw = if margin_px >= blur_radius as u32 {
        margin_px
    } else {
        blur_radius as u32
    };
    let cap = if max_margin_px < 255 {
        max_margin_px
    } else {
        255
    };
    if raw > cap { cap as u8 } else { raw as u8 }
}

// ============================================================================
// Domain 3: GPU HAL Stack-Inline Device Buffer & Launch Clamping (`gpu_hal.rs`)
// ============================================================================

const EMPTY_GPU_HAL_ROW: GpuHalDeviceRow = GpuHalDeviceRow {
    bus: 0,
    dev: 0,
    func: 0,
    vendor_id: 0,
    device_id: 0,
    arch: GpuArch::Other,
    classes: None,
    compute_driver_ready: false,
};

/// Stack-inline buffer holding up to 8 probed GPU HAL rows with zero heap allocations,
/// spilling transparently to a `Vec` only on systems with more than 8 display adapters.
pub struct GpuHalDeviceRowBuf {
    inline: [GpuHalDeviceRow; 8],
    inline_len: usize,
    spill: Vec<GpuHalDeviceRow>,
}

impl Default for GpuHalDeviceRowBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuHalDeviceRowBuf {
    /// Creates an empty stack-resident GPU HAL row buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [EMPTY_GPU_HAL_ROW; 8],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears stored rows while retaining any previously allocated spill capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Appends one probed GPU row without allocating while `len <= 8`.
    #[inline]
    pub fn push(&mut self, row: GpuHalDeviceRow) {
        if !self.spill.is_empty() {
            self.spill.push(row);
        } else if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = row;
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 4);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(row);
        }
    }

    /// Returns the number of stored rows.
    #[inline]
    pub fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when no rows are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows all stored rows as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[GpuHalDeviceRow] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }
}

/// Clamps a compute grid or block dimension to at least `1`.
#[inline]
pub const fn gpu_hal_clamp_launch_dim(dim: u32) -> u32 {
    if dim == 0 { 1 } else { dim }
}

/// Enforces the minimum `0x180`-byte `cbuf0` descriptor window required by `QMD v03_00`.
#[inline]
pub const fn gpu_hal_cbuf0_size(size: u32) -> u32 {
    if size < 0x180 { 0x180 } else { size }
}

// ============================================================================
// Domain 4: VRAM Arbiter Alignment, EWMA & Compositor Activity (`vram_arbiter.rs`)
// ============================================================================

/// Clamps an interactive GPU inference chunk deadline in microseconds (`0` selects `default_us`).
#[inline]
pub const fn vram_clamp_chunk_deadline_us(
    us: u64,
    default_us: u64,
    min_us: u64,
    max_us: u64,
) -> u64 {
    if us == 0 {
        return default_us;
    }
    if us < min_us {
        min_us
    } else if us > max_us {
        max_us
    } else {
        us
    }
}

/// Updates the exponentially weighted moving average (`(prev * 3 + sample) / 4`) of per-token
/// GPU inference latency in microseconds, returning `None` when `tokens == 0` or `elapsed_us == 0`.
#[inline]
pub const fn vram_ewma_us_per_token(prev_us: u64, tokens: usize, elapsed_us: u64) -> Option<u64> {
    if tokens == 0 || elapsed_us == 0 {
        return None;
    }
    let raw_sample = elapsed_us / (tokens as u64);
    let sample = if raw_sample == 0 { 1 } else { raw_sample };
    let next = if prev_us == 0 {
        sample
    } else {
        prev_us.saturating_mul(3).saturating_add(sample) / 4
    };
    Some(if next == 0 { 1 } else { next })
}

/// Converts `chunk_deadline_us` into the bounded Core 0 GPU step budget in nanoseconds (`<= 12 ms`).
#[inline]
pub const fn vram_gpu_step_budget_ns(chunk_deadline_us: u64) -> u64 {
    let capped = if chunk_deadline_us > 12_000 {
        12_000
    } else {
        chunk_deadline_us
    };
    capped.saturating_mul(1_000)
}

/// Computes overflow-safe `(aligned_size, aligned_align)` for a VRAM allocation request with
/// Turing PTE `kind` (`0` = 256 B pitch minimum, non-zero = 4 KiB block-linear minimum).
///
/// Returns `None` if `align` cannot round up to a power of two or `size` overflows alignment.
#[inline]
pub const fn vram_align_alloc_request(size: u64, align: u64, kind: u8) -> Option<(u64, u64)> {
    let min_align: u64 = if kind != 0 { 0x1000 } else { 256 };
    let raw_align = if align > min_align { align } else { min_align };
    let Some(eff_align) = raw_align.checked_next_power_of_two() else {
        return None;
    };
    let eff_size = if size > min_align { size } else { min_align };
    let Some(sum) = eff_size.checked_add(eff_align - 1) else {
        return None;
    };
    let aligned_size = sum & !(eff_align - 1);
    Some((aligned_size, eff_align))
}

/// Returns `true` when `last_ns` is non-zero and occurred within `hold_ns` of `now_ns`.
#[inline]
pub const fn vram_compositor_is_recent(now_ns: u64, last_ns: u64, hold_ns: u64) -> bool {
    last_ns != 0 && now_ns.saturating_sub(last_ns) < hold_ns
}

// ============================================================================
// Domain 5: Remote Window Streaming Validation & Zero-Realloc Copy (`remote_window.rs`)
// ============================================================================

/// Returns `true` when the `CRNF` frame length prefix matches the parsed payload length.
#[inline]
pub const fn remote_window_validate_frame_payload(wire_len: usize, expected_len: usize) -> bool {
    wire_len == expected_len
}

/// Returns `true` for valid `CRNW` input event opcodes (`2` = pointer move, `3` = button, `4` = key).
#[inline]
pub const fn remote_window_is_valid_input_kind(kind: u8) -> bool {
    matches!(kind, 2..=4)
}

/// Computes elapsed remote-frame pull latency in microseconds without underflow.
#[inline]
pub const fn remote_window_elapsed_us(start_ns: u64, end_ns: u64) -> u64 {
    end_ns.saturating_sub(start_ns) / 1_000
}

/// Copies `src` RGBA bytes into `dst`, reusing `dst`'s existing heap capacity with zero
/// steady-state allocations once warmed up.
#[inline]
pub fn remote_window_copy_rgba_into(dst: &mut Vec<u8>, src: &[u8]) {
    if dst.len() == src.len() {
        dst.copy_from_slice(src);
    } else {
        dst.clear();
        dst.extend_from_slice(src);
    }
}

// ============================================================================
// Domain 6: Desktop Bridge Stack-Inline Views & Capture Validation (`desktop_bridge.rs`)
// ============================================================================

const EMPTY_LIVE_CONTAINER_VIEW: LiveContainerView = LiveContainerView {
    app_index: None,
    binding: Binding {
        instance: 0,
        surface: 0,
    },
};

/// Stack-inline buffer holding up to 16 [`LiveContainerView`] entries with zero heap allocations,
/// spilling transparently to a `Vec` only when more than 16 guest containers are active at once.
pub struct LiveContainerViewBuf {
    inline: [LiveContainerView; 16],
    inline_len: usize,
    spill: Vec<LiveContainerView>,
}

impl Default for LiveContainerViewBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveContainerViewBuf {
    /// Creates an empty stack-resident live container view buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [EMPTY_LIVE_CONTAINER_VIEW; 16],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Clears stored views while preserving spill capacity if allocated.
    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    /// Appends one live container view without allocating while `len <= 16`.
    #[inline]
    pub fn push(&mut self, view: LiveContainerView) {
        if !self.spill.is_empty() {
            self.spill.push(view);
        } else if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = view;
            self.inline_len += 1;
        } else {
            self.spill.reserve(self.inline.len() + 8);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(view);
        }
    }

    /// Returns the number of stored views.
    #[inline]
    pub fn len(&self) -> usize {
        if self.spill.is_empty() {
            self.inline_len
        } else {
            self.spill.len()
        }
    }

    /// Returns `true` when empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrows all stored views as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[LiveContainerView] {
        if self.spill.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            &self.spill
        }
    }
}

/// Computes clamped fallback display bounds for an unlisted live guest surface.
#[inline]
pub const fn desktop_bridge_fallback_live_bounds(
    surf_w: u32,
    surf_h: u32,
    disp_w: u32,
    disp_h: u32,
    top_bar_h: u32,
) -> DisplayRectPx {
    let bw = if surf_w < disp_w { surf_w } else { disp_w };
    let bh = if surf_h < disp_h { surf_h } else { disp_h };
    DisplayRectPx {
        x: 0,
        y: top_bar_h,
        width: if bw == 0 { 1 } else { bw },
        height: if bh == 0 { 1 } else { bh },
    }
}

/// Validates full-display or live-surface `RGBA8`/`BGRX8` capture geometry and buffer capacity,
/// returning the exact byte length on success or a fail-closed [`BridgeStatus`] error.
#[inline]
pub const fn desktop_bridge_validate_display_capture(
    width: u32,
    height: u32,
    dst_cap: usize,
    max_snapshot_bytes: usize,
) -> Result<usize, BridgeStatus> {
    let Some(px) = (width as usize).checked_mul(height as usize) else {
        return Err(BridgeStatus::Invalid);
    };
    let Some(byte_len) = px.checked_mul(4) else {
        return Err(BridgeStatus::Invalid);
    };
    if byte_len == 0 || byte_len > max_snapshot_bytes {
        return Err(BridgeStatus::Invalid);
    }
    if byte_len > dst_cap {
        return Err(BridgeStatus::BufferTooSmall);
    }
    Ok(byte_len)
}

/// Validates an isolated native window crop inside a published desktop framebuffer snapshot,
/// returning `(row_bytes, total_byte_len)` on success or a fail-closed [`BridgeStatus`] error.
#[inline]
pub const fn desktop_bridge_validate_native_crop(
    bounds: DisplayRectPx,
    fb_w: u32,
    fb_h: u32,
    fb_pixels_len: usize,
    dst_cap: usize,
    max_snapshot_bytes: usize,
) -> Result<(usize, usize), BridgeStatus> {
    let Some(row_bytes) = (bounds.width as usize).checked_mul(4) else {
        return Err(BridgeStatus::Invalid);
    };
    let Some(byte_len) = row_bytes.checked_mul(bounds.height as usize) else {
        return Err(BridgeStatus::Invalid);
    };
    let Some(rx_end) = bounds.x.checked_add(bounds.width) else {
        return Err(BridgeStatus::Invalid);
    };
    let Some(ry_end) = bounds.y.checked_add(bounds.height) else {
        return Err(BridgeStatus::Invalid);
    };
    let Some(fb_px) = (fb_w as usize).checked_mul(fb_h as usize) else {
        return Err(BridgeStatus::Invalid);
    };
    if byte_len == 0
        || byte_len > max_snapshot_bytes
        || rx_end > fb_w
        || ry_end > fb_h
        || fb_pixels_len < fb_px
    {
        return Err(BridgeStatus::Invalid);
    }
    if byte_len > dst_cap {
        return Err(BridgeStatus::BufferTooSmall);
    }
    Ok((row_bytes, byte_len))
}

// ============================================================================
// Domain 7: Lock Screen 60 Hz Polling & Geometry Rules (`lock_screen.rs`)
// ============================================================================

/// Wall-clock refresh interval for the lock screen display (1 second in nanoseconds).
pub const LOCK_SCREEN_CLOCK_INTERVAL_NS: u64 = 1_000_000_000;

/// Returns `true` when the lock screen should sample the hardware wall clock.
#[inline]
pub const fn lock_screen_should_poll_clock(
    now_ns: u64,
    next_clock_ns: u64,
    was_dark: bool,
) -> bool {
    now_ns >= next_clock_ns || was_dark
}

/// Computes the next wall-clock poll deadline (`now_ns + 1 s`) without wrapping.
#[inline]
pub const fn lock_screen_next_clock_deadline(now_ns: u64) -> u64 {
    now_ns.saturating_add(LOCK_SCREEN_CLOCK_INTERVAL_NS)
}

/// Computes the logical DP dimensions `(width / scale, height / scale)` for the lock screen,
/// falling back fail-closed to `scale = 1.0` on non-positive or non-finite scales.
#[inline]
pub fn lock_screen_logical_area(width: u32, height: u32, scale: f32) -> (f32, f32) {
    let eff_scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    (width as f32 / eff_scale, height as f32 / eff_scale)
}

/// Returns `true` when the lock screen unlock/continue button should be enabled.
#[inline]
pub const fn lock_screen_enter_enabled(has_field: bool, busy: bool, letters: usize) -> bool {
    has_field && !busy && letters > 0
}

// ============================================================================
// Domain 8: Non-Clearing Embedded Display Pipeline JSON Telemetry Writer
// ============================================================================

/// Snapshot of live display/compositor/VRAM/bridge/lock-screen pipeline telemetry fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayPipelineTelemetryView {
    /// Average framebuffer present latency in microseconds.
    pub fb_avg_us: u64,
    /// Total GPU framebuffer blits presented.
    pub fb_gpu_blits: u64,
    /// Total CPU framebuffer blits presented.
    pub fb_cpu_blits: u64,
    /// Whether the last compositor pass used transient `gop_scratch` work memory.
    pub comp_work_scratch: bool,
    /// Active VRAM arbiter inference chunk deadline in microseconds.
    pub vram_chunk_deadline_us: u64,
    /// Smoothed GPU inference latency per token in microseconds.
    pub vram_measured_us_per_tok: u64,
    /// Total pulled remote window frames.
    pub remote_frames: u64,
    /// Total desktop bridge snapshots served.
    pub bridge_snapshots_served: u64,
    /// Whether the lock screen or dark cover currently obscures the desktop.
    pub lock_covers_desktop: bool,
}

#[inline]
fn push_bool_literal(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

/// Appends comma-separated JSON key-value fields for [`DisplayPipelineTelemetryView`] directly
/// onto `out` **without clearing `out`**, preserving any enclosing JSON prefix cleanly.
pub fn append_display_pipeline_telemetry_fields_into(
    out: &mut String,
    view: &DisplayPipelineTelemetryView,
) {
    out.push_str("\"fb_avg_us\":");
    push_u64_dec(out, view.fb_avg_us);
    out.push_str(",\"fb_gpu_blits\":");
    push_u64_dec(out, view.fb_gpu_blits);
    out.push_str(",\"fb_cpu_blits\":");
    push_u64_dec(out, view.fb_cpu_blits);
    out.push_str(",\"comp_work_scratch\":");
    push_bool_literal(out, view.comp_work_scratch);
    out.push_str(",\"vram_chunk_deadline_us\":");
    push_u64_dec(out, view.vram_chunk_deadline_us);
    out.push_str(",\"vram_measured_us_per_tok\":");
    push_u64_dec(out, view.vram_measured_us_per_tok);
    out.push_str(",\"remote_frames\":");
    push_u64_dec(out, view.remote_frames);
    out.push_str(",\"bridge_snapshots_served\":");
    push_u64_dec(out, view.bridge_snapshots_served);
    out.push_str(",\"lock_covers_desktop\":");
    push_bool_literal(out, view.lock_covers_desktop);
}
