use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::vram_layout::VramLayout;

use crate::sync::SpinMutex;

/// Dirty rectangles below 32 KiB stay on CPU AVX2 WC to avoid doorbell + fence overhead.
pub const GPU_DMA_MIN_BYTES: usize = 32 * 1024;

pub(super) struct UiGpuState {
    pub(super) layout: VramLayout,
    pub(super) gop_va: u64,
    pub(super) scratch_phys: u64,
    pub(super) scratch_va: u64,
    pub(super) scratch_bytes: u64,
    pub(super) ui_pool_phys: u64,
    pub(super) ui_pool_va: u64,
    pub(super) ui_pool_bytes: u64,
    pub(super) shadow_va: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) stride_px: u32,
    pub(super) is_bgrx: bool,
    pub(super) aurora_prog: u64,
    pub(super) composite_rect_prog: u64,
    pub(super) frost_box_h_prog: u64,
    pub(super) frost_box_v_masked_prog: u64,
    pub(super) glass_blur_h_prog: u64,
    pub(super) glass_blur_v_prog: u64,
    pub(super) vram_off: u64,
    pub(super) active_head: Option<u32>,
}

pub(super) static UI_GPU_READY: AtomicBool = AtomicBool::new(false);
pub(super) static PRESENT_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static LAST_PRESENT_VLINE: AtomicU64 = AtomicU64::new(u64::MAX);
pub(super) static LAST_PRESENT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static VSYNC_DEFERRED_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static mut UI_GPU: Option<UiGpuState> = None;
// Lazily allocated 4-byte-aligned reusable VRAM readback buffer (eliminates 16–66 MiB per-call allocs).
pub(super) static READBACK_BUF: SpinMutex<Vec<u32>> = SpinMutex::new(Vec::new());

#[inline]
pub fn is_ready() -> bool {
    UI_GPU_READY.load(Ordering::Acquire)
}

/// Returns `(width, height, stride_px, is_bgrx)` of the live UEFI GOP scanout surface.
pub fn gop_geometry() -> Option<(u32, u32, u32, bool)> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    Some((ui.width, ui.height, ui.stride_px, ui.is_bgrx))
}

/// Returns `(gpu_va, size_bytes)` of the transient per-frame scratch region sized by
/// [`VramLayout`] (`0 MiB` taken from the LLM model arena).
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
    (ui.scratch_va != 0 && ui.scratch_bytes > 0).then_some((
        ui.scratch_phys,
        ui.scratch_va,
        ui.scratch_bytes,
    ))
}

/// Returns `(phys_off, gpu_va, size_bytes)` for the persistent UI surface & swapchain pool
/// (strictly disjoint from `gop_scratch` and unaffected by `reset_gop_scratch()`).
#[allow(dead_code)]
pub fn ui_pool_phys_region() -> Option<(u64, u64, u64)> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    (ui.ui_pool_va != 0 && ui.ui_pool_bytes > 0).then_some((
        ui.ui_pool_phys,
        ui.ui_pool_va,
        ui.ui_pool_bytes,
    ))
}

/// Returns the active non-overlapping [`VramLayout`] computed at GPU attach.
pub fn active_vram_layout() -> Option<VramLayout> {
    if !is_ready() {
        return None;
    }
    let ui = unsafe { (*core::ptr::addr_of!(UI_GPU)).as_ref() }?;
    Some(ui.layout)
}
