use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};
use crate::wgpu_custom::shader_pack::clear_pack_cache;

static PASS_SCRATCH: Mutex<Option<UiVramSlice>> = Mutex::new(None);
static SLM_AREA: Mutex<Option<(UiVramSlice, u32, u64)>> = Mutex::new(None);
pub(in crate::wgpu_custom) static GR_FAULTED: AtomicBool = AtomicBool::new(false);

/// Resets the latched `0xC597` channel-fault guard after GPU re-initialization.
pub fn reset_gr_fault() {
    GR_FAULTED.store(false, Ordering::Release);
    clear_pack_cache();
    if let Ok(mut scratch) = PASS_SCRATCH.lock() {
        *scratch = None;
    }
    if let Ok(mut slm) = SLM_AREA.lock() {
        *slm = None;
    }
}

pub(in crate::wgpu_custom) fn acquire_pass_scratch() -> Option<UiVramSlice> {
    let mut guard = PASS_SCRATCH.lock().ok()?;
    if guard.is_none() {
        // 2 KiB TIC + 2 KiB TSC + 12 KiB SSBO snapshots (24 * 512 B) + 4 KiB zero substitute page.
        if let Ok(slice) = vram_arbiter::alloc_ui_vram(20 * 1024, 256) {
            let _ =
                nvgpu_exec::with_compute(|st| st.zero_vram_range(slice.gpu_va + 16 * 1024, 4096));
            *guard = Some(slice);
        }
    }
    *guard
}

pub(in crate::wgpu_custom) fn acquire_slm_area(
    max_slm_per_lane: u32,
) -> Result<(u64, u64, u32, u64), String> {
    // Mesa NVK `nvk_device.c` Turing 3D alignment rules (32 lanes/warp, 64 warps/TPC, up to 24 TPCs).
    let bytes_per_warp = ((max_slm_per_lane as u64)
        .saturating_mul(32)
        .saturating_add(1024))
    .div_ceil(0x200)
        * 0x200;
    let bytes_per_warp_u32 =
        u32::try_from(bytes_per_warp).map_err(|_| String::from("3D SLM per-warp overflow"))?;
    let mut guard = SLM_AREA
        .lock()
        .map_err(|_| String::from("SLM_AREA lock poisoned"))?;
    if let Some((slice, cur_bpw, cur_bpt)) = *guard
        && cur_bpw >= bytes_per_warp_u32
    {
        return Ok((slice.gpu_va, slice.size, cur_bpw, cur_bpt));
    }
    let bytes_per_tpc = bytes_per_warp.saturating_mul(64).div_ceil(0x8000) * 0x8000;
    let total = bytes_per_tpc.saturating_mul(24).div_ceil(0x20_0000) * 0x20_0000;
    let slice = vram_arbiter::alloc_ui_vram_unzeroed(total, 0x20_0000)?;
    *guard = Some((slice, bytes_per_warp_u32, bytes_per_tpc));
    Ok((slice.gpu_va, slice.size, bytes_per_warp_u32, bytes_per_tpc))
}
