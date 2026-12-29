use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::vram_align_alloc_request;
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::write_vram_llm_cap_err_into;

use crate::nvgpu_exec;

use super::budget::{mode, opt_in_ui_pool_mib};
use super::pool::alloc_persistent_ui;
use super::state::{ARENA_UI_USED_BYTES, UiVramSlice, VramPoolMode};

/// Allocates aligned long-lived UI GPU VRAM honoring `VramPoolMode`:
/// 1. Prefers the persistent free-list `ui_pool` when available (`0 MiB` LLM cost, survives
///    `reset_gop_scratch()`).
/// 2. Falls back to the main GDDR6 arena only in `DesktopOnly` mode or inside `opt_in_ui_pool_mib`.
///
/// Transient `gop_scratch` is strictly reserved for per-frame GPU scratch (`nvgpu_ui` frost
/// H-pass and compositor work areas) and is NEVER handed out to long-lived allocations.
#[allow(dead_code)]
pub fn alloc_ui_vram(size: u64, align: u64) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, 0, true)
}

/// Allocates aligned unzeroed pitch UI GPU VRAM (used for lazily grown 3D shader local memory).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn alloc_ui_vram_unzeroed(size: u64, align: u64) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, 0, false)
}

/// Allocates aligned UI GPU VRAM mapped with Turing `NV_MMU_VER2_PTE_KIND` (`0` = pitch,
/// `0x06` = `GENERIC_MEMORY` for `ZF32` block-linear targets).
#[allow(dead_code)]
pub fn alloc_ui_vram_kind(size: u64, align: u64, kind: u8) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, kind, true)
}

fn alloc_ui_vram_inner(size: u64, align: u64, kind: u8, zero: bool) -> Result<UiVramSlice, String> {
    let (sz, align) = vram_align_alloc_request(size, align, kind)
        .ok_or_else(|| String::from("invalid UI VRAM allocation size or alignment"))?;

    // 1. Prefer the persistent free-list UI surface pool (disjoint from transient `gop_scratch`).
    if let Ok(slice) = alloc_persistent_ui(sz, align, kind, zero, 0) {
        return Ok(slice);
    }

    // 2. Never hand out transient `gop_scratch` to long-lived allocations (frost & work scratch
    //    overwrite `[gop_scratch_base .. gop_scratch_end)` on every frosted frame).
    //    Native arena UI allocations require bare-metal native GSP ownership.
    if !nvgpu_exec::is_compute_ready() {
        return Err(String::from(
            "native bare-metal GPU required for UI VRAM arena allocation",
        ));
    }
    if mode() == VramPoolMode::LlmLoaded {
        let cap = (opt_in_ui_pool_mib() as u64) << 20;
        let used = ARENA_UI_USED_BYTES.load(Ordering::Acquire);
        if used.saturating_add(sz) > cap {
            let mut msg = String::with_capacity(112);
            write_vram_llm_cap_err_into(&mut msg, sz >> 10, cap >> 20);
            return Err(msg);
        }
    }

    let (gpu_va, _) = nvgpu_exec::with_compute(|st| {
        let use_dma_zero = zero && st.is_copy_idle();
        let pair = if kind != 0 {
            if use_dma_zero {
                st.alloc_vram_kind_unzeroed_mapped(sz, align, kind)?
            } else {
                st.alloc_vram_kind_mapped(sz, align, kind)?
            }
        } else if zero && !use_dma_zero {
            st.alloc_vram_zeroed_mapped(sz, align)?
        } else {
            st.alloc_vram_mapped(sz, align)?
        };
        st.flush_tlb();
        if use_dma_zero {
            st.zero_vram_range(pair.0, sz as usize)?;
        }
        Ok(pair)
    })?;
    ARENA_UI_USED_BYTES.fetch_add(sz, Ordering::AcqRel);
    Ok(UiVramSlice {
        gpu_va,
        size: sz,
        from_gop_reserve: false,
        pool_alloc_id: 0,
        pool_gen: 0,
    })
}
