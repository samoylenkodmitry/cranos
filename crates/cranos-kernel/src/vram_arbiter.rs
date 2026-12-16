//! Bare-metal VRAM arbitration and `0xC5C0` decode-batch scheduling between CranOS UI
//! targets (`nvgpu_ui` glass blur, `wgpu::custom` textures/buffers) and the LLM arena.
//!
//! - **LLM-loaded mode** (`llm_loaded == true`): UI allocations stay inside the free upper
//!   slice of `GOP_VRAM_RESERVE` (`~8.09 MiB` on `1920x1080`, **`0 MiB` LLM slot loss**),
//!   plus an optional user-configured `ui_pool_mib` cap (`0..=64 MiB`) when explicitly set.
//! - **Desktop-only mode** (`llm_loaded == false`): UI and 3D applications can allocate
//!   freely from the `7,952 MiB` GDDR6 arena.
//! - **Decode scheduling**: `try_enter_ui_gpu()` yields immediately whenever an LLM decode
//!   batch holds `LLM_COMPUTE_BUSY` or the copy engine (`0xC5B5`) is active, preventing
//!   deadlocks and frame-loop stalls during token streaming.

use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::nvgpu_exec;
use crate::nvgpu_ui;

const MAX_OPT_IN_UI_POOL_MIB: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramPoolMode {
    /// LLM active in `[48 MiB .. 8,000 MiB)`: UI fits in the free `GOP_VRAM_RESERVE` slice
    /// (`0 MiB` LLM cost) unless `opt_in_ui_pool_mib > 0`.
    LlmLoaded,
    /// No LLM loaded: full GDDR6 arena available for offscreen/atlas/3D surfaces.
    DesktopOnly,
}

impl VramPoolMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlmLoaded => "llm_loaded",
            Self::DesktopOnly => "desktop_only",
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct UiVramSlice {
    pub gpu_va: u64,
    pub size: u64,
    pub from_gop_reserve: bool,
}

static LLM_MODEL_LOADED: AtomicBool = AtomicBool::new(false);
static LLM_GPU_ATTACHED: AtomicBool = AtomicBool::new(false);
static LLM_COMPUTE_BUSY: AtomicBool = AtomicBool::new(false);
static OPT_IN_UI_POOL_MIB: AtomicU32 = AtomicU32::new(0);
static GOP_BUMP_OFF: AtomicU64 = AtomicU64::new(0);
static ARENA_UI_USED_BYTES: AtomicU64 = AtomicU64::new(0);
static YIELDS_DURING_LLM: AtomicU64 = AtomicU64::new(0);

pub fn set_llm_loaded(loaded: bool) {
    set_llm_loaded_with_backend(loaded, loaded);
}

pub fn set_llm_loaded_with_backend(loaded: bool, gpu_attached: bool) {
    LLM_MODEL_LOADED.store(loaded, Ordering::Release);
    LLM_GPU_ATTACHED.store(loaded && gpu_attached, Ordering::Release);
    if !loaded {
        ARENA_UI_USED_BYTES.store(0, Ordering::Release);
    }
}

pub fn llm_backend_str() -> &'static str {
    if !LLM_MODEL_LOADED.load(Ordering::Acquire) {
        "none"
    } else if LLM_GPU_ATTACHED.load(Ordering::Acquire) {
        "gpu"
    } else {
        "cpu"
    }
}

#[allow(dead_code)]
pub fn set_llm_compute_busy(busy: bool) {
    LLM_COMPUTE_BUSY.store(busy, Ordering::Release);
}

/// Configures optional extra UI pool (`0..=64 MiB`) subtracted from the LLM arena when a
/// model is loaded. Default is `0` (`0 MiB` LLM slot loss; uses `GOP_VRAM_RESERVE` only).
pub fn set_opt_in_ui_pool_mib(mib: u32) -> u32 {
    let clamped = mib.min(MAX_OPT_IN_UI_POOL_MIB);
    OPT_IN_UI_POOL_MIB.store(clamped, Ordering::Release);
    clamped
}

pub fn opt_in_ui_pool_mib() -> u32 {
    OPT_IN_UI_POOL_MIB.load(Ordering::Acquire)
}

pub fn mode() -> VramPoolMode {
    if LLM_MODEL_LOADED.load(Ordering::Acquire) {
        VramPoolMode::LlmLoaded
    } else {
        VramPoolMode::DesktopOnly
    }
}

/// Resets the GOP reserve scratch bump allocator (safe when no transient UI pass is active).
#[allow(dead_code)]
pub fn reset_gop_scratch() {
    GOP_BUMP_OFF.store(0, Ordering::Release);
}

/// Returns `true` when `0xC5C0` / `0xC5B5` are idle between LLM decode batches.
#[allow(dead_code)]
pub fn can_submit_ui_gpu() -> bool {
    if LLM_COMPUTE_BUSY.load(Ordering::Acquire) {
        YIELDS_DURING_LLM.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    if !nvgpu_exec::is_compute_ready() {
        return false;
    }
    let idle = nvgpu_exec::with_compute(|st| Ok(st.is_copy_idle())).unwrap_or(false);
    if !idle {
        YIELDS_DURING_LLM.fetch_add(1, Ordering::Relaxed);
    }
    idle
}

/// Allocates aligned UI GPU VRAM honoring `VramPoolMode`:
/// 1. Prefers the free upper slice of `GOP_VRAM_RESERVE` (`0 MiB` LLM cost).
/// 2. Falls back to the main GDDR6 arena only in `DesktopOnly` mode or inside `opt_in_ui_pool_mib`.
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
/// `0x06` = `GENERIC_MEMORY` for `ZF32` block-linear targets), staying inside `GOP_VRAM_RESERVE`
/// first (`0 MiB` LLM cost).
#[allow(dead_code)]
pub fn alloc_ui_vram_kind(size: u64, align: u64, kind: u8) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, kind, true)
}

fn alloc_ui_vram_inner(size: u64, align: u64, kind: u8, zero: bool) -> Result<UiVramSlice, String> {
    let min_align = if kind != 0 { 0x1000 } else { 256 };
    let align = align.max(min_align).next_power_of_two();
    let sz = (size.max(min_align) + align - 1) & !(align - 1);

    if let Some((base_phys, base_va, total_bytes)) = nvgpu_ui::gop_scratch_phys_region() {
        let cur = GOP_BUMP_OFF.load(Ordering::Acquire);
        let aligned = (cur + align - 1) & !(align - 1);
        if aligned.saturating_add(sz) <= total_bytes {
            let gpu_va = if kind == 0 {
                base_va + aligned
            } else {
                nvgpu_exec::with_compute(|st| {
                    let va = st.map_vram_fixed_kind(base_phys + aligned, sz, kind)?;
                    st.flush_tlb();
                    Ok(va)
                })?
            };
            GOP_BUMP_OFF.store(aligned + sz, Ordering::Release);
            return Ok(UiVramSlice {
                gpu_va,
                size: sz,
                from_gop_reserve: true,
            });
        }
    }

    if mode() == VramPoolMode::LlmLoaded {
        let cap = (opt_in_ui_pool_mib() as u64) << 20;
        let used = ARENA_UI_USED_BYTES.load(Ordering::Acquire);
        if used.saturating_add(sz) > cap {
            return Err(format!(
                "UI VRAM request {} KiB exceeds GOP reserve and opt-in pool ({} MiB) while LLM is loaded",
                sz >> 10,
                cap >> 20
            ));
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
    })
}

pub fn status_json() -> String {
    let (gop_va, gop_bytes) = nvgpu_ui::gop_scratch_region().unwrap_or((0, 0));
    let gop_used = GOP_BUMP_OFF.load(Ordering::Acquire);
    let arena_used = ARENA_UI_USED_BYTES.load(Ordering::Acquire);
    let arena_free_mib = if nvgpu_exec::is_compute_ready() {
        nvgpu_exec::with_compute(|st| Ok(st.vram_free_mib())).unwrap_or(0)
    } else {
        0
    };
    format!(
        "{{\"mode\":\"{}\",\"llm_loaded\":{},\"gpu_attached\":{},\"backend\":\"{}\",\"llm_compute_busy\":{},\"gop_scratch_va\":\"{:#x}\",\"gop_scratch_kib\":{},\"gop_scratch_used_kib\":{},\"opt_in_ui_pool_mib\":{},\"arena_ui_used_kib\":{},\"arena_free_mib\":{},\"yields_during_llm\":{}}}\n",
        mode().as_str(),
        LLM_MODEL_LOADED.load(Ordering::Acquire),
        LLM_GPU_ATTACHED.load(Ordering::Acquire),
        llm_backend_str(),
        LLM_COMPUTE_BUSY.load(Ordering::Acquire),
        gop_va,
        gop_bytes >> 10,
        gop_used >> 10,
        opt_in_ui_pool_mib(),
        arena_used >> 10,
        arena_free_mib,
        YIELDS_DURING_LLM.load(Ordering::Acquire),
    )
}
