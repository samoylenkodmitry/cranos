use core::sync::atomic::Ordering;

use cranos_runtime::gpu_startup_policy::GpuStartupMode;
use cranos_runtime::vram_layout::{KvCachePlan, UiVramBudget, responsive_ui_vram_budget};

use crate::fb;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::nvgpu;
use crate::nvgpu_exec;
use crate::nvgpu_ui;

use super::pool::persistent_pool_stats;
use super::state::{
    ACTIVE_KV_ALLOC_BYTES, ACTIVE_KV_MAX_SEQ, ACTIVE_KV_REMAINDER_BYTES, ACTIVE_KV_SHRUNK,
    ARENA_UI_USED_BYTES, LLM_MODEL_LOADED, MAX_OPT_IN_UI_POOL_MIB, MEASURED_US_PER_TOKEN,
    OPT_IN_UI_POOL_MIB, STARTUP_GPU_MODE, VramPoolMode,
};

/// Returns live `(scanout_width, scanout_height, display_count)` from `fb`, `nvgpu_ui`, and
/// `gpu_bridge` DRM display inventory (defaulting to `1920x1080`, `1` display if headless).
pub fn live_scanout_geometry() -> (u32, u32, u32) {
    let (w, h) = if let Some(info) = fb::live_fb_info()
        && info.width > 0
        && info.height > 0
    {
        (info.width, info.height)
    } else if let Some((gw, gh, _, _)) = nvgpu_ui::gop_geometry()
        && gw > 0
        && gh > 0
    {
        (gw, gh)
    } else {
        (1920, 1080)
    };
    let display_count = gpu_bridge::display_outputs_snapshot()
        .map(|inv| {
            inv.items
                .iter()
                .filter(|c| c.connected == Some(true) || c.current.is_some())
                .count() as u32
        })
        .unwrap_or(1)
        .max(1);
    (w, h, display_count)
}

/// Computes the live resolution- and display-scaled UI VRAM budget alongside remaining model and
/// KV-cache budgets from current hardware geometry and active Venus clients.
pub fn current_ui_vram_budget() -> UiVramBudget {
    let (w, h, display_count) = live_scanout_geometry();
    let total_vram_bytes = if nvgpu_exec::is_llm_compute_ready() {
        nvgpu_exec::with_compute(|st| Ok(st.vram_total_mib() << 20))
            .ok()
            .filter(|&b| b > 0)
            .unwrap_or(nvgpu::DEFAULT_VRAM_TOTAL_BYTES)
    } else if let Some(layout) = nvgpu_ui::active_vram_layout() {
        layout.vram_alloc_limit
    } else {
        nvgpu::DEFAULT_VRAM_TOTAL_BYTES
    };
    let active_venus = gpu_bridge::active_venus_client_count();
    responsive_ui_vram_budget(total_vram_bytes, w, h, display_count, active_venus)
}

/// Records the active GPU LLM's remainder-sized KV-cache plan (cleared on model unload).
pub fn set_active_kv_plan(plan: Option<KvCachePlan>) {
    match plan {
        Some(p) => {
            ACTIVE_KV_MAX_SEQ.store(p.effective_max_seq as u64, Ordering::Release);
            ACTIVE_KV_ALLOC_BYTES.store(p.kv_bytes, Ordering::Release);
            ACTIVE_KV_REMAINDER_BYTES.store(p.remainder_bytes, Ordering::Release);
            ACTIVE_KV_SHRUNK.store(p.shrunk_from_requested, Ordering::Release);
        }
        None => {
            ACTIVE_KV_MAX_SEQ.store(0, Ordering::Release);
            ACTIVE_KV_ALLOC_BYTES.store(0, Ordering::Release);
            ACTIVE_KV_REMAINDER_BYTES.store(0, Ordering::Release);
            ACTIVE_KV_SHRUNK.store(false, Ordering::Release);
        }
    }
}

/// Computes the dynamic Vulkan UI slab size from the live scanout-sized responsive UI VRAM pool.
pub fn vulkan_slab_bytes() -> u64 {
    let budget = current_ui_vram_budget();
    let (_, _, _, free_bytes, _) = persistent_pool_stats();
    budget.vulkan_slab_bytes(free_bytes)
}

/// Records the deterministic capability-based GPU startup policy resolved for this boot.
pub fn set_startup_gpu_mode(mode: GpuStartupMode) {
    STARTUP_GPU_MODE.store(mode.to_u8(), Ordering::Release);
}

pub(super) fn startup_gpu_mode() -> GpuStartupMode {
    GpuStartupMode::from_u8(STARTUP_GPU_MODE.load(Ordering::Acquire))
}

pub(super) fn active_gpu_owner() -> GpuStartupMode {
    if nvgpu_exec::is_shared_compute_ready()
        || matches!(
            gpu_bridge::desktop_status(),
            GpuStatus::Starting | GpuStatus::Venus(_) | GpuStatus::Stopping
        )
    {
        GpuStartupMode::SharedGpuService
    } else if nvgpu_exec::is_compute_ready() || nvgpu::is_ready() {
        GpuStartupMode::NativeGsp
    } else {
        GpuStartupMode::None
    }
}

pub fn set_llm_loaded(loaded: bool) {
    let prev = LLM_MODEL_LOADED.swap(loaded, Ordering::AcqRel);
    if !loaded {
        ARENA_UI_USED_BYTES.store(0, Ordering::Release);
        MEASURED_US_PER_TOKEN.store(0, Ordering::Release);
        set_active_kv_plan(None);
    } else if !prev {
        MEASURED_US_PER_TOKEN.store(0, Ordering::Release);
    }
}

/// Configures optional extra UI pool (`0..=64 MiB`) subtracted from the LLM arena when a
/// model is loaded. Default is `0` (`0 MiB` LLM slot loss; uses fixed UI layout regions only).
pub fn set_opt_in_ui_pool_mib(mib: u32) -> u32 {
    let clamped = mib.min(MAX_OPT_IN_UI_POOL_MIB);
    OPT_IN_UI_POOL_MIB.store(clamped, Ordering::Release);
    clamped
}

pub(super) fn opt_in_ui_pool_mib() -> u32 {
    OPT_IN_UI_POOL_MIB.load(Ordering::Acquire)
}

pub fn mode() -> VramPoolMode {
    if LLM_MODEL_LOADED.load(Ordering::Acquire) {
        VramPoolMode::LlmLoaded
    } else {
        VramPoolMode::DesktopOnly
    }
}
