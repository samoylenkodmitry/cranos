//! Bare-metal VRAM arbitration and `0xC5C0` decode-batch scheduling between CranOS UI
//! targets (`nvgpu_ui` glass blur, persistent compositor surfaces, `wgpu::custom` textures)
//! and the GDDR6 compute/LLM arena.
//!
//! Layout guarantees (computed once via [`cranos_runtime::vram_layout::VramLayout`]):
//! - `[0 .. gop_end)`                UEFI GOP scanout (1080p / 1440p / 4K / non-zero offset)
//! - `[gop_scratch_base .. end)`     Transient per-frame scratch (reset by `reset_gop_scratch()`)
//! - `[ui_pool_base .. end)`         Persistent coalescing free-list [`UiVramPool`] for swapchain
//!   targets & retained window textures (NEVER cleared by
//!   `reset_gop_scratch()`, fence + capture-pin deferred release)
//! - `[pt_vram_base .. end)`         GPU MMU page tables (32 MiB)
//! - `[vram_alloc_base .. limit)`    Main GDDR6 compute / LLM arena
//! - **Decode scheduling**: `can_submit_ui_gpu()` yields immediately whenever an LLM decode
//!   batch holds `LLM_COMPUTE_BUSY` or the copy engine (`0xC5B5`) is active.

mod alloc_ui;
mod budget;
mod pool;
mod schedule;
mod state;
mod status;

pub use alloc_ui::alloc_ui_vram;
#[cfg(feature = "wgpu-custom")]
pub use alloc_ui::{alloc_ui_vram_kind, alloc_ui_vram_unzeroed};
pub use budget::{
    current_ui_vram_budget, live_scanout_geometry, mode, set_active_kv_plan, set_llm_loaded,
    set_opt_in_ui_pool_mib, set_startup_gpu_mode, vulkan_slab_bytes,
};
pub use pool::{
    alloc_persistent_ui, alloc_persistent_ui_bundle_fixed, clamp_aborted_ui_fence,
    free_persistent_ui_slice, init_persistent_ui_pool, persistent_pool_stats,
    reclaim_persistent_ui, reset_gop_scratch, reset_persistent_ui_pool, retire_persistent_ui,
};
pub use schedule::{
    can_submit_ui_gpu, chunk_deadline_us, compositor_active, cooperative_chunk_yield,
    gpu_step_budget_ns, measured_ms_per_token, plan_inference_chunk,
    plan_inference_chunk_for_model, record_inference_chunk, set_chunk_deadline_us,
    set_llm_compute_busy,
};
pub use state::{UiVramSlice, VramPoolMode};
pub use status::{selftest_json, status_json};
