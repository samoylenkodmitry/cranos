mod backdrop;
mod globals;
mod scene;
mod telemetry;
mod textures;

pub(super) use globals::{
    CAPTURE_CACHE_HITS, CAPTURE_IN_FLIGHT, CAPTURE_READS, CAPTURE_SCRATCH, GPU_VISIBLE_SEQ,
    INJECT_ALLOC_FAIL, SHADOW_SYNCED_SEQ, STATE, lock_state,
};
pub use globals::{
    has_pending_retry, inject_next_alloc_failure, is_gpu_active, needs_cpu_full_redraw,
    on_gpu_detach, prefers_gpu, set_preferred_backend, take_cpu_full_redraw_needed,
};
pub(super) use scene::GpuCompositorState;
pub(super) use telemetry::{
    CPU_REDRAWN_PX, GPU_DAMAGED_PX, UI_COMPOSITIONS, WGPU_CPU_COMPOSITES, WGPU_DAMAGED_PX,
    WGPU_GPU_COMPOSITES, WGPU_LAYERS_COMPOSITED, WGPU_ZERO_DAMAGE_SKIPS,
};
pub use telemetry::{
    count_cpu_redrawn_px, count_ui_composition, record_cpu_frame_us, record_ui_frame_us,
};
#[cfg(feature = "wgpu-custom")]
pub use telemetry::{record_wgpu_composite, record_wgpu_zero_damage_skip};
pub use textures::{DesktopLayerInput, GpuComposeOutcome};
pub(super) use textures::{
    PreparedLayerBacking, RetainedWindowTexture, find_window_tex_idx, insert_window_tex_sorted,
    retire_window_tex_for,
};
