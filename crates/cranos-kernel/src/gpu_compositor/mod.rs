//! Daily-desktop zero-readback GPU compositor driven by [`cranos_runtime::compositor::CompositorScene`],
//! persistent free-list [`crate::vram_arbiter`] surfaces, and `sm_75` Turing compute kernels
//! (`ui_composite_rect`, `ui_frost_box_h`, `ui_frost_box_v_masked`).
//!
//! Architecture:
//! - Both `CpuReference` and `GpuTexturedQuad` backends execute the same scene & damage contract.
//! - Every window (and primary desktop background) retains its own VRAM texture inside
//!   `layout.ui_pool` (`0 MiB` LLM cost, disjoint from `gop_scratch`). Textures upload ONLY
//!   when `content_rev` changes; window moves, drags, raises, and sibling animations perform
//!   **zero uploads** and **zero Cranpose recompositions**.
//! - Presentation targets a 3-slot VRAM swapchain allocated atomically via
//!   `vram_arbiter::alloc_persistent_ui_bundle`. Allocation failures keep any active display
//!   mode intact and fall back cleanly to `CpuReference`.
//! - Capture readers (`/screen.bmp`, VNC, Cranshot, CranVR) acquire an opaque single-use
//!   `CaptureLease` pinning the live completed front slot immutable across concurrent flips,
//!   copying it once on demand into `fb.shadow` (cached by `visible_seq`). When capture is
//!   inactive, **zero PCIe readbacks** occur per frame.

mod capture;
mod present;
mod probe;
mod state;

pub use capture::{status_json, sync_front_to_shadow_if_needed};
pub use present::compose_and_present;
pub use probe::run_backdrop_isolation_probe;
pub use state::{
    DesktopLayerInput, GpuComposeOutcome, count_cpu_redrawn_px, count_ui_composition,
    has_pending_retry, inject_next_alloc_failure, is_gpu_active, needs_cpu_full_redraw,
    on_gpu_detach, prefers_gpu, record_cpu_frame_us, record_ui_frame_us, set_preferred_backend,
    take_cpu_full_redraw_needed,
};
#[cfg(feature = "wgpu-custom")]
pub use state::{record_wgpu_composite, record_wgpu_zero_damage_skip};
