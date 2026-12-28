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

mod attach;
mod bench;
mod present;
mod shaders;
mod state;
mod vsync;

pub use attach::{attach, detach};
pub use bench::run_ui_bench;
#[cfg_attr(
    not(all(feature = "desktop-demo", feature = "wgpu-custom")),
    allow(unused_imports)
)]
pub use present::present_vram_to_gop_paced;
pub use present::{PresentStats, present_vram_rect, present_vram_subrect, try_present_rect};
pub use shaders::{
    apply_glass_blur_rect, composite_vram_rect, frost_vram_rect, render_aurora_frame,
};
pub use state::{
    GPU_DMA_MIN_BYTES, active_vram_layout, gop_geometry, gop_scratch_region, is_ready,
};
pub(crate) use vsync::probe_turing_head_on_bar0;
pub use vsync::{raster_head_pos, vsync_status_json};
