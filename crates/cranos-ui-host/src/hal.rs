//! Hardware Abstraction Layer (`CranosHal`) separating CranOS UI hosting, compositing, and
//! swapchain pacing from bare-metal framebuffer, GPU, and timer implementations.

use cranos_runtime::compositor::PixelRect as RuntimePixelRect;
use cranos_runtime::focus_contract::HostWindowId;

/// One visible desktop layer handed to a GPU compositor through [`CranosHal`].
#[derive(Clone, Copy, Debug)]
pub struct SurfaceLayerInput<'a> {
    /// Stable host window identifier for VRAM texture retention and focus tracking.
    pub host_id: HostWindowId,
    /// Stable compositor node identifier for the layer.
    pub node_id: u64,
    /// Destination X coordinate in physical screen pixels.
    pub dst_x: i32,
    /// Destination Y coordinate in physical screen pixels.
    pub dst_y: i32,
    /// Layer pixel width.
    pub width: u32,
    /// Layer pixel height.
    pub height: u32,
    /// Monotonic content revision bumped only when RGBA pixels change.
    pub content_rev: u64,
    /// Whether this layer is currently visible.
    pub visible: bool,
    /// Whether the layer requires premultiplied alpha blending.
    pub translucent: bool,
    /// Uniform layer opacity (`0..=255`).
    pub opacity: u8,
    /// Optional backdrop blur radius in pixels (`0` disables blur).
    pub backdrop_blur_radius: u8,
    /// Tightly packed RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba: &'a [u8],
}

/// Result of attempting one GPU-backed desktop composition pass through [`CranosHal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPresentOutcome {
    /// GPU compositor rendered and presented (or deferred with `skipped_busy` retaining damage).
    Presented {
        /// `true` when presentation deferred because the GPU queue or display flip was busy.
        skipped_busy: bool,
    },
    /// No pending damage required a GPU pass.
    Idle,
    /// GPU unavailable, busy with compute, or cleanly declined; caller should run CPU compositing.
    UseCpuFallback,
}

/// Platform Hardware Abstraction Layer consumed by `cranos-ui-host` compositors and presentation
/// loops.
///
/// Bare-metal `crates/cranos-kernel` implements this trait over `fb::Framebuffer`, `gpu_compositor`,
/// `nvgpu_ui`, and `cpu::now_nanos`; host integration tests implement it over in-memory mock
/// framebuffers and deterministic clocks.
pub trait CranosHal {
    /// Returns the monotonic platform timestamp in nanoseconds.
    fn now_nanos(&self) -> u64;

    /// Composites a sub-rectangle from a tightly packed RGBA8 surface into the shadow framebuffer.
    #[allow(clippy::too_many_arguments)]
    fn composite_rgba_rect(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        width: u32,
        height: u32,
        src_x: u32,
        src_y: u32,
        src_stride_px: u32,
        rgba: &[u8],
        blend: bool,
    );

    /// Darkens one horizontal span of shadow pixels using per-pixel coverage weights and row alpha.
    fn darken_shadow_row(&mut self, x: u32, y: u32, coverage: &[u8], strength: u32);

    /// Alpha-fills an axis-aligned rectangle in the shadow framebuffer.
    #[allow(clippy::too_many_arguments)]
    fn fill_shadow_rect_alpha(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        r: u8,
        g: u8,
        b: u8,
        a: u8,
    );

    /// Renders clipped ASCII/UTF-8 decoration text directly into the shadow framebuffer.
    #[allow(clippy::too_many_arguments)]
    fn draw_shadow_text(
        &mut self,
        x: i32,
        y: i32,
        clip_x0: i32,
        clip_y0: i32,
        clip_x1: i32,
        clip_y1: i32,
        text: &str,
        r: u8,
        g: u8,
        b: u8,
    );

    /// Flushes a damaged rectangle from the shadow framebuffer to visible display memory.
    fn flush_shadow_rect(&mut self, x: u32, y: u32, width: u32, height: u32);

    /// Hides the software cursor overlay before mutating visible or shadow display pixels.
    fn hide_cursor(&mut self);

    /// Draws the software cursor overlay at `(x, y)` after shadow flush.
    fn draw_cursor(&mut self, x: u32, y: u32);

    /// Draws the cursor directly onto display scanout after a GPU swapchain present.
    fn draw_cursor_direct(&mut self, x: u32, y: u32, restore_shadow: bool);

    /// Returns whether a live hardware/software pointer cursor is currently active.
    fn is_live_cursor_active(&self) -> bool;

    /// Returns the current live pointer cursor coordinates in physical pixels.
    fn live_cursor_pos(&self) -> (u32, u32);

    /// Returns whether the hardware GPU UI compositor is initialized and ready.
    fn gpu_is_ready(&self) -> bool {
        false
    }

    /// Returns whether a previous GPU present deferred and requested a retry on the next tick.
    fn gpu_has_pending_retry(&self) -> bool {
        false
    }

    /// Returns whether the compositor currently prefers GPU presentation over CPU fallback.
    fn gpu_prefers_gpu(&self) -> bool {
        false
    }

    /// Returns whether switching back from GPU to CPU presentation requires a full redraw.
    fn gpu_needs_cpu_full_redraw(&self) -> bool {
        false
    }

    /// Atomically clears and returns the pending CPU full-redraw flag.
    fn gpu_take_cpu_full_redraw_needed(&mut self) -> bool {
        false
    }

    /// Attempts to composite and present the primary surface and stacked window layers on the GPU.
    #[allow(clippy::too_many_arguments)]
    fn gpu_compose_and_present(
        &mut self,
        _width_px: u32,
        _height_px: u32,
        _primary_rgba: &[u8],
        _primary_rev: u64,
        _layers: &[SurfaceLayerInput<'_>],
        _focused_host_id: Option<HostWindowId>,
        _force_full: bool,
        _pace_vsync: bool,
    ) -> GpuPresentOutcome {
        GpuPresentOutcome::UseCpuFallback
    }

    /// Records the pixel area redrawn by one CPU compositing pass.
    fn count_cpu_redrawn_px(&mut self, _pixels: u64) {}

    /// Records total end-to-end UI frame duration in microseconds.
    fn record_ui_frame_us(&mut self, _us: u64) {}

    /// Records CPU compositing + flush duration in microseconds.
    fn record_cpu_frame_us(&mut self, _us: u64) {}
}

/// Per-host compositing diagnostics for `wgpu`-backed multi-window UI hosts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WgpuCompositeStats {
    /// Number of composite passes executed on the hardware GPU.
    pub gpu_composites: u64,
    /// Number of composite passes executed on the CPU/software `wgpu` seam.
    pub cpu_composites: u64,
    /// Total textured-quad draw calls submitted across composite passes.
    pub gpu_quad_draws: u64,
    /// Total CPU fallback blits executed.
    pub cpu_fallback_blits: u64,
    /// Total layers skipped because they did not intersect the frame damage rect.
    pub damage_culled_layers: u64,
    /// Total layers composited into swapchain targets.
    pub layers_composited: u64,
    /// Cumulative damaged pixel area composited.
    pub damaged_px: u64,
    /// Frames skipped without rendering or submission because damage was empty.
    pub zero_damage_skips: u64,
    /// Last damaged rectangle composited, if any.
    pub last_damage: Option<RuntimePixelRect>,
}

impl WgpuCompositeStats {
    /// Records a single zero-damage frame skip.
    #[inline]
    pub fn record_zero_damage_skip(&mut self) {
        self.zero_damage_skips = self.zero_damage_skips.saturating_add(1);
    }

    /// Records one completed multi-layer composite pass.
    #[inline]
    pub fn record_composite_pass(
        &mut self,
        gpu_active: bool,
        drawn: u64,
        culled_layers: u64,
        layers_composited: u64,
        damaged_px: u64,
        damage: RuntimePixelRect,
    ) {
        if gpu_active {
            self.gpu_composites = self.gpu_composites.saturating_add(1);
        } else {
            self.cpu_composites = self.cpu_composites.saturating_add(1);
        }
        self.gpu_quad_draws = self.gpu_quad_draws.saturating_add(drawn);
        self.damage_culled_layers = self.damage_culled_layers.saturating_add(culled_layers);
        self.layers_composited = self.layers_composited.saturating_add(layers_composited);
        self.damaged_px = self.damaged_px.saturating_add(damaged_px);
        self.last_damage = Some(damage);
    }
}

/// Pure swapchain presentation pacing state for a `wgpu` UI host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapchainFramePacer {
    /// Whether a previously rendered backbuffer still awaits a completed display flip.
    pub pending_flip: bool,
    /// Whether the hardware GPU was active on the last rendered frame.
    pub last_gpu_active: bool,
}

impl SwapchainFramePacer {
    /// Creates a new pacer seeded with the initial hardware GPU readiness flag.
    #[inline]
    pub const fn new(gpu_active: bool) -> Self {
        Self {
            pending_flip: false,
            last_gpu_active: gpu_active,
        }
    }

    /// Detects runtime GPU attach/detach transitions, updating `last_gpu_active` and returning
    /// `true` when offscreen targets must be re-allocated.
    #[inline]
    pub fn detect_gpu_transition(&mut self, gpu_active: bool) -> bool {
        if gpu_active != self.last_gpu_active {
            self.last_gpu_active = gpu_active;
            true
        } else {
            false
        }
    }

    /// Updates `pending_flip` after a paced flip attempt (`Ok(Some(skipped_busy))`, `Ok(None)`,
    /// or `Err(())`) and returns whether a new frame became visible on screen.
    #[inline]
    pub fn apply_flip_outcome(&mut self, outcome: Result<Option<bool>, ()>) -> bool {
        match outcome {
            Ok(Some(skipped_busy)) => {
                self.pending_flip = skipped_busy;
                !skipped_busy
            }
            Ok(None) => {
                self.pending_flip = false;
                false
            }
            Err(()) => {
                self.pending_flip = true;
                false
            }
        }
    }
}
