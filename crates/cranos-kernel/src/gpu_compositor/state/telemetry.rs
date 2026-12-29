use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::compositor::CompositorBackendKind;
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::p99_u64;

use super::globals::{GPU_VISIBLE_SEQ, SHADOW_SYNCED_SEQ, STATE, lock_state};

pub(in super::super) struct FrameTimingRing {
    pub(in super::super) samples: [u64; 128],
    pub(in super::super) cursor: usize,
    pub(in super::super) count: usize,
    pub(in super::super) total_us: u64,
    pub(in super::super) frames: u64,
    pub(in super::super) last_us: u64,
}

impl FrameTimingRing {
    pub(super) const fn new() -> Self {
        Self {
            samples: [0; 128],
            cursor: 0,
            count: 0,
            total_us: 0,
            frames: 0,
            last_us: 0,
        }
    }

    pub(in super::super) fn record(&mut self, us: u64) {
        self.samples[self.cursor] = us;
        self.cursor = (self.cursor + 1) % self.samples.len();
        if self.count < self.samples.len() {
            self.count += 1;
        }
        self.total_us = self.total_us.saturating_add(us);
        self.frames = self.frames.saturating_add(1);
        self.last_us = us;
    }

    pub(in super::super) fn avg_us(&self) -> u64 {
        self.total_us.checked_div(self.frames).unwrap_or(0)
    }

    pub(in super::super) fn p99_us(&self) -> u64 {
        p99_u64(&self.samples[..self.count])
    }
}

/// Records CPU reference compositor frame duration (microseconds) for paired telemetry,
/// marking `needs_full_gop_sync` so returning to GPU performs a clean full-screen present.
pub fn record_cpu_frame_us(us: u64) {
    let mut st = lock_state();
    st.active_backend = CompositorBackendKind::CpuReference;
    st.needs_full_gop_sync = true;
    st.cpu_needs_full_redraw = false;
    st.cpu_timing.record(us);
    let cur = GPU_VISIBLE_SEQ.load(Ordering::Acquire);
    SHADOW_SYNCED_SEQ.store(cur, Ordering::Release);
}

/// Records one painted desktop frame from the start of composition to the end of the present.
/// `cpu_timing` and `gpu_timing` cover only the composite step inside it.
pub fn record_ui_frame_us(us: u64) {
    STATE.lock().ui_timing.record(us);
}

pub(in super::super) static UI_COMPOSITIONS: AtomicU64 = AtomicU64::new(0);

pub fn count_ui_composition() {
    UI_COMPOSITIONS.fetch_add(1, Ordering::Relaxed);
}

pub(in super::super) static CPU_REDRAWN_PX: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static GPU_DAMAGED_PX: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static WGPU_GPU_COMPOSITES: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static WGPU_CPU_COMPOSITES: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static WGPU_LAYERS_COMPOSITED: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static WGPU_DAMAGED_PX: AtomicU64 = AtomicU64::new(0);
pub(in super::super) static WGPU_ZERO_DAMAGE_SKIPS: AtomicU64 = AtomicU64::new(0);

pub fn count_cpu_redrawn_px(pixels: u64) {
    CPU_REDRAWN_PX.fetch_add(pixels, Ordering::Relaxed);
}

/// Records one `CranposeWgpuHost` compositing pass (GPU vs CPU fallback) and its damaged area.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
#[cfg(feature = "wgpu-custom")]
pub fn record_wgpu_composite(used_gpu: bool, damaged_px: u64, layers_composited: u64) {
    if used_gpu {
        WGPU_GPU_COMPOSITES.fetch_add(1, Ordering::Relaxed);
        GPU_DAMAGED_PX.fetch_add(damaged_px, Ordering::Relaxed);
    } else {
        WGPU_CPU_COMPOSITES.fetch_add(1, Ordering::Relaxed);
        CPU_REDRAWN_PX.fetch_add(damaged_px, Ordering::Relaxed);
    }
    WGPU_LAYERS_COMPOSITED.fetch_add(layers_composited, Ordering::Relaxed);
    WGPU_DAMAGED_PX.fetch_add(damaged_px, Ordering::Relaxed);
}

/// Records one `CranposeWgpuHost` frame skipped with zero pending damage.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
#[cfg(feature = "wgpu-custom")]
pub fn record_wgpu_zero_damage_skip() {
    WGPU_ZERO_DAMAGE_SKIPS.fetch_add(1, Ordering::Relaxed);
}
