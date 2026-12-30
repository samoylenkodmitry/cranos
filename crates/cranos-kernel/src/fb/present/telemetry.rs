use super::super::*;

/// Snapshot of live desktop framebuffer present telemetry.
#[derive(Clone, Copy)]
pub struct UiPresentStats {
    pub mode: &'static str,
    pub last_us: u64,
    pub avg_us: u64,
    pub gpu_blits: u64,
    pub cpu_blits: u64,
    pub total_bytes: u64,
}

#[inline]
pub fn has_avx2() -> bool {
    #[cfg(not(feature = "avx2"))]
    {
        false
    }
    #[cfg(feature = "avx2")]
    match UI_AVX2_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let ok = SimdCaps::detect().avx2;
            UI_AVX2_CACHE.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
            ok
        }
    }
}

pub fn ui_present_stats() -> UiPresentStats {
    let gpu = UI_GPU_BLITS.load(Ordering::Relaxed);
    let cpu = UI_CPU_BLITS.load(Ordering::Relaxed);
    let total_us = UI_TOTAL_US.load(Ordering::Relaxed);
    let mode = if crate::gpu_compositor::is_gpu_active() {
        "RTX 2070 GPU Compositor"
    } else if crate::nvgpu_ui::is_ready() {
        "RTX 2070 DMA"
    } else if has_avx2() {
        "AVX2 WC"
    } else {
        "Scalar WC"
    };
    UiPresentStats {
        mode,
        last_us: UI_LAST_US.load(Ordering::Relaxed),
        avg_us: fb_ui_present_avg_us(total_us, gpu, cpu),
        gpu_blits: gpu,
        cpu_blits: cpu,
        total_bytes: UI_TOTAL_BYTES.load(Ordering::Relaxed),
    }
}
