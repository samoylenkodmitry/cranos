use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    WgpuCustomStatusSnapshot, write_wgpu_custom_status_json_into,
};

use crate::wgpu_custom::shader_pack::{expected_compiler_id, with_shader_registry};

use super::stats::{GLOBAL_STATS, LAST_RENDER_ERR, PACK_MISS_LOG};

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn shader_pack_telemetry() -> (u64, u64, u64, Vec<String>) {
    let misses = PACK_MISS_LOG.lock().map(|g| g.clone()).unwrap_or_default();
    (
        GLOBAL_STATS.pack_hits.load(Ordering::Relaxed),
        GLOBAL_STATS.pack_misses.load(Ordering::Relaxed),
        GLOBAL_STATS.naga_shaders.load(Ordering::Relaxed),
        misses,
    )
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn clear_pack_miss_log() {
    if let Ok(mut g) = PACK_MISS_LOG.lock() {
        g.clear();
    }
}

#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn stats_counters() -> (u64, u64, u64, u64, String) {
    let err = LAST_RENDER_ERR
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_default();
    (
        GLOBAL_STATS.shaders.load(Ordering::Relaxed),
        GLOBAL_STATS.render_pipelines.load(Ordering::Relaxed),
        GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
        GLOBAL_STATS.draws.load(Ordering::Relaxed),
        err,
    )
}

/// Clears the last recorded `0xC597` render pass submission error.
#[cfg_attr(not(feature = "desktop-demo"), allow(dead_code))]
pub fn clear_last_render_err() {
    if let Ok(mut g) = LAST_RENDER_ERR.lock() {
        *g = None;
    }
}

pub fn status_json() -> String {
    let ((pack_count, pack_entries), handle_count, expected_compiler) =
        with_shader_registry(|reg| {
            (
                reg.pack_stats(),
                reg.handle_count(),
                reg.expected_compiler_id(),
            )
        })
        .unwrap_or(((0, 0), 0, expected_compiler_id()));
    let mut out = String::with_capacity(512);
    write_wgpu_custom_status_json_into(
        &mut out,
        &WgpuCustomStatusSnapshot {
            buffers: GLOBAL_STATS.buffers.load(Ordering::Relaxed),
            vram_buffers: GLOBAL_STATS.vram_buffers.load(Ordering::Relaxed),
            textures: GLOBAL_STATS.textures.load(Ordering::Relaxed),
            vram_textures: GLOBAL_STATS.vram_textures.load(Ordering::Relaxed),
            shaders: GLOBAL_STATS.shaders.load(Ordering::Relaxed),
            naga_shaders: GLOBAL_STATS.naga_shaders.load(Ordering::Relaxed),
            passthrough_shaders: GLOBAL_STATS.passthrough_shaders.load(Ordering::Relaxed),
            passthrough_words: GLOBAL_STATS.passthrough_words.load(Ordering::Relaxed),
            pack_count,
            pack_entries,
            pack_hits: GLOBAL_STATS.pack_hits.load(Ordering::Relaxed),
            pack_misses: GLOBAL_STATS.pack_misses.load(Ordering::Relaxed),
            shader_handles: handle_count,
            expected_compiler_id: expected_compiler,
            dma_copies: GLOBAL_STATS.dma_copies.load(Ordering::Relaxed),
            cpu_copies: GLOBAL_STATS.cpu_copies.load(Ordering::Relaxed),
            compute_dispatches: GLOBAL_STATS.compute_dispatches.load(Ordering::Relaxed),
            render_passes: GLOBAL_STATS.render_passes.load(Ordering::Relaxed),
            draws: GLOBAL_STATS.draws.load(Ordering::Relaxed),
            submits: GLOBAL_STATS.submits.load(Ordering::Relaxed),
            llm_yields: GLOBAL_STATS.llm_yields.load(Ordering::Relaxed),
        },
    );
    out
}
