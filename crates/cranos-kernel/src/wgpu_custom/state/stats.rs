use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use cranos_runtime::vr_livewin_gpucomp_hotpath::write_shader_stage_tag_into;

#[derive(Debug, Default)]
pub(in crate::wgpu_custom) struct Stats {
    pub(in crate::wgpu_custom) buffers: AtomicU64,
    pub(in crate::wgpu_custom) vram_buffers: AtomicU64,
    pub(in crate::wgpu_custom) textures: AtomicU64,
    pub(in crate::wgpu_custom) vram_textures: AtomicU64,
    pub(in crate::wgpu_custom) shaders: AtomicU64,
    pub(in crate::wgpu_custom) passthrough_shaders: AtomicU64,
    pub(in crate::wgpu_custom) passthrough_rejected: AtomicU64,
    pub(in crate::wgpu_custom) passthrough_words: AtomicU64,
    pub(in crate::wgpu_custom) cross_surface_denials: AtomicU64,
    pub(in crate::wgpu_custom) backdrop_readback_denied: AtomicU64,
    pub(in crate::wgpu_custom) backdrop_query_denied: AtomicU64,
    pub(in crate::wgpu_custom) gpu_quad_draws: AtomicU64,
    pub(in crate::wgpu_custom) compute_pipelines: AtomicU64,
    pub(in crate::wgpu_custom) render_pipelines: AtomicU64,
    pub(in crate::wgpu_custom) dma_copies: AtomicU64,
    pub(in crate::wgpu_custom) cpu_copies: AtomicU64,
    pub(in crate::wgpu_custom) compute_dispatches: AtomicU64,
    pub(in crate::wgpu_custom) render_passes: AtomicU64,
    pub(in crate::wgpu_custom) draws: AtomicU64,
    pub(in crate::wgpu_custom) submits: AtomicU64,
    pub(in crate::wgpu_custom) llm_yields: AtomicU64,
    pub(in crate::wgpu_custom) pack_hits: AtomicU64,
    pub(in crate::wgpu_custom) pack_misses: AtomicU64,
    pub(in crate::wgpu_custom) naga_shaders: AtomicU64,
}

pub(in crate::wgpu_custom) static GLOBAL_STATS: Stats = Stats {
    buffers: AtomicU64::new(0),
    vram_buffers: AtomicU64::new(0),
    textures: AtomicU64::new(0),
    vram_textures: AtomicU64::new(0),
    shaders: AtomicU64::new(0),
    passthrough_shaders: AtomicU64::new(0),
    passthrough_rejected: AtomicU64::new(0),
    passthrough_words: AtomicU64::new(0),
    cross_surface_denials: AtomicU64::new(0),
    backdrop_readback_denied: AtomicU64::new(0),
    backdrop_query_denied: AtomicU64::new(0),
    gpu_quad_draws: AtomicU64::new(0),
    compute_pipelines: AtomicU64::new(0),
    render_pipelines: AtomicU64::new(0),
    dma_copies: AtomicU64::new(0),
    cpu_copies: AtomicU64::new(0),
    compute_dispatches: AtomicU64::new(0),
    render_passes: AtomicU64::new(0),
    draws: AtomicU64::new(0),
    submits: AtomicU64::new(0),
    llm_yields: AtomicU64::new(0),
    pack_hits: AtomicU64::new(0),
    pack_misses: AtomicU64::new(0),
    naga_shaders: AtomicU64::new(0),
};

const MAX_PACK_MISS_LOG: usize = 24;
pub(super) static PACK_MISS_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
pub(in crate::wgpu_custom) static LAST_RENDER_ERR: Mutex<Option<String>> = Mutex::new(None);

pub(in crate::wgpu_custom) fn record_pack_miss(label: &str, wgsl_hash: u64, entry: &str) {
    GLOBAL_STATS.pack_misses.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut log) = PACK_MISS_LOG.lock()
        && log.len() < MAX_PACK_MISS_LOG
    {
        let mut tag = String::with_capacity(label.len() + entry.len() + 20);
        write_shader_stage_tag_into(&mut tag, label, entry, wgsl_hash);
        if !log.iter().any(|s| s == &tag) {
            log.push(tag);
        }
    }
}

pub(in crate::wgpu_custom) fn record_cross_surface_denial() {
    GLOBAL_STATS
        .cross_surface_denials
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("cross-surface shader access denied"));
    }
}

pub(in crate::wgpu_custom) fn record_backdrop_readback_denial() {
    GLOBAL_STATS
        .backdrop_readback_denied
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("scoped backdrop readback denied"));
    }
}

pub(in crate::wgpu_custom) fn record_backdrop_query_denial() {
    GLOBAL_STATS
        .backdrop_query_denied
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("scoped backdrop GPU queries denied"));
    }
}
