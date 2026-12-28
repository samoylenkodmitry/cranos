// Telemetry counters, global scratch/SLM/pool storage, and status JSON for `wgpu::custom`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use crate::nvgpu_exec;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::ByteBufferPool;
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    WgpuCustomStatusSnapshot, write_shader_stage_tag_into, write_wgpu_custom_status_json_into,
};
use cranos_runtime::wgpu_batch::PassBatchScratch;

use super::encoder::{PassCmd, RecordedOp};
use super::shader_pack::{clear_pack_cache, expected_compiler_id, with_shader_registry};

#[derive(Debug, Default)]
pub(super) struct Stats {
    pub(super) buffers: AtomicU64,
    pub(super) vram_buffers: AtomicU64,
    pub(super) textures: AtomicU64,
    pub(super) vram_textures: AtomicU64,
    pub(super) shaders: AtomicU64,
    pub(super) passthrough_shaders: AtomicU64,
    pub(super) passthrough_rejected: AtomicU64,
    pub(super) passthrough_words: AtomicU64,
    pub(super) cross_surface_denials: AtomicU64,
    pub(super) backdrop_readback_denied: AtomicU64,
    pub(super) backdrop_query_denied: AtomicU64,
    pub(super) gpu_quad_draws: AtomicU64,
    pub(super) compute_pipelines: AtomicU64,
    pub(super) render_pipelines: AtomicU64,
    pub(super) dma_copies: AtomicU64,
    pub(super) cpu_copies: AtomicU64,
    pub(super) compute_dispatches: AtomicU64,
    pub(super) render_passes: AtomicU64,
    pub(super) draws: AtomicU64,
    pub(super) submits: AtomicU64,
    pub(super) llm_yields: AtomicU64,
    pub(super) pack_hits: AtomicU64,
    pub(super) pack_misses: AtomicU64,
    pub(super) naga_shaders: AtomicU64,
}

pub(super) static GLOBAL_STATS: Stats = Stats {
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
pub(super) static PASS_SCRATCH: Mutex<Option<UiVramSlice>> = Mutex::new(None);
pub(super) static SLM_AREA: Mutex<Option<(UiVramSlice, u32, u64)>> = Mutex::new(None);
pub(super) static LAST_RENDER_ERR: Mutex<Option<String>> = Mutex::new(None);
pub(super) static GR_FAULTED: AtomicBool = AtomicBool::new(false);

/// Resets the latched `0xC597` channel-fault guard after GPU re-initialization.
pub fn reset_gr_fault() {
    GR_FAULTED.store(false, Ordering::Release);
    clear_pack_cache();
    if let Ok(mut scratch) = PASS_SCRATCH.lock() {
        *scratch = None;
    }
    if let Ok(mut slm) = SLM_AREA.lock() {
        *slm = None;
    }
}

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

pub(super) fn record_pack_miss(label: &str, wgsl_hash: u64, entry: &str) {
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

pub(super) fn record_cross_surface_denial() {
    GLOBAL_STATS
        .cross_surface_denials
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("cross-surface shader access denied"));
    }
}

pub(super) fn record_backdrop_readback_denial() {
    GLOBAL_STATS
        .backdrop_readback_denied
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("scoped backdrop readback denied"));
    }
}

pub(super) fn record_backdrop_query_denial() {
    GLOBAL_STATS
        .backdrop_query_denied
        .fetch_add(1, Ordering::Relaxed);
    if let Ok(mut slot) = LAST_RENDER_ERR.lock()
        && slot.is_none()
    {
        *slot = Some(String::from("scoped backdrop GPU queries denied"));
    }
}

pub(super) fn acquire_pass_scratch() -> Option<UiVramSlice> {
    let mut guard = PASS_SCRATCH.lock().ok()?;
    if guard.is_none() {
        // 2 KiB TIC + 2 KiB TSC + 12 KiB SSBO snapshots (24 * 512 B) + 4 KiB zero substitute page.
        if let Ok(slice) = vram_arbiter::alloc_ui_vram(20 * 1024, 256) {
            let _ =
                nvgpu_exec::with_compute(|st| st.zero_vram_range(slice.gpu_va + 16 * 1024, 4096));
            *guard = Some(slice);
        }
    }
    *guard
}

pub(super) fn acquire_slm_area(max_slm_per_lane: u32) -> Result<(u64, u64, u32, u64), String> {
    // Mesa NVK `nvk_device.c` Turing 3D alignment rules (32 lanes/warp, 64 warps/TPC, up to 24 TPCs).
    let bytes_per_warp = ((max_slm_per_lane as u64)
        .saturating_mul(32)
        .saturating_add(1024))
    .div_ceil(0x200)
        * 0x200;
    let bytes_per_warp_u32 =
        u32::try_from(bytes_per_warp).map_err(|_| String::from("3D SLM per-warp overflow"))?;
    let mut guard = SLM_AREA
        .lock()
        .map_err(|_| String::from("SLM_AREA lock poisoned"))?;
    if let Some((slice, cur_bpw, cur_bpt)) = *guard
        && cur_bpw >= bytes_per_warp_u32
    {
        return Ok((slice.gpu_va, slice.size, cur_bpw, cur_bpt));
    }
    let bytes_per_tpc = bytes_per_warp.saturating_mul(64).div_ceil(0x8000) * 0x8000;
    let total = bytes_per_tpc.saturating_mul(24).div_ceil(0x20_0000) * 0x20_0000;
    let slice = vram_arbiter::alloc_ui_vram_unzeroed(total, 0x20_0000)?;
    *guard = Some((slice, bytes_per_warp_u32, bytes_per_tpc));
    Ok((slice.gpu_va, slice.size, bytes_per_warp_u32, bytes_per_tpc))
}

pub(super) fn block_ready<F: core::future::Future>(fut: F) -> F::Output {
    use core::task::{Context, Poll, Waker};
    let mut cx = Context::from_waker(Waker::noop());
    let mut fut = core::pin::pin!(fut);
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(v) => v,
        Poll::Pending => panic!("CranosInstance futures resolve immediately"),
    }
}
const MAX_POOLED_CMD_VECS: usize = 8;
const MAX_POOLED_CMD_CAP: usize = 4096;
const MAX_POOLED_OPS_CAP: usize = 256;
static CMD_VEC_POOL: Mutex<Vec<Vec<PassCmd>>> = Mutex::new(Vec::new());
static OPS_VEC_POOL: Mutex<Vec<Vec<RecordedOp>>> = Mutex::new(Vec::new());
static PB_VEC_POOL: Mutex<Vec<Vec<u32>>> = Mutex::new(Vec::new());
static BATCH_SCRATCH_POOL: Mutex<Vec<PassBatchScratch>> = Mutex::new(Vec::new());

pub(super) fn take_ops_vec() -> Vec<RecordedOp> {
    OPS_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(8))
}

pub(super) fn recycle_ops_vec(mut ops: Vec<RecordedOp>) {
    if ops.capacity() > MAX_POOLED_OPS_CAP {
        return;
    }
    ops.clear();
    if let Ok(mut pool) = OPS_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(ops);
    }
}

pub(super) fn take_batch_scratch() -> PassBatchScratch {
    BATCH_SCRATCH_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_default()
}

pub(super) fn recycle_batch_scratch(mut scratch: PassBatchScratch) {
    if !scratch.should_retain() {
        return;
    }
    scratch.clear_for_recycle();
    if let Ok(mut pool) = BATCH_SCRATCH_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(scratch);
    }
}

pub(super) fn take_cmd_vec() -> Vec<PassCmd> {
    CMD_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(64))
}

pub(super) fn recycle_cmd_vec(mut cmds: Vec<PassCmd>) {
    if cmds.capacity() > MAX_POOLED_CMD_CAP {
        return;
    }
    cmds.clear();
    if let Ok(mut pool) = CMD_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(cmds);
    }
}

static BYTE_SCRATCH_POOL: Mutex<ByteBufferPool<6, 16_777_216>> = Mutex::new(ByteBufferPool::new());

pub(super) fn take_byte_scratch(len: usize, zero: bool) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }
    if let Ok(mut pool) = BYTE_SCRATCH_POOL.lock() {
        return pool.take(len, zero);
    }
    vec![0u8; len]
}

pub(super) fn recycle_byte_scratch(buf: Vec<u8>) {
    if buf.capacity() == 0 {
        return;
    }
    if let Ok(mut pool) = BYTE_SCRATCH_POOL.lock() {
        pool.put(buf);
    }
}

pub(super) fn take_pb_vec() -> Vec<u32> {
    PB_VEC_POOL
        .lock()
        .ok()
        .and_then(|mut pool| pool.pop())
        .unwrap_or_else(|| Vec::with_capacity(2048))
}

pub(super) fn recycle_pb_vec(mut pb: Vec<u32>) {
    if pb.capacity() > 32_768 {
        return;
    }
    pb.clear();
    if let Ok(mut pool) = PB_VEC_POOL.lock()
        && pool.len() < MAX_POOLED_CMD_VECS
    {
        pool.push(pb);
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
