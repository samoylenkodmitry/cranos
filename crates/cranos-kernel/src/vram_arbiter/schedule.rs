use core::sync::atomic::Ordering;

use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    vram_clamp_chunk_deadline_us, vram_compositor_is_recent, vram_ewma_us_per_token,
    vram_gpu_step_budget_ns,
};
use cranos_runtime::vram_layout::{
    ACTIVE_COMPOSITOR_DEADLINE_US, InferenceChunkBudget, plan_first_prompt_chunk,
};

use crate::cpu;
use crate::fb;
use crate::gpu_bridge;
use crate::nvgpu_exec;

use super::state::{
    CHUNK_DEADLINE_US, CHUNK_YIELDS, CHUNKS_CLAMPED, CHUNKS_PLANNED, COMPOSITOR_ACTIVE_HOLD_NS,
    LAST_UI_ACTIVITY_NS, LLM_COMPUTE_BUSY, MAX_CHUNK_DEADLINE_US, MEASURED_US_PER_TOKEN,
    MIN_CHUNK_DEADLINE_US, YIELDS_DURING_LLM,
};

/// Returns `true` when Venus windows, the native UI compositor, or pending input indicate active
/// interactive UI frames that must be protected by bounded GPU inference chunks.
pub fn compositor_active() -> bool {
    let now = cpu::now_nanos();
    let venus_recent = vram_compositor_is_recent(
        now,
        gpu_bridge::last_venus_present_ns(),
        COMPOSITOR_ACTIVE_HOLD_NS,
    );
    let native_ui_recent = vram_compositor_is_recent(
        now,
        LAST_UI_ACTIVITY_NS.load(Ordering::Relaxed),
        COMPOSITOR_ACTIVE_HOLD_NS,
    );
    venus_recent || native_ui_recent || crate::input::has_pending()
}

/// Returns the active interactive GPU inference chunk deadline in microseconds (default 8,000 us).
pub fn chunk_deadline_us() -> u64 {
    CHUNK_DEADLINE_US.load(Ordering::Acquire)
}

/// Updates the interactive GPU inference chunk deadline in microseconds (`0` resets to 8,000 us).
pub fn set_chunk_deadline_us(us: u64) -> u64 {
    let clamped = vram_clamp_chunk_deadline_us(
        us,
        ACTIVE_COMPOSITOR_DEADLINE_US,
        MIN_CHUNK_DEADLINE_US,
        MAX_CHUNK_DEADLINE_US,
    );
    CHUNK_DEADLINE_US.store(clamped, Ordering::Release);
    clamped
}

/// Returns the exponentially smoothed measured GPU inference latency per token in milliseconds
/// (`0.0` until the first chunk completes).
pub fn measured_ms_per_token() -> f32 {
    (MEASURED_US_PER_TOKEN.load(Ordering::Relaxed) as f32) / 1000.0
}

/// Updates the smoothed per-token GPU inference latency from a completed chunk.
pub fn record_inference_chunk(tokens: usize, elapsed_us: u64) {
    let prev = MEASURED_US_PER_TOKEN.load(Ordering::Relaxed);
    if let Some(next) = vram_ewma_us_per_token(prev, tokens, elapsed_us) {
        MEASURED_US_PER_TOKEN.store(next, Ordering::Release);
    }
}

/// Returns the maximum uninterrupted Core 0 GPU batch-step budget in nanoseconds (`<= 8 ms`
/// while the compositor is active, `<= 12 ms` when idle) so desktop `/desktop/pause` stays fluid.
pub fn gpu_step_budget_ns() -> u64 {
    vram_gpu_step_budget_ns(chunk_deadline_us())
}

/// Plans bounded prefill/inference tokens for one uninterrupted GPU dispatch chunk.
pub fn plan_inference_chunk(max_batch_tokens: usize) -> InferenceChunkBudget {
    plan_inference_chunk_for_model(max_batch_tokens, false)
}

/// Plans bounded prefill/inference tokens for one uninterrupted GPU dispatch chunk, capping the
/// first unmeasured chunk on hybrid GPU+CPU MoE models so cold expert cache misses stay smooth.
pub fn plan_inference_chunk_for_model(
    max_batch_tokens: usize,
    is_hybrid_moe: bool,
) -> InferenceChunkBudget {
    let plan = plan_first_prompt_chunk(
        chunk_deadline_us(),
        measured_ms_per_token(),
        max_batch_tokens,
        compositor_active(),
        is_hybrid_moe,
    );
    if plan.chunk_tokens > 0 {
        CHUNKS_PLANNED.fetch_add(1, Ordering::Relaxed);
        if plan.clamped_for_compositor {
            CHUNKS_CLAMPED.fetch_add(1, Ordering::Relaxed);
        }
    }
    plan
}

/// Yields cleanly at a GPU inference chunk boundary so Core 0 services USB/PS2 input, live cursor,
/// audio, thermal/power sampling (`power::tick`), network, and shared GPU-service Venus frames.
/// Must be called strictly outside `nvgpu_exec::with_compute`.
pub fn cooperative_chunk_yield(shared_card: bool) {
    CHUNK_YIELDS.fetch_add(1, Ordering::Relaxed);
    let was_busy = LLM_COMPUTE_BUSY.swap(false, Ordering::AcqRel);
    fb::pump_live_mid_inference();
    if shared_card {
        crate::tools::tick_gpu_service_once();
    }
    if was_busy {
        LLM_COMPUTE_BUSY.store(true, Ordering::Release);
    }
}

#[allow(dead_code)]
pub fn set_llm_compute_busy(busy: bool) {
    LLM_COMPUTE_BUSY.store(busy, Ordering::Release);
}

/// Returns `true` when `0xC5C0` / `0xC5B5` are idle between LLM decode batches.
#[allow(dead_code)]
pub fn can_submit_ui_gpu() -> bool {
    LAST_UI_ACTIVITY_NS.store(cpu::now_nanos(), Ordering::Relaxed);
    if LLM_COMPUTE_BUSY.load(Ordering::Acquire) {
        YIELDS_DURING_LLM.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    if !nvgpu_exec::is_compute_ready() {
        return false;
    }
    let idle = nvgpu_exec::with_compute(|st| Ok(st.is_copy_idle())).unwrap_or(false);
    if !idle {
        YIELDS_DURING_LLM.fetch_add(1, Ordering::Relaxed);
    }
    idle
}
