use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::gpu_audio_session_hotpath::{
    VramArbiterStatusView, write_vram_arbiter_status_json_into,
};
use cranos_runtime::vram_layout::{
    VramBudgetDetailView, append_vram_budget_detail_json_into, run_vram_budget_selftest,
    write_vram_budget_selftest_json_into,
};

use crate::nvgpu_exec;
use crate::nvgpu_ui;

use super::budget::{
    active_gpu_owner, current_ui_vram_budget, mode, opt_in_ui_pool_mib, startup_gpu_mode,
};
use super::pool::persistent_pool_stats;
use super::schedule::{chunk_deadline_us, compositor_active};
use super::state::{
    ACTIVE_KV_ALLOC_BYTES, ACTIVE_KV_MAX_SEQ, ACTIVE_KV_REMAINDER_BYTES, ACTIVE_KV_SHRUNK,
    ARENA_UI_USED_BYTES, CHUNK_YIELDS, CHUNKS_CLAMPED, CHUNKS_PLANNED, GOP_BUMP_OFF,
    LLM_COMPUTE_BUSY, LLM_MODEL_LOADED, MEASURED_US_PER_TOKEN, YIELDS_DURING_LLM,
};

fn live_backend(inference: Option<crate::llm_session::InferenceInfo>) -> (&'static str, bool) {
    if !LLM_MODEL_LOADED.load(Ordering::Acquire) {
        return ("none", false);
    }
    let backend = inference.map_or("cpu", |info| info.current().0);
    (backend, matches!(backend, "gpu" | "hybrid"))
}

/// Runs the kernel-side scanout budget, remainder KV-cache, and deadline-chunk dispatch selftest.
pub fn selftest_json() -> String {
    let report = run_vram_budget_selftest(current_ui_vram_budget(), chunk_deadline_us());
    let mut out = String::with_capacity(384);
    write_vram_budget_selftest_json_into(&mut out, &report);
    out
}

pub fn status_json(inference: Option<crate::llm_session::InferenceInfo>) -> String {
    let (gop_va, gop_bytes) = nvgpu_ui::gop_scratch_region().unwrap_or((0, 0));
    let gop_used = GOP_BUMP_OFF.load(Ordering::Acquire);
    let (ui_cap, ui_live, ui_retire, ui_free, ui_frags) = persistent_pool_stats();
    let layout = nvgpu_ui::active_vram_layout();
    let arena_used = ARENA_UI_USED_BYTES.load(Ordering::Acquire);
    let arena_free_mib = if nvgpu_exec::is_llm_compute_ready() {
        nvgpu_exec::with_compute(|st| Ok(st.vram_free_mib())).unwrap_or(0)
    } else {
        0
    };
    let (backend, gpu_attached) = live_backend(inference);
    let startup_policy = startup_gpu_mode().as_str();
    let gpu_owner = active_gpu_owner().as_str();
    let budget = current_ui_vram_budget();
    let deadline_us = chunk_deadline_us();
    let comp_active = compositor_active();
    let us_per_tok = MEASURED_US_PER_TOKEN.load(Ordering::Relaxed);
    let chunks_planned = CHUNKS_PLANNED.load(Ordering::Relaxed);
    let chunks_clamped = CHUNKS_CLAMPED.load(Ordering::Relaxed);
    let mut out = String::with_capacity(1024);
    write_vram_arbiter_status_json_into(
        &mut out,
        &VramArbiterStatusView {
            mode: mode().as_str(),
            llm_loaded: LLM_MODEL_LOADED.load(Ordering::Acquire),
            gpu_attached,
            backend,
            startup_policy,
            gpu_owner,
            llm_compute_busy: LLM_COMPUTE_BUSY.load(Ordering::Acquire),
            scanout_width: budget.scanout_width,
            scanout_height: budget.scanout_height,
            display_count: budget.display_count,
            ui_reserve_mib: budget.ui_reserve_mib(),
            model_budget_mib: budget.model_budget_mib(),
            kv_budget_mib: budget.kv_budget_mib(),
            chunk_deadline_us: deadline_us,
            compositor_active: comp_active,
            measured_us_per_token: us_per_tok,
            chunks_planned,
            chunks_clamped,
            gop_end_kib: layout.map_or(0, |l| l.gop_end >> 10),
            gop_scratch_va: gop_va,
            gop_scratch_kib: gop_bytes >> 10,
            gop_scratch_used_kib: gop_used >> 10,
            ui_pool_kib: ui_cap >> 10,
            ui_pool_live_kib: ui_live >> 10,
            ui_pool_pending_retire_kib: ui_retire >> 10,
            ui_pool_free_kib: ui_free >> 10,
            ui_pool_fragments: ui_frags,
            pt_vram_base_kib: layout.map_or(0, |l| l.pt_vram_base >> 10),
            arena_base_kib: layout.map_or(0, |l| l.vram_alloc_base >> 10),
            opt_in_ui_pool_mib: opt_in_ui_pool_mib(),
            arena_ui_used_kib: arena_used >> 10,
            arena_free_mib,
            yields_during_llm: YIELDS_DURING_LLM.load(Ordering::Acquire),
        },
    );
    append_vram_budget_detail_json_into(
        &mut out,
        &VramBudgetDetailView {
            ui_scanout_mib: budget.scanout_bytes >> 20,
            ui_scratch_mib: budget.scratch_bytes >> 20,
            ui_window_pool_mib: budget.window_pool_bytes >> 20,
            runtime_overhead_mib: budget.runtime_overhead_bytes >> 20,
            vulkan_slab_mib: budget.vulkan_slab_bytes(ui_free) >> 20,
            active_kv_max_seq: ACTIVE_KV_MAX_SEQ.load(Ordering::Acquire) as usize,
            active_kv_allocated_mib: ACTIVE_KV_ALLOC_BYTES.load(Ordering::Acquire) >> 20,
            active_kv_remainder_mib: ACTIVE_KV_REMAINDER_BYTES.load(Ordering::Acquire) >> 20,
            active_kv_shrunk: ACTIVE_KV_SHRUNK.load(Ordering::Acquire),
            chunk_yields: CHUNK_YIELDS.load(Ordering::Relaxed),
        },
    );
    out
}
