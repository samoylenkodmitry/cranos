//! Bare-metal VRAM arbitration and `0xC5C0` decode-batch scheduling between CranOS UI
//! targets (`nvgpu_ui` glass blur, persistent compositor surfaces, `wgpu::custom` textures)
//! and the GDDR6 compute/LLM arena.
//!
//! Layout guarantees (computed once via [`cranos_runtime::vram_layout::VramLayout`]):
//! - `[0 .. gop_end)`                UEFI GOP scanout (1080p / 1440p / 4K / non-zero offset)
//! - `[gop_scratch_base .. end)`     Transient per-frame scratch (reset by `reset_gop_scratch()`)
//! - `[ui_pool_base .. end)`         Persistent coalescing free-list [`UiVramPool`] for swapchain
//!   targets & retained window textures (NEVER cleared by
//!   `reset_gop_scratch()`, fence + capture-pin deferred release)
//! - `[pt_vram_base .. end)`         GPU MMU page tables (32 MiB)
//! - `[vram_alloc_base .. limit)`    Main GDDR6 compute / LLM arena
//! - **Decode scheduling**: `can_submit_ui_gpu()` yields immediately whenever an LLM decode
//!   batch holds `LLM_COMPUTE_BUSY` or the copy engine (`0xC5B5`) is active.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

use crate::cpu;
use crate::fb;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::nvgpu;
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::sync::SpinMutex;
use cranos_runtime::gpu_audio_session_hotpath::{
    VramArbiterStatusView, write_vram_arbiter_status_json_into,
};
use cranos_runtime::gpu_startup_policy::GpuStartupMode;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    vram_align_alloc_request, vram_clamp_chunk_deadline_us, vram_compositor_is_recent,
    vram_ewma_us_per_token, vram_gpu_step_budget_ns,
};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    write_vram_bundle_alloc_err_into, write_vram_llm_cap_err_into,
    write_vram_persistent_alloc_err_into,
};
use cranos_runtime::vram_layout::{
    ACTIVE_COMPOSITOR_DEADLINE_US, InferenceChunkBudget, KvCachePlan, UiVramBudget, UiVramPool,
    VramAllocHandle, VramAllocation, VramBudgetDetailView, append_vram_budget_detail_json_into,
    plan_first_prompt_chunk, responsive_ui_vram_budget, run_vram_budget_selftest,
    write_vram_budget_selftest_json_into,
};

const MAX_OPT_IN_UI_POOL_MIB: u32 = 64;
const COMPOSITOR_ACTIVE_HOLD_NS: u64 = 250_000_000;
const MIN_CHUNK_DEADLINE_US: u64 = 1_000;
const MAX_CHUNK_DEADLINE_US: u64 = 64_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramPoolMode {
    /// LLM active in `[vram_alloc_base .. vram_alloc_limit)`: UI fits inside its dedicated
    /// fixed `gop_scratch` + `ui_pool` reservation (`0 MiB` LLM cost) unless `opt_in_ui_pool_mib > 0`.
    LlmLoaded,
    /// No LLM loaded: full GDDR6 arena available for offscreen/atlas/3D surfaces.
    DesktopOnly,
}

impl VramPoolMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LlmLoaded => "llm_loaded",
            Self::DesktopOnly => "desktop_only",
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct UiVramSlice {
    pub gpu_va: u64,
    pub size: u64,
    pub from_gop_reserve: bool,
    /// Non-zero allocation ID when owned by the persistent free-list [`UiVramPool`].
    pub pool_alloc_id: u64,
    /// Generation of the [`UiVramPool`] instance that issued `pool_alloc_id` (protects
    /// against late destructors freeing a freshly reattached pool's allocation).
    pub pool_gen: u64,
}

struct PersistentPoolState {
    base_phys: u64,
    base_va: u64,
    pool: UiVramPool,
}

static PERSISTENT_POOL: SpinMutex<Option<PersistentPoolState>> = SpinMutex::new(None);
static LLM_MODEL_LOADED: AtomicBool = AtomicBool::new(false);
static LLM_COMPUTE_BUSY: AtomicBool = AtomicBool::new(false);
static OPT_IN_UI_POOL_MIB: AtomicU32 = AtomicU32::new(0);
static GOP_BUMP_OFF: AtomicU64 = AtomicU64::new(0);
static ARENA_UI_USED_BYTES: AtomicU64 = AtomicU64::new(0);
static YIELDS_DURING_LLM: AtomicU64 = AtomicU64::new(0);
static STARTUP_GPU_MODE: AtomicU8 = AtomicU8::new(GpuStartupMode::None.to_u8());
static LAST_UI_ACTIVITY_NS: AtomicU64 = AtomicU64::new(0);
static CHUNK_DEADLINE_US: AtomicU64 = AtomicU64::new(ACTIVE_COMPOSITOR_DEADLINE_US);
static MEASURED_US_PER_TOKEN: AtomicU64 = AtomicU64::new(0);
static CHUNKS_PLANNED: AtomicU64 = AtomicU64::new(0);
static CHUNKS_CLAMPED: AtomicU64 = AtomicU64::new(0);
static CHUNK_YIELDS: AtomicU64 = AtomicU64::new(0);
static ACTIVE_KV_MAX_SEQ: AtomicU64 = AtomicU64::new(0);
static ACTIVE_KV_ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static ACTIVE_KV_REMAINDER_BYTES: AtomicU64 = AtomicU64::new(0);
static ACTIVE_KV_SHRUNK: AtomicBool = AtomicBool::new(false);

/// Returns live `(scanout_width, scanout_height, display_count)` from `fb`, `nvgpu_ui`, and
/// `gpu_bridge` DRM display inventory (defaulting to `1920x1080`, `1` display if headless).
pub fn live_scanout_geometry() -> (u32, u32, u32) {
    let (w, h) = if let Some(info) = fb::live_fb_info()
        && info.width > 0
        && info.height > 0
    {
        (info.width, info.height)
    } else if let Some((gw, gh, _, _)) = nvgpu_ui::gop_geometry()
        && gw > 0
        && gh > 0
    {
        (gw, gh)
    } else {
        (1920, 1080)
    };
    let display_count = gpu_bridge::display_outputs_snapshot()
        .map(|inv| {
            inv.items
                .iter()
                .filter(|c| c.connected == Some(true) || c.current.is_some())
                .count() as u32
        })
        .unwrap_or(1)
        .max(1);
    (w, h, display_count)
}

/// Computes the live resolution- and display-scaled UI VRAM budget alongside remaining model and
/// KV-cache budgets from current hardware geometry and active Venus clients.
pub fn current_ui_vram_budget() -> UiVramBudget {
    let (w, h, display_count) = live_scanout_geometry();
    let total_vram_bytes = if nvgpu_exec::is_llm_compute_ready() {
        nvgpu_exec::with_compute(|st| Ok(st.vram_total_mib() << 20))
            .ok()
            .filter(|&b| b > 0)
            .unwrap_or(nvgpu::DEFAULT_VRAM_TOTAL_BYTES)
    } else if let Some(layout) = nvgpu_ui::active_vram_layout() {
        layout.vram_alloc_limit
    } else {
        nvgpu::DEFAULT_VRAM_TOTAL_BYTES
    };
    let active_venus = gpu_bridge::active_venus_client_count();
    responsive_ui_vram_budget(total_vram_bytes, w, h, display_count, active_venus)
}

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

/// Records the active GPU LLM's remainder-sized KV-cache plan (cleared on model unload).
pub fn set_active_kv_plan(plan: Option<KvCachePlan>) {
    match plan {
        Some(p) => {
            ACTIVE_KV_MAX_SEQ.store(p.effective_max_seq as u64, Ordering::Release);
            ACTIVE_KV_ALLOC_BYTES.store(p.kv_bytes, Ordering::Release);
            ACTIVE_KV_REMAINDER_BYTES.store(p.remainder_bytes, Ordering::Release);
            ACTIVE_KV_SHRUNK.store(p.shrunk_from_requested, Ordering::Release);
        }
        None => {
            ACTIVE_KV_MAX_SEQ.store(0, Ordering::Release);
            ACTIVE_KV_ALLOC_BYTES.store(0, Ordering::Release);
            ACTIVE_KV_REMAINDER_BYTES.store(0, Ordering::Release);
            ACTIVE_KV_SHRUNK.store(false, Ordering::Release);
        }
    }
}

/// Computes the dynamic Vulkan UI slab size from the live scanout-sized responsive UI VRAM pool.
pub fn vulkan_slab_bytes() -> u64 {
    let budget = current_ui_vram_budget();
    let (_, _, _, free_bytes, _) = persistent_pool_stats();
    budget.vulkan_slab_bytes(free_bytes)
}

/// Runs the kernel-side scanout budget, remainder KV-cache, and deadline-chunk dispatch selftest.
pub fn selftest_json() -> String {
    let report = run_vram_budget_selftest(current_ui_vram_budget(), chunk_deadline_us());
    let mut out = String::with_capacity(384);
    write_vram_budget_selftest_json_into(&mut out, &report);
    out
}

/// Records the deterministic capability-based GPU startup policy resolved for this boot.
pub fn set_startup_gpu_mode(mode: GpuStartupMode) {
    STARTUP_GPU_MODE.store(mode.to_u8(), Ordering::Release);
}

/// Returns the deterministic capability-based GPU startup policy resolved for this boot.
pub fn startup_gpu_mode() -> GpuStartupMode {
    GpuStartupMode::from_u8(STARTUP_GPU_MODE.load(Ordering::Acquire))
}

/// Returns the live physical GPU owner (`SharedGpuService`, `NativeGsp`, or `None`).
pub fn active_gpu_owner() -> GpuStartupMode {
    if nvgpu_exec::is_shared_compute_ready()
        || matches!(
            gpu_bridge::desktop_status(),
            GpuStatus::Starting | GpuStatus::Venus(_) | GpuStatus::Stopping
        )
    {
        GpuStartupMode::SharedGpuService
    } else if nvgpu_exec::is_compute_ready() || nvgpu::is_ready() {
        GpuStartupMode::NativeGsp
    } else {
        GpuStartupMode::None
    }
}

/// Initializes the persistent coalescing free-list [`UiVramPool`] over `[base_phys .. base_phys + capacity)`.
pub fn init_persistent_ui_pool(base_phys: u64, base_va: u64, capacity: u64) {
    let mut g = PERSISTENT_POOL.lock();
    if base_va != 0 && capacity > 0 {
        *g = Some(PersistentPoolState {
            base_phys,
            base_va,
            pool: UiVramPool::new(base_phys, capacity),
        });
    } else {
        *g = None;
    }
}

/// Tears down the persistent UI surface pool on GPU detach.
pub fn reset_persistent_ui_pool() {
    *PERSISTENT_POOL.lock() = None;
}

pub fn set_llm_loaded(loaded: bool) {
    let prev = LLM_MODEL_LOADED.swap(loaded, Ordering::AcqRel);
    if !loaded {
        ARENA_UI_USED_BYTES.store(0, Ordering::Release);
        MEASURED_US_PER_TOKEN.store(0, Ordering::Release);
        set_active_kv_plan(None);
    } else if !prev {
        MEASURED_US_PER_TOKEN.store(0, Ordering::Release);
    }
}

pub fn live_backend(inference: Option<crate::llm_session::InferenceInfo>) -> (&'static str, bool) {
    if !LLM_MODEL_LOADED.load(Ordering::Acquire) {
        return ("none", false);
    }
    let backend = inference.map_or("cpu", |info| info.current().0);
    (backend, matches!(backend, "gpu" | "hybrid"))
}

#[allow(dead_code)]
pub fn set_llm_compute_busy(busy: bool) {
    LLM_COMPUTE_BUSY.store(busy, Ordering::Release);
}

/// Configures optional extra UI pool (`0..=64 MiB`) subtracted from the LLM arena when a
/// model is loaded. Default is `0` (`0 MiB` LLM slot loss; uses fixed UI layout regions only).
pub fn set_opt_in_ui_pool_mib(mib: u32) -> u32 {
    let clamped = mib.min(MAX_OPT_IN_UI_POOL_MIB);
    OPT_IN_UI_POOL_MIB.store(clamped, Ordering::Release);
    clamped
}

pub fn opt_in_ui_pool_mib() -> u32 {
    OPT_IN_UI_POOL_MIB.load(Ordering::Acquire)
}

pub fn mode() -> VramPoolMode {
    if LLM_MODEL_LOADED.load(Ordering::Acquire) {
        VramPoolMode::LlmLoaded
    } else {
        VramPoolMode::DesktopOnly
    }
}

/// Resets ONLY the transient GOP scratch bump allocator (`[gop_scratch_base .. gop_scratch_end)`).
/// Persistent window textures & swapchain buffers in [`PERSISTENT_POOL`] are never touched.
#[allow(dead_code)]
pub fn reset_gop_scratch() {
    GOP_BUMP_OFF.store(0, Ordering::Release);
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

fn map_persistent_alloc(
    base_phys: u64,
    base_va: u64,
    alloc: VramAllocation,
    kind: u8,
    zero: bool,
) -> Result<UiVramSlice, String> {
    let gpu_va = if kind == 0 {
        base_va + (alloc.phys_offset - base_phys)
    } else {
        nvgpu_exec::with_compute(|st| {
            let va = st.map_vram_fixed_kind(alloc.phys_offset, alloc.size, kind)?;
            st.flush_tlb();
            Ok(va)
        })?
    };
    if zero && nvgpu_exec::is_compute_ready() {
        let _ = nvgpu_exec::with_compute(|st| {
            if st.is_copy_idle() {
                st.zero_vram_range(gpu_va, alloc.size as usize)?;
            }
            Ok(())
        });
    }
    Ok(UiVramSlice {
        gpu_va,
        size: alloc.size,
        from_gop_reserve: true,
        pool_alloc_id: alloc.id,
        pool_gen: alloc.pool_gen,
    })
}

/// Allocates a persistent free-list slice inside `layout.ui_pool` (strictly disjoint from
/// transient `gop_scratch`, never cleared by `reset_gop_scratch()`).
/// Atomic on failure: leaves all live allocations intact.
pub fn alloc_persistent_ui(
    size: u64,
    align: u64,
    kind: u8,
    zero: bool,
    backing_gen: u64,
) -> Result<UiVramSlice, String> {
    let (base_phys, base_va, alloc) = {
        let mut g = PERSISTENT_POOL.lock();
        let st = g
            .as_mut()
            .ok_or_else(|| String::from("persistent UI VRAM pool not initialized"))?;
        let alloc = st.pool.alloc(size, align, backing_gen).map_err(|e| {
            let mut msg = String::with_capacity(64);
            write_vram_persistent_alloc_err_into(&mut msg, size, e);
            msg
        })?;
        (st.base_phys, st.base_va, alloc)
    };
    match map_persistent_alloc(base_phys, base_va, alloc, kind, zero) {
        Ok(slice) => Ok(slice),
        Err(e) => {
            // Roll back ONLY this unsubmitted allocation — never touch unrelated retired spans!
            let mut g = PERSISTENT_POOL.lock();
            if let Some(st) = g.as_mut() {
                let _ = st.pool.cancel_unsubmitted(alloc.id);
            }
            Err(e)
        }
    }
}

/// Atomically allocates a fixed-size multi-slice persistent bundle directly onto the stack
/// without allocating a return `Vec<UiVramSlice>`.
pub fn alloc_persistent_ui_bundle_fixed<const N: usize>(
    requests: &[(u64, u64); N],
    zero: bool,
    backing_gen: u64,
) -> Result<[UiVramSlice; N], String> {
    let (base_phys, base_va, allocs) = {
        let mut g = PERSISTENT_POOL.lock();
        let st = g
            .as_mut()
            .ok_or_else(|| String::from("persistent UI VRAM pool not initialized"))?;
        let allocs = st.pool.alloc_bundle(requests, backing_gen).map_err(|e| {
            let mut msg = String::with_capacity(48);
            write_vram_bundle_alloc_err_into(&mut msg, e);
            msg
        })?;
        (st.base_phys, st.base_va, allocs)
    };
    let mut slices = [UiVramSlice {
        gpu_va: 0,
        size: 0,
        from_gop_reserve: true,
        pool_alloc_id: 0,
        pool_gen: 0,
    }; N];
    if allocs.len() != N {
        let mut g = PERSISTENT_POOL.lock();
        if let Some(st) = g.as_mut() {
            for a in &allocs {
                let _ = st.pool.cancel_unsubmitted(a.id);
            }
        }
        return Err(String::from("persistent UI VRAM bundle length mismatch"));
    }
    for (slot, alloc) in slices.iter_mut().zip(allocs.iter().copied()) {
        match map_persistent_alloc(base_phys, base_va, alloc, 0, zero) {
            Ok(slice) => *slot = slice,
            Err(e) => {
                let mut g = PERSISTENT_POOL.lock();
                if let Some(st) = g.as_mut() {
                    for a in &allocs {
                        let _ = st.pool.cancel_unsubmitted(a.id);
                    }
                }
                return Err(e);
            }
        }
    }
    Ok(slices)
}

/// Atomically allocates a multi-slice persistent bundle (e.g. 3-slot swapchain for a new display
/// mode). If any slice fails, every earlier slice rolls back leaving the active mode untouched.
#[allow(dead_code)]
pub fn alloc_persistent_ui_bundle(
    requests: &[(u64, u64)],
    zero: bool,
    backing_gen: u64,
) -> Result<Vec<UiVramSlice>, String> {
    let (base_phys, base_va, allocs) = {
        let mut g = PERSISTENT_POOL.lock();
        let st = g
            .as_mut()
            .ok_or_else(|| String::from("persistent UI VRAM pool not initialized"))?;
        let allocs = st.pool.alloc_bundle(requests, backing_gen).map_err(|e| {
            let mut msg = String::with_capacity(48);
            write_vram_bundle_alloc_err_into(&mut msg, e);
            msg
        })?;
        (st.base_phys, st.base_va, allocs)
    };
    let mut slices = Vec::with_capacity(allocs.len());
    for alloc in allocs.iter().copied() {
        match map_persistent_alloc(base_phys, base_va, alloc, 0, zero) {
            Ok(slice) => slices.push(slice),
            Err(e) => {
                // Roll back ONLY this unsubmitted bundle without disturbing unrelated retirements.
                let mut g = PERSISTENT_POOL.lock();
                if let Some(st) = g.as_mut() {
                    for a in &allocs {
                        let _ = st.pool.cancel_unsubmitted(a.id);
                    }
                }
                return Err(e);
            }
        }
    }
    Ok(slices)
}

/// Defers retirement of a persistent UI VRAM slice until BOTH `gpu_completed_fence >=
/// retire_after_gpu_fence` AND any pinned capture slot has an explicit `0` pin count.
/// Silently ignores stale slices from an older pool generation after GPU detach/reattach.
pub fn retire_persistent_ui(
    slice: UiVramSlice,
    retire_after_gpu_fence: u64,
    pinned_slot: Option<usize>,
) -> bool {
    if slice.pool_alloc_id == 0 || slice.pool_gen == 0 {
        return false;
    }
    let handle = VramAllocHandle {
        pool_gen: slice.pool_gen,
        id: slice.pool_alloc_id,
    };
    let mut g = PERSISTENT_POOL.lock();
    g.as_mut().is_some_and(|st| {
        st.pool
            .retire_handle(handle, retire_after_gpu_fence, pinned_slot)
    })
}

/// Immediately frees ONE completed or unsubmitted persistent UI VRAM slice (e.g. a dropped
/// `wgpu` buffer/texture or rolled-back pre-allocation) WITHOUT touching or reclaiming any
/// unrelated retired spans in the shared pool, and ignoring stale handles from older pools.
pub fn free_persistent_ui_slice(slice: UiVramSlice) -> bool {
    if slice.pool_alloc_id == 0 || slice.pool_gen == 0 {
        return false;
    }
    let handle = VramAllocHandle {
        pool_gen: slice.pool_gen,
        id: slice.pool_alloc_id,
    };
    let mut g = PERSISTENT_POOL.lock();
    g.as_mut()
        .is_some_and(|st| st.pool.free_live_handle(handle))
}

/// Reclaims all retired persistent UI VRAM slices whose GPU fence completed and whose capture
/// slot is unpinned, coalescing adjacent free spans.
pub fn reclaim_persistent_ui(gpu_completed_fence: u64, slot_capture_pins: &[u32]) -> usize {
    let mut g = PERSISTENT_POOL.lock();
    g.as_mut().map_or(0, |st| {
        st.pool.reclaim(gpu_completed_fence, slot_capture_pins)
    })
}

/// Clamps retired persistent spans waiting on an aborted (never-queued) GPU fence down to
/// `fallback_fence`.
#[allow(dead_code)]
pub fn clamp_aborted_ui_fence(aborted_fence: u64, fallback_fence: u64) {
    let mut g = PERSISTENT_POOL.lock();
    if let Some(st) = g.as_mut() {
        st.pool.clamp_aborted_fence(aborted_fence, fallback_fence);
    }
}

/// Returns `(capacity_bytes, live_bytes, pending_retire_bytes, free_bytes, fragments)` for the
/// persistent UI VRAM pool.
pub fn persistent_pool_stats() -> (u64, u64, u64, u64, usize) {
    let g = PERSISTENT_POOL.lock();
    g.as_ref().map_or((0, 0, 0, 0, 0), |st| {
        (
            st.pool.capacity(),
            st.pool.live_bytes(),
            st.pool.pending_retire_bytes(),
            st.pool.free_bytes(),
            st.pool.free_fragment_count(),
        )
    })
}

/// Allocates aligned long-lived UI GPU VRAM honoring `VramPoolMode`:
/// 1. Prefers the persistent free-list `ui_pool` when available (`0 MiB` LLM cost, survives
///    `reset_gop_scratch()`).
/// 2. Falls back to the main GDDR6 arena only in `DesktopOnly` mode or inside `opt_in_ui_pool_mib`.
///
/// Transient `gop_scratch` is strictly reserved for per-frame GPU scratch (`nvgpu_ui` frost
/// H-pass and compositor work areas) and is NEVER handed out to long-lived allocations.
#[allow(dead_code)]
pub fn alloc_ui_vram(size: u64, align: u64) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, 0, true)
}

/// Allocates aligned unzeroed pitch UI GPU VRAM (used for lazily grown 3D shader local memory).
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
pub fn alloc_ui_vram_unzeroed(size: u64, align: u64) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, 0, false)
}

/// Allocates aligned UI GPU VRAM mapped with Turing `NV_MMU_VER2_PTE_KIND` (`0` = pitch,
/// `0x06` = `GENERIC_MEMORY` for `ZF32` block-linear targets).
#[allow(dead_code)]
pub fn alloc_ui_vram_kind(size: u64, align: u64, kind: u8) -> Result<UiVramSlice, String> {
    alloc_ui_vram_inner(size, align, kind, true)
}

fn alloc_ui_vram_inner(size: u64, align: u64, kind: u8, zero: bool) -> Result<UiVramSlice, String> {
    let (sz, align) = vram_align_alloc_request(size, align, kind)
        .ok_or_else(|| String::from("invalid UI VRAM allocation size or alignment"))?;

    // 1. Prefer the persistent free-list UI surface pool (disjoint from transient `gop_scratch`).
    if let Ok(slice) = alloc_persistent_ui(sz, align, kind, zero, 0) {
        return Ok(slice);
    }

    // 2. Never hand out transient `gop_scratch` to long-lived allocations (frost & work scratch
    //    overwrite `[gop_scratch_base .. gop_scratch_end)` on every frosted frame).
    //    Native arena UI allocations require bare-metal native GSP ownership.
    if !nvgpu_exec::is_compute_ready() {
        return Err(String::from(
            "native bare-metal GPU required for UI VRAM arena allocation",
        ));
    }
    if mode() == VramPoolMode::LlmLoaded {
        let cap = (opt_in_ui_pool_mib() as u64) << 20;
        let used = ARENA_UI_USED_BYTES.load(Ordering::Acquire);
        if used.saturating_add(sz) > cap {
            let mut msg = String::with_capacity(112);
            write_vram_llm_cap_err_into(&mut msg, sz >> 10, cap >> 20);
            return Err(msg);
        }
    }

    let (gpu_va, _) = nvgpu_exec::with_compute(|st| {
        let use_dma_zero = zero && st.is_copy_idle();
        let pair = if kind != 0 {
            if use_dma_zero {
                st.alloc_vram_kind_unzeroed_mapped(sz, align, kind)?
            } else {
                st.alloc_vram_kind_mapped(sz, align, kind)?
            }
        } else if zero && !use_dma_zero {
            st.alloc_vram_zeroed_mapped(sz, align)?
        } else {
            st.alloc_vram_mapped(sz, align)?
        };
        st.flush_tlb();
        if use_dma_zero {
            st.zero_vram_range(pair.0, sz as usize)?;
        }
        Ok(pair)
    })?;
    ARENA_UI_USED_BYTES.fetch_add(sz, Ordering::AcqRel);
    Ok(UiVramSlice {
        gpu_va,
        size: sz,
        from_gop_reserve: false,
        pool_alloc_id: 0,
        pool_gen: 0,
    })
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
